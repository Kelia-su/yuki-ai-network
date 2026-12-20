"""End-to-end tests for the audit-verdict signature binding on assignment_digest.

Covers three paths through _post_audit_verdict:
  1. Signature and body both carry the correct assignment_digest -> the
     signature check passes and the verdict reaches credit_audit_verdict.
  2. Signature is built over the correct assignment_digest but the body
     carries a different one -> signature mismatch -> 401, nothing credited.
  3. Both signature and body omit assignment_digest ("" default) ->
     backward-compatible acceptance.

No torch or real training is required: credit_audit_verdict is patched out
wherever the HTTP handler reaches it, so these tests exercise only the
transport-level authorization binding.
"""

from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from yuki import SIGNATURE_SUITE, canonical
from yuki.accounts import registration_message
from yuki.crypto.hybrid import HybridKeyPair
from yuki.crypto.wallet import Wallet
from yuki.miner import ProtocolError, audit_once
from yuki.native_node import NativeNode
from yuki.text_dispatch import TextCoordinator, make_server
from yuki.text_protocol import AUDIT_VERDICT_CONTEXT, audit_verdict_message


# ---------------------------------------------------------------------------
# Shared fixture: NativeNode + TextCoordinator + running HTTP server
# ---------------------------------------------------------------------------

@pytest.fixture()
def ctx(tmp_path):
    """Minimal context: node, coordinator, HTTP server, auditor wallet."""
    producer = HybridKeyPair.generate()
    treasury = Wallet.generate(account="e2e-treasury", network="yuki-testnet")
    auditor = Wallet.generate(account="e2e-auditor", network="yuki-testnet")

    node = NativeNode(
        tmp_path / "node.db",
        network="yuki-testnet",
        producer_key=producer,
        treasury_account=treasury.address(),
    )

    def _register(wallet: Wallet) -> None:
        kp = wallet.key_pair()
        msg = registration_message(
            kp.public_key, network=node.network,
            suite=SIGNATURE_SUITE, activation_height=node.status()["height"],
        )
        node.register(kp.public_key, kp.sign(msg, ctx=canonical.MLDSA_CTX_POP))

    _register(treasury)
    _register(auditor)

    coordinator = TextCoordinator(node, tmp_path / "coord")
    server = make_server(coordinator)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"

    yield SimpleNamespace(
        node=node, coordinator=coordinator, server=server,
        thread=thread, url=url, auditor=auditor,
    )

    server.shutdown()
    server.server_close()
    thread.join(10)
    node.store.close()


# ---------------------------------------------------------------------------
# Helper: POST /text-audit-verdict
# ---------------------------------------------------------------------------

def _post_verdict(url, auditor: Wallet, work_id: str, passed: bool,
                  assignment_digest, *,
                  sign_assignment_digest: str = "",
                  timeout: int = 10) -> tuple[int, dict]:
    """POST /text-audit-verdict and return (status_code, json_body).

    ``sign_assignment_digest`` is what goes into the signature; it may
    legitimately differ from the digest carried in the body.  ``assignment_digest``
    is what goes into the JSON body; ``None`` omits the field entirely.
    """
    stamp = int(time.time())
    kp = auditor.key_pair()
    sig = kp.sign(
        audit_verdict_message(work_id, passed, stamp,
                              assignment_digest=sign_assignment_digest),
        ctx=AUDIT_VERDICT_CONTEXT,
    )
    body_dict: dict = {"work_id": work_id, "pass": passed}
    if assignment_digest is not None:
        body_dict["assignment_digest"] = assignment_digest

    body_bytes = json.dumps(body_dict).encode()
    req = urllib.request.Request(
        url + "/text-audit-verdict",
        data=body_bytes,
        headers={
            "Content-Type": "application/json",
            "Content-Length": str(len(body_bytes)),
            "X-Yuki-Account": auditor.address().hex(),
            "X-Yuki-Time": str(stamp),
            "X-Yuki-Signature": sig.to_bytes().hex(),
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read(4096))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read(4096))


# ---------------------------------------------------------------------------
# Test 1: correct assignment_digest -> accepted
# ---------------------------------------------------------------------------

def test_audit_verdict_binds_assignment_digest(ctx):
    """A verdict signed over the correct assignment_digest is accepted."""
    real_digest = "a" * 64
    work_id = "wu-e2e-bind-1"

    mock_result = {"credited": True, "matches": True, "work_id": work_id}
    with patch.object(ctx.coordinator, "credit_audit_verdict",
                      return_value=mock_result) as mock_cav:
        code, body = _post_verdict(
            ctx.url, ctx.auditor, work_id, passed=True,
            assignment_digest=real_digest,
            sign_assignment_digest=real_digest,
        )

    assert code == 200, f"expected 200, got {code}: {body}"
    assert body.get("work_id") == work_id
    assert mock_cav.call_count == 1
    args = mock_cav.call_args[0]
    assert bytes(args[0]) == ctx.auditor.address()
    assert args[1] == work_id
    assert args[2] is True


# ---------------------------------------------------------------------------
# Test 2: tampered assignment_digest in the body -> signature mismatch -> 401
# ---------------------------------------------------------------------------

def test_audit_verdict_wrong_assignment_digest_rejected(ctx):
    """Swapping the body's assignment_digest breaks the signature -> 401."""
    real_digest = "b" * 64
    tampered_digest = "c" * 64
    work_id = "wu-e2e-bind-2"

    with patch.object(ctx.coordinator, "credit_audit_verdict") as mock_cav:
        code, body = _post_verdict(
            ctx.url, ctx.auditor, work_id, passed=True,
            assignment_digest=tampered_digest,
            sign_assignment_digest=real_digest,
        )

    assert code == 401, f"expected 401, got {code}: {body}"
    assert mock_cav.call_count == 0


# ---------------------------------------------------------------------------
# Test 3: no assignment_digest anywhere -> backward-compatible acceptance
# ---------------------------------------------------------------------------

def test_audit_verdict_no_assignment_digest_accepted_for_compat(ctx):
    """Omitting assignment_digest keeps the empty-string backward-compat path."""
    work_id = "wu-e2e-bind-3"

    mock_result = {"credited": True, "matches": True, "work_id": work_id}
    with patch.object(ctx.coordinator, "credit_audit_verdict",
                      return_value=mock_result) as mock_cav:
        code, body = _post_verdict(
            ctx.url, ctx.auditor, work_id, passed=False,
            assignment_digest=None,
            sign_assignment_digest="",
        )

    assert code == 200, f"expected 200, got {code}: {body}"
    assert body.get("work_id") == work_id
    assert mock_cav.call_count == 1
    assert mock_cav.call_args[0][1] == work_id
    assert mock_cav.call_args[0][2] is False


# ---------------------------------------------------------------------------
# Test 4: pass field is a string -> 400 before signature check
# ---------------------------------------------------------------------------

def test_audit_verdict_pass_field_must_be_bool(ctx):
    """A non-boolean 'pass' field is rejected with 400 before the signature is checked."""
    work_id = "wu-e2e-bind-4"
    stamp = int(time.time())
    kp = ctx.auditor.key_pair()
    # Build a valid signature so the only failure is the type check.
    sig = kp.sign(
        audit_verdict_message(work_id, True, stamp, assignment_digest=""),
        ctx=AUDIT_VERDICT_CONTEXT,
    )
    body_dict = {"work_id": work_id, "pass": "true"}  # string, not JSON boolean
    body_bytes = json.dumps(body_dict).encode()
    req = urllib.request.Request(
        ctx.url + "/text-audit-verdict",
        data=body_bytes,
        headers={
            "Content-Type": "application/json",
            "Content-Length": str(len(body_bytes)),
            "X-Yuki-Account": ctx.auditor.address().hex(),
            "X-Yuki-Time": str(stamp),
            "X-Yuki-Signature": sig.to_bytes().hex(),
        },
        method="POST",
    )
    with patch.object(ctx.coordinator, "credit_audit_verdict") as mock_cav:
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                code, body = resp.status, json.loads(resp.read(4096))
        except urllib.error.HTTPError as exc:
            code, body = exc.code, json.loads(exc.read(4096))

    assert code == 400, f"expected 400, got {code}: {body}"
    assert mock_cav.call_count == 0
