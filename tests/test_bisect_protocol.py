"""Bisection network protocol tests.

Covers:
- serialise_leaf_data / deserialise_leaf_data round-trip
- GET /text-bisect-step returns correct sub-root for valid ranges
- GET /text-bisect-step with out-of-range hi returns 400
- GET /text-bisect-step for work with no stored leaves returns 404
- challenge() fast-path: skip re-replay when stored root matches worker root
- Full replay still runs when stored leaf digest is cleared
"""

from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

torch = pytest.importorskip("torch")

from yuki import SIGNATURE_SUITE, canonical, merkle, text_lm, text_work
from yuki.accounts import registration_message
from yuki.crypto.hybrid import HybridKeyPair
from yuki.crypto.wallet import Wallet
from yuki.native_node import NativeNode
from yuki.text_dispatch import (TextCoordinator, make_server, challenge_message,
                                 CHALLENGE_CONTEXT, mining_message, MINING_CONTEXT)
from yuki.text_work import serialise_leaf_data, deserialise_leaf_data


# ---------------------------------------------------------------------------
# Module-level fixture (re-uses the small TrainingConfig pattern from dispatch)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("bisect-inputs")
    corpus = root / "corpus.txt"
    corpus.write_text("Alice followed the rabbit into the long tunnel. " * 12, encoding="utf-8")
    # 3 steps so the Merkle tree has non-trivial depth (lo/hi bisection is meaningful)
    cfg = text_lm.TrainingConfig(context=8, n_layer=1, n_head=1, d_model=8, d_ff=16,
                                 batch=2, eval_batch=2, seed=42, precision="float64")
    data = text_lm.load_corpus(corpus)
    baseline = root / "baseline.pt"
    text_lm.train(data, cfg, steps=1, checkpoint_path=baseline, device="cpu")
    wallet = Wallet.generate(account="bisect-worker", network="yuki-testnet")
    treasury = Wallet.generate(account="bisect-treasury", network="yuki-testnet")
    assignment = text_work.TextWorkAssignment(
        task_id="bisect-task-1",
        account=wallet.address(),
        config=cfg,
        corpus_sha256=data.sha256,
        baseline_file_sha256=text_lm.checkpoint_sha256(baseline),
        baseline_weights_digest=text_lm.load_checkpoint(baseline).payload["weights_digest"],
        start_step=1,
        end_step=4,  # 3 training steps
    )
    produced = text_work.run_worker_segment(
        assignment, baseline_path=baseline, corpus_path=corpus,
        work_dir=root / "template",
    )
    evidence = Path(produced.evidence_path).read_bytes()
    signed = text_work.build_signed_share(
        assignment,
        evidence_digest=hashlib.sha256(evidence).hexdigest(),
        key_pair=wallet.key_pair(),
    )
    payload = {
        "assignment_digest": assignment.digest,
        "evidence": base64.b64encode(evidence).decode(),
        "checkpoint": base64.b64encode(Path(produced.checkpoint_path).read_bytes()).decode(),
        "signature": signed.signature.to_bytes().hex(),
    }
    return SimpleNamespace(
        root=root, baseline=baseline, corpus=corpus, wallet=wallet,
        treasury=treasury, assignment=assignment, produced=produced, payload=payload,
    )


# ---------------------------------------------------------------------------
# Helpers (mirror the pattern in test_text_dispatch.py)
# ---------------------------------------------------------------------------

def _register(node, wallet):
    key = wallet.key_pair()
    message = registration_message(key.public_key, network=node.network,
                                   suite=SIGNATURE_SUITE,
                                   activation_height=node.status()["height"])
    node.register(key.public_key, key.sign(message, ctx=canonical.MLDSA_CTX_POP))


def _setup(root, fixture):
    producer = HybridKeyPair.generate()
    node = NativeNode(root / "node.db", network="yuki-testnet", producer_key=producer,
                      treasury_account=fixture.treasury.address())
    _register(node, fixture.wallet)
    _register(node, fixture.treasury)
    coordinator = TextCoordinator(node, root / "coordinator")
    coordinator.register_task(
        fixture.assignment,
        baseline_path=fixture.baseline,
        corpus_path=fixture.corpus,
        settlement_day=0,
        window_id="window-0",
    )
    server = make_server(coordinator)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = "http://127.0.0.1:" + str(server.server_port)
    return SimpleNamespace(node=node, coordinator=coordinator, server=server,
                           thread=thread, url=url)


def _stop(context):
    context.server.shutdown()
    context.server.server_close()
    context.thread.join(10)
    context.node.store.close()


def _post_result(url, payload):
    with urlopen(Request(url + "/text-result",
                 data=json.dumps(payload).encode(),
                 headers={"Content-Type": "application/json"}), timeout=60) as r:
        return json.load(r)


def _get_bisect(url, work_id, lo, hi, wallet):
    path = f"/text-bisect-step?work_id={work_id}&lo={lo}&hi={hi}"
    # Bisect reads require a signed MINING_CONTEXT header trio (P0-6b).
    stamp = int(time.time())
    signature = wallet.key_pair().sign(
        mining_message("/text-bisect-step", wallet.address(), stamp),
        ctx=MINING_CONTEXT)
    headers = {
        "X-Yuki-Account": wallet.address().hex(),
        "X-Yuki-Time": str(stamp),
        "X-Yuki-Signature": signature.to_bytes().hex(),
    }
    with urlopen(Request(url + path, headers=headers), timeout=10) as r:
        return json.load(r)


def _register_challenger(context, account="bisect-challenger"):
    from decimal import Decimal
    challenger = Wallet.generate(account=account, network="yuki-testnet")
    _register(context.node, challenger)
    context.node.testnet_faucet(challenger.address(), Decimal("20"))
    return challenger


def _post_challenge(url, wallet, work_id):
    import time
    stamp = int(time.time())
    signature = wallet.key_pair().sign(challenge_message(work_id, stamp),
                                       ctx=CHALLENGE_CONTEXT)
    headers = {
        "Content-Type": "application/json",
        "X-Yuki-Account": wallet.address().hex(),
        "X-Yuki-Time": str(stamp),
        "X-Yuki-Signature": signature.to_bytes().hex(),
    }
    body = json.dumps({"work_id": work_id}).encode()
    with urlopen(Request(url + "/challenge", data=body, headers=headers),
                 timeout=120) as r:
        return json.load(r)


# ---------------------------------------------------------------------------
# Unit tests: serialise / deserialise
# ---------------------------------------------------------------------------

def test_serialise_leaf_data_roundtrip():
    leaves = [bytes(range(72)), bytes(reversed(range(72))), b"\xab" * 72]
    blob = serialise_leaf_data(leaves)
    assert len(blob) == 4 + 3 * 72
    assert deserialise_leaf_data(blob) == leaves


def test_serialise_empty_list():
    blob = serialise_leaf_data([])
    assert len(blob) == 4
    assert deserialise_leaf_data(blob) == []


def test_deserialise_rejects_wrong_length():
    with pytest.raises(ValueError, match="too short"):
        deserialise_leaf_data(b"\x00")
    # count=1 but only 10 bytes of payload
    bad = b"\x00\x00\x00\x01" + b"\xff" * 10
    with pytest.raises(ValueError, match="does not match"):
        deserialise_leaf_data(bad)


def test_serialise_rejects_non_72_byte_leaf():
    with pytest.raises(ValueError, match="72 bytes"):
        serialise_leaf_data([b"\x00" * 71])


# ---------------------------------------------------------------------------
# Integration tests: GET /text-bisect-step
# ---------------------------------------------------------------------------

def test_bisect_step_returns_sub_root(tmp_path, fixture):
    """GET /text-bisect-step returns the correct sub-root for the full range."""
    context = _setup(tmp_path, fixture)
    try:
        receipt = _post_result(context.url, fixture.payload)
        work_id = receipt["work_id"]

        # Retrieve full range (0 to 2 for 3 steps)
        result = _get_bisect(context.url, work_id, 0, 2, fixture.wallet)
        assert result["work_id"] == work_id
        assert result["lo"] == 0
        assert result["hi"] == 2
        assert result["total_steps"] == 3
        assert len(result["sub_root"]) == 64  # 32 bytes hex

        # The returned root must equal the full Merkle root from stored leaves
        with context.node.store.read() as conn:
            row = conn.execute(
                "SELECT step_leaf_digest FROM works WHERE work_id = ?", (work_id,)
            ).fetchone()
        assert row["step_leaf_digest"] is not None
        raw = context.coordinator._accepted_blob(row["step_leaf_digest"])
        leaves = deserialise_leaf_data(raw)
        expected_root = merkle.root([merkle.leaf_hash(ld) for ld in leaves]).hex()
        assert result["sub_root"] == expected_root
    finally:
        _stop(context)


def test_bisect_step_sub_range(tmp_path, fixture):
    """GET /text-bisect-step returns the correct sub-root for a sub-range."""
    context = _setup(tmp_path, fixture)
    try:
        receipt = _post_result(context.url, fixture.payload)
        work_id = receipt["work_id"]

        with context.node.store.read() as conn:
            row = conn.execute(
                "SELECT step_leaf_digest FROM works WHERE work_id = ?", (work_id,)
            ).fetchone()
        raw = context.coordinator._accepted_blob(row["step_leaf_digest"])
        leaves = deserialise_leaf_data(raw)

        # Only request [1, 2]
        result = _get_bisect(context.url, work_id, 1, 2, fixture.wallet)
        expected = merkle.root([merkle.leaf_hash(ld) for ld in leaves[1:3]]).hex()
        assert result["sub_root"] == expected
        assert result["total_steps"] == 3
    finally:
        _stop(context)


def test_bisect_step_out_of_range_returns_400(tmp_path, fixture):
    """hi >= total_steps must return HTTP 400."""
    context = _setup(tmp_path, fixture)
    try:
        receipt = _post_result(context.url, fixture.payload)
        with pytest.raises(HTTPError) as exc:
            _get_bisect(context.url, receipt["work_id"], 0, 99, fixture.wallet)
        assert exc.value.code == 400
    finally:
        _stop(context)


def test_bisect_step_unknown_work_returns_404(tmp_path, fixture):
    """Unknown work_id must return HTTP 404."""
    context = _setup(tmp_path, fixture)
    try:
        with pytest.raises(HTTPError) as exc:
            _get_bisect(context.url, "wu-does-not-exist", 0, 0, fixture.wallet)
        assert exc.value.code == 404
    finally:
        _stop(context)


def test_bisect_step_no_stored_leaves_returns_404(tmp_path, fixture):
    """Work with step_leaf_digest=NULL must return HTTP 404."""
    context = _setup(tmp_path, fixture)
    try:
        receipt = _post_result(context.url, fixture.payload)
        work_id = receipt["work_id"]
        # Clear the leaf digest to simulate an old submission with no leaves
        with context.node.store.transaction() as conn:
            conn.execute("UPDATE works SET step_leaf_digest = NULL WHERE work_id = ?",
                         (work_id,))
        with pytest.raises(HTTPError) as exc:
            _get_bisect(context.url, work_id, 0, 0, fixture.wallet)
        assert exc.value.code == 404
    finally:
        _stop(context)


# ---------------------------------------------------------------------------
# Integration tests: challenge() fast-path
# ---------------------------------------------------------------------------

def test_challenge_fast_path_when_roots_match(tmp_path, fixture):
    """challenge() must return upheld via fast-path when stored root matches worker root."""
    context = _setup(tmp_path, fixture)
    try:
        receipt = _post_result(context.url, fixture.payload)
        challenger = _register_challenger(context, "fast-challenger")

        result = _post_challenge(context.url, challenger, receipt["work_id"])
        assert result["status"] == "upheld"
        assert result["verdict"]["passed"] is True
        # Confirm the fast-path was taken (no elements key, bisection key instead)
        stats = result["verdict"]["stats"]
        assert stats.get("bisection") == "fast_path"
    finally:
        _stop(context)


def test_challenge_full_replay_when_no_stored_leaves(tmp_path, fixture):
    """challenge() must fall through to full replay when step_leaf_digest is NULL."""
    context = _setup(tmp_path, fixture)
    try:
        receipt = _post_result(context.url, fixture.payload)
        work_id = receipt["work_id"]
        # Clear stored leaves to force the full replay path
        with context.node.store.transaction() as conn:
            conn.execute("UPDATE works SET step_leaf_digest = NULL WHERE work_id = ?",
                         (work_id,))
        challenger = _register_challenger(context, "full-replay-challenger")
        result = _post_challenge(context.url, challenger, work_id)
        assert result["status"] == "upheld"
        assert result["verdict"]["passed"] is True
        # Full replay produces elements stats, not bisection
        stats = result["verdict"]["stats"]
        assert stats.get("elements", 0) > 0
    finally:
        _stop(context)
