"""Adversarial tests for the audit / work-submission pipeline.

Covers six attack surfaces:
  1. Forged evidence  — delta does not match committed delta_digest
  2. Tampered checkpoint — checkpoint sha256 ≠ header's result_checkpoint_sha256
  3. Signature swap — result signed by a *different* key than the registered worker
  4. Work-coordinate collision — two distinct results for the same coordinate
  5. Replay after window seal — idempotent deferred receipt after seal
  6. Audit replay divergence — sampled replay produces a different delta (covered
     by existing test_audit_cheat_attacks.py; here we probe the dispatch layer)

All tests are in-process; no sockets, no subprocesses.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from yuki import SIGNATURE_SUITE, canonical, text_lm, text_work
from yuki.audit import delta_digest
from yuki.crypto.hybrid import HybridKeyPair
from yuki.crypto.wallet import Wallet
from yuki.accounts import registration_message
from yuki.native_node import NativeNode
from yuki.text_dispatch import (
    TextCoordinator, DispatchConflict, DispatchAuthError, DispatchError,
    make_server, mining_message, MINING_CONTEXT,
    audit_read_message, AUDIT_READ_CONTEXT,
)


# ---------------------------------------------------------------------------
# Module-level fixture: shared tiny model + honest training run
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def adv_fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("adv-audit")
    corpus_path = root / "corpus.txt"
    corpus_path.write_text(
        "Alice followed the white rabbit deep into the tunnel. " * 10,
        encoding="utf-8",
    )
    cfg = text_lm.TrainingConfig(
        context=8, n_layer=1, n_head=1, d_model=8, d_ff=16,
        batch=2, eval_batch=2, seed=99, precision="float64",
    )
    corpus = text_lm.load_corpus(corpus_path)
    baseline_path = root / "baseline.pt"
    text_lm.train(corpus, cfg, steps=1, checkpoint_path=baseline_path, device="cpu")
    loaded = text_lm.load_checkpoint(baseline_path, expected_config=cfg,
                                      expected_corpus_sha256=corpus.sha256)

    worker_wallet = Wallet.generate(account="adv-worker", network="yuki-testnet")
    treasury_wallet = Wallet.generate(account="adv-treasury", network="yuki-testnet")

    assignment = text_work.TextWorkAssignment(
        task_id="adv-task-1",
        account=worker_wallet.address(),
        config=cfg,
        corpus_sha256=corpus.sha256,
        baseline_file_sha256=text_lm.checkpoint_sha256(baseline_path),
        baseline_weights_digest=loaded.payload["weights_digest"],
        start_step=loaded.step,
        end_step=loaded.step + 2,
        device="cpu",
    )

    produced = text_work.run_worker_segment(
        assignment,
        baseline_path=baseline_path,
        corpus_path=corpus_path,
        work_dir=root / "honest",
    )
    honest_evidence = Path(produced.evidence_path).read_bytes()
    honest_checkpoint = Path(produced.checkpoint_path).read_bytes()

    return SimpleNamespace(
        root=root,
        corpus_path=corpus_path,
        baseline_path=baseline_path,
        cfg=cfg,
        corpus=corpus,
        assignment=assignment,
        produced=produced,
        honest_evidence=honest_evidence,
        honest_checkpoint=honest_checkpoint,
        worker_wallet=worker_wallet,
        treasury_wallet=treasury_wallet,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _register(node: NativeNode, wallet: Wallet) -> None:
    key = wallet.key_pair()
    msg = registration_message(
        key.public_key, network=node.network,
        suite=SIGNATURE_SUITE, activation_height=node.status()["height"],
    )
    node.register(key.public_key, key.sign(msg, ctx=canonical.MLDSA_CTX_POP))


def _fresh_ctx(root: Path, f: SimpleNamespace, task_id: str | None = None,
               extra_env: dict | None = None) -> SimpleNamespace:
    """Create a fresh NativeNode + TextCoordinator + HTTP server."""
    for k, v in (extra_env or {}).items():
        os.environ[k] = v
    try:
        assignment = f.assignment
        if task_id is not None:
            import dataclasses
            assignment = dataclasses.replace(f.assignment, task_id=task_id)

        producer = HybridKeyPair.generate()
        node = NativeNode(
            root / "node.db", network="yuki-testnet",
            producer_key=producer,
            treasury_account=f.treasury_wallet.address(),
        )
        _register(node, f.worker_wallet)
        _register(node, f.treasury_wallet)
        coordinator = TextCoordinator(node, root / "coord")
        coordinator.register_task(
            assignment,
            baseline_path=f.baseline_path,
            corpus_path=f.corpus_path,
            settlement_day=0,
            window_id="win-0",
        )
        server = make_server(coordinator)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = "http://127.0.0.1:" + str(server.server_port)
        return SimpleNamespace(
            node=node, coordinator=coordinator, server=server,
            thread=thread, url=url, assignment=assignment,
        )
    finally:
        for k in (extra_env or {}):
            os.environ.pop(k, None)


def _stop(ctx: SimpleNamespace) -> None:
    ctx.server.shutdown()
    ctx.server.server_close()
    ctx.thread.join(10)
    ctx.node.store.close()


def _build_payload(f: SimpleNamespace, evidence: bytes, checkpoint: bytes,
                   wallet: Wallet | None = None) -> dict:
    """Build a /text-result payload, optionally with a different signing wallet."""
    w = wallet or f.worker_wallet
    kp = w.key_pair()
    signed = text_work.build_signed_share(
        f.assignment,
        evidence_digest=hashlib.sha256(evidence).hexdigest(),
        key_pair=kp,
    )
    return {
        "assignment_digest": f.assignment.digest,
        "evidence": base64.b64encode(evidence).decode(),
        "checkpoint": base64.b64encode(checkpoint).decode(),
        "signature": signed.signature.to_bytes().hex(),
    }


def _post(url_or_ctx, payload: dict, timeout: int = 60) -> dict:
    """Submit a result directly via coordinator.submit() (avoids HTTP routing)."""
    if isinstance(url_or_ctx, str):
        raise RuntimeError("direct submit requires ctx, not url")
    return url_or_ctx.coordinator.submit(payload)


# ---------------------------------------------------------------------------
# Test 1: Forged evidence — delta does not match committed delta_digest
# ---------------------------------------------------------------------------

def test_forged_delta_digest_rejected(adv_fixture, tmp_path):
    """Evidence whose delta doesn't match the commit-phase delta_commitment is rejected."""
    f = adv_fixture
    ctx = _fresh_ctx(tmp_path / "t1", f, task_id="adv-task-forge-dc",
                     extra_env={"YUKI_TRUST_UNSAMPLED": "0", "YUKI_AUDIT_RATE": "1"})
    try:
        evidence = f.honest_evidence
        checkpoint = f.honest_checkpoint
        checkpoint_sha = hashlib.sha256(checkpoint).hexdigest()

        # Compute an honest delta_commitment, then tamper the evidence
        _, honest_delta = text_work.parse_evidence(evidence)
        honest_dc = delta_digest(honest_delta)

        # Build forged evidence: flip the first byte of the delta array
        header_honest, honest_delta_arrays = text_work.parse_evidence(evidence)
        forged_delta = {k: v.copy() for k, v in honest_delta_arrays.items()}
        first_key = next(iter(forged_delta))
        forged_delta[first_key] = forged_delta[first_key] + 1.0

        # Re-encode the evidence with the forged delta
        forged_evidence = text_work.encode_evidence(
            f.assignment,
            delta=forged_delta,
            result_checkpoint_sha256=checkpoint_sha,
            losses=[1.0] * f.assignment.steps,
        )

        # Record commitment directly (bypass HTTP routing)
        kp = f.worker_wallet.key_pair()
        ctx.coordinator.record_commitment(
            ctx.assignment.digest,
            f.worker_wallet.address(),
            checkpoint_sha,
            hashlib.sha256(forged_evidence).hexdigest(),
            delta_commitment=honest_dc,
        )

        # Advance height past reveal delay
        for _ in range(5):
            ctx.node.produce_block()

        signed = text_work.build_signed_share(
            ctx.assignment,
            evidence_digest=hashlib.sha256(forged_evidence).hexdigest(),
            key_pair=kp,
        )
        payload = {
            "assignment_digest": ctx.assignment.digest,
            "evidence": base64.b64encode(forged_evidence).decode(),
            "checkpoint": base64.b64encode(checkpoint).decode(),
            "signature": signed.signature.to_bytes().hex(),
        }
        with pytest.raises((DispatchConflict, DispatchError)):
            _post(ctx, payload)
    finally:
        _stop(ctx)


# ---------------------------------------------------------------------------
# Test 2: Tampered checkpoint — sha256 mismatch
# ---------------------------------------------------------------------------

def test_tampered_checkpoint_rejected(adv_fixture, tmp_path):
    """A checkpoint whose SHA-256 doesn't match the evidence header is rejected."""
    f = adv_fixture
    ctx = _fresh_ctx(tmp_path / "t2", f, task_id="adv-task-tampered-ckpt",
                     extra_env={"YUKI_TRUST_UNSAMPLED": "0", "YUKI_AUDIT_RATE": "1"})
    try:
        # Flip one byte in the checkpoint
        tampered_checkpoint = bytearray(f.honest_checkpoint)
        tampered_checkpoint[100] ^= 0xFF
        tampered_checkpoint = bytes(tampered_checkpoint)

        kp = f.worker_wallet.key_pair()
        signed = text_work.build_signed_share(
            ctx.assignment,
            evidence_digest=hashlib.sha256(f.honest_evidence).hexdigest(),
            key_pair=kp,
        )
        payload = {
            "assignment_digest": ctx.assignment.digest,
            "evidence": base64.b64encode(f.honest_evidence).decode(),
            "checkpoint": base64.b64encode(tampered_checkpoint).decode(),
            "signature": signed.signature.to_bytes().hex(),
        }
        with pytest.raises((DispatchError, DispatchConflict)):
            _post(ctx, payload)
    finally:
        _stop(ctx)


# ---------------------------------------------------------------------------
# Test 3: Signature swap — result signed by a different key
# ---------------------------------------------------------------------------

def test_signature_swap_rejected(adv_fixture, tmp_path):
    """A result signed by a key other than the registered worker key is rejected."""
    f = adv_fixture
    ctx = _fresh_ctx(tmp_path / "t3", f, task_id="adv-task-sig-swap",
                     extra_env={"YUKI_TRUST_UNSAMPLED": "0", "YUKI_AUDIT_RATE": "1"})
    try:
        other_wallet = Wallet.generate(account="adv-other", network="yuki-testnet")
        _register(ctx.node, other_wallet)
        kp_other = other_wallet.key_pair()
        signed = text_work.build_signed_share(
            ctx.assignment,
            evidence_digest=hashlib.sha256(f.honest_evidence).hexdigest(),
            key_pair=kp_other,
        )
        payload = {
            "assignment_digest": ctx.assignment.digest,
            "evidence": base64.b64encode(f.honest_evidence).decode(),
            "checkpoint": base64.b64encode(f.honest_checkpoint).decode(),
            "signature": signed.signature.to_bytes().hex(),
        }
        with pytest.raises((DispatchAuthError, DispatchError)):
            _post(ctx, payload)
    finally:
        _stop(ctx)


# ---------------------------------------------------------------------------
# Test 4: Work-coordinate collision
# ---------------------------------------------------------------------------

def test_work_coordinate_collision_rejected(adv_fixture, tmp_path):
    """Submitting a second different result for the same coordinate raises DispatchConflict."""
    f = adv_fixture
    ctx = _fresh_ctx(tmp_path / "t4", f, task_id="adv-task-collision",
                     extra_env={"YUKI_TRUST_UNSAMPLED": "0", "YUKI_AUDIT_RATE": "1"})
    try:
        kp = f.worker_wallet.key_pair()
        # Generate evidence for the actual registered ctx.assignment (different task_id)
        produced1 = text_work.run_worker_segment(
            ctx.assignment,
            baseline_path=f.baseline_path,
            corpus_path=f.corpus_path,
            work_dir=tmp_path / "t4" / "seg1",
        )
        evidence1 = Path(produced1.evidence_path).read_bytes()
        checkpoint1 = Path(produced1.checkpoint_path).read_bytes()
        signed1 = text_work.build_signed_share(
            ctx.assignment,
            evidence_digest=hashlib.sha256(evidence1).hexdigest(),
            key_pair=kp,
        )
        payload1 = {
            "assignment_digest": ctx.assignment.digest,
            "evidence": base64.b64encode(evidence1).decode(),
            "checkpoint": base64.b64encode(checkpoint1).decode(),
            "signature": signed1.signature.to_bytes().hex(),
        }
        receipt1 = _post(ctx, payload1)
        assert receipt1.get("status") in ("audited_pass", "pending_review", "trusted")

        produced2 = text_work.run_worker_segment(
            ctx.assignment,
            baseline_path=f.baseline_path,
            corpus_path=f.corpus_path,
            work_dir=tmp_path / "t4" / "seg2",
        )
        evidence2 = Path(produced2.evidence_path).read_bytes()
        checkpoint2 = Path(produced2.checkpoint_path).read_bytes()

        if hashlib.sha256(evidence2).hexdigest() == hashlib.sha256(evidence1).hexdigest():
            pytest.skip("second run produced identical evidence; collision test not applicable")

        signed2 = text_work.build_signed_share(
            ctx.assignment,
            evidence_digest=hashlib.sha256(evidence2).hexdigest(),
            key_pair=kp,
        )
        payload2 = {
            "assignment_digest": ctx.assignment.digest,
            "evidence": base64.b64encode(evidence2).decode(),
            "checkpoint": base64.b64encode(checkpoint2).decode(),
            "signature": signed2.signature.to_bytes().hex(),
        }
        with pytest.raises(DispatchConflict):
            _post(ctx, payload2)
    finally:
        _stop(ctx)


# ---------------------------------------------------------------------------
# Test 5: Replay after seal — deferred receipt
# ---------------------------------------------------------------------------

def test_replay_after_seal_returns_deferred_receipt(adv_fixture, tmp_path):
    """Re-sending the same result after the window is sealed returns an idempotent receipt."""
    f = adv_fixture
    ctx = _fresh_ctx(tmp_path / "t5", f, task_id="adv-task-seal-replay",
                     extra_env={"YUKI_TRUST_UNSAMPLED": "0", "YUKI_AUDIT_RATE": "1"})
    try:
        kp = f.worker_wallet.key_pair()
        produced_t5 = text_work.run_worker_segment(
            ctx.assignment,
            baseline_path=f.baseline_path,
            corpus_path=f.corpus_path,
            work_dir=tmp_path / "t5" / "seg1",
        )
        ev_t5 = Path(produced_t5.evidence_path).read_bytes()
        ck_t5 = Path(produced_t5.checkpoint_path).read_bytes()
        signed = text_work.build_signed_share(
            ctx.assignment,
            evidence_digest=hashlib.sha256(ev_t5).hexdigest(),
            key_pair=kp,
        )
        payload = {
            "assignment_digest": ctx.assignment.digest,
            "evidence": base64.b64encode(ev_t5).decode(),
            "checkpoint": base64.b64encode(ck_t5).decode(),
            "signature": signed.signature.to_bytes().hex(),
        }
        receipt1 = _post(ctx, payload)
        assert receipt1.get("status") in ("audited_pass", "pending_review", "trusted")

        wid = receipt1.get("work_id") or ("wu-" + ctx.coordinator._native_key(ctx.assignment))
        with ctx.node.store.transaction() as conn:
            conn.execute(
                "UPDATE works SET status='audited', audit_mode='replayed' WHERE work_id=?",
                (wid,)
            )
            conn.execute(
                "INSERT OR IGNORE INTO disputes(day, resolved_at_day) VALUES(0, 0)"
            )

        for _ in range(10):
            ctx.node.produce_block()
        # Appeal window: day d can only be sealed once current_day >= d+1+7
        ctx.node.advance_test_clock(8)
        ctx.node.seal_training_window(
            0, "win-0",
            window_cap=ctx.node._window_budget(0)[0],
            manifest_version=1,
            min_age_days=0,
        )
        for _ in range(3):
            ctx.node.produce_block()

        receipt2 = _post(ctx, payload)
        assert receipt2.get("status") in (
            "audited_pass", "pending_review", "trusted"
        ), f"unexpected second-receipt status: {receipt2}"
    finally:
        _stop(ctx)


# ---------------------------------------------------------------------------
# Test 6: Malformed evidence fails cheap precheck
# ---------------------------------------------------------------------------

def test_malformed_evidence_precheck_rejected(adv_fixture, tmp_path):
    """Evidence that fails the cheap pre-check is rejected."""
    f = adv_fixture
    ctx = _fresh_ctx(tmp_path / "t6", f, task_id="adv-task-precheck",
                     extra_env={"YUKI_TRUST_UNSAMPLED": "0", "YUKI_AUDIT_RATE": "1"})
    try:
        corrupted = bytearray(f.honest_evidence)
        corrupted[-200:] = b"\x00" * 200
        corrupted = bytes(corrupted)
        kp = f.worker_wallet.key_pair()
        signed = text_work.build_signed_share(
            ctx.assignment,
            evidence_digest=hashlib.sha256(corrupted).hexdigest(),
            key_pair=kp,
        )
        payload = {
            "assignment_digest": ctx.assignment.digest,
            "evidence": base64.b64encode(corrupted).decode(),
            "checkpoint": base64.b64encode(f.honest_checkpoint).decode(),
            "signature": signed.signature.to_bytes().hex(),
        }
        with pytest.raises((DispatchError, DispatchConflict)):
            _post(ctx, payload)
    finally:
        _stop(ctx)


# ---------------------------------------------------------------------------
# Helpers for the peer-audit flow tests below
# ---------------------------------------------------------------------------

def _submit_honest_work(ctx, f, tmp_path, segment_name):
    produced = text_work.run_worker_segment(
        ctx.assignment,
        baseline_path=f.baseline_path,
        corpus_path=f.corpus_path,
        work_dir=tmp_path / segment_name,
    )
    ev = Path(produced.evidence_path).read_bytes()
    ck = Path(produced.checkpoint_path).read_bytes()
    signed = text_work.build_signed_share(
        ctx.assignment,
        evidence_digest=hashlib.sha256(ev).hexdigest(),
        key_pair=f.worker_wallet.key_pair(),
    )
    payload = {
        "assignment_digest": ctx.assignment.digest,
        "evidence": base64.b64encode(ev).decode(),
        "checkpoint": base64.b64encode(ck).decode(),
        "signature": signed.signature.to_bytes().hex(),
    }
    receipt = _post(ctx, payload)
    assert receipt.get("status") in ("audited_pass", "pending_review")
    wid = receipt.get("work_id") or ("wu-" + ctx.coordinator._native_key(ctx.assignment))
    return wid, {"evidence": ev, "checkpoint": ck}


def _fresh_peer(ctx, f):
    peer = Wallet.generate(account="adv-peer", network="yuki-testnet")
    _register(ctx.node, peer)
    return peer


def _signed_get_json(ctx, peer, path, *, work_id=None):
    stamp = int(time.time())
    if work_id is None:
        msg = mining_message(path, peer.address(), stamp)
        ctx_name = MINING_CONTEXT
    else:
        msg = audit_read_message(path, peer.address(), stamp, work_id)
        ctx_name = AUDIT_READ_CONTEXT
    sig = peer.key_pair().sign(msg, ctx=ctx_name)
    headers = {
        "X-Yuki-Account": peer.address().hex(),
        "X-Yuki-Time": str(stamp),
        "X-Yuki-Signature": sig.to_bytes().hex(),
    }
    if work_id is not None:
        headers["X-Yuki-Audit-Work"] = work_id
    req = urllib.request.Request(ctx.url + path, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read(16 * 1024 * 1024)
            try:
                return resp.status, json.loads(raw)
            except (json.JSONDecodeError, UnicodeDecodeError):
                # /text-input/ returns raw binary blobs, not JSON.
                return resp.status, {"_raw_len": len(raw)}
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read(16 * 1024))
        except Exception:
            return exc.code, {}


# ---------------------------------------------------------------------------
# Test 7: audit payload carries the worker checkpoint
# ---------------------------------------------------------------------------

def test_audit_payload_includes_checkpoint_and_sha(adv_fixture, tmp_path):
    """audit_payload returns checkpoint_b64 + checkpoint_sha256."""
    f = adv_fixture
    ctx = _fresh_ctx(tmp_path / "t7", f, task_id="adv-task-ckpt-payload",
                     extra_env={"YUKI_TRUST_UNSAMPLED": "0", "YUKI_AUDIT_RATE": "1"})
    try:
        peer = _fresh_peer(ctx, f)
        wid, blobs = _submit_honest_work(ctx, f, tmp_path / "t7", "seg7")
        code, body = _signed_get_json(ctx, peer, "/text-audit-payload/" + wid)
        assert code == 200, body
        assert "checkpoint_b64" in body, f"missing checkpoint_b64: {sorted(body)}"
        assert "checkpoint_sha256" in body
        decoded = base64.b64decode(body["checkpoint_b64"], validate=True)
        assert hashlib.sha256(decoded).hexdigest() == body["checkpoint_sha256"]
        assert body["checkpoint_sha256"] == hashlib.sha256(
            blobs["checkpoint"]).hexdigest()
    finally:
        _stop(ctx)


# ---------------------------------------------------------------------------
# Test 8: peer-audit read grants scope /text-task and /text-input
# ---------------------------------------------------------------------------

def test_peer_audit_read_grant_allows_task_and_input_only(adv_fixture, tmp_path):
    """Grant holder may read the granted work's task+inputs; alien paths refused.
    After verdict the grant is consumed and further reads are refused."""
    f = adv_fixture
    ctx = _fresh_ctx(tmp_path / "t8", f, task_id="adv-task-grants",
                     extra_env={"YUKI_TRUST_UNSAMPLED": "0", "YUKI_AUDIT_RATE": "1"})
    try:
        peer = _fresh_peer(ctx, f)
        wid, _ = _submit_honest_work(ctx, f, tmp_path / "t8", "seg8")
        assignment_digest = ctx.assignment.digest

        # No grant yet -> refused.
        code0, _ = _signed_get_json(ctx, peer,
                                    "/text-task/" + assignment_digest,
                                    work_id=wid)
        assert code0 in (400, 401, 403, 404), f"expected refusal, got {code0}"

        # Issue grant exactly as audit_job() does.
        with ctx.node.store.transaction() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO audit_grants(work_id, auditor, issued_at) "
                "VALUES (?, ?, ?)",
                (wid, bytes(peer.address()), int(time.time())))

        with ctx.node.store.read() as conn:
            row = conn.execute(
                "SELECT baseline_sha, corpus_sha FROM text_dispatch_tasks "
                "WHERE task_id = ?", (ctx.assignment.task_id,)).fetchone()

        # Granted: task descriptor and both input blobs.
        code_t, task_body = _signed_get_json(
            ctx, peer, "/text-task/" + assignment_digest, work_id=wid)
        assert code_t == 200, task_body
        assert task_body["assignment"]["account"] == f.assignment.account.hex()
        for sha in (str(row["baseline_sha"]), str(row["corpus_sha"])):
            code_i, _ = _signed_get_json(ctx, peer, "/text-input/" + sha,
                                         work_id=wid)
            assert code_i == 200

        # Alien digest refused even with grant.
        code_alien, _ = _signed_get_json(
            ctx, peer, "/text-task/" + "e" * 64, work_id=wid)
        assert code_alien in (400, 401, 403, 404)

        # Verdict consumes grant; further reads are refused.
        ctx.coordinator.credit_audit_verdict(bytes(peer.address()), wid, True)
        code_post, _ = _signed_get_json(
            ctx, peer, "/text-task/" + assignment_digest, work_id=wid)
        assert code_post in (400, 401, 403, 404), (
            f"expected refusal after verdict, got {code_post}")
    finally:
        _stop(ctx)


# ---------------------------------------------------------------------------
# Test 9: bisect-step endpoint requires signed account headers
# ---------------------------------------------------------------------------

def test_bisect_step_without_headers_is_401(adv_fixture, tmp_path):
    """/text-bisect-step without authorization returns 401."""
    f = adv_fixture
    ctx = _fresh_ctx(tmp_path / "t9", f, task_id="adv-task-bisect-auth",
                     extra_env={"YUKI_TRUST_UNSAMPLED": "0", "YUKI_AUDIT_RATE": "1"})
    try:
        peer = _fresh_peer(ctx, f)
        wid, _ = _submit_honest_work(ctx, f, tmp_path / "t9", "seg9")
        url = f"{ctx.url}/text-bisect-step?work_id={wid}&lo=0&hi=0"
        # No headers -> 401
        try:
            with urllib.request.urlopen(
                    urllib.request.Request(url, method="GET"), timeout=10):
                raise AssertionError("bisect without headers must fail")
        except urllib.error.HTTPError as exc:
            assert exc.code == 401, f"expected 401, got {exc.code}"
        # With valid signed headers the endpoint responds with something other
        # than 401 (200 or a 4xx for missing step leaf data is fine).
        stamp = int(time.time())
        sig = peer.key_pair().sign(
            mining_message("/text-bisect-step", peer.address(), stamp),
            ctx=MINING_CONTEXT)
        req2 = urllib.request.Request(url, headers={
            "X-Yuki-Account": peer.address().hex(),
            "X-Yuki-Time": str(stamp),
            "X-Yuki-Signature": sig.to_bytes().hex(),
        }, method="GET")
        try:
            with urllib.request.urlopen(req2, timeout=10):
                pass
        except urllib.error.HTTPError as exc:
            assert exc.code != 401, (
                f"valid headers must not produce 401, got {exc.code}")
    finally:
        _stop(ctx)


# ---------------------------------------------------------------------------
# Tests 10-12: replay verifies losses and step_merkle_root (P0-6a)
# ---------------------------------------------------------------------------

def _audit_direct(f, ctx, evidence, checkpoint, work_dir_name):
    run = Path(f.root) / work_dir_name
    run.mkdir(parents=True, exist_ok=True)
    ckpt_path = run / "worker.pt"
    ckpt_path.write_bytes(checkpoint)
    return text_work.audit_worker_result(
        ctx.assignment,
        evidence_bytes=evidence,
        verify_share=False,
        baseline_path=f.baseline_path,
        corpus_path=f.corpus_path,
        auditor_dir=run / "auditor",
        result_checkpoint_path=ckpt_path,
    )


def test_tampered_losses_fail_audit(adv_fixture, tmp_path):
    """Evidence whose losses differ from the replay fails the audit."""
    f = adv_fixture
    ctx = _fresh_ctx(tmp_path / "t10", f, task_id="adv-task-loss-tamper",
                     extra_env={"YUKI_TRUST_UNSAMPLED": "0", "YUKI_AUDIT_RATE": "1"})
    try:
        header, delta = text_work.parse_evidence(f.honest_evidence)
        checkpoint_sha = str(header.get("result_checkpoint_sha256", ""))
        merkle_hex = header.get("step_merkle_root", "")
        losses = [float(v) for v in header.get("losses", [])]
        losses[0] = losses[0] + 1.0
        tampered = text_work.encode_evidence(
            ctx.assignment,
            delta=delta,
            result_checkpoint_sha256=checkpoint_sha,
            losses=losses,
            step_merkle_root=bytes.fromhex(merkle_hex) if merkle_hex else None,
        )
        result = _audit_direct(f, ctx, tampered, f.honest_checkpoint, "t10_run")
        assert not result.passed
        assert "losses do not match replay" in result.reason, result.reason
    finally:
        _stop(ctx)


def test_tampered_step_merkle_root_fails_audit(adv_fixture, tmp_path):
    """Evidence with a wrong step Merkle root fails the audit."""
    f = adv_fixture
    ctx = _fresh_ctx(tmp_path / "t11", f, task_id="adv-task-merkle-tamper",
                     extra_env={"YUKI_TRUST_UNSAMPLED": "0", "YUKI_AUDIT_RATE": "1"})
    try:
        header, delta = text_work.parse_evidence(f.honest_evidence)
        checkpoint_sha = str(header.get("result_checkpoint_sha256", ""))
        losses = [float(v) for v in header.get("losses", [])]
        tampered = text_work.encode_evidence(
            ctx.assignment,
            delta=delta,
            result_checkpoint_sha256=checkpoint_sha,
            losses=losses,
            step_merkle_root=bytes(32),
        )
        result = _audit_direct(f, ctx, tampered, f.honest_checkpoint, "t11_run")
        assert not result.passed
        assert "merkle root mismatch" in result.reason, result.reason
        # Honest control: re-encode under ctx.assignment so task_id matches.
        header, delta = text_work.parse_evidence(f.honest_evidence)
        checkpoint_sha = str(header.get("result_checkpoint_sha256", ""))
        losses = [float(v) for v in header.get("losses", [])]
        merkle_hex = header.get("step_merkle_root", "")
        honest_ev = text_work.encode_evidence(
            ctx.assignment,
            delta=delta,
            result_checkpoint_sha256=checkpoint_sha,
            losses=losses,
            step_merkle_root=bytes.fromhex(merkle_hex) if merkle_hex else None,
        )
        honest_r = _audit_direct(
            f, ctx, honest_ev, f.honest_checkpoint, "t11b_run")
        assert honest_r.passed, honest_r.reason
    finally:
        _stop(ctx)


def test_audit_missing_step_merkle_root_fails(adv_fixture, tmp_path):
    """Legacy evidence without step_merkle_root is rejected (required in audit)."""
    f = adv_fixture
    ctx = _fresh_ctx(tmp_path / "t12", f, task_id="adv-task-no-root",
                     extra_env={"YUKI_TRUST_UNSAMPLED": "0", "YUKI_AUDIT_RATE": "1"})
    try:
        header, delta = text_work.parse_evidence(f.honest_evidence)
        checkpoint_sha = str(header.get("result_checkpoint_sha256", ""))
        losses = [float(v) for v in header.get("losses", [])]
        legacy = text_work.encode_evidence(
            ctx.assignment,
            delta=delta,
            result_checkpoint_sha256=checkpoint_sha,
            losses=losses,
            # step_merkle_root deliberately omitted
        )
        result = _audit_direct(f, ctx, legacy, f.honest_checkpoint, "t12_run")
        assert not result.passed
        assert "step_merkle_root" in result.reason, result.reason
    finally:
        _stop(ctx)


# ---------------------------------------------------------------------------
# Tests 13-14: audit_job never serves pending_review; credit rejects it safely
# ---------------------------------------------------------------------------

def _insert_pending_review_work(ctx, f, work_dir: Path):
    """Record a pending_review row directly via native_node, bypassing the
    dispatch layer.  Returns the work_id string."""
    produced = text_work.run_worker_segment(
        ctx.assignment,
        baseline_path=f.baseline_path,
        corpus_path=f.corpus_path,
        work_dir=work_dir,
    )
    ev = Path(produced.evidence_path).read_bytes()
    kp = f.worker_wallet.key_pair()
    signed = text_work.build_signed_share(
        ctx.assignment,
        evidence_digest=hashlib.sha256(ev).hexdigest(),
        key_pair=kp,
    )
    result = ctx.node.record_pending_review_work(
        ctx.assignment,
        evidence_bytes=ev,
        signed_share=signed,
        public_key=kp.public_key,
        settlement_day=0,
        window_id="win-0",
        reason="backend mismatch: simulated for regression test",
    )
    assert result["work"]["status"] == "pending_review"
    return result["work"]["work_id"]


def test_audit_job_never_returns_pending_review_work(adv_fixture, tmp_path):
    """audit_job must only serve 'audited' rows; a pending_review row must
    never be returned as an audit target.

    If audit_job served pending_review, credit_audit_verdict would score
    the peer auditor as matches=False (no stored pass/fail yet) and
    permanently burn their verdict slot and read grant.
    """
    f = adv_fixture
    ctx = _fresh_ctx(tmp_path / "t13", f, task_id="adv-task-pending-job",
                     extra_env={"YUKI_TRUST_UNSAMPLED": "1", "YUKI_AUDIT_RATE": "1",
                                "YUKI_ALLOW_INSECURE_TRUST": "1"})
    try:
        peer = _fresh_peer(ctx, f)
        # Insert a pending_review row (the only work in the store).
        _insert_pending_review_work(ctx, f, tmp_path / "t13" / "pending-work")

        # audit_job must report no eligible work (not the pending_review row).
        stamp = int(time.time())
        sig = peer.key_pair().sign(
            mining_message("/text-audit-job", peer.address(), stamp),
            ctx=MINING_CONTEXT)
        result = ctx.coordinator.audit_job({
            "X-Yuki-Account": peer.address().hex(),
            "X-Yuki-Time": str(stamp),
            "X-Yuki-Signature": sig.to_bytes().hex(),
        })
        assert result.get("job") is None, (
            f"audit_job returned a pending_review row: {result}")
    finally:
        _stop(ctx)


def test_credit_audit_verdict_on_pending_review_raises_without_consuming_grant(
        adv_fixture, tmp_path):
    """credit_audit_verdict must raise DispatchError for pending_review work
    WITHOUT inserting a verdict row or deleting the read grant.

    If the guard were absent, an honest auditor who fetched a pending_review
    work via a manually-issued grant would permanently lose their
    (work, auditor) verdict slot and read grant even though the work has no
    settled audit outcome to compare against.
    """
    f = adv_fixture
    ctx = _fresh_ctx(tmp_path / "t14", f, task_id="adv-task-pending-verdict",
                     extra_env={"YUKI_TRUST_UNSAMPLED": "1", "YUKI_AUDIT_RATE": "1",
                                "YUKI_ALLOW_INSECURE_TRUST": "1"})
    try:
        peer = _fresh_peer(ctx, f)
        wid = _insert_pending_review_work(ctx, f, tmp_path / "t14" / "pending-work")

        # Manually issue a read grant as audit_job() would have done.
        with ctx.node.store.transaction() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO audit_grants(work_id, auditor, issued_at) "
                "VALUES (?, ?, ?)",
                (wid, bytes(peer.address()), int(time.time())))

        # Verdict must be refused.
        with pytest.raises(DispatchError, match="pending review"):
            ctx.coordinator.credit_audit_verdict(
                bytes(peer.address()), wid, True)

        # Grant must still exist — nothing was consumed.
        with ctx.node.store.read() as conn:
            grant = conn.execute(
                "SELECT 1 FROM audit_grants WHERE work_id=? AND auditor=?",
                (wid, bytes(peer.address()))).fetchone()
            assert grant is not None, "read grant was incorrectly deleted"
            verdict = conn.execute(
                "SELECT 1 FROM audit_quota_verdicts WHERE work_id=? AND auditor=?",
                (wid, bytes(peer.address()))).fetchone()
            assert verdict is None, "verdict row was incorrectly inserted"
    finally:
        _stop(ctx)
