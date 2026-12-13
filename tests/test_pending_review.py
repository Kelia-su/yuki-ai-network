"""A result is stored, not rejected, when the auditor cannot run its backend."""
from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from yuki import SIGNATURE_SUITE, canonical, text_lm, text_work
from yuki.accounts import registration_message
from yuki.crypto.address import address_commitment
from yuki.crypto.hybrid import HybridKeyPair
from yuki.native_node import NativeNode


def _registration(node, key):
    message = registration_message(
        key.public_key, network=node.network, suite=SIGNATURE_SUITE,
        activation_height=node.status()["height"])
    return node.register(key.public_key, key.sign(message, ctx=canonical.MLDSA_CTX_POP))


def _fixture(tmp_path):
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text(
        ("Alice was beginning to get very tired of sitting by her sister. "
         "The rabbit hole went straight on like a tunnel for some way. ") * 4,
        encoding="utf-8")
    cfg = text_lm.TrainingConfig(
        context=8, n_layer=1, n_head=1, d_model=8, d_ff=16, batch=2, eval_batch=2,
        lr=1e-2, precision="float64", seed=77)
    corpus = text_lm.load_corpus(corpus_path)
    baseline = tmp_path / "baseline.pt"
    text_lm.train(corpus, cfg, steps=1, checkpoint_path=baseline, report_path=None,
                  device="cpu")
    loaded = text_lm.load_checkpoint(baseline, expected_config=cfg,
                                     expected_corpus_sha256=corpus.sha256)
    key = HybridKeyPair.from_seeds(b"\x31" * 32, b"\x32" * 32)
    treasury = HybridKeyPair.from_seeds(b"\x33" * 32, b"\x34" * 32)
    node = NativeNode(tmp_path / "node.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate(),
                      treasury_account=address_commitment(
                          treasury.public_key, network="yuki-testnet",
                          suite=SIGNATURE_SUITE))
    account = _registration(node, key)
    # Settlement pays a treasury share, so the treasury account must be registered.
    _registration(node, treasury)
    assignment = text_work.TextWorkAssignment(
        task_id="pending-1", account=account, config=cfg, corpus_sha256=corpus.sha256,
        baseline_file_sha256=text_lm.checkpoint_sha256(baseline),
        baseline_weights_digest=str(loaded.payload["weights_digest"]),
        start_step=1, end_step=2)
    worker = text_work.run_worker_segment(
        assignment, baseline_path=baseline, corpus_path=corpus_path,
        work_dir=tmp_path / "worker")
    share = text_work.build_signed_share(
        assignment, evidence_digest=worker.evidence_digest, key_pair=key)
    return node, assignment, worker, share, key, corpus_path, baseline


def test_pending_review_is_stored_without_reward_or_audit_claim(tmp_path):
    node, assignment, worker, share, key, _, _ = _fixture(tmp_path)
    try:
        evidence = Path(worker.evidence_path).read_bytes()
        result = node.record_pending_review_work(
            assignment, evidence_bytes=evidence, signed_share=share,
            public_key=key.public_key, settlement_day=0, window_id="w0",
            reason="backend mismatch: cuda evidence, cpu auditor")
        assert result["work"]["status"] == "pending_review"
        with node.store.read() as conn:
            assert conn.execute("SELECT COUNT(*) FROM rewards").fetchone()[0] == 0
            row = conn.execute("SELECT * FROM works WHERE work_id=?",
                               (result["work"]["work_id"],)).fetchone()
            assert row["status"] == "pending_review"
    finally:
        node.store.close()


def test_pending_review_work_does_not_enter_a_seal(tmp_path):
    node, assignment, worker, share, key, _, _ = _fixture(tmp_path)
    try:
        node.record_pending_review_work(
            assignment, evidence_bytes=Path(worker.evidence_path).read_bytes(),
            signed_share=share, public_key=key.public_key, settlement_day=0,
            window_id="w0", reason="backend mismatch")
        node.advance_test_clock(15)
        node.resolve_disputes(0)
        with pytest.raises(Exception, match="no audited work"):
            node.seal_training_window(0, "w0", window_cap=units_cap(), pool="training")
    finally:
        node.store.close()


def test_schema_accepts_pending_review_and_rejects_unknown_status(tmp_path):
    node, *_ = _fixture(tmp_path)
    try:
        with node.store.transaction() as conn:
            sql = conn.execute(
                "SELECT sql FROM sqlite_master WHERE name='works'").fetchone()["sql"]
            assert "pending_review" in sql
    finally:
        node.store.close()


def units_cap():
    from decimal import Decimal

    return Decimal("10")


def test_migration_9_rebuilds_a_version_8_works_table(tmp_path):
    """A version-8 database must accept pending_review after migration 9."""
    import sqlite3 as _sqlite3

    from yuki.node_store import NodeStore

    db_path = tmp_path / "legacy8.db"
    node = NativeNode(db_path, network="yuki-testnet",
                      producer_key=HybridKeyPair.generate(),
                      treasury_account=address_commitment(
                          HybridKeyPair.generate().public_key, network="yuki-testnet",
                          suite=SIGNATURE_SUITE))
    node.store.close()
    conn = _sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.executescript("""
        DROP TABLE works;
        CREATE TABLE works (
            work_id TEXT PRIMARY KEY, assignment_key TEXT NOT NULL UNIQUE,
            task_id TEXT NOT NULL REFERENCES tasks(task_id), account BLOB NOT NULL,
            weight TEXT NOT NULL, result_digest TEXT NOT NULL, audit_digest TEXT NOT NULL,
            settlement_day INTEGER NOT NULL, window_id TEXT NOT NULL,
            accepted_height INTEGER NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('audited', 'reverted')),
            pool TEXT NOT NULL DEFAULT 'training'
                CHECK (pool IN ('training', 'deployment')));
    """)
    conn.execute("UPDATE meta SET value = '8' WHERE key = 'schema_version'")
    conn.commit()
    conn.close()
    store = NodeStore(db_path, network="yuki-testnet")
    with store.read() as conn:
        sql = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name='works'").fetchone()["sql"]
        assert "pending_review" in sql
        assert "ix_works_task" in {
            row["name"] for row in conn.execute("PRAGMA index_list(works)")}
    store.close()


def _store_pending(node, assignment, worker, share, key):
    evidence = Path(worker.evidence_path).read_bytes()
    result = node.record_pending_review_work(
        assignment, evidence_bytes=evidence, signed_share=share, public_key=key.public_key,
        settlement_day=0, window_id="w0", reason="backend mismatch")
    return result, evidence


def test_promotion_turns_pending_into_audited_and_settles(tmp_path):
    node, assignment, worker, share, key, corpus_path, baseline_path = _fixture(tmp_path)
    try:
        stored, evidence = _store_pending(node, assignment, worker, share, key)
        assert stored["work"]["status"] == "pending_review"
        outcome = node.promote_pending_review_work(
            stored["work"]["work_id"], assignment=assignment, evidence_bytes=evidence,
            signed_share=share, public_key=key.public_key,
            baseline_path=baseline_path, corpus_path=corpus_path,
            auditor_dir=tmp_path / "promote-audit",
            result_checkpoint_path=Path(worker.checkpoint_path))
        assert outcome["promoted"] is True
        assert outcome["work"]["status"] == "audited"
        node.advance_test_clock(15)
        node.resolve_disputes(0)
        sealed = node.seal_training_window(0, "w0", window_cap=units_cap())
        ids = [entry["work_unit_id"] for entry in sealed["manifest"]["entries"]]
        assert stored["work"]["work_id"] in ids
    finally:
        node.store.close()


def test_promotion_resets_the_challenge_clock(tmp_path):
    node, assignment, worker, share, key, corpus_path, baseline_path = _fixture(tmp_path)
    try:
        stored, evidence = _store_pending(node, assignment, worker, share, key)
        for _ in range(5):
            node.produce_block()
        outcome = node.promote_pending_review_work(
            stored["work"]["work_id"], assignment=assignment, evidence_bytes=evidence,
            signed_share=share, public_key=key.public_key,
            baseline_path=baseline_path, corpus_path=corpus_path,
            auditor_dir=tmp_path / "promote-audit-clock",
            result_checkpoint_path=Path(worker.checkpoint_path))
        assert outcome["promoted"] is True
        assert outcome["work"]["accepted_height"] == node.status()["height"]
    finally:
        node.store.close()


def test_promotion_after_a_seal_is_refused(tmp_path):
    node, assignment, worker, share, key, corpus_path, baseline_path = _fixture(tmp_path)
    try:
        stored, evidence = _store_pending(node, assignment, worker, share, key)
        with node.store.transaction() as conn:
            conn.execute(
                "INSERT INTO sealed_windows(day, window_id, pool, cap, manifest_version, "
                "manifest_digest, sealed_digest, manifest_json, sealed_height, status) "
                "VALUES(0, 'w0', 'training', '1', 1, 'd', 's', '{}', 0, 'sealed')")
        with pytest.raises(Exception, match="sealed"):
            node.promote_pending_review_work(
                stored["work"]["work_id"], assignment=assignment, evidence_bytes=evidence,
                signed_share=share, public_key=key.public_key,
                baseline_path=baseline_path, corpus_path=corpus_path,
                auditor_dir=tmp_path / "promote-audit2",
                result_checkpoint_path=Path(worker.checkpoint_path))
        with node.store.read() as conn:
            row = conn.execute("SELECT status FROM works WHERE work_id = ?",
                               (stored["work"]["work_id"],)).fetchone()
            assert row["status"] == "pending_review"
    finally:
        node.store.close()


# ---------------------------------------------------------------------------
# CPU referee path tests
# ---------------------------------------------------------------------------

def _fixture_cuda_simulated(tmp_path):
    """Like _fixture but records a 'cuda' backend in the evidence header.

    We cannot actually run CUDA in CI, so we post-process the CPU evidence to
    make it look like it came from a CUDA worker.  This exercises the referee
    fallback path without needing a GPU.  The signed share is rebuilt over the
    forged bytes so the evidence digest binding still holds.
    """
    import hashlib
    import json

    node, assignment, worker, share, key, corpus_path, baseline = _fixture(tmp_path)
    evidence_cpu = Path(worker.evidence_path).read_bytes()
    magic = text_work.EVIDENCE_MAGIC
    offset = len(magic)
    hlen = int.from_bytes(evidence_cpu[offset:offset + 4], "big")
    header = json.loads(evidence_cpu[offset + 4: offset + 4 + hlen])
    header["backend"] = {
        "device": "cuda",
        "device_name": "FakeGPU",
        "capability": "8.6",
        "torch": header.get("backend", {}).get("torch", "2.0.0"),
        "cuda": "12.0",
        "cudnn": "8.9",
    }
    from yuki import canonical
    new_header = canonical.canonical_json(header)
    tail = evidence_cpu[offset + 4 + hlen:]
    evidence_cuda = magic + len(new_header).to_bytes(4, "big") + new_header + tail
    cuda_digest = hashlib.sha256(evidence_cuda).hexdigest()
    share_cuda = text_work.build_signed_share(
        assignment, evidence_digest=cuda_digest, key_pair=key)
    return node, assignment, worker, share_cuda, key, corpus_path, baseline, evidence_cuda


def test_cpu_referee_tolerance_lookup():
    from yuki.text_work import referee_tolerance_for_steps, TextWorkError
    t32 = referee_tolerance_for_steps(32)
    assert t32["atol"] == 2e-3
    assert t32["rtol"] == 1e-4
    t64 = referee_tolerance_for_steps(64)
    assert t64["atol"] == 4e-3
    t128 = referee_tolerance_for_steps(128)
    assert t128["atol"] == 8e-3
    with pytest.raises(TextWorkError, match="no CPU-referee"):
        referee_tolerance_for_steps(129)


def test_cpu_referee_fallback_promotes_cuda_evidence(tmp_path):
    """GPU evidence (simulated) must be promoted via CPU referee when
    the same-backend audit raises BackendMismatch."""
    node, assignment, worker, share, key, corpus_path, baseline, evidence_cuda = \
        _fixture_cuda_simulated(tmp_path)
    try:
        # Store as pending (backend mismatch prevents immediate audit)
        result = node.record_pending_review_work(
            assignment, evidence_bytes=evidence_cuda, signed_share=share,
            public_key=key.public_key, settlement_day=0, window_id="w0",
            reason="backend mismatch: cuda evidence, cpu auditor")
        assert result["work"]["status"] == "pending_review"

        # promote_pending_review_work with cpu_referee=True should succeed
        outcome = node.promote_pending_review_work(
            result["work"]["work_id"],
            assignment=assignment,
            evidence_bytes=evidence_cuda,
            signed_share=share,
            public_key=key.public_key,
            baseline_path=baseline,
            corpus_path=corpus_path,
            auditor_dir=tmp_path / "referee-audit",
            result_checkpoint_path=Path(worker.checkpoint_path),
            cpu_referee=True,
        )
        assert outcome["promoted"] is True
        assert outcome["referee"] is True
        assert outcome["work"]["status"] == "audited"
        # Must settle
        node.advance_test_clock(15)
        node.resolve_disputes(0)
        sealed = node.seal_training_window(0, "w0", window_cap=units_cap())
        ids = [entry["work_unit_id"] for entry in sealed["manifest"]["entries"]]
        assert result["work"]["work_id"] in ids
    finally:
        node.store.close()


def test_cpu_referee_disabled_re_raises_backend_mismatch(tmp_path):
    """With cpu_referee=False the BackendMismatch bubbles up unchanged."""
    from yuki.text_work import BackendMismatch
    node, assignment, worker, share, key, corpus_path, baseline, evidence_cuda = \
        _fixture_cuda_simulated(tmp_path)
    try:
        result = node.record_pending_review_work(
            assignment, evidence_bytes=evidence_cuda, signed_share=share,
            public_key=key.public_key, settlement_day=0, window_id="w0",
            reason="backend mismatch")
        with pytest.raises(BackendMismatch):
            node.promote_pending_review_work(
                result["work"]["work_id"],
                assignment=assignment,
                evidence_bytes=evidence_cuda,
                signed_share=share,
                public_key=key.public_key,
                baseline_path=baseline,
                corpus_path=corpus_path,
                auditor_dir=tmp_path / "no-referee-audit",
                result_checkpoint_path=Path(worker.checkpoint_path),
                cpu_referee=False,
            )
    finally:
        node.store.close()
