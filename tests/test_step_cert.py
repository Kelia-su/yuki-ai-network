"""Step-certificate Merkle tree tests (Gensyn-Verde-style bisection auditing).

Covers:
- leaf construction (step index, batch seed, weights hash)
- StepCertTracker ordering and root stability
- roots_match / divergence detection
- bisect_first_divergence localisation incl. adversarial tamper at each position
- verify_step_inclusion with merkle.audit_path
- run_steps integration: honest worker and auditor produce identical roots;
  a tampered worker produces a different root and bisection finds the exact step
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from yuki import step_cert, text_lm, text_work


def _tiny_config():
    return text_lm.TrainingConfig(
        context=8, n_layer=1, n_head=1, d_model=8, d_ff=16,
        batch=2, eval_batch=2, lr=1e-2, precision="float64", seed=99,
    )


def _fake_state(seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "token.weight": torch.randn(16, 8, generator=g),
        "head.weight": torch.randn(8, 16, generator=g),
    }


# ---------------------------------------------------------------------------
# Leaf construction
# ---------------------------------------------------------------------------

def test_leaf_is_72_bytes_and_fields_roundtrip():
    state = _fake_state(1)
    leaf = step_cert.make_leaf_data(7, [10, 20, 30], state)
    assert len(leaf) == 72
    assert step_cert.step_index_from_leaf(leaf) == 7
    bseed = step_cert.batch_seed_from_leaf(leaf)
    assert len(bseed) == 32
    whash = step_cert.weights_hash_from_leaf(leaf)
    assert len(whash) == 32


def test_leaf_changes_with_step_batch_and_weights():
    state = _fake_state(1)
    base = step_cert.make_leaf_data(5, [1, 2], state)
    assert step_cert.make_leaf_data(6, [1, 2], state) != base
    assert step_cert.make_leaf_data(5, [2, 1], state) != base
    assert step_cert.make_leaf_data(5, [1, 2], _fake_state(2)) != base


def test_leaf_deterministic_across_calls():
    state = _fake_state(3)
    a = step_cert.make_leaf_data(9, [4, 5], state)
    b = step_cert.make_leaf_data(9, [4, 5], state)
    assert a == b


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------

def test_tracker_records_in_order_and_rejects_gaps():
    tracker = step_cert.StepCertTracker(start_step=10)
    state = _fake_state(1)
    tracker.record(10, [1], state)
    tracker.record(11, [1], state)
    with pytest.raises(ValueError):
        tracker.record(13, [1], state)  # skipped step 12
    assert tracker.step_count == 2


def test_tracker_root_is_stable_for_identical_runs():
    def build():
        t = step_cert.StepCertTracker(start_step=0)
        for step in range(5):
            t.record(step, [step, step + 1], _fake_state(step))
        return t.merkle_root(), t.leaf_data_list()
    root_a, leaves_a = build()
    root_b, leaves_b = build()
    assert root_a == root_b
    assert leaves_a == leaves_b


def test_tracker_root_changes_when_any_step_tampers():
    def build(tamper_step=None):
        t = step_cert.StepCertTracker(start_step=0)
        for step in range(5):
            state = _fake_state(step if step != tamper_step else 999)
            t.record(step, [step], state)
        return t.merkle_root(), t.leaf_data_list()
    honest_root, honest_leaves = build()
    for tamper in range(5):
        bad_root, _ = build(tamper_step=tamper)
        assert bad_root != honest_root, f"tampering step {tamper} did not change root"
        _, bad_leaves = build(tamper_step=tamper)
        idx = step_cert.bisect_first_divergence(bad_leaves, honest_leaves)
        assert idx == tamper, f"bisection found {idx}, expected {tamper}"


def test_tracker_empty_raises():
    with pytest.raises(ValueError):
        step_cert.StepCertTracker(start_step=0).merkle_root()


# ---------------------------------------------------------------------------
# Root matching / bisection helpers
# ---------------------------------------------------------------------------

def test_roots_match():
    r1 = bytes(range(32))
    assert step_cert.roots_match(r1, bytes(range(32)))
    assert not step_cert.roots_match(r1, bytes(range(1, 33)))
    with pytest.raises(ValueError):
        step_cert.roots_match(r1, b"short")


def test_bisect_identical_raises():
    leaves = [step_cert.make_leaf_data(i, [i], _fake_state(i)) for i in range(4)]
    with pytest.raises(ValueError):
        step_cert.bisect_first_divergence(leaves, list(leaves))


def test_bisect_length_mismatch_raises():
    leaves = [step_cert.make_leaf_data(i, [i], _fake_state(i)) for i in range(4)]
    with pytest.raises(ValueError):
        step_cert.bisect_first_divergence(leaves, leaves[:3])


def test_bisect_finds_every_single_position():
    n = 8
    base = [step_cert.make_leaf_data(i, [i], _fake_state(i)) for i in range(n)]
    for pos in range(n):
        tampered = list(base)
        tampered[pos] = step_cert.make_leaf_data(pos, [pos], _fake_state(10_000 + pos))
        assert step_cert.bisect_first_divergence(tampered, base) == pos
        assert step_cert.bisect_first_divergence(base, tampered) == pos


def test_bisect_finds_first_when_many_tampered():
    n = 8
    base = [step_cert.make_leaf_data(i, [i], _fake_state(i)) for i in range(n)]
    tampered = list(base)
    for pos in (2, 5, 7):
        tampered[pos] = step_cert.make_leaf_data(pos, [pos], _fake_state(50_000 + pos))
    assert step_cert.bisect_first_divergence(tampered, base) == 2


# ---------------------------------------------------------------------------
# Inclusion proofs
# ---------------------------------------------------------------------------

def test_verify_step_inclusion_roundtrip():
    n = 6
    raw = [step_cert.make_leaf_data(i, [i, i + 1], _fake_state(i)) for i in range(n)]
    hashes = [__import__("yuki.merkle", fromlist=["leaf_hash"]).leaf_hash(r) for r in raw]
    root = __import__("yuki.merkle", fromlist=["root"]).root(hashes)
    for i in range(n):
        path = __import__("yuki.merkle", fromlist=["audit_path"]).audit_path(i, hashes)
        assert step_cert.verify_step_inclusion(
            raw[i], index=i, total_steps=n, path=path, expected_root=root)
        # Wrong leaf data must fail
        assert not step_cert.verify_step_inclusion(
            raw[(i + 1) % n], index=i, total_steps=n, path=path, expected_root=root)


# ---------------------------------------------------------------------------
# run_steps integration: honest worker root == auditor root
# ---------------------------------------------------------------------------

def test_run_steps_produces_identical_step_roots_for_honest_replay(tmp_path):
    cfg = _tiny_config()
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text(("alice followed the rabbit down the hole. " * 8),
                            encoding="utf-8")
    corpus = text_lm.load_corpus(corpus_path)
    baseline = tmp_path / "baseline.pt"
    text_lm.train(corpus, cfg, steps=1, checkpoint_path=baseline, device="cpu")
    loaded = text_lm.load_checkpoint(baseline, expected_config=cfg,
                                     expected_corpus_sha256=corpus.sha256)

    from yuki.text_work import TextWorkAssignment
    assignment = TextWorkAssignment(
        task_id="step-cert-1", account=bytes(range(32)), config=cfg,
        corpus_sha256=corpus.sha256,
        baseline_file_sha256=text_lm.checkpoint_sha256(baseline),
        baseline_weights_digest=loaded.payload["weights_digest"],
        start_step=loaded.step, end_step=loaded.step + 4, device="cpu")

    worker_dir = tmp_path / "worker"
    result = text_work.run_worker_segment(
        assignment, baseline_path=baseline, corpus_path=corpus_path,
        work_dir=worker_dir)

    # The evidence must now carry the step Merkle root.
    evidence_bytes = open(result.evidence_path, "rb").read()
    header, _delta = text_work.parse_evidence(evidence_bytes)
    assert "step_merkle_root" in header
    assert len(header["step_merkle_root"]) == 64

    # An independent auditor replaying the same assignment must produce the
    # same root (same device, same backend, deterministic training).
    auditor_dir = tmp_path / "auditor"
    replay = text_work._execute_fixed_segment(
        assignment, baseline_path=baseline, corpus_path=corpus_path,
        work_dir=auditor_dir)
    assert replay["step_merkle_root"] == result.step_merkle_root_hex()


def test_run_steps_root_differs_when_worker_tampers_step(tmp_path):
    """Dishonest worker with tampered leaf data produces a different root;
    bisection finds the first diverging step."""
    cfg = _tiny_config()
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text(("alice followed the rabbit down the hole. " * 8),
                            encoding="utf-8")
    corpus = text_lm.load_corpus(corpus_path)
    baseline = tmp_path / "baseline.pt"
    text_lm.train(corpus, cfg, steps=1, checkpoint_path=baseline, device="cpu")
    loaded = text_lm.load_checkpoint(baseline, expected_config=cfg,
                                     expected_corpus_sha256=corpus.sha256)

    from yuki.text_work import TextWorkAssignment
    assignment = TextWorkAssignment(
        task_id="step-cert-2", account=bytes(range(32)), config=cfg,
        corpus_sha256=corpus.sha256,
        baseline_file_sha256=text_lm.checkpoint_sha256(baseline),
        baseline_weights_digest=loaded.payload["weights_digest"],
        start_step=loaded.step, end_step=loaded.step + 4, device="cpu")

    honest = text_work._execute_fixed_segment(
        assignment, baseline_path=baseline, corpus_path=corpus_path,
        work_dir=tmp_path / "honest")
    honest_leaves = list(honest["step_leaf_data"])

    # Build dishonest leaf list: same step indices, but fake weights at step 1
    start_idx = step_cert.step_index_from_leaf(honest_leaves[1])
    fake_state = {"w": torch.ones(8, 8) * 777.0}
    dishonest_leaves = list(honest_leaves)
    dishonest_leaves[1] = step_cert.make_leaf_data(start_idx, [1, 2], fake_state)

    from yuki import merkle as mk
    honest_root = mk.root([mk.leaf_hash(ld) for ld in honest_leaves])
    dishonest_root = mk.root([mk.leaf_hash(ld) for ld in dishonest_leaves])
    assert dishonest_root != honest_root

    # Bisection must pinpoint step index 1 as first divergence
    idx = step_cert.bisect_first_divergence(dishonest_leaves, honest_leaves)
    assert idx == 1
