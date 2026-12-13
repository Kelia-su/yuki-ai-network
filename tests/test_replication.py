"""Replication: identical segments agree within tolerance, a skip or tamper does not."""
from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from yuki import text_lm, text_work
from yuki.replication import ReplicationError, compare_replicas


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
    assignment = text_work.TextWorkAssignment(
        task_id="replication", account=bytes.fromhex("11" * 32), config=cfg,
        corpus_sha256=corpus.sha256,
        baseline_file_sha256=text_lm.checkpoint_sha256(baseline),
        baseline_weights_digest=str(loaded.payload["weights_digest"]),
        start_step=1, end_step=2)
    worker = text_work.run_worker_segment(
        assignment, baseline_path=baseline, corpus_path=corpus_path,
        work_dir=tmp_path / "worker")
    header, delta = text_work.parse_evidence(Path(worker.evidence_path).read_bytes())
    return assignment, header, delta, worker


def _encode(assignment, header, delta):
    return text_work.encode_evidence(
        assignment, delta=delta,
        result_checkpoint_sha256=str(header["result_checkpoint_sha256"]),
        losses=[float(value) for value in header["losses"]])


def test_identical_replicas_agree(tmp_path):
    assignment, header, delta, _ = _fixture(tmp_path)
    evidence = _encode(assignment, header, delta)
    verdict = compare_replicas([evidence, evidence])
    assert verdict.agree is True
    assert verdict.worst_abs == 0.0
    assert verdict.replicas == 2


def test_tiny_cross_device_noise_agrees(tmp_path):
    assignment, header, delta, _ = _fixture(tmp_path)
    name = sorted(delta)[0]
    noisy = {key: value.copy() for key, value in delta.items()}
    noisy[name] = noisy[name] + 1e-6
    verdict = compare_replicas(
        [_encode(assignment, header, delta), _encode(assignment, header, noisy)],
        atol=1e-4)
    assert verdict.agree is True
    assert 0.0 < verdict.worst_abs <= 1e-4


def test_skipped_step_sized_change_disagrees(tmp_path):
    assignment, header, delta, _ = _fixture(tmp_path)
    name = sorted(delta)[0]
    tampered = {key: value.copy() for key, value in delta.items()}
    tampered[name] = tampered[name] + 6.4e-4   # measured one-step signal at 32 steps
    verdict = compare_replicas(
        [_encode(assignment, header, delta), _encode(assignment, header, tampered)],
        atol=1e-4)
    assert verdict.agree is False
    assert verdict.worst_abs > 1e-4


def test_three_replicas_identify_the_outlier(tmp_path):
    assignment, header, delta, _ = _fixture(tmp_path)
    name = sorted(delta)[0]
    tampered = {key: value.copy() for key, value in delta.items()}
    tampered[name] = tampered[name] + 6.4e-4
    evidence = _encode(assignment, header, delta)
    verdict = compare_replicas(
        [evidence, evidence, _encode(assignment, header, tampered)], atol=1e-4)
    assert verdict.agree is False
    assert verdict.outlier == 2


def test_different_assignments_are_rejected(tmp_path):
    assignment, header, delta, _ = _fixture(tmp_path)
    other_task = text_work.TextWorkAssignment(
        task_id="other", account=assignment.account, config=assignment.config,
        corpus_sha256=assignment.corpus_sha256,
        baseline_file_sha256=assignment.baseline_file_sha256,
        baseline_weights_digest=assignment.baseline_weights_digest,
        start_step=assignment.start_step, end_step=assignment.end_step)
    evidence = _encode(assignment, header, delta)
    other = _encode(other_task, header, delta)
    with pytest.raises(ReplicationError, match="different assignments"):
        compare_replicas([evidence, other], by="assignment")
    # Different task ids and accounts still describe the same segment coordinate, which
    # is exactly what replicas look like: same work, different labels.
    verdict = compare_replicas([evidence, other], by="coordinate")
    assert verdict.agree is True


def test_missing_replica_is_rejected(tmp_path):
    assignment, header, delta, _ = _fixture(tmp_path)
    with pytest.raises(ReplicationError, match="at least two"):
        compare_replicas([_encode(assignment, header, delta)])


def test_tolerance_policy_is_calibrated_not_guessed():
    from yuki.replication import ReplicationPolicyError, tolerance_for_steps

    assert tolerance_for_steps(32)["atol"] == 1e-4
    assert tolerance_for_steps(64)["atol"] == 1e-4
    assert tolerance_for_steps(128)["atol"] == 1e-3
    with pytest.raises(ReplicationPolicyError, match="no replicated-segment policy"):
        tolerance_for_steps(512)


def test_three_way_disagreement_is_ambiguous_not_an_outlier(tmp_path):
    assignment, header, delta, _ = _fixture(tmp_path)
    name = sorted(delta)[0]
    plus = {key: value.copy() for key, value in delta.items()}
    minus = {key: value.copy() for key, value in delta.items()}
    plus[name] = plus[name] + 6.4e-4
    minus[name] = minus[name] - 6.4e-4
    verdict = compare_replicas([
        _encode(assignment, header, delta),
        _encode(assignment, header, plus),
        _encode(assignment, header, minus),
    ], atol=1e-4)
    assert verdict.agree is False
    assert verdict.status == "ambiguous"
    assert verdict.outlier is None


def test_worst_abs_is_independent_of_worst_ratio(tmp_path):
    import numpy as np
    assignment, header, delta, _ = _fixture(tmp_path)
    names = sorted(delta)
    ratio_tensor, abs_tensor = names[0], names[1]
    base = {key: value.copy() for key, value in delta.items()}
    tampered = {key: value.copy() for key, value in delta.items()}
    base[abs_tensor] = np.full_like(delta[abs_tensor], 100.001)
    tampered[abs_tensor] = np.full_like(delta[abs_tensor], 100.006)
    tampered[ratio_tensor] = tampered[ratio_tensor] + 0.001
    verdict = compare_replicas(
        [_encode(assignment, header, base),
         _encode(assignment, header, tampered)],
        atol=1e-9, rtol=1.0)
    assert verdict.worst_abs == pytest.approx(0.005, abs=1e-9)
    assert verdict.worst_abs_tensor == abs_tensor
    assert verdict.worst_tensor == ratio_tensor
