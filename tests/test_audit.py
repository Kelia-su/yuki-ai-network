"""Audit loop: task binding, replay, tolerances and settlement gating."""

from __future__ import annotations

import numpy as np
import pytest

from yuki.audit import (
    AUDITED_PASS,
    AUDIT_FAILED,
    NOT_SAMPLED,
    AuditError,
    Auditor,
    Submission,
    TaskSpec,
    compare,
    delta_digest,
    sampling_probability,
)

ACCOUNT = bytes([3]) * 32


def spec(steps: int = 5) -> TaskSpec:
    return TaskSpec(
        task_id="t1", base_digest="a" * 64, shard_digest="b" * 64,
        data_order="order-v1", code_version="code@1", steps=steps, batch=2,
        optimizer="sgd", seed=7,
    )


def delta(scale: float = 1.0) -> dict[str, np.ndarray]:
    return {"w": np.full((2, 3), 0.1 * scale), "b": np.zeros(3)}


def test_honest_replay_passes():
    s = spec()
    auditor = Auditor()
    auditor.submit(Submission(s.task_id, ACCOUNT, delta(), delta_digest(delta())), s)
    record = auditor.audit(ACCOUNT, s, lambda _spec: delta())
    assert record.status == AUDITED_PASS
    assert record.stats.max_abs == 0.0
    assert len(auditor.settle_eligible()) == 1


def test_global_delta_relative_l2_and_cosine_are_exposed_and_enforced():
    exact = delta(1.0)
    ok, stats, reason = compare(
        exact, delta(1.0), rtol=1e-6, atol=1e-8,
        max_relative_l2=1e-5, min_cosine=0.9999)
    assert ok, reason
    assert stats.relative_l2 == 0.0
    assert stats.cosine == 1.0

    # Within element-wise tolerance, but a uniform 1e-6 scale error is caught
    # by the global Delta-W guard.
    near = delta(1.000001)
    ok, stats, reason = compare(
        near, exact, rtol=1e-6, atol=1e-8,
        max_relative_l2=1e-12, min_cosine=0.9999)
    assert not ok
    assert "relative L2" in reason
    assert stats.relative_l2 > 1e-7


def test_old_weights_with_zero_delta_fail_the_relative_check():
    zero = {"w": np.zeros((2, 3)), "b": np.zeros(3)}
    ok, stats, reason = compare(
        zero, delta(1.0), rtol=1.0, atol=1.0,
        max_relative_l2=1e-5, min_cosine=0.9999)
    assert not ok
    assert "relative L2" in reason
    assert stats.relative_l2 == pytest.approx(1.0)
    assert stats.cosine == pytest.approx(0.0)


def test_fewer_steps_fails_the_audit():
    s = spec()
    auditor = Auditor()
    auditor.submit(Submission(s.task_id, ACCOUNT, delta(0.5), delta_digest(delta(0.5))), s)
    record = auditor.audit(ACCOUNT, s, lambda _spec: delta(1.0))
    assert record.status == AUDIT_FAILED
    assert "outside tolerance" in record.reason
    assert auditor.settle_eligible() == []


def test_not_sampled_is_not_a_pass():
    s = spec()
    auditor = Auditor()
    auditor.submit(Submission(s.task_id, ACCOUNT, delta(), delta_digest(delta())), s)
    record = auditor.mark_not_sampled(ACCOUNT, s)
    assert record.status == NOT_SAMPLED
    assert auditor.settle_eligible() == []


def test_claimed_digest_must_match_parameters():
    s = spec()
    auditor = Auditor()
    with pytest.raises(AuditError):
        auditor.submit(Submission(s.task_id, ACCOUNT, delta(), "0" * 64), s)


def test_duplicate_submission_is_rejected():
    s = spec()
    auditor = Auditor()
    auditor.submit(Submission(s.task_id, ACCOUNT, delta(), delta_digest(delta())), s)
    with pytest.raises(AuditError):
        auditor.submit(Submission(s.task_id, ACCOUNT, delta(), delta_digest(delta())), s)


def test_nan_is_rejected_before_tolerance():
    bad = delta()
    bad["w"][0, 0] = float("nan")
    ok, stats, reason = compare(bad, delta())
    assert not ok and "NaN" in reason


def test_shape_mismatch_is_rejected():
    ok, _stats, reason = compare({"w": np.zeros((2, 3))}, {"w": np.zeros((3, 2))})
    assert not ok and "shape" in reason


def test_element_wise_tolerance_catches_one_large_deviation():
    """A single bad element must fail even though the mean error is tiny."""
    submitted = {"w": np.zeros((100, 100))}
    recomputed = {"w": np.zeros((100, 100))}
    recomputed["w"][5, 5] = 1.0
    ok, stats, _reason = compare(submitted, recomputed, rtol=1e-6, atol=1e-8)
    assert not ok
    assert stats.mean_abs < 1e-3  # mean would have looked fine
    assert stats.max_abs >= 1.0


def test_auditor_failure_goes_to_review_not_guilt():
    s = spec()
    auditor = Auditor()
    auditor.submit(Submission(s.task_id, ACCOUNT, delta(), delta_digest(delta())), s)

    def broken(_spec):
        raise RuntimeError("gpu unavailable")

    record = auditor.audit(ACCOUNT, s, broken)
    assert record.status not in (AUDITED_PASS, AUDIT_FAILED)
    assert "could not recompute" in record.reason


def test_sampling_probability():
    assert sampling_probability(0.1, 20) == pytest.approx(0.878, abs=1e-3)
    assert sampling_probability(1.0, 1) == 1.0


def test_spec_cannot_be_swapped_between_submission_and_audit():
    """Submit an easy 10-step task, audit it as a 1-step task: must be refused."""
    submitted_spec = TaskSpec(task_id="t", base_digest="a" * 64, shard_digest="b" * 64,
                              data_order="o", code_version="c", steps=10, batch=2,
                              optimizer="sgd", seed=1)
    easier_spec = TaskSpec(task_id="t", base_digest="a" * 64, shard_digest="b" * 64,
                           data_order="o", code_version="c", steps=1, batch=2,
                           optimizer="sgd", seed=1)
    auditor = Auditor()
    auditor.submit(Submission("t", ACCOUNT, delta(), delta_digest(delta())), submitted_spec)
    with pytest.raises(AuditError):
        auditor.audit(ACCOUNT, easier_spec, lambda _spec: delta())


def test_mutating_parameters_after_audit_revokes_eligibility():
    s = spec()
    auditor = Auditor()
    submission = Submission(s.task_id, ACCOUNT, delta(), delta_digest(delta()))
    auditor.submit(submission, s)
    auditor.audit(ACCOUNT, s, lambda _spec: delta())
    assert len(auditor.settle_eligible()) == 1

    # A caller holding the same array mutates it after the audit passed.
    submission.delta["w"][0, 0] = 99.0
    assert auditor.settle_eligible() == []
    assert auditor.records()[0].status == "pending_review"
