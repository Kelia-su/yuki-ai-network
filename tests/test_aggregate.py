"""Tests for src/yuki/aggregate.py — coordinate-wise BFT delta aggregation."""
import os

import numpy as np
import pytest

from yuki.aggregate import (
    AggregationError,
    aggregate,
    aggregate_median,
    aggregate_trimmed_mean,
)


def _d(a, b, c):
    """Helper: build a minimal delta dict with one tensor of three values."""
    return {"w": np.array([a, b, c], dtype=np.float32)}


# ---------------------------------------------------------------------------
# 1. median of 3 dicts — hand-computed
# ---------------------------------------------------------------------------

def test_median_three_dicts_hand_computed():
    deltas = [
        {"w": np.array([1.0, 10.0, 3.0], dtype=np.float32)},
        {"w": np.array([2.0, 11.0, 2.0], dtype=np.float32)},
        {"w": np.array([3.0, 12.0, 1.0], dtype=np.float32)},
    ]
    result = aggregate_median(deltas)
    # coordinate-wise median: [2, 11, 2]
    np.testing.assert_array_almost_equal(result["w"], [2.0, 11.0, 2.0])


# ---------------------------------------------------------------------------
# 2. adversarial worker — cannot displace median by more than expected
# ---------------------------------------------------------------------------

def test_adversarial_worker_bounded():
    honest1 = {"w": np.array([1.0, 1.0, 1.0], dtype=np.float32)}
    honest2 = {"w": np.array([1.0, 1.0, 1.0], dtype=np.float32)}
    adversary = {"w": np.array([1000.0, 1000.0, 1000.0], dtype=np.float32)}
    result = aggregate_median([honest1, honest2, adversary])
    # With 2 honest + 1 adversary, median equals the honest value at every coord
    np.testing.assert_array_almost_equal(result["w"], [1.0, 1.0, 1.0])


# ---------------------------------------------------------------------------
# 3. trimmed_mean trim=0.3 matches hand-computed value
# ---------------------------------------------------------------------------

def test_trimmed_mean_trim03():
    # 5 workers, trim=0.3 → floor(0.3*5)=1 dropped from each end → keep 3
    deltas = [{"w": np.array([float(i)], dtype=np.float32)} for i in [1, 2, 3, 4, 100]]
    result = aggregate_trimmed_mean(deltas, trim=0.3)
    # sorted: [1,2,3,4,100]; drop 1 from each end → [2,3,4]; mean=3.0
    np.testing.assert_allclose(result["w"], [3.0], rtol=1e-5)


# ---------------------------------------------------------------------------
# 4. trimmed_mean trim=0.5 raises AggregationError (boundary)
# ---------------------------------------------------------------------------

def test_trimmed_mean_half_raises():
    with pytest.raises(AggregationError, match="trim must be in"):
        aggregate_trimmed_mean([_d(1, 2, 3), _d(4, 5, 6)], trim=0.5)


# ---------------------------------------------------------------------------
# 5. mismatched keys raises AggregationError
# ---------------------------------------------------------------------------

def test_mismatched_keys_raises():
    d1 = {"w": np.array([1.0], dtype=np.float32)}
    d2 = {"v": np.array([1.0], dtype=np.float32)}
    with pytest.raises(AggregationError, match="keys"):
        aggregate_median([d1, d2])


# ---------------------------------------------------------------------------
# 6. mismatched shapes raises AggregationError
# ---------------------------------------------------------------------------

def test_mismatched_shapes_raises():
    d1 = {"w": np.array([1.0, 2.0], dtype=np.float32)}
    d2 = {"w": np.array([1.0, 2.0, 3.0], dtype=np.float32)}
    with pytest.raises(AggregationError, match="shape"):
        aggregate_median([d1, d2])


# ---------------------------------------------------------------------------
# 7. single-delta identity
# ---------------------------------------------------------------------------

def test_single_delta_identity_median():
    d = {"w": np.array([3.14, 2.71], dtype=np.float32),
         "b": np.array([1.0], dtype=np.float32)}
    result = aggregate([d])
    for k in d:
        np.testing.assert_array_equal(result[k], d[k])


def test_single_delta_identity_trimmed_mean():
    d = {"w": np.array([9.9], dtype=np.float32)}
    result = aggregate([d], method="trimmed_mean")
    np.testing.assert_array_equal(result["w"], d["w"])


# ---------------------------------------------------------------------------
# 8. deterministic — two calls produce identical results
# ---------------------------------------------------------------------------

def test_deterministic():
    rng = np.random.default_rng(42)
    deltas = [
        {"w": rng.standard_normal(10).astype(np.float32),
         "b": rng.standard_normal(4).astype(np.float32)}
        for _ in range(5)
    ]
    r1 = aggregate_median(deltas)
    r2 = aggregate_median(deltas)
    for k in r1:
        np.testing.assert_array_equal(r1[k], r2[k])


# ---------------------------------------------------------------------------
# 9. aggregate() dispatcher — env override
# ---------------------------------------------------------------------------

def test_dispatcher_env_method(monkeypatch):
    monkeypatch.setenv("YUKI_AGGREGATION_METHOD", "trimmed_mean")
    monkeypatch.setenv("YUKI_AGGREGATION_TRIM", "0.1")
    deltas = [_d(1.0, 2.0, 3.0), _d(4.0, 5.0, 6.0), _d(7.0, 8.0, 9.0)]
    result = aggregate(deltas)
    # trimmed_mean with trim=0.1, 3 workers: floor(0.3)=0 → plain mean
    expected = np.array([4.0, 5.0, 6.0], dtype=np.float32)
    np.testing.assert_allclose(result["w"], expected, rtol=1e-5)
    monkeypatch.delenv("YUKI_AGGREGATION_METHOD")
    monkeypatch.delenv("YUKI_AGGREGATION_TRIM")


def test_dispatcher_unknown_method_raises():
    with pytest.raises(AggregationError, match="unknown aggregation method"):
        aggregate([_d(1, 2, 3)], method="bogus")


# ---------------------------------------------------------------------------
# 10. trimmed_mean trim=0 is plain mean
# ---------------------------------------------------------------------------

def test_trimmed_mean_zero_trim_is_mean():
    deltas = [
        {"w": np.array([2.0, 4.0], dtype=np.float32)},
        {"w": np.array([4.0, 8.0], dtype=np.float32)},
    ]
    result = aggregate_trimmed_mean(deltas, trim=0.0)
    np.testing.assert_allclose(result["w"], [3.0, 6.0], rtol=1e-5)
