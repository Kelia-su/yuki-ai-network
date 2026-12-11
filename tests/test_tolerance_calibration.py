from __future__ import annotations

import pytest

from scripts.tolerance_calibration import estimate


def test_higher_noise_dtype_has_smaller_separation():
    fp32 = estimate(dtype="fp32", steps=32, params=1_000_000)
    bf16 = estimate(dtype="bf16", steps=32, params=1_000_000)
    assert bf16["honest_drift_estimate"] > fp32["honest_drift_estimate"]
    assert bf16["separation"] < fp32["separation"]
    assert fp32["measured"] is False


def test_recommended_threshold_stays_below_cheat_signal():
    for dtype in ("fp32", "tf32", "fp16", "bf16"):
        row = estimate(dtype=dtype, steps=32, params=1_000_000)
        assert row["recommended_atol"] <= row["one_step_cheat_estimate"] / 3.0
        assert row["recommended_atol"] > 0


def test_large_model_and_long_segment_can_lose_separation():
    row = estimate(dtype="bf16", steps=128, params=100_000_000)
    assert row["separation"] < 3.0
    assert row["trustworthy_separation"] is False


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        estimate(dtype="int8", steps=32, params=1_000_000)
    with pytest.raises(ValueError):
        estimate(dtype="fp32", steps=0, params=1_000_000)
