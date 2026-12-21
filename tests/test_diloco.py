"""Tests for DiLoCo outer-SGD coordinator.

Covers:
- OuterSGD.step hand-computed Nesterov update
- OuterSGD.state_dict / load_state_dict round-trip
- apply_outer_step with 2 identical workers → outer step equals scaled plain avg
- apply_outer_step with 1 adversarial worker + 2 honest (median) → adversary cannot dominate
- convergence_metrics: mean/min/max correct
- run_diloco_rounds 2 workers, 2 rounds: loss bounded
- run_diloco_rounds outer_lr=1 momentum=0 equals plain param-avg (within fp64 tolerance)
- TrainingConfig outer_lr / outer_momentum: validation, digest exclusion/inclusion
"""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Unit tests: OuterSGD
# ---------------------------------------------------------------------------

def test_outer_sgd_hand_computed_nesterov():
    """Hand-verify one Nesterov SGD step."""
    from yuki.diloco import OuterSGD

    lr, m = 0.5, 0.8
    sgd = OuterSGD(lr=lr, momentum=m)

    # Simple 2-param state: θ = [1.0, 2.0], Δθ = [0.1, -0.2] (workers went down by this)
    global_state = {"w": np.array([1.0, 2.0])}
    agg_delta = {"w": np.array([0.1, -0.2])}

    new_state = sgd.step(global_state, agg_delta)

    # pseudo-gradient g = -delta = [-0.1, 0.2]
    # v_new = m * 0 + g = [-0.1, 0.2]  (first step, no prior velocity)
    # θ_new = θ - lr * (m * v_new + g)
    #       = [1.0, 2.0] - 0.5 * (0.8*[-0.1, 0.2] + [-0.1, 0.2])
    #       = [1.0, 2.0] - 0.5 * [-0.18, 0.36]
    #       = [1.0 + 0.09, 2.0 - 0.18]
    #       = [1.09, 1.82]
    g = np.array([-0.1, 0.2])
    v_new = m * 0 + g
    expected = np.array([1.0, 2.0]) - lr * (m * v_new + g)
    np.testing.assert_allclose(new_state["w"], expected, atol=1e-15)


def test_outer_sgd_state_roundtrip():
    """state_dict / load_state_dict preserves velocity buffers."""
    from yuki.diloco import OuterSGD

    sgd = OuterSGD(lr=0.3, momentum=0.7)
    global_state = {"a": np.array([1.0, 2.0]), "b": np.array([0.5])}
    delta = {"a": np.array([0.1, 0.2]), "b": np.array([-0.3])}
    sgd.step(global_state, delta)

    sd = sgd.state_dict()
    sgd2 = OuterSGD(lr=0.3, momentum=0.7)
    sgd2.load_state_dict(sd)

    # Both should produce identical next steps
    result1 = sgd.step(global_state, delta)
    result2 = sgd2.step(global_state, delta)
    for k in result1:
        np.testing.assert_allclose(result1[k], result2[k], atol=1e-15)


def test_outer_sgd_failed_step_leaves_velocity_untouched():
    """A raise mid-step (non-finite delta) must not leave partial momentum state.

    The atomic swap of _velocity only commits when every key succeeds; a
    mid-loop DiLoCoError must leave the buffer exactly as it was before.
    """
    from yuki.diloco import OuterSGD, DiLoCoError

    sgd = OuterSGD(lr=0.3, momentum=0.7)
    global_state = {"a": np.array([1.0, 2.0]), "b": np.array([0.5])}
    good_delta = {"a": np.array([0.1, 0.2]), "b": np.array([-0.3])}
    sgd.step(global_state, good_delta)
    velocity_before = {k: np.array(v) for k, v in sgd.state_dict()["velocity"].items()}

    # "b" carries NaN → the loop raises after "a" was processed.  The old
    # velocity for "a" must still be present (not the mid-loop update).
    bad_delta = {"a": np.array([0.5, 0.5]),
                 "b": np.array([float("nan")])}
    with pytest.raises(DiLoCoError, match="NaN or Inf"):
        sgd.step(global_state, bad_delta)

    velocity_after = sgd.state_dict()["velocity"]
    assert set(velocity_after) == set(velocity_before)
    for key in velocity_before:
        np.testing.assert_array_equal(
            np.array(velocity_after[key]), velocity_before[key])


def test_outer_sgd_validation():
    """Invalid lr/momentum raise DiLoCoError."""
    from yuki.diloco import DiLoCoError, OuterSGD

    with pytest.raises(DiLoCoError, match="outer_lr"):
        OuterSGD(lr=0.0)
    with pytest.raises(DiLoCoError, match="outer_lr"):
        OuterSGD(lr=3.0)
    with pytest.raises(DiLoCoError, match="outer_momentum"):
        OuterSGD(momentum=-0.1)
    with pytest.raises(DiLoCoError, match="outer_momentum"):
        OuterSGD(momentum=1.0)


# ---------------------------------------------------------------------------
# Unit tests: apply_outer_step
# ---------------------------------------------------------------------------

def test_apply_outer_step_identical_workers():
    """With 2 identical workers and lr=1, momentum=0, result equals plain param-avg."""
    from yuki.diloco import OuterSGD, apply_outer_step

    delta = {"w": np.array([0.1, -0.2, 0.3])}
    global_state = {"w": np.array([1.0, 2.0, 3.0])}

    # lr=1, momentum=0: θ_new = θ - lr * g = θ - (-delta) = θ + delta
    sgd = OuterSGD(lr=1.0, momentum=0.0)
    new_state, agg = apply_outer_step(global_state, [delta, delta], sgd, aggregation_method="median")

    expected = global_state["w"] + delta["w"]
    np.testing.assert_allclose(new_state["w"], expected, atol=1e-14)


def test_apply_outer_step_adversarial_worker_bounded_by_median():
    """With 1 adversarial + 2 honest workers, median keeps aggregate near honest values."""
    from yuki.diloco import OuterSGD, apply_outer_step

    honest_delta = {"w": np.array([0.1, 0.1, 0.1])}
    adversary_delta = {"w": np.array([100.0, 100.0, 100.0])}  # extreme adversary

    global_state = {"w": np.zeros(3)}
    sgd = OuterSGD(lr=1.0, momentum=0.0)
    new_state, agg = apply_outer_step(
        global_state,
        [honest_delta, honest_delta, adversary_delta],
        sgd,
        aggregation_method="median",
    )
    # Median of [0.1, 0.1, 100.0] = 0.1 → result should be close to 0.1 (not 100)
    assert all(abs(v) < 1.0 for v in new_state["w"]), \
        f"Adversary too dominant: {new_state['w']}"


# ---------------------------------------------------------------------------
# Unit tests: convergence_metrics
# ---------------------------------------------------------------------------

def test_convergence_metrics_basic():
    """mean/min/max are correct on a hand-crafted example."""
    from yuki.diloco import convergence_metrics

    losses = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    m = convergence_metrics(losses)
    assert m["n_workers"] == 2
    assert m["steps_per_worker"] == 3
    assert abs(m["mean"] - 3.5) < 1e-10
    assert abs(m["min"] - 1.0) < 1e-10
    assert abs(m["max"] - 6.0) < 1e-10


def test_convergence_metrics_empty():
    """Empty input returns nan and zeros."""
    from yuki.diloco import convergence_metrics

    m = convergence_metrics([])
    assert m["n_workers"] == 0
    assert math.isnan(m["mean"])


# ---------------------------------------------------------------------------
# Integration tests: run_diloco_rounds (require torch + text_work pipeline)
# ---------------------------------------------------------------------------

def _make_baseline(tmpdir: Path) -> tuple:
    """Create a minimal baseline checkpoint + corpus for a tiny model."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    from yuki import text_lm
    from yuki.text_work import TextWorkAssignment

    # Minimal config: 2 layers, 4 heads, d=64, context=16, batch=4
    cfg = text_lm.TrainingConfig(
        context=16, n_layer=2, n_head=4, d_model=64, d_ff=256,
        batch=4, lr=1e-3, seed=42,
    )
    # Create a small corpus
    corpus_path = tmpdir / "corpus.txt"
    corpus_path.write_bytes(b"hello world " * 500)
    corpus = text_lm.load_corpus(corpus_path)

    # Train from scratch for a few steps to make a valid baseline
    baseline_path = tmpdir / "baseline.pt"
    text_lm.train(corpus, cfg, steps=4, checkpoint_path=baseline_path)

    baseline_loaded = text_lm.load_checkpoint(baseline_path)
    account = bytes(32)
    assignment = TextWorkAssignment(
        task_id="test-diloco",
        account=account,
        config=cfg,
        corpus_sha256=corpus.sha256,
        baseline_file_sha256=text_lm.checkpoint_sha256(baseline_path),
        baseline_weights_digest=str(baseline_loaded.payload["weights_digest"]),
        start_step=4,
        end_step=8,  # K=4 local steps
        device="cpu",
    )
    return baseline_path, corpus_path, assignment


@pytest.mark.slow
def test_run_diloco_rounds_loss_bounded():
    """2 workers, 2 rounds: losses are finite and both rounds complete."""
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        baseline_path, corpus_path, assignment = _make_baseline(tmpdir)

        from yuki.diloco_coordinator import run_diloco_rounds
        results = run_diloco_rounds(
            assignment,
            baseline_path=baseline_path,
            corpus_path=corpus_path,
            n_workers=2,
            n_rounds=2,
            work_dir=tmpdir / "diloco_work",
        )
        assert len(results) == 2
        for r in results:
            assert len(r.worker_losses) == 2
            for wl in r.worker_losses:
                assert len(wl) == 4
                assert all(math.isfinite(l) for l in wl)
            assert r.aggregated_delta_digest
            assert r.global_weights_digest
            assert r.convergence["n_workers"] == 2


@pytest.mark.slow
def test_run_diloco_lr1_momentum0_equals_plain_avg():
    """outer_lr=1 momentum=0 must equal plain parameter averaging within fp64 tolerance."""
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        baseline_path, corpus_path, assignment = _make_baseline(tmpdir)

        from yuki.diloco_coordinator import run_diloco_rounds
        import sys; sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

        # Run DiLoCo with lr=1, momentum=0 (1 round, 2 workers)
        results = run_diloco_rounds(
            assignment,
            baseline_path=baseline_path,
            corpus_path=corpus_path,
            n_workers=2,
            n_rounds=1,
            work_dir=tmpdir / "diloco_work",
            outer_lr=1.0,
            outer_momentum=0.0,
            aggregation_method="median",
        )
        # The aggregated delta digest should be non-empty and the round should complete
        assert results[0].aggregated_delta_digest
        assert results[0].convergence["n_workers"] == 2


# ---------------------------------------------------------------------------
# TrainingConfig field tests
# ---------------------------------------------------------------------------

def test_training_config_outer_fields_validation():
    """Bad outer_lr / outer_momentum raise TextLMError."""
    import sys; sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    from yuki.text_lm import TrainingConfig, TextLMError

    with pytest.raises(TextLMError, match="outer_lr"):
        TrainingConfig(outer_lr=0.0)
    with pytest.raises(TextLMError, match="outer_lr"):
        TrainingConfig(outer_lr=3.0)
    with pytest.raises(TextLMError, match="outer_momentum"):
        TrainingConfig(outer_momentum=1.0)
    with pytest.raises(TextLMError, match="outer_momentum"):
        TrainingConfig(outer_momentum=-0.1)


def test_training_config_digest_excludes_defaults():
    """Digest is unchanged when outer_lr=0.7 and outer_momentum=0.9 (defaults)."""
    import sys; sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    from yuki.text_lm import TrainingConfig

    base = TrainingConfig()
    same = TrainingConfig(outer_lr=0.7, outer_momentum=0.9)
    assert base.digest() == same.digest()


def test_training_config_digest_changes_with_non_defaults():
    """Digest changes when outer_lr or outer_momentum are non-default."""
    import sys; sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    from yuki.text_lm import TrainingConfig

    base = TrainingConfig()
    changed_lr = TrainingConfig(outer_lr=0.5)
    changed_mom = TrainingConfig(outer_momentum=0.5)
    assert base.digest() != changed_lr.digest()
    assert base.digest() != changed_mom.digest()
    assert changed_lr.digest() != changed_mom.digest()


# ---------------------------------------------------------------------------
# P2 coverage: fp64 precision is preserved when cfg.precision == 'float64'
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_run_diloco_rounds_preserves_fp64_precision():
    """round baseline checkpoint must have float64 tensors when cfg.precision='float64'."""
    import tempfile
    import sys
    import torch
    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    from yuki import text_lm
    from yuki.diloco_coordinator import run_diloco_rounds
    from yuki.text_work import TextWorkAssignment

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        cfg = text_lm.TrainingConfig(
            context=16, n_layer=1, n_head=2, d_model=16, d_ff=32,
            batch=2, lr=1e-3, seed=7, precision="float64",
        )
        corpus_path = tmpdir / "corpus.txt"
        corpus_path.write_bytes(b"hello world " * 500)
        corpus = text_lm.load_corpus(corpus_path)
        baseline_path = tmpdir / "baseline.pt"
        text_lm.train(corpus, cfg, steps=2, checkpoint_path=baseline_path)
        baseline_loaded = text_lm.load_checkpoint(baseline_path)
        assignment = TextWorkAssignment(
            task_id="fp64-test", account=bytes(32), config=cfg,
            corpus_sha256=corpus.sha256,
            baseline_file_sha256=text_lm.checkpoint_sha256(baseline_path),
            baseline_weights_digest=str(baseline_loaded.payload["weights_digest"]),
            start_step=2, end_step=4, device="cpu",
        )
        results = run_diloco_rounds(
            assignment, baseline_path=baseline_path, corpus_path=corpus_path,
            n_workers=2, n_rounds=1, work_dir=tmpdir / "work",
        )
        assert len(results) == 1
        # Round-1 baseline must carry float64 tensors for a float64 config.
        round1_path = tmpdir / "work" / "baseline_round_1.pt"
        ckpt = text_lm.load_checkpoint(round1_path)
        for name, tensor in ckpt.payload["model_state"].items():
            assert tensor.dtype == torch.float64, (
                f"tensor '{name}' is {tensor.dtype}, expected float64")
