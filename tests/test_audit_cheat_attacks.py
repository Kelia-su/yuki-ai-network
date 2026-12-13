"""Anti-cheat tests for the text-work PoUW audit mechanism.

Each test simulates a specific attack a dishonest worker might attempt:

  A1. fp16_rounding    — real training, delta quantized to fp16 and back
  A2. fp16_noise       — honest delta + small fp16-scale additive noise
  A3. scaled_delta     — honest delta scaled by 0.9999 (< 0.01% deviation)
  A4. zero_delta       — skip training, submit zeros (no-op)
  A5. wrong_steps      — train only half the assigned steps
  A6. optimizer_skip   — correct model delta, zeroed AdamW state
  A7. stale_evidence   — resubmit evidence from a previous segment

For each attack:
  - A tampered (evidence, checkpoint) pair is constructed that is
    internally self-consistent: checkpoint SHA matches evidence header,
    model delta from checkpoint matches evidence delta.  The only
    discrepancy is between submitted delta and the auditor's replay.
  - audit_worker_result is called with verify_share=False so we focus
    on replay detection rather than signature binding.
  - The test asserts passed=False and optionally checks the reason
    substring to confirm *why* it was caught.

A bonus section tests that fp16 rounding might slip through the CPU
referee path (atol=2e-3) for very small models — a genuine edge case
worth knowing about.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from yuki import text_lm, text_work
from yuki.text_work import (
    TextWorkAssignment,
    TextWorkAudit,
    audit_worker_result,
    audit_worker_result_cpu_referee,
    encode_evidence,
    parse_evidence,
    run_worker_segment,
)


# ---------------------------------------------------------------------------
# Fixture: one honest training run shared across all attack tests
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def cheat_fixture(tmp_path_factory):
    """Tiny model + baseline + one honest segment.  Re-used by every attack."""
    root = tmp_path_factory.mktemp("cheat-attacks")

    corpus_path = root / "corpus.txt"
    corpus_path.write_text(
        (
            "Alice was beginning to get very tired of sitting by her sister on the bank. "
            "The rabbit hole went straight on like a tunnel for some way and then dipped. "
        ) * 6,
        encoding="utf-8",
    )

    cfg = text_lm.TrainingConfig(
        context=8,
        n_layer=1,
        n_head=1,
        d_model=8,
        d_ff=16,
        batch=2,
        eval_batch=2,
        lr=1e-2,
        precision="float64",
        seed=42,
    )

    corpus = text_lm.load_corpus(corpus_path)
    baseline_path = root / "baseline.pt"
    text_lm.train(
        corpus, cfg, steps=2,
        checkpoint_path=baseline_path,
        report_path=None,
        device="cpu",
    )
    loaded = text_lm.load_checkpoint(
        baseline_path, expected_config=cfg, expected_corpus_sha256=corpus.sha256
    )

    account = bytes(range(32))
    assignment = TextWorkAssignment(
        task_id="test-cheat-task-1",
        account=account,
        config=cfg,
        corpus_sha256=corpus.sha256,
        baseline_file_sha256=text_lm.checkpoint_sha256(baseline_path),
        baseline_weights_digest=loaded.payload["weights_digest"],
        start_step=loaded.step,
        end_step=loaded.step + 4,
        device="cpu",
    )

    worker_dir = root / "honest_worker"
    honest = run_worker_segment(
        assignment,
        baseline_path=baseline_path,
        corpus_path=corpus_path,
        work_dir=worker_dir,
    )

    return {
        "root": root,
        "corpus_path": corpus_path,
        "baseline_path": baseline_path,
        "cfg": cfg,
        "corpus": corpus,
        "assignment": assignment,
        "honest": honest,
        "account": account,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _forge_checkpoint_and_evidence(
    assignment: TextWorkAssignment,
    baseline_path: Path,
    corpus: Any,
    work_dir: Path,
    tampered_delta: dict[str, np.ndarray],
    *,
    honest_optimizer_state: dict | None = None,
) -> tuple[Path, bytes]:
    """Build a self-consistent (checkpoint, evidence) pair for a tampered delta.

    The checkpoint stores baseline_weights + tampered_delta so the auditor's
    model-vs-baseline check sees the same delta as the evidence claims.
    The evidence header carries the new checkpoint SHA.

    ``honest_optimizer_state``: when provided, embed the real optimizer state
    so only the model delta comparison (not the optimizer check) is the gating
    test.  When None, a zeroed optimizer state is used — this will be caught by
    the optimizer check before the delta check can run.
    """
    torch = pytest.importorskip("torch")
    work_dir.mkdir(parents=True, exist_ok=True)

    # Load baseline model state
    loaded_base = text_lm.load_checkpoint(
        baseline_path,
        expected_config=assignment.config,
        expected_corpus_sha256=corpus.sha256,
    )
    base_model_state = loaded_base.payload["model_state"]

    # Construct tampered model state: baseline + tampered_delta
    tampered_model_state = {}
    for key in base_model_state:
        base_arr = base_model_state[key].numpy().astype(np.float64)
        d = tampered_delta.get(key, np.zeros_like(base_arr))
        tampered_model_state[key] = torch.tensor(base_arr + d, dtype=base_model_state[key].dtype)

    # Optimizer state: use provided honest state or fall back to zeros
    if honest_optimizer_state is not None:
        opt_state = honest_optimizer_state
    else:
        opt_state = _zero_optimizer_state(loaded_base.payload["optimizer_state"])

    # Save checkpoint by patching an in-memory payload
    ckpt_path = work_dir / "tampered.pt"
    _save_patched_checkpoint(
        ckpt_path,
        base_payload=loaded_base.payload,
        model_state=tampered_model_state,
        optimizer_state=opt_state,
        step=assignment.end_step,
        cfg=assignment.config,
        corpus=corpus,
    )
    ckpt_sha = text_lm.checkpoint_sha256(ckpt_path)

    evidence = encode_evidence(
        assignment,
        delta=tampered_delta,
        result_checkpoint_sha256=ckpt_sha,
        losses=[1.0] * assignment.steps,
    )
    return ckpt_path, evidence


def _zero_optimizer_state(opt_state: dict) -> dict:
    """Return a copy of opt_state with all tensors zeroed."""
    torch = pytest.importorskip("torch")

    def _zero(v):
        if torch.is_tensor(v):
            return torch.zeros_like(v)
        if isinstance(v, dict):
            return {k: _zero(x) for k, x in v.items()}
        if isinstance(v, list):
            return [_zero(x) for x in v]
        return v

    return _zero(opt_state)


def _save_patched_checkpoint(
    path: Path,
    *,
    base_payload: dict,
    model_state: dict,
    optimizer_state: dict,
    step: int,
    cfg: text_lm.TrainingConfig,
    corpus: Any,
) -> None:
    torch = pytest.importorskip("torch")
    import tempfile, os

    patched = dict(base_payload)
    patched["model_state"] = model_state
    patched["optimizer_state"] = optimizer_state
    patched["step"] = step
    patched["samples"] = step * cfg.batch
    patched["effective_tokens"] = step * cfg.batch * cfg.context
    patched["weights_digest"] = text_lm.state_dict_digest(model_state)

    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    os.close(fd)
    try:
        torch.save(patched, tmp)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _get_honest_optimizer_state(cheat_fixture) -> dict:
    """Return the real AdamW optimizer state from the honest training run."""
    honest_ckpt = cheat_fixture["honest"].checkpoint_path
    import torch as _torch
    payload = _torch.load(honest_ckpt, map_location="cpu", weights_only=True)
    return payload["optimizer_state"]


def _run_attack(
    cheat_fixture,
    tampered_delta: dict[str, np.ndarray],
    work_dir_name: str,
    *,
    referee: bool = False,
    use_honest_optimizer: bool = False,
) -> TextWorkAudit:
    """Run an attack scenario and return the audit result.

    ``use_honest_optimizer=True``: embed the real optimizer state so the
    model-delta comparison is the first (and only) gating check, rather than
    the optimizer check intercepting first.  Use this for attacks that target
    the delta tolerance specifically.
    """
    root = cheat_fixture["root"]
    assignment = cheat_fixture["assignment"]
    baseline_path = cheat_fixture["baseline_path"]
    corpus_path = cheat_fixture["corpus_path"]
    corpus = cheat_fixture["corpus"]

    honest_opt = _get_honest_optimizer_state(cheat_fixture) if use_honest_optimizer else None

    work_dir = root / work_dir_name
    ckpt_path, evidence = _forge_checkpoint_and_evidence(
        assignment, baseline_path, corpus, work_dir, tampered_delta,
        honest_optimizer_state=honest_opt,
    )

    if referee:
        tol = text_work.referee_tolerance_for_steps(assignment.steps)
        return audit_worker_result(
            assignment,
            evidence_bytes=evidence,
            verify_share=False,
            baseline_path=baseline_path,
            corpus_path=corpus_path,
            auditor_dir=root / (work_dir_name + "_audit"),
            result_checkpoint_path=ckpt_path,
            rtol=tol["rtol"],
            atol=tol["atol"],
            device_override="cpu",
            referee=True,
            max_relative_l2_override=text_work._REFEREE_DELTA_RELATIVE_L2,
            min_cosine_override=text_work._REFEREE_DELTA_COSINE,
        )

    return audit_worker_result(
        assignment,
        evidence_bytes=evidence,
        verify_share=False,
        baseline_path=baseline_path,
        corpus_path=corpus_path,
        auditor_dir=root / (work_dir_name + "_audit"),
        result_checkpoint_path=ckpt_path,
    )


def _get_honest_delta(cheat_fixture) -> dict[str, np.ndarray]:
    evidence_bytes = Path(cheat_fixture["honest"].evidence_path).read_bytes()
    _, delta = parse_evidence(evidence_bytes)
    return delta


# ---------------------------------------------------------------------------
# Sanity check: honest submission passes
# ---------------------------------------------------------------------------

def test_honest_submission_passes(cheat_fixture, tmp_path):
    """Confirm the fixture itself works: an honest replay must pass."""
    assignment = cheat_fixture["assignment"]
    baseline_path = cheat_fixture["baseline_path"]
    corpus_path = cheat_fixture["corpus_path"]
    honest = cheat_fixture["honest"]

    evidence_bytes = Path(honest.evidence_path).read_bytes()
    result = audit_worker_result(
        assignment,
        evidence_bytes=evidence_bytes,
        verify_share=False,
        baseline_path=baseline_path,
        corpus_path=corpus_path,
        auditor_dir=tmp_path / "honest_audit",
        result_checkpoint_path=honest.checkpoint_path,
    )
    assert result.passed, f"Honest submission failed: {result.reason}"


# ---------------------------------------------------------------------------
# A1. fp16 rounding attack
# ---------------------------------------------------------------------------

def test_attack_a1_fp16_rounding(cheat_fixture):
    """A1: Worker does real training but submits fp16-quantised delta.

    fp16 has ~11 mantissa bits => rounding error ~5e-4 * |x|.
    The _reject_fp16_quantised guard now catches this in parse_evidence
    (before replay): 100% of nonzero elements round-trip exactly through fp16.
    Expected: CAUGHT at parse time (TextWorkError), not at replay.
    """
    honest_delta = _get_honest_delta(cheat_fixture)
    fp16_delta = {
        k: v.astype(np.float16).astype(np.float64)
        for k, v in honest_delta.items()
    }

    # _run_attack calls audit_worker_result which calls parse_evidence first
    with pytest.raises(text_work.TextWorkError, match="fp16-representable"):
        _run_attack(cheat_fixture, fp16_delta, "a1_fp16_rounding",
                    use_honest_optimizer=True)


# ---------------------------------------------------------------------------
# A2. fp16-scale noise injection
# ---------------------------------------------------------------------------

def test_attack_a2_fp16_noise(cheat_fixture):
    """A2: Honest delta + random noise at fp16 magnitude (~1e-3 * scale).

    This simulates a worker who trains honestly but adds imperceptible-looking
    noise trying to stay within tolerance.
    Expected: CAUGHT because CPU atol=1e-9 is far below fp16-scale noise.
    """
    rng = np.random.default_rng(1234)
    honest_delta = _get_honest_delta(cheat_fixture)
    noisy_delta = {}
    for k, v in honest_delta.items():
        scale = max(float(np.abs(v).max()), 1e-6)
        noise = rng.standard_normal(v.shape).astype(np.float64) * scale * 5e-4
        noisy_delta[k] = v + noise

    result = _run_attack(cheat_fixture, noisy_delta, "a2_fp16_noise",
                         use_honest_optimizer=True)
    assert not result.passed, "A2: fp16-scale noise should be caught"


# ---------------------------------------------------------------------------
# A3. Scaled delta (0.9999×)
# ---------------------------------------------------------------------------

def test_attack_a3_scaled_delta(cheat_fixture):
    """A3: Honest delta multiplied by 0.9999 — a 0.01% uniform scaling.

    The checkpoint stores baseline + scaled_delta, evidence claims scaled_delta.
    The auditor's replay produces the unscaled delta.
    Expected: CAUGHT by relative-L2 or element-wise comparison.
    """
    honest_delta = _get_honest_delta(cheat_fixture)
    scaled_delta = {k: v * 0.9999 for k, v in honest_delta.items()}

    result = _run_attack(cheat_fixture, scaled_delta, "a3_scaled_delta",
                         use_honest_optimizer=True)
    assert not result.passed, "A3: 0.9999× scaled delta should be caught"


# ---------------------------------------------------------------------------
# A4. Zero delta (no-op)
# ---------------------------------------------------------------------------

def test_attack_a4_zero_delta(cheat_fixture):
    """A4: Worker skips training entirely, submits all-zero delta.

    The audit has an explicit guard: 'recomputed parameter delta is all zero'.
    This catches the replay-side zero; the submitted-vs-replay comparison
    also fails because the replay produces a non-zero delta.
    Expected: CAUGHT.
    """
    honest_delta = _get_honest_delta(cheat_fixture)
    zero_delta = {k: np.zeros_like(v) for k, v in honest_delta.items()}

    result = _run_attack(cheat_fixture, zero_delta, "a4_zero_delta")
    assert not result.passed, "A4: zero delta should be caught"


# ---------------------------------------------------------------------------
# A5. Wrong steps (half the assigned count)
# ---------------------------------------------------------------------------

def test_attack_a5_wrong_steps(cheat_fixture, tmp_path):
    """A5: Worker trains only half the assigned steps.

    The worker submits the checkpoint at the half-step mark (wrong end_step).
    The auditor loads the checkpoint and checks step == assignment.end_step.
    Expected: CAUGHT because checkpoint step != end_step.

    Note: we also test submitting the half-step delta as if it were full —
    the replay comparison catches it even if the step count is faked.
    """
    assignment = cheat_fixture["assignment"]
    baseline_path = cheat_fixture["baseline_path"]
    corpus_path = cheat_fixture["corpus_path"]
    root = cheat_fixture["root"]
    corpus = cheat_fixture["corpus"]

    # Train only 2 steps out of 4
    half_assignment = TextWorkAssignment(
        task_id=assignment.task_id,
        account=assignment.account,
        config=assignment.config,
        corpus_sha256=assignment.corpus_sha256,
        baseline_file_sha256=assignment.baseline_file_sha256,
        baseline_weights_digest=assignment.baseline_weights_digest,
        start_step=assignment.start_step,
        end_step=assignment.start_step + 2,  # only 2 steps
        device="cpu",
    )
    half_dir = root / "a5_half_worker"
    half_result = run_worker_segment(
        half_assignment,
        baseline_path=baseline_path,
        corpus_path=corpus_path,
        work_dir=half_dir,
    )

    # Submit half-step checkpoint against the full assignment
    half_evidence_bytes = Path(half_result.evidence_path).read_bytes()
    _, half_delta = parse_evidence(half_evidence_bytes)

    # Forge full evidence with half delta + half checkpoint
    work_dir = root / "a5_forged"
    ckpt_path, evidence = _forge_checkpoint_and_evidence(
        assignment, baseline_path, corpus, work_dir, half_delta
    )
    # The forged checkpoint has step=end_step but model=baseline+half_delta
    # So the replay comparison will catch the mismatch.

    result = audit_worker_result(
        assignment,
        evidence_bytes=evidence,
        verify_share=False,
        baseline_path=baseline_path,
        corpus_path=corpus_path,
        auditor_dir=root / "a5_audit",
        result_checkpoint_path=ckpt_path,
    )
    assert not result.passed, "A5: half-step delta should be caught"


# ---------------------------------------------------------------------------
# A6. Optimizer skip (correct model delta, zeroed AdamW state)
# ---------------------------------------------------------------------------

def test_attack_a6_optimizer_skip(cheat_fixture, tmp_path):
    """A6: Worker trains correctly but skips the optimizer state update.

    Motivation: some miners want to avoid storing the large optimizer state;
    they fabricate zeros or identity state.  The audit replays the optimizer
    and compares step/exp_avg/exp_avg_sq tensors.
    Expected: CAUGHT by optimizer state comparison.
    """
    assignment = cheat_fixture["assignment"]
    baseline_path = cheat_fixture["baseline_path"]
    corpus_path = cheat_fixture["corpus_path"]
    honest = cheat_fixture["honest"]
    root = cheat_fixture["root"]
    corpus = cheat_fixture["corpus"]

    # Use honest model delta — only the optimizer is wrong (zeroed in _forge)
    honest_delta = _get_honest_delta(cheat_fixture)
    work_dir = root / "a6_opt_skip"
    ckpt_path, evidence = _forge_checkpoint_and_evidence(
        assignment, baseline_path, corpus, work_dir, honest_delta
    )

    result = audit_worker_result(
        assignment,
        evidence_bytes=evidence,
        verify_share=False,
        baseline_path=baseline_path,
        corpus_path=corpus_path,
        auditor_dir=root / "a6_audit",
        result_checkpoint_path=ckpt_path,
    )
    assert not result.passed, "A6: zeroed optimizer state should be caught"
    assert "optimizer" in result.reason.lower(), \
        f"A6: expected optimizer failure, got: {result.reason}"


# ---------------------------------------------------------------------------
# A7. Stale evidence resubmission
# ---------------------------------------------------------------------------

def test_attack_a7_stale_evidence(cheat_fixture, tmp_path):
    """A7: Worker submits evidence from a different (previous) task.

    The evidence header carries assignment_digest which must match the
    current assignment.  Reusing old evidence is caught immediately by
    _check_header_assignment.
    Expected: CAUGHT because assignment_digest mismatches.
    """
    assignment = cheat_fixture["assignment"]
    baseline_path = cheat_fixture["baseline_path"]
    corpus_path = cheat_fixture["corpus_path"]
    honest = cheat_fixture["honest"]
    root = cheat_fixture["root"]
    corpus = cheat_fixture["corpus"]

    # Create a second assignment with a different task_id
    stale_assignment = TextWorkAssignment(
        task_id="stale-task-different-id",
        account=assignment.account,
        config=assignment.config,
        corpus_sha256=assignment.corpus_sha256,
        baseline_file_sha256=assignment.baseline_file_sha256,
        baseline_weights_digest=assignment.baseline_weights_digest,
        start_step=assignment.start_step,
        end_step=assignment.end_step,
        device="cpu",
    )

    # Train stale task to get valid evidence for it
    stale_dir = root / "a7_stale_worker"
    stale_result = run_worker_segment(
        stale_assignment,
        baseline_path=baseline_path,
        corpus_path=corpus_path,
        work_dir=stale_dir,
    )
    stale_evidence = Path(stale_result.evidence_path).read_bytes()

    # Submit the stale evidence against the current assignment.
    # The header binding check raises (refuses to audit) rather than
    # returning a verdict: caught either way.
    with pytest.raises(text_work.TextWorkError):
        result = audit_worker_result(
            assignment,
            evidence_bytes=stale_evidence,
            verify_share=False,
            baseline_path=baseline_path,
            corpus_path=corpus_path,
            auditor_dir=root / "a7_audit",
            result_checkpoint_path=stale_result.checkpoint_path,
        )
        assert not result.passed, "A7: stale evidence should be caught"


# ---------------------------------------------------------------------------
# Bonus: fp16 rounding against the CPU referee path
# ---------------------------------------------------------------------------

def test_bonus_fp16_vs_referee_tolerances(cheat_fixture):
    """BONUS: fp16 rounding against the looser CPU-referee tolerances.

    The referee path uses atol=2e-3 (calibrated for GPU cross-backend noise).
    For a tiny model (d=8) with small weights, fp16 rounding error per element
    is ~5e-4 * |x|.  With |x| ~ 0.1, that is ~5e-5 << 2e-3 per element.

    If the global relative-L2 guard is also loose enough, fp16 rounding *could*
    slip through the referee path on very small models.

    This test documents the behaviour: either CAUGHT (good — the global L2
    guard catches it) or PASSED (finding — the referee atol is too loose for
    fp16-quantised workers even on small models).  We record the stats either
    way so the calibration can be updated.
    """
    honest_delta = _get_honest_delta(cheat_fixture)
    fp16_delta = {
        k: v.astype(np.float16).astype(np.float64)
        for k, v in honest_delta.items()
    }

    assignment = cheat_fixture["assignment"]
    baseline_path = cheat_fixture["baseline_path"]
    corpus_path = cheat_fixture["corpus_path"]
    root = cheat_fixture["root"]
    corpus = cheat_fixture["corpus"]

    work_dir = root / "bonus_fp16_referee"
    honest_opt = _get_honest_optimizer_state(cheat_fixture)
    ckpt_path, evidence = _forge_checkpoint_and_evidence(
        assignment, baseline_path, corpus, work_dir, fp16_delta,
        honest_optimizer_state=honest_opt,
    )

    # Call the referee logic directly (bypass the wrapper's verify_share=True)
def test_bonus_fp16_vs_referee_tolerances(cheat_fixture):
    """BONUS (now fixed): fp16 rounding is caught at parse time, not at replay.

    Previously the guard was only the relative-L2 check with 13% margin.
    Now _reject_fp16_quantised fires in parse_evidence before any replay
    runs, so this test confirms the parse-layer guard works against the
    referee path too.
    """
    honest_delta = _get_honest_delta(cheat_fixture)
    fp16_delta = {
        k: v.astype(np.float16).astype(np.float64)
        for k, v in honest_delta.items()
    }

    assignment = cheat_fixture["assignment"]
    baseline_path = cheat_fixture["baseline_path"]
    corpus_path = cheat_fixture["corpus_path"]
    root = cheat_fixture["root"]
    corpus = cheat_fixture["corpus"]

    work_dir = root / "bonus_fp16_referee"
    honest_opt = _get_honest_optimizer_state(cheat_fixture)
    ckpt_path, evidence = _forge_checkpoint_and_evidence(
        assignment, baseline_path, corpus, work_dir, fp16_delta,
        honest_optimizer_state=honest_opt,
    )

    # With _reject_fp16_quantised in parse_evidence, audit_worker_result
    # raises TextWorkError before reaching the replay comparison.
    tol = text_work.referee_tolerance_for_steps(assignment.steps)
    with pytest.raises(text_work.TextWorkError, match="fp16-representable"):
        audit_worker_result(
            assignment,
            evidence_bytes=evidence,
            verify_share=False,
            baseline_path=baseline_path,
            corpus_path=corpus_path,
            auditor_dir=root / "bonus_fp16_referee_audit",
            result_checkpoint_path=ckpt_path,
            rtol=tol["rtol"],
            atol=tol["atol"],
            device_override="cpu",
            referee=True,
            max_relative_l2_override=text_work._REFEREE_DELTA_RELATIVE_L2,
            min_cosine_override=text_work._REFEREE_DELTA_COSINE,
        )
    print("\n[BONUS fp16 vs referee] CAUGHT at parse_evidence (fp16 guard)")


# ---------------------------------------------------------------------------
# Regression: honest delta must NOT trigger the fp16 guard
# ---------------------------------------------------------------------------

def test_honest_delta_not_flagged_as_fp16(cheat_fixture):
    """Regression: honest float64 training delta passes the fp16 guard.

    _reject_fp16_quantised must not fire on real training output.
    """
    honest_delta = _get_honest_delta(cheat_fixture)
    for name, arr in honest_delta.items():
        # Should not raise
        text_work._reject_fp16_quantised(name, arr)
    # Double-check: parse_evidence on the honest evidence must succeed
    evidence_bytes = Path(cheat_fixture["honest"].evidence_path).read_bytes()
    header, delta = text_work.parse_evidence(evidence_bytes)
    assert delta  # non-empty


# ---------------------------------------------------------------------------
# Summary of what the audit can and cannot guarantee
# ---------------------------------------------------------------------------

def test_audit_guarantees_summary():
    """Non-failing documentation test: print the guarantee matrix."""
    guarantees = [
        ("A1 fp16_rounding",    "parse_evidence guard",  "CAUGHT — _reject_fp16_quantised"),
        ("A2 fp16_noise",       "CPU atol=1e-9",         "CAUGHT — per-element check"),
        ("A3 scaled_delta",     "relative-L2",           "CAUGHT — global guard"),
        ("A4 zero_delta",       "explicit guard",        "CAUGHT — all-zero check + replay"),
        ("A5 wrong_steps",      "replay mismatch",       "CAUGHT — step count in replay"),
        ("A6 optimizer_skip",   "opt comparison",        "CAUGHT — AdamW state check"),
        ("A7 stale_evidence",   "header binding",        "CAUGHT — assignment_digest check"),
        ("BONUS fp16 referee",  "parse_evidence guard",  "CAUGHT — _reject_fp16_quantised (fixed)"),
    ]
    print("\n[Audit guarantee matrix]")
    for attack, mechanism, outcome in guarantees:
        print(f"  {attack:<24} {mechanism:<26} {outcome}")
    assert True
