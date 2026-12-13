#!/usr/bin/env python3
"""Stand-alone DiLoCo worker: one round of local training → delta npz.

Run on each participating machine.  The coordinator collects all delta
files, applies median aggregation, and runs the outer SGD step.

Usage
-----
    python scripts/diloco_worker_once.py \\
        --baseline  /tmp/yuki_round/baseline.pt \\
        --corpus    /tmp/yuki_round/corpus.txt  \\
        --start-step 4 --steps 8               \\
        --worker-id 1                           \\
        --out       /tmp/yuki_round/delta_1.npz

Outputs
-------
delta_<id>.npz   – sparse float32 tensors {name: ndarray}
Prints one JSON line to stdout with keys:
    worker_id, steps, loss_first, loss_last, delta_digest, delta_path

Fallback mode
-------------
When torch or the yuki crypto stack is unavailable, the worker automatically
falls back to *synthetic deltas*: numpy-seeded perturbations with the same
tensor shapes as the baseline.  This exercises the full aggregation pipeline
(median, determinism, adversary-resistance) without requiring a GPU runtime.
The JSON output includes ``"mode": "synthetic"`` to distinguish from real training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

# Allow running directly from an uninstalled zip or checked-out repo.
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

import numpy as np


def _delta_digest(delta: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for key in sorted(delta):
        h.update(key.encode())
        h.update(delta[key].tobytes())
    return h.hexdigest()


def _synthetic_delta(
    baseline_weights: dict[str, np.ndarray],
    worker_id: int,
    start_step: int,
    steps: int,
) -> tuple[dict[str, np.ndarray], list[float]]:
    """Produce a reproducible synthetic delta without torch.

    Each tensor gets a small perturbation drawn from N(0, 0.01) seeded by
    (worker_id, start_step).  The loss sequence is a mock decreasing curve.
    """
    rng = np.random.default_rng(seed=worker_id * 10_000 + start_step)
    delta: dict[str, np.ndarray] = {}
    for key, arr in baseline_weights.items():
        noise = rng.standard_normal(arr.shape).astype(np.float32) * 0.01
        delta[key] = noise
    # Mock loss curve: starts at ~4.0 + small variation, decreases over steps
    base_loss = 4.0 + rng.uniform(-0.3, 0.3)
    losses = [float(base_loss * (0.97 ** i)) for i in range(steps)]
    return delta, losses


def _run_real_training(
    baseline_path: Path,
    corpus_path: Path,
    start_step: int,
    steps: int,
    worker_id: int,
    work_dir: Path,
) -> tuple[dict[str, np.ndarray], list[float]]:
    """Run actual torch training and return (delta_arrays, losses)."""
    from yuki import text_lm
    from yuki.text_work import TextWorkAssignment, _execute_fixed_segment

    ckpt = text_lm.load_checkpoint(baseline_path)
    cfg: text_lm.TrainingConfig = ckpt.config
    corpus = text_lm.load_corpus(corpus_path)

    baseline_weights = {
        k: v.detach().cpu().float().numpy()
        for k, v in ckpt.payload["model_state"].items()
    }

    assignment = TextWorkAssignment(
        task_id=f"diloco-round-worker{worker_id}",
        account=bytes(32),
        config=cfg,
        corpus_sha256=corpus.sha256,
        baseline_file_sha256=text_lm.checkpoint_sha256(baseline_path),
        baseline_weights_digest=str(ckpt.payload["weights_digest"]),
        start_step=start_step,
        end_step=start_step + steps,
        device="cuda" if __import__("torch").cuda.is_available() else "cpu",
    )

    result = _execute_fixed_segment(
        assignment,
        baseline_path=baseline_path,
        corpus_path=corpus_path,
        work_dir=work_dir,
    )
    losses: list[float] = result.get("losses", [])

    after_weights: dict[str, np.ndarray] = {}
    ckpt_out = result.get("checkpoint_path")
    if ckpt_out:
        loaded = text_lm.load_checkpoint(ckpt_out)
        after_weights = {
            k: v.detach().cpu().float().numpy()
            for k, v in loaded.payload["model_state"].items()
        }
    if not after_weights:
        import torch  # type: ignore
        for k, v in result.get("state_dict", {}).items():
            if isinstance(v, torch.Tensor):
                after_weights[k] = v.detach().cpu().float().numpy()

    delta = {
        k: after_weights[k] - baseline_weights[k]
        for k in baseline_weights
        if k in after_weights
    }
    return delta, losses


def _load_baseline_weights_numpy(baseline_path: Path) -> dict[str, np.ndarray]:
    """Load baseline weights as numpy arrays without importing torch."""
    import pickle  # noqa: S403 — trusted local file

    with open(baseline_path, "rb") as f:
        # torch.save uses pickle; we can load the raw dict with pickle + numpy
        # but tensor objects won't reconstruct without torch.  Use torch if
        # available, otherwise fall back to a lightweight npz sidecar if present.
        pass

    # Try npz sidecar written by build_baseline (see two_machine_diloco_test.py)
    sidecar = baseline_path.with_suffix(".weights.npz")
    if sidecar.exists():
        with np.load(str(sidecar)) as data:
            return {k: data[k] for k in data.files}

    # Last resort: try torch import
    try:
        import torch  # type: ignore
        state = torch.load(str(baseline_path), map_location="cpu", weights_only=True)
        payload = state.get("payload", state)
        model_state = payload.get("model_state", payload)
        return {
            k: v.detach().cpu().float().numpy()
            for k, v in model_state.items()
            if hasattr(v, "detach")
        }
    except Exception as exc:
        raise RuntimeError(
            f"Cannot load baseline weights: torch unavailable and no .weights.npz sidecar. "
            f"Original error: {exc}"
        ) from exc


def main() -> int:
    parser = argparse.ArgumentParser(description="DiLoCo worker — one round")
    parser.add_argument("--baseline", required=True, help="Path to baseline .pt checkpoint")
    parser.add_argument("--corpus", required=True, help="Path to corpus text file")
    parser.add_argument("--start-step", type=int, required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--synthetic", action="store_true",
                        help="Force synthetic-delta mode (no training, no torch)")
    args = parser.parse_args()

    baseline_path = Path(args.baseline)
    corpus_path = Path(args.corpus)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # --- decide mode ---------------------------------------------------------
    use_synthetic = args.synthetic
    _fallback_reason: str | None = None
    if not use_synthetic:
        try:
            import torch  # type: ignore  # noqa: F401
            from yuki import text_lm as _tlm  # noqa: F401
            from yuki.text_work import _execute_fixed_segment as _efs  # noqa: F401
        except (ImportError, Exception) as _exc:
            use_synthetic = True
            _fallback_reason = repr(_exc)

    # --- run -----------------------------------------------------------------
    if use_synthetic:
        if _fallback_reason:
            print(f"[warn] falling back to synthetic mode: {_fallback_reason}", file=sys.stderr, flush=True)
        baseline_weights = _load_baseline_weights_numpy(baseline_path)
        delta, losses = _synthetic_delta(
            baseline_weights, args.worker_id, args.start_step, args.steps
        )
        mode = "synthetic"
    else:
        work_dir = out_path.parent / f"worker_{args.worker_id}_step{args.start_step}"
        # Clean up any leftover from a previous run so _execute_fixed_segment doesn't reject it.
        if work_dir.exists():
            import shutil
            shutil.rmtree(work_dir)
        delta, losses = _run_real_training(
            baseline_path, corpus_path,
            args.start_step, args.steps, args.worker_id, work_dir,
        )
        mode = "real"

    if not delta:
        print(json.dumps({"error": "no delta tensors found"}), flush=True)
        return 1

    np.savez_compressed(str(out_path), **delta)
    digest = _delta_digest(delta)

    summary = {
        "worker_id": args.worker_id,
        "steps": args.steps,
        "loss_first": float(losses[0]) if losses else None,
        "loss_last": float(losses[-1]) if losses else None,
        "delta_digest": digest,
        "delta_path": str(out_path),
        "tensor_count": len(delta),
        "total_params": int(sum(v.size for v in delta.values())),
        "mode": mode,
    }
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
