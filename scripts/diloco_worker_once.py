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

from yuki import text_lm
from yuki.text_work import TextWorkAssignment, _execute_fixed_segment


def _delta_arrays(before: dict, after: dict) -> dict[str, np.ndarray]:
    """Return after - before for every tensor key present in both."""
    return {
        k: after[k] - before[k]
        for k in before
        if k in after and isinstance(before[k], np.ndarray)
    }


def _weights_to_numpy(state: dict) -> dict[str, np.ndarray]:
    """Convert torch tensors in a state_dict to float32 numpy arrays."""
    result: dict[str, np.ndarray] = {}
    for k, v in state.items():
        try:
            import torch  # type: ignore
            if isinstance(v, torch.Tensor):
                result[k] = v.detach().cpu().float().numpy()
                continue
        except ImportError:
            pass
        if isinstance(v, np.ndarray):
            result[k] = v.astype(np.float32)
    return result


def _delta_digest(delta: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for key in sorted(delta):
        h.update(key.encode())
        h.update(delta[key].tobytes())
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="DiLoCo worker — one round")
    parser.add_argument("--baseline", required=True, help="Path to baseline .pt checkpoint")
    parser.add_argument("--corpus", required=True, help="Path to corpus text file")
    parser.add_argument("--start-step", type=int, required=True,
                        help="Step index where this worker starts")
    parser.add_argument("--steps", type=int, default=8,
                        help="Number of local training steps (K)")
    parser.add_argument("--worker-id", type=int, default=0,
                        help="Worker index (0-based); affects task_id only")
    parser.add_argument("--out", required=True,
                        help="Output path for delta .npz file")
    args = parser.parse_args()

    baseline_path = Path(args.baseline)
    corpus_path = Path(args.corpus)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # --- load baseline ---------------------------------------------------
    ckpt = text_lm.load_checkpoint(baseline_path)
    cfg: text_lm.TrainingConfig = ckpt.config
    corpus = text_lm.load_corpus(corpus_path)

    baseline_weights = {
        k: v.detach().cpu().float().numpy()
        for k, v in ckpt.payload["model_state"].items()
    }
    end_step = args.start_step + args.steps

    # --- build assignment ------------------------------------------------
    assignment = TextWorkAssignment(
        task_id=f"diloco-round-worker{args.worker_id}",
        account=bytes(32),
        config=cfg,
        corpus_sha256=corpus.sha256,
        baseline_file_sha256=text_lm.checkpoint_sha256(baseline_path),
        baseline_weights_digest=str(ckpt.payload["weights_digest"]),
        start_step=args.start_step,
        end_step=end_step,
        device="cpu",
    )

    # --- run K local steps -----------------------------------------------
    work_dir = out_path.parent / f"worker_{args.worker_id}"
    result = _execute_fixed_segment(
        assignment,
        baseline_path=baseline_path,
        corpus_path=corpus_path,
        work_dir=work_dir,
    )
    losses: list[float] = result.get("losses", [])

    # After-weights: reload the checkpoint the segment produced (it carries
    # the post-K-steps model_state); fall back to any inline state dict.
    after_weights: dict[str, np.ndarray] = {}
    ckpt_out = result.get("checkpoint_path")
    if ckpt_out:
        loaded = text_lm.load_checkpoint(ckpt_out)
        after_weights = {
            k: v.detach().cpu().float().numpy()
            for k, v in loaded.payload["model_state"].items()
        }
    if not after_weights:
        after_weights = _weights_to_numpy(result.get("state_dict", {}))

    # --- compute delta ---------------------------------------------------
    delta = _delta_arrays(baseline_weights, after_weights)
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
    }
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
