"""Cross-device determinism probe: train the same steps on CPU and GPU, compare.

Why this exists
---------------
The audit model assumes a segment can be replayed somewhere else and land inside
a tolerance.  Every measurement so far compared two GPUs of the same generation,
or the same machine with itself.  ``text_lm`` says in its own docstring that
resume is conditional, not bitwise, because torch may pick a different kernel on
a different backend.  This probe measures how large that difference actually is
between CPU and CUDA, which is the pairing the current miner and auditor use.

    python scripts/epsilon_devices.py run --device cpu  --out cpu.pt
    python scripts/epsilon_devices.py run --device cuda --out gpu.pt
    python scripts/epsilon_devices.py compare cpu.pt gpu.pt

``run`` saves the trained parameter tensors; ``compare`` reports per-tensor
absolute and relative differences and prints a verdict against the tolerance
tiers used by the whitepaper (0 for same-backend, 1e-8 for wide matmuls, 1e-3 for
split-K style reduction changes).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yuki import text_lm  # noqa: E402

STEPS = 20
BATCH = 4


def build_config(precision: str, *, d_model: int = 128, context: int = 128) -> "text_lm.TrainingConfig":
    return text_lm.TrainingConfig(
        context=context, n_layer=2, n_head=4, d_model=d_model, d_ff=d_model * 4,
        batch=BATCH, lr=3e-4, seed=20261206, precision=precision,
    )


def resolve_tensors(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    """Find the parameter tensors inside a checkpoint, whatever they are called."""
    blob = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    for key in ("model_state", "model", "state_dict", "weights", "parameters"):
        value = blob.get(key) if isinstance(blob, dict) else None
        if isinstance(value, dict) and value and all(torch.is_tensor(v) for v in value.values()):
            return {k: v.double() for k, v in value.items()}
    if isinstance(blob, dict) and blob and all(torch.is_tensor(v) for v in blob.values()):
        return {k: v.double() for k, v in blob.items()}
    raise SystemExit(f"cannot find tensors in {checkpoint_path}; keys={list(blob)[:10]}")


def run(args) -> int:
    # Pin torch's intra-op threads: OMP_NUM_THREADS alone does not size its pool.'n    torch.set_num_threads(1)
    corpus = text_lm.load_corpus(args.corpus)
    cfg = build_config(args.precision, d_model=args.d_model, context=args.context)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = out.with_suffix(".ckpt")
    report = text_lm.train(corpus, cfg, steps=args.steps, checkpoint_path=checkpoint,
                           device=args.device, overwrite=True)
    tensors = resolve_tensors(checkpoint)
    torch.save(tensors, out)
    device = report.get("device", args.device)
    print(f"device={device} steps={args.steps} precision={args.precision} "
          f"tensors={len(tensors)} loss={report.get('loss')}")
    print(f"saved {out}")
    return 0


def compare(a_path: str, b_path: str) -> int:
    a = torch.load(a_path, map_location="cpu", weights_only=False)
    b = torch.load(b_path, map_location="cpu", weights_only=False)
    if set(a) != set(b):
        print("tensor sets differ"); return 1
    worst_abs = 0.0
    worst_name = ""
    rows = []
    for name in sorted(a):
        diff = (a[name] - b[name]).abs()
        scale = torch.maximum(a[name].abs(), b[name].abs()).clamp_min(1e-30)
        rel = (diff / scale)
        max_abs = float(diff.max())
        max_rel = float(rel.max())
        rows.append((name, max_abs, max_rel))
        if max_abs > worst_abs:
            worst_abs, worst_name = max_abs, name
    for name, max_abs, max_rel in rows[:8]:
        print(f"  {name:32} max_abs {max_abs:.3e}  max_rel {max_rel:.3e}")
    print(f"worst: {worst_name} max_abs {worst_abs:.3e}")
    if worst_abs == 0.0:
        verdict = "identical (tolerance 0 applies)"
    elif worst_abs < 1e-8:
        verdict = "within 1e-8 (wide-matmul tier)"
    elif worst_abs < 1e-3:
        verdict = "within 1e-3 (split-K tier)"
    else:
        verdict = "EXCEEDS 1e-3 - replay audit cannot use a fixed tolerance"
    print(f"verdict: {verdict}")
    return 0 if worst_abs < 1e-3 else 2


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--device", default="cpu")
    run_parser.add_argument("--steps", type=int, default=STEPS)
    run_parser.add_argument("--precision", default="float32")
    run_parser.add_argument("--d-model", type=int, default=128)
    run_parser.add_argument("--context", type=int, default=128)
    run_parser.add_argument("--corpus", default=r"X:\Yuki\datasets\alice-pg11\corpus.txt")
    run_parser.add_argument("--out", required=True)
    cmp_parser = sub.add_parser("compare")
    cmp_parser.add_argument("first")
    cmp_parser.add_argument("second")
    args = parser.parse_args()
    if args.command == "run":
        return run(args)
    return compare(args.first, args.second)


if __name__ == "__main__":
    raise SystemExit(main())
