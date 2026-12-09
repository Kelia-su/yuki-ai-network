"""Calibrate reproducibility for a training backend.

Two modes:

    python scripts/gpu_calibration.py train --device cuda --steps 32 --out a.pt
    python scripts/gpu_calibration.py compare a.pt b.pt

``train`` runs one fixed segment and writes the resulting weights as float64 tensors.
``compare`` reports the worst element-wise difference and whether the two files are
bitwise identical, which is the number that decides whether two machines may audit
each other.

The point of keeping this as a script rather than a test is that it is meant to be run
on different machines and compared across them; the test suite can only see one host.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_CORPUS = str(ROOT / "tests" / "fixtures" / "alice_local_acceptance.txt")


def train(args: argparse.Namespace) -> int:
    import torch

    from yuki import text_lm

    cfg = text_lm.TrainingConfig(
        context=args.context,
        n_layer=args.layer,
        n_head=args.head,
        d_model=args.model,
        d_ff=args.model * 4,
        batch=args.batch,
        lr=args.lr,
        seed=args.seed,
        precision=args.precision,
    )
    data = text_lm.load_corpus(args.corpus)
    checkpoint = Path(args.out).with_suffix(".ckpt")
    text_lm.train(data, cfg, steps=args.steps, checkpoint_path=checkpoint,
                  device=args.device, overwrite=True)
    loaded = text_lm.load_checkpoint(checkpoint)
    weights = {name: value.detach().cpu().double()
               for name, value in loaded.payload["model_state"].items()}
    torch.save(weights, args.out)
    fingerprint = text_lm.backend_fingerprint(args.device)
    print(f"wrote {args.out}")
    print(f"backend {fingerprint}")
    return 0


def compare(args: argparse.Namespace) -> int:
    import torch

    left = torch.load(args.left, weights_only=True)
    right = torch.load(args.right, weights_only=True)
    if set(left) != set(right):
        print("tensor sets differ; the runs are not comparable")
        return 2
    worst = 0.0
    where = ""
    for name in left:
        if left[name].shape != right[name].shape:
            print(f"{name}: shape differs {tuple(left[name].shape)} vs "
                  f"{tuple(right[name].shape)}")
            return 2
        difference = float((left[name] - right[name]).abs().max())
        if difference > worst:
            worst, where = difference, name
    print(f"worst max_abs = {worst:.3e} at {where}")
    print(f"bitwise identical: {worst == 0.0}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    train_parser = sub.add_parser("train", help="run one segment and save weights")
    train_parser.add_argument("--device", default="cpu")
    train_parser.add_argument("--precision", default="float64")
    train_parser.add_argument("--steps", type=int, default=32)
    train_parser.add_argument("--context", type=int, default=64)
    train_parser.add_argument("--layer", type=int, default=2)
    train_parser.add_argument("--head", type=int, default=4)
    train_parser.add_argument("--model", type=int, default=128)
    train_parser.add_argument("--batch", type=int, default=16)
    train_parser.add_argument("--lr", default="3e-4")
    train_parser.add_argument("--seed", type=int, default=20261206)
    train_parser.add_argument("--corpus", default=DEFAULT_CORPUS)
    train_parser.add_argument("--out", required=True)
    train_parser.set_defaults(func=train)

    compare_parser = sub.add_parser("compare", help="compare two saved weight files")
    compare_parser.add_argument("left")
    compare_parser.add_argument("right")
    compare_parser.set_defaults(func=compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
