"""One canonical transformer training step; prints the loss and weight hash."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from yuki.canonical_model import training_step  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    loss, digest = training_step(args.device)
    print(json.dumps({
        "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu",
        "loss": repr(loss),
        "hash": digest,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
