#!/usr/bin/env python3
"""Compare two real GPU probe delta files produced by gpu_tolerance_probe.py."""
from __future__ import annotations

import argparse
import json

import torch


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True)
    parser.add_argument("--b", required=True)
    args = parser.parse_args()
    a = torch.load(args.a, map_location="cpu", weights_only=True)
    b = torch.load(args.b, map_location="cpu", weights_only=True)
    if a["dtype"] != b["dtype"] or a["steps"] != b["steps"] or a["seed"] != b["seed"]:
        raise SystemExit("probe settings differ")
    for field in ("input_sha256", "initial_weights_sha256"):
        left = a.get(field)
        right = b.get(field)
        if left is not None and right is not None and left != right:
            raise SystemExit(f"probe {field} differs")
    names = sorted(set(a["deltas"]) & set(b["deltas"]))
    per_tensor = {}
    worst = (0.0, "")
    for name in names:
        value = float((a["deltas"][name] - b["deltas"][name]).abs().max())
        per_tensor[name] = value
        if value > worst[0]:
            worst = (value, name)
    print(json.dumps({
        "a_device": a["device"], "b_device": b["device"],
        "dtype": a["dtype"], "steps": a["steps"], "seed": a["seed"],
        "input_sha256": a.get("input_sha256"),
        "initial_weights_sha256": a.get("initial_weights_sha256"),
        "max_abs": worst[0], "worst_tensor": worst[1],
        "per_tensor": per_tensor,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
