#!/usr/bin/env python3
"""Synthetic planning model for replica tolerance across dtype/steps/params.

This is not a GPU measurement. It extrapolates the published fp32 32-step
measurement to dtype/parameter/step combinations and flags combinations whose
honest-drift and one-step-cheat separation is too small to trust. Any value
produced here must be confirmed on real hardware before use as a settlement
threshold.
"""
from __future__ import annotations

import argparse
import json
import math

# Published fp32 d_model 256 32-step measurement (docs/replication.py).
BASE_HONEST = 1.365e-5
BASE_CHEAT = 6.44e-4
BASE_PARAMS = 1_000_000
BASE_STEPS = 32
DTYPE_NOISE = {"fp32": 1.0, "tf32": 2.0, "fp16": 4.0, "bf16": 8.0}


def estimate(*, dtype: str, steps: int, params: int) -> dict:
    if dtype not in DTYPE_NOISE:
        raise ValueError(f"unsupported dtype: {dtype}")
    if steps < 1 or params < 1:
        raise ValueError("steps and params must be positive")
    honest = (BASE_HONEST * DTYPE_NOISE[dtype]
              * math.sqrt(params / BASE_PARAMS)
              * math.sqrt(steps / BASE_STEPS))
    cheat = BASE_CHEAT * (steps / BASE_STEPS)
    separation = cheat / honest
    recommended = min(3.0 * honest, cheat / 3.0)
    return {
        "dtype": dtype,
        "steps": steps,
        "params": params,
        "honest_drift_estimate": honest,
        "one_step_cheat_estimate": cheat,
        "separation": separation,
        "recommended_atol": recommended,
        "trustworthy_separation": separation >= 3.0,
        "measured": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtypes", default="fp32,tf32,fp16,bf16")
    parser.add_argument("--steps", default="32,128")
    parser.add_argument("--params", type=int, default=1_000_000)
    args = parser.parse_args()
    rows = []
    for dtype in args.dtypes.split(","):
        for steps in (int(value) for value in args.steps.split(",")):
            rows.append(estimate(dtype=dtype.strip(), steps=steps,
                                 params=args.params))
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
