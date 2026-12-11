#!/usr/bin/env python3
"""Measure real dtype drift for a deterministic tiny training segment.

This is a hardware probe, not a tolerance decision. Run it on two devices with
the same seed/dtype, then compare deltas with scripts/compare_gpu_deltas.py.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import torch
import torch.nn as nn


DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def build(device, dtype, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = nn.Sequential(
        nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256)
    ).to(device=device, dtype=dtype)
    return model


def run(device: str, dtype_name: str, steps: int, seed: int, out: pathlib.Path) -> dict:
    dtype = DTYPES[dtype_name]
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = build(device, dtype, seed)
    initial = {name: param.detach().clone().float().cpu()
               for name, param in model.named_parameters()}
    x = torch.randn(64, 256, device=device, dtype=dtype)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = model(x).float().pow(2).mean()
        loss.backward()
        optimizer.step()
    deltas = {name: (param.detach().float().cpu() - initial[name])
              for name, param in model.named_parameters()}
    payload = {
        "device": torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu",
        "dtype": dtype_name, "steps": steps, "seed": seed,
        "torch": str(torch.__version__),
        "deltas": deltas,
    }
    torch.save(payload, out)
    return {"device": payload["device"], "dtype": dtype_name, "steps": steps,
            "seed": seed, "out": str(out),
            "max_abs": max(float(d.abs().max()) for d in deltas.values())}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="fp32")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    print(json.dumps(run(args.device, args.dtype, args.steps, args.seed,
                         pathlib.Path(args.out)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
