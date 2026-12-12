#!/usr/bin/env python3
"""Measure real dtype drift for a deterministic tiny training segment.

This is a hardware probe, not a tolerance decision. Run it on two devices with
the same seed/dtype, then compare deltas with scripts/compare_gpu_deltas.py.
"""
from __future__ import annotations

import argparse
import hashlib
import io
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


def tensor_sha256(value) -> str:
    buffer = io.BytesIO()
    torch.save(value, buffer)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def run(device: str, dtype_name: str, steps: int, seed: int, out: pathlib.Path) -> dict:
    dtype = DTYPES[dtype_name]
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = build(device, dtype, seed)
    initial = {name: param.detach().clone().float().cpu()
               for name, param in model.named_parameters()}
    initial_digest = tensor_sha256(initial)
    x = torch.randn(64, 256, device=device, dtype=dtype)
    input_digest = tensor_sha256(x.detach().float().cpu())
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = model(x).float().pow(2).mean()
        loss.backward()
        optimizer.step()
    deltas = {name: (param.detach().float().cpu() - initial[name])
              for name, param in model.named_parameters()}
    if device.startswith("cuda"):
        index = torch.device(device).index
        resolved_name = torch.cuda.get_device_name(0 if index is None else index)
        resolved_index = 0 if index is None else index
    else:
        resolved_name, resolved_index = "cpu", None
    payload = {
        "device": resolved_name, "device_index": resolved_index,
        "dtype": dtype_name, "steps": steps, "seed": seed,
        "torch": str(torch.__version__),
        "input_sha256": input_digest,
        "initial_weights_sha256": initial_digest,
        "deltas": deltas,
    }
    torch.save(payload, out)
    return {"device": payload["device"], "device_index": resolved_index,
            "dtype": dtype_name, "steps": steps, "seed": seed,
            "input_sha256": input_digest,
            "initial_weights_sha256": initial_digest, "out": str(out),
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
