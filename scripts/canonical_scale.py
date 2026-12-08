"""Scale test: a canonical step at the real text_lm configuration.

text_lm defaults: 2 layers, 4 heads, d_model=128, d_ff=512, context=128, batch=16,
byte vocabulary 256.  That is 2048 predicted tokens per step, and every matmul is an
explicit inner-dimension loop in this reference implementation, so the question is
whether one step is merely slow or completely impractical.

Reports forward time, backward time, total and peak GPU memory for one step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("YUKI_SRC", str(ROOT / "src")))

import torch  # noqa: E402

from yuki import canonical_ops as c  # noqa: E402
from yuki.canonical_model import attention, gelu, layer_norm, linear  # noqa: E402

DT = c.DTYPE


def build(vocab, seq, batch, dim, heads, ffn, layers, device):
    head_dim = dim // heads

    def param(shape, spread=1.0):
        count = 1
        for size in shape:
            count *= size
        values = (torch.arange(count, dtype=DT) % 128) - 64.0
        return (values * (spread / 64.0)).reshape(*shape).to(device)

    zeros = lambda n: torch.zeros(n, dtype=DT, device=device)  # noqa: E731
    ones = lambda n: torch.ones(n, dtype=DT, device=device)    # noqa: E731
    blocks = []
    for _ in range(layers):
        blocks.append({
            "w_q": param((dim, dim)), "b_q": zeros(dim),
            "w_k": param((dim, dim)), "b_k": zeros(dim),
            "w_v": param((dim, dim)), "b_v": zeros(dim),
            "w_o": param((dim, dim)), "b_o": zeros(dim),
            "w1": param((ffn, dim)), "b1": zeros(ffn),
            "w2": param((dim, ffn)), "b2": zeros(dim),
            "g1": ones(dim), "be1": zeros(dim),
            "g2": ones(dim), "be2": zeros(dim),
        })
    params = {
        "tok": param((vocab, dim)), "pos": param((seq, dim)),
        "blocks": blocks,
        "g": ones(dim), "be": zeros(dim),
        "out_w": param((vocab, dim)), "out_b": zeros(vocab),
    }
    def make_learnable(value):
        if torch.is_tensor(value):
            value.requires_grad_(True)
        elif isinstance(value, list):
            for item in value:
                make_learnable(item)
        elif isinstance(value, dict):
            for item in value.values():
                make_learnable(item)
    make_learnable(params)
    return params, head_dim


def step(device, batch):
    vocab, seq, dim, heads, ffn, layers = 256, 128, 128, 4, 512, 2
    params, head_dim = build(vocab, seq, batch, dim, heads, ffn, layers, device)
    tensors = {}

    def collect(prefix, value):
        if torch.is_tensor(value):
            tensors[prefix] = value
        elif isinstance(value, list):
            for index, item in enumerate(value):
                collect(f"{prefix}.{index}", item)
        elif isinstance(value, dict):
            for key, item in value.items():
                collect(f"{prefix}.{key}", item)

    collect("p", params)
    tokens = (torch.arange(batch * seq, dtype=torch.long, device=device) % vocab).reshape(batch, seq)
    targets = (tokens + 1) % vocab
    mask = torch.full((seq, seq), -1e9, dtype=DT, device=device).triu(1)

    if device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()

    h = c.embedding(params["tok"], tokens) + params["pos"].unsqueeze(0)
    for block in params["blocks"]:
        normed = layer_norm(h, block["g1"], block["be1"])
        h = h + attention(normed, block["w_q"], block["b_q"], block["w_k"], block["b_k"],
                          block["w_v"], block["b_v"], block["w_o"], block["b_o"],
                          heads, head_dim, mask)
        normed = layer_norm(h, block["g2"], block["be2"])
        h = h + linear(gelu(linear(normed, block["w1"], block["b1"])),
                       block["w2"], block["b2"])
    h = layer_norm(h, params["g"], params["be"])
    logits = linear(h, params["out_w"], params["out_b"])
    probs = c.softmax_fixed(logits.reshape(batch * seq, -1))
    picked = probs.gather(1, targets.reshape(-1).unsqueeze(1)).squeeze(1)
    loss = c.sum_fixed(-c.log_fixed(picked).unsqueeze(0), 1)[0] * (1.0 / (batch * seq))

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    forward_seconds = time.perf_counter() - start

    start = time.perf_counter()
    loss.backward()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    backward_seconds = time.perf_counter() - start

    digest = hashlib.sha256()
    settings = dict(lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0)
    for name in sorted(tensors):
        value = tensors[name]
        grad = value.grad if value.grad is not None else torch.zeros_like(value)
        updated = c.adamw_step(value.detach(), grad, **settings)
        digest.update(name.encode())
        digest.update(updated.detach().to("cpu").contiguous().numpy().tobytes())

    memory = None
    if device.startswith("cuda"):
        memory = {
            "allocated_mb": round(torch.cuda.memory_allocated() / 1e6, 1),
            "peak_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
        }
    return {
        "device": device,
        "batch": batch,
        "tokens": batch * seq,
        "parameters": sum(value.numel() for value in tensors.values()),
        "forward_s": round(forward_seconds, 2),
        "backward_s": round(backward_seconds, 2),
        "total_s": round(forward_seconds + backward_seconds, 2),
        "loss": repr(float(loss.detach().cpu())),
        "hash": digest.hexdigest(),
        "memory": memory,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=2)
    args = parser.parse_args(argv)
    print(json.dumps(step(args.device, args.batch)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
