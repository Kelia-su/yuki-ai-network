"""Canonical test vectors: the admission check for a node.

A vector fixes every input of a canonical step - configuration, initial weights, token
windows, loss and optimiser - and records the expected loss and the SHA-256 hash of the
updated weights.  A machine that reproduces both is running the canonical specification
correctly; a machine that does not must not be trusted to audit.

The expected values were produced by the reference implementation and confirmed on four
environments: a Windows CPU, an RTX 3070, an RTX 5060 on Windows and an RTX 5060 on
Linux.

    python -m yuki.canonical_vectors --device cpu
    python -m yuki.canonical_vectors --device cuda --json

Versioning: a vector belongs to a specification version.  Changing the code that defines
a step means a new specification version and new vectors; old vectors are never edited.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field

import torch

from . import canonical_ops as c
from .canonical_model import attention, gelu, layer_norm, linear, training_step

SPEC_VERSION = 1
DTYPE = c.DTYPE


@dataclass(frozen=True)
class Vector:
    vector_id: str
    description: str
    config: dict
    expected_loss: float
    expected_hash: str
    kind: str = "block"          # "block" or "scale"
    extra: dict = field(default_factory=dict)


VECTORS: tuple[Vector, ...] = (
    Vector(
        vector_id="tiny-block-v1",
        description="one step of the default 16-wide transformer block",
        config={"vocab": 16, "seq": 8, "batch": 2, "dim": 16, "heads": 2,
                "head_dim": 8, "ffn": 32, "layers": 1},
        expected_loss=6.825744152069092,
        expected_hash="3abe31d105b6457f0f231231e86298ad0c51ea2f72dd96798bf6ae763ed7a892",
    ),
    Vector(
        vector_id="text-lm-small-v1",
        description="one step at the text_lm configuration: 2 layers, width 128, "
                    "4 heads, ff 512, context 128, batch 16",
        config={"vocab": 256, "seq": 128, "batch": 16, "dim": 128, "heads": 4,
                "ffn": 512, "layers": 2},
        expected_loss=5.545186519622803,
        expected_hash="ba7767dd99a924339fe58d26d26f54c8e9a1944e0550ab86100a5f97118c1fe6",
        kind="scale",
    ),
)


def _build_scale(config: dict, device: str):
    """Deterministic parameters for the multi-layer scale vector."""
    vocab, seq = config["vocab"], config["seq"]
    dim, heads = config["dim"], config["heads"]
    ffn, layers = config["ffn"], config["layers"]
    head_dim = dim // heads

    def param(shape):
        count = 1
        for size in shape:
            count *= size
        values = (torch.arange(count, dtype=DTYPE).reshape(*shape) % 128) - 64.0
        return (values * (1.0 / 64.0)).to(device)

    zeros = lambda n: torch.zeros(n, dtype=DTYPE, device=device)  # noqa: E731
    ones = lambda n: torch.ones(n, dtype=DTYPE, device=device)    # noqa: E731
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
        "blocks": blocks, "g": ones(dim), "be": zeros(dim),
        "out_w": param((vocab, dim)), "out_b": zeros(vocab),
    }

    def learnable(value):
        if torch.is_tensor(value):
            value.requires_grad_(True)
        elif isinstance(value, list):
            for item in value:
                learnable(item)
        elif isinstance(value, dict):
            for item in value.values():
                learnable(item)

    learnable(params)
    return params, head_dim


def _tensors(model) -> dict:
    found = {}

    def walk(prefix, value):
        if torch.is_tensor(value):
            found[prefix] = value
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(f"{prefix}.{index}", item)
        elif isinstance(value, dict):
            for key, item in value.items():
                walk(f"{prefix}.{key}", item)

    walk("p", model)
    return found


def _run_scale(vector: Vector, device: str) -> tuple[float, str]:
    config = vector.config
    params, head_dim = _build_scale(config, device)
    seq, batch = config["seq"], config["batch"]
    heads = config["heads"]
    mask = torch.full((seq, seq), -1e9, dtype=DTYPE, device=device).triu(1)
    tokens = (torch.arange(batch * seq, dtype=torch.long, device=device)
              % config["vocab"]).reshape(batch, seq)
    targets = (tokens + 1) % config["vocab"]

    h = c.embedding(params["tok"], tokens) + params["pos"].unsqueeze(0)
    for block in params["blocks"]:
        h = h + attention(layer_norm(h, block["g1"], block["be1"]),
                          block["w_q"], block["b_q"], block["w_k"], block["b_k"],
                          block["w_v"], block["b_v"], block["w_o"], block["b_o"],
                          heads, head_dim, mask)
        h = h + linear(gelu(linear(layer_norm(h, block["g2"], block["be2"]),
                                   block["w1"], block["b1"])), block["w2"], block["b2"])
    h = layer_norm(h, params["g"], params["be"])
    logits = linear(h, params["out_w"], params["out_b"])
    probs = c.softmax_fixed(logits.reshape(batch * seq, -1))
    picked = probs.gather(1, targets.reshape(-1).unsqueeze(1)).squeeze(1)
    loss = c.sum_fixed(-c.log_fixed(picked).unsqueeze(0), 1)[0] * (1.0 / (batch * seq))
    loss.backward()

    digest = hashlib.sha256()
    settings = dict(lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0)
    for name, value in sorted(_tensors(params).items()):
        grad = value.grad if value.grad is not None else torch.zeros_like(value)
        updated = c.adamw_step(value.detach(), grad, **settings)
        digest.update(name.encode())
        digest.update(updated.detach().to("cpu").contiguous().numpy().tobytes())
    return float(loss.detach().cpu()), digest.hexdigest()


def run_vector(vector: Vector, device: str = "cpu") -> tuple[float, str]:
    """Recompute one vector; returns the observed loss and weight hash."""
    if vector.kind == "scale":
        return _run_scale(vector, device)
    return training_step(device)


def check(vector: Vector, device: str = "cpu") -> dict:
    loss, digest = run_vector(vector, device)
    return {
        "vector": vector.vector_id,
        "spec_version": SPEC_VERSION,
        "device": device,
        "loss": loss,
        "hash": digest,
        "loss_ok": loss == vector.expected_loss,
        "hash_ok": digest == vector.expected_hash,
        "passed": loss == vector.expected_loss and digest == vector.expected_hash,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the canonical test vectors.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--vector", default=None, help="run only this vector id")
    args = parser.parse_args(argv)
    selected = [v for v in VECTORS if args.vector is None or v.vector_id == args.vector]
    if not selected:
        print(f"unknown vector {args.vector!r}", file=sys.stderr)
        return 2
    results = [check(vector, args.device) for vector in selected]
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for result in results:
            status = "PASS" if result["passed"] else "FAIL"
            print(f"{status}  {result['vector']:20} loss={result['loss']!r} "
                  f"hash={result['hash'][:16]}…")
    return 0 if all(result["passed"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
