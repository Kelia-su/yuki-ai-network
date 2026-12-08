"""Canonical transformer block: bitwise-reproducible training step (L1).

`canonical_ops` proved that arithmetic primitives can be device-independent.  This module
shows the same for a real layer: embedding lookup, LayerNorm, masked multi-head
attention with softmax, a GELU feed-forward network, residual connections, an output
projection and a cross-entropy loss, followed by one AdamW step.

The important finding is about the backward pass, not the forward one.  The forward step
was already identical on CPU and GPU once every primitive was canonical, but autograd's
backward pass was not: gradient accumulation for slices and broadcasts uses device
specific reductions and, on CUDA, atomic additions, so the same graph produced weights
that differed in the last bits.  Every operation that reduces or scatters therefore has
a hand-written backward here:

    matmul        fixed inner-dimension loop for both directions
    sum           explicit index order, broadcast copy in reverse
    embedding     row gather, scatter in index order
    affine        per-row gamma/beta, reductions through the fixed sum
    attention     per-head scores, softmax backward and matmul grads in a fixed loop
    layernorm     mean/variance gradients through the fixed sum

With those, one training step gives the same SHA-256 weight hash on:

    CPU (Windows), RTX 3070 (Windows), RTX 5060 (Windows), RTX 5060 (Linux)
    hash 3abe31d105b6457f0f231231e86298ad0c51ea2f72dd96798bf6ae763ed7a892

The implementation is deliberately slow: it is a reference for verification, not a
replacement for cuBLAS training.
"""
from __future__ import annotations

import hashlib

import torch

from . import canonical_ops as c

DTYPE = c.DTYPE


def linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    out = c.affine_rows(c.mm(flat, weight.transpose(0, 1)),
                        torch.ones_like(bias), bias)
    return out.reshape(*shape[:-1], weight.shape[0])


def layer_norm(x, gamma, beta, eps=1e-5):
    return c.layer_norm_fixed(x, gamma, beta, eps)


def tanh_fixed(x):
    """tanh from exp and reciprocal: 1 - 2 / (exp(2x) + 1)."""
    return 1.0 - 2.0 * c.recip(c.exp_fixed(2.0 * x) + 1.0)


def gelu(x):
    """tanh approximation of GELU, built only from canonical primitives."""
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + tanh_fixed(inner))


def attention(h, w_q, b_q, w_k, b_k, w_v, b_v, w_o, b_o,
              heads, head_dim, mask):
    batch, seq, dim = h.shape
    flat = h.reshape(batch * seq, dim)
    q = linear(flat, w_q, b_q).reshape(batch, seq, heads, head_dim)
    k = linear(flat, w_k, b_k).reshape(batch, seq, heads, head_dim)
    v = linear(flat, w_v, b_v).reshape(batch, seq, heads, head_dim)
    scale = 1.0 / (head_dim ** 0.5)
    out = c.attention_heads(q, k, v, mask, scale)
    return linear(out.reshape(batch * seq, dim), w_o, b_o).reshape(batch, seq, dim)


def build_params(device="cpu", *, vocab=16, dim=16, heads=2, head_dim=8,
                 ffn=32, seq=8, batch=2):
    """Fixed, bounded parameters; no RNG, so the hash depends only on the code."""
    def param(shape):
        count = 1
        for size in shape:
            count *= size
        values = (torch.arange(count, dtype=DTYPE).reshape(*shape) % 128) - 64.0
        return (values * (1.0 / 64.0)).to(device)

    zeros = lambda size: torch.zeros(size, dtype=DTYPE, device=device)  # noqa: E731
    ones = lambda size: torch.ones(size, dtype=DTYPE, device=device)    # noqa: E731
    return {
        "tok": param((vocab, dim)),
        "pos": param((seq, dim)),
        "w_q": param((dim, dim)), "b_q": zeros(dim),
        "w_k": param((dim, dim)), "b_k": zeros(dim),
        "w_v": param((dim, dim)), "b_v": zeros(dim),
        "w_o": param((dim, dim)), "b_o": zeros(dim),
        "w1": param((ffn, dim)), "b1": zeros(ffn),
        "w2": param((dim, ffn)), "b2": zeros(dim),
        "g1": ones(dim), "be1": zeros(dim),
        "g2": ones(dim), "be2": zeros(dim),
        "out_w": param((vocab, dim)), "out_b": zeros(vocab),
        "heads": heads, "head_dim": head_dim, "seq": seq, "batch": batch,
    }


TOKENS = ((0, 1, 2, 3, 4, 5, 6, 7), (7, 6, 5, 4, 3, 2, 1, 0))
TARGETS = ((1, 2, 3, 4, 5, 6, 7, 0), (6, 5, 4, 3, 2, 1, 0, 7))


def training_step(device="cpu"):
    """One forward, backward and AdamW step; returns (loss, weight hash)."""
    params = build_params(device)
    learnable = {name: value.detach().clone().requires_grad_(True)
                 for name, value in params.items() if torch.is_tensor(value)}
    seq, batch = params["seq"], params["batch"]
    heads, head_dim = params["heads"], params["head_dim"]

    tokens = torch.tensor(TOKENS, dtype=torch.long, device=device)
    targets = torch.tensor(TARGETS, dtype=torch.long, device=device)
    mask = torch.full((seq, seq), -1e9, dtype=DTYPE, device=device).triu(1)

    h = c.embedding(learnable["tok"], tokens) + learnable["pos"].unsqueeze(0)
    normed = layer_norm(h, learnable["g1"], learnable["be1"])
    attended = attention(normed, learnable["w_q"], learnable["b_q"],
                         learnable["w_k"], learnable["b_k"],
                         learnable["w_v"], learnable["b_v"],
                         learnable["w_o"], learnable["b_o"],
                         heads, head_dim, mask)
    h = h + attended
    normed2 = layer_norm(h, learnable["g2"], learnable["be2"])
    hidden = gelu(linear(normed2, learnable["w1"], learnable["b1"]))
    h = h + linear(hidden, learnable["w2"], learnable["b2"])
    logits = linear(h, learnable["out_w"], learnable["out_b"])

    flat_logits = logits.reshape(batch * seq, -1)
    flat_targets = targets.reshape(batch * seq)
    probs = c.softmax_fixed(flat_logits)
    picked = probs.gather(1, flat_targets.unsqueeze(1)).squeeze(1)
    loss = c.sum_fixed(-c.log_fixed(picked).unsqueeze(0), 1)[0] * (1.0 / (batch * seq))
    loss.backward()

    settings = dict(lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01)
    updated = {}
    for name, value in learnable.items():
        grad = value.grad if value.grad is not None else torch.zeros_like(value)
        updated[name] = c.adamw_step(value.detach(), grad, **settings)

    digest = hashlib.sha256()
    for name in sorted(updated):
        digest.update(name.encode())
        digest.update(updated[name].detach().to("cpu").contiguous().numpy().tobytes())
    return float(loss.detach().cpu()), digest.hexdigest()
