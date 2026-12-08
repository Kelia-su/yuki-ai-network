"""Canonical transformer block: the step must be bitwise reproducible."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from yuki import canonical_ops as c
from yuki.canonical_model import (
    TARGETS,
    TOKENS,
    attention,
    build_params,
    gelu,
    layer_norm,
    linear,
    training_step,
)

GOLDEN_HASH = "3abe31d105b6457f0f231231e86298ad0c51ea2f72dd96798bf6ae763ed7a892"
GOLDEN_LOSS = 6.825744152069092


def test_cpu_step_matches_the_golden_hash():
    loss, digest = training_step("cpu")
    assert digest == GOLDEN_HASH
    assert loss == GOLDEN_LOSS


def test_cpu_step_is_reproducible():
    assert training_step("cpu")[1] == training_step("cpu")[1]


def test_layer_norm_and_gelu_are_finite():
    x = torch.arange(16, dtype=c.DTYPE).reshape(4, 4) / 8.0 - 1.0
    gamma = torch.ones(4, dtype=c.DTYPE)
    beta = torch.zeros(4, dtype=c.DTYPE)
    assert torch.isfinite(layer_norm(x, gamma, beta)).all()
    assert torch.isfinite(gelu(x)).all()


def test_gradients_are_finite_and_nonzero():
    params = build_params("cpu")
    learnable = {name: value.detach().clone().requires_grad_(True)
                 for name, value in params.items() if torch.is_tensor(value)}
    seq, batch = params["seq"], params["batch"]
    heads, head_dim = params["heads"], params["head_dim"]
    tokens = torch.tensor(TOKENS, dtype=torch.long)
    targets = torch.tensor(TARGETS, dtype=torch.long)
    mask = torch.full((seq, seq), -1e9, dtype=c.DTYPE).triu(1)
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
    probs = c.softmax_fixed(logits.reshape(batch * seq, -1))
    picked = probs.gather(1, targets.reshape(-1).unsqueeze(1)).squeeze(1)
    loss = c.sum_fixed(-c.log_fixed(picked).unsqueeze(0), 1)[0] * (1.0 / (batch * seq))
    loss.backward()
    for name, value in learnable.items():
        assert value.grad is not None, name
        assert torch.isfinite(value.grad).all(), name
    assert float(learnable["w_o"].grad.abs().max()) > 0
