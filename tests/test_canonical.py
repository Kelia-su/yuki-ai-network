"""Canonical L1 arithmetic: the primitives must be exact and reproducible."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from yuki import canonical_ops as c


def test_reciprocal_is_accurate_and_positive():
    x = torch.tensor([0.5, 1.0, 3.0, 1e-6, 1e6], dtype=c.DTYPE)
    value = c.recip(x)
    assert torch.all(value > 0)
    relative = ((value * x) - 1.0).abs()
    assert float(relative.max()) < 1e-5


def test_sqrt_matches_expected_magnitude():
    x = torch.tensor([1.0, 2.0, 9.0, 1e-4, 1e4], dtype=c.DTYPE)
    value = c.sqrt_fixed(x)
    relative = ((value * value) / x - 1.0).abs()
    assert float(relative.max()) < 1e-5


def test_fixed_sum_matches_torch_on_exact_values():
    x = torch.tensor([[0.5, 0.25, 0.125], [1.0, 2.0, 4.0]], dtype=c.DTYPE)
    assert torch.equal(c.sum_fixed(x, 1), x.sum(dim=1))
    assert torch.equal(c.sum_fixed(x, 0), x.sum(dim=0))


def test_exp_and_log_are_inverse_in_range():
    x = torch.tensor([-3.0, -1.0, 0.0, 0.5, 2.0], dtype=c.DTYPE)
    value = c.log_fixed(c.exp_fixed(x))
    assert float((value - x).abs().max()) < 1e-5


def test_matmul_matches_manual_order_on_exact_values():
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=c.DTYPE)
    b = torch.tensor([[5.0, 6.0], [7.0, 8.0]], dtype=c.DTYPE)
    expected = torch.tensor([[19.0, 22.0], [43.0, 50.0]], dtype=c.DTYPE)
    assert torch.equal(c.mm(a, b), expected)


def test_canonical_step_is_reproducible_on_cpu():
    """The step must hash identically when repeated in the same interpreter."""
    import hashlib

    def run():
        batch, dim, hidden, vocab = 4, 8, 16, 6
        x = torch.arange(batch * dim, dtype=c.DTYPE).reshape(batch, dim) * (1.0 / 64.0) - 1.0
        targets = torch.tensor([0, 3, 5, 1], dtype=torch.long)
        w1 = (torch.arange(hidden * dim, dtype=c.DTYPE).reshape(hidden, dim) - 100.0) * (1.0 / 128.0)
        b1 = torch.zeros(hidden, dtype=c.DTYPE)
        w2 = (torch.arange(vocab * hidden, dtype=c.DTYPE).reshape(vocab, hidden) - 40.0) * (1.0 / 96.0)
        b2 = torch.zeros(vocab, dtype=c.DTYPE)
        h = c.mm(x, w1.transpose(0, 1)) + b1
        a = torch.where(h > 0, h, torch.zeros_like(h))
        logits = c.mm(a, w2.transpose(0, 1)) + b2
        probs = c.softmax_fixed(logits)
        dlogits = probs.clone()
        dlogits[torch.arange(batch), targets] -= 1.0
        dlogits = dlogits * (1.0 / batch)
        da = c.mm(dlogits, w2)
        dw2 = c.mm(dlogits.transpose(0, 1), a)
        db2 = c.sum_fixed(dlogits, 0)
        dh = torch.where(h > 0, da, torch.zeros_like(da))
        dw1 = c.mm(dh.transpose(0, 1), x)
        db1 = c.sum_fixed(dh, 0)
        settings = dict(lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01)
        w1 = c.adamw_step(w1, dw1, **settings)
        b1 = c.adamw_step(b1, db1, **settings)
        w2 = c.adamw_step(w2, dw2, **settings)
        b2 = c.adamw_step(b2, db2, **settings)
        digest = hashlib.sha256()
        for name, tensor in (("w1", w1), ("b1", b1), ("w2", w2), ("b2", b2)):
            digest.update(name.encode())
            digest.update(tensor.contiguous().numpy().tobytes())
        return digest.hexdigest()

    assert run() == run()
