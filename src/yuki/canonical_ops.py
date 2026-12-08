"""Device-independent arithmetic primitives for canonical training (L1).

The experiment that produced this module: a training step written only from
``add``, ``subtract``, ``multiply``, comparison, ``where``, bit-cast and integer
operations produces the same weight hash on an RTX 3070 (Windows), an RTX 5060
(Windows), an RTX 5060 (Linux) and a CPU.  The same step written with PyTorch's ``/``,
``sqrt`` or ``sum`` does not: the CUDA build uses approximate instructions for the
first two, and a parallel tree reduction for the third, so results differ by an ulp and
the hash changes.

Measured on torch 2.10.0+cu128 (and 2.15.0+cpu on the CPU side):

    bitwise identical across CPU/GPU : add, sub, mul, compare, where, bitcast,
                                       integer ops, ldexp, round, clamp, gather
    bitwise different                : divide, sqrt, sum(dim=...)

So the canonical specification uses the first list only, and rebuilds the rest:

    recip(x)      mantissa normalisation + Newton
    sqrt(x)       normalised mantissa + Newton for the reciprocal square root
    sum(x, dim)   explicit sequential accumulation
    exp(x)        range reduction + Horner polynomial
    log(x)        exponent split + atanh series
    matmul        explicit loop over the inner dimension

Every operation is a separate element-wise kernel, so no fused multiply-add can appear
and the reduction order is the source order.  This is slower than cuBLAS by a large
factor and is meant for verification, not for bulk training.
"""
from __future__ import annotations

import torch

DTYPE = torch.float32
MAGIC_RECIP = 0x7EF311C3
MAGIC_RSQRT = 0x5F3759DF
LN2 = 0.6931471805599453


def bits(x: torch.Tensor) -> torch.Tensor:
    """Reinterpret float32 as int32 (used by the bit-hack seeds)."""
    return x.contiguous().view(torch.int32)


def split_exponent(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Positive normal float -> (mantissa in [1, 2), biased exponent)."""
    raw = bits(x)
    exponent = ((raw >> 23) & 0xFF).to(torch.int32)
    mantissa = ((raw & 0x007FFFFF) | 0x3F800000).view(DTYPE)
    return mantissa, exponent


def recip(x: torch.Tensor) -> torch.Tensor:
    """1/x from the normalised mantissa; tiny inputs cannot overflow the iteration."""
    mantissa, exponent = split_exponent(x)
    y = 2.0 - mantissa
    for _ in range(6):
        y = y * (2.0 - mantissa * y)
    return torch.ldexp(y, 127 - exponent)


def sqrt_fixed(x: torch.Tensor) -> torch.Tensor:
    """sqrt(x) from a normalised mantissa and Newton for the reciprocal square root."""
    mantissa, exponent = split_exponent(x)
    e2 = exponent - 127
    odd = (e2 & 1) == 1
    mantissa = torch.where(odd, mantissa * 2.0, mantissa)
    e2 = torch.where(odd, e2 - 1, e2)
    y = (MAGIC_RSQRT - (bits(mantissa) >> 1)).view(DTYPE)
    for _ in range(5):
        t = y * y
        t = mantissa * t
        t = 0.5 * t
        t = 1.5 - t
        y = y * t
    return torch.ldexp(mantissa * y, e2 // 2)


def sum_fixed(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Sum one axis in explicit index order; no parallel tree reduction."""
    if dim == 1:
        total = torch.zeros((x.shape[0],), dtype=DTYPE, device=x.device)
        for column in range(x.shape[1]):
            total = total + x[:, column]
        return total
    if dim == 0:
        total = torch.zeros((x.shape[1],), dtype=DTYPE, device=x.device)
        for row in range(x.shape[0]):
            total = total + x[row, :]
        return total
    raise ValueError("only dim 0 or 1 is part of the canonical specification")


def mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Matrix product with a fixed accumulation order (k = 0, 1, 2, ...)."""
    out = torch.zeros((a.shape[0], b.shape[1]), dtype=DTYPE, device=a.device)
    for k in range(a.shape[1]):
        out = out + a[:, k : k + 1] * b[k : k + 1, :]
    return out


def exp_fixed(x: torch.Tensor) -> torch.Tensor:
    """exp in float32 from range reduction and a Horner polynomial."""
    x = torch.clamp(x, -20.0, 20.0)
    k = torch.round(x * (1.0 / LN2))
    r = x - k * LN2
    p = 1.0 + r * (
        1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0)))))
    )
    return torch.ldexp(p, k.to(torch.int32))


def log_fixed(x: torch.Tensor) -> torch.Tensor:
    """Natural log from the exponent split and an atanh series."""
    raw = bits(x)
    exponent = ((raw >> 23) & 0xFF).to(DTYPE) - 127.0
    mantissa = ((raw & 0x007FFFFF) | 0x3F800000).view(DTYPE)
    big = mantissa > 1.4142135
    mantissa = torch.where(big, mantissa * 0.5, mantissa)
    exponent = torch.where(big, exponent + 1.0, exponent)
    z = (mantissa - 1.0) * recip(mantissa + 1.0)
    z2 = z * z
    series = z * (2.0 + z2 * (2.0 / 3.0 + z2 * (2.0 / 5.0 + z2 * (2.0 / 7.0))))
    return exponent * LN2 + series


def softmax_fixed(logits: torch.Tensor) -> torch.Tensor:
    shifted = logits - logits.max(dim=1, keepdim=True).values
    exps = exp_fixed(shifted)
    total = sum_fixed(exps, 1).unsqueeze(1)
    return exps * recip(total)


def adamw_step(param, grad, *, lr: float, beta1: float, beta2: float,
               eps: float, weight_decay: float, step: int = 1) -> torch.Tensor:
    """One AdamW update in a fixed order, using only the canonical primitives."""
    one_minus_beta1 = 1.0 - beta1
    one_minus_beta2 = 1.0 - beta2
    m = one_minus_beta1 * grad
    v = (one_minus_beta2 * grad) * grad
    correction1 = 1.0 - beta1 ** step
    correction2 = 1.0 - beta2 ** step
    mhat = m * recip(torch.full_like(m, correction1))
    vhat = v * recip(torch.full_like(v, correction2))
    denom = sqrt_fixed(vhat) + eps
    decayed = param - (lr * weight_decay) * param
    return decayed - (lr * mhat) * recip(denom)
