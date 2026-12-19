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

# Optional CUDA fast path for the two matmul primitives.  The kernel
# (cuda_ext/det_gemm.cu) accumulates k = 0, 1, 2, ... with plain
# __fmul_rn/__fadd_rn pairs, which is bitwise the sequence the Python
# loops below perform, so the weight hash is unchanged.
_EXT = None
_EXT_TRIED = False

# Optional CUDA fast path for elementwise ops (cuda_ext/det_ops.cu).
_OPS_EXT = None
_OPS_EXT_TRIED = False


def _det_gemm_ext():
    global _EXT, _EXT_TRIED
    if not _EXT_TRIED:
        _EXT_TRIED = True
        try:
            from yuki.cuda_ext.load import load_det_gemm

            _EXT = load_det_gemm()
        except Exception:  # noqa: BLE001
            _EXT = None
    return _EXT


def _det_ops_ext():
    global _OPS_EXT, _OPS_EXT_TRIED
    if not _OPS_EXT_TRIED:
        _OPS_EXT_TRIED = True
        try:
            from yuki.cuda_ext.load import load_det_ops

            _OPS_EXT = load_det_ops()
        except Exception:  # noqa: BLE001
            _OPS_EXT = None
    return _OPS_EXT


def bits(x: torch.Tensor) -> torch.Tensor:
    """Reinterpret float32 as int32 (used by the bit-hack seeds)."""
    return x.contiguous().view(torch.int32)


def split_exponent(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Positive normal float -> (mantissa in [1, 2), biased exponent)."""
    raw = bits(x)
    exponent = ((raw >> 23) & 0xFF).to(torch.int32)
    mantissa = ((raw & 0x007FFFFF) | 0x3F800000).view(DTYPE)
    return mantissa, exponent


def _recip_raw(x: torch.Tensor) -> torch.Tensor:
    """1/x from the normalised mantissa; tiny inputs cannot overflow the iteration."""
    ext = _det_ops_ext()
    if ext is not None and x.is_cuda:
        try:
            return ext.det_recip(x.contiguous())
        except Exception:  # noqa: BLE001
            pass
    mantissa, exponent = split_exponent(x)
    y = 2.0 - mantissa
    for _ in range(6):
        y = y * (2.0 - mantissa * y)
    return torch.ldexp(y, 127 - exponent)


def _sqrt_raw(x: torch.Tensor) -> torch.Tensor:
    """sqrt(x) from a normalised mantissa and Newton for the reciprocal square root."""
    ext = _det_ops_ext()
    if ext is not None and x.is_cuda:
        try:
            return ext.det_sqrt(x.contiguous())
        except Exception:  # noqa: BLE001
            pass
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


def _sum_raw(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Sum one axis in explicit index order; no parallel tree reduction."""
    ext = _det_ops_ext()
    if ext is not None and x.is_cuda:
        try:
            if dim == 1:
                return ext.det_sum_dim1(x.contiguous())
            if dim == 0:
                return ext.det_sum_dim0(x.contiguous())
        except Exception:  # noqa: BLE001 — fall back to the Python path
            pass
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


def _mm_raw(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Matrix product with a fixed accumulation order (k = 0, 1, 2, ...).

    When the CUDA extension is available the kernel handles the inner loop in
    C++/CUDA with the same arithmetic sequence; otherwise falls back to the
    Python loop.
    """
    ext = _det_gemm_ext()
    if ext is not None and a.is_cuda:
        return ext.det_gemm(a.contiguous(), b.contiguous())
    out = torch.zeros((a.shape[0], b.shape[1]), dtype=DTYPE, device=a.device)
    for k in range(a.shape[1]):
        out = out + a[:, k : k + 1] * b[k : k + 1, :]
    return out


def _mm_batched(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Batched matrix product with the same fixed k-order accumulation.

    a: (B, M, K), b: (B, K, N) -> out: (B, M, N).
    For every batch element and every output cell the arithmetic sequence is
    exactly the one of ``_mm_raw`` applied per batch slice: k = 0, 1, 2, ...
    with one element-wise multiply-add per step.  Batching only widens the
    element-wise tensors; element-wise kernels are per-cell independent, so
    the results are bitwise identical to the per-batch loop while replacing
    B*K Python-level kernel launches with K.

    When the CUDA extension is available the batched kernel runs the inner
    k-loop in C++/CUDA with identical arithmetic order.
    """
    ext = _det_gemm_ext()
    if ext is not None and a.is_cuda:
        return ext.det_gemm_batched(a.contiguous(), b.contiguous())
    B, M, K = a.shape
    N = b.shape[2]
    out = torch.zeros((B, M, N), dtype=DTYPE, device=a.device)
    for k in range(K):
        out = out + a[:, :, k : k + 1] * b[:, k : k + 1, :]
    return out


def _sum_batched_dim1(x: torch.Tensor) -> torch.Tensor:
    """Batched fixed-order row sum for (B, R, C) -> (B, R).

    Same accumulation order as ``_sum_raw(x[b], 1)`` applied per batch slice;
    batching only widens the per-step element-wise tensors.
    """
    ext = _det_ops_ext()
    if ext is not None and x.is_cuda:
        try:
            return ext.det_sum_batched_dim1(x.contiguous())
        except Exception:  # noqa: BLE001
            pass
    total = torch.zeros((x.shape[0], x.shape[1]), dtype=DTYPE, device=x.device)
    for column in range(x.shape[2]):
        total = total + x[:, :, column]
    return total


def _exp_raw(x: torch.Tensor) -> torch.Tensor:
    """exp in float32 from range reduction and a Horner polynomial."""
    ext = _det_ops_ext()
    if ext is not None and x.is_cuda:
        try:
            return ext.det_exp(x.contiguous())
        except Exception:  # noqa: BLE001
            pass
    x = torch.clamp(x, -20.0, 20.0)
    k = torch.round(x * (1.0 / LN2))
    r = x - k * LN2
    p = 1.0 + r * (
        1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0)))))
    )
    return torch.ldexp(p, k.to(torch.int32))


def _log_raw(x: torch.Tensor) -> torch.Tensor:
    """Natural log from the exponent split and an atanh series."""
    ext = _det_ops_ext()
    if ext is not None and x.is_cuda:
        try:
            return ext.det_log(x.contiguous())
        except Exception:  # noqa: BLE001
            pass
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


def _softmax_raw(logits: torch.Tensor) -> torch.Tensor:
    ext = _det_ops_ext()
    if ext is not None and logits.is_cuda:
        try:
            return ext.det_softmax_rows(logits.contiguous())
        except Exception:  # noqa: BLE001
            pass
    shifted = logits - logits.max(dim=1, keepdim=True).values
    exps = exp_fixed(shifted)
    total = sum_fixed(exps, 1).unsqueeze(1)
    return exps * _recip_raw(total)


def adamw_step(param, grad, *, lr: float, beta1: float, beta2: float,
               eps: float, weight_decay: float, step: int = 1) -> torch.Tensor:
    """One AdamW update in a fixed order, using only the canonical primitives."""
    ext = _det_ops_ext()
    if ext is not None and param.is_cuda:
        try:
            return ext.det_adamw(
                param.contiguous(), grad.contiguous(),
                lr, beta1, beta2, eps, weight_decay, step,
            )
        except Exception:  # noqa: BLE001
            pass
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


# -- autograd-aware wrappers -------------------------------------------------
#
# The bit-level tricks in the raw implementations reinterpret float bits as integers,
# which breaks the autograd graph.  Each primitive therefore gets a Function whose
# forward runs the canonical implementation and whose backward is expressed with
# canonical operations as well, so gradients stay device-independent.


class _Recip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y = _recip_raw(x.detach())
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad):
        (y,) = ctx.saved_tensors
        return -grad * y * y


class _Sqrt(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y = _sqrt_raw(x.detach())
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad):
        (y,) = ctx.saved_tensors
        return grad * 0.5 * _recip_raw(y)


class _Exp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y = _exp_raw(x.detach())
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad):
        (y,) = ctx.saved_tensors
        return grad * y


class _Log(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y = _log_raw(x.detach())
        ctx.save_for_backward(x.detach())
        return y

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return grad * _recip_raw(x)


class _Softmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits):
        y = _softmax_raw(logits.detach())
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad):
        (y,) = ctx.saved_tensors
        inner = grad - _sum_raw(grad * y, 1).unsqueeze(1)
        return y * inner


def recip(x: torch.Tensor) -> torch.Tensor:
    """1/x, differentiable, built from canonical operations."""
    return _Recip.apply(x)


def sqrt_fixed(x: torch.Tensor) -> torch.Tensor:
    """sqrt(x), differentiable, built from canonical operations."""
    return _Sqrt.apply(x)


def exp_fixed(x: torch.Tensor) -> torch.Tensor:
    """exp(x), differentiable, built from canonical operations."""
    return _Exp.apply(x)


def log_fixed(x: torch.Tensor) -> torch.Tensor:
    """log(x), differentiable, built from canonical operations."""
    return _Log.apply(x)


def softmax_fixed(logits: torch.Tensor) -> torch.Tensor:
    """Row softmax, differentiable, built from canonical operations."""
    return _Softmax.apply(logits)



class _MatMul(torch.autograd.Function):
    """2-D matmul whose backward is a fixed-order loop, never an atomic accumulation."""

    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a.detach(), b.detach())
        return _mm_raw(a.detach(), b.detach())

    @staticmethod
    def backward(ctx, grad):
        a, b = ctx.saved_tensors
        grad = grad.detach().contiguous()
        return _mm_raw(grad, b.transpose(0, 1)), _mm_raw(a.transpose(0, 1), grad)


class _SumFixed(torch.autograd.Function):
    """Sum over one axis; backward broadcasts by a deterministic copy."""

    @staticmethod
    def forward(ctx, x, dim):
        ctx.dim = dim
        ctx.shape = x.shape
        return _sum_raw(x.detach(), dim)

    @staticmethod
    def backward(ctx, grad):
        if ctx.dim == 1:
            return grad.detach().unsqueeze(1).expand(ctx.shape).contiguous(), None
        return grad.detach().unsqueeze(0).expand(ctx.shape).contiguous(), None


class _Embedding(torch.autograd.Function):
    """Row gather with a deterministic scatter in index order (no atomics)."""

    @staticmethod
    def forward(ctx, weight, indices):
        ctx.save_for_backward(indices.detach())
        ctx.weight_shape = weight.shape
        flat = indices.detach().reshape(-1)
        gathered = weight.detach().index_select(0, flat)
        return gathered.reshape(*indices.shape, weight.shape[1])

    @staticmethod
    def backward(ctx, grad):
        (indices,) = ctx.saved_tensors
        flat = indices.reshape(-1)
        grad_flat = grad.detach().reshape(-1, ctx.weight_shape[1])
        # GPU fast path: sequential scatter via det_embedding_bwd
        ext = _det_ops_ext()
        if ext is not None and grad_flat.is_cuda:
            try:
                return ext.det_embedding_bwd(
                    grad_flat.contiguous(),
                    flat.to(torch.int32).contiguous(),
                    ctx.weight_shape[0],
                    ctx.weight_shape[1],
                ), None
            except Exception:  # noqa: BLE001
                pass
        accumulated = torch.zeros(ctx.weight_shape, dtype=grad.dtype, device=grad.device)
        for position in range(flat.shape[0]):
            row = int(flat[position].item())
            accumulated[row] = accumulated[row] + grad_flat[position]
        return accumulated, None


def mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Fixed-order matrix product, differentiable."""
    if a.dim() != 2 or b.dim() != 2:
        raise ValueError("canonical mm is defined for 2-D tensors")
    return _MatMul.apply(a, b)


def sum_fixed(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Fixed-order sum, differentiable."""
    return _SumFixed.apply(x, dim)


def embedding(weight: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Deterministic embedding lookup, differentiable."""
    return _Embedding.apply(weight, indices)



class _AffineRows(torch.autograd.Function):
    """y = x * gamma + beta for 1-D gamma/beta over the last axis.

    The backward reductions over leading axes go through ``_sum_raw`` so they cannot be
    replaced by a device-specific parallel reduction.
    """

    @staticmethod
    def forward(ctx, x, gamma, beta):
        ctx.save_for_backward(x.detach(), gamma.detach())
        return x.detach() * gamma.detach() + beta.detach()

    @staticmethod
    def backward(ctx, grad):
        x, gamma = ctx.saved_tensors
        grad = grad.detach()
        flat_grad = grad.reshape(-1, grad.shape[-1])
        d_gamma = _sum_raw(flat_grad * x.reshape(-1, x.shape[-1]), 0)
        return grad * gamma, d_gamma, _sum_raw(flat_grad, 0)


def affine_rows(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """Deterministic per-row affine transform, differentiable."""
    return _AffineRows.apply(x, gamma, beta)



class _Attention(torch.autograd.Function):
    """Scaled dot-product attention with a manual, fixed-order backward.

    q, k, v: (batch, seq, heads, head_dim); mask: (seq, seq) additive.

    Phase-1 optimisation: batch and head dimensions are merged into one
    leading dimension B = batch * heads, and every matrix product runs
    through ``_mm_batched`` so the Python-level loop is over the K dimension
    only.  ``_mm_batched`` accumulates k = 0, 1, 2, ... in exactly the order
    ``_mm_raw`` used per head, and the softmax rows are unchanged by the
    (B*seq, seq) flattening, so every output element performs the same
    arithmetic sequence as before and the weight hash is preserved.
    """

    @staticmethod
    def forward(ctx, q, k, v, mask, scale):
        qd, kd, vd, md = q.detach(), k.detach(), v.detach(), mask.detach()
        batch, seq, heads, head_dim = qd.shape
        B = batch * heads

        # (batch, seq, heads, head_dim) -> (B, seq, head_dim)
        qf = qd.permute(0, 2, 1, 3).reshape(B, seq, head_dim)
        kf = kd.permute(0, 2, 1, 3).reshape(B, seq, head_dim)
        vf = vd.permute(0, 2, 1, 3).reshape(B, seq, head_dim)

        # scores: (B, seq, seq)
        scores = _mm_batched(qf, kf.transpose(1, 2)) * scale + md.unsqueeze(0)
        # row softmax: flatten to (B*seq, seq); rows are independent
        probs = _softmax_raw(scores.reshape(B * seq, seq)).reshape(B, seq, seq)
        # out: (B, seq, head_dim)
        out_f = _mm_batched(probs, vf)

        out_full = out_f.reshape(batch, heads, seq, head_dim).permute(0, 2, 1, 3)
        probs_full = probs.reshape(batch, heads, seq, seq).permute(0, 2, 1, 3)
        ctx.save_for_backward(qd, kd, vd, probs_full)
        ctx.scale = scale
        return out_full

    @staticmethod
    def backward(ctx, grad):
        q, k, v, probs_all = ctx.saved_tensors
        scale = ctx.scale
        grad = grad.detach()
        batch, seq, heads, head_dim = q.shape
        B = batch * heads

        qf = q.permute(0, 2, 1, 3).reshape(B, seq, head_dim)
        kf = k.permute(0, 2, 1, 3).reshape(B, seq, head_dim)
        vf = v.permute(0, 2, 1, 3).reshape(B, seq, head_dim)
        probs = probs_all.permute(0, 2, 1, 3).reshape(B, seq, seq)
        d_out = grad.permute(0, 2, 1, 3).reshape(B, seq, head_dim)

        dvf = _mm_batched(probs.transpose(1, 2), d_out)
        d_probs = _mm_batched(d_out, vf.transpose(1, 2))
        inner = d_probs - _sum_batched_dim1(d_probs * probs).unsqueeze(2)
        d_scores = probs * inner
        dqf = _mm_batched(d_scores, kf) * scale
        dkf = _mm_batched(d_scores.transpose(1, 2), qf) * scale

        dq = dqf.reshape(batch, heads, seq, head_dim).permute(0, 2, 1, 3)
        dk = dkf.reshape(batch, heads, seq, head_dim).permute(0, 2, 1, 3)
        dv = dvf.reshape(batch, heads, seq, head_dim).permute(0, 2, 1, 3)
        return dq, dk, dv, None, None


def attention_heads(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                    mask: torch.Tensor, scale: float) -> torch.Tensor:
    """Attention over (batch, seq, heads, head_dim), differentiable and deterministic."""
    return _Attention.apply(q, k, v, mask, scale)



class _LayerNorm(torch.autograd.Function):
    """LayerNorm over the last axis with a manual backward.

    Every reduction in both directions goes through ``_sum_raw``; the alternative is
    torch's native reduction, which is ordered differently on CPU and GPU.
    """

    @staticmethod
    def forward(ctx, x, gamma, beta, eps):
        xd, gd, bd = x.detach(), gamma.detach(), beta.detach()
        shape = xd.shape
        n = shape[-1]
        flat = xd.reshape(-1, n)
        mean = _sum_raw(flat, 1) * (1.0 / n)
        centred = flat - mean.unsqueeze(1)
        variance = _sum_raw(centred * centred, 1) * (1.0 / n)
        inv = _recip_raw(_sqrt_raw(variance + eps))
        normal = centred * inv.unsqueeze(1)
        ctx.save_for_backward(xd, gd, centred, inv)
        ctx.n = n
        ctx.x_shape = shape
        ctx.eps = eps
        return (gd * normal + bd).reshape(shape)

    @staticmethod
    def backward(ctx, grad):
        x, gamma, centred, inv = ctx.saved_tensors
        grad = grad.detach()
        n = int(ctx.n)
        flat_grad = grad.reshape(-1, x.shape[-1])
        d_normal = flat_grad * gamma
        d_inv = _sum_raw(d_normal * centred, 1)
        d_variance = d_inv * (-0.5 * inv * inv * inv)
        d_mean = _sum_raw(-d_normal * inv.unsqueeze(1), 1) + d_variance * (
            _sum_raw(-2.0 * centred, 1) * (1.0 / n))
        d_x = (d_normal * inv.unsqueeze(1)
               + d_variance.unsqueeze(1) * (2.0 * centred * (1.0 / n))
               + d_mean.unsqueeze(1) * (1.0 / n))
        d_gamma = _sum_raw(flat_grad * (centred * inv.unsqueeze(1)), 0)
        d_beta = _sum_raw(flat_grad, 0)
        return d_x.reshape(ctx.x_shape), d_gamma, d_beta, None


def layer_norm_fixed(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor,
                     eps: float = 1e-5) -> torch.Tensor:
    """LayerNorm over the last axis, differentiable and deterministic."""
    return _LayerNorm.apply(x, gamma, beta, eps)
