/*
 * det_ops.cu — Deterministic elementwise CUDA kernels for the Yuki canonical
 * training path.
 *
 * Every kernel mirrors the Python implementation in canonical_ops.py:
 *   - all arithmetic uses __fadd_rn / __fmul_rn (no FMA fusion)
 *   - reductions accumulate strictly in index order (no warp shuffle / atomics)
 *   - bit-hacks use __float_as_int / __int_as_float
 *   - ldexp via __ldexpf
 *
 * Exported (pybind11):
 *   det_sum_dim1(x)            (R,C)->( R,)   sequential col sum
 *   det_sum_dim0(x)            (R,C)->( C,)   sequential row sum
 *   det_sum_batched_dim1(x)    (B,R,C)->(B,R) sequential col sum
 *   det_recip(x)               1/x  Newton 6 steps
 *   det_sqrt(x)                sqrt Newton 5 steps
 *   det_exp(x)                 exp  Horner polynomial
 *   det_log(x)                 log  atanh series
 *   det_softmax_rows(x)        row-wise softmax (sequential max/sum)
 *   det_embedding_bwd(g,idx,V,D)  scatter in index order
 *   det_adamw(p,g,lr,b1,b2,eps,wd,step)  AdamW update
 */

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// ---------------------------------------------------------------------------
// Exact float32 constants matching Python literals after f32 narrowing
// ---------------------------------------------------------------------------
#define LN2f    0.693147182464599609375f
#define R_LN2f  1.44269502162933349609375f
#define C6f     0.16666667163372039794921875f
#define C24f    0.0416666679084300994873046875f
#define C120f   0.008333333767950534820556640625f
#define C720f   0.001388888922519981861114501953125f
#define SQ2LIM  1.41421353816986083984375f
#define C23f    0.666666686534881591796875f
#define C25f    0.4000000059604644775390625f
#define C27f    0.2857142984867095947265625f
#define MAGIC_RSQRT 0x5F3759DF

// ---------------------------------------------------------------------------
// 1. det_sum_dim1: (R, C) -> (R,)   sum over columns in order 0..C-1
// ---------------------------------------------------------------------------
__global__ void sum_dim1_kernel(const float* __restrict__ x,
                                 float* __restrict__ out,
                                 int R, int C)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    float acc = 0.0f;
    for (int c = 0; c < C; ++c)
        acc = __fadd_rn(acc, x[r * C + c]);
    out[r] = acc;
}

torch::Tensor det_sum_dim1(torch::Tensor x) {
    TORCH_CHECK(x.dim() == 2, "det_sum_dim1: need 2-D input");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "det_sum_dim1: float32 only");
    x = x.contiguous();
    int R = x.size(0), C = x.size(1);
    auto out = torch::zeros({R}, x.options());
    int threads = 256;
    int blocks = (R + threads - 1) / threads;
    sum_dim1_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), R, C);
    return out;
}

// ---------------------------------------------------------------------------
// 2. det_sum_dim0: (R, C) -> (C,)   sum over rows in order 0..R-1
// ---------------------------------------------------------------------------
__global__ void sum_dim0_kernel(const float* __restrict__ x,
                                 float* __restrict__ out,
                                 int R, int C)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float acc = 0.0f;
    for (int r = 0; r < R; ++r)
        acc = __fadd_rn(acc, x[r * C + c]);
    out[c] = acc;
}

torch::Tensor det_sum_dim0(torch::Tensor x) {
    TORCH_CHECK(x.dim() == 2, "det_sum_dim0: need 2-D input");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "det_sum_dim0: float32 only");
    x = x.contiguous();
    int R = x.size(0), C = x.size(1);
    auto out = torch::zeros({C}, x.options());
    int threads = 256;
    int blocks = (C + threads - 1) / threads;
    sum_dim0_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), R, C);
    return out;
}

// ---------------------------------------------------------------------------
// 3. det_sum_batched_dim1: (B, R, C) -> (B, R)   sum over C in order
// ---------------------------------------------------------------------------
__global__ void sum_batched_dim1_kernel(const float* __restrict__ x,
                                         float* __restrict__ out,
                                         int B, int R, int C)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * R;
    if (idx >= total) return;
    int b = idx / R;
    int r = idx % R;
    float acc = 0.0f;
    const float* row = x + (b * R + r) * C;
    for (int c = 0; c < C; ++c)
        acc = __fadd_rn(acc, row[c]);
    out[b * R + r] = acc;
}

torch::Tensor det_sum_batched_dim1(torch::Tensor x) {
    TORCH_CHECK(x.dim() == 3, "det_sum_batched_dim1: need 3-D input");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "det_sum_batched_dim1: float32 only");
    x = x.contiguous();
    int B = x.size(0), R = x.size(1), C = x.size(2);
    auto out = torch::zeros({B, R}, x.options());
    int threads = 256;
    int blocks = (B * R + threads - 1) / threads;
    sum_batched_dim1_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), B, R, C);
    return out;
}

// ---------------------------------------------------------------------------
// 4. det_recip: element-wise 1/x Newton 6 steps
// ---------------------------------------------------------------------------
__global__ void recip_kernel(const float* __restrict__ x,
                              float* __restrict__ out, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int raw  = __float_as_int(x[i]);
    int exp_ = (raw >> 23) & 0xFF;
    float m  = __int_as_float((raw & 0x007FFFFF) | 0x3F800000);
    float y  = __fadd_rn(2.0f, -m);
    for (int s = 0; s < 6; ++s)
        y = __fmul_rn(y, __fadd_rn(2.0f, -__fmul_rn(m, y)));
    out[i] = __ldexpf(y, 127 - exp_);
}

torch::Tensor det_recip(torch::Tensor x) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "det_recip: float32 only");
    x = x.contiguous();
    int N = x.numel();
    auto out = torch::empty_like(x);
    recip_kernel<<<(N+255)/256, 256>>>(x.data_ptr<float>(), out.data_ptr<float>(), N);
    return out;
}

// ---------------------------------------------------------------------------
// 5. det_sqrt: element-wise sqrt Newton 5 steps
// ---------------------------------------------------------------------------
__global__ void sqrt_kernel(const float* __restrict__ x,
                             float* __restrict__ out, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int raw   = __float_as_int(x[i]);
    int exp_b = (raw >> 23) & 0xFF;
    float m   = __int_as_float((raw & 0x007FFFFF) | 0x3F800000);
    int e2    = exp_b - 127;
    if (e2 & 1) { m = __fmul_rn(m, 2.0f); e2 -= 1; }
    float y = __int_as_float(MAGIC_RSQRT - (__float_as_int(m) >> 1));
    for (int s = 0; s < 5; ++s) {
        float t = __fmul_rn(y, y);
        t = __fmul_rn(m, t);
        t = __fmul_rn(0.5f, t);
        t = __fadd_rn(1.5f, -t);
        y = __fmul_rn(y, t);
    }
    out[i] = __ldexpf(__fmul_rn(m, y), e2 / 2);
}

torch::Tensor det_sqrt(torch::Tensor x) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "det_sqrt: float32 only");
    x = x.contiguous();
    int N = x.numel();
    auto out = torch::empty_like(x);
    sqrt_kernel<<<(N+255)/256, 256>>>(x.data_ptr<float>(), out.data_ptr<float>(), N);
    return out;
}

// ---------------------------------------------------------------------------
// 6. det_exp: element-wise exp via range reduction + Horner polynomial
//    Python: clamp(-20,20); k = round(x/ln2); r = x - k*ln2;
//            p = Horner to degree 6; ldexp(p, k)
// ---------------------------------------------------------------------------
__global__ void exp_kernel(const float* __restrict__ x,
                            float* __restrict__ out, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float xv = x[i];
    xv = fminf(fmaxf(xv, -20.0f), 20.0f);
    float kf = rintf(__fmul_rn(xv, R_LN2f));
    int   k  = (int)kf;
    float r  = __fadd_rn(xv, -__fmul_rn(kf, LN2f));
    // Horner: 1 + r*(1 + r*(1/2 + r*(1/6 + r*(1/24 + r*(1/120 + r*(1/720))))))
    float p = C720f;
    p = __fadd_rn(C120f, __fmul_rn(r, p));
    p = __fadd_rn(C24f,  __fmul_rn(r, p));
    p = __fadd_rn(C6f,   __fmul_rn(r, p));
    p = __fadd_rn(0.5f,  __fmul_rn(r, p));
    p = __fadd_rn(1.0f,  __fmul_rn(r, p));
    p = __fadd_rn(1.0f,  __fmul_rn(r, p));
    out[i] = __ldexpf(p, k);
}

torch::Tensor det_exp(torch::Tensor x) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "det_exp: float32 only");
    x = x.contiguous();
    int N = x.numel();
    auto out = torch::empty_like(x);
    exp_kernel<<<(N+255)/256, 256>>>(x.data_ptr<float>(), out.data_ptr<float>(), N);
    return out;
}

// ---------------------------------------------------------------------------
// 7. det_log: element-wise natural log via atanh series
//    Python: split exponent; fold mantissa > sqrt(2) by halving;
//            z = (m-1)/(m+1); log = exp*ln2 + 2*atanh(z) series
// ---------------------------------------------------------------------------
__global__ void log_kernel(const float* __restrict__ x,
                            float* __restrict__ out, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int raw  = __float_as_int(x[i]);
    float ef = (float)((raw >> 23) & 0xFF) - 127.0f;
    float m  = __int_as_float((raw & 0x007FFFFF) | 0x3F800000);
    if (m > SQ2LIM) { m = __fmul_rn(m, 0.5f); ef = __fadd_rn(ef, 1.0f); }
    // recip of (m+1): Newton 6 steps
    float denom = __fadd_rn(m, 1.0f);
    int dr   = __float_as_int(denom);
    int de_  = (dr >> 23) & 0xFF;
    float dm = __int_as_float((dr & 0x007FFFFF) | 0x3F800000);
    float ry = __fadd_rn(2.0f, -dm);
    for (int s = 0; s < 6; ++s)
        ry = __fmul_rn(ry, __fadd_rn(2.0f, -__fmul_rn(dm, ry)));
    ry = __ldexpf(ry, 127 - de_);
    float z  = __fmul_rn(__fadd_rn(m, -1.0f), ry);
    float z2 = __fmul_rn(z, z);
    // 2*z*(1 + z2/3 + z2^2/5 + z2^3/7)
    float s_ = C27f;
    s_ = __fadd_rn(C25f, __fmul_rn(z2, s_));
    s_ = __fadd_rn(C23f, __fmul_rn(z2, s_));
    s_ = __fadd_rn(1.0f, __fmul_rn(z2, s_));
    s_ = __fmul_rn(__fmul_rn(2.0f, z), s_);
    out[i] = __fadd_rn(__fmul_rn(ef, LN2f), s_);
}

torch::Tensor det_log(torch::Tensor x) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "det_log: float32 only");
    x = x.contiguous();
    int N = x.numel();
    auto out = torch::empty_like(x);
    log_kernel<<<(N+255)/256, 256>>>(x.data_ptr<float>(), out.data_ptr<float>(), N);
    return out;
}

// ---------------------------------------------------------------------------
// 8. det_softmax_rows: (rows, cols) row-wise softmax — sequential max+sum
//    Python: shifted = x - x.max(dim=1); exps = exp(shifted);
//            total = sum(exps,1); return exps * recip(total)
//    Each row is handled by ONE thread to guarantee order.
// ---------------------------------------------------------------------------
__global__ void softmax_rows_kernel(const float* __restrict__ x,
                                     float* __restrict__ out,
                                     int rows, int cols)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* row_in  = x   + r * cols;
    float*       row_out = out + r * cols;

    // sequential max
    float mx = row_in[0];
    for (int c = 1; c < cols; ++c)
        mx = fmaxf(mx, row_in[c]);

    // exp of shifted — inline exp_kernel logic
    float sum = 0.0f;
    for (int c = 0; c < cols; ++c) {
        float xv = __fadd_rn(row_in[c], -mx);
        xv = fminf(fmaxf(xv, -20.0f), 20.0f);
        float kf = rintf(__fmul_rn(xv, R_LN2f));
        int   k  = (int)kf;
        float rv = __fadd_rn(xv, -__fmul_rn(kf, LN2f));
        float p  = C720f;
        p = __fadd_rn(C120f, __fmul_rn(rv, p));
        p = __fadd_rn(C24f,  __fmul_rn(rv, p));
        p = __fadd_rn(C6f,   __fmul_rn(rv, p));
        p = __fadd_rn(0.5f,  __fmul_rn(rv, p));
        p = __fadd_rn(1.0f,  __fmul_rn(rv, p));
        p = __fadd_rn(1.0f,  __fmul_rn(rv, p));
        p = __ldexpf(p, k);
        row_out[c] = p;
        sum = __fadd_rn(sum, p);
    }

    // recip of sum — Newton 6 steps
    int sr   = __float_as_int(sum);
    int se_  = (sr >> 23) & 0xFF;
    float sm = __int_as_float((sr & 0x007FFFFF) | 0x3F800000);
    float ry = __fadd_rn(2.0f, -sm);
    for (int s = 0; s < 6; ++s)
        ry = __fmul_rn(ry, __fadd_rn(2.0f, -__fmul_rn(sm, ry)));
    ry = __ldexpf(ry, 127 - se_);

    for (int c = 0; c < cols; ++c)
        row_out[c] = __fmul_rn(row_out[c], ry);
}

torch::Tensor det_softmax_rows(torch::Tensor x) {
    TORCH_CHECK(x.dim() == 2, "det_softmax_rows: need 2-D input");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "det_softmax_rows: float32 only");
    x = x.contiguous();
    int rows = x.size(0), cols = x.size(1);
    auto out = torch::empty_like(x);
    softmax_rows_kernel<<<(rows+255)/256, 256>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
    return out;
}

// ---------------------------------------------------------------------------
// 9. det_embedding_bwd: scatter grad in index order i=0..N-1, no atomicAdd
//    Python: for i in range(N): out[idx[i]] += grad[i]
//    One thread handles the full scatter (sequential order preserved).
// ---------------------------------------------------------------------------
__global__ void embedding_bwd_kernel(const float* __restrict__ grad,
                                      const int*   __restrict__ idx,
                                      float* __restrict__ out,
                                      int N, int D)
{
    // Single thread for determinism: i=0..N-1 strictly.
    // For N up to ~2048*32=65536 this is fast enough for the canonical path.
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (int i = 0; i < N; ++i) {
        int row = idx[i];
        const float* g = grad + i * D;
        float*       o = out  + row * D;
        for (int d = 0; d < D; ++d)
            o[d] = __fadd_rn(o[d], g[d]);
    }
}

torch::Tensor det_embedding_bwd(torch::Tensor grad_flat,
                                 torch::Tensor indices_flat,
                                 int64_t vocab, int64_t dim_)
{
    TORCH_CHECK(grad_flat.scalar_type() == torch::kFloat32,
                "det_embedding_bwd: float32 only");
    TORCH_CHECK(indices_flat.scalar_type() == torch::kInt32 ||
                indices_flat.scalar_type() == torch::kInt64,
                "det_embedding_bwd: int32/int64 indices");
    grad_flat    = grad_flat.contiguous();
    auto idx32   = indices_flat.to(torch::kInt32).contiguous();
    int N = grad_flat.size(0);
    auto out = torch::zeros({vocab, dim_},
                            torch::TensorOptions().dtype(torch::kFloat32)
                                                  .device(grad_flat.device()));
    embedding_bwd_kernel<<<1, 1>>>(
        grad_flat.data_ptr<float>(), idx32.data_ptr<int>(),
        out.data_ptr<float>(), N, (int)dim_);
    return out;
}

// ---------------------------------------------------------------------------
// 10. det_adamw: AdamW update (element-wise, no momentum state stored)
//     Matches canonical_ops.adamw_step which uses step=1 always.
//     param_new = (param - lr*wd*param) - lr * m_hat / (sqrt(v_hat) + eps)
//     where m_hat = (1-b1)*grad / (1-b1^step)
//           v_hat = (1-b2)*grad^2 / (1-b2^step)
// ---------------------------------------------------------------------------
__global__ void adamw_kernel(const float* __restrict__ param,
                              const float* __restrict__ grad,
                              float* __restrict__ out,
                              int N, float lr, float b1, float b2,
                              float eps, float wd, int step)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float p = param[i], g = grad[i];
    float omb1 = __fadd_rn(1.0f, -b1);
    float omb2 = __fadd_rn(1.0f, -b2);
    float m = __fmul_rn(omb1, g);
    float v = __fmul_rn(__fmul_rn(omb2, g), g);
    // bias corrections: 1 - b^step (step is small int, use powf)
    float c1 = __fadd_rn(1.0f, -powf(b1, (float)step));
    float c2 = __fadd_rn(1.0f, -powf(b2, (float)step));
    // mhat = m / c1 via recip Newton
    int r1_raw = __float_as_int(c1);
    int r1e    = (r1_raw >> 23) & 0xFF;
    float r1m  = __int_as_float((r1_raw & 0x007FFFFF) | 0x3F800000);
    float ry1  = __fadd_rn(2.0f, -r1m);
    for (int s = 0; s < 6; ++s)
        ry1 = __fmul_rn(ry1, __fadd_rn(2.0f, -__fmul_rn(r1m, ry1)));
    ry1 = __ldexpf(ry1, 127 - r1e);
    float mhat = __fmul_rn(m, ry1);
    // vhat = v / c2 via recip Newton
    int r2_raw = __float_as_int(c2);
    int r2e    = (r2_raw >> 23) & 0xFF;
    float r2m  = __int_as_float((r2_raw & 0x007FFFFF) | 0x3F800000);
    float ry2  = __fadd_rn(2.0f, -r2m);
    for (int s = 0; s < 6; ++s)
        ry2 = __fmul_rn(ry2, __fadd_rn(2.0f, -__fmul_rn(r2m, ry2)));
    ry2 = __ldexpf(ry2, 127 - r2e);
    float vhat = __fmul_rn(v, ry2);
    // denom = sqrt(vhat) + eps via sqrt Newton + fadd
    int sv_raw = __float_as_int(vhat);
    int sv_eb  = (sv_raw >> 23) & 0xFF;
    float sv_m = __int_as_float((sv_raw & 0x007FFFFF) | 0x3F800000);
    int sv_e2  = sv_eb - 127;
    if (sv_e2 & 1) { sv_m = __fmul_rn(sv_m, 2.0f); sv_e2 -= 1; }
    float sy   = __int_as_float(MAGIC_RSQRT - (__float_as_int(sv_m) >> 1));
    for (int s = 0; s < 5; ++s) {
        float t = __fmul_rn(sy, sy);
        t = __fmul_rn(sv_m, t);
        t = __fmul_rn(0.5f, t);
        t = __fadd_rn(1.5f, -t);
        sy = __fmul_rn(sy, t);
    }
    float sqrt_vhat = __ldexpf(__fmul_rn(sv_m, sy), sv_e2 / 2);
    float denom = __fadd_rn(sqrt_vhat, eps);
    // recip(denom) Newton
    int rd_raw = __float_as_int(denom);
    int rd_e   = (rd_raw >> 23) & 0xFF;
    float rd_m = __int_as_float((rd_raw & 0x007FFFFF) | 0x3F800000);
    float ryd  = __fadd_rn(2.0f, -rd_m);
    for (int s = 0; s < 6; ++s)
        ryd = __fmul_rn(ryd, __fadd_rn(2.0f, -__fmul_rn(rd_m, ryd)));
    ryd = __ldexpf(ryd, 127 - rd_e);
    // update: decayed = p - lr*wd*p; result = decayed - lr*mhat*recip(denom)
    float decayed = __fadd_rn(p, -__fmul_rn(__fmul_rn(lr, wd), p));
    out[i] = __fadd_rn(decayed, -__fmul_rn(__fmul_rn(lr, mhat), ryd));
}

torch::Tensor det_adamw(torch::Tensor param, torch::Tensor grad,
                         double lr, double beta1, double beta2,
                         double eps, double wd, int64_t step)
{
    TORCH_CHECK(param.scalar_type() == torch::kFloat32, "det_adamw: float32 only");
    param = param.contiguous(); grad = grad.contiguous();
    int N = param.numel();
    auto out = torch::empty_like(param);
    adamw_kernel<<<(N+255)/256, 256>>>(
        param.data_ptr<float>(), grad.data_ptr<float>(), out.data_ptr<float>(),
        N, (float)lr, (float)beta1, (float)beta2,
        (float)eps, (float)wd, (int)step);
    return out;
}

// ---------------------------------------------------------------------------
// pybind11 exports
// ---------------------------------------------------------------------------
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("det_sum_dim1",        &det_sum_dim1,        "Sequential sum dim=1");
    m.def("det_sum_dim0",        &det_sum_dim0,        "Sequential sum dim=0");
    m.def("det_sum_batched_dim1",&det_sum_batched_dim1,"Batched sum dim=1");
    m.def("det_recip",           &det_recip,           "1/x Newton 6 steps");
    m.def("det_sqrt",            &det_sqrt,            "sqrt Newton 5 steps");
    m.def("det_exp",             &det_exp,             "exp Horner degree-6");
    m.def("det_log",             &det_log,             "log atanh series");
    m.def("det_softmax_rows",    &det_softmax_rows,    "Row softmax sequential");
    m.def("det_embedding_bwd",   &det_embedding_bwd,   "Embedding scatter bwd");
    m.def("det_adamw",           &det_adamw,           "AdamW update");
}
