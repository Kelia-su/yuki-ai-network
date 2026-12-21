/*
 * det_gemm.cu — Deterministic FP32 GEMM for the Yuki canonical training path.
 *
 * Every output element (i, j) accumulates in strict k = 0, 1, ..., K-1 order
 * using explicit __fmul_rn / __fadd_rn (round-to-nearest, no FMA fusion).
 * No Split-K, no atomicAdd, no TF32, no Tensor Core.  SM count and thread
 * scheduling do not affect the per-element result sequence, so the output is
 * bitwise identical across GPU models and driver versions.
 *
 * Shared-memory tiling (TILE=16) keeps global-memory traffic reasonable
 * while preserving the strict k-order: tile boundaries are synchronised with
 * __syncthreads() and tiles are visited in order, so the global accumulation
 * sequence is tile0[0..15], tile1[16..31], ... — identical on every SM.
 *
 * Also provides det_gemm_batched for (B, M, K) x (B, K, N) -> (B, M, N).
 */

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#define TILE 16

// ---------------------------------------------------------------------------
// 2-D deterministic GEMM: C[M,N] = A[M,K] @ B[K,N]
// ---------------------------------------------------------------------------
__global__ void det_gemm_kernel(
        const float* __restrict__ A,
        const float* __restrict__ B,
        float* __restrict__ C,
        int M, int K, int N)
{
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;

    for (int t = 0; t * TILE < K; ++t) {
        int ak = t * TILE + threadIdx.x;
        int bk = t * TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < M && ak < K) ? A[row * K + ak] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (bk < K && col < N) ? B[bk * N + col] : 0.0f;
        __syncthreads();
        // strict k-order within tile, no FMA
        for (int k = 0; k < TILE; ++k)
            acc = __fadd_rn(acc, __fmul_rn(As[threadIdx.y][k], Bs[k][threadIdx.x]));
        __syncthreads();
    }

    if (row < M && col < N)
        C[row * N + col] = acc;
}

torch::Tensor det_gemm(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "det_gemm: inputs must be 2-D");
    TORCH_CHECK(A.size(1) == B.size(0), "det_gemm: inner dimension mismatch");
    TORCH_CHECK(A.scalar_type() == torch::kFloat32, "det_gemm: float32 only");
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "det_gemm: CUDA tensors required");
    A = A.contiguous(); B = B.contiguous();
    if (A.numel() == 0 || B.numel() == 0) {
        int M = A.size(0), N = B.size(1);
        return torch::zeros({M, N}, A.options());
    }
    c10::cuda::OptionalCUDAGuard guard(A.device());
    int M = A.size(0), K = A.size(1), N = B.size(1);
    auto C = torch::zeros({M, N}, A.options());
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    det_gemm_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K, N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}

// ---------------------------------------------------------------------------
// Batched deterministic GEMM: C[B,M,N] = A[B,M,K] @ B_mat[B,K,N]
// ---------------------------------------------------------------------------
__global__ void det_gemm_batched_kernel(
        const float* __restrict__ A,
        const float* __restrict__ B,
        float* __restrict__ C,
        int M, int K, int N)
{
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int b   = blockIdx.z;
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    int MN  = M * N, MK = M * K, KN = K * N;

    float acc = 0.0f;
    for (int t = 0; t * TILE < K; ++t) {
        int ak = t * TILE + threadIdx.x;
        int bk = t * TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < M && ak < K) ? A[b*MK + row*K + ak] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (bk < K && col < N) ? B[b*KN + bk*N + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE; ++k)
            acc = __fadd_rn(acc, __fmul_rn(As[threadIdx.y][k], Bs[k][threadIdx.x]));
        __syncthreads();
    }
    if (row < M && col < N)
        C[b*MN + row*N + col] = acc;
}

torch::Tensor det_gemm_batched(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.dim() == 3 && B.dim() == 3, "det_gemm_batched: inputs must be 3-D");
    TORCH_CHECK(A.size(0) == B.size(0), "det_gemm_batched: batch size mismatch");
    TORCH_CHECK(A.size(2) == B.size(1), "det_gemm_batched: inner dimension mismatch");
    TORCH_CHECK(A.scalar_type() == torch::kFloat32, "det_gemm_batched: float32 only");
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "det_gemm_batched: CUDA tensors required");
    A = A.contiguous(); B = B.contiguous();
    int Bs_ = A.size(0), M = A.size(1), K = A.size(2), N = B.size(2);
    if (A.numel() == 0 || B.numel() == 0)
        return torch::zeros({Bs_, M, N}, A.options());
    c10::cuda::OptionalCUDAGuard guard(A.device());
    auto C = torch::zeros({Bs_, M, N}, A.options());
    dim3 block(TILE, TILE);
    dim3 grid((N+TILE-1)/TILE, (M+TILE-1)/TILE, Bs_);
    det_gemm_batched_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K, N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("det_gemm",         &det_gemm,         "Deterministic 2-D FP32 GEMM");
    m.def("det_gemm_batched", &det_gemm_batched, "Deterministic batched FP32 GEMM");
}
