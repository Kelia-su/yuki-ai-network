# Canonical path cross-GPU cross-platform measurement — 2026-12-18

## Purpose

Determine whether the canonical training path (`src/yuki/canonical_model.py`)
produces bitwise-identical weight hashes across different GPU models, operating
systems, and PyTorch builds.

The canonical path uses hand-written backward passes for every reduction and
scatter operation (matmul, sum, embedding, affine, attention, layernorm, AdamW)
to eliminate device-specific floating-point non-associativity.

Script: `scripts/canonical_cross_gpu_bench.py` (commit `66ed221`)

## Hardware matrix

| Machine | GPU | OS | torch | CUDA |
| --- | --- | --- | --- | --- |
| local | RTX 3070 Laptop | Windows (win32) | 2.10.0+cu128 | 12.8 |
| 154 | RTX 5060 | Linux (linux) | 2.10.0+cu128 | 12.8 |
| 101 | RTX 5060 | Windows (win32) | 2.14.1+cu130 | 13.0 |

Pairs tested:
- **local vs 154**: different GPU model, different OS, same torch/CUDA
- **local vs 101**: different GPU model, same OS, different torch/CUDA
- **154 vs 101**: same GPU model, different OS, different torch/CUDA

## Results — original canonical path

### [1] Fixture scale (d_model=16, 1 step)

Reference hash: `3abe31d105b6457f0f231231e86298ad0c51ea2f72dd96798bf6ae763ed7a892`

| Machine | Hash | Match |
| --- | --- | --- |
| local (3070, Win) | `3abe31d1…` | YES |
| 154 (5060, Linux) | `3abe31d1…` | YES |
| 101 (5060, Win, torch 2.14) | `3abe31d1…` | YES |

### [2] Production scale (d_model=256, batch=32, ctx=64, 1 step)

| Machine | Hash | Loss |
| --- | --- | --- |
| local (3070, Win) | `90d82c91e9ff34a0035bfaeb9ab147f8f74f47b378c131c3df2fc53bd97bfea0` | 6.238286 |
| 154 (5060, Linux) | `90d82c91e9ff34a0035bfaeb9ab147f8f74f47b378c131c3df2fc53bd97bfea0` | 6.238286 |
| 101 (5060, Win, torch 2.14) | `90d82c91e9ff34a0035bfaeb9ab147f8f74f47b378c131c3df2fc53bd97bfea0` | 6.238286 |

### [3] Production scale — 128 steps (primary cross-machine hash)

| Machine | Hash | Loss | Time (original) |
| --- | --- | --- | --- |
| local (3070, Win) | `7058c76be4d221d0e2bbdca05dee8a2a53a390392b661c5cc562c88bc2e3be03` | 19.934160 | 1,713 s |
| 154 (5060, Linux) | `7058c76be4d221d0e2bbdca05dee8a2a53a390392b661c5cc562c88bc2e3be03` | 19.934160 | 1,969 s |
| 101 (5060, Win, torch 2.14) | `7058c76be4d221d0e2bbdca05dee8a2a53a390392b661c5cc562c88bc2e3be03` | 19.934160 | 5,599 s* |

\* 101 runs xmrig (XMR) at ~100% CPU load; Python scheduler contention
accounts for the 3.3× wall-time difference vs the local 3070.

**All three machines: bitwise-identical hashes at all checkpoints.**

This covers three distinct axes simultaneously:
- different GPU model (RTX 3070 vs RTX 5060)
- different OS (Windows vs Linux)
- different torch version and CUDA build (2.10+cu128 vs 2.14+cu130)

## Results — optimised canonical path (commit `d0cc9e9`)

Phase-1 optimisation: attention `_Attention.forward/backward` merges
`B = batch * heads` into one leading dimension, replacing O(B×K) Python
kernel launches with O(K). Added `_mm_batched` and `_sum_batched_dim1`.

### Speed comparison

| Machine | ms/step original | ms/step optimised | Speedup | 128-step total |
| --- | --- | --- | --- | --- |
| local (3070, Win) | 13,388 ms | 6,434 ms | **2.08×** | 823 s |
| 154 (5060, Linux) | 15,382 ms | 9,480 ms | **1.62×** | 1,213 s |

### Hash verification after optimisation

| Machine | Fixture hash | 1-step hash | 128-step hash |
| --- | --- | --- | --- |
| local (3070, Win) | `3abe31d1…` ✓ | `90d82c91…` ✓ | `7058c76b…` ✓ |
| 154 (5060, Linux) | `3abe31d1…` ✓ | `90d82c91…` ✓ | `7058c76b…` ✓ |

**Hashes identical to original path and across machines after optimisation.**

## Speed summary

| Path | ms/step (3070) | Relative to cuBLAS (48 ms) | 128-step time |
| --- | --- | --- | --- |
| cuBLAS (reference) | ~48 ms | 1× | ~6 s |
| canonical original | 13,388 ms | 279× | 28.6 min |
| canonical optimised | 6,434 ms | 134× | 13.7 min |
| Python-layer ceiling (estimated) | ~1,000 ms | ~21× | ~2.1 min |
| CUDA C++ kernel target | 100–250 ms | 2–5× | 13–32 s |

Profiling shows ~1 s of GPU compute but 6.5 s wall time: the bottleneck
is Python→CUDA dispatch in the _mm_raw K-loop (256 launches per mm call,
~3,500 launches per step total). Pure-Python optimisations are near their
ceiling; further gains require a CUDA C++ deterministic GEMM kernel.

## Interpretation

### What this confirms

1. **Different GPU model + different OS + different torch/CUDA version:
   canonical path produces bitwise-identical 128-step weight hashes.**
2. The phase-1 attention batching optimisation preserves all hashes
   while halving wall time on the 3070.

### Production audit architecture

```
training (cuBLAS, fast) → submit → audit by same-fingerprint node (cuBLAS)
                                         |
                           dispute / no matching auditor
                                         |
                     canonical replay (arbitration, any hardware)
                     ~14 min for 128 steps on a 3070 (optimised)
```

Canonical replay is the arbitration standard, not the routine audit path.

### Next optimisation step

A CUDA C++ deterministic GEMM extension (torch.utils.cpp_extension) with
explicit IEEE-754 FP32 `__fmaf_rn` accumulation in k=0…K-1 order and
shared-memory tiling would eliminate Python dispatch overhead entirely.
Expected: 100–250 ms/step (2–5× of cuBLAS), 128-step time under 30 s.
See `docs/canonical-optimization-review-notes.md` for the full roadmap.

## Results — CUDA C++ kernel path (commit `0f827ee`)

Phase-2 optimisation: `det_gemm.cu` CUDA C++ extension with shared-memory
tiling (TILE=16), strict `k=0…K-1` order, `__fmul_rn/__fadd_rn` (no FMA).
Loaded from pre-built `.so` via `cuda_ext/load.py`; Python loop fallback
when unavailable. `_mm_raw` / `_mm_batched` in `canonical_ops.py` delegate
to the kernel when on CUDA.

### Hash verification — kernel path on 154 (RTX 5060, Linux, torch 2.10)

| Checkpoint | Expected hash | Kernel-path hash | Match |
| --- | --- | --- | --- |
| fixture 1-step | `3abe31d1…` | `3abe31d1…` | ✓ |
| production 1-step | `90d82c91…` | `90d82c91…` | ✓ |
| production 128-step | `7058c76b…` | `7058c76b…` | ✓ |

**Bitwise-identical to Python-loop path at all checkpoints.**

### Speed — 154 (RTX 5060, Linux)

| Path | ms/step | 128-step total | vs Python optimised |
| --- | --- | --- | --- |
| Python optimised (phase 1) | 9,480 ms | 1,213 s | 1× |
| CUDA kernel (phase 2) | 7,853 ms | 1,005 s | **1.21×** |

GEMM kernel speedup alone: 1.44× (measured with kernel ON/OFF toggle
on the production d_model=256 step). Remaining wall time is in
scalar/element-wise ops (softmax, log, sum, LayerNorm) not yet offloaded
to C++.

### Updated speed summary

| Path | ms/step (3070) | ms/step (5060) | 128-step (5060) |
| --- | --- | --- | --- |
| canonical original | 13,388 ms | 15,382 ms | 1,969 s |
| + phase-1 batching | 6,434 ms | 9,480 ms | 1,213 s |
| + phase-2 CUDA GEMM | — | 7,853 ms | 1,005 s |
| Python-layer ceiling | ~1,000 ms | ~1,000 ms | ~128 s |
| full CUDA target | 100–250 ms | 100–250 ms | 13–32 s |

## Comparison with Gensyn REE

Gensyn's REE (production 2026) uses a similar approach at the kernel level
for near-native speed. Yuki's canonical path uses pure Python operators
(deliberately slow, designed as a reference). Phase-1 and phase-2
optimisations together reduce 128-step time from ~33 min to ~17 min on
the RTX 5060; the remaining gap to Gensyn-class speed requires porting
all scalar ops (sum, softmax, log, LayerNorm, AdamW) to C++/CUDA kernels.


## Purpose

Determine whether the canonical training path (`src/yuki/canonical_model.py`)
produces bitwise-identical weight hashes across different GPU models, operating
systems, and PyTorch builds.

The canonical path uses hand-written backward passes for every reduction and
scatter operation (matmul, sum, embedding, affine, attention, layernorm, AdamW)
to eliminate device-specific floating-point non-associativity.

Script: `scripts/canonical_cross_gpu_bench.py` (commit `66ed221`)

## Hardware matrix

| Machine | GPU | OS | torch | CUDA |
| --- | --- | --- | --- | --- |
| local | RTX 3070 Laptop | Windows (win32) | 2.10.0+cu128 | 12.8 |
| 154 | RTX 5060 | Linux (linux) | 2.10.0+cu128 | 12.8 |
| 101 | RTX 5060 | Windows (win32) | 2.14.1+cu130 | 13.0 |

Pairs tested:
- **local vs 154**: different GPU model, different OS, same torch/CUDA
- **local vs 101**: different GPU model, same OS, different torch/CUDA
- **154 vs 101**: same GPU model, different OS, different torch/CUDA

## Results

### [1] Fixture scale (d_model=16, 1 step)

Reference hash: `3abe31d105b6457f0f231231e86298ad0c51ea2f72dd96798bf6ae763ed7a892`

| Machine | Hash | Match |
| --- | --- | --- |
| local (3070, Win) | `3abe31d1…` | YES |
| 154 (5060, Linux) | `3abe31d1…` | YES |
| 101 (5060, Win, torch 2.14) | pending | — |

### [2] Production scale (d_model=256, batch=32, ctx=64, 1 step)

| Machine | Hash | Loss |
| --- | --- | --- |
| local (3070, Win) | `90d82c91e9ff34a0035bfaeb9ab147f8f74f47b378c131c3df2fc53bd97bfea0` | 6.238286 |
| 154 (5060, Linux) | `90d82c91e9ff34a0035bfaeb9ab147f8f74f47b378c131c3df2fc53bd97bfea0` | 6.238286 |
| 101 (5060, Win, torch 2.14) | pending | — |

### [3] Production scale — 128 steps (primary cross-machine hash)

| Machine | Hash | Loss | Time |
| --- | --- | --- | --- |
| local (3070, Win) | `7058c76be4d221d0e2bbdca05dee8a2a53a390392b661c5cc562c88bc2e3be03` | 19.934160 | 1713 s |
| 154 (5060, Linux) | `7058c76be4d221d0e2bbdca05dee8a2a53a390392b661c5cc562c88bc2e3be03` | 19.934160 | 1969 s |
| 101 (5060, Win, torch 2.14) | pending | — | — |

**local vs 154 (RTX 3070 Win vs RTX 5060 Linux): hashes identical across all three checkpoints.**

## Speed

| Machine | ms/step (canonical) | Throughput |
| --- | --- | --- |
| local (3070) | 13,388 ms | 0.075 steps/s |
| 154 (5060) | 15,382 ms | 0.065 steps/s |

cuBLAS path (from `docs/gpu-training-backend.md`, same d_model=256 shape):
~48 ms/step on RTX 3070 → canonical is approximately **280–320× slower**.

## Interpretation

### What this confirms

1. **Different GPU model + different OS + different platform (win32 vs linux):
   canonical path produces bitwise-identical 128-step weight hashes.**
   This is the hardest cross-hardware combination. The cuBLAS path fails at
   this boundary (optimizer `exp_avg` diverges by several ulps across
   platforms even on the same GPU model).

2. The canonical path eliminates the platform-level non-determinism that
   makes cross-platform auditing impossible with cuBLAS.

### What this does not confirm

- Cross-torch-version reproducibility (2.10 vs 2.14): 101 result pending.
- Scalability: the 128-step fixture is a 3-layer transformer at d_model=256.
  Production segments will likely be wider/deeper; each dimensional increase
  requires a fresh measurement.
- bf16/fp16: all measurements here are float32. Mixed-precision canonical
  paths are not covered.

### Production audit architecture implications

The 280–320× speed penalty rules out canonical as the **primary** audit path.
The viable architecture is:

```
training (cuBLAS, fast) → submit → audit by same-fingerprint node (cuBLAS)
                                         |
                           dispute / no matching auditor
                                         |
                             canonical replay (arbitration)
                             ~30 min for 128 steps, any hardware
```

Canonical replay is the arbitration standard, not the routine audit.
Routine audit stays cuBLAS same-fingerprint; canonical is invoked only
when the assigned auditor's fingerprint does not match or a worker contests
a failed verdict.

## Comparison with Gensyn REE

Gensyn's REE (Reproducible Execution Environment, production 2026) uses a
similar approach: fix reduction order as a function of problem shape to make
cross-architecture results identical. The key difference is implementation
strategy: Gensyn patches at the kernel/compiler level for near-native speed;
Yuki's canonical path uses pure Python operators (deliberately slow, designed
as a reference). A production implementation would need kernel-level pinning
to close the speed gap.

## Next steps

1. Wait for 101 result (torch 2.14+cu130 vs 2.10+cu128 cross-version test).
2. If 101 hash matches, the canonical path is confirmed independent of torch
   version — a stronger claim than previously documented.
3. Measure canonical speed at a wider model (d_model=512) to understand
   how the penalty scales with model size.
4. Design the arbitration protocol: when is canonical replay triggered, who
   pays for the compute, and how is the result settled on-chain.
