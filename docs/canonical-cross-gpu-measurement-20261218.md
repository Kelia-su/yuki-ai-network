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
