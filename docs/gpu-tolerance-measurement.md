# Real GPU tolerance measurements

This file records measurements from real hardware. It is not the synthetic
planning model in `docs/tolerance-calibration.md`.

Probe: `scripts/gpu_tolerance_probe.py` trains a deterministic 256->512->256
GELU MLP for 32 SGD steps on random inputs with seed `20261211`, then saves the
parameter delta. `scripts/compare_gpu_deltas.py` compares two saved deltas.

## RTX 5060, 154, torch 2.10.0+cu128

```text
device  NVIDIA GeForce RTX 5060
steps   32
max|delta| fp32  4.878677e-4
max|delta| fp16  9.765625e-4
max|delta| bf16  4.882812e-4
```

Cross-dtype difference against the same run in fp32:

```text
fp16 vs fp32  max_abs 4.886948e-4  worst tensor 2.bias
bf16 vs fp32  max_abs 4.878677e-4  worst tensor 2.bias
```

## RTX 5060, 101, torch 2.14.1+cu130

```text
device  NVIDIA GeForce RTX 5060
steps   32
max|delta| fp32  4.878677e-4
max|delta| fp16  9.765625e-4
max|delta| bf16  4.882812e-4
```

Cross-host 101-vs-154 delta differences:

```text
fp32  max_abs 3.725290e-9
fp16  max_abs 3.814697e-6
bf16  max_abs 6.103516e-5
```

These are same-model 5060 results, not 3070-vs-5060. The bf16 cross-host
spread (6.1e-5) is closer to the 1e-4 envelope than fp32, so it should still
be treated as a measured warning, not a license to use one threshold.


## RTX 3070 Laptop vs RTX 5060

Local 3070 CUDA interpreter: `X:\Yuki\runtime\py311-torch\Scripts\python.exe`
(torch 2.10.0+cu128). All three GPUs ran the same probe (32 steps, seed
20261211). Cross-device delta differences:

```text
3070 vs 101 5060  fp32 3.725290e-9
3070 vs 154 5060  fp32 3.725290e-9
3070 vs 101 5060  fp16 3.051758e-5
3070 vs 154 5060  fp16 3.051758e-5
3070 vs 101 5060  bf16 6.103516e-5
3070 vs 154 5060  bf16 3.814697e-6
```

These are still a 3-layer MLP probe, not `TextWorkAssignment`; they establish
that the local 3070 CUDA path works and give a real cross-device reference.
The dtype drift within one run (~4.9e-4) remains the dominant mixed-precision
term, so the earlier warning stands.

## What this means

The fp16/bf16 drift is roughly 36x the published 32-step fp32 cross-device
drift (1.365e-5). A single `atol=1e-4` replication policy would reject honest
fp16/bf16 replicas. Replication must either require a common dtype or use a
dtype-specific tolerance.

This probe is not a settlement calibration: it is a 3-layer MLP, not
`TextWorkAssignment`. Host 101's CUDA interpreter is
`F:\PythonEnvs\pytorch-cuda-312\Scripts\python.exe` (torch 2.14.1+cu130); the
local 3070 uses `X:\Yuki\runtime\py311-torch\Scripts\python.exe`
(torch 2.10.0+cu128). All three used the same probe settings.

## Why the node cap moved from 64 to 128

`replication.tolerance_for_steps` has a 128-step policy (`atol=1e-3`).
`NativeNode.create_replica_group` now accepts up to 128 steps after a real
128-step `TextWorkAssignment` cross-device run:

```text
RTX 3070 vs RTX 5060, production-shaped fp32 config
max_abs = 2.6504469e-05
policy  = 1e-3
headroom ≈ 37x
```

The 64-step cap was removed only for this measured configuration. Re-run the
calibration before changing model width, dtype, or extending past 128 steps.

## Status

- 154 real measurement: completed.
- 101 real measurement: completed.
- 3070 real measurement: completed.
- Probe now records `device_index`, `input_sha256` and `initial_weights_sha256`.
- No production threshold is changed by this file.
