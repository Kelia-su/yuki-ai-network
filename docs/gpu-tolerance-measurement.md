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

## What this means

The fp16/bf16 drift is roughly 36x the published 32-step fp32 cross-device
drift (1.365e-5). A single `atol=1e-4` replication policy would reject honest
fp16/bf16 replicas. Replication must either require a common dtype or use a
dtype-specific tolerance.

This probe is not a settlement calibration: it is a 3-layer MLP, not
`TextWorkAssignment`, and it measures one 5060. The 3070 host in this session
has CPU-only torch. Host 101 was reachable and has RTX 5060, but its Python
environments only exposed CPU torch (including the GPT-SoVITS venv); a CUDA
wheel download from the available mirrors was too slow to finish in this
session. The cross-host 5060-vs-5060 comparison is only valid after host 101
runs the same probe file with a CUDA-enabled torch.

## Status

- 154 real measurement: completed.
- 101 real measurement: pending CUDA torch / probe run.
- 3070 real measurement: blocked by CPU-only local torch.
- No production threshold is changed by this file.
