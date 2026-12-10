# Cross-backend measurement — 2026-12-10

## Setup

- Coordinator/worker A: RTX 3070 Laptop, Windows
- Worker B: RTX 5060, Windows (`192.168.1.101`)
- Same `TextWorkAssignment`: `d_model=64`, `n_layer=1`, `n_head=4`,
  `batch=16`, `context=64`, fp32, 32 steps, seed `20261210`
- Both workers executed on CUDA after `2e8bf41` (real device, no CPU
  fallback)
- Evidence compared by `replication.compare_replicas(..., atol=...)`

## Result

```text
3070 vs 5060, 32 steps
strict atol=1e-9: agree=false, max_abs=1.3650481833e-05
atol=1e-4:        agree=true,  max_abs=1.3650481833e-05
tensor: encoder.layers.0.self_attn.in_proj_bias
```

Injected one-step-sized tamper (`+6.4e-4` on one tensor):

```text
atol=1e-4: agree=false, max_abs=6.4001490116e-04
```

So the current 32-step envelope separates honest cross-GPU drift from the
injected cheat by about 47x, matching the design calibration.

## Status

- Measurement only; does not prove exact cross-backend execution.
- Replica group storage/comparison exists, but HTTP commit-reveal, CPU referee
  arbitration and replicated settlement are not yet wired.
- A settled result still requires `audit_mode='replayed'`.