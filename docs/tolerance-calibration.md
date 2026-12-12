# Tolerance calibration model

`scripts/tolerance_calibration.py` is a **planning model**, not a GPU
measurement. It extrapolates the published fp32 32-step measurement:

```text
RTX 3070 vs RTX 5060: 1.365e-5
one skipped step:     6.44e-4
```

to dtype/step/parameter combinations:

```bash
python scripts/tolerance_calibration.py --dtypes fp32,tf32,fp16,bf16 \
  --steps 32,128 --params 1000000
```

Output fields:

```text
honest_drift_estimate
one_step_cheat_estimate
separation
recommended_atol
trustworthy_separation
measured = false
```

Assumptions:

- dtype noise multipliers are illustrative: fp32 1x, tf32 2x, fp16 4x, bf16 8x;
- honest drift grows with sqrt(parameters) and sqrt(steps);
- the one-step cheat signal grows linearly with steps;
- a combination is only trustworthy when separation >= 3.

The model predicts that bf16 and larger models lose separation quickly. That is
a reason to run the real matrix, not a reason to ship a threshold from this
script. Real calibration must cover the actual GPU, driver, model, batch,
precision and step length; this file does not replace that work.

## Node group step cap

The comparison policy has a 128-step entry (`atol=1e-3`), but NativeNode still
caps replica groups at 64 steps. The 128-step entry is for offline comparison
only until a cross-device 128-step `TextWorkAssignment` run is measured and
reviewed; do not infer that node groups may use 128 steps yet.
