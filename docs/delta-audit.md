# Delta-W audit: why absolute weights are not compared

## The attack

A worker could submit a checkpoint that is simply the old baseline, or the old
baseline plus a tiny perturbation.  If the auditor compared final weights `W` with
a loose tolerance, the difference would look small and the worker could skip the
expensive forward/backward passes.

The fix is not a better hash of `W`.  It is to compare the **segment delta**:

```
Delta W = W_end - W_start
```

## What the code compares

In `text_work.audit_worker_result`:

1. `worker_delta` = worker checkpoint model state - trusted baseline model state.
2. `submitted_delta` = the delta encoded in the evidence file.
3. `recomputed_delta` = independent replay model state - the same baseline.

The checks are:

- `submitted_delta` vs `worker_delta` (the checkpoint really contains the claimed delta)
- `submitted_delta` vs `recomputed_delta` (the delta reproduces)
- optimizer state vs replay optimizer state

It never compares `W_worker` directly with `W_auditor`.

## Per-element and global guards

Per-element guard (primary):

```
|a_i - b_i| <= atol + rtol * max(|a_i|, |b_i|)
```

with `rtol=1e-7`, `atol=1e-9` for text-work replay.

Global Delta-W guard:

```
relative_l2 = ||a - b||_2 / ||b||_2
cosine      = <a, b> / (||a||_2 * ||b||_2)
```

`audit.compare()` exposes both in `AuditStats`, and
`audit_worker_result` enforces:

```
relative_l2 <= 1e-5
cosine      >= 0.9999
```

## What each attack looks like

| Attack | Relative L2 on Delta W | Caught |
|---|---:|---|
| Honest same-backend replay | ~0 | passes |
| Submit old weights / zero delta | 1.0 | yes |
| Train 2 of 4 steps | ~0.25–0.5 | yes |
| BF16/FP16 disguised as FP32 | 1e-3–1e-2 | yes |
| Full compute plus 1e-5 perturbation | ~1e-5 | no benefit; still did the work |

The element-wise check usually fires first for step theft or zero deltas.  The
global check catches a uniformly scaled or directionally wrong delta that happens
to stay inside a loose per-element tolerance.

## Does a random hash prevent prediction?

Not by itself.

- Hashing final weights together with random values does not prove that the
  forward/backward passes happened.
- If the random values are known before training, the miner can still compute or
  precompute the result.
- If they are revealed only after training, the miner cannot include them in the
  submitted result unless there is a commit-reveal protocol.

What actually prevents precomputation is a **random challenge that changes the
required computation and is committed before the worker starts**, for example:

- a future block hash selects the data order or seed;
- a coordinator commitment fixes a random challenge before assignment;
- the worker must include the challenge in evidence.

A post-fit hash is not a substitute for Delta-W comparison.

## Remaining limits

- The thresholds are calibrated for the current same-backend CPU replay.  GPU
  replay needs measured honest-device baselines before tightening or loosening
  them.
- Cross-backend results are refused (`BackendMismatch`) or explicitly marked
  trusted; they are never called an audit pass.
- Replay proves a segment reproduced within tolerance, not that the model
  converged or that the data is legally usable.
