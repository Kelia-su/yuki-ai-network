# GPU training: measurements and the rule they force

## What was measured

Same seed, same corpus, same configuration (`context=64, n_layer=2, n_head=4`),
two independent processes, weights compared tensor by tensor in float64.

| Pair | Steps | d_model | worst `max_abs` |
| --- | --- | --- | --- |
| RTX 3070 vs itself | 32 | 128 | **0.0** |
| RTX 5060 vs itself | 32 | 128 | **0.0** |
| RTX 3070 vs RTX 5060 | 32 | 128 | **6.427e-05** |
| CPU fp32 vs RTX 3070 fp32 | 64 | 256 | 1.287e-04 |

Throughput, steady state, 1024 steps:

| Work | CPU | GPU |
| --- | --- | --- |
| d_model=64, batch=8, fp64 | 112 s | 98 s (fp64) / 33 s (fp32) |
| d_model=256, batch=32, fp32 | 500 s | **49 s** |
| d_model=256, batch=32, fp64 | ~1000 s (estimated) | 937 s |

Three facts follow, and they are not negotiable by design taste:

1. **A consumer GPU is worth using only when the work unit is large.** At
   `d_model=64` the GPU wins by 1.1x; at `d_model=256, batch=32` it wins by 10x.
2. **float64 on a consumer GPU is not viable.** It is slower than CPU float32, so
   the existing "GPU trains, CPU replays in float64" idea cannot work.
3. **The same card reproduces bitwise; a different card does not.** Same-model
   runs measured exactly zero, 3070 against 5060 measured 6.4e-05.

## The rule

> Work is identified by the backend that produced it, and only a backend with the
> same fingerprint may audit it.

Concretely:

* an assignment carries `device` (`cpu` or `cuda`) and that field is inside the
  assignment digest, so the same segment on a different backend is a different work
  unit and cannot be swapped;
* `cuda` requires `precision="float32"`; the constructor refuses float64 on GPU with
  an explanation rather than letting it silently cost 20x;
* the evidence header records a backend fingerprint - device name, compute
  capability, torch version, CUDA version, cuDNN version;
* an auditor whose fingerprint differs refuses to audit instead of comparing against
  a tolerance that would fail an honest worker. The refusal is a *refusal*, not a
  failed verdict: a wrong backend must never look like cheating;
* the existing tolerance (`rtol=1e-7, atol=1e-9`) is untouched. It is correct for
  the same fingerprint, which is the only pairing this rule permits.

## Why not loosen the tolerance

A tolerance wide enough to accept 6.4e-05 across GPU models would also accept
training runs that differ by that much for the wrong reasons - a changed
hyper-parameter, a skipped batch, a subtly different corpus slice. The whole point of
replay is that it is exact. If cross-model auditing is wanted later, it needs a
measured tolerance per pair and a sampling argument, not a blanket relaxation; that
is a separate design with its own evidence.

## What this unlocks and what it does not

Unlocks: a GPU worker can be honest and auditable, by a GPU of the same model. The
deployment pool is naturally same-backend work, which is why this ordering - GPU
first, pool second - makes sense.

Does not unlock: heterogeneous fleets. A 3070 work can only be audited by a 3070. That
is a real limitation and the honest statement of it is better than a tolerance number
that hides it.

## Next steps in order

1. Coordinator accepts backend-tagged work and a mining job carries the backend.
2. Work units are sized so a GPU is actually faster (at least `d_model=256,
   batch=32`; the current `d_model=64` unit is a CPU unit).
3. Only then: sampling, bounty and the second pool, which need a population of GPU
   workers to be meaningful.
