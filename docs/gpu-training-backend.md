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

## End-to-end proof on this host

A coordinator started with the CUDA torch environment advertises what it can replay:

```
GET /runtime -> backend {device: cuda, device_name: NVIDIA GeForce RTX 3070,
                         torch: 2.10.0+cu128, cuda: 12.8, cudnn: 91002}
```

A task built with `make-task --device cuda` was registered, trained by a worker in the
same CUDA environment, and submitted over HTTP. The coordinator replayed it on the GPU
and answered `status: audited_pass`, `weight: 128`; the work row is `audited` with no
reward until settlement. The same evidence audited from the CPU environment was
refused with a backend-mismatch sentence, not a failed verdict.

The worker now calls `/runtime` before downloading inputs or training, so a GPU result
is never produced for an auditor that could not judge it. Two operational rules follow:

* the coordinator must run the same torch build as the workers - the fingerprint
  includes the torch version, and 2.15+cpu against 2.10+cu128 is a mismatch;
* `make-task` inherits the baseline checkpoint's configuration, so the work unit size
  is chosen when the baseline is trained, not at assignment time.

## Work size, because a GPU must earn its place

Measured steady-state, 1024 steps, d_model 256 / batch 32 / context 64: CPU 500 s
against 49 s on a 3070. The same code at d_model 64 gives 112 s against 33 s - a GPU
task at that size wastes the hardware. Until work units are built from a larger
baseline, a GPU worker is honest but not economical.

## Pending review and promotion

A result whose backend the accepting coordinator cannot run is stored, not rejected.
Schema 9 adds the `pending_review` status; the share is verified, the evidence and
checkpoint are archived, no verdict is claimed and no reward exists, and settlement
selects only `audited` rows.

The other half is `POST /promote-pending`: a coordinator that does share the worker's
fingerprint walks the stored work, replays it, and updates the row to `audited` with
the real audit digest. A mismatch is reported as *skipped*, never as a failure, and a
promotion is refused once the window is sealed, because settlement has already fixed
the denominator. Because a sweep replays every pending work, the signing account must
be listed in `YUKI_PROMOTE_ACCOUNTS`; with an unset or empty list the route is
disabled and any registered worker account gets 403.

Verified on the demo runtime: a CPU coordinator stored a cuda result as
`pending_review`; a GPU coordinator on the same host (torch 2.10.0+cu128, RTX 3070)
promoted it, with `max_abs` exactly 0.0, and the row became `audited`. A node-level
test also covers promotion after sealing being refused and the promoted work then
appearing in the seal manifest.

The audit mode string still reads `audit_all_cpu_test` in evidence and receipts. It is
part of the assignment digest, so renaming it would invalidate stored descriptors; it
is kept deliberately and should be renamed only together with a descriptor migration.

## A work unit at the size where a GPU matters

The tiny fixture proved the mechanism; a d_model 256 / batch 32 / context 64 unit
proved the size. A fresh baseline was trained on the GPU, `make-task --device cuda`
produced 4096 work units for two steps, the task was registered, and submission
returned `audited_pass` with `weight: 4096` in 43.6 seconds round trip.

That 43.6 seconds is almost all fixed cost - two torch starts, CUDA context creation,
checkpoint serialization, ML-DSA signing - not the two training steps (about 100 ms on
the GPU). The fixed cost is why step count matters: the GPU advantage only shows up
when the segment is long enough to amortize the process and cryptography overhead.
A production unit should be hundreds of steps, not two; the number here is a plumbing
proof, not a benchmark.

## CPU training is off for settlement

A CPU work unit is ten times slower than a GPU one at the size that matters, and the
whole point of an audited training network is to spend compute where it pays. The
coordinator now refuses to register a `cpu` assignment for settlement unless
`YUKI_ALLOW_CPU_TRAINING=1` is set, and `make-task` defaults to `--device cuda`. The
suite sets that variable in `tests/conftest.py` because its fixtures train tiny models
on CPU on purpose; production leaves it unset.

Nothing needs a separately installed CUDA toolkit. The `torch 2.10.0+cu128` wheel
contains the CUDA 12.8 runtime and cuDNN 9; `nvcc` is only needed to compile custom
kernels, which this project does not have. The interpreter at
`X:\Yuki\runtime\py311-torch` is that environment and already drives the RTX 3070.

What CPU still does, because it is good at it: structural checks before a replay
(signatures, digests, checkpoint shapes), coordination and the ledger, data
preparation, and auditing CPU units if any are ever produced by a drill.

## The same card on two operating systems is not one backend

The trial had two RTX 5060 machines: 101 on Windows and 154 on Linux, both with
`torch 2.10.0+cu128`, CUDA 12.8, cuDNN 91002 and capability 12.0 - identical
fingerprints before this was found. A work trained on 154 was promoted on 154 with
`max_abs` 0.0. A work trained on 101 was submitted to the same coordinator copy and
failed promotion with:

```
pending work replay rejected: worker optimizer state does not match replay:
optimizer_state['state'][0]['exp_avg']: 8 elements outside tolerance
```

Nothing was tampered with. Windows and Linux wheels are different binaries, and the
same operations choose slightly different kernels; the divergence shows up in the
optimizer's `exp_avg` at the level of a few ulps. The old fingerprint called those two
machines interchangeable, which would have punished an honest worker as a cheater.

The fingerprint now includes `sys.platform`. After deploying it, the same promotion
sweep reports `backend mismatch ...` and marks the work **skipped**, not failed: the
two 5060s are honest but cannot audit each other. Cross-machine auditing therefore
requires the same platform and toolchain, not just the same GPU model. A fleet that
wants one audit market has to standardise the environment, or accept one market per
platform.

This is a real constraint on "the whole network shares one audit pool": the audit pool
splits by OS and wheel build, and the number of works that can be audited by any given
node is smaller than "every GPU node" suggests.
