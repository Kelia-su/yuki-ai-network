# Canonical training, L1: a step that hashes the same on every device

## The result

One training step, written from a deliberately small set of operations, produces the
**same SHA-256 weight hash** on four different execution environments:

```
CPU (Windows)    826379a58a6303ddaf15acce3c9486cc737a2a1bf585a4ba120c3a2739236fcc
RTX 3070 (Windows)  826379a58a6303ddaf15acce3c9486cc737a2a1bf585a4ba120c3a2739236fcc
RTX 5060 (Windows)  826379a58a6303ddaf15acce3c9486cc737a2a1bf585a4ba120c3a2739236fcc
RTX 5060 (Linux)    826379a58a6303ddaf15acce3c9486cc737a2a1bf585a4ba120c3a2739236fcc
```

Same loss to the last bit as well. That is what "zero tolerance" means in practice: the
auditor does not need a threshold, only an equality test.

## How it was found

The first attempt used PyTorch expressions unchanged and produced different hashes on
CPU and GPU with an identical printed loss. Comparing every intermediate tensor bitwise
located three operations that are not portable:

| Operation | Bitwise across CPU/GPU | Why |
| --- | --- | --- |
| `add`, `sub`, `mul`, compare, `where`, bit-cast, integer ops, `round`, `clamp`, `ldexp`, `gather` | **identical** | correctly rounded, same order |
| `/` | **differs by 1 ulp** | CUDA build uses an approximate division |
| `sqrt` | **differs by 1 ulp** | CUDA build uses an approximate square root |
| `sum(dim=...)` | **differs** | GPU uses a parallel tree reduction, CPU a sequential one |
| cuBLAS matmul | differs by ~1e-5 on a 32-step segment | architecture-specific tiling and accumulation |

A second bug appeared after replacing division and square root: the Newton iteration for
`1/x` overflowed on tiny inputs, producing NaN whose payload bits differ between devices.
Normalising the mantissa and exponent before iterating fixed both the accuracy and the
portability.

## The canonical primitive set

`src/yuki/canonical_ops.py` implements the portable subset:

```
add / subtract / multiply / compare / where / bitcast / integer ops / ldexp
recip(x)      mantissa normalisation + Newton
sqrt_fixed(x) normalised mantissa + Newton for 1/sqrt
sum_fixed(x)  explicit sequential accumulation
mm(a, b)      explicit loop over the inner dimension
exp_fixed(x)  range reduction + Horner polynomial
log_fixed(x)  exponent split + atanh series
softmax_fixed / adamw_step  composed only from the above
```

Every operation is a separate element-wise kernel, so no fused multiply-add can appear,
and every reduction follows source order. The definition of the result is therefore the
source itself - level L1 in the specification hierarchy.

## The cost

This implementation is **not** for bulk training. A matrix product costs one kernel per
inner-dimension step instead of one cuBLAS call, so a real segment would be orders of
magnitude slower. The point of the experiment is soundness, not speed; the production
version of this idea is a hand-written kernel that keeps the same order and the same
intermediates but runs with normal GPU efficiency.

## What it changes in Yuki

* For work declared as canonical, the audit is a hash equality: no tolerance, no
  backend pairing, no pending-review limbo, no cross-vendor calibration table.
* The replication and tolerance machinery built earlier is still needed for work that is
  not canonical - or as a migration path while the canonical kernels are written.
* The audit market no longer has to split by operating system or GPU model, provided
  every participant runs the same canonical spec version. It splits by **spec version**
  instead, which is a property the protocol controls.

## What is still missing

1. The real model (attention, LayerNorm, embeddings, byte-level input) rebuilt from
   these primitives, with its own test vectors.
2. A fast kernel that preserves the canonical order - otherwise the economic case is
   poor.
3. Versioned test vectors published with each spec version, so a node can prove
   conformance before joining.

## From one step to a transformer block

`src/yuki/canonical_model.py` extends the result to a real layer: token and position
embeddings, LayerNorm, masked multi-head attention with softmax, a GELU feed-forward
network, residual connections, an output projection, cross-entropy and one AdamW step.

```
CPU (Windows)      3abe31d105b6457f0f231231e86298ad0c51ea2f72dd96798bf6ae763ed7a892
RTX 3070 (Windows) 3abe31d105b6457f0f231231e86298ad0c51ea2f72dd96798bf6ae763ed7a892
RTX 5060 (Windows) 3abe31d105b6457f0f231231e86298ad0c51ea2f72dd96798bf6ae763ed7a892
RTX 5060 (Linux)   3abe31d105b6457f0f231231e86298ad0c51ea2f72dd96798bf6ae763ed7a892
loss               6.825744152069092
```

### The backward pass was the hard part

The forward pass was already identical once every primitive was canonical, but autograd's
backward pass was not, and the reason is structural rather than numerical:

* gradients into slices are accumulated with `index_put_`, which uses atomics on CUDA, so
  the addition order is not fixed;
* broadcasting a bias over rows makes autograd reduce with its native `sum`, which is a
  parallel tree on GPU and sequential on CPU;
* LayerNorm and softmax gradients contain reductions over axes, with the same problem.

The fix is a hand-written backward for every operation that reduces or scatters:
matmul, sum, embedding, per-row affine, attention and LayerNorm are now
`torch.autograd.Function`s whose backward only uses the fixed-order primitives.  After
that the hashes coincide.

### What this means

* A canonical training step is not just "write the forward with the right primitives"; the
  autograd engine has to be kept out of every reduction.
* The price is speed: the reference implementation runs one op per inner-dimension step
  and is not a training backend.  A production kernel must reproduce the same order with
  normal GPU efficiency.
* The audit consequence is unchanged and now stronger: for canonical work the verifier
  compares a hash, not a tolerance.

## Real configuration: 2 layers, width 128, context 128, batch 16

`scripts/canonical_scale.py` runs one step at the `text_lm` default architecture:
478,976 parameters, 2,048 predicted tokens, byte vocabulary 256.  The weight hash is
the same everywhere, so the property is not an artefact of the toy sizes:

| Environment | Forward | Backward | Total | Hash |
| --- | --- | --- | --- | --- |
| CPU (Windows) | 1.51 s | 2.81 s | **4.31 s** | `ba7767dd…` |
| RTX 3070 (Windows) | 2.87 s | 8.78 s | 11.65 s | `ba7767dd…` |
| RTX 5060 (Linux) | 3.09 s | 10.26 s | 13.35 s | `ba7767dd…` |
| RTX 5060 (Windows) | 12.89 s | 48.66 s | 61.54 s | `ba7767dd…` |

Peak GPU memory is 141.5 MB, allocated 10.4 MB, so memory is not the constraint.

Two things stand out:

* **The CPU is faster than the GPU.**  The reference implementation launches one kernel
  per inner-dimension step, so it is dominated by launch overhead, and a CPU has less of
  it.  On the Windows 5060 the machine was also busy with other work, which inflated the
  number; the Linux 5060 is the clean GPU figure.
* A 32-step segment therefore costs roughly 2.3 minutes on CPU, 6.2 minutes on the 3070
  and 7.1 minutes on the Linux 5060.  That is acceptable for **verification of a
  segment** and far too slow for **production training**, where the same step takes tens
  of milliseconds with vendor kernels.

So the economics are clear: workers train with normal fast kernels, and the canonical
implementation is the auditor's reference.  The gap to close next is a fast kernel that
keeps this exact order, or a sampling policy that only replays a fraction of segments.

## Is the canonical implementation a real trainer?

A deterministic implementation is worthless if it trains badly, so the reference was
compared with ordinary PyTorch on the same corpus, architecture, initial weights and
batches (`scripts/canonical_train.py`, `scripts/torch_baseline.py`).  Both use the
whitepaper text as a byte corpus, 2 layers, width 64, 4 heads, context 48, batch 8,
800 steps, and the same learning-rate schedule.

| Metric | Canonical | PyTorch baseline |
| --- | --- | --- |
| Train loss (last 10) | 3.1691 | 3.1493 |
| Held-out loss | 3.0911 | 3.09 |
| Greedy sample | `The proposed a a a …` | `The proposed a a a …` |
| Time for 800 steps | 606 s | 11 s |

The curves coincide within 0.02 nats and the greedy samples are identical, so the
hand-written backward is behaviourally correct.  The plateau is **not** an arithmetic
bug: a 130k-parameter byte model on 60 kB of text learns the unigram distribution and
little else, in both implementations.

At the real configuration the standard trainer takes about 0.07 s per step against
11.65 s for the canonical reference, roughly **160x**.  A model that is actually pleasant
to sample from needs more layers, more data and tens of thousands of steps - hours or
days of standard training, and months of canonical training.  That is the wrong division
of labour:

```
workers train with normal kernels; auditors replay sampled segments canonically
```

The canonical implementation is the referee, not the player.
