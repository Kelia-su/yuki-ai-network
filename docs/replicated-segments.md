# Replicated segments: auditing across GPUs that do not compute the same numbers

## The problem in one number

A single tolerance cannot both accept honest heterogeneous hardware and reject a worker
that skipped work. Measured on this testnet (d_model 256, batch 32, float32,
deterministic):

| Segment length | 3070 ↔ 5060 | one skipped step | verdict |
| --- | --- | --- | --- |
| 1 step | 1.09e-06 | (whole segment missing) | trivially separable |
| 32 steps | 1.36e-05 | 6.44e-04 | separable, ~47x |
| 64 steps | 1.85e-05 | (not measured; ~ same order) | separable, 5.4x below 1e-4 |
| 128 steps | 2.57e-04 | 2.55e-03 | separable, ~10x |
| 512 steps | 8.43e-03 | 9.18e-03 | **not separable** |

Cross-device divergence grows faster than the signal from skipping one step, so any
fixed cross-backend tolerance eventually becomes an acceptance threshold for theft.
That is why "just loosen the tolerance" was rejected earlier.

## The way around it

The worker's result is not compared against a known-good replay. The *same segment* is
given to two or more workers on different hardware, and their results are compared
against each other.

* honest devices agree, because they run the same arithmetic on the same data;
* a device that skipped work disagrees with every other replica;
* no card needs to know what "the right answer" is, so no cross-vendor calibration
  table is needed.

Measured with three real replicas of one 32-step segment:

```
3070 (Windows)  vs 5060 (Windows)   1.36e-05   = 0.14 of a 1e-4 tolerance
3070 (Windows)  vs 5060 (Linux)     1.23e-05   = 0.12
5060 (Windows)  vs 5060 (Linux)     1.12e-05   = 0.11
one replica with +6.4e-04 injected  6.40e-04   = 6.40x tolerance, flagged as outlier
```

The rule that falls out of the measurements:

> A replicated segment must be short enough that the honest cross-device spread stays
> an order of magnitude below the smallest cheating signal. At this model size that is
> 32–64 steps. At 512 steps the method stops working.

The tolerance is a property of the **segment length**, not of a pair of cards. A node
publishing a different length must publish a tolerance calibrated for it; a dynamic
per-request tolerance is worse, because whoever controls two replicas could inflate the
noise and get the tolerance widened.

## What replication does not solve

**Collusion.** Two replicas owned by the same party can agree on a wrong answer, and no
comparison can tell. Mitigations, in increasing cost:

1. three replicas, at least two under independent operators;
2. blind assignment decided before workers commit (commit-reveal), so colluding workers
   cannot arrange to be paired;
3. a deposit per worker large enough that a caught collusion is unprofitable, plus a
   restake delay;
4. a small fraction of segments audited independently by CPU float64.

**A shared bug.** Two replicas running the same framework bug can agree and both be
wrong. Forcing different operating systems or torch builds between paired replicas makes
this unlikely; a `val_loss` circuit breaker catches gross corruption.

## Arbitration, the cheap part

When replicas disagree, only the disputed segment is replayed — not the whole training
run. On CPU float64 a 32-step d_model 256 segment costs roughly 30 seconds, versus about
a second on a GPU. Arbitration triggers rarely, so the expected cost is small, and a CPU
float64 replay is a neutral referee that every card can trust.

## Is 2x compute worth it

It depends on what it buys:

* **against same-backend-only pools**, replication buys a single heterogeneous market at
  2x compute;
* **against one GPU plus sampled CPU arbitration**, replication is worse: 10% sampling
  plus a float64 referee costs about 1.1x and does not need a second GPU per segment;
* **against trusting a loose tolerance**, replication is strictly better, because it
  never has to decide that a 5090 is "close enough" to a 2060.

The honest summary from the review: the real hero is the short segment, not the second
replica. Short segments make several schemes viable; replication is one of them, and it
is the one that does not require any pair of cards to be numerically compatible.

## What is implemented

Schema v17 stores a replica assignment's `total_weight` and each slot's
`share_weight` as decimal strings. `NativeNode.create_replica_group` requires
`total_weight` as an integer from 1 through 2^63-1, or an ASCII decimal string
of 1..19 digits in that range. For W weight and n slots, `q, r = divmod(W, n)`;
slot i receives `q + 1` when `i < r`, otherwise `q`. Zero-weight slots are allowed:
10 across three slots gives 4,3,3; 2 across four gives 1,1,0,0. The shares sum to W.

`NativeNode.replica_share_plan(coordinate_digest)` returns `total_weight` and a
`slots` list containing `slot`, hex `account`, `share_weight`, and current `status`,
ordered by slot. An unknown group is rejected. Existing database rows default to
zero weights. Evaluation and arbitration update statuses without reallocating
shares. These weights do not create works or rewards; settlement continues to
select only `audit_mode='replayed'`.

`src/yuki/replication.py` compares evidence files from replicas of one assignment:

* refuses replicas that belong to different assignments, or whose tensor sets and
  shapes differ;
* computes pairwise ratios against `atol + rtol * |delta|`;
* returns the worst pair, the worst tensor and, with three or more replicas, the
  replica that disagrees with every other one (with two replicas it deliberately does
  not guess which side is wrong).

`scripts/replicate_check.py` exposes it:

```
python scripts/replicate_check.py a.bin b.bin c.bin --atol 1e-4
# exit 0 agree, 1 disagree, 2 incomparable
```

Tests cover identical replicas, sub-tolerance noise, a one-step-sized deviation, the
three-replica outlier, mismatched assignments and a single replica.

## The policy function

`replication.tolerance_for_steps(steps)` encodes the calibrated table (64 steps: 1e-4,
128 steps: 1e-3) and raises `ReplicationPolicyError` beyond it. That refusal is the
point: a caller cannot accidentally use a plausible-looking global tolerance for a
512-step segment, where the measurement says no tolerance can separate honest hardware
from a one-step skip. Changing the table requires new measurements, not an opinion.

## Comparing by coordinate, not by assignment

Two replicas necessarily carry different task ids and accounts, so their assignment
digests differ even though they describe the same segment. Evidence headers also record
the coordinate digest - the identity that excludes the task label and the beneficiary -
and that is the key `compare_replicas` uses by default. `by="assignment"` remains
available for the stricter question "are these literally the same assignment". The
practical consequence for the protocol: replicas are separate works on one coordinate,
which the registry currently forbids (one work per coordinate); allowing K replica
slots per coordinate is the remaining integration step.
