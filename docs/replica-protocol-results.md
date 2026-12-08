# Replica protocol: first prototype and its measured weakness

`src/yuki/replica_protocol.py` implements the GPU mutual-audit path:

1. **assignment** - `assign_replicas(work_key, workers, count, seed)` orders workers by
   `sha256(seed | work_key | worker)` and takes the first `count`, so the choice is
   reproducible but cannot be steered after the seed is fixed;
2. **commit-reveal** - `make_commitment` hashes the worker, work key, delta digest and a
   nonce; a reveal that does not match its commitment is a protocol breach, never a
   silent pass;
3. **comparison** - `compare_deltas` uses the calibrated replication tolerance
   (`replication.tolerance_for_steps`: 64 steps -> 1e-4, 128 -> 1e-3) and returns
   `consensus`, `dispute` (exactly one outlier while the rest agree) or `ambiguous`;
4. **arbitration** - `arbitrate` slashes the replicas that do not match the canonical
   replay and splits their bonds among the honest replicas.

The rule is **all replicas must agree**, not a majority vote: with three replicas and two
colluding miners, a 2-of-3 majority would accept a fabricated result.

## Simulation: the all-agree rule has a real cost

2,000 random assignments over 40 workers, honest replicas identical, colluders identical
to each other and different from honest. Fake acceptance means the coordinator accepted a
fabricated result without arbitration.

| Colluder share | k=3 fake accepted | k=3 disputes | k=5 fake accepted | k=5 disputes |
| --- | --- | --- | --- | --- |
| 10% | 0.05% | 28.8% | 0.00% | 42.7% |
| 20% | 0.40% | 50.3% | 0.00% | 69.7% |
| 30% | 1.70% | 65.8% | 0.05% | 85.5% |
| 40% | 6.05% | 74.6% | 1.05% | 93.5% |

Two effects are visible:

* fake acceptance is roughly `p^k`, because only an assignment where **every** replica is
  a colluder can pass silently;
* disputes are roughly `1 - (1-p)^k`, because **one** colluder is enough to make the
  three results differ. At 10% colluders and k=3 that is 29% of segments needing a CPU
  arbitration - better than the 63x cost of replaying everything, but not cheap.

Increasing `k` reduces fake acceptance and increases disputes, so `k=3` is a reasonable
middle point and the remaining risk has to be covered elsewhere.

## Consequence for the design

All-agree alone is not sufficient, and the numbers say why:

1. **Do not accept 2-of-3 majorities.** The simulation confirms the concern: two
   colluders would pass half the time they are selected.
2. **Add an independent CPU spot-check on accepted segments.** A fraction `q` of
   consensuses is replayed canonically; a fabricated result then needs all replicas to be
   colluders *and* to escape the check: `p^k * (1-q)`. With p=5%, k=3, q=1% that is
   about 1e-4 per segment.
3. **Make identities expensive.** Bonds per worker, slashing and a reputation floor turn
   `p` itself into the quantity to attack rather than something the protocol tolerates.
4. **Tune `k` against the dispute cost.** At low collusion, k=3 plus q=1% beats k=5:
   fewer arbitrations for the same residual risk.
5. **Keep the CPU arbiter.** The CPU is no longer in the common path, but it remains the
   only entity that can settle a disagreement; the common path is GPU-only.

## Colleague review

Both reviews were requested independently and both rejected 2-of-3 for settlement.

**Gemini** named three failure modes: a colluding operator can train once and submit
slightly perturbed results to claim several rewards, and if its keys fill all three slots
the all-agree rule never triggers arbitration; a single miner can veto progress by
withholding a reveal, and deliberately conflicting results can flood the CPU arbiter,
especially if the arbitration bounty exceeds the slashed bond; and if the commitment does
not bind the miner id, salt and delta, a late revealer can see the others, notice a
mismatch and simply refuse to reveal to avoid the penalty. Its verdict: 2-of-3 must never
settle or slash, because two colluders would take the reward and the honest miner's bond,
and because a floating-point boundary can make two same-model cards outvote an honest
heterogeneous one. At most it may advance training optimistically, while settlement stays
with the CPU replay.

**Claude** named three overlapping modes: reveal-order copying (a miner who sees another
delta can agree without computing, so reveals must be an all-or-nothing batch and
non-computation must be observable through spot checks); one operator holding two or three
wallets, which all-agree cannot detect by construction because agreement is exactly what
the attacker produces, leaving only independent stake and random reassignment as
defences; and honest cross-vendor divergence turning every segment into CPU arbitration,
which an adversary can trigger deliberately as a cheap denial of service. Its verdict:
2-of-3 is indistinguishable from a two-way collusion against an honest minority, so it
may only be an escalation trigger, never the judge.

## What this changes

* reveal must be a simultaneous batch, and a missing reveal must be penalised like a
  wrong result;
* accepted consensus still needs an independent random CPU spot-check, with probability
  chosen so that `p^k * (1-q)` is negligible;
* the arbitration bounty must be smaller than the slashed bond, otherwise disputes can be
  farmed;
* identity cost and random reassignment matter more than the replica count: the attacker
  to defeat is one operator holding several wallets, not a single dishonest miner;
* 2-of-3 stays rejected for settlement and is at most an optimistic continuation signal.

## Status

* Prototype and 12 tests: assignment determinism, seed sensitivity, consensus, single
  outlier, two-colluder case, ambiguity, commit-reveal mismatch, missing commitment,
  arbitration split.
* Not yet wired to the coordinator tables, bonds or the settlement module; this is the
  protocol core, not the integration.
* The colleague review (Claude/Gemini) is queued; their answers will be appended when
  they arrive rather than summarised from imagination.

## The three defence layers, implemented

### Layer 1 - cheap plausibility before comparison

`plausibility_check(delta, min_norm, optimizer_state, loss_trace)` rejects what costs
nothing to reject:

* an empty delta, a non-finite value, or a norm at or below `min_norm` (the all-zero
  matrix);
* an optimizer state that is entirely zero, which cannot come from a real update;
* a loss trace that claims a decrease while the delta is zero.

This is a filter, not a proof: adding `1e-6` of noise passes it. Its purpose is to keep
trivial junk out of the audit queue and to make the cheapest attack cost a bond instead
of a replay.

### Layer 2 - deterministic spot-check of accepted consensus

`spot_check_selected(work_key, rate, seed)` hashes `(seed, work_key, "spot-check")` and
compares the draw against `rate * 2^256`. The selection is unpredictable before the seed
is fixed and reproducible afterwards, so a colluding group cannot know which of its
segments will be replayed, and a verifier can prove which ones should have been.

The residual fraud probability is `p^k * (1 - q)`; the bond, not the spot-check, has to
make that unprofitable.

### Layer 3 - bond sizing that makes fraud negative expected value

Expected profit of a fabricated consensus is `(1 - q) * reward`; expected loss is
`q * bond`. Requiring the loss to dominate gives:

```
bond > reward * (1 - q) / q        minimum_bond(reward, q)
```

`validate_bond_policy` refuses a configuration below that line rather than accepting a
network that is cheap to attack. Example: a 1% spot-check on a 100 YUKI reward requires a
bond above 9,900 YUKI.

### Combined adjudication

`adjudicate(...)` runs the layers in order and returns one of three statuses:

| Status | Meaning | CPU needed |
| --- | --- | --- |
| `accepted` | plausible and all replicas agree, not selected for a spot-check | no |
| `spot_check` | plausible and all agree, selected for replay | yes |
| `dispute` | implausible submission, disagreement or ambiguity | yes |

The ordering matters: degenerate submissions never reach the comparison, a disagreement
never reaches a spot-check, and only `accepted` avoids the CPU entirely.
