# Where the project stands and what comes next

Written at the end of an unattended session that took the tree from `2dae684` to
`438b026`. It exists so the next person does not have to reconstruct the state from
commit messages.

## What is now true

| Area | State | Evidence |
| --- | --- | --- |
| Suite | 400 tests, green locally and in CI | `pytest -q`, GitHub Actions |
| Schema | version 5, forward migrations only | real database migrated v1 to v5 with decimal totals unchanged |
| LAN transport | TLS terminated by the dispatch server | eleven rounds over HTTPS on the real link |
| Request handling | authenticate before reading a body; per-IP, per-account and per-register limits | pre-auth tests |
| Audit | bounded concurrency; every audit records its measured error | `YUKI_AUDIT_PARALLEL`, `audit-stats.jsonl` |
| Bonds | lock, release, slash, list; bonded coins cannot be spent | seven bond tests |
| Challenges | signed `POST /challenge`, replayed from stored state, bounded concurrency | route and replay tests |
| Penalty | a failed challenge excludes the work from settlement | exclusion test |
| Backups | consistent snapshot, integrity checked, rotated, verifiable offline | real 4 MB database in 0.31 s |
| Retention | dry-run by default, never touches referenced artefacts | five tests |

## The three findings that matter most

1. **ML-DSA is not thread safe.** The reference implementation corrupts concurrent
   derivations; a module-level lock fixed it. Any future dependency on a cryptographic
   library needs a concurrency test, not just a correctness test.
2. **A reward can only be withdrawn while pending.** Sealing commits the manifest and
   confirmation mints the coins, so a penalty has to land before sealing. The node now
   supports holding a day open for the appeal period, and excludes failed work rather
   than clawing back money.
3. **The audit tolerance has three orders of magnitude of headroom.** Same-host replay
   is bitwise identical; a different CPU differs by about `1e-12` against a `1e-9`
   floor.

## What blocks sampling

`YUKI_AUDIT_RATE` stays at 1. Lowering it needs two things that do not exist:

* **a bounty** for a challenger who is right, which needs a mint source and therefore a
  monetary decision;
* **a penalty after sealing** for a worker whose work is already committed, which needs
  a long-lived stake or a protocol change that makes sealing reversible.

The second is the harder one. Reversible sealing would invalidate historical proofs
and any transfer that spent the reward.

## Ordered next steps

1. **Deployment pool settlement** (days). Sealing takes a `pool` argument and schema 7
   tags works with it, but the pool has **two names**: the database says `deployment`
   while `issuance.PoolShares` says `inference`. They are the same pool, and
   `PoolShares` requires the two shares to sum to one, so the fix is to rename the
   database value rather than add a third share:

   * migration 8: rewrite `pool = 'deployment'` to `'inference'` in `works`,
     `rewards`, `sealed_windows` and `treasury_payouts`, and rebuild `works` so its
     CHECK reads `('training', 'inference')`;
   * the seal validation and tests follow that rename;
   * a two-pool test needs a node configured with `PoolShares.post_inference()`,
     because at L0 the inference share is zero and that pool has no budget to seal.

   Until then the deployment pool can be sealed in principle but every attempt hits
   the missing `inference` mapping, which is why this is the first task rather than a
   footnote.

   **And the rename alone is not enough.** `seal_training_window` passes
   `PoolShares.l0()` unconditionally, which is training 1.0 and inference 0.0, so the
   deployment pool has no budget and a seal produces nothing to allocate. Making two
   pools coexist end to end needs three things together: the rename, a way for the
   node to use `PoolShares.post_inference()` (85/15), and a decision that an inference
   module has been accepted - which Section 14.2 forbids before that module exists.
   That is why schema 7 supports a second pool while the code cannot exercise one:
   the data model is ready, the economics are deliberately switched off.
2. **Worker stake** (weeks). A bond that outlives one work is the prerequisite for any
   post-seal penalty and therefore for sampling.
3. **Concurrency benchmark in CI** (days). The current harness is sequential; the
   benchmark exists but is not part of the pipeline.
4. **HA for the coordinator** (weeks). The backup tool is a snapshot, not replication.
5. **Consensus** (months, strategic). Not worth starting until there are independent
   operators who want to run nodes.

## What not to do

* Do not lower `YUKI_AUDIT_RATE` to "see what happens". There is no punishment for a
  failed challenge after sealing, so the experiment would only measure how much a
  single operator trusts itself.
* Do not add a bonds column to the registry without deciding the state-root question;
  `bond-locked-balances-design.md` explains why it is not a small change.
* Do not sync only the files you think changed when deploying - a stale `shares.py`
  cost one failed dual-machine run already.

## Replicated segments, after the prototype

The comparison works and the measurements are recorded in `docs/replicated-segments.md`;
the economic limits are in the same file. The next concrete step, spelled out in
`docs/replica-assignment-protocol.md`, is schema 10: replica slots per coordinate. Until
that exists, replication is an offline check on evidence files rather than a settlement
path. It should land before any heterogeneous audit policy, because replication removes
the need to decide that a 2060 is "close enough" to a 5090 - a decision the measurements
say cannot be made honestly at useful segment lengths.
