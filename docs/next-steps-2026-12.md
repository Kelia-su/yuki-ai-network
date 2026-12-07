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

1. **Deployment pool settlement** (weeks). Schema version 3 already keys windows by
   pool. What is missing is sealing with a `pool` argument and a decision on whether
   freeze and revert act per pool; `whitepaper §16A.7` records the intended split.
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
