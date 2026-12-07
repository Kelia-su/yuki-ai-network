# Status: what works, what is pending, what is research

Three categories, kept separate on purpose.  A feature that exists but has not
been exercised end to end does not belong in the first category, and a research
question does not belong in the second.

Historical baseline: commit `a66afdd`, with the test evidence recorded below.
The earlier 2026-12-06 training implementation was committed as `8546d07` and
the local baseline subsequently advanced to `b329b8b`. The current node-launcher
and independent-worker changes are uncommitted. See the acceptance notes in
[IMPLEMENTATION section 12](../IMPLEMENTATION.md#12-native-testnet-and-measured-text-training-2026-12-06)
for real text-model measurements and native testnet/RPC integration scope.
Historical test totals below are not the current working-tree test total.

Earlier local acceptance (2026-12-06): **264 passed in 36.05 seconds**, using
the project CPU environment with PyTorch installed and test temporary files on
local D:. This includes real text-segment replay, forged model/optimizer
rejection, persistent reward budgets, RPC restart and reorg observations.
The separate GPU learning experiment is recorded in IMPLEMENTATION section 12.

Stage 5 (2026-12-06): **275 passed in 110.49 seconds**. After the final CLI
auto-budget convenience correction, its three real-process tests passed again
in 50.50 seconds. A separate complete CLI acceptance continued the existing
Alice checkpoint from step 500 to 502 with 4,096 additional targets, independent
worker and coordinator processes, CPU replay, restart/retry equality, window
sealing and four subsequent blocks. It produced test balances 9.9 for the worker
and 0.1 for treasury. The clock was manual, and all processes ran on one machine.
No public network or mainnet was deployed. See IMPLEMENTATION section 13.

---

## 1. Implemented and verified

Each row names the behaviour, the commit that introduced it, the test evidence,
and — importantly — the scope within which it was verified.

| Feature | Commit | Test evidence | Verified scope |
| --- | --- | --- | --- |
| Eight-decimal→twelve-decimal amounts, `floor8` kept as alias | `c3a4640` | 7 assertions rewritten; 177 tests green at the time | Exact `Decimal`, no float paths |
| 181-month issuance schedule reproduces Table 7 (10 rows, 1,474,077.52 total) | `0fa36be` ancestors, tests added earlier | `tests/test_issuance.py` | Arithmetic only; no chain |
| Pool settlement: 1% fee, floor, ineligible stays in denominator | earlier | `tests/test_settlement.py` (17) | Single process |
| Merkle inclusion proofs over allocations | earlier | `test_every_proof_verifies`, tamper tests | RFC 6962 shape, verified locally |
| Hybrid Ed25519 + ML-DSA-44, AND semantics | earlier | `test_crypto.py` | Library implementations, not audited |
| Accounts, nonce replay, chain replay, rotation | earlier | `test_accounts.py` | In-memory registry |
| Content-addressed shards and manifests | `0fa36be` | `test_shards.py` (11) | Local directory backend |
| Lease + fencing task queue | `97ce204` | `test_taskqueue.py` (10) | In-process scheduler |
| Pull protocol: worker claims work | `36cdbbc` | `test_*` + `scripts/pull_round.py` run (12/12 tasks, 0 stale acks) | Two machines, LAN |
| Resident worker with warm-up | `e628e75` | measured: max/p50 11.3x → 1.10x; 87k tok/s | Two GPUs |
| LoRA + low-frequency sync | `115b9b1` | adapter norm grows, merged eval decreases monotonically | Small numpy model |
| Cross-device ε: small model 0, 4096-wide 1.9e-9 | `3f81450`, `a6afa5f` | `scripts/epsilon_probe.py`, `epsilon_large.py` | 3070 vs 5060 only |
| Split-K divergence 1.8e-3 at extreme aspect ratios | `89863d8` | `scripts/splitk_probe.py` | Two consumer GPUs |
| Block headers with hash chain | `c3a4640` | `test_chain.py` | 100 blocks/day, 864 s |
| Producer hybrid signature on headers | `08b997c`, `dc78357` | serialisation round-trip, wrong-key, tamper | Single producer |
| Header persistence and 7-day finality | `51a1421` | `test_blockstore.py` (6) | JSONL, derived finality |
| Day budget enforcement (`cap_override` + `DayBudget`) | `b441ea8` | window cap vs day cap, overspend refused | Single process |
| Signed share acceptance over HTTP | `e5ae3c3` | forged signer → HTTP 400 | Demo server |
| Audit: task lock, full replay, element-wise tolerance | `fc077ce` | `test_audit.py` (10) | 60–120 step numpy task |
| Four injected attacks all caught, zero false positives | `ad083dd` | fewer steps 2.1e-1, wrong shard 3.3e-1, stale 2.8e-1, 1e-3 perturbation | Same workload |
| Payout gated on audit + 4-block confirmation | `ab7b297` | `test_credits.py` (8) | In-process ledger |
| End-to-end pipeline (share → audit → credit → available) | `7eb1843` | `scripts/pipeline_demo.py` output | Two simulated miners |
| Deltas moved to artefact store (share carries an id) | `fa0f0b7` | same pipeline, digest mismatch refused | Local store |

**What "verified" means here.** Every row was executed on this machine, with the
tests or the named script as evidence. None of it has been reviewed by a second
person, and none of it has run unattended for longer than a few minutes.

---

## 2. Found, fixed and re-verified

Three integration defects were reported after inspection. All three were real;
all three now have a regression test.

| Defect | Symptom before the fix | Fix | Evidence after |
| --- | --- | --- | --- |
| Task spec not locked | Submit a 10-step task, call `audit()` with a 1-step spec under the same task id → `audited_pass` | `submit()` pins `spec.digest`; `audit()` raises on mismatch (`94f57d9`) | `test_spec_cannot_be_swapped_between_submission_and_audit` |
| Submission held by reference | Mutating the array after a pass left it settleable | private snapshot at submit, snapshot compared at audit, both digests re-checked in `settle_eligible()` (`94f57d9`) | `test_mutating_parameters_after_audit_revokes_eligibility` |
| HTTP flow bypassed the audit gate | `share_pool_demo.py` settled verified shares directly, then marked them confirmed by hand | `pipeline_demo.py` goes through `Auditor` and `CreditLedger` (`7eb1843`) | 60-step share passes at 0.0, 40-step fails at 3.7e-1, credit available only at block 4 |
| One credit per block | Second `credit()` in block 0 raised "expected block 1" | `advance()` separated from `credit()`; empty blocks still confirm (`94f57d9`) | `test_several_credits_in_one_block`, `test_empty_block_still_confirms` |
| Reorg left confirmations behind | Block-0 credit stayed available after rewinding to height 2: `revert_from()` removed the credits of deleted blocks but never re-tested the surviving ones against the four-block rule | confirmations are recomputed from the current height for every credit, so growing and shrinking the chain agree (`a66afdd`) | `test_reorg_removes_confirmation_of_surviving_credits`: available 10 → rewind → 0 (still pending) → regrow → 10 |
| Demo credited a fixed amount | The pipeline credited `5` YUKI per audited account, so it proved ordering but not the money | events built from verified token totals, block budget from `DayBudget`, real manifest frozen, credits taken from each allocation (`a66afdd`) | block budget 10.0000, denominator 720, honest 9.90 / treasury 0.10, lazy 0.00 |

The later pipeline rewrite uses `Decimal` for budget and settlement handling.

Both items above were reported after an independent run of 224 tests and the
payout demo; the source of each report is reproduced as a regression test, not
described.

---

## 3. Long-term research

Kept separate because none of these is a matter of writing more code; each needs
an experiment and a written result first.

### 3.1 Multiple block producers

The current architecture has exactly one producer, so "who may produce" and
"which chain wins" do not arise. Extending to N producers requires, in order:
election or rotation, fork handling, and finality that does not depend on the
operator's clock.

The successor path is not a bespoke consensus implementation: settlement logic
would be mounted as an ABCI application on CometBFT, which supplies the network
layer, the 2/3 threshold and view changes. The open question is economic, not
technical: what stops a producer set from becoming a cartel, and how are
producers admitted.

### 3.2 Sampling audits: cost, false-reject and miss rates

Full replay is what the prototype does today, and it is affordable only while a
share is a short segment. Sampling introduces three quantities that must be
measured, not assumed:

* **cost** - replay minutes per sampled share, extrapolated to a fraction;
* **false-reject rate** - honest nodes rejected because the auditor's own
  environment differs (split-K divergence of 1.8e-3 is the warning here);
* **miss rate** - for independent bad shares at probability `p` over `m`
  submissions the all-miss probability is `(1-p)^m`, which is 12.2% at `p=0.1`
  and `m=20`. A measurement of whether real attacks are independent is missing;
  a miner who knows the sampler's policy is not.

### 3.3 Cryptographic proof of training

Three different claims get conflated under "proof of training". They are not
interchangeable and should be pursued separately:

| Claim | What it would show | Why it is hard |
| --- | --- | --- |
| **The result is correct** | The submitted parameters have the claimed loss on the claimed data | The cheapest to approach (recompute, or zk for tiny models), but says nothing about how they were produced |
| **Execution matched the task** | The computation followed the specified steps from the specified baseline and data | Requires proving a data-dependent execution trace; cost grows with steps |
| **Compute was actually spent** | The participant really performed a quantity of work | Closest to proof-of-work; least useful for training quality, since wasted work also qualifies |

The whitepaper's §6 discussion maps to the second row; the first is what the
audit loop already approximates by recomputation; the third is what a mining
market would naturally reward and is arguably the least valuable of the three to
prove. Until one of these is chosen, "verified training" should not be claimed
in any public material.

---

## Not claimed

No live network, no value, no users, no independent security review, no legal
entity, no real training corpus, no consensus. Test YUKI has no value.
