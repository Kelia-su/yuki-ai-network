# Status: what works, what is pending, what is research



Three categories, kept separate on purpose.  A feature that exists but has not

been exercised end to end does not belong in the first category, and a research

question does not belong in the second.



Current baseline: the 2026-12-20 external-audit hardening series (TOCTOU pin,
peer-audit grants/checkpoint binding, replay losses/Merkle verification,
commit-reveal delta commitments, trusted-proxy rate limiting, v5 transport TLS
switch). The working tree is clean and `pyflakes src scripts tests` reports
nothing.

Current suite (2026-12-20): full local run exited 0 (green) after the
hardening series; CI green on GitHub Actions (`pytest` + `package` jobs).

All ledger amounts use 12 decimal places (`units.DECIMALS = 12`); rewards floor
to 10^-12 and the remainder stays unissued. Docs quoting 8-decimal figures are
rounding choices for bound constants, not a different ledger precision.

VPS node running v0.9 code at `yukiainetwork.com`, serving `/yuki-api/health` and `/yuki-api/head` live.

Three-validator v5 multi-producer consensus (VPS / 101 / 154) active since
height 243: blocks are coordinator-proposed and 3-of-3 co-signed
(`v5-quorum, votes=3`). This is an internal research testnet, not an open
P2P consensus network.

The first 7-day soak attempt (2026-12-18 21:54 CST at height 270) is
superseded. **The post-audit 7-day test has not started.** The tooling is
available; neither ordinary `/head` monitoring nor a local CPU rehearsal
counts as deployment acceptance.

`scripts/v5_monitor.py --strict-v5` requires at least seven days and 20160
blocks of common verified growth across three nodes, with no v4 fallback.
Exit 0 passes the chain check only. HTTPS on the RPC endpoints does not
prove peer TLS. The monitor does not replay the ledger, so zero ledger gaps
remain unverified. See the [operator runbook](operator-runbook.md#v5-chain-check)
for the chain check and the separate `scripts/soak_test.py` rehearsal.

Previous suite (2026-12-12): **1331 passed in 461 seconds**, single-host CPU,

temporary files on local D:. CI runs the same command on every push; the last code-bearing

commit before this documentation update was green.



Trust sampling is available as an **optional testnet mode** (`YUKI_TRUST_UNSAMPLED=1`

with `YUKI_AUDIT_RATE`).  Unsampled results are stored as audited after the commitment

and cheap shape checks; they are not proven correct, and a challenge still replays and

reverts them.  It is off by default and is not a production verification claim. The 2026-12-06 training work was committed as

`8546d07`; the node launcher, miner, dispatch and file-retry layer followed in

`3735777` and later commits.



Soak status, stated precisely because it is easy to overclaim:



| Run | Length | Works | Outcome |

| --- | --- | --- | --- |

| `smoke-20261207-1015` | 90 s | 6 | passed |

| `local-2h-20261207-103115` | 7200 s | 584 | **failed** the old `worker + treasury == cap` check |

| `local-2h-20261207-145207` | 900 s | 204 | failed the same check in the final-checks block |

| `local-2h-20261207-171027` | 180 s | 31 | passed, unpaid 2.2e-11 |

| `local-2h-20261207-171834` | 7200 s | 656 | **passed**, unpaid 4.21e-10 against a 6.58e-10 bound |

| `local-2h-20261208-013150` | 7240 s | 368 | **passed** with three injected faults (coordinator restart, miner restart, probe storm); every audit measured 0.0 error |

| dual 6 min runs | 7 x 6 min | 11 each | passed repeatedly, including over TLS and at schema 4/5/7 |



The failure was not an accounting error. Each reward floors to 10^-12 and the

remainder is unissued (Section 16.4(4)), so the paid total is short of the cap

by roughly half a quantum per reward. Exact equality only held while the reward

count divided evenly, which is why six works passed and 584 did not. The check

is now a per-row recomputation plus a bound of `(n + 2) x 10^-12`, and a treasury

comparison against `floor12(sum / 99)`. The 180 s run is the smallest case that

still crosses the boundary: its unpaid allowance is non-zero, so it would have

failed the old check.



The two-hour run at `local-2h-20261207-171834` passed after the fix: 7,233

seconds, 656 accepted works, three fault injections, all fourteen checks true,

and an unpaid allowance of 4.21e-10 inside its 6.58e-10 bound. This is the run

the earlier failures were missing, and it is larger than the 584-work run that

failed. Scope is unchanged: one host, two processes, CPU only, 101 paused - it

says nothing about GPU training or a second machine.



Stage 5 (2026-12-06, superseded by the current total above): **275 passed in 110.49 seconds**. After the final CLI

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

and 閳?importantly 閳?the scope within which it was verified.



| Feature | Commit | Test evidence | Verified scope |

| --- | --- | --- | --- |

| Eight-decimal閳姲welve-decimal amounts, `floor8` kept as alias | `c3a4640` | 7 assertions rewritten; 177 tests green at the time | Exact `Decimal`, no float paths |

| 181-month issuance schedule reproduces Table 7 (10 rows, total 1,474,077.51850486 at 8 dp) | `0fa36be` ancestors, tests added earlier | `tests/test_issuance.py` | Arithmetic only; no chain |

| Pool settlement: 1% fee, floor, ineligible stays in denominator | earlier | `tests/test_settlement.py` (17) | Single process |

| Merkle inclusion proofs over allocations | earlier | `test_every_proof_verifies`, tamper tests | RFC 6962 shape, verified locally |

| Hybrid Ed25519 + ML-DSA-44, AND semantics | earlier | `test_crypto.py` | Library implementations, not audited |

| Accounts, nonce replay, chain replay, rotation | earlier | `test_accounts.py` | In-memory registry |

| Content-addressed shards and manifests | `0fa36be` | `test_shards.py` (11) | Local directory backend |

| Lease + fencing task queue | `97ce204` | `test_taskqueue.py` (10) | In-process scheduler |

| Pull protocol: worker claims work | `36cdbbc` | `test_*` + `scripts/pull_round.py` run (12/12 tasks, 0 stale acks) | Two machines, LAN |

| Resident worker with warm-up | `e628e75` | measured: max/p50 11.3x 閳?1.10x; 87k tok/s | Two GPUs |

| LoRA + low-frequency sync | `115b9b1` | adapter norm grows, merged eval decreases monotonically | Small numpy model |

| Cross-device 钄? small model 0, 4096-wide 1.9e-9 | `3f81450`, `a6afa5f` | `scripts/epsilon_probe.py`, `epsilon_large.py` | 3070 vs 5060 only |

| Split-K divergence 1.8e-3 at extreme aspect ratios | `89863d8` | `scripts/splitk_probe.py` | Two consumer GPUs |

| Block headers with hash chain | `c3a4640` | `test_chain.py` | 100 blocks/day, 864 s |

| Producer hybrid signature on headers | `08b997c`, `dc78357` | serialisation round-trip, wrong-key, tamper | Single producer |

| Header persistence and 7-day finality | `51a1421` | `test_blockstore.py` (6) | JSONL, derived finality |

| Day budget enforcement (`cap_override` + `DayBudget`) | `b441ea8` | window cap vs day cap, overspend refused | Single process |

| Signed share acceptance over HTTP | `e5ae3c3` | forged signer 閳?HTTP 400 | Demo server |

| Audit: task lock, full replay, element-wise tolerance | `fc077ce` | `test_audit.py` (10) | 60閳?20 step numpy task |

| Four injected attacks all caught, zero false positives | `ad083dd` | fewer steps 2.1e-1, wrong shard 3.3e-1, stale 2.8e-1, 1e-3 perturbation | Same workload |

| Payout gated on audit + 4-block confirmation | `ab7b297` | `test_credits.py` (8) | In-process ledger |

| End-to-end pipeline (share 閳?audit 閳?credit 閳?available) | `7eb1843` | `scripts/pipeline_demo.py` output | Two simulated miners |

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

| Task spec not locked | Submit a 10-step task, call `audit()` with a 1-step spec under the same task id 閳?`audited_pass` | `submit()` pins `spec.digest`; `audit()` raises on mismatch (`94f57d9`) | `test_spec_cannot_be_swapped_between_submission_and_audit` |

| Submission held by reference | Mutating the array after a pass left it settleable | private snapshot at submit, snapshot compared at audit, both digests re-checked in `settle_eligible()` (`94f57d9`) | `test_mutating_parameters_after_audit_revokes_eligibility` |

| HTTP flow bypassed the audit gate | `share_pool_demo.py` settled verified shares directly, then marked them confirmed by hand | `pipeline_demo.py` goes through `Auditor` and `CreditLedger` (`7eb1843`) | 60-step share passes at 0.0, 40-step fails at 3.7e-1, credit available only at block 4 |

| One credit per block | Second `credit()` in block 0 raised "expected block 1" | `advance()` separated from `credit()`; empty blocks still confirm (`94f57d9`) | `test_several_credits_in_one_block`, `test_empty_block_still_confirms` |

| Reorg left confirmations behind | Block-0 credit stayed available after rewinding to height 2: `revert_from()` removed the credits of deleted blocks but never re-tested the surviving ones against the four-block rule | confirmations are recomputed from the current height for every credit, so growing and shrinking the chain agree (`a66afdd`) | `test_reorg_removes_confirmation_of_surviving_credits`: available 10 閳?rewind 閳?0 (still pending) 閳?regrow 閳?10 |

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



The whitepaper's 鎼? discussion maps to the second row; the first is what the

audit loop already approximates by recomputation; the third is what a mining

market would naturally reward and is arguably the least valuable of the three to

prove. Until one of these is chosen, "verified training" should not be claimed

in any public material.



---



## Not claimed



No live network, no value, no users, no independent security review, no legal

entity, no real training corpus, no consensus. Test YUKI has no value.

































































































































































