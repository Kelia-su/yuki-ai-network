# Prototype implementation notes

**Status: local simulation prototype (v0.1).** This is real, tested code — but it
is not a network, not a chain, not distributed training, and not a production
implementation.

There is no consensus, no peer-to-peer transport, no on-chain settlement, no
trained model, no inference service and no real asset. Every YUKI number below
is simulated. The prototype exists to make the whitepaper's *testable* claims
executable, so that errors in arithmetic, encoding or state transitions show up
as failing tests instead of as review comments.

Licensing: the repository has no selected license. This code is not
open-source-licensed and must not be treated as such.

---

## 1. What is implemented

| Area | Whitepaper | Module |
| --- | --- | --- |
| Eight-decimal arithmetic, floor-not-round | §16.4(4), §16.5 | `src/yuki/units.py` |
| Canonical encodings, domain separation | §20.6, §20.8 | `src/yuki/canonical.py` |
| 181-month issuance schedule | §16.1–16.3 | `src/yuki/issuance.py` |
| Ed25519 + ML-DSA-44 hybrid authorization | §20.6 | `src/yuki/crypto/hybrid.py` |
| Address commitment, proof of possession | §20.8 | `src/yuki/crypto/address.py` |
| Labelled HKDF-SHA-512 wallet derivation | §20.7 | `src/yuki/crypto/wallet.py` |
| Argon2id + AES-256-GCM backups | §20.7 | `src/yuki/crypto/backup.py` |
| Accounts, nonces, transfers, rotation | §20.6–20.10 | `src/yuki/accounts.py` |
| Pool shares, frozen manifests, floor8 rewards | §14.1–14.4, §16.4 | `src/yuki/settlement.py` |
| Merkle inclusion proofs | §14.4 | `src/yuki/merkle.py` |
| Idempotent execution, finality, reorg retry | §16.4(5)–(7) | `src/yuki/settlement.py`, `src/yuki/execution.py` |
| Lease fencing, single beneficiary, replay | Roadmap stage 1 | `src/yuki/leases.py` |
| Free-quota reservations and timeout safety | §15.3–15.4 | `src/yuki/quota.py` |
| Measured training (numpy), FedAvg, checkpoint resume | §5, Roadmap stage 2 | `src/yuki/training.py` |
| Training result -> verified contribution event | §6, §14.1 | `src/yuki/work.py` |
| CLI demo and self-checks | — | `src/yuki/cli.py` |

### Per-work pool audit (in-memory, stage 1)

`src/yuki/pool.py` binds one signed v2 share to account, fixed `spec_digest`,
`work_unit_id` and result-byte digest. The pool issues one deterministic
assignment per `(account, spec digest)`, fetches the artefact by content id,
verifies the signature, replays the fixed spec and stores the audit record with
that work item. Weight is derived from `TaskSpec.steps * TaskSpec.batch`, not
from the miner's token claim; a v1 share has no task binding and is rejected for
settlement. `src/yuki/pool_http.py` is only a thin POST/GET entry point, so an
independent client that POSTs a share gets the same audit path.

A work item is bound to exactly one settlement day when its events are first
exported. Re-exporting the same day returns the same event ids (so a failed
send can retry); exporting it for another day raises. This is still an
in-memory prototype: assignments, work records and audit records are not
persisted, and replay auditing is not a training proof. Persistence, restart
recovery and the training-model stage remain future work, not completed here.

## 2. Run it

Windows, from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m yuki verify
.\.venv\Scripts\python.exe -m yuki schedule
.\.venv\Scripts\python.exe -m yuki demo --backup
.\.venv\Scripts\python.exe -m pytest
```

Current result: run `pytest` for the current count; the suite now includes the
cross-module pool regressions.

Measured training run:

```powershell
.\.venv\Scripts\python.exe -m yuki train --steps 60 --workers 2
```

It trains two workers on disjoint corpus shards, verifies each checkpoint by recomputing its validation loss, averages the parameters, then settles the measured token counts through the same settlement engine as section 3.

## 3. Reproduced whitepaper numbers

`tests/test_issuance.py` transcribes Table 7 exactly; `tests/test_settlement.py`
transcribes Table 9 exactly.

| Protocol month | Daily cap | Monthly cap | Cumulative cap |
| --- | --- | --- | --- |
| 1 | 1,000.00000000 | 30,000.00000000 | 30,000.00000000 |
| 3 | 960.40000000 | 28,812.00000000 | 88,212.00000000 |
| 6 | 903.92079680 | 27,117.62390400 | 171,236.42870400 |
| 12 | 800.73135075 | 24,021.94052249 | 322,924.91439780 |
| 24 | 628.34728215 | 18,850.41846456 | 576,329.49523638 |
| 36 | 493.07462062 | 14,792.23861854 | 775,180.30769142 |
| 60 | 303.62565581 | 9,108.76967425 | 1,053,670.28596182 |
| 120 | 90.34476809 | 2,710.34304263 | 1,367,193.19091106 |
| 150 | 50.00000000 | 1,500.00000000 | 1,427,577.51850486 |
| 181 | 50.00000000 | 1,500.00000000 | 1,474,077.51850486 |

Settlement scenarios (all eligible, 1% fee, L0):

| Scenario | Month | My / network weight | Gross | Treasury | My reward |
| --- | --- | --- | --- | --- | --- |
| D1 | 1 | 100 / 1,000 | 1,000 | 10 | 99 |
| D2 | 1 | 100 / 5,000 | 1,000 | 10 | 19.8 |
| D3 | 1 | 0 / 0 | 0 | 0 | 0 |
| D5 | 2 | 100 / 1,000 | 980 | 9.8 | 97.02 |
| D6 | 150 | 100 / 1,000 | 50 | 0.5 | 4.95 |

The treasury formula is the one in §16.5 — `F_p = floor12(ΣR_i / 99)` — not "1% of
gross". Those coincide only when every account is eligible; when someone is
ineligible the difference is exactly the unissued allowance, and the tests pin
both behaviours.

## 4. Requirements trace

| Requirement | Where enforced | Test |
| --- | --- | --- |
| Amounts floored at 12 decimals, remainders unissued | `units.floor_amount`, `settlement.freeze` | `test_issuance.py::test_floor8_floors_and_never_rounds_up` |
| No floats anywhere in money | `units._to_decimal`, `canonical._reject_floats` | `test_issuance.py::test_rejects_excess_precision_and_floats` |
| Ineligible accounts stay in the denominator | `SettlementEngine.freeze` | `test_ineligible_accounts_stay_in_the_denominator` |
| Issuance never exceeds the pool budget | `freeze` invariant + `unissued` | `test_issuance_never_exceeds_the_pool_budget` |
| Freeze only after the appeal window and dispute resolution | `freeze` preconditions | `test_freeze_window_and_disputes` |
| One final beneficiary per work unit | `add_event`, `leases.complete` | `test_one_beneficiary_per_work_unit`, `test_one_beneficiary_per_unit` |
| Corrections supersede without double counting | `SettlementEngine.correct` | `test_corrections_supersede_without_double_counting` |
| Pools are independent; an empty pool issues nothing | per-`(day, pool)` manifests | `test_other_pool_is_not_skipped_when_training_is_empty` |
| Merkle inclusion with domain separation | `merkle`, `SettlementManifest.proof_for` | `test_every_proof_verifies`, `test_tampered_leaf_and_wrong_index_fail` |
| Idempotent execution per `(day, pool, account, version)` | `ExecutionLedger` | `test_execution_is_idempotent`, `test_submit_mine_and_confirm` |
| Reorg reverts and retries the *frozen* instruction | `SettlementRunner.handle_reorg` | `test_reorg_before_finality_reverts_and_retries_once` |
| Hybrid AND verification, no downgrade | `crypto.hybrid.verify` | `test_both_signatures_are_required`, `test_missing_mldsa_signature_is_not_a_fallback` |
| Cross-purpose signature reuse rejected | Ed25519 + ML-DSA context binding in `crypto.hybrid` | `test_message_and_context_are_bound`, `test_hybrid.py::test_ed25519_component_binds_the_context` |
| Fixed 107-byte transfer profile, canonical decoding | `accounts.TransferEnvelope` | `test_envelope_is_exactly_107_bytes` |
| Nonce replay, cross-chain replay, expiry | `AccountRegistry.transfer` | `test_replayed_nonce_is_rejected`, `test_cross_network_replay_is_rejected`, `test_expired_transaction_is_rejected` |
| Rotation keeps the address, retires the old key | `AccountRegistry.rotate` | `test_rotation_keeps_the_identifier_and_retires_the_old_key` |
| Rotation needs proof of possession of new keys | `rotate` | `test_rotation_requires_new_key_possession` |
| Supply = minted − burned, reconciled | `AccountRegistry.check_supply` | `test_supply_reconciliation` |
| Encrypted, authenticated, tamper-rejecting backup | `crypto.backup` | `test_backup_rejects_tampering`, `test_backup_rejects_weakened_kdf_parameters` |
| Deterministic labelled key derivation | `crypto.wallet` | `test_wallet_derivation_is_deterministic_and_label_separated` |
| Fencing tokens, expiry, deterministic replay | `leases` | `test_reassigned_unit_fences_the_old_worker`, `test_replay_reconstructs_identical_state` |
| Atomic quota reservation, no overcommit under concurrency | `quota` | `test_concurrent_reservations_never_oversubscribe` |
| Effective tokens are measured, not declared | `training.train_worker` | `test_token_accounting_matches_steps_times_batch` |
| Checkpoint resume replays bit-identically | per-step RNG `(seed, worker, step)` | `test_checkpoint_resume_is_bitwise_identical` |
| Verification recomputes validation loss | `training.verify_result` | `test_verification_rejects_tampered_weights` |
| Token inflation and duplicate work rejected | `work.TrainingWorkLedger` | `test_work_ledger_rejects_inflated_tokens` |
| Timeout cannot release capacity still in use | `quota.release` | `test_timeout_cannot_release_while_execution_may_still_run` |

## 5. Deliberate limitations

These are not oversights; they are the boundary of what a single-process
prototype can honestly demonstrate.

1. **No consensus and no chain.** `AccountRegistry` and `SimulatedChain` live in
   memory; "finality" is a block count. State proofs, fork choice, validator
   sets and real reorg semantics are unimplemented.
2. **Pending mints are credited immediately.** In a real system a pending
   settlement is *not* a received balance (§16.4(7)). Here the prototype mints
   first and confirms later, then reverses on reorg. That is a simulation
   shortcut and a settlement-authority risk in production.
3. **The training path is real but tiny.** `training.py` performs genuine
   gradient descent on a 32-token synthetic language model and reports measured
   tokens, so settlement no longer consumes a declared number. It is still not
   the whitepaper's training: there is no transformer, no GPU, no real corpus,
   no gradient compression and no cross-device communication cost. Verification
   recomputes the validation loss from the submitted weights — it catches
   corruption and misreporting, **not** dishonest training on the wrong data.
   Independent verification (§6) remains research. Remote workers are also not
   yet scoped identities: everything runs in one process under one key.
4. **No data availability.** Manifests commit to evidence *digests*; nothing
   guarantees the evidence can be retrieved for an appeal.
5. **ML-DSA comes from a pure-Python library** (`dilithium-py`), which is not
   constant-time, not audited, and has no published known-answer-vector run in
   this repository. §24.1 requires cross-implementation KATs and
   missing/invalid-signature rejection under review; only the latter is tested.
6. **No hybrid transport.** X25519MLKEM768 key establishment, node session
   authentication and channel binding (§20.9) are absent.
7. **Time is simulated.** The seven-day appeal window is a day counter passed by
   callers, not wall-clock time; no scheduler or job queue exists.
8. **Authority is not separated.** Issuance, treasury and registry live in one
   process with one operator. §16.10 and §23 require independent authority for
   production; the prototype cannot demonstrate that.
9. **Backup profile.** The default Argon2id profile is the whitepaper's
   (m=65,536 KiB, t=3, p=4) but tests use a deliberately weak profile for speed.
   Memory zeroing, crash-during-rotation recovery and mnemonic formats are not
   implemented.
10. **No license.** Nothing here may be redistributed or reused without a
    license decision and third-party rights review (README, Licensing).

## 6. Reasonable next steps

1. Run the two independent external nodes from Roadmap stage 2: same base model,
   real corpus, measured communication and recovery, with workers as separate
   scoped identities rather than calls in one process.
2. Add NIST/FIPS 204 known-answer vectors and cross-implementation checks for
   ML-DSA-44, including malformed-signature corpora.
3. Write an ADR for the consensus/execution layer and for the pending-vs-
   received balance model before any testnet claim.
4. Add an evidence store with retrieval tests, so appeals can be exercised
   against real manifests.
5. Independent review of `settlement.py` arithmetic and `crypto/` before any
   public testnet with value, even valueless test tokens.

## 7. Cross-device reproducibility (measured 2026-12-06)

`scripts/epsilon_probe.py` trains an identical fixed-seed model for 200 steps on
two different GPU architectures and compares every parameter element-wise.

| Run | GPU | SM | torch | final loss |
| --- | --- | --- | --- | --- |
| A | RTX 3070 Laptop | 8.6 | 2.10.0+cu128 | 0.9417480409 |
| B | RTX 5060 | 12.0 | 2.10.0+cu128 | 0.9417480409 |

Result: **maximum relative error 0.0 across all 808 parameters**; both runs
share one wheel file, fp32 is disabled in favour of float64, TF32 is off and
deterministic algorithms are enabled.

What this does and does not show:

* It shows cross-architecture verification is viable for a small model: on
  Ampere and Blackwell, the same operator sequence produces bit-identical
  parameters, so a mismatch can be treated as fraud rather than noise.
* It does **not** generalise to large models. Split-K reductions, tensor cores
  and cross-SM reductions appear at larger shapes and are expected to introduce
  a non-zero epsilon; that must be measured before any tolerance is published.
* Both GPUs belong to the same operator, so this is device diversity, not
  independent-operator diversity.

Reproduce with:

```powershell
python scripts/epsilon_probe.py run --out local.json
python scripts/epsilon_probe.py run --out remote.json   # on the second machine
python scripts/epsilon_probe.py compare local.json remote.json
```

## 8. Large-shape divergence (same day, follow-up)

`scripts/epsilon_large.py` repeats the experiment at 4096-wide matmuls
(18.9M parameters, 10 steps, float32, TF32 off), where cuBLAS is more likely to
choose different reduction strategies.

| tensor | elements | max rel | mean rel | max abs |
| --- | --- | --- | --- | --- |
| fc1.weight | 16,777,216 | 6.319e-04 | 2.681e-09 | 1.863e-09 |
| fc2.weight | 2,097,152 | 1.965e-03 | 1.054e-08 | 1.863e-09 |
| fc1.bias | 4,096 | 1.024e-05 | 4.176e-09 | 9.313e-10 |
| fc2.bias | 512 | 1.131e-06 | 8.259e-09 | 4.657e-10 |

Final loss is identical to ten decimals (1.0826735497); strict bitwise
comparison fails on every tensor.

**Interpretation.** The maximum *relative* error looks alarming (2e-3) but the
maximum *absolute* difference is pinned at 1.9e-09. That is **not** float32
epsilon near 1.0 (which is about 1.19e-07, i.e. 2^-23); it is one unit in the
last place for parameters of magnitude around 0.02, where the ULP is ~1.5e-09.
In other words the two GPUs agree to a single bit for each parameter, and the
large relative errors come from parameters whose value is close to zero.
Average relative error, 3.6e-09, is the honest scale.

**Consequence for verification.** A "mismatch means fraud" rule is safe for
small models (section 7) and wrong for large ones. The workable rule is:

* absolute tolerance around 1e-8, plus
* mean relative error below 1e-6,
* never maximum relative error as the criterion.

**Caveat.** A 1.9e-09 floor suggests both GPUs used the *same* reduction order
and only rounded differently; a genuine split-K effect would produce a larger
absolute gap. Confirming split-K needs extreme aspect ratios (e.g.
512 x 16384 x 512), which is not yet tested.

## 9. Split-K confirmed at extreme aspect ratios

`scripts/splitk_probe.py` multiplies fixed random matrices with K much larger
than M*N, which is where cuBLAS may split the K reduction across thread blocks.

| shape (M,K)x(K,N) | elements | max abs | mean abs | max rel | bitwise |
| --- | --- | --- | --- | --- | --- |
| dot_like (512,16384)x(16384,512) | 262,144 | 6.104e-04 | 8.507e-05 | 4.967e-02 | no |
| tall_skinny (8192,8192)x(8192,64) | 524,288 | 1.831e-03 | 1.053e-04 | 1.461e-01 | no |
| batched_vec (4096,4096)x(4096,1) | 4,096 | 0.0 | 0.0 | 0.0 | yes |

float32 epsilon near 1.0 is 1.19e-07, so the first two cases differ by roughly
5,000x and 15,000x machine epsilon: this is a **different reduction order**, not
rounding. The matrix-vector case stays bitwise identical because there is no
partial-sum tree worth splitting.

**Consequence.** There is no single global epsilon. The same two GPUs agree
bitwise on small/square shapes (sections 7-8) and disagree by 1e-3 in absolute
terms on tall-K shapes. Any verification tolerance has to be measured **per
workload class** and published alongside the task specification.

A defensible starting point for tall-K matmul workloads is ``rtol=1e-4`` with
``atol=1e-3`` (outputs here have magnitude ~128, so 1.8e-3 absolute is ~1.4e-5
relative). For small square models, bitwise equality still holds and is
preferable.

**What this means for the network, not just the maths.** If two honest nodes on
different architectures run the same tall-K task, their parameters *will*
differ in the last few bits of the reduction. Treating that as fraud would
reject honest work; treating it as rounding would accept small real
discrepancies. The only sound answer is a published, measured, per-workload
tolerance - which is exactly what the whitepaper asks for in Section 6 and
Appendix B03.

## 10. Resident worker and steady-state measurement

`scripts/resident_worker.py` starts the remote worker once and feeds it units as
JSON lines, so SSH, interpreter start-up and CUDA context creation are paid once
instead of once per unit.  Two warm-up units per side are discarded.

| run | model | units | 3070 p50 | 5060 p50 | p50 ratio | max/p50 (3070) | throughput |
| --- | --- | --- | --- | --- | --- | --- | --- |
| no warm-up | 256 wide, batch 64 | 8+8 | 0.099 s | 0.203 s | 2.06x | 11.3x | 6,638 tok/s |
| warm-up | 256 wide, batch 64 | 8+8 | — | — | — | — | — |
| warm-up | 1024 wide, batch 128 | 8+8 | 0.206 s | 0.259 s | 1.26x | **1.10x** | **87,396 tok/s** |

Three findings:

1. **Warm-up removes the fake straggler.** Without it the first unit per node
   costs 1.12 s against a 0.099 s median (11x); with it, max/p50 falls to 1.10x.
   Any scheduler that assigns one unit per process will always see a straggler
   that is really CUDA context creation.
2. **The device ratio depends on task size.** At 256 wide the 3070 looks twice as
   fast (2.06x) because the work is dominated by kernel launch; at 1024 wide with
   batch 128 the gap shrinks to 1.26x. Neither number is "the" GPU comparison —
   both are workload-specific.
3. **Throughput rose 13x** (6.6k to 87.4k tokens/s) purely from removing start-up
   overhead and enlarging each unit. That is why per-unit timing, not wall clock
   per round, is the metric to track.

## 11. Twelve-decimal amounts, blocks and pool mode

**Precision.** Amounts use **twelve** decimals (`units.DECIMALS = 12`), and
Section 16.4(4) of the whitepaper now says so as well. The earlier draft fixed
eight decimals, which is not enough for tail issuance: 50 YUKI/day is shared by
100 blocks and then by every miner in a block, so a share of 1e-9 would floor to
zero and real work would be paid nothing. Twelve decimals moves that cliff
10,000x further out (1e-12 resolution). The settlement formula is now written
`floor12`; the code keeps `floor8` only as an alias of `floor_amount` so older
scripts keep working.

**Blocks.** A day is cut into `BLOCKS_PER_DAY = 100` settlement windows of 864
seconds. Each block has its own gross budget (`daily_cap / 100`), its own frozen
manifest and its own rounding; an empty block issues nothing and does not carry
forward. `src/yuki/chain.py` links the headers: each binds the previous hash,
the slot, the cap, the denominator, the manifest digest and the Merkle root of
the allocations, so editing any field breaks every later link.

**Pool mode.** `scripts/pool_http.py` runs the operator side: settle the window,
produce a signed-by-hash header, serve `/head` and `/block/<height>`. The miner
side pulls the headers over HTTP and re-verifies the chain locally. Miners are
not required to trust the operator's balance endpoint - that verification is the
only check on a centralised pool.

**Not implemented, deliberately:** block producer election beyond the single
authorised operator, fork choice, absolute finality and P2P gossip. With one
producer there is no fork to choose; finality is defined as "the block's
manifest is frozen and its seven-day appeal window has closed"; propagation is
HTTP polling, which costs a few kilobytes per block.

## 12. Native testnet and measured text training (2026-12-06)

The new `text_lm` path trains a byte-level causal Transformer on actual text.
The local Alice acceptance run used 151,095 bytes of independently hashed text,
contiguous 80/10/10 partitions, 478,976 parameters, and 500 optimizer steps on
an RTX 3070 Laptop GPU. Training consumed 1,024,000 next-byte targets. Held-out
validation loss fell from 5.758964 to 2.354976; test loss was 2.356382. These
are learning measurements for a small experimental model, not conversational
quality or general intelligence claims. The source text and original license
notice are retained outside this repository in the local dataset directory.

The measured artifacts are in
`D:\YukiRuntime\training\alice-20261206-211327`, including `acceptance.json`,
the model checkpoint, report and generated sample. Corpus SHA256 is
`b44b499274ef98e0bc12c190ee08d9c63480b7c96946101a540a0cb24b3a944c`.
Controlled same-environment GPU resume matched uninterrupted training exactly
in the acceptance check. General cross-GPU reproducibility is not established.

`native_node` and `node_store` add a SQLite-backed single-producer native
testnet library. Runtime databases and test temporary files belong on local
disk (`D:\YukiRuntime`), while source remains on X:. Account registration,
signed transfers, nonces, receipts, signed v2 blocks and rollback are durable.
The test clock is explicitly manual: advancing it does not establish that seven
real days elapsed. The new v2 native block format is separate from the older
settlement header simulation. Its account snapshot commitment is not a full
independently replayable consensus state commitment.

`native_rpc.make_server` exposes loopback-only health/network, head/block,
account and transaction queries, plus signed registration and transfer.
Accepted transfers change the current account view before block inclusion;
deposit consumers must check canonical inclusion and confirmation counts.
There are no RPC endpoints for funding, signing, rewards, clock advancement,
rollback or block production. The in-process faucet is testnet-only issuance.

`exchange_sandbox.ExchangeSandbox` provides a local durable outbox for exact
externally signed withdrawal bytes and reversible deposit observations. A
retry uses the same request/transaction identity, including after a lost
response or process restart. Every tracked deposit, including previously
credited ones, must be rechecked after head changes; a reorg can return it to
pending or reverted. A real exchange must atomically reconcile those changes
with its own customer ledger. This sandbox does not connect an exchange,
credit customer funds, provide automatic chain-wide deposit discovery, or
establish eligibility for a listing.

Production release still requires multi-producer consensus/fork handling,
complete state replay and data availability, durable wallet/operator workflows,
independent security review, broader adversarial and long-running tests, and
the selected exchange's technical and legal review. No mainnet or asset
issuance was performed as part of this implementation.

The `text_work` coordinator now connects real fixed text-model segments to
native testnet settlement. Signed evidence binds the exact task, corpus,
baseline checkpoint (including optimizer) and target count. Independent CPU
replay checks both the model delta and the final optimizer. Only passing work
is persisted. A sealed window uses stored weights, fixed day/window budgets,
the existing 99%/1% allocation and durable treasury accounting. All submissions
are replayed in this phase; sampling cost curves and heterogeneous hardware
tolerances remain research. The coordinator methods remain trusted in-process
interfaces and are not exposed through the loopback RPC.

Final host validation for this working tree: **264 passed in 36.05 seconds**.
Tests used the project CPU environment, one OpenMP/MKL thread and a fresh local
temporary directory on D:. The original pipeline demo and the separate GPU
acceptance experiment were also executed. No commit, push or deployment was
performed. This local handoff closes the current implementation step.

## 13. Runnable node and independent text worker (2026-12-06)

`python -m yuki.node_cli` adds a local operator entry point. Initialization
creates an encrypted producer backup and explicit node configuration; serve
recovers the same producer, verifies metadata and takes an OS process lock.
Status works without unlocking the producer. Stop/restart, management locking,
wrong-password rejection and configuration conflicts are tested using real
subprocesses. Automatic blocks are opt-in; the dispute clock remains manual.

`serve --text-dispatch` enables signed task/input downloads and result upload
over IPv4 loopback. Trusted local operators register fixed descriptors and input
objects. Workers hold their own encrypted identities and run in independent
processes. The coordinator serializes CPU replay, verifies model/optimizer
results and persists work through the existing NativeNode. Neither HTTP task
creation nor client-supplied budgets, paths, tolerances or pass flags are allowed.
The wallet/task preparation commands are documented in `docs/native-testnet-node.md`.

Gemini's read-only review identified stale key authorization after rotation,
shared input replacement, pre-existing native task conflicts and unbounded
replay scratch retention. These were corrected and covered by regression
scenarios: use the current account key, keep shared content objects immutable,
check native identities before dispatch, validate duplicate receipts, and remove
scratch attempts while archiving accepted artifacts by hash. Exact and
overlapping work ranges cannot be assigned twice from the same baseline.

Validation: the full suite passed **275 tests in 110.49 seconds**. A final
CLI auto-budget convenience change then passed its three process tests again
(50.50 seconds); the targeted native-task conflict regression also passed.

The complete CLI acceptance used the earlier real Alice checkpoint and corpus:
two separate local processes continued step 500 to 502, submitted 4,096 targets,
independently replayed them on CPU and recovered identical receipts after
worker retry, node restart and window sealing. After simulating day 8 and
producing four subsequent blocks, balances were 9.9 for the worker and 0.1 for
treasury. Evidence is retained locally in
`D:\YukiRuntime\acceptance\stage5-20261206-230522\acceptance.json`.
Acceptance identities are disposable test fixtures, not ongoing operator keys.

This verifies two processes on one machine with the same CPU environment and
audit-all verification. It does not establish multi-machine text training,
heterogeneous GPU tolerance, public RPC operation or multi-producer consensus.
No public service, mainnet, commit or push was created by this stage.
