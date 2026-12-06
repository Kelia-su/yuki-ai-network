# Native testnet node — Stage 3 note

This document describes the trusted single-producer coordinator added in Stage 3.
It is **not** a mainnet, consensus, production-issuance, or proof-of-useful-work
specification.

## Trusted primitives (not HTTP surfaces)

`NativeNode.submit_audited_work(...)` and `NativeNode.claim_reward(...)` are
retained for accounting fixtures and tests. They accept caller-supplied evidence
or reward amounts and are marked trusted internal/testing primitives. Do not wire
them directly to HTTP/RPC.

The production-intent path is:

1. `text_work.TextWorkAssignment` fixes the model config, corpus hash, full
   baseline checkpoint file hash (including AdamW state), baseline model-state
   digest, exact `[start_step, end_step)` and derived
   `steps * batch * context` targets.
2. `text_work.run_worker_segment(...)` trains that segment in a worker-owned
   directory and exports a checkpoint plus deterministic tensor-delta evidence.
3. `text_work.build_signed_share(...)` signs a Share v2 binding account,
   assignment task id, fixed spec digest, work-unit id, target count and evidence
   digest.
4. `NativeNode.submit_text_work_result(...)` independently replays the same
   segment from the trusted baseline/corpus in a separate auditor directory,
   compares float64 deltas element-wise, and persists work only on a pass.
5. `NativeNode.seal_training_window(...)` seals a window from stored audited
   weights using the existing `SettlementEngine.freeze` path and
   `issuance.PoolShares.l0()`: 99% user allocation, 1% treasury, floor12 rules,
   original day cap and persisted window cap. The manifest, user rewards and
   treasury payout are written atomically.

## Audit-all mode

Phase 3 runs **audit-all CPU test mode** (`audit_all_cpu_test`). Every submission
is replayed; there is no sampling estimate and no claim that unselected work is
verified. Audit cost therefore scales with every submitted segment. That is
acceptable for a test node and unsuitable for production volume without a
separate sampling/verification design.

The replay uses `torch.load(..., weights_only=True)` through `yuki.text_lm`.
Tensor keys, shapes and finiteness are checked before numeric comparison. The
auditor, not the caller, decides the verdict.

Same-CPU/torch environment is the only determinism claim. Cross-GPU, driver,
cuBLAS or attention-backend bitwise equality is not guaranteed and is not
claimed.

## Sealed windows and budgets

- A work item is bound to one `(settlement_day, window_id)`.
- Once a window is sealed, late submissions for that window are rejected, so the
  denominator cannot change.
- Retrying a seal with the same cap and manifest version returns the stored
  digest/receipt. Different cap or version is rejected.
- Window caps are persisted; sums across sealed windows for a day cannot exceed
  the original `issuance.cap_for_day(day)`.
- User rewards and treasury are frozen at seal height and minted after four
  subsequent native blocks, matching `credits.CONFIRMATIONS`. Pending/frozen
  amounts are not in total supply until minted.
- `reconcile()` reports user reward buckets, treasury buckets and
  `available_balances + fees_collected == total_supply`.

## Native block commitment is narrow

The native v2 block commits to its canonical transaction ids, user reward ids,
transaction root and **the full account-registry state snapshot root**, previous
block hash and producer signature.

It does **not** yet commit independently to the complete task/work/window/reward
evidence state. Those rows are atomically persisted and checked by the node, but
an independent node cannot currently replay consensus from the block root alone.
The narrow commitment is deliberate for this phase; do not describe it as
independently replayable consensus.

Sealed manifests and audit digests are durable coordinator evidence. A future
version should add a protocol-level commitment for the full task/window state
rather than silently reinterpreting the v2 header.

## Current research limits

- Single producer, no peer fork choice or independent block validation network.
- No proof that the worker performed no extra off-protocol computation; replay
  only shows the fixed segment is reproducible.
- No heterogeneous hardware determinism claim.
- No verification reward pool. Verification tasks, if used, must be separate
  fixed tasks and are not mixed into the training window.
- No HTTP/RPC/CLI surface for these coordinator methods in this phase.
- SQLite uses rollback journaling, not WAL; UNC/SMB database paths are rejected
  and mapped network drives must be avoided by operational policy.
