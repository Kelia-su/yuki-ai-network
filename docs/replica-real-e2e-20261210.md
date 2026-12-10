# Replica real-evidence E2E — 2026-12-10

## Setup

- Evidence A: real RTX 3070 worker result from `D:\YukiRuntime\crossbackend-28trr0mf`
- Evidence B: real RTX 5060 worker result from the same assignment
- NativeNode replica group: W=10, 2 slots, share weights 5/5
- Schema v23 worker keys: each slot has a distinct registered hybrid worker key and a signed reveal covering chain_id, worker_account and payout_account; the group binds the evidence assignment account
- Evidence compared with `replication.compare_replicas` (atol 1e-4)

## Result

```text
verdict: agree
worst_abs: 1.3650481833e-05
worst_tensor: encoder.layers.0.self_attn.in_proj_bias
finalize: height 2
materialize:
  work A: audit_mode=replicated, weight=5
  work B: audit_mode=replicated, weight=5
seal:
  user_total 9.4
  entries 4.7 / 4.7
  treasury 0.1
```

## Caveat

`replica_slots.account` is currently a payout identity. The evidence header's
assignment account is not cryptographically bound to that slot at reveal time.
This E2E proves the numeric evidence/share/settlement path and the v21 worker
signature binding, not assignment-account/chain/payout binding. A production protocol must bind each slot to a worker key/signature and
to the assignment account before accepting evidence.

The HTTP dispatcher is operator/test-only; it starts no server and has no public
authentication.