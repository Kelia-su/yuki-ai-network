# Native consensus prototype (plan B)

Status: **executable local prototype**, not a production validator network and
not connected to `NativeNode`, the Yuki reward ledger or the audit layer.

The goal of this scaffold is to prove the state-transition, P2P and 2/3-finality
interfaces before replacing the single producer.

## Runnable demo

```powershell
X:\Yuki\yuki-ai-network\.venv\Scripts\python.exe -B `
  X:\Yuki\yuki-ai-network\scripts\consensus_demo.py
```

Expected shape:

```json
{
  "height": 1,
  "block_hash": "...",
  "ledger_root": "...",
  "validators": 4,
  "finality": "3 of 4 precommits (prototype)"
}
```

All four local nodes must report the same block hash and ledger root.

## Modules

```text
src/yuki/consensus/
  types.py       BlockHeader/Block/Transaction/Vote/CommitCertificate
  state.py       app_hash over ledger_root + model_root + params_hash
  ledger.py      integer balances, nonces, transfers, account Merkle root
  chain.py       genesis, candidate build, deterministic block execution
  bft.py         propose/prevote/precommit, 2/3 certificate, equivocation check
  signing.py     Ed25519 + ML-DSA validator identity/signing
  store.py       SQLite blocks, certificates, votes and restart state
  p2p.py         length-prefixed asyncio TCP frames, request/response
  node.py        wired 4-validator local cluster and block sync
```

## What is tested

- Ledger transfers, nonce replay rejection, insufficient balance, self-transfer
- Deterministic ledger roots independent of insertion order
- Genesis and block execution, previous-hash/timestamp/chain-id checks
- BFT: 3/4 precommits commit, 2/4 do not, duplicate votes are idempotent,
  equivocation and cross-round votes are rejected
- P2P: frame limits, request/response, broadcast, malformed frames
- Four local nodes commit one block with identical hash/root
- Two consecutive heights commit without losing the next proposer
- One offline validator still reaches 2/3; two offline validators stall without
  committing
- A second node syncs a certified committed block from a peer
- A forged `COMMIT` without a 2/3 precommit certificate is rejected
- Four nodes settle a real `TRANSFER` and converge on the same balances
- Wire parsers reject coercible/unknown fields and nested payloads survive
  `dataclasses.replace`

Run:

```powershell
X:\Yuki\yuki-ai-network\.venv\Scripts\python.exe -B -m pytest -q `
  tests\test_anchors.py tests\test_consensus_chain.py `
  tests\test_consensus_bft.py tests\test_consensus_p2p.py `
  tests\test_consensus_node.py
```

## Deliberate prototype boundaries

These are **not** production-ready:

1. **Hybrid signatures are wired; production key custody is not.**
   When a node is constructed with `key_pair` and `validator_public_keys`, the
   prototype verifies Ed25519+ML-DSA proposal/vote/certificate signatures. The
   legacy test mode is retained only for older tests.
2. **View change has a timeout coordinator and lock rules.**
   The BFT state machine carries `valid_round`, a Polka certificate, and a
   locked value/round; a proposal that changes the locked value without a
   matching 2/3 prevote proof is rejected. A round-timeout loop broadcasts
   `ROUND_CHANGE`; an offline proposer test reaches the next proposer. Full
   Tendermint `+2/3` unlock/proposer-rotation edge cases still need adversarial
   review.
3. **Persistence is a restart-recovery scaffold.**
   Committed blocks, certificates, votes, and current height/round are stored in
   SQLite; restart-to-next-height is tested. Uncommitted proposal replay and
   persistent double-sign evidence locking are not production-complete.
4. **No TLS or peer authentication.**
   P2P is plain localhost TCP with node-id labels; any local process can connect.
5. **No block/state sync from genesis or snapshots.**
   `sync_from()` fetches committed blocks plus their 2/3 precommit certificates
from a directly connected peer only; each certificate is verified before apply.
6. **No integration with Yuki's reward/audit state.**
   `ledger_root` covers the prototype account ledger, not registry, rewards,
   treasury/founder, audit pools, works, challenges, bans or bonds.
7. **No double-sign evidence persistence or slashing.**
8. **No production mempool, fee market or DoS hardening.**

## Native state commitment

`src/yuki/native_state.py` computes a deterministic Merkle root over the native
consensus tables (registry/node state, works, rewards, treasury/founder payouts,
audit pools, bonds, bans, challenges, disputes, and related state).
`NativeNode.state_commitment()` exposes it and `status()`/`reconcile()` report
it.

Consensus-root rules:

- eight tables with proxy `AUTOINCREMENT` ids (`rewards`, `bonds`,
  `treasury_payouts`, `audit_pool`, `audit_rewards`, `audit_payouts`,
  `faucet_mints`, `challenges`) are hashed without their `id` column;
- `audit_usage` is a node-local wall-clock DoS quota and is excluded;
- a REAL value reaching a consensus table is rejected rather than decimalized.

Native block **v4** now carries:

```text
version = 4
state_root      (registry snapshot, retained)
ledger_root     (native_state commitment after state updates)
model_root      (empty model root until the model timeline is wired)
params_hash     (network + chain id + producer)
app_hash        (ledger_root + model_root + params_hash)
reward_refs     (content-addressed reward references; recomputed from reward_ids
                 and checked against the rewards table on validation)
```

Schema versions 12-14 add commitment columns, full app snapshots, and v4
content-addressed reward refs. `rollback_to()` restores the target snapshot, keeps transaction logs
and marks post-target transactions reverted, then verifies the restored
`ledger_root` against the target block. Existing v2/v3 blocks remain
parseable and verifiable through their versioned domains; new blocks are v4.
Genesis is v4.

## Next integration steps

1. Add production validator key custody and persistent double-sign evidence.
2. Harden view-change edge cases and add TLS/peer authentication.
3. Add genesis/snapshot state sync and adversarial partition tests.
4. Feed the model timeline root into `model_root` instead of the empty root.
5. Move the real reward/audit execution path onto the four-validator engine.

Do not call this a live decentralized network or production-ready consensus.
The independent final review still blocks production on TLS/peer authentication
and the remaining prototype/native integration boundaries. Proposal round binding, locked-value reproposal, timestamp-step bounds,
self-vote recovery filtering, mempool cleanup, f+1 round-change thresholds and
v4 reward-ref validation were fixed in the latest hardening pass. TLS is
supported but not enforced; mTLS identity binding is still pending. Signed
transactions are now the `Chain` default; app snapshots keep a genesis plus
bounded recent rollback window. Locking happens at the 2/3 prevote Polka,
signed vote/lock high-water state is restored on restart, locked values can be
re-proposed with a Polka, Proposal envelopes bind the current round/proposer,
`ROUND_CHANGE` requires hybrid signatures plus f+1 validators, and
`Chain(require_signatures=True)` enforces hybrid transaction signatures.
