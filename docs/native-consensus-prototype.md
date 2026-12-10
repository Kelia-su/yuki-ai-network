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
2. **No view change or timeouts.**
   If the round proposer is offline, the cluster stops. There is no round
   timeout, no `+2/3` unlock rule and no external liveness mechanism.
3. **Persistence is a restart-recovery scaffold.**
   Committed blocks, certificates, votes, and current height/round are stored in
   SQLite. Uncommitted proposal/vote replay and double-sign evidence locking are
   not production-complete.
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

Native block **v3** now carries:

```text
version = 3
state_root      (registry snapshot, retained)
ledger_root     (native_state commitment after state updates)
model_root      (empty model root until the model timeline is wired)
params_hash     (network + chain id + producer)
app_hash        (ledger_root + model_root + params_hash)
```

Schema version 12 adds the commitment columns. Existing v2 blocks remain
parseable and verifiable through the v2 domain and signature context; new blocks
are v3. Genesis is v3.

## Next integration steps

1. Replace test signatures with the project hybrid signature suite and verify
   votes before tallying.
2. Persist height/round/vote state and add double-sign protection.
3. Add round timeouts/view change; then TLS and peer authentication.
4. Add genesis/snapshot sync and adversarial partition tests.
5. Feed the model timeline root into `model_root` instead of the empty root.
6. Extend rollback: `rollback_to()` restores the registry snapshot but does not
   reconstruct the full v3 `ledger_root`; a full app-state snapshot/replay is
   still required before multi-node rollback can be trusted.

Do not call this a live decentralized network. It is a runnable skeleton that
proves the local four-validator path and its failure boundaries.
