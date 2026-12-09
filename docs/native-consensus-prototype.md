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

1. **Test signatures, not cryptography.**
   Votes use deterministic SHA-256 placeholders. The BFT engine does not verify
   hybrid Ed25519/ML-DSA signatures.
2. **No view change or timeouts.**
   If the round proposer is offline, the cluster stops. There is no round
   timeout, no `+2/3` unlock rule and no external liveness mechanism.
3. **No persistence.**
   Blocks, votes and validator state are in memory per process. Restart loses
   consensus state.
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

`src/yuki/native_state.py` now computes a deterministic Merkle root over the
native consensus tables (registry/node state, works, rewards, treasury/founder
payouts, audit pools, bonds, bans, challenges, disputes, and related state).
`NativeNode.state_commitment()` exposes it and `status()`/`reconcile()` report
it.

This root is **not yet in the v2 native block header**. It is the state-root
input for the next block-version migration; the current testnode's block format
is unchanged.

## Next integration steps

1. Put `state_commitment()` plus `model_root` into a new native block header
   version and replay old blocks through a migration path.
2. Add `model_root`/`anchor_root` to the native block header (or migrate the
   prototype into `NativeNode`).
3. Replace test signatures with the project hybrid signature suite and verify
   votes before tallying.
4. Persist height/round/vote state and add double-sign protection.
5. Add round timeouts/view change; then TLS and peer authentication.
6. Add genesis/snapshot sync and adversarial partition tests.

Do not call this a live decentralized network. It is a runnable skeleton that
proves the local four-validator path and its failure boundaries.
