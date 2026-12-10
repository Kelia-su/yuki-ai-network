# Dual anchor + native consensus scaffold

Status: **see [native-consensus-prototype.md](native-consensus-prototype.md) for
the executable four-validator prototype and native block v3.** This document
remains the interface/design baseline; it is no longer accurate to say the
prototype has not landed. The current
single-producer `NativeNode` remains the only executable chain. Nothing here is
connected to mainnet or to real Bitcoin transactions yet.

## 1. Dual anchor

`src/yuki/anchors.py` defines the two commitments:

```text
model_root   = Merkle root over append-only ModelRecord leaves
anchor_root  = SHA256(canonical.tagged(
  b"YUKI/checkpoint-anchor/v1",
  canonical_json(anchor_payload)
))
```

The Bitcoin/OpenTimestamps proof is expected to cover `anchor_root`, not a raw
weight file. The model timeline stays independently verifiable through an
inclusion proof:

```text
ModelRecord
  -> inclusion proof
  -> model_root
  -> anchor_root
  -> OTS/Bitcoin
```

### ModelRecord

```text
model_id
parent_model_id
weights_sha256
config_digest
corpus_manifest_sha256
code_commit
eval_digest
created_height
creator
signature
```

Only the first record may have no parent. Duplicate ids and unknown parents are
rejected. The timeline is append-only.

### AnchorBundle

`build_anchor()` produces:

- `CheckpointAnchor` with `timeline_size`
- optional model index and Merkle proof
- `timeline_size`, committed by `anchor_root`
- `anchor_root`

`verify_bundle()` checks that the anchor's `model_root` matches the timeline and
that the model inclusion proof is valid.

The anchor proves existence in time and inclusion. It does **not** prove model
quality, training correctness, chain finality or data licensing.

## 2. Plan-B consensus types

`src/yuki/consensus/` freezes the interfaces for the native BFT migration:

```text
AppState(ledger_root, model_root, params_hash).digest()
BlockHeader(
  version, chain_id, height, previous_hash,
  app_hash, ledger_root, model_root, params_hash,
  tx_root, timestamp, proposer, validator_set_hash, signature
)
Transaction(tx_type, chain_id, nonce, sender, payload, signature)
Block(header, transactions)
Vote(chain_id, validator, height, block_hash, round, phase, signature)
CommitCertificate(chain_id, height, round, block_hash, votes)
```

`app_hash` binds both trees:

```text
app_hash = SHA256(canonical.tagged(
  b"YUKI/consensus/app/v1",
  canonical_json({ledger_root, model_root, params_hash})
))
```

The transaction root is an RFC 6962 Merkle root over canonical transaction
bodies, so the repository's standard inclusion verifier applies. Empty trees use
domain-separated empty roots.

Signatures are variable-length lowercase hex (Ed25519 and the 2,484-byte hybrid
signature both fit). Signing preimages exclude `signature`; transaction ids and
block ids also exclude their own signatures.

`CommitCertificate.has_threshold(n, validator_set)` uses a strict > 2/3 rule over
unique validators from the certificate's chain, height and round:

```text
unique precommits > floor(2n/3)
```

These are data contracts and tests only. There is **no P2P transport, mempool,
BFT state machine, validator set persistence or finality integration yet.**

## 3. Current integration boundary

Not yet connected:

- `NativeNode` block header does not carry `model_root` or `anchor_root`
- native state root still covers only the registry snapshot
- no P2P listener, peer discovery or block sync
- no proposer/prevote/precommit loop
- no validator key management
- no on-chain model timeline

The next engineering step is Phase 0 of the plan:

1. Full ledger state root over all consensus tables.
2. `model_root` in the block header.
3. Deterministic replay and app-hash comparison across three processes.
4. Transaction state machine.
5. P2P sync.
6. BFT.

Do not claim a running P2P network from these types.

## 4. Tests

`tests/test_anchors.py` covers:

- empty/non-empty model roots
- parent/duplicate validation
- inclusion proofs
- timeline JSON round-trip
- anchor root binding of ledger, model and validator set
- anchor bundle verification
- app hash separation
- block transaction root and header hash determinism
- 2/3 commit certificate threshold

Run:

```bash
python -m pytest -q tests/test_anchors.py
```

## 5. Bitcoin decoupling

The proposed rule is that Bitcoin is **optional evidence**, never a block
validity condition:

```text
block valid = validator finality + app_hash + tx rules
BTC/OTS      = optional external timestamp
```

This allows later reduction or removal of Bitcoin anchoring without a consensus
hard fork. Historical OTS proofs remain valid for their original bytes.

The model timeline and BFT finality remain after Bitcoin is removed; external
time attestation and credible neutrality do not.
