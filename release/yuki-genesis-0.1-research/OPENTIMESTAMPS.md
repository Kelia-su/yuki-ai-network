# OpenTimestamps proof

`release.sha256.ots` timestamps `release.sha256`, which in turn binds the model,
manifest, model card, license and checksums.

## Current status

- Timestamped file: `release.sha256`
- SHA-256 of the timestamped file:
  `0e31e66d9d172eff9756e59147fa066ccbfc2d5f112b1a8301a3cd07d2796a01`
- Proof: `release.sha256.ots` (4,935 bytes)
- Calendars that accepted the submission:
  - `https://a.pool.opentimestamps.org`
  - `https://b.pool.opentimestamps.org`
  - `https://alice.btc.calendar.opentimestamps.org`
  - `https://bob.btc.calendar.opentimestamps.org`
- Status: **confirmed Bitcoin attestation**
- Bitcoin block: **979,401**
- Block hash: `00000000000000000000056d9618221c74a13a4a50ab4fbe428204e6697b40ac`
- Confirmations observed on 2026-12-09: **37** (tip 979,437)

The calendars aggregated the digest into Bitcoin block 979,401. The upgraded
proof contains four `BitcoinBlockHeaderAttestation(979401)` entries, one for each
calendar path.

## How many Bitcoin confirmations?

OpenTimestamps does not require a fixed number of confirmations to produce a
Bitcoin block attestation. The proof becomes upgradable as soon as the
calendar's aggregation transaction is included in a Bitcoin block. The
attestation records the block height/hash, not "N confirmations".

- **1 confirmation** — the digest is included in a block; enough to upgrade the
  proof, but a reorg is still possible.
- **4 confirmations** — practically strong for a timestamp, but not absolute
  finality.
- **6 confirmations** — the conventional Bitcoin confidence threshold.

Yuki's own `CONFIRMATIONS = 4` is a separate internal settlement rule and has
nothing to do with Bitcoin confirmations.

The proof now records a block inclusion, not a fixed confirmation count. It had
37 confirmations when this document was updated.

## Verification

The proof has been upgraded to a Bitcoin block attestation. Verify with a
Bitcoin-aware OpenTimestamps client on Linux/macOS:

```bash
pip install opentimestamps-client
ots info release.sha256.ots
ots verify release.sha256.ots
```

Expected evidence:

```text
BitcoinBlockHeaderAttestation(979401)
block hash 00000000000000000000056d9618221c74a13a4a50ab4fbe428204e6697b40ac
```

On Windows the upstream `ots` CLI currently fails while importing
`python-bitcoinlib` because it looks for an OpenSSL DLL. The proof is portable;
the upgrade was performed with the OpenTimestamps Python library and checked
against the Bitcoin block hash above.

## What this proves

It proves that the exact bytes of `release.sha256` existed no later than Bitcoin
block 979,401.

It does **not** prove:

- that the model is good, correct, safe or useful
- that training data was licensed
- that the model was trained as described
- that the publisher is the original author

Those require separate evidence, audits and legal review.

## What this is not

No Bitcoin transaction was broadcast by this project. No wallet, token, chain,
smart contract or payment logic is involved. OpenTimestamps calendars aggregate
hashes and pay the Bitcoin transaction fee; the project only submitted a hash.

## Verification command

```bash
python scripts/verify_model_release.py release/yuki-genesis-0.1-research
```

That verifier checks the release hashes and checkpoint. The OpenTimestamps proof
is separate and is already confirmed in Bitcoin block 979,401.
