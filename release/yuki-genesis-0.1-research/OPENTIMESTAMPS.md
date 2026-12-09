# OpenTimestamps proof

`release.sha256.ots` timestamps `release.sha256`, which in turn binds the model,
manifest, model card, license and checksums.

## Current status

- Timestamped file: `release.sha256`
- SHA-256 of the timestamped file:
  `0e31e66d9d172eff9756e59147fa066ccbfc2d5f112b1a8301a3cd07d2796a01`
- Proof: `release.sha256.ots` (997 bytes)
- Calendars that accepted the submission:
  - `https://a.pool.opentimestamps.org`
  - `https://b.pool.opentimestamps.org`
  - `https://alice.btc.calendar.opentimestamps.org`
  - `https://bob.btc.calendar.opentimestamps.org`
- Status: **pending Bitcoin attestation**

The calendars accepted the digest immediately. Bitcoin attestations are added
only after a calendar aggregates submissions into a Bitcoin transaction and that
transaction receives a confirmation. This can take hours to a day or more.

A pending proof already records that the calendars received the digest. It does
not yet prove a Bitcoin block time. Do not claim a confirmed Bitcoin timestamp
until the proof is upgraded and verified.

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

The current proof has no block attestation yet: the calendars report
`Pending confirmation in Bitcoin blockchain`.

## Upgrade later

Use a Linux or macOS environment with the OpenTimestamps client:

```bash
pip install opentimestamps-client
ots upgrade release.sha256.ots
ots info release.sha256.ots
ots verify release.sha256.ots
```

After upgrade, the proof should contain a `BitcoinBlockHeaderAttestation` with a
block height instead of only pending calendar attestations.

On Windows the upstream `ots` CLI currently fails while importing
`python-bitcoinlib` because it looks for an OpenSSL DLL. The proof file is still
portable; upgrade it on Linux/macOS or with a small Python OTS upgrade script.

## What this proves

It proves that the exact bytes of `release.sha256` existed no later than the
Bitcoin block that aggregated the digest, provided the proof is upgraded and
verified.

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

That verifier checks the release hashes and checkpoint. OTS verification is a
separate step because the proof is pending until upgraded.
