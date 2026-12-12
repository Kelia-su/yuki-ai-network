# OTS anchor verification

`scripts/verify_anchor.py` inspects a detached OpenTimestamps proof offline:

```bash
python scripts/verify_anchor.py \
  --file release/yuki-genesis-0.1-research/release.sha256 \
  --proof release/yuki-genesis-0.1-research/release.sha256.ots \
  --expect-height 979401
```

It verifies the detached proof file digest equals the file SHA256 and lists
`BitcoinBlockHeaderAttestation` heights. It does not validate the Bitcoin header
against a trusted chain tip by itself, so a positive result is not a full
Bitcoin SPV check; it proves the proof binds the file digest and names the
attested block height(s).

## Current release proof

The in-tree `release.sha256.ots` is a **detached** OpenTimestamps proof. Parsing
it with `DetachedTimestampFile.deserialize` gives the same file digest as
`release.sha256` and four `BitcoinBlockHeaderAttestation(979401)` entries plus
pending attestations. A previous version of this tool parsed it as a bare
`Timestamp`, which was the wrong API and produced a false "unknown attestation"
finding.

## Creating a pending proof

`scripts/ots_stamp.py` hashes a release file, submits the SHA256 to public OTS
calendars, merges the returned commitments, and writes `<file>.ots`. A pending
proof is not a Bitcoin attestation until it is upgraded and verified.

```bash
python scripts/ots_stamp.py --file release/yuki-genesis-0.1-research/release.sha256
```

A daily cron/systemd timer can run stamping and verification. Calendar
submission is network-dependent; failures are reported per calendar.
