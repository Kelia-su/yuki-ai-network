# OTS anchor verification

`scripts/verify_anchor.py` inspects an OpenTimestamps proof offline:

```bash
python scripts/verify_anchor.py \
  --file release/yuki-genesis-0.1-research/release.sha256 \
  --proof release/yuki-genesis-0.1-research/release.sha256.ots \
  --expect-height 979401
```

It verifies that the proof root digest equals the file SHA256 and lists
`BitcoinBlockHeaderAttestation` heights. It does not validate the Bitcoin header
against a trusted chain tip, so a positive result is not by itself Bitcoin
consensus proof.

## Current finding

The proof file in the tree is **not a standard serialized OTS proof**. Its bytes
begin with a custom `OpenTimestamps\0\0Proof\0` marker; the installed
`opentimestamps` parser reports one `UnknownAttestation` and zero
`BitcoinBlockHeaderAttestation` entries. The digest matches, but the claimed
Bitcoin block 979401 attestation is not present in this file.

Therefore `--expect-height 979401` fails against this tree. Do not cite the
repository's `release.sha256.ots` as upgraded Bitcoin evidence until a genuine
`ots` proof with `BitcoinBlockHeaderAttestation(979401)` is committed and the
expected height check passes.

`OPENTIMESTAMPS.md` currently claims a confirmed Bitcoin attestation; that claim
is contradicted by the proof bytes in this tree and should be corrected or the
proof replaced.

## Creating a pending proof

`scripts/ots_stamp.py` hashes a release file, submits the SHA256 to public OTS
calendars, merges the returned commitments, and writes `<file>.ots`. The result
is a **pending** proof; it is not a Bitcoin attestation and must not be cited as
one until a Bitcoin block header attestation exists.

```bash
python scripts/ots_stamp.py --file release/yuki-genesis-0.1-research/release.sha256
```

A daily cron/systemd timer can run the same command and then
`scripts/verify_anchor.py` to detect a missing or mismatched proof. Calendar
submission is network-dependent; failures are reported per calendar.
