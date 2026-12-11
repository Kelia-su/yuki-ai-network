#!/usr/bin/env python3
"""Create a pending OpenTimestamps proof for a release file.

This submits the file SHA256 to public OTS calendars and merges the returned
commitments. A pending proof is not a Bitcoin attestation; upgrade it later with
an OTS client and verify the Bitcoin height.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

DEFAULT_CALENDARS = (
    "https://a.pool.opentimestamps.org",
    "https://b.pool.opentimestamps.org",
    "https://alice.btc.calendar.opentimestamps.org",
    "https://bob.btc.calendar.opentimestamps.org",
)


def _libs():
    from opentimestamps.core.serialize import BytesSerializationContext
    from opentimestamps.core.timestamp import Timestamp
    from opentimestamps.calendar import RemoteCalendar
    return Timestamp, RemoteCalendar, BytesSerializationContext


def build_pending(digest: bytes, calendars, *, timeout: float = 10.0,
                  calendar_factory=None):
    Timestamp, RemoteCalendar, _ = _libs()
    factory = calendar_factory or RemoteCalendar
    timestamp = Timestamp(digest)
    accepted = []
    for url in calendars:
        try:
            response = factory(url).submit(digest, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - report, do not hide
            print(f"calendar failed: {url}: {type(exc).__name__}: {exc}",
                  file=sys.stderr)
            continue
        timestamp.merge(response)
        accepted.append(url)
    if not accepted:
        raise RuntimeError("no calendar accepted the digest")
    return timestamp, accepted


def serialize(timestamp) -> bytes:
    _, _, BytesSerializationContext = _libs()
    ctx = BytesSerializationContext()
    timestamp.serialize(ctx)
    return ctx.getbytes()


def stamp_file(file_path: Path, calendars, *, timeout: float = 10.0) -> dict:
    digest = hashlib.sha256(file_path.read_bytes()).digest()
    timestamp, accepted = build_pending(digest, calendars, timeout=timeout)
    proof = file_path.with_suffix(file_path.suffix + ".ots")
    proof.write_bytes(serialize(timestamp))
    return {"file": str(file_path), "file_sha256": digest.hex(),
            "proof": str(proof), "accepted_calendars": accepted}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True)
    parser.add_argument("--calendars", default=",".join(DEFAULT_CALENDARS))
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()
    result = stamp_file(
        Path(args.file), [item for item in args.calendars.split(",") if item],
        timeout=args.timeout)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
