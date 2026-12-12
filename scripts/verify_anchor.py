#!/usr/bin/env python3
"""Offline OpenTimestamps detached-proof inspector for Yuki release anchors."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def inspect(file_path: Path, proof_path: Path) -> dict:
    try:
        from opentimestamps.core.notary import (
            BitcoinBlockHeaderAttestation, PendingAttestation, UnknownAttestation)
        from opentimestamps.core.serialize import BytesDeserializationContext
        from opentimestamps.core.timestamp import DetachedTimestampFile
    except ImportError as exc:
        raise SystemExit("opentimestamps Python library is required") from exc
    file_digest = hashlib.sha256(file_path.read_bytes()).digest()
    proof_bytes = proof_path.read_bytes()
    detached = DetachedTimestampFile.deserialize(
        BytesDeserializationContext(proof_bytes))
    if detached.file_digest != file_digest:
        raise SystemExit(
            "proof file digest does not match the file SHA256")
    attestations = list(detached.timestamp.all_attestations())
    bitcoin = [
        int(attestation.height)
        for _msg, attestation in attestations
        if isinstance(attestation, BitcoinBlockHeaderAttestation)
    ]
    heights = sorted(set(bitcoin))
    pending = sum(
        1 for _msg, attestation in attestations
        if isinstance(attestation, PendingAttestation))
    unknown = sum(
        1 for _msg, attestation in attestations
        if isinstance(attestation, UnknownAttestation))
    return {
        "file": str(file_path),
        "file_sha256": file_digest.hex(),
        "proof": str(proof_path),
        "proof_sha256": hashlib.sha256(proof_bytes).hexdigest(),
        "bitcoin_heights": heights,
        "bitcoin_attestations": len(bitcoin),
        "pending_attestations": pending,
        "unknown_attestations": unknown,
        "digest_matches": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True)
    parser.add_argument("--proof", required=True)
    parser.add_argument("--expect-height", type=int, default=None)
    args = parser.parse_args()
    result = inspect(Path(args.file), Path(args.proof))
    if args.expect_height is not None:
        if args.expect_height not in result["bitcoin_heights"]:
            print(json.dumps(result, indent=2))
            return 1
        result["expected_height"] = args.expect_height
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
