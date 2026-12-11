"""Pure canonical commitments shared by the NativeNode block format."""
from __future__ import annotations

import hashlib
from typing import Iterable

from . import canonical

DOMAIN_NATIVE_STATE = b"YUKI/native/v2/state"
DOMAIN_NATIVE_TXSET = b"YUKI/native/v2/tx-set"
DOMAIN_NATIVE_ASSIGNMENT = b"YUKI/native/v2/assignment"


def sha256_tagged(domain: bytes, payload: bytes) -> str:
    return hashlib.sha256(canonical.tagged(domain, payload)).hexdigest()


def state_root(registry_json: str) -> str:
    return sha256_tagged(DOMAIN_NATIVE_STATE, registry_json.encode("utf-8"))


def tx_root(txids: Iterable[str]) -> str:
    return sha256_tagged(DOMAIN_NATIVE_TXSET, canonical.canonical_json(list(txids)))


def assignment_key(*, kind: str, round_no: int, shard: int,
                   step_start: int, step_end: int, base_digest: bytes) -> str:
    payload = canonical.canonical_json({
        "domain": "yuki-native-assignment/v2",
        "kind": kind,
        "round": round_no,
        "shard": shard,
        "step_start": step_start,
        "step_end": step_end,
        "base_digest": base_digest.hex(),
    })
    return sha256_tagged(DOMAIN_NATIVE_ASSIGNMENT, payload)
