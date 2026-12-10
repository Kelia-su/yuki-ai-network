"""Hybrid Ed25519 + ML-DSA signing helpers for consensus messages."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from ..crypto.hybrid import (
    HybridKeyPair,
    HybridPublicKey,
    HybridSignature,
    verify,
)

PROPOSAL_CTX = b"YUKI/consensus/proposal/v1"
VOTE_CTX = b"YUKI/consensus/vote/v1"
TX_CTX = b"YUKI/consensus/transfer/v1"
ROUND_CTX = b"YUKI/consensus/round-change/v1"
PROPOSAL_ENVELOPE_CTX = b"YUKI/consensus/proposal-envelope/v1"
VALIDATOR_DOMAIN = b"YUKI/consensus/validator/v1"


class SigningError(ValueError):
    pass


def validator_id(public_key: HybridPublicKey) -> str:
    if not isinstance(public_key, HybridPublicKey):
        raise SigningError("public_key must be a HybridPublicKey")
    return hashlib.sha256(
        VALIDATOR_DOMAIN + b"|" + public_key.to_bytes()).hexdigest()


@dataclass(frozen=True)
class Validator:
    validator_id: str
    public_key: HybridPublicKey

    def __post_init__(self) -> None:
        if self.validator_id != validator_id(self.public_key):
            raise SigningError("validator_id does not match public key")

    def verify(self, message: bytes, signature_hex: str, *, ctx: bytes) -> bool:
        try:
            signature = HybridSignature.from_bytes(bytes.fromhex(signature_hex))
        except (ValueError, TypeError):
            return False
        try:
            verify(self.public_key, message, signature, ctx=ctx)
        except Exception:  # noqa: BLE001 - all crypto failures are rejection
            return False
        return True


def sign(key: HybridKeyPair, message: bytes, *, ctx: bytes) -> str:
    if not isinstance(key, HybridKeyPair):
        raise SigningError("key must be a HybridKeyPair")
    return key.sign(message, ctx=ctx).to_bytes().hex()


def verify_signature(public_key: HybridPublicKey, message: bytes,
                     signature_hex: str, *, ctx: bytes) -> bool:
    return Validator(validator_id(public_key), public_key).verify(
        message, signature_hex, ctx=ctx)


def validators_from_keys(keys: dict[str, HybridKeyPair]) -> dict[str, Validator]:
    result = {}
    for claimed_id, key in keys.items():
        public = key.public_key
        actual = validator_id(public)
        if claimed_id != actual:
            raise SigningError(
                f"validator key id mismatch: {claimed_id} != {actual}")
        result[actual] = Validator(actual, public)
    if not result:
        raise SigningError("validator key set must not be empty")
    return result
