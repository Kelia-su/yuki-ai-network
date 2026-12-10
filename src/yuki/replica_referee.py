"""Signed CPU-referee attestations for replica slots."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from . import canonical
from .crypto.address import address_commitment
from .crypto.hybrid import HybridKeyPair, HybridPublicKey, HybridSignature

DOMAIN = "yuki-replica-referee/v1"


def _hex64(value: object, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{label} must be 64 lowercase hex")
    if any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{label} must be lowercase hex")
    return value


@dataclass(frozen=True)
class RefereeAttestation:
    coordinate_digest: str
    slot: int
    evidence_digest: str
    checkpoint_sha256: str
    result_digest: str
    passed: bool
    replay_digest: str
    referee: bytes

    def __post_init__(self) -> None:
        for name in ("coordinate_digest", "evidence_digest", "checkpoint_sha256",
                     "result_digest", "replay_digest"):
            _hex64(getattr(self, name), name)
        if type(self.slot) is not int or not 0 <= self.slot < 8:
            raise ValueError("slot must be an integer in [0, 7]")
        if type(self.passed) is not bool:
            raise ValueError("passed must be boolean")
        if not isinstance(self.referee, bytes) or len(self.referee) != 32:
            raise ValueError("referee must be 32 bytes")

    def body(self) -> dict:
        return {
            "domain": DOMAIN,
            "coordinate_digest": self.coordinate_digest,
            "slot": self.slot,
            "evidence_digest": self.evidence_digest,
            "checkpoint_sha256": self.checkpoint_sha256,
            "result_digest": self.result_digest,
            "passed": self.passed,
            "replay_digest": self.replay_digest,
            "referee": self.referee.hex(),
        }

    def signing_message(self) -> bytes:
        return canonical.canonical_json(self.body())

    @property
    def attestation_id(self) -> str:
        return hashlib.sha256(self.signing_message()).hexdigest()

    def sign(self, key_pair: HybridKeyPair) -> bytes:
        return key_pair.sign(
            self.signing_message(), ctx=canonical.MLDSA_CTX_REFEREE
        ).to_bytes()

    @classmethod
    def from_body(cls, body: dict) -> "RefereeAttestation":
        if not isinstance(body, dict) or body.get("domain") != DOMAIN:
            raise ValueError("wrong referee attestation domain")
        return cls(
            coordinate_digest=str(body["coordinate_digest"]),
            slot=body["slot"],
            evidence_digest=str(body["evidence_digest"]),
            checkpoint_sha256=str(body["checkpoint_sha256"]),
            result_digest=str(body["result_digest"]),
            passed=body["passed"],
            replay_digest=str(body["replay_digest"]),
            referee=bytes.fromhex(str(body["referee"])),
        )


def verify_attestation(
    attestation: RefereeAttestation,
    signature: bytes,
    public_key: HybridPublicKey,
    *,
    network: str,
    suite: str,
) -> None:
    if attestation.referee != address_commitment(
        public_key, network=network, suite=suite
    ):
        raise ValueError("referee account does not match signing key")
    canonical.verify(
        public_key,
        attestation.signing_message(),
        HybridSignature.from_bytes(signature),
        ctx=canonical.MLDSA_CTX_REFEREE,
    )
