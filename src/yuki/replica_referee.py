"""Signed CPU-referee attestations for replica slots."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from . import SIGNATURE_SUITE, canonical
from .crypto.hybrid import HybridKeyPair, HybridPublicKey, HybridSignature

#: Version 2 binds the consensus chain id and the account network into the
#: signed body.  Version 1 bodies carried neither, so an attestation produced
#: for one chain/network could be replayed on another; those bodies are rejected
#: outright rather than accepted with an unverifiable default.
DOMAIN = "yuki-replica-referee/v2"


def _hex64(value: object, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{label} must be 64 lowercase hex")
    if any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{label} must be lowercase hex")
    return value


def _chain_id(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("chain_id must be a non-negative integer")
    return value


def _network(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("network must be a non-empty string")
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
    chain_id: int
    network: str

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
        _chain_id(self.chain_id)
        _network(self.network)

    def body(self) -> dict:
        return {
            "domain": DOMAIN,
            "chain_id": self.chain_id,
            "network": self.network,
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
        for required in ("chain_id", "network"):
            if required not in body:
                raise ValueError(f"referee attestation is missing {required}")
        return cls(
            coordinate_digest=str(body["coordinate_digest"]),
            slot=body["slot"],
            evidence_digest=str(body["evidence_digest"]),
            checkpoint_sha256=str(body["checkpoint_sha256"]),
            result_digest=str(body["result_digest"]),
            passed=body["passed"],
            replay_digest=str(body["replay_digest"]),
            referee=bytes.fromhex(str(body["referee"])),
            chain_id=body["chain_id"],
            network=body["network"],
        )


def verify_attestation(
    attestation: RefereeAttestation,
    signature: bytes,
    public_key: HybridPublicKey,
    *,
    chain_id: int,
    network: str,
    suite: str,
) -> None:
    # The caller checks the active registry key; rotation invalidates a direct
    # address commitment comparison against the new key.
    if not isinstance(attestation, RefereeAttestation):
        raise ValueError("attestation must be a RefereeAttestation")
    expected_chain_id = _chain_id(chain_id)
    if attestation.chain_id != expected_chain_id:
        raise ValueError(
            "referee attestation chain_id does not match the expected chain: "
            f"{attestation.chain_id} != {expected_chain_id}")
    expected_network = _network(network)
    if attestation.network != expected_network:
        raise ValueError(
            "referee attestation network does not match the expected network: "
            f"{attestation.network!r} != {expected_network!r}")
    if suite != SIGNATURE_SUITE:
        raise ValueError(f"unsupported signature suite: {suite!r}")
    canonical.verify(
        public_key,
        attestation.signing_message(),
        HybridSignature.from_bytes(signature),
        ctx=canonical.MLDSA_CTX_REFEREE,
    )
