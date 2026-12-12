"""Signed replica assignment envelopes.

The envelope is the authority for coordinate, account, step range, work units
and tensor layout. A group must eventually be created from this envelope rather
than caller-supplied weight fields.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from . import CHAIN_ID, SIGNATURE_SUITE, canonical
from .crypto.hybrid import HybridKeyPair, HybridPublicKey, HybridSignature

DOMAIN = "yuki-replica-assignment/v1"


def _digest(value: object, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{label} must be 64 hex")
    if any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{label} must be lowercase hex")
    return value


def _account(value: object) -> bytes:
    if not isinstance(value, bytes) or len(value) != 32:
        raise ValueError("account must be 32 bytes")
    return value


@dataclass(frozen=True)
class ReplicaAssignment:
    work_key: str
    coordinate_digest: str
    requester: bytes
    account: bytes
    steps: int
    work_units: int
    config_digest: str
    corpus_sha256: str
    baseline_digest: str
    layout_digest: str
    expires_height: int
    nonce: int
    chain_id: int = CHAIN_ID
    network: str = "yuki-testnet"
    requester_key_version: int = 1

    def __post_init__(self) -> None:
        _digest(self.work_key, "work_key")
        _digest(self.coordinate_digest, "coordinate_digest")
        _account(self.requester)
        _account(self.account)
        if type(self.steps) is not int or self.steps < 1:
            raise ValueError("steps must be positive")
        if type(self.work_units) is not int or self.work_units < 1:
            raise ValueError("work_units must be positive")
        for name in ("config_digest", "corpus_sha256", "baseline_digest", "layout_digest"):
            _digest(getattr(self, name), name)
        if type(self.expires_height) is not int or self.expires_height < 1:
            raise ValueError("expires_height must be positive")
        if type(self.nonce) is not int or self.nonce < 0:
            raise ValueError("nonce must be non-negative")
        if type(self.chain_id) is not int or self.chain_id < 0:
            raise ValueError("chain_id must be non-negative")
        if not isinstance(self.network, str) or not self.network:
            raise ValueError("network is required")
        if type(self.requester_key_version) is not int or self.requester_key_version < 0:
            raise ValueError("requester_key_version must be non-negative")

    def body(self) -> dict:
        return {
            "domain": DOMAIN,
            "work_key": self.work_key,
            "coordinate_digest": self.coordinate_digest,
            "requester": self.requester.hex(),
            "account": self.account.hex(),
            "steps": self.steps,
            "work_units": self.work_units,
            "config_digest": self.config_digest,
            "corpus_sha256": self.corpus_sha256,
            "baseline_digest": self.baseline_digest,
            "layout_digest": self.layout_digest,
            "expires_height": self.expires_height,
            "nonce": self.nonce,
            "chain_id": self.chain_id,
            "network": self.network,
            "requester_key_version": self.requester_key_version,
        }

    def signing_message(self) -> bytes:
        return canonical.canonical_json(self.body())

    @property
    def assignment_id(self) -> str:
        return hashlib.sha256(self.signing_message()).hexdigest()

    @property
    def work_fingerprint(self) -> str:
        return hashlib.sha256(canonical.canonical_json({
            "domain": "yuki-replica-work/v1",
            "config_digest": self.config_digest,
            "corpus_sha256": self.corpus_sha256,
            "baseline_digest": self.baseline_digest,
            "layout_digest": self.layout_digest,
            "steps": self.steps,
            "work_units": self.work_units,
        })).hexdigest()

    def sign(self, key_pair: HybridKeyPair) -> bytes:
        return key_pair.sign(
            self.signing_message(), ctx=canonical.MLDSA_CTX_ASSIGNMENT
        ).to_bytes()

    @classmethod
    def from_body(cls, body: dict) -> "ReplicaAssignment":
        if not isinstance(body, dict) or body.get("domain") != DOMAIN:
            raise ValueError("wrong assignment domain")
        return cls(
            work_key=str(body["work_key"]),
            coordinate_digest=str(body["coordinate_digest"]),
            requester=bytes.fromhex(str(body["requester"])),
            account=bytes.fromhex(str(body["account"])),
            steps=body["steps"],
            work_units=body["work_units"],
            config_digest=str(body["config_digest"]),
            corpus_sha256=str(body["corpus_sha256"]),
            baseline_digest=str(body["baseline_digest"]),
            layout_digest=str(body["layout_digest"]),
            expires_height=body["expires_height"],
            nonce=body["nonce"],
            chain_id=body.get("chain_id", CHAIN_ID),
            network=str(body.get("network", "yuki-testnet")),
            requester_key_version=body.get("requester_key_version", 1),
        )


def verify_assignment(
    assignment: ReplicaAssignment,
    signature: bytes,
    public_key: HybridPublicKey,
    *,
    chain_id: int,
    network: str,
    suite: str,
) -> None:
    # The caller must ensure public_key is the active registry key for the account;
    # after key rotation the account address is no longer the new key's commitment.
    if not isinstance(assignment, ReplicaAssignment):
        raise ValueError("assignment must be a ReplicaAssignment")
    if isinstance(chain_id, bool) or not isinstance(chain_id, int) or chain_id < 0:
        raise ValueError("expected chain_id must be a non-negative integer")
    if assignment.chain_id != chain_id:
        raise ValueError(
            "assignment chain_id does not match the expected chain: "
            f"{assignment.chain_id} != {chain_id}")
    if not isinstance(network, str) or not network:
        raise ValueError("expected network must be a non-empty string")
    if assignment.network != network:
        raise ValueError(
            "assignment network does not match the expected network: "
            f"{assignment.network!r} != {network!r}")
    if suite != SIGNATURE_SUITE:
        raise ValueError(f"unsupported signature suite: {suite!r}")
    canonical.verify(
        public_key,
        assignment.signing_message(),
        HybridSignature.from_bytes(signature),
        ctx=canonical.MLDSA_CTX_ASSIGNMENT,
    )
