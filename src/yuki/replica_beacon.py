"""Signed external randomness beacon for replica spot checks."""

from __future__ import annotations

from dataclasses import dataclass

from . import CHAIN_ID, canonical
from .crypto.hybrid import HybridKeyPair, HybridPublicKey, HybridSignature

DOMAIN = "yuki-spot-beacon/v1"


@dataclass(frozen=True)
class SpotBeacon:
    height: int
    value: bytes
    chain_id: int = CHAIN_ID
    network: str = "yuki-testnet"

    def __post_init__(self) -> None:
        if type(self.height) is not int or self.height < 0:
            raise ValueError("beacon height must be non-negative")
        if not isinstance(self.value, bytes) or len(self.value) != 32:
            raise ValueError("beacon value must be 32 bytes")
        if type(self.chain_id) is not int or self.chain_id < 0:
            raise ValueError("beacon chain_id must be non-negative")
        if not isinstance(self.network, str) or not self.network:
            raise ValueError("beacon network is required")

    def body(self) -> dict:
        return {"domain": DOMAIN, "height": self.height,
                "value": self.value.hex(), "chain_id": self.chain_id,
                "network": self.network}

    def signing_message(self) -> bytes:
        return canonical.canonical_json(self.body())

    def sign(self, key_pair: HybridKeyPair) -> bytes:
        return key_pair.sign(
            self.signing_message(), ctx=canonical.MLDSA_CTX_BEACON
        ).to_bytes()

    @classmethod
    def from_body(cls, body: dict) -> "SpotBeacon":
        if not isinstance(body, dict) or body.get("domain") != DOMAIN:
            raise ValueError("wrong beacon domain")
        return cls(
            height=body["height"], value=bytes.fromhex(str(body["value"])),
            chain_id=body.get("chain_id", CHAIN_ID),
            network=str(body.get("network", "yuki-testnet")))


def verify_beacon(beacon: SpotBeacon, signature: bytes,
                  public_key: HybridPublicKey) -> None:
    canonical.verify(
        public_key,
        beacon.signing_message(),
        HybridSignature.from_bytes(signature),
        ctx=canonical.MLDSA_CTX_BEACON,
    )
