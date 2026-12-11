"""Signed external randomness beacon for replica spot checks."""

from __future__ import annotations

from dataclasses import dataclass

from . import canonical
from .crypto.hybrid import HybridKeyPair, HybridPublicKey, HybridSignature

DOMAIN = "yuki-spot-beacon/v1"


@dataclass(frozen=True)
class SpotBeacon:
    height: int
    value: bytes

    def __post_init__(self) -> None:
        if type(self.height) is not int or self.height < 0:
            raise ValueError("beacon height must be non-negative")
        if not isinstance(self.value, bytes) or len(self.value) != 32:
            raise ValueError("beacon value must be 32 bytes")

    def body(self) -> dict:
        return {"domain": DOMAIN, "height": self.height, "value": self.value.hex()}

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
        return cls(height=body["height"], value=bytes.fromhex(str(body["value"])))


def verify_beacon(beacon: SpotBeacon, signature: bytes,
                  public_key: HybridPublicKey) -> None:
    canonical.verify(
        public_key,
        beacon.signing_message(),
        HybridSignature.from_bytes(signature),
        ctx=canonical.MLDSA_CTX_BEACON,
    )
