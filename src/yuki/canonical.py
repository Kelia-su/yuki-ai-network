"""Canonical byte encodings.

Everything that is signed or hashed in this prototype goes through this module.
The rules exist because "canonical" is the whole security argument in
whitepaper Section 20.6: if two honest implementations can encode the same
transaction differently, one of them is signing bytes the other will reject,
and if the decoder is permissive, signatures can be replayed under a different
interpretation of the same bytes.

Rules
-----
* Fixed-width big-endian integers with explicit range checks — no varints.
* Length-prefixed byte strings — no concatenation ambiguity.
* No floats, ever (``canonical_json`` refuses ``float``).
* ``canonical_json`` sorts object keys and uses compact separators.
* Domain tags are length-prefixed so ``b"YUKI/a" + b"b"`` and
  ``b"YUKI/ab"`` can never collide.
* Decoders re-encode and compare: any non-canonical input is rejected rather
  than normalised.
"""

from __future__ import annotations

import json
import math
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable

# --- domain separation tags -------------------------------------------------
# Each tag names exactly one use of a signature or hash.  Cross-domain reuse is
# rejected by construction because the tag is part of the signed bytes.

DOMAIN_TX_AUTH = b"YUKI/v0.7/tx-auth"
DOMAIN_ACCOUNT_POP = b"YUKI/v0.7/account-pop"
DOMAIN_ADDRESS = b"YUKI/v0.7/address-commitment"
DOMAIN_ROTATION = b"YUKI/v0.7/account-rotate"
DOMAIN_SETTLEMENT_MANIFEST = b"YUKI/v0.7/settlement-manifest"
DOMAIN_SETTLEMENT_LEAF = b"YUKI/v0.7/settlement-leaf"
DOMAIN_BACKUP_AAD = b"YUKI/v0.7/wallet-backup-aad"
DOMAIN_MERKLE_LEAF = b"YUKI/v0.7/merkle-leaf"
DOMAIN_MERKLE_NODE = b"YUKI/v0.7/merkle-node"

#: ML-DSA context string for transaction authorization (FIPS 204 ``ctx``).
#: Must be <= 255 bytes.
MLDSA_CTX_TX = b"YUKI/v0.7/tx-auth"
MLDSA_CTX_POP = b"YUKI/v0.7/account-pop"
MLDSA_CTX_ROTATION = b"YUKI/v0.7/account-rotate"
MLDSA_CTX_REPLICA = b"YUKI/v0.7/replica-reveal"
MLDSA_CTX_ASSIGNMENT = b"YUKI/v0.7/replica-assignment"
MLDSA_CTX_REFEREE = b"YUKI/v0.7/replica-referee"
MLDSA_CTX_BEACON = b"YUKI/v0.7/spot-beacon"
MLDSA_CTX_OPERATOR = b"YUKI/v0.7/replica-operator-enroll"


class CanonicalError(ValueError):
    """Raised when bytes are malformed or not canonically encoded."""


# --- primitive writers ------------------------------------------------------


def u8(value: int) -> bytes:
    if not 0 <= value <= 0xFF:
        raise CanonicalError(f"u8 out of range: {value}")
    return bytes([value])


def u16(value: int) -> bytes:
    if not 0 <= value <= 0xFFFF:
        raise CanonicalError(f"u16 out of range: {value}")
    return value.to_bytes(2, "big")


def u32(value: int) -> bytes:
    if not 0 <= value <= 0xFFFFFFFF:
        raise CanonicalError(f"u32 out of range: {value}")
    return value.to_bytes(4, "big")


def u64(value: int) -> bytes:
    if not 0 <= value <= 0xFFFFFFFFFFFFFFFF:
        raise CanonicalError(f"u64 out of range: {value}")
    return value.to_bytes(8, "big")


def fixed(value: bytes, length: int, *, field: str = "field") -> bytes:
    if not isinstance(value, (bytes, bytearray)):
        raise CanonicalError(f"{field} must be bytes, got {type(value).__name__}")
    raw = bytes(value)
    if len(raw) != length:
        raise CanonicalError(f"{field} must be {length} bytes, got {len(raw)}")
    return raw


def blob(value: bytes) -> bytes:
    """Length-prefixed variable-length byte string (u32 length)."""
    if not isinstance(value, (bytes, bytearray)):
        raise CanonicalError(f"blob must be bytes, got {type(value).__name__}")
    raw = bytes(value)
    return u32(len(raw)) + raw


def tagged(domain: bytes, payload: bytes) -> bytes:
    """Domain-separated message: ``len(domain) || domain || payload``."""
    if not domain:
        raise CanonicalError("domain tag must not be empty")
    return u16(len(domain)) + bytes(domain) + bytes(payload)


def decimal_text(value: float | int | Decimal) -> str:
    """Explicit decimal text for a finite numeric value.

    Canonical JSON still rejects ``float`` objects.  Callers that need to carry
    a float-valued setting (for example a learning rate) in a signed or hashed
    payload must convert it to a string first.  ``repr`` gives Python's shortest
    round-tripping float form; ``Decimal`` then removes exponent notation so the
    result is an explicit decimal such as ``"0.0003"`` rather than ``"3e-04"``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise CanonicalError(
            f"decimal text requires an int, float or Decimal, got {type(value).__name__}"
        )
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalError(f"decimal text requires a finite value, got {value!r}")
        text = repr(value)
    else:
        if not value.is_finite():
            raise CanonicalError(f"decimal text requires a finite value, got {value!r}")
        text = str(value)
    try:
        parsed = Decimal(text)
    except InvalidOperation as exc:  # pragma: no cover - guarded by finite check
        raise CanonicalError(f"not a decimal value: {value!r}") from exc
    return format(parsed, "f")


def canonical_json(value: Any) -> bytes:
    """Deterministic JSON: sorted keys, compact separators, no floats."""
    _reject_floats(value)
    try:
        text = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise CanonicalError(f"value is not canonically serialisable: {exc}") from exc
    return text.encode("utf-8")


def _reject_floats(value: Any, path: str = "$") -> None:
    if isinstance(value, float):
        raise CanonicalError(f"floats are not allowed in canonical JSON (at {path})")
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise CanonicalError(f"object keys must be strings (at {path})")
            _reject_floats(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_floats(item, f"{path}[{index}]")


# --- reader -----------------------------------------------------------------


class Reader:
    """Strict cursor over canonical bytes.

    ``finish()`` must be called: trailing bytes are an error, which prevents
    "sign the prefix, ignore the suffix" ambiguity.
    """

    __slots__ = ("_data", "_pos")

    def __init__(self, data: bytes):
        if not isinstance(data, (bytes, bytearray)):
            raise CanonicalError("decoder input must be bytes")
        self._data = bytes(data)
        self._pos = 0

    @property
    def remaining(self) -> int:
        return len(self._data) - self._pos

    def take(self, length: int, *, field: str = "bytes") -> bytes:
        if length < 0:
            raise CanonicalError(f"negative length for {field}")
        if self._pos + length > len(self._data):
            raise CanonicalError(
                f"truncated {field}: need {length} bytes, have {self.remaining}"
            )
        chunk = self._data[self._pos : self._pos + length]
        self._pos += length
        return chunk

    def u16(self, *, field: str = "u16") -> int:
        return int.from_bytes(self.take(2, field=field), "big")

    def u32(self, *, field: str = "u32") -> int:
        return int.from_bytes(self.take(4, field=field), "big")

    def u64(self, *, field: str = "u64") -> int:
        return int.from_bytes(self.take(8, field=field), "big")

    def u8(self, *, field: str = "u8") -> int:
        return self.take(1, field=field)[0]

    def fixed(self, length: int, *, field: str = "field") -> bytes:
        return self.take(length, field=field)

    def blob(self, *, field: str = "blob") -> bytes:
        return self.take(self.u32(field=f"{field}.length"), field=field)

    def finish(self) -> None:
        if self.remaining:
            raise CanonicalError(f"{self.remaining} trailing byte(s) after payload")

    def reencoded(self) -> bytes:
        """Bytes consumed so far (used for canonical round-trip checks)."""
        return self._data[: self._pos]


def ensure_canonical(original: bytes, reencoded: bytes) -> None:
    if original != reencoded:
        raise CanonicalError("input is not canonically encoded (round-trip mismatch)")


def join_parts(parts: Iterable[bytes]) -> bytes:
    return b"".join(parts)


def verify(public_key, message: bytes, signature, *, ctx: bytes) -> bool:
    """Verify a hybrid signature over canonical message bytes."""
    from .crypto.hybrid import verify as hybrid_verify

    return hybrid_verify(public_key, message, signature, ctx=ctx)
