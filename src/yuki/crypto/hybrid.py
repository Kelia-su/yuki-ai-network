"""Hybrid Ed25519 + ML-DSA-44 authorization (whitepaper Section 20.6).

Why both signatures?  Ed25519 is small and battle-tested but not post-quantum.
ML-DSA-44 (FIPS 204) is post-quantum but newer.  Requiring *both* means an
attacker has to break both to forge a transaction — at the cost of 2,484
signature bytes and 1,344 public-key bytes.

The rule that matters operationally: **AND, never OR**.  A missing, malformed
or invalid signature of either algorithm is a hard rejection.  "Fallback to
Ed25519 if ML-DSA fails" is exactly the downgrade the whitepaper forbids.

Both algorithms sign the same canonical message bytes; ML-DSA additionally
uses a FIPS 204 context string so a signature made for one purpose (say,
account registration) cannot be replayed as a transaction.
"""

from __future__ import annotations

import threading

from dataclasses import dataclass

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from dilithium_py.ml_dsa import ML_DSA_44

# The reference ML-DSA implementation keeps mutable state inside the module's
# polynomial helpers, so two threads deriving or signing at the same time corrupt
# each other: under eight threads this produced "malformed secret key" in roughly
# one call in five.  Every call into it is serialised.  Signing and verification
# take microseconds to a millisecond, so this costs throughput but not safety.
_ML_DSA_LOCK = threading.RLock()

from .. import canonical

# Sizes from FIPS 204 (ML-DSA-44) and RFC 8032 (Ed25519).
ED25519_PUBLIC_KEY_BYTES = 32
ED25519_SIGNATURE_BYTES = 64
ED25519_SEED_BYTES = 32
MLDSA44_PUBLIC_KEY_BYTES = 1312
MLDSA44_SIGNATURE_BYTES = 2420
MLDSA44_SECRET_KEY_BYTES = 2560
MLDSA44_SEED_BYTES = 32

#: Combined sizes the whitepaper quotes in Section 20.6: 1,344 and 2,484.
COMBINED_PUBLIC_KEY_BYTES = ED25519_PUBLIC_KEY_BYTES + MLDSA44_PUBLIC_KEY_BYTES
COMBINED_SIGNATURE_BYTES = ED25519_SIGNATURE_BYTES + MLDSA44_SIGNATURE_BYTES

SUITE_NAME = "ed25519+ml-dsa-44"


class HybridCryptoError(ValueError):
    """Malformed keys/signatures, or a signature that must be rejected."""


@dataclass(frozen=True)
class HybridPublicKey:
    ed25519: bytes
    ml_dsa: bytes

    def __post_init__(self) -> None:
        canonical.fixed(self.ed25519, ED25519_PUBLIC_KEY_BYTES, field="ed25519 public key")
        canonical.fixed(self.ml_dsa, MLDSA44_PUBLIC_KEY_BYTES, field="ml-dsa public key")
        # Ask the libraries to validate structure, not just length.
        try:
            Ed25519PublicKey.from_public_bytes(self.ed25519)
        except Exception as exc:  # noqa: BLE001 - normalise library errors
            raise HybridCryptoError(f"invalid Ed25519 public key: {exc}") from exc

    def to_bytes(self) -> bytes:
        return self.ed25519 + self.ml_dsa

    @classmethod
    def from_bytes(cls, raw: bytes) -> "HybridPublicKey":
        canonical.fixed(raw, COMBINED_PUBLIC_KEY_BYTES, field="combined public key")
        return cls(
            ed25519=raw[:ED25519_PUBLIC_KEY_BYTES],
            ml_dsa=raw[ED25519_PUBLIC_KEY_BYTES:],
        )

    def fingerprint(self) -> bytes:
        """SHA-256 over the suite name and both keys (stable identifier)."""
        import hashlib

        return hashlib.sha256(
            canonical.tagged(
                b"YUKI/v0.7/key-fingerprint",
                SUITE_NAME.encode() + b"\x00" + self.to_bytes(),
            )
        ).digest()


@dataclass(frozen=True)
class HybridSignature:
    ed25519: bytes
    ml_dsa: bytes

    def __post_init__(self) -> None:
        canonical.fixed(self.ed25519, ED25519_SIGNATURE_BYTES, field="ed25519 signature")
        canonical.fixed(self.ml_dsa, MLDSA44_SIGNATURE_BYTES, field="ml-dsa signature")

    def to_bytes(self) -> bytes:
        return self.ed25519 + self.ml_dsa

    @classmethod
    def from_bytes(cls, raw: bytes) -> "HybridSignature":
        canonical.fixed(raw, COMBINED_SIGNATURE_BYTES, field="combined signature")
        return cls(
            ed25519=raw[:ED25519_SIGNATURE_BYTES],
            ml_dsa=raw[ED25519_SIGNATURE_BYTES:],
        )


def _check_ctx(ctx: bytes) -> bytes:
    if not isinstance(ctx, (bytes, bytearray)):
        raise HybridCryptoError("ML-DSA context must be bytes")
    raw = bytes(ctx)
    if len(raw) > 255:
        raise HybridCryptoError("ML-DSA context must be at most 255 bytes")
    return raw


class HybridKeyPair:
    """An Ed25519 private key plus an ML-DSA-44 key pair.

    ``from_seeds`` is the wallet path: both secrets are derived from the master
    seed, so a backup of the seed restores both keys exactly.
    """

    __slots__ = ("_ed", "_ml_sk", "_public", "_seeds")

    def __init__(self, ed_private: Ed25519PrivateKey, ml_secret: bytes) -> None:
        canonical.fixed(ml_secret, MLDSA44_SECRET_KEY_BYTES, field="ml-dsa secret key")
        ed_public = ed_private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        with _ML_DSA_LOCK:
            ml_public = ML_DSA_44.pk_from_sk(ml_secret)
        self._ed = ed_private
        self._ml_sk = ml_secret
        self._public = HybridPublicKey(ed25519=ed_public, ml_dsa=ml_public)
        self._seeds = None

    # -- construction --------------------------------------------------------

    @classmethod
    def generate(cls) -> "HybridKeyPair":
        """Fresh keys from the operating system CSPRNG."""
        import os

        ed = Ed25519PrivateKey.from_private_bytes(os.urandom(ED25519_SEED_BYTES))
        with _ML_DSA_LOCK:
            ml_pk, ml_sk = ML_DSA_44.keygen()
        del ml_pk
        return cls(ed, ml_sk)

    @classmethod
    def from_seeds(cls, ed_seed: bytes, ml_seed: bytes) -> "HybridKeyPair":
        """Deterministically build both keys from 32-byte seeds.

        ML-DSA-44 key generation from a seed follows FIPS 204 ``ML-DSA.KeyGen``
        with the trailing 32-byte seed (``xi``).
        """
        canonical.fixed(ed_seed, ED25519_SEED_BYTES, field="ed25519 seed")
        canonical.fixed(ml_seed, MLDSA44_SEED_BYTES, field="ml-dsa seed")
        ed = Ed25519PrivateKey.from_private_bytes(ed_seed)
        with _ML_DSA_LOCK:
            _pk, ml_sk = ML_DSA_44._keygen_internal(ml_seed)
        pair = cls(ed, ml_sk)
        pair._seeds = (bytes(ed_seed), bytes(ml_seed))
        return pair

    # -- accessors -----------------------------------------------------------

    @property
    def public_key(self) -> HybridPublicKey:
        return self._public

    def export_seeds(self) -> tuple[bytes, bytes]:
        """Export the two seeds (wallet backup path only — never over a wire)."""
        if self._seeds is None:
            raise HybridCryptoError(
                "this key pair was generated randomly, not from seeds; "
                "use HybridKeyPair.generate() only for throwaway test keys"
            )
        return self._seeds

    # -- operations ----------------------------------------------------------

    def sign(self, message: bytes, *, ctx: bytes) -> HybridSignature:
        """Sign the same message with both algorithms.

        ``ctx`` is the FIPS 204 context string.  Callers pass a domain tag from
        :mod:`yuki.canonical`; nothing here invents a prehash variant.
        """
        raw_ctx = _check_ctx(ctx)
        if not isinstance(message, (bytes, bytearray)):
            raise HybridCryptoError("message must be bytes")
        ed_sig = self._ed.sign(bytes(message))
        with _ML_DSA_LOCK:
            ml_sig = ML_DSA_44.sign(self._ml_sk, bytes(message), ctx=raw_ctx)
        return HybridSignature(ed25519=ed_sig, ml_dsa=ml_sig)


def verify(
    public_key: HybridPublicKey,
    message: bytes,
    signature: HybridSignature,
    *,
    ctx: bytes,
    strict: bool = True,
) -> bool:
    """Verify **both** signatures over ``message``.

    Returns ``False`` when ``strict`` is false, otherwise raises
    :class:`HybridCryptoError` with a reason.  Both paths require both
    algorithms to pass: there is no partial credit and no fallback.
    """
    if not isinstance(public_key, HybridPublicKey):
        raise HybridCryptoError("public key must be a HybridPublicKey")
    if not isinstance(signature, HybridSignature):
        raise HybridCryptoError("signature must be a HybridSignature")
    raw_ctx = _check_ctx(ctx)
    if not isinstance(message, (bytes, bytearray)):
        raise HybridCryptoError("message must be bytes")
    msg = bytes(message)

    reason = None
    try:
        Ed25519PublicKey.from_public_bytes(public_key.ed25519).verify(
            signature.ed25519, msg
        )
    except InvalidSignature:
        reason = "Ed25519 signature is invalid"
    except Exception as exc:  # noqa: BLE001
        reason = f"Ed25519 verification failed: {exc}"

    if reason is None:
        try:
            with _ML_DSA_LOCK:
                ok = ML_DSA_44.verify(public_key.ml_dsa, msg, signature.ml_dsa, ctx=raw_ctx)
        except Exception as exc:  # noqa: BLE001
            reason = f"ML-DSA verification error: {exc}"
        else:
            if not ok:
                reason = "ML-DSA signature is invalid"

    if reason is not None:
        if strict:
            raise HybridCryptoError(reason)
        return False
    return True
