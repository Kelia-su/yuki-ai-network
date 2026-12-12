"""Hybrid signature context binding.

Ed25519 (RFC 8032) has no context parameter, while ML-DSA uses a FIPS 204
context string.  If Ed25519 signed the raw message only, a signature could be
replayed across contexts that share the message: the Ed25519 half would verify
and only the ML-DSA half would object.  These tests pin the cross-context
rejection and the exact domain-separated Ed25519 signing input.
"""
from __future__ import annotations

import pytest

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from yuki.crypto.hybrid import (
    ED25519_CTX_DOMAIN,
    HybridCryptoError,
    HybridKeyPair,
    HybridSignature,
    ed25519_signing_input,
    verify,
)

CTX_A = b"YUKI/test/context-a"
CTX_B = b"YUKI/test/context-b"


def test_valid_signature_round_trips_under_its_context():
    key = HybridKeyPair.generate()
    message = b"canonical message bytes"
    signature = key.sign(message, ctx=CTX_A)
    assert verify(key.public_key, message, signature, ctx=CTX_A) is True
    # The Ed25519 component verifies over the domain-separated signing input.
    Ed25519PublicKey.from_public_bytes(key.public_key.ed25519).verify(
        signature.ed25519, ed25519_signing_input(message, CTX_A))


def test_ed25519_component_binds_the_context():
    key = HybridKeyPair.generate()
    message = b"same message"
    signature = key.sign(message, ctx=CTX_A)
    ed_public = Ed25519PublicKey.from_public_bytes(key.public_key.ed25519)

    with pytest.raises(InvalidSignature):
        ed_public.verify(
            signature.ed25519, ed25519_signing_input(message, CTX_B))


def test_hybrid_verify_rejects_wrong_context():
    key = HybridKeyPair.generate()
    message = b"same message"
    signature = key.sign(message, ctx=CTX_A)
    assert verify(
        key.public_key, message, signature, ctx=CTX_B, strict=False) is False
    with pytest.raises(HybridCryptoError, match="Ed25519"):
        verify(key.public_key, message, signature, ctx=CTX_B)


def test_mixed_context_components_are_rejected_under_both_contexts():
    key = HybridKeyPair.generate()
    message = b"shared message"
    sig_a = key.sign(message, ctx=CTX_A)
    sig_b = key.sign(message, ctx=CTX_B)
    # Ed25519 half from A, ML-DSA half from B: no single context verifies both.
    mixed = HybridSignature(ed25519=sig_a.ed25519, ml_dsa=sig_b.ml_dsa)
    assert verify(
        key.public_key, message, mixed, ctx=CTX_A, strict=False) is False
    assert verify(
        key.public_key, message, mixed, ctx=CTX_B, strict=False) is False


def test_ed25519_signing_input_is_length_prefixed_and_unambiguous():
    message = b"payload"
    assert ed25519_signing_input(message, CTX_A) == (
        ED25519_CTX_DOMAIN + len(CTX_A).to_bytes(2, "big") + CTX_A + message)
    # Adjacent variable-length fields must not be concatenation-ambiguous.
    assert ed25519_signing_input(b"c", b"ab") != ed25519_signing_input(
        b"bc", b"a")
    assert ed25519_signing_input(b"", b"") == (
        ED25519_CTX_DOMAIN + b"\x00\x00")
