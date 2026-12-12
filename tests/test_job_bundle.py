from __future__ import annotations

import pytest

from yuki.crypto.hybrid import HybridKeyPair
from yuki.job_bundle import (
    BundleSignatureError, bundle_digest, sign_bundle, verify_bundle)


def _bundle():
    return {"bundle_id": "b1", "jobs": [{"job_id": "j1",
                                        "slice_sha256": "11" * 32}]}


def test_signed_bundle_round_trips_and_binds_digest():
    key = HybridKeyPair.generate()
    envelope = sign_bundle(_bundle(), key)
    restored = verify_bundle(
        envelope, expected_signer_hex=key.public_key.to_bytes().hex())
    assert restored == _bundle()
    assert bundle_digest(restored) == bundle_digest(_bundle())


def test_tampered_bundle_is_rejected():
    key = HybridKeyPair.generate()
    envelope = sign_bundle(_bundle(), key)
    envelope["bundle"]["jobs"][0]["job_id"] = "j2"
    with pytest.raises(BundleSignatureError):
        verify_bundle(envelope, expected_signer_hex=key.public_key.to_bytes().hex())


def test_wrong_pinned_signer_is_rejected():
    signer = HybridKeyPair.generate()
    other = HybridKeyPair.generate()
    envelope = sign_bundle(_bundle(), signer)
    with pytest.raises(BundleSignatureError, match="pinned"):
        verify_bundle(envelope, expected_signer_hex=other.public_key.to_bytes().hex())


def test_malformed_envelope_is_rejected():
    key = HybridKeyPair.generate()
    with pytest.raises(BundleSignatureError):
        verify_bundle({}, expected_signer_hex=key.public_key.to_bytes().hex())
