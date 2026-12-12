from __future__ import annotations

import pytest

from yuki.crypto.hybrid import HybridKeyPair
from yuki.job_bundle import (
    BundleSignatureError, bundle_digest, sign_bundle, verify_bundle)

CHAIN_A = 7
CHAIN_B = 8
NETWORK_A = "yuki-testnet"
NETWORK_B = "other-testnet"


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


# --- chain / network binding ------------------------------------------------


def test_chain_and_network_are_inside_the_signed_bundle():
    key = HybridKeyPair.generate()
    envelope = sign_bundle(_bundle(), key, chain_id=CHAIN_A, network=NETWORK_A)
    assert envelope["bundle"]["chain_id"] == CHAIN_A
    assert envelope["bundle"]["network"] == NETWORK_A
    # The binding is signed: the digest differs from the unbound descriptor.
    assert bundle_digest(envelope["bundle"]) != bundle_digest(_bundle())
    restored = verify_bundle(
        envelope, expected_signer_hex=key.public_key.to_bytes().hex(),
        expected_chain_id=CHAIN_A, expected_network=NETWORK_A)
    assert restored["chain_id"] == CHAIN_A
    assert restored["network"] == NETWORK_A


def test_expected_chain_and_network_are_enforced():
    key = HybridKeyPair.generate()
    signer = key.public_key.to_bytes().hex()
    envelope = sign_bundle(_bundle(), key, chain_id=CHAIN_A, network=NETWORK_A)
    with pytest.raises(BundleSignatureError, match="chain"):
        verify_bundle(envelope, expected_signer_hex=signer,
                      expected_chain_id=CHAIN_B)
    with pytest.raises(BundleSignatureError, match="network"):
        verify_bundle(envelope, expected_signer_hex=signer,
                      expected_network=NETWORK_B)
    # An unbound envelope cannot satisfy an expected binding.
    unbound = sign_bundle(_bundle(), key)
    with pytest.raises(BundleSignatureError, match="chain_id"):
        verify_bundle(unbound, expected_signer_hex=signer,
                      expected_chain_id=CHAIN_A)
    with pytest.raises(BundleSignatureError, match="network"):
        verify_bundle(unbound, expected_signer_hex=signer,
                      expected_network=NETWORK_A)
    # Omitting the expected binding does not reject a bound envelope.
    verify_bundle(envelope, expected_signer_hex=signer)


def test_tampered_chain_binding_breaks_the_signature():
    key = HybridKeyPair.generate()
    envelope = sign_bundle(_bundle(), key, chain_id=CHAIN_A, network=NETWORK_A)
    envelope["bundle"]["chain_id"] = CHAIN_B
    with pytest.raises(BundleSignatureError, match="signature"):
        verify_bundle(envelope, expected_signer_hex=key.public_key.to_bytes().hex())


def test_bundle_fields_may_supply_the_binding():
    key = HybridKeyPair.generate()
    bundle = dict(_bundle(), chain_id=CHAIN_A, network=NETWORK_A)
    envelope = sign_bundle(bundle, key)
    assert envelope["bundle"]["chain_id"] == CHAIN_A
    verify_bundle(envelope, expected_signer_hex=key.public_key.to_bytes().hex(),
                  expected_chain_id=CHAIN_A, expected_network=NETWORK_A)


def test_conflicting_binding_argument_is_rejected():
    key = HybridKeyPair.generate()
    bundle = dict(_bundle(), chain_id=CHAIN_A)
    with pytest.raises(BundleSignatureError, match="chain_id"):
        sign_bundle(bundle, key, chain_id=CHAIN_B)
    with pytest.raises(BundleSignatureError):
        sign_bundle(_bundle(), key, chain_id=True)
    with pytest.raises(BundleSignatureError):
        sign_bundle(_bundle(), key, chain_id=-1)
    with pytest.raises(BundleSignatureError):
        sign_bundle(_bundle(), key, network="")
