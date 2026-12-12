"""Chain/network-bound signed referee attestations.

Version 2 of the attestation body carries the consensus ``chain_id`` and the
account ``network`` so an attestation produced for one chain/network cannot be
replayed on another.  Version 1 bodies had no such binding and are rejected.
"""
from __future__ import annotations

import hashlib

import pytest

from yuki import SIGNATURE_SUITE
from yuki.crypto.address import address_commitment
from yuki.crypto.hybrid import HybridKeyPair
from yuki.replica_referee import (
    DOMAIN, RefereeAttestation, verify_attestation)


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _attestation(key: HybridKeyPair, *, chain_id: int = 7,
                 network: str = "yuki-testnet",
                 passed: bool = True) -> RefereeAttestation:
    return RefereeAttestation(
        coordinate_digest=digest("coordinate"),
        slot=0,
        evidence_digest=digest("evidence"),
        checkpoint_sha256=digest("checkpoint"),
        result_digest=digest("result"),
        passed=passed,
        replay_digest=digest("replay"),
        referee=address_commitment(
            key.public_key, network=network, suite=SIGNATURE_SUITE),
        chain_id=chain_id,
        network=network,
    )


def test_body_binds_chain_and_network():
    key = HybridKeyPair.generate()
    attestation = _attestation(key)
    body = attestation.body()
    assert body["domain"] == DOMAIN == "yuki-replica-referee/v2"
    assert body["chain_id"] == 7
    assert body["network"] == "yuki-testnet"

    round_trip = RefereeAttestation.from_body(body)
    assert round_trip == attestation
    assert round_trip.attestation_id == attestation.attestation_id

    # The id covers both bindings, so changing either changes the id.
    assert _attestation(key, chain_id=8).attestation_id != attestation.attestation_id
    assert (_attestation(key, network="other-network").attestation_id
            != attestation.attestation_id)


def test_from_body_rejects_legacy_v1_and_missing_bindings():
    key = HybridKeyPair.generate()
    body = _attestation(key).body()

    legacy = dict(body, domain="yuki-replica-referee/v1")
    legacy.pop("chain_id")
    legacy.pop("network")
    with pytest.raises(ValueError, match="domain"):
        RefereeAttestation.from_body(legacy)

    missing_chain = dict(body)
    del missing_chain["chain_id"]
    with pytest.raises(ValueError, match="chain_id"):
        RefereeAttestation.from_body(missing_chain)

    missing_network = dict(body)
    del missing_network["network"]
    with pytest.raises(ValueError, match="network"):
        RefereeAttestation.from_body(missing_network)


@pytest.mark.parametrize("chain_id", [-1, True, "7", 7.0, None])
def test_invalid_chain_id_is_rejected(chain_id):
    key = HybridKeyPair.generate()
    with pytest.raises(ValueError, match="chain_id"):
        _attestation(key, chain_id=chain_id)


@pytest.mark.parametrize("network", ["", None, 7])
def test_invalid_network_is_rejected(network):
    key = HybridKeyPair.generate()
    with pytest.raises(ValueError, match="network"):
        _attestation(key, network=network)


def test_verify_attestation_checks_chain_network_and_suite():
    key = HybridKeyPair.generate()
    attestation = _attestation(key)
    signature = attestation.sign(key)

    verify_attestation(
        attestation, signature, key.public_key, chain_id=7,
        network="yuki-testnet", suite=SIGNATURE_SUITE)

    with pytest.raises(ValueError, match="chain_id"):
        verify_attestation(
            attestation, signature, key.public_key, chain_id=8,
            network="yuki-testnet", suite=SIGNATURE_SUITE)
    with pytest.raises(ValueError, match="network"):
        verify_attestation(
            attestation, signature, key.public_key, chain_id=7,
            network="other-network", suite=SIGNATURE_SUITE)
    with pytest.raises(ValueError, match="suite"):
        verify_attestation(
            attestation, signature, key.public_key, chain_id=7,
            network="yuki-testnet", suite="legacy-suite")


def test_verify_attestation_rejects_a_tampered_body():
    key = HybridKeyPair.generate()
    attestation = _attestation(key)
    signature = attestation.sign(key)
    tampered = RefereeAttestation(
        coordinate_digest=attestation.coordinate_digest, slot=attestation.slot,
        evidence_digest=attestation.evidence_digest,
        checkpoint_sha256=attestation.checkpoint_sha256,
        result_digest=attestation.result_digest, passed=False,
        replay_digest=attestation.replay_digest, referee=attestation.referee,
        chain_id=attestation.chain_id, network=attestation.network)
    with pytest.raises(ValueError):
        verify_attestation(
            tampered, signature, key.public_key, chain_id=7,
            network="yuki-testnet", suite=SIGNATURE_SUITE)
