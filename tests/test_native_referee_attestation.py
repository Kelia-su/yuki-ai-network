from __future__ import annotations

import hashlib

import pytest

from yuki import SIGNATURE_SUITE
from yuki.consensus.chain import Chain, ChainError, ChainParams
from yuki.consensus.native_bridge import (
    native_register_address, native_register_payload,
    native_replica_group_message, native_replica_group_payload)
from yuki.consensus.signing import TX_CTX
from yuki.consensus.types import Transaction
from yuki.crypto.hybrid import HybridKeyPair
from yuki.replica_referee import RefereeAttestation


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _signed(tx_type, nonce, sender, payload, key):
    unsigned = Transaction(tx_type=tx_type, chain_id=7, nonce=nonce,
                           sender=sender, payload=payload)
    return Transaction(
        tx_type=tx_type, chain_id=7, nonce=nonce, sender=sender,
        payload=payload,
        signature=key.sign(unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())


def _key_roster():
    keys = [HybridKeyPair.generate() for _ in range(4)]
    addresses = [native_register_address(
        key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE)
        for key in keys]
    validators = tuple(digest(f"ref-val{i}") for i in range(4))
    params = ChainParams(chain_id=7, validators=validators)
    chain = Chain.genesis(params, {}, require_signatures=True)
    for index, key in enumerate(keys):
        payload = native_register_payload(
            key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE)
        chain.produce_block((_signed("NATIVE_REGISTER", 0, addresses[index],
                                     payload, key),),
                            timestamp=index + 1, proposer=validators[1])
    coordinate = digest("ref-coordinate")
    assignment = digest("ref-assignment")
    replicas = sorted(addresses[1:3])
    message = native_replica_group_message(
        coordinate, assignment, replicas, chain_id=7, nonce=1)
    group_payload = native_replica_group_payload(
        keys[0].public_key, coordinate_digest=coordinate,
        assignment_id=assignment, replicas=replicas,
        network="yuki-testnet", suite=SIGNATURE_SUITE,
        group_signature=keys[0].sign(message, ctx=TX_CTX).to_bytes().hex())
    chain.produce_block((_signed("NATIVE_REPLICA_GROUP", 1, addresses[0],
                                 group_payload, keys[0]),),
                        timestamp=5, proposer=validators[1])
    return keys, addresses, validators, chain, coordinate


def _attestation_payload(keys, addresses, coordinate, slot: int = 0) -> dict:
    attestation = RefereeAttestation(
        coordinate_digest=coordinate, slot=slot,
        evidence_digest=digest("evidence"),
        checkpoint_sha256=digest("checkpoint"),
        result_digest=digest("result"), passed=True,
        replay_digest=digest("replay"), referee=bytes.fromhex(addresses[3]))
    return {
        "coordinate_digest": coordinate,
        "slot": slot,
        "evidence_digest": attestation.evidence_digest,
        "checkpoint_sha256": attestation.checkpoint_sha256,
        "result_digest": attestation.result_digest,
        "passed": True,
        "replay_digest": attestation.replay_digest,
        "referee_public_key": keys[3].public_key.to_bytes().hex(),
        "network": "yuki-testnet",
        "suite": SIGNATURE_SUITE,
        "attestation_signature": attestation.sign(keys[3]).hex(),
    }


def test_referee_attestation_is_verified_and_recorded():
    keys, addresses, validators, chain, coordinate = _key_roster()
    payload = _attestation_payload(keys, addresses, coordinate)
    chain.produce_block((_signed("NATIVE_REFEREE_ATTESTATION", 1, addresses[3],
                                 payload, keys[3]),),
                        timestamp=6, proposer=validators[1])
    record = chain.ledger.native_referee_attestations[
        (coordinate, 0, addresses[3])]
    assert record["passed"] is True
    assert record["replay_digest"] == payload["replay_digest"]
    assert chain.ledger.nonce(addresses[3]) == 2


def test_referee_attestation_transaction_signature_is_required():
    keys, addresses, validators, chain, coordinate = _key_roster()
    payload = _attestation_payload(keys, addresses, coordinate)
    assert chain.ledger.nonce(addresses[3]) == 1

    # The attestation signature is valid but the transaction is unsigned: the
    # outer transaction signature is a separate, required authorization.
    unsigned = Transaction(
        tx_type="NATIVE_REFEREE_ATTESTATION", chain_id=7, nonce=1,
        sender=addresses[3], payload=payload)
    with pytest.raises(ChainError):
        chain.produce_block((unsigned,), timestamp=6, proposer=validators[1])

    # A transaction signature from another registered key must be rejected.
    forged = _signed("NATIVE_REFEREE_ATTESTATION", 1, addresses[3],
                     payload, keys[0])
    with pytest.raises(ChainError):
        chain.produce_block((forged,), timestamp=6, proposer=validators[1])

    assert chain.ledger.native_referee_attestations == {}
    assert chain.ledger.nonce(addresses[3]) == 1

    # A fully signed attestation still works; the nonce advances exactly once.
    valid = _signed("NATIVE_REFEREE_ATTESTATION", 1, addresses[3],
                    payload, keys[3])
    chain.produce_block((valid,), timestamp=6, proposer=validators[1])
    assert chain.ledger.native_referee_attestations[
        (coordinate, 0, addresses[3])]["passed"] is True
    assert chain.ledger.nonce(addresses[3]) == 2
