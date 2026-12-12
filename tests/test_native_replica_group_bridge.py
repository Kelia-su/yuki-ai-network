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
from yuki.crypto.address import address_commitment
from yuki.crypto.hybrid import HybridKeyPair

NETWORK = "yuki-testnet"


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _validators() -> tuple[str, ...]:
    return tuple(digest(f"group-val{i}") for i in range(4))


def _register(key, address):
    unsigned = Transaction(
        tx_type="NATIVE_REGISTER", chain_id=7, nonce=0, sender=address,
        payload=native_register_payload(
            key.public_key, network=NETWORK, suite=SIGNATURE_SUITE))
    return Transaction(
        tx_type="NATIVE_REGISTER", chain_id=7, nonce=0, sender=address,
        payload=unsigned.payload,
        signature=key.sign(unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())


def _group_tx(key: HybridKeyPair, sender: str, *, coordinate: str,
              assignment: str, replicas, nonce: int, network: str = NETWORK,
              suite: str = SIGNATURE_SUITE) -> Transaction:
    message = native_replica_group_message(
        coordinate, assignment, sorted(replicas), chain_id=7, nonce=nonce)
    payload = native_replica_group_payload(
        key.public_key, coordinate_digest=coordinate,
        assignment_id=assignment, replicas=replicas, network=network,
        suite=suite, group_signature=key.sign(message, ctx=TX_CTX).to_bytes().hex())
    unsigned = Transaction(
        tx_type="NATIVE_REPLICA_GROUP", chain_id=7, nonce=nonce,
        sender=sender, payload=payload)
    return Transaction(
        tx_type="NATIVE_REPLICA_GROUP", chain_id=7, nonce=nonce,
        sender=sender, payload=payload,
        signature=key.sign(unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())


def test_replica_group_roster_is_committed():
    keys = [HybridKeyPair.generate() for _ in range(3)]
    addresses = [native_register_address(
        key.public_key, network=NETWORK, suite=SIGNATURE_SUITE)
        for key in keys]
    validators = _validators()
    funder = digest("group-funder")
    params = ChainParams(chain_id=7, validators=validators)
    chain = Chain.genesis(params, {funder: 1000}, require_signatures=False)
    for height, key in enumerate(keys, start=1):
        chain.produce_block((_register(key, addresses[keys.index(key)]),),
                            timestamp=height, proposer=validators[1])
    chain.produce_block((Transaction(
        tx_type="TRANSFER", chain_id=7, nonce=0, sender=funder,
        payload={"to": addresses[0], "amount": 20}),),
        timestamp=4, proposer=validators[1])
    coordinate = digest("group-coordinate")
    assignment = digest("group-assignment")
    replicas = sorted(addresses[1:])
    tx = _group_tx(keys[0], addresses[0], coordinate=coordinate,
                   assignment=assignment, replicas=replicas, nonce=1)
    chain.produce_block((tx,), timestamp=5, proposer=validators[1])
    record = chain.ledger.native_replica_groups[coordinate]
    assert record["assignment_id"] == assignment
    assert record["replicas"] == tuple(replicas)
    assert record["creator"] == addresses[0]
    assert chain.ledger.nonce(addresses[0]) == 2

    weights = Transaction(
        tx_type="NATIVE_REPLICA_WEIGHTS", chain_id=7, nonce=2,
        sender=addresses[0],
        payload={"coordinate_digest": coordinate, "total_weight": 10,
                 "shares": [4, 6]})
    signed_weights = Transaction(
        tx_type=weights.tx_type, chain_id=7, nonce=weights.nonce,
        sender=weights.sender, payload=weights.payload,
        signature=keys[0].sign(
            weights.signing_digest(), ctx=TX_CTX).to_bytes().hex())
    chain.produce_block((signed_weights,), timestamp=6,
                        proposer=validators[1])
    assert chain.ledger.native_replica_weights[coordinate]["shares"] == (4, 6)
    assert chain.ledger.nonce(addresses[0]) == 3

    challenge = Transaction(
        tx_type="NATIVE_CHALLENGE", chain_id=7, nonce=3,
        sender=addresses[0],
        payload={"coordinate_digest": coordinate,
                 "reason": "replay mismatch", "bond_amount": 1})
    signed_challenge = Transaction(
        tx_type=challenge.tx_type, chain_id=7, nonce=challenge.nonce,
        sender=challenge.sender, payload=challenge.payload,
        signature=keys[0].sign(
            challenge.signing_digest(), ctx=TX_CTX).to_bytes().hex())
    chain.produce_block((signed_challenge,), timestamp=7,
                        proposer=validators[1])
    record = chain.ledger.native_challenges[(coordinate, addresses[0])]
    assert record["reason"] == "replay mismatch"
    assert record["bond_amount"] == 1
    assert chain.ledger.nonce(addresses[0]) == 4


def test_configured_native_network_accepts_matching_group():
    keys = [HybridKeyPair.generate() for _ in range(3)]
    addresses = [native_register_address(
        key.public_key, network=NETWORK, suite=SIGNATURE_SUITE)
        for key in keys]
    validators = _validators()
    chain = Chain.genesis(
        ChainParams(chain_id=7, validators=validators,
                    native_network=NETWORK),
        {}, require_signatures=True)
    for index, key in enumerate(keys):
        chain.produce_block((_register(key, addresses[index]),),
                            timestamp=index + 1, proposer=validators[1])
    coordinate = digest("network-group-coordinate")
    tx = _group_tx(keys[0], addresses[0], coordinate=coordinate,
                   assignment=digest("network-group-assignment"),
                   replicas=sorted(addresses[1:]), nonce=1)
    chain.produce_block((tx,), timestamp=4, proposer=validators[1])
    assert coordinate in chain.ledger.native_replica_groups


def test_configured_native_network_rejects_foreign_group_network():
    key = HybridKeyPair.generate()
    coordinator = address_commitment(
        key.public_key, network="other-network", suite=SIGNATURE_SUITE).hex()
    replicas = sorted([digest("foreign-replica-a"), digest("foreign-replica-b")])
    validators = _validators()
    chain = Chain.genesis(
        ChainParams(chain_id=7, validators=validators,
                    native_network=NETWORK),
        {coordinator: 1, replicas[0]: 1, replicas[1]: 1},
        account_keys={coordinator: key.public_key}, require_signatures=False)
    tx = _group_tx(key, coordinator, coordinate=digest("foreign-coordinate"),
                   assignment=digest("foreign-assignment"), replicas=replicas,
                   nonce=0, network="other-network")
    with pytest.raises(ChainError, match="network"):
        chain.produce_block((tx,), timestamp=1, proposer=validators[1])
    assert chain.ledger.native_replica_groups == {}


def test_replica_group_rejects_unsupported_signature_suite():
    key = HybridKeyPair.generate()
    suite = "legacy-suite"
    coordinator = address_commitment(
        key.public_key, network=NETWORK, suite=suite).hex()
    replicas = sorted([digest("suite-replica-a"), digest("suite-replica-b")])
    validators = _validators()
    chain = Chain.genesis(
        ChainParams(chain_id=7, validators=validators,
                    native_network=NETWORK),
        {coordinator: 1, replicas[0]: 1, replicas[1]: 1},
        account_keys={coordinator: key.public_key}, require_signatures=False)
    tx = _group_tx(key, coordinator, coordinate=digest("suite-coordinate"),
                   assignment=digest("suite-assignment"), replicas=replicas,
                   nonce=0, suite=suite)
    with pytest.raises(ChainError, match="suite"):
        chain.produce_block((tx,), timestamp=1, proposer=validators[1])
    assert chain.ledger.native_replica_groups == {}


def test_unset_native_network_keeps_legacy_group_network():
    key = HybridKeyPair.generate()
    legacy_network = "legacy-network"
    coordinator = address_commitment(
        key.public_key, network=legacy_network, suite=SIGNATURE_SUITE).hex()
    replicas = sorted([digest("legacy-replica-a"), digest("legacy-replica-b")])
    validators = _validators()
    chain = Chain.genesis(
        ChainParams(chain_id=7, validators=validators),
        {coordinator: 1, replicas[0]: 1, replicas[1]: 1},
        account_keys={coordinator: key.public_key}, require_signatures=False)
    coordinate = digest("legacy-coordinate")
    tx = _group_tx(key, coordinator, coordinate=coordinate,
                   assignment=digest("legacy-assignment"), replicas=replicas,
                   nonce=0, network=legacy_network)
    chain.produce_block((tx,), timestamp=1, proposer=validators[1])
    assert chain.ledger.native_replica_groups[coordinate]["creator"] == coordinator
