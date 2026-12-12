from __future__ import annotations

import hashlib

from yuki import SIGNATURE_SUITE
from yuki.consensus.chain import Chain, ChainParams
from yuki.consensus.native_bridge import (
    native_register_address, native_register_payload,
    native_replica_group_message, native_replica_group_payload)
from yuki.consensus.signing import TX_CTX
from yuki.consensus.types import Transaction
from yuki.crypto.hybrid import HybridKeyPair


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _register(key, address, proposer):
    unsigned = Transaction(
        tx_type="NATIVE_REGISTER", chain_id=7, nonce=0, sender=address,
        payload=native_register_payload(
            key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE))
    signed = Transaction(
        tx_type="NATIVE_REGISTER", chain_id=7, nonce=0, sender=address,
        payload=unsigned.payload,
        signature=key.sign(unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())
    return signed


def test_replica_group_roster_is_committed():
    keys = [HybridKeyPair.generate() for _ in range(3)]
    addresses = [native_register_address(
        key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE)
        for key in keys]
    validators = tuple(digest(f"group-val{i}") for i in range(4))
    funder = digest("group-funder")
    params = ChainParams(chain_id=7, validators=validators)
    chain = Chain.genesis(params, {funder: 1000}, require_signatures=False)
    for height, key in enumerate(keys, start=1):
        chain.produce_block((_register(key, addresses[keys.index(key)],
                                       validators[1]),),
                            timestamp=height, proposer=validators[1])
    chain.produce_block((Transaction(
        tx_type="TRANSFER", chain_id=7, nonce=0, sender=funder,
        payload={"to": addresses[0], "amount": 20}),),
        timestamp=4, proposer=validators[1])
    coordinate = digest("group-coordinate")
    assignment = digest("group-assignment")
    replicas = sorted(addresses[1:])
    message = native_replica_group_message(coordinate, assignment, replicas, chain_id=7, nonce=1)
    signature = keys[0].sign(message, ctx=TX_CTX).to_bytes().hex()
    payload = native_replica_group_payload(
        keys[0].public_key, coordinate_digest=coordinate,
        assignment_id=assignment, replicas=replicas,
        network="yuki-testnet", suite=SIGNATURE_SUITE,
        group_signature=signature)
    unsigned = Transaction(
        tx_type="NATIVE_REPLICA_GROUP", chain_id=7, nonce=1,
        sender=addresses[0], payload=payload)
    tx = Transaction(
        tx_type="NATIVE_REPLICA_GROUP", chain_id=7, nonce=1,
        sender=addresses[0], payload=payload,
        signature=keys[0].sign(unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())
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
