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


def _signed(tx_type, nonce, sender, payload, key):
    unsigned = Transaction(tx_type=tx_type, chain_id=7, nonce=nonce,
                           sender=sender, payload=payload)
    return Transaction(
        tx_type=tx_type, chain_id=7, nonce=nonce, sender=sender,
        payload=payload,
        signature=key.sign(unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())


def test_challenge_bond_is_escrowed_and_slashed_on_rejection():
    keys = [HybridKeyPair.generate() for _ in range(3)]
    addresses = [native_register_address(
        key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE)
        for key in keys]
    funder = digest("funder")
    validators = tuple(digest(f"bond-val{i}") for i in range(4))
    params = ChainParams(chain_id=7, validators=validators)
    chain = Chain.genesis(params, {funder: 1000}, require_signatures=False)
    for index, key in enumerate(keys):
        payload = native_register_payload(
            key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE)
        chain.produce_block((_signed("NATIVE_REGISTER", 0, addresses[index],
                                     payload, key),),
                            timestamp=index + 1, proposer=validators[1])
    for nonce, recipient in enumerate((addresses[0], addresses[1])):
        chain.produce_block((Transaction(
            tx_type="TRANSFER", chain_id=7, nonce=nonce, sender=funder,
            payload={"to": recipient, "amount": 50}),),
            timestamp=4 + nonce, proposer=validators[1])
    coordinate = digest("bond-coordinate")
    assignment = digest("bond-assignment")
    replicas = sorted(addresses[:2])
    message = native_replica_group_message(coordinate, assignment, replicas, chain_id=7, nonce=1)
    group_payload = native_replica_group_payload(
        keys[0].public_key, coordinate_digest=coordinate,
        assignment_id=assignment, replicas=replicas,
        network="yuki-testnet", suite=SIGNATURE_SUITE,
        group_signature=keys[0].sign(message, ctx=TX_CTX).to_bytes().hex())
    chain.produce_block((_signed("NATIVE_REPLICA_GROUP", 1, addresses[0],
                                 group_payload, keys[0]),),
                        timestamp=6, proposer=validators[1])
    challenge = _signed("NATIVE_CHALLENGE", 1, addresses[1],
                        {"coordinate_digest": coordinate,
                         "reason": "bad result", "bond_amount": 7}, keys[1])
    chain.produce_block((challenge,), timestamp=7, proposer=validators[1])
    assert chain.ledger.balance(addresses[1]) == 43
    resolution = _signed("NATIVE_CHALLENGE_RESOLVE", 2, addresses[0],
                         {"coordinate_digest": coordinate,
                          "challenger": addresses[1], "upheld": False}, keys[0])
    chain.produce_block((resolution,), timestamp=8, proposer=validators[1])
    assert chain.ledger.balance(addresses[1]) == 43
    assert chain.ledger.balance(addresses[0]) == 57
    assert chain.ledger.native_challenges[(coordinate, addresses[1])]["status"] == "rejected"
