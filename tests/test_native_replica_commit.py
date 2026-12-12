from __future__ import annotations

import hashlib

from yuki import SIGNATURE_SUITE
from yuki.consensus.chain import Chain, ChainParams
from yuki.consensus.ledger import Ledger
from yuki.consensus.native_bridge import (
    native_register_address, native_register_payload,
    native_replica_group_message, native_replica_group_payload)
from yuki.consensus.signing import TX_CTX
from yuki.consensus.types import Transaction
from yuki.crypto.hybrid import HybridKeyPair


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _signed(tx_type, chain_id, nonce, sender, payload, key):
    unsigned = Transaction(tx_type=tx_type, chain_id=chain_id, nonce=nonce,
                           sender=sender, payload=payload)
    return Transaction(
        tx_type=tx_type, chain_id=chain_id, nonce=nonce, sender=sender,
        payload=payload,
        signature=key.sign(unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())


def test_replica_commit_and_reveal_execute():
    keys = [HybridKeyPair.generate() for _ in range(3)]
    addresses = [native_register_address(
        key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE)
        for key in keys]
    validators = tuple(digest(f"commit-val{i}") for i in range(4))
    params = ChainParams(chain_id=7, validators=validators)
    chain = Chain.genesis(params, {}, require_signatures=True)
    for index, key in enumerate(keys):
        payload = native_register_payload(
            key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE)
        chain.produce_block((_signed("NATIVE_REGISTER", 7, 0, addresses[index],
                                     payload, key),),
                            timestamp=index + 1, proposer=validators[1])
    coordinate = digest("commit-coordinate")
    assignment = digest("commit-assignment")
    replicas = sorted(addresses[1:])
    message = native_replica_group_message(coordinate, assignment, replicas, chain_id=7, nonce=1)
    signature = keys[0].sign(message, ctx=TX_CTX).to_bytes().hex()
    group_payload = native_replica_group_payload(
        keys[0].public_key, coordinate_digest=coordinate,
        assignment_id=assignment, replicas=replicas,
        network="yuki-testnet", suite=SIGNATURE_SUITE,
        group_signature=signature)
    chain.produce_block((_signed("NATIVE_REPLICA_GROUP", 7, 1, addresses[0],
                                 group_payload, keys[0]),),
                        timestamp=4, proposer=validators[1])

    slot = replicas.index(addresses[1])
    delta_digest = digest("delta")
    nonce = "nonce-1"
    commitment = Ledger.replica_commitment(
        coordinate, slot, addresses[1], delta_digest, nonce)
    commit_payload = {"coordinate_digest": coordinate, "slot": slot,
                      "commitment": commitment}
    chain.produce_block((_signed("NATIVE_REPLICA_COMMIT", 7, 1, addresses[1],
                                 commit_payload, keys[1]),),
                        timestamp=5, proposer=validators[1])
    reveal_payload = {"coordinate_digest": coordinate, "slot": slot,
                      "delta_digest": delta_digest, "nonce": nonce}
    chain.produce_block((_signed("NATIVE_REPLICA_REVEAL", 7, 2, addresses[1],
                                 reveal_payload, keys[1]),),
                        timestamp=6, proposer=validators[1])
    assert chain.ledger.native_replica_commits[(coordinate, slot)]["commitment"] == commitment
    reveal = chain.ledger.native_replica_reveals[(coordinate, slot)]
    assert reveal["delta_digest"] == delta_digest
    assert reveal["nonce"] == nonce
    assert chain.ledger.nonce(addresses[1]) == 3
