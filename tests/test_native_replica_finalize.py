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


def test_replica_finalize_requires_commit_reveal_and_referee():
    keys = [HybridKeyPair.generate() for _ in range(4)]
    addresses = [native_register_address(
        key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE)
        for key in keys]
    validators = tuple(digest(f"final-val{i}") for i in range(4))
    chain = Chain.genesis(ChainParams(chain_id=7, validators=validators), {},
                          require_signatures=True)
    for index, key in enumerate(keys):
        chain.produce_block((_signed(
            "NATIVE_REGISTER", 0, addresses[index],
            native_register_payload(key.public_key, network="yuki-testnet",
                                    suite=SIGNATURE_SUITE), key),),
            timestamp=index + 1, proposer=validators[1])
    coordinate = digest("final-coordinate")
    assignment = digest("final-assignment")
    replicas = sorted(addresses[1:3])
    message = native_replica_group_message(coordinate, assignment, replicas, chain_id=7, nonce=1)
    group_payload = native_replica_group_payload(
        keys[0].public_key, coordinate_digest=coordinate,
        assignment_id=assignment, replicas=replicas,
        network="yuki-testnet", suite=SIGNATURE_SUITE,
        group_signature=keys[0].sign(message, ctx=TX_CTX).to_bytes().hex())
    chain.produce_block((_signed("NATIVE_REPLICA_GROUP", 1, addresses[0],
                                 group_payload, keys[0]),),
                        timestamp=5, proposer=validators[1])
    chain.produce_block((_signed(
        "NATIVE_REPLICA_WEIGHTS", 2, addresses[0],
        {"coordinate_digest": coordinate, "total_weight": 10,
         "shares": [4, 6]}, keys[0]),),
        timestamp=6, proposer=validators[1])
    for index, member in enumerate((1, 2)):
        slot = replicas.index(addresses[member])
        delta_digest = digest(f"delta-{slot}")
        nonce = f"nonce-{slot}"
        commitment = Ledger.replica_commitment(
            coordinate, slot, addresses[member], delta_digest, nonce)
        chain.produce_block((_signed(
            "NATIVE_REPLICA_COMMIT", 1, addresses[member],
            {"coordinate_digest": coordinate, "slot": slot,
             "commitment": commitment}, keys[member]),),
            timestamp=7 + index * 2, proposer=validators[1])
        chain.produce_block((_signed(
            "NATIVE_REPLICA_REVEAL", 2, addresses[member],
            {"coordinate_digest": coordinate, "slot": slot,
             "delta_digest": delta_digest, "nonce": nonce}, keys[member]),),
            timestamp=8 + index * 2, proposer=validators[1])
    for slot in range(2):
        attestation = RefereeAttestation(
            coordinate_digest=coordinate, slot=slot,
            evidence_digest=digest(f"evidence-{slot}"),
            checkpoint_sha256=digest(f"checkpoint-{slot}"),
            result_digest=digest(f"result-{slot}"), passed=True,
            replay_digest=digest(f"replay-{slot}"),
            referee=bytes.fromhex(addresses[3]))
        payload = {
            "coordinate_digest": coordinate, "slot": slot,
            "evidence_digest": attestation.evidence_digest,
            "checkpoint_sha256": attestation.checkpoint_sha256,
            "result_digest": attestation.result_digest,
            "passed": True, "replay_digest": attestation.replay_digest,
            "referee_public_key": keys[3].public_key.to_bytes().hex(),
            "network": "yuki-testnet", "suite": SIGNATURE_SUITE,
            "attestation_signature": attestation.sign(keys[3]).hex(),
        }
        chain.produce_block((_signed("NATIVE_REFEREE_ATTESTATION", 1 + slot,
                                     addresses[3], payload, keys[3]),),
                            timestamp=11 + slot, proposer=validators[1])
    finalize = _signed("NATIVE_REPLICA_FINALIZE", 3, addresses[0],
                       {"coordinate_digest": coordinate}, keys[0])
    chain.produce_block((finalize,), timestamp=13, proposer=validators[1])
    assert chain.ledger.native_replica_finalized[coordinate]["total_weight"] == 10
    materialize = _signed(
        "NATIVE_REPLICA_MATERIALIZE", 4, addresses[0],
        {"coordinate_digest": coordinate}, keys[0])
    chain.produce_block((materialize,), timestamp=14, proposer=validators[1])
    works = chain.ledger.native_replica_works[coordinate]
    assert works["shares"] == (4, 6)
    assert len(works["work_ids"]) == 2
    seal = _signed("NATIVE_REPLICA_SEAL", 5, addresses[0],
                   {"coordinate_digest": coordinate}, keys[0])
    chain.produce_block((seal,), timestamp=15, proposer=validators[1])
    sealed = chain.ledger.native_replica_sealed[coordinate]
    assert sealed["shares"] == (4, 6)
    assert len(sealed["work_ids"]) == 2
