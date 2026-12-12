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


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _signed(tx_type, nonce, sender, payload, key):
    unsigned = Transaction(tx_type=tx_type, chain_id=7, nonce=nonce,
                           sender=sender, payload=payload)
    return Transaction(
        tx_type=tx_type, chain_id=7, nonce=nonce, sender=sender,
        payload=payload,
        signature=key.sign(unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())


def test_configured_arbitrator_resolves_and_treasury_gets_rejected_bond():
    keys = [HybridKeyPair.generate() for _ in range(3)]
    addresses = [native_register_address(
        key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE)
        for key in keys]
    arb_key = HybridKeyPair.generate()
    arb = digest("native-arbitrator")
    treasury = digest("native-treasury")
    audit = digest("native-audit")
    founder = digest("native-founder")
    funder = digest("native-funder")
    validators = tuple(digest(f"gov-val{i}") for i in range(4))
    params = ChainParams(
        chain_id=7, validators=validators,
        settlement_authority=arb, treasury_account=treasury,
        audit_account=audit, founder_account=founder,
        settlement_cap=1000, auditor_accounts=(digest("allowed-referee"),))
    chain = Chain.genesis(
        params, {funder: 1000, treasury: 1, arb: 1},
        account_keys={arb: arb_key.public_key}, require_signatures=False)
    for index, key in enumerate(keys):
        chain.produce_block((_signed(
            "NATIVE_REGISTER", 0, addresses[index],
            native_register_payload(key.public_key, network="yuki-testnet",
                                    suite=SIGNATURE_SUITE), key),),
            timestamp=index + 1, proposer=validators[1])
    for nonce, recipient in enumerate((addresses[0], addresses[1])):
        chain.produce_block((Transaction(
            tx_type="TRANSFER", chain_id=7, nonce=nonce, sender=funder,
            payload={"to": recipient, "amount": 50}),),
            timestamp=4 + nonce, proposer=validators[1])
    coordinate = digest("gov-coordinate")
    assignment = digest("gov-assignment")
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
    chain.produce_block((_signed(
        "NATIVE_CHALLENGE", 1, addresses[1],
        {"coordinate_digest": coordinate, "reason": "bad", "bond_amount": 7},
        keys[1]),), timestamp=7, proposer=validators[1])
    bad_resolution = _signed(
        "NATIVE_CHALLENGE_RESOLVE", 2, addresses[0],
        {"coordinate_digest": coordinate, "challenger": addresses[1],
         "upheld": False}, keys[0])
    with pytest.raises(ChainError):
        chain.build_block((bad_resolution,), timestamp=8,
                          proposer=validators[1])
    good_resolution = _signed(
        "NATIVE_CHALLENGE_RESOLVE", 0, arb,
        {"coordinate_digest": coordinate, "challenger": addresses[1],
         "upheld": False}, arb_key)
    chain.produce_block((good_resolution,), timestamp=8, proposer=validators[1])
    assert chain.ledger.balance(treasury) == 8
    assert chain.ledger.balance(addresses[0]) == 50
