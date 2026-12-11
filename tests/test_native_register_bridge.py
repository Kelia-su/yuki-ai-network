from __future__ import annotations

import hashlib

from yuki import SIGNATURE_SUITE
from yuki.consensus.chain import Chain, ChainParams
from yuki.consensus.native_bridge import (
    native_register_address, native_register_payload)
from yuki.consensus.signing import TX_CTX
from yuki.consensus.types import Transaction
from yuki.crypto.hybrid import HybridKeyPair


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def test_native_register_creates_a_consensus_account():
    key = HybridKeyPair.generate()
    address = native_register_address(
        key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE)
    payload = native_register_payload(
        key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE)
    unsigned = Transaction(
        tx_type="NATIVE_REGISTER", chain_id=7, nonce=0, sender=address,
        payload=payload)
    signature = key.sign(unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex()
    signed = Transaction(
        tx_type="NATIVE_REGISTER", chain_id=7, nonce=0, sender=address,
        payload=payload, signature=signature)
    validators = tuple(digest(f"register-val{i}") for i in range(4))
    params = ChainParams(chain_id=7, validators=validators)
    chain = Chain.genesis(params, {}, require_signatures=True)
    chain.produce_block((signed,), timestamp=1, proposer=validators[1])
    assert chain.ledger.balance(address) == 0
    assert chain.ledger.nonce(address) == 1
    assert chain.ledger.accounts[address].public_key == key.public_key.to_bytes().hex()
