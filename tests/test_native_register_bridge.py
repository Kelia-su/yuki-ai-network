from __future__ import annotations

import hashlib

import pytest

from yuki import SIGNATURE_SUITE
from yuki.consensus.chain import Chain, ChainError, ChainParams
from yuki.consensus.native_bridge import (
    native_register_address, native_register_payload)
from yuki.consensus.signing import TX_CTX
from yuki.consensus.types import Transaction
from yuki.crypto.hybrid import HybridKeyPair

NETWORK = "yuki-testnet"


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _validators() -> tuple[str, ...]:
    return tuple(digest(f"register-val{i}") for i in range(4))


def _signed(nonce, sender, payload, key):
    unsigned = Transaction(
        tx_type="NATIVE_REGISTER", chain_id=7, nonce=nonce, sender=sender,
        payload=payload)
    return Transaction(
        tx_type="NATIVE_REGISTER", chain_id=7, nonce=nonce, sender=sender,
        payload=payload,
        signature=key.sign(unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())


def _registration_tx(key: HybridKeyPair, *, network: str = NETWORK):
    address = native_register_address(
        key.public_key, network=network, suite=SIGNATURE_SUITE)
    payload = native_register_payload(
        key.public_key, network=network, suite=SIGNATURE_SUITE)
    return address, _signed(0, address, payload, key)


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


def test_configured_native_network_enforces_registration_network():
    key = HybridKeyPair.generate()
    validators = _validators()
    chain = Chain.genesis(
        ChainParams(chain_id=7, validators=validators,
                    native_network=NETWORK),
        {}, require_signatures=True)

    # The sender address is the correct commitment for the foreign network, so
    # only an explicit network policy can reject this registration.
    foreign_address, foreign_tx = _registration_tx(key, network="other-network")
    with pytest.raises(ChainError, match="network"):
        chain.produce_block((foreign_tx,), timestamp=1, proposer=validators[1])
    assert chain.ledger.accounts == {}

    # A registration for the configured network is accepted.
    address, tx = _registration_tx(key)
    chain.produce_block((tx,), timestamp=1, proposer=validators[1])
    assert chain.ledger.nonce(address) == 1
    assert chain.ledger.accounts[address].public_key == key.public_key.to_bytes().hex()
    assert foreign_address != address


def test_unset_native_network_keeps_legacy_registration_networks():
    key = HybridKeyPair.generate()
    validators = _validators()
    chain = Chain.genesis(ChainParams(chain_id=7, validators=validators), {},
                          require_signatures=True)
    # With no chain-wide network configured the payload network only has to
    # match the sender's address commitment (the pre-existing behavior).
    address, tx = _registration_tx(key, network="legacy-network")
    chain.produce_block((tx,), timestamp=1, proposer=validators[1])
    assert chain.ledger.nonce(address) == 1
