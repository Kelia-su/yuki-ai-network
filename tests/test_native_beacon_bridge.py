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
from yuki.replica_beacon import SpotBeacon


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _signed(tx_type, nonce, sender, payload, key):
    unsigned = Transaction(tx_type=tx_type, chain_id=7, nonce=nonce,
                           sender=sender, payload=payload)
    return Transaction(
        tx_type=tx_type, chain_id=7, nonce=nonce, sender=sender,
        payload=payload,
        signature=key.sign(unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())


def _registration(key, address):
    return _signed(
        "NATIVE_REGISTER", 0, address,
        native_register_payload(
            key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE), key)


def _chain_for(key: HybridKeyPair) -> tuple[Chain, str, tuple[str, ...]]:
    address = native_register_address(
        key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE)
    validators = tuple(digest(f"beacon-val{i}") for i in range(4))
    chain = Chain.genesis(
        ChainParams(chain_id=7, validators=validators), {},
        require_signatures=True)
    chain.produce_block((_registration(key, address),), timestamp=1,
                        proposer=validators[1])
    return chain, address, validators


def _beacon_payload(key: HybridKeyPair) -> dict:
    beacon = SpotBeacon(height=1, value=b"\x11" * 32, chain_id=7,
                        network="yuki-testnet")
    return {
        "height": beacon.height,
        "value": beacon.value.hex(),
        "chain_id": beacon.chain_id,
        "network": beacon.network,
        "suite": SIGNATURE_SUITE,
        "public_key": key.public_key.to_bytes().hex(),
        "beacon_signature": beacon.sign(key).hex(),
    }


def test_native_beacon_is_verified_and_recorded():
    key = HybridKeyPair.generate()
    chain, address, validators = _chain_for(key)
    payload = _beacon_payload(key)
    tx = _signed("NATIVE_BEACON", 1, address, payload, key)
    chain.produce_block((tx,), timestamp=2, proposer=validators[1])
    assert chain.ledger.native_beacons[1] == payload["value"]
    assert chain.ledger.nonce(address) == 2


def test_beacon_transaction_signature_is_required():
    key = HybridKeyPair.generate()
    chain, address, validators = _chain_for(key)
    payload = _beacon_payload(key)
    assert chain.ledger.nonce(address) == 1

    # The beacon payload signature is valid but the transaction is unsigned.
    unsigned = Transaction(
        tx_type="NATIVE_BEACON", chain_id=7, nonce=1, sender=address,
        payload=payload)
    with pytest.raises(ChainError):
        chain.produce_block((unsigned,), timestamp=2, proposer=validators[1])

    # A transaction signature from another key must not authorize the beacon.
    impostor = HybridKeyPair.generate()
    forged = _signed("NATIVE_BEACON", 1, address, payload, impostor)
    with pytest.raises(ChainError):
        chain.produce_block((forged,), timestamp=2, proposer=validators[1])

    assert chain.ledger.native_beacons == {}
    assert chain.ledger.nonce(address) == 1

    # A correctly signed transaction still works, with the nonce advanced once.
    valid = _signed("NATIVE_BEACON", 1, address, payload, key)
    chain.produce_block((valid,), timestamp=2, proposer=validators[1])
    assert chain.ledger.native_beacons[1] == payload["value"]
    assert chain.ledger.nonce(address) == 2
