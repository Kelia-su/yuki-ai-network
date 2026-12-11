from __future__ import annotations

import hashlib

from yuki import SIGNATURE_SUITE
from yuki.consensus.chain import Chain, ChainParams
from yuki.consensus.native_bridge import (
    native_register_address, native_register_payload)
from yuki.consensus.signing import TX_CTX
from yuki.consensus.types import Transaction
from yuki.crypto.hybrid import HybridKeyPair
from yuki.replica_beacon import SpotBeacon


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _registration(key, address):
    unsigned = Transaction(
        tx_type="NATIVE_REGISTER", chain_id=7, nonce=0, sender=address,
        payload=native_register_payload(
            key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE))
    return Transaction(
        tx_type="NATIVE_REGISTER", chain_id=7, nonce=0, sender=address,
        payload=unsigned.payload,
        signature=key.sign(unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())


def test_native_beacon_is_verified_and_recorded():
    key = HybridKeyPair.generate()
    address = native_register_address(
        key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE)
    validators = tuple(digest(f"beacon-val{i}") for i in range(4))
    params = ChainParams(chain_id=7, validators=validators)
    chain = Chain.genesis(params, {}, require_signatures=True)
    chain.produce_block((_registration(key, address),), timestamp=1,
                        proposer=validators[1])
    beacon = SpotBeacon(height=1, value=b"\x11" * 32, chain_id=7,
                        network="yuki-testnet")
    payload = {
        "height": beacon.height,
        "value": beacon.value.hex(),
        "chain_id": beacon.chain_id,
        "network": beacon.network,
        "suite": SIGNATURE_SUITE,
        "public_key": key.public_key.to_bytes().hex(),
        "beacon_signature": beacon.sign(key).hex(),
    }
    tx = Transaction(
        tx_type="NATIVE_BEACON", chain_id=7, nonce=1, sender=address,
        payload=payload)
    chain.produce_block((tx,), timestamp=2, proposer=validators[1])
    assert chain.ledger.native_beacons[1] == beacon.value.hex()
    assert chain.ledger.nonce(address) == 2
