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


def _beacon_tx(keys, address, chain_id=7, height=1):
    beacon = SpotBeacon(height=height, value=b"\x22" * 32, chain_id=chain_id,
                        network="yuki-testnet")
    payload = {
        "height": beacon.height, "value": beacon.value.hex(),
        "chain_id": beacon.chain_id, "network": beacon.network,
        "suite": SIGNATURE_SUITE,
        "public_key": keys.public_key.to_bytes().hex(),
        "beacon_signature": beacon.sign(keys).hex(),
    }
    return _signed("NATIVE_BEACON", 1, address, payload, keys)


def test_only_configured_beacon_operator_is_accepted():
    keys = [HybridKeyPair.generate() for _ in range(2)]
    addresses = [native_register_address(
        key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE)
        for key in keys]
    validators = tuple(digest(f"beacon-op-val{i}") for i in range(4))
    params = ChainParams(chain_id=7, validators=validators,
                         beacon_operator=addresses[1])
    chain = Chain.genesis(params, {}, require_signatures=True)
    for index, key in enumerate(keys):
        chain.produce_block((_signed(
            "NATIVE_REGISTER", 0, addresses[index],
            native_register_payload(key.public_key, network="yuki-testnet",
                                    suite=SIGNATURE_SUITE), key),),
            timestamp=index + 1, proposer=validators[1])
    outsider = _beacon_tx(keys[0], addresses[0])
    with pytest.raises(ChainError):
        chain.build_block((outsider,), timestamp=3, proposer=validators[1])
    operator = _beacon_tx(keys[1], addresses[1])
    chain.produce_block((operator,), timestamp=3, proposer=validators[1])
    assert chain.ledger.native_beacons[1] == "22" * 32


def test_beacon_operator_changes_params_hash():
    validators = tuple(digest(f"beacon-hash-val{i}") for i in range(4))
    first = ChainParams(chain_id=7, validators=validators,
                        beacon_operator="11" * 32)
    second = ChainParams(chain_id=7, validators=validators,
                         beacon_operator="22" * 32)
    assert first.params_hash != second.params_hash
