from __future__ import annotations

import hashlib

import pytest

from yuki.consensus.chain import Chain, ChainParams, ChainError
from yuki.consensus.native_bridge import native_anchor_transaction
from yuki.consensus.signing import TX_CTX
from yuki.consensus.types import Transaction
from yuki.crypto.hybrid import HybridKeyPair
from yuki.native_export import export_state
from yuki.native_node import NativeNode


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def test_native_export_digest_is_committed_in_a_consensus_block(tmp_path):
    db = tmp_path / "node.db"
    node = NativeNode(db, network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    node.produce_block()
    node.store.close()
    export = export_state(db)

    validators = tuple(digest(f"anchor-val{i}") for i in range(4))
    params = ChainParams(chain_id=7, validators=validators)
    alice = digest("anchor-alice")
    key = HybridKeyPair.generate()
    chain = Chain.genesis(
        params, {alice: 100}, account_keys={alice: key.public_key},
        require_signatures=True)
    unsigned = native_anchor_transaction(
        export, sender=alice, chain_id=7, nonce=0)
    with pytest.raises(ChainError):
        chain.build_block((unsigned,), timestamp=1, proposer=validators[1])
    tx = Transaction(
        tx_type=unsigned.tx_type, chain_id=unsigned.chain_id,
        nonce=unsigned.nonce, sender=unsigned.sender,
        payload=unsigned.payload,
        signature=key.sign(unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())
    block = chain.produce_block((tx,), timestamp=1, proposer=validators[1])
    assert block.header.height == 1
    anchor = tx.payload
    assert chain.ledger.native_anchors[anchor["anchor_id"]] == export["state_digest"]
    assert chain.ledger.nonce(alice) == 1
