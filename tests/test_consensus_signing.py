"""Real Ed25519 + ML-DSA signing path for the consensus prototype."""
from __future__ import annotations

import asyncio
import hashlib

from yuki.consensus.chain import Chain, ChainParams
from yuki.consensus.node import ConsensusNode
from yuki.consensus.signing import Validator, validator_id
from yuki.consensus.types import Transaction, Vote
from yuki.crypto.hybrid import HybridKeyPair


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


async def wait_height(nodes, height: int, timeout: float = 12.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        if all(node.chain.head.header.height >= height for node in nodes):
            return
        if loop.time() >= deadline:
            raise TimeoutError("cluster did not commit")
        await asyncio.sleep(0.02)


async def scenario() -> None:
    keys = [HybridKeyPair.generate() for _ in range(4)]
    ids = tuple(validator_id(key.public_key) for key in keys)
    validators = {item: Validator(item, key.public_key)
                  for item, key in zip(ids, keys)}
    params = ChainParams(chain_id=7, validators=ids)
    alice, bob = digest("alice"), digest("bob")
    nodes = [
        ConsensusNode(Chain.genesis(params, {alice: 100}, require_signatures=False), i,
                      tls_required=False, key_pair=keys[i], validator_public_keys=validators)
        for i in range(4)
    ]
    try:
        for node in nodes:
            await node.start()
        endpoints = {node.node_id: (node.host, node.port) for node in nodes}
        for node in nodes:
            await node.connect_peers(endpoints)
        nodes[1].submit_transaction(Transaction(
            tx_type="TRANSFER", chain_id=7, nonce=0, sender=alice,
            payload={"to": bob, "amount": 25}))
        await nodes[1].propose(timestamp=1)
        await wait_height(nodes, 1)
        assert len({node.chain.head.header.hash_hex() for node in nodes}) == 1
        assert all(node.chain.ledger.balance(bob) == 25 for node in nodes)
    finally:
        for node in nodes:
            await node.stop()


def test_four_nodes_commit_with_hybrid_signatures():
    asyncio.run(scenario())


def test_forged_hybrid_vote_is_rejected():
    keys = [HybridKeyPair.generate() for _ in range(4)]
    ids = tuple(validator_id(key.public_key) for key in keys)
    validators = {item: Validator(item, key.public_key)
                  for item, key in zip(ids, keys)}
    params = ChainParams(chain_id=7, validators=ids)
    node = ConsensusNode(Chain.genesis(params, {digest("alice"): 100}), 0, tls_required=False,
                         key_pair=keys[0], validator_public_keys=validators)
    try:
        forged = Vote(chain_id=7, validator=ids[1], height=1,
                      block_hash=digest("block"), round=0,
                      phase="precommit", signature="ab" * 64)
        assert not node._verify_vote(forged)
    finally:
        node.chain  # keep the node alive until the assertion completes
