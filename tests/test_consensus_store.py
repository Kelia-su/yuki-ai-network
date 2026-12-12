"""Restart recovery tests for the consensus SQLite store."""
from __future__ import annotations

import asyncio
import hashlib

from yuki.consensus.chain import Chain, ChainParams
from yuki.consensus.node import ConsensusNode


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def params() -> ChainParams:
    return ChainParams(chain_id=7, validators=tuple(digest(f"val{i}") for i in range(4)))


async def wait_height(nodes, height: int, timeout: float = 8.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not all(node.chain.head.header.height >= height for node in nodes):
        if loop.time() > deadline:
            raise TimeoutError("cluster did not commit")
        await asyncio.sleep(0.02)


async def wire(nodes):
    for node in nodes:
        await node.start()
    endpoints = {node.node_id: (node.host, node.port) for node in nodes}
    for node in nodes:
        await node.connect_peers(endpoints)


async def scenario(tmp_path) -> None:
    p = params()
    balances = {digest("alice"): 100}
    stores = [str(tmp_path / f"node{i}.db") for i in range(4)]
    nodes = [
        ConsensusNode(Chain.genesis(p, balances, require_signatures=False), i, port=0, tls_required=False,
                      store_path=stores[i])
        for i in range(4)
    ]
    await wire(nodes)
    try:
        await nodes[1].propose(timestamp=1)
        await wait_height(nodes, 1)
    finally:
        for node in nodes:
            await node.stop()

    restarted = [
        ConsensusNode(Chain.genesis(p, balances, require_signatures=False), i, port=0, tls_required=False,
                      store_path=stores[i])
        for i in range(4)
    ]
    await wire(restarted)
    try:
        assert all(node.chain.head.header.height == 1 for node in restarted)
        await restarted[2].propose(timestamp=2)
        await wait_height(restarted, 2)
        assert all(node.chain.head.header.height == 2 for node in restarted)
    finally:
        for node in restarted:
            await node.stop()


def test_consensus_state_survives_restart(tmp_path):
    asyncio.run(scenario(tmp_path))


def test_node_engine_uses_persistent_vote_journal(tmp_path):
    p = params()
    node = ConsensusNode(
        Chain.genesis(p, {digest("alice"): 100}, require_signatures=False),
        0, port=0, tls_required=False,
        store_path=str(tmp_path / "journal.db"))
    try:
        assert node._vote_journal is not None
        assert node.engine.journal is node._vote_journal
    finally:
        asyncio.run(node.stop())
    assert node._vote_journal is None
