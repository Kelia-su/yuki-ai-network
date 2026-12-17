"""Abrupt-crash recovery tests for the consensus prototype.

Unlike tests/test_consensus_store.py, which exercises a graceful stop() and
restart, these tests kill the node the way a lost process dies: the timeout
task is cancelled, sockets are severed and the SQLite connections are closed
without the final _persist_state() flush that stop() performs.  Restart must
replay committed blocks from the store, keep the pre-crash chain hashes and
ledger roots, never duplicate a height, and still commit new blocks.
"""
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


async def crash(node: ConsensusNode) -> None:
    """Simulate kill -9: no graceful stop(), no final state persist."""
    node._stopping = True
    tasks = []
    if node._timeout_task is not None:
        node._timeout_task.cancel()
        tasks.append(node._timeout_task)
        node._timeout_task = None
    for task in list(node._background):
        task.cancel()
        tasks.append(task)
    node._background.clear()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    for client in list(node._clients.values()):
        try:
            await client.close()
        except Exception:
            pass
    node._clients.clear()
    if node._server is not None:
        try:
            await node._server.stop()
        except Exception:
            pass
        node._server = None
    # Abrupt persistence death: close the raw connections without the
    # stop()-time _persist_state() call so only already-committed SQLite
    # transactions survive, exactly like a process that vanished.
    if node._store is not None:
        node._store._conn.close()
        node._store = None
    if node._vote_journal is not None:
        node._vote_journal._conn.close()
        node._vote_journal = None


async def crash_scenario(tmp_path):
    p = params()
    balances = {digest("alice"): 100}
    stores = [str(tmp_path / f"node{i}.db") for i in range(4)]
    nodes = [
        ConsensusNode(Chain.genesis(p, balances, require_signatures=False), i,
                      port=0, tls_required=False, store_path=stores[i])
        for i in range(4)
    ]
    await wire(nodes)
    try:
        await nodes[1].propose(timestamp=1)
        await wait_height(nodes, 1)
        before_hashes = {node.chain.head.header.hash_hex() for node in nodes}
        before_roots = {node.chain.ledger.root_hex() for node in nodes}
        assert len(before_hashes) == 1
        assert len(before_roots) == 1
        pre_crash_hash = before_hashes.pop()
        pre_crash_root = before_roots.pop()
    finally:
        for node in nodes:
            await crash(node)

    restarted = [
        ConsensusNode(Chain.genesis(p, balances, require_signatures=False), i,
                      port=0, tls_required=False, store_path=stores[i])
        for i in range(4)
    ]
    await wire(restarted)
    try:
        # Height never regresses below the pre-crash commit.
        assert all(node.chain.head.header.height >= 1 for node in restarted)
        # The committed block at height 1 is byte-identical everywhere and
        # matches the pre-crash chain hash / ledger root: no fork on recovery.
        after_hashes = {node.chain.head.header.hash_hex() for node in restarted}
        after_roots = {node.chain.ledger.root_hex() for node in restarted}
        assert after_hashes == {pre_crash_hash}
        assert after_roots == {pre_crash_root}
        # No duplicate blocks per height survived the abrupt close.
        for node in restarted:
            heights = [row[0] for row in node._store.load_blocks()]
            assert heights == sorted(set(heights))
            assert len(heights) == len(set(heights))
        # The recovered cluster keeps committing: height 2 proposer is val2.
        await restarted[2].propose(timestamp=2)
        await wait_height(restarted, 2)
        assert all(node.chain.head.header.height == 2 for node in restarted)
        final_hashes = {node.chain.head.header.hash_hex() for node in restarted}
        final_roots = {node.chain.ledger.root_hex() for node in restarted}
        assert len(final_hashes) == 1
        assert len(final_roots) == 1
    finally:
        for node in restarted:
            await node.stop()


def test_abrupt_crash_and_restart_recovers_without_fork(tmp_path):
    asyncio.run(crash_scenario(tmp_path))
