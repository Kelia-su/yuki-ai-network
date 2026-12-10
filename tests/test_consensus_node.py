"""Four-node networked BFT prototype test."""
from __future__ import annotations

import asyncio
import hashlib

import pytest

from yuki.consensus.chain import Chain, ChainParams
from yuki.consensus.node import ConsensusNode, NodeError, test_signature as make_test_signature
from yuki.consensus.p2p import P2PClient
from yuki.consensus.signing import TX_CTX
from yuki.crypto.hybrid import HybridKeyPair
from yuki.consensus.types import CommitCertificate, Transaction, Vote


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def params() -> ChainParams:
    return ChainParams(chain_id=7, validators=tuple(digest(f"val{i}") for i in range(4)))


async def wait_height(nodes, height: int, timeout: float = 8.0) -> None:
    async def wait_one(node):
        deadline = asyncio.get_running_loop().time() + timeout
        while node.chain.head.header.height < height:
            if asyncio.get_running_loop().time() > deadline:
                raise TimeoutError(
                    f"{node.node_id} stuck at {node.chain.head.header.height}")
            await asyncio.sleep(0.02)
    await asyncio.gather(*(wait_one(node) for node in nodes))


async def scenario() -> None:
    p = params()
    balances = {digest("alice"): 100}
    nodes = [
        ConsensusNode(Chain.genesis(p, balances, require_signatures=False), i, port=0, tls_required=False)
        for i in range(4)
    ]
    try:
        for node in nodes:
            await node.start()
        endpoints = {node.node_id: (node.host, node.port) for node in nodes}
        for node in nodes:
            await node.connect_peers(endpoints)
        # Height 1, round 0: proposer is validators[1].
        await nodes[1].propose(timestamp=1)
        await wait_height(nodes, 1)
        hashes = {node.chain.head.header.hash_hex() for node in nodes}
        roots = {node.chain.ledger.root_hex() for node in nodes}
        assert len(hashes) == 1
        assert len(roots) == 1
        assert all(node.chain.head.header.height == 1 for node in nodes)
    finally:
        for node in nodes:
            await node.stop()


async def sync_scenario() -> None:
    p = params()
    balances = {digest("alice"): 100}
    source_chain = Chain.genesis(p, balances, require_signatures=False)
    block = source_chain.produce_block(
        (), timestamp=1, proposer=p.validators[1])
    votes = tuple(
        Vote(chain_id=7, validator=p.validators[i], height=1,
             block_hash=block.header.hash_hex(), round=0, phase="precommit",
             signature=make_test_signature(7, 1, 0, "precommit", p.validators[i],
                                      block.header.hash_hex()))
        for i in range(3))
    source = ConsensusNode(source_chain, 0, port=0, tls_required=False)
    source._certificates[1] = CommitCertificate(
        chain_id=7, height=1, round=0, block_hash=block.header.hash_hex(),
        votes=votes)
    target = ConsensusNode(Chain.genesis(p, balances, require_signatures=False), 2, port=0, tls_required=False)
    try:
        await source.start()
        await target.start()
        await target.connect_peers({source.node_id: (source.host, source.port)})
        assert await target.sync_from(source.node_id) == 1
        assert target.chain.head.header.hash_hex() == source.chain.head.header.hash_hex()
        assert target.chain.ledger.root_hex() == source.chain.ledger.root_hex()
    finally:
        await target.stop()
        await source.stop()


def test_production_node_requires_tls_and_mtls():
    p = params()
    chain = Chain.genesis(p, {digest("alice"): 100}, require_signatures=False)
    with pytest.raises(NodeError):
        ConsensusNode(chain, 0)


def test_revoked_outbound_client_is_removed_not_unpinned():
    p = params()
    node = ConsensusNode(
        Chain.genesis(p, {digest("alice"): 100}, require_signatures=False),
        0, tls_required=False)

    class FakeClient:
        closed = False
        expected = "old-fingerprint"

        async def close(self):
            self.closed = True

        async def update_expected_fingerprint(self, fingerprint):
            self.expected = fingerprint

    client = FakeClient()
    node._clients["peer-b"] = client

    async def scenario():
        await node.update_cert_fingerprints({})
        assert "peer-b" not in node._clients
        assert client.closed is True
        assert client.expected == "old-fingerprint"

    asyncio.run(scenario())


def test_peer_block_sync():
    asyncio.run(sync_scenario())


async def multi_height_scenario() -> None:
    p = params()
    balances = {digest("alice"): 100}
    nodes = [ConsensusNode(Chain.genesis(p, balances, require_signatures=False), i, port=0, tls_required=False) for i in range(4)]
    try:
        for node in nodes:
            await node.start()
        endpoints = {node.node_id: (node.host, node.port) for node in nodes}
        for node in nodes:
            await node.connect_peers(endpoints)
        await nodes[1].propose(timestamp=1)
        await wait_height(nodes, 1)
        # height 2 proposer is validators[2].
        await nodes[2].propose(timestamp=2)
        await wait_height(nodes, 2)
        assert len({n.chain.head.header.hash_hex() for n in nodes}) == 1
        assert all(n.chain.head.header.height == 2 for n in nodes)
    finally:
        for node in nodes:
            await node.stop()


async def forged_commit_scenario() -> None:
    p = params()
    target = ConsensusNode(Chain.genesis(p, {digest("alice"): 100}, require_signatures=False), 0, port=0, tls_required=False)
    client = None
    try:
        await target.start()
        block = target.chain.build_block((), timestamp=1, proposer=p.validators[1])
        client = P2PClient("127.0.0.1", target.port, node_id=p.validators[0])
        response = await client.request({
            "type": "COMMIT", "block": block.to_dict()})
        assert response["type"] == "ERROR"
        await asyncio.sleep(0.1)
        assert target.chain.head.header.height == 0
    finally:
        if client is not None:
            await client.close()
        await target.stop()


async def transaction_scenario() -> None:
    p = params()
    alice, bob = digest("alice"), digest("bob")
    nodes = [ConsensusNode(Chain.genesis(p, {alice: 100}, require_signatures=False), i, port=0, tls_required=False)
             for i in range(4)]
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
        assert all(node.chain.ledger.balance(alice) == 75 for node in nodes)
        assert all(node.chain.ledger.balance(bob) == 25 for node in nodes)
        assert nodes[1].mempool == []
    finally:
        for node in nodes:
            await node.stop()


async def settlement_scenario() -> None:
    p = params()
    authority_key = HybridKeyPair.generate()
    authority = digest("settlement-authority")
    worker, treasury, audit, founder = (digest("worker"), digest("treasury"),
                                        digest("audit"), digest("founder"))
    nodes = [ConsensusNode(Chain.genesis(
        p, {authority: 10000}, account_keys={authority: authority_key.public_key},
        require_signatures=True), i, port=0, tls_required=False)
        for i in range(4)]
    payload = {"work_id": "work-bft", "worker": worker, "work": 9800,
               "treasury_account": treasury, "treasury": 100,
               "audit_account": audit, "audit": 90,
               "founder_account": founder, "founder": 10}
    unsigned = Transaction(tx_type="SETTLE", chain_id=7, nonce=0,
                           sender=authority, payload=payload)
    signed = Transaction(
        tx_type="SETTLE", chain_id=7, nonce=0, sender=authority, payload=payload,
        signature=authority_key.sign(
            unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())
    try:
        for node in nodes:
            await node.start()
        endpoints = {node.node_id: (node.host, node.port) for node in nodes}
        for node in nodes:
            await node.connect_peers(endpoints)
        nodes[1].submit_transaction(signed)
        await nodes[1].propose(timestamp=1)
        await wait_height(nodes, 1)
        for node in nodes:
            assert node.chain.ledger.balance(worker) == 9800
            assert node.chain.ledger.balance(treasury) == 100
            assert node.chain.ledger.balance(audit) == 90
            assert node.chain.ledger.balance(founder) == 10
            assert node.chain.ledger.balance(authority) == 0
    finally:
        for node in nodes:
            await node.stop()


def test_four_nodes_settle_work_treasury_audit_founder():
    asyncio.run(settlement_scenario())


def test_four_nodes_settle_a_transfer():
    asyncio.run(transaction_scenario())


def test_commit_without_finality_certificate_is_rejected():
    asyncio.run(forged_commit_scenario())


async def timeout_scenario() -> None:
    p = params()
    balances = {digest("alice"): 100}
    nodes = [ConsensusNode(Chain.genesis(p, balances, require_signatures=False), i, port=0, tls_required=False,
                           round_timeout=0.3) for i in range(4)]
    try:
        for node in nodes:
            await node.start()
        endpoints = {node.node_id: (node.host, node.port) for node in nodes}
        for node in nodes:
            await node.connect_peers(endpoints)
        # Height 1, round 0 proposer is validators[1]. Take it offline.
        await nodes[1].stop()
        await wait_height([nodes[0], nodes[2], nodes[3]], 1, timeout=8.0)
        hashes = {node.chain.head.header.hash_hex()
                  for node in (nodes[0], nodes[2], nodes[3])}
        assert len(hashes) == 1
        assert all(node.chain.head.header.height == 1
                   for node in (nodes[0], nodes[2], nodes[3]))
    finally:
        for node in nodes:
            await node.stop()


def test_round_timeout_changes_proposer_after_offline_leader():
    asyncio.run(timeout_scenario())


def test_two_consecutive_blocks_commit():
    asyncio.run(multi_height_scenario())


def test_four_nodes_commit_one_block():
    asyncio.run(scenario())


async def run_with_offline(offline_count: int) -> list[ConsensusNode]:
    p = params()
    balances = {digest("alice"): 100}
    nodes = [ConsensusNode(Chain.genesis(p, balances, require_signatures=False), i, port=0, tls_required=False) for i in range(4)]
    for node in nodes:
        await node.start()
    endpoints = {node.node_id: (node.host, node.port) for node in nodes}
    for node in nodes:
        await node.connect_peers(endpoints)
    for node in nodes[4 - offline_count:]:
        await node.stop()
    try:
        await nodes[1].propose(timestamp=1)
        if offline_count == 1:
            await wait_height(nodes[:3], 1)
        else:
            await asyncio.sleep(0.8)
            assert all(node.chain.head.header.height == 0 for node in nodes[:2])
    finally:
        for node in nodes:
            await node.stop()
    return nodes


def test_one_validator_offline_still_commits():
    asyncio.run(run_with_offline(1))


def test_two_validators_offline_stall_without_commit():
    asyncio.run(run_with_offline(2))
