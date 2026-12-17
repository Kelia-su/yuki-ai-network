"""Byzantine fault tolerance tests for the consensus prototype.

Tests three adversarial scenarios against the networked BFT node:
  1. Silent node   — one of four validators stops participating after h=1.
  2. Equivocation  — a validator double-votes (same h/r/phase, different hash).
  3. Large round jump — a ROUND_CHANGE message leaps 100 rounds ahead.

The BFT variant is Tendermint-style with quorum = ⌊2n/3⌋+1.
With n=4 validators, quorum=3, so losing one validator (f=1) is tolerated only
if the remaining 3 form a quorum — which they do (3 >= 3).
"""
from __future__ import annotations

import asyncio
import hashlib

import pytest

from yuki.consensus.bft import BFTEngine, BFTError
from yuki.consensus.chain import Chain, ChainParams
from yuki.consensus.node import ConsensusNode
from yuki.consensus.node import test_signature as make_test_signature
from yuki.consensus.types import Vote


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


# ---------------------------------------------------------------------------
# 1. Silent node
# ---------------------------------------------------------------------------

async def silent_node_scenario():
    """n=4, f=1: one node goes silent after height 1; the remaining 3 must
    commit height 2 without it, and must NOT produce conflicting blocks."""
    p = params()
    balances = {digest("alice"): 100}
    nodes = [
        ConsensusNode(Chain.genesis(p, balances, require_signatures=False), i,
                      port=0, tls_required=False, round_timeout=0.4)
        for i in range(4)
    ]
    await wire(nodes)
    try:
        # Commit height 1 with all nodes present.
        await nodes[1].propose(timestamp=1)
        await wait_height(nodes, 1)

        # Take node 3 offline (silent — it stops responding but doesn't
        # broadcast malicious messages).
        await nodes[3].stop()

        # The remaining 3 nodes form a quorum (3 >= 3) and must commit h=2.
        # Height 2 proposer: (2+0)%4 = 2 → nodes[2].
        await nodes[2].propose(timestamp=2)
        await wait_height(nodes[:3], 2, timeout=10.0)

        # Safety: all online nodes committed the same block.
        hashes = {node.chain.head.header.hash_hex() for node in nodes[:3]}
        assert len(hashes) == 1, f"fork detected: {hashes}"
        # Liveness: height advanced despite the missing validator.
        assert all(node.chain.head.header.height == 2 for node in nodes[:3])
    finally:
        for node in nodes[:3]:
            await node.stop()


def test_silent_fourth_validator_cluster_still_commits():
    asyncio.run(silent_node_scenario())


# ---------------------------------------------------------------------------
# 2. Equivocation (double-vote via BFTEngine state machine)
# ---------------------------------------------------------------------------

def make_vote(engine: BFTEngine, index: int, block_hash: str,
              phase: str = "precommit") -> Vote:
    return Vote(
        chain_id=engine.chain_id,
        validator=engine.validators[index],
        height=engine.height,
        block_hash=block_hash,
        round=engine.round,
        phase=phase,
        signature=digest(f"sig-{index}-{phase}-{block_hash}"),
    )


def test_equivocation_is_rejected_in_bft_engine():
    """An equivocating vote (same h/r/phase, different hash) must raise BFTError
    and must NOT let the engine commit two different blocks."""
    p = params()
    chain = Chain.genesis(p, {digest("alice"): 100}, require_signatures=False)
    block_a = chain.produce_block((), timestamp=1, proposer=p.validators[1])
    block_b = chain.produce_block((), timestamp=2, proposer=p.validators[1])
    # block_b differs only in timestamp, so its hash differs from block_a.
    assert block_a.header.hash_hex() != block_b.header.hash_hex()

    engine = BFTEngine(chain_id=7, validators=p.validators)
    engine.start_round(height=1, round=0)
    engine.propose(block_a)

    hash_a = block_a.header.hash_hex()
    hash_b = block_b.header.hash_hex()

    # Cast 3 genuine precommits for block_a.
    for i in range(3):
        engine.add_vote(make_vote(engine, i, hash_a))
    assert engine.has_precommit_quorum()

    # Validator 3 casts a precommit for block_a …
    engine.add_vote(make_vote(engine, 3, hash_a))

    # … then tries to cast a conflicting precommit for block_b.
    with pytest.raises(BFTError):
        engine.add_vote(make_vote(engine, 3, hash_b))

    # commit_certificate() both marks engine.committed and returns the cert.
    cert = engine.commit_certificate()
    assert cert is not None
    assert engine.committed
    assert cert.block_hash == hash_a


def test_duplicate_honest_vote_is_idempotent():
    """The same vote sent twice must not raise and must not double-count."""
    p = params()
    chain = Chain.genesis(p, {digest("alice"): 100}, require_signatures=False)
    block = chain.produce_block((), timestamp=1, proposer=p.validators[1])
    engine = BFTEngine(chain_id=7, validators=p.validators)
    engine.start_round(height=1, round=0)
    engine.propose(block)
    v = make_vote(engine, 0, block.header.hash_hex())
    engine.add_vote(v)
    engine.add_vote(v)  # idempotent — must not raise
    assert len(engine.votes_for("precommit")) == 1


# ---------------------------------------------------------------------------
# 3. Large round jump — network level
# ---------------------------------------------------------------------------

async def large_round_jump_scenario():
    """Inject a ROUND_CHANGE message jumping 100 rounds ahead.

    The node must:
    - Not deadlock (complete within the test timeout).
    - Reset its timeout timer (last_round changes) so the new round's
      timeout is counted from zero, not from the old round's start.
    - Eventually reach height 1 via normal flow after the jump.
    """
    p = params()
    balances = {digest("alice"): 100}
    nodes = [
        ConsensusNode(Chain.genesis(p, balances, require_signatures=False), i,
                      port=0, tls_required=False, round_timeout=0.3)
        for i in range(4)
    ]
    await wire(nodes)
    try:
        target = nodes[0]
        # Inject ROUND_CHANGE votes for round=100 from all OTHER validators.
        # _verify_round_change expects test_signature(chain_id, h, r, "round-change",
        # sender, "0"*64).  Threshold = (4-1)//3+1 = 2; we send 3 to be safe.
        for sender_idx in range(1, 4):
            sender = p.validators[sender_idx]
            sig = make_test_signature(7, 1, 100, "round-change", sender, "0" * 64)
            msg = {
                "type": "ROUND_CHANGE",
                "height": 1,
                "round": 100,
                "sender": sender,
                "signature": sig,
            }
            await target._handle(sender, msg)

        # _on_round_change is spawned as a background task; give it a tick.
        await asyncio.sleep(0.05)

        # After the jump the engine should be at round=100 (or higher if the
        # timeout already fired another advance).
        assert target._engine.round >= 100

        # Liveness: despite the round jump the cluster must eventually commit
        # height 1 (the timeout loop on nodes[0] will propose when it is the
        # proposer, or another node will propose).
        await wait_height(nodes, 1, timeout=12.0)
        hashes = {node.chain.head.header.hash_hex() for node in nodes}
        assert len(hashes) == 1, f"fork after round jump: {hashes}"
    finally:
        for node in nodes:
            await node.stop()


def test_large_round_jump_does_not_deadlock():
    asyncio.run(large_round_jump_scenario())
