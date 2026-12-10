"""BFT state-machine tests for the native-consensus prototype."""
from __future__ import annotations

import hashlib

import pytest

from yuki.consensus.bft import BFTEngine, BFTError
from yuki.consensus.chain import Chain, ChainParams
from yuki.consensus.types import Vote


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def params() -> ChainParams:
    return ChainParams(chain_id=7, validators=tuple(digest(f"val{i}") for i in range(4)))


def vote(engine: BFTEngine, index: int, block_hash: str,
         phase: str = "precommit", round_no: int | None = None) -> Vote:
    return Vote(chain_id=engine.chain_id, validator=engine.validators[index],
                height=engine.height, block_hash=block_hash,
                round=engine.round if round_no is None else round_no,
                phase=phase, signature=digest(f"sig-{index}-{phase}-{block_hash}"))


def setup():
    p = params()
    chain = Chain.genesis(p, {digest("alice"): 100}, require_signatures=False)
    # height 1 proposer is val1 because (1 + 0) % 4 == 1.
    block = chain.produce_block((), timestamp=1, proposer=p.validators[1])
    engine = BFTEngine(chain_id=7, validators=p.validators)
    engine.start_round(height=1, round=0)
    engine.propose(block)
    return engine, block


def test_quorum_commits_after_three_of_four_precommits():
    engine, block = setup()
    assert engine.proposer() == engine.validators[1]
    for i in range(3):
        engine.add_vote(vote(engine, i, block.header.hash_hex()))
    assert engine.has_precommit_quorum()
    cert = engine.commit_certificate()
    assert cert is not None
    assert cert.has_threshold(4, engine.validators)
    assert engine.committed
    assert engine.commit(block) is not None


def test_two_precommits_do_not_commit():
    engine, block = setup()
    for i in range(2):
        engine.add_vote(vote(engine, i, block.header.hash_hex()))
    assert not engine.has_precommit_quorum()
    assert engine.commit_certificate() is None


def test_duplicate_vote_is_idempotent_but_equivocation_is_rejected():
    engine, block = setup()
    first = vote(engine, 0, block.header.hash_hex())
    engine.add_vote(first)
    engine.add_vote(first)
    assert len(engine.votes_for("precommit")) == 1
    with pytest.raises(BFTError):
        engine.add_vote(vote(engine, 0, digest("other-block")))


def test_cross_round_votes_are_rejected():
    engine, block = setup()
    for i in range(3):
        with pytest.raises(BFTError):
            engine.add_vote(vote(engine, i, block.header.hash_hex(), round_no=1))
    assert not engine.has_precommit_quorum()


def test_proposal_must_come_from_round_proposer():
    p = params()
    chain = Chain.genesis(p, {digest("alice"): 100}, require_signatures=False)
    wrong = chain.produce_block((), timestamp=1, proposer=p.validators[0])
    engine = BFTEngine(chain_id=7, validators=p.validators)
    engine.start_round(height=1, round=0)
    with pytest.raises(BFTError):
        engine.propose(wrong)
