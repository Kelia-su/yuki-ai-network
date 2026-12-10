"""View-change lock and polka tests for the BFT state machine."""
from __future__ import annotations

import hashlib

import pytest

from yuki.consensus.bft import BFTEngine, BFTError
from yuki.consensus.chain import Chain, ChainParams
from yuki.consensus.types import PolkaCertificate, Vote


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def params() -> ChainParams:
    return ChainParams(chain_id=7, validators=tuple(digest(f"val{i}") for i in range(4)))


def vote(engine: BFTEngine, index: int, block_hash: str, phase: str,
         round_no: int | None = None) -> Vote:
    return Vote(
        chain_id=engine.chain_id, validator=engine.validators[index],
        height=engine.height, block_hash=block_hash,
        round=engine.round if round_no is None else round_no,
        phase=phase,
        signature=digest(f"{index}-{phase}-{block_hash}-{round_no}"),
    )


def setup_locked():
    p = params()
    chain_a = Chain.genesis(p, {digest("alice"): 100}, require_signatures=False)
    block_a = chain_a.produce_block((), timestamp=1, proposer=p.validators[1])
    engine = BFTEngine(chain_id=7, validators=p.validators)
    engine.start_round(height=1, round=0)
    engine.propose(block_a)
    for i in range(3):
        engine.add_vote(vote(engine, i, block_a.header.hash_hex(), "prevote"))
    polka = engine.prevote_certificate()
    assert polka is not None
    for i in range(3):
        engine.add_vote(vote(engine, i, block_a.header.hash_hex(), "precommit"))
    assert engine.locked_block is not None
    assert engine.locked_round == 0
    return engine, block_a, polka, p


def test_polka_is_retained_and_locked_value_can_be_reproposed():
    engine, block_a, polka, _ = setup_locked()
    engine.start_round(height=1, round=1)
    # The new round proposer re-proposes the locked value; the body is unchanged.
    engine.propose(block_a)
    assert engine.proposal_hash == block_a.header.hash_hex()
    assert engine.locked_block is not None
    assert polka.has_threshold(4, engine.validators)


def test_changing_locked_value_requires_valid_round_polka():
    engine, _block_a, _polka, p = setup_locked()
    chain_b = Chain.genesis(p, {digest("alice"): 100}, require_signatures=False)
    block_b = chain_b.produce_block((), timestamp=2, proposer=p.validators[3])
    engine.start_round(height=1, round=2)
    with pytest.raises(BFTError):
        engine.propose(block_b)
    # An explicit polka for block B in round 0 allows the value change in this
    # simplified state-machine test; real nodes must verify the vote signatures.
    votes = tuple(vote(engine, i, block_b.header.hash_hex(), "prevote", round_no=0)
                  for i in range(3))
    proof = PolkaCertificate(chain_id=7, height=1, round=0,
                             block_hash=block_b.header.hash_hex(), votes=votes)
    engine.propose(block_b, valid_round=0, polka=proof)
    assert engine.proposal_hash == block_b.header.hash_hex()


def test_polka_round_must_match_valid_round():
    engine, _block_a, _polka, p = setup_locked()
    chain_b = Chain.genesis(p, {digest("alice"): 100}, require_signatures=False)
    block_b = chain_b.produce_block((), timestamp=2, proposer=p.validators[3])
    votes = tuple(vote(engine, i, block_b.header.hash_hex(), "prevote", round_no=1)
                  for i in range(3))
    proof = PolkaCertificate(chain_id=7, height=1, round=1,
                             block_hash=block_b.header.hash_hex(), votes=votes)
    engine.start_round(height=1, round=2)
    with pytest.raises(BFTError):
        engine.propose(block_b, valid_round=0, polka=proof)
