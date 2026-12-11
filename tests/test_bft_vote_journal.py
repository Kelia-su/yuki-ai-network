from __future__ import annotations

import hashlib

import pytest

from yuki.consensus.bft import BFTEngine, BFTError
from yuki.consensus.chain import Chain, ChainParams
from yuki.consensus.types import Vote
from yuki.consensus.vote_journal import SqliteVoteJournal


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _setup(tmp_path):
    validators = tuple(digest(f"journal-val{i}") for i in range(4))
    params = ChainParams(chain_id=9, validators=validators)
    chain = Chain.genesis(params, {digest("alice"): 100}, require_signatures=False)
    block = chain.produce_block((), timestamp=1, proposer=validators[1])
    journal = SqliteVoteJournal(tmp_path / "votes.sqlite")
    engine = BFTEngine(chain_id=9, validators=validators, journal=journal)
    engine.start_round(height=1, round=0)
    engine.propose(block)
    return engine, block, journal, validators


def _vote(engine, index, block_hash, validators):
    return Vote(
        chain_id=engine.chain_id, validator=validators[index],
        height=engine.height, block_hash=block_hash, round=engine.round,
        phase="precommit", signature=digest(f"sig-{index}-{block_hash}"))


def test_persisted_vote_survives_engine_restart(tmp_path):
    engine, block, journal, validators = _setup(tmp_path)
    first = _vote(engine, 0, block.header.hash_hex(), validators)
    engine.add_vote(first)
    journal.close()

    reopened = SqliteVoteJournal(tmp_path / "votes.sqlite")
    second_engine = BFTEngine(
        chain_id=9, validators=validators, journal=reopened)
    second_engine.start_round(height=1, round=0)
    second_engine.propose(block)
    second_engine.add_vote(first)
    with pytest.raises(BFTError, match="equivocated"):
        second_engine.add_vote(_vote(
            second_engine, 0, digest("different-block"), validators))
    reopened.close()


def test_journal_rejects_direct_conflict(tmp_path):
    journal = SqliteVoteJournal(tmp_path / "votes.sqlite")
    journal.record(1, 0, "precommit", digest("v"), digest("a"))
    with pytest.raises(Exception, match="different block"):
        journal.record(1, 0, "precommit", digest("v"), digest("b"))
    journal.close()
