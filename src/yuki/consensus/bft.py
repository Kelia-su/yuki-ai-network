"""Minimal Tendermint-style BFT state machine.

This module tracks proposals and prevote/precommit votes for one validator set.
It deliberately does not sign, verify, gossip or execute blocks; those belong to
the node/P2P layer. The vote threshold is strict > 2/3 over unique validators.

Production use requires: cryptographic vote verification, persistent height/round
state, double-sign protection, proposer selection from the agreed validator set,
and view-change/liveness implementation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from .types import Block, CommitCertificate, ConsensusError, Vote

PHASES = ("prevote", "precommit")


class BFTError(ConsensusError):
    pass


@dataclass
class BFTEngine:
    chain_id: int
    validators: tuple[str, ...]
    height: int = 0
    round: int = 0
    proposal: Block | None = None
    proposal_hash: str | None = None
    _votes: dict[tuple[int, str, str, str], Vote] = field(default_factory=dict)
    _by_validator: dict[tuple[int, str, str], str] = field(default_factory=dict)
    committed: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.chain_id, bool) or not isinstance(self.chain_id, int):
            raise BFTError("chain_id must be an integer")
        if self.chain_id < 0:
            raise BFTError("chain_id must not be negative")
        if not self.validators:
            raise BFTError("validators must not be empty")
        if len(set(self.validators)) != len(self.validators):
            raise BFTError("validators must be unique")
        if self.height < 0 or self.round < 0:
            raise BFTError("height and round must not be negative")

    @property
    def quorum(self) -> int:
        return (2 * len(self.validators)) // 3 + 1

    def proposer(self, height: int | None = None, round: int | None = None) -> str:
        h = self.height if height is None else height
        r = self.round if round is None else round
        return self.validators[(h + r) % len(self.validators)]

    def start_round(self, *, height: int, round: int) -> None:
        if height < self.height or (height == self.height and round <= self.round):
            raise BFTError("height/round must advance")
        self.height = height
        self.round = round
        self.proposal = None
        self.proposal_hash = None
        self._votes.clear()
        self._by_validator.clear()
        self.committed = False

    def propose(self, block: Block) -> None:
        if self.committed:
            raise BFTError("round already committed")
        if self.proposal is not None:
            raise BFTError("round already has a proposal")
        if block.header.chain_id != self.chain_id:
            raise BFTError("proposal chain_id mismatch")
        if block.header.height != self.height:
            raise BFTError("proposal height mismatch")
        if block.header.proposer != self.proposer():
            raise BFTError("proposal proposer is not the round proposer")
        self.proposal = block
        self.proposal_hash = block.header.hash_hex()

    def add_vote(self, vote: Vote) -> None:
        if vote.chain_id != self.chain_id:
            raise BFTError("vote chain_id mismatch")
        if vote.height != self.height or vote.round != self.round:
            raise BFTError("vote height/round mismatch")
        if vote.validator not in self.validators:
            raise BFTError("vote from unknown validator")
        if vote.phase not in PHASES:
            raise BFTError("invalid vote phase")
        if not vote.signature:
            raise BFTError("unsigned vote")
        key = (vote.height, vote.round, vote.phase, vote.validator)
        prior = self._by_validator.get(key)
        if prior is not None:
            if prior != vote.block_hash:
                raise BFTError("validator equivocated in this round/phase")
            return  # idempotent duplicate
        self._by_validator[key] = vote.block_hash
        self._votes[(vote.height, vote.round, vote.phase,
                     vote.validator, vote.block_hash)] = vote

    def votes_for(self, phase: str, block_hash: str | None = None) -> tuple[Vote, ...]:
        target = self.proposal_hash if block_hash is None else block_hash
        if target is None:
            return ()
        return tuple(
            vote for (height, round_no, vote_phase, _validator, vote_hash), vote
            in self._votes.items()
            if height == self.height and round_no == self.round
            and vote_phase == phase and vote_hash == target
        )

    def has_prevote_quorum(self) -> bool:
        return len({v.validator for v in self.votes_for("prevote")}) >= self.quorum

    def has_precommit_quorum(self) -> bool:
        return len({v.validator for v in self.votes_for("precommit")}) >= self.quorum

    def commit_certificate(self) -> CommitCertificate | None:
        if self.proposal_hash is None or not self.has_precommit_quorum():
            return None
        votes = self.votes_for("precommit")
        certificate = CommitCertificate(
            chain_id=self.chain_id,
            height=self.height,
            round=self.round,
            block_hash=self.proposal_hash,
            votes=votes,
        )
        if not certificate.has_threshold(len(self.validators), self.validators):
            return None
        self.committed = True
        return certificate

    def commit(self, block: Block) -> CommitCertificate:
        if self.proposal is None or self.proposal.header.hash_hex() != block.header.hash_hex():
            raise BFTError("block is not the current proposal")
        certificate = self.commit_certificate()
        if certificate is None:
            raise BFTError("no precommit quorum")
        return certificate
