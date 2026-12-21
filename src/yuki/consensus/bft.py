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
from .types import (
    Block, CommitCertificate, ConsensusError, PolkaCertificate, Vote,
)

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
    locked_block: Block | None = None
    locked_round: int = -1
    valid_block: Block | None = None
    valid_round: int = -1
    polka: PolkaCertificate | None = None
    journal: object | None = field(default=None, repr=False, compare=False)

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
        if (isinstance(height, bool) or not isinstance(height, int)
                or isinstance(round, bool) or not isinstance(round, int)
                or height < 0 or round < 0):
            raise BFTError("height/round must be non-negative integers")
        if height < self.height or (height == self.height and round <= self.round):
            raise BFTError("height/round must advance")
        if height > self.height:
            self.locked_block = None
            self.locked_round = -1
            self.valid_block = None
            self.valid_round = -1
            self.polka = None
        self.height = height
        self.round = round
        self.proposal = None
        self.proposal_hash = None
        self._votes.clear()
        self._by_validator.clear()
        self.committed = False

    def propose(self, block: Block, *, valid_round: int = -1,
                polka: PolkaCertificate | None = None,
                allow_reproposal: bool = False) -> None:
        if self.committed:
            raise BFTError("round already committed")
        if self.proposal is not None:
            raise BFTError("round already has a proposal")
        if block.header.chain_id != self.chain_id:
            raise BFTError("proposal chain_id mismatch")
        if block.header.height != self.height:
            raise BFTError("proposal height mismatch")
        block_hash = block.header.hash_hex()
        re_proposing_locked = (
            self.locked_block is not None
            and block_hash == self.locked_block.header.hash_hex())
        reproposal_proof = (
            allow_reproposal and polka is not None
            and polka.block_hash == block_hash
            and polka.has_threshold(len(self.validators), self.validators))
        if (not re_proposing_locked and not reproposal_proof
                and block.header.proposer != self.proposer()):
            raise BFTError("proposal proposer is not the round proposer")
        if isinstance(valid_round, bool) or not isinstance(valid_round, int):
            raise BFTError("valid_round must be an integer")
        if valid_round < -1:
            raise BFTError("valid_round must be -1 or non-negative")
        if polka is not None:
            if polka.chain_id != self.chain_id:
                raise BFTError("polka chain_id mismatch")
            if polka.height != self.height:
                raise BFTError("polka height mismatch")
            if polka.round != valid_round:
                raise BFTError("polka round mismatch")
            if valid_round < 0 or valid_round >= self.round:
                raise BFTError("valid_round must be in [0, round)")
            if polka.block_hash != block_hash:
                raise BFTError("polka block_hash mismatch")
            if not polka.has_threshold(len(self.validators), self.validators):
                raise BFTError("proposal polka lacks a 2/3 prevote quorum")
        if self.locked_block is not None and block_hash != self.locked_block.header.hash_hex():
            if valid_round <= self.locked_round:
                raise BFTError("proposal does not carry the locked value")
            if polka is None:
                raise BFTError("proposal changes the locked value without a polka")
        self.proposal = block
        self.proposal_hash = block_hash
        # valid_round advances only when the proposer supplies a polka that
        # proves a quorum saw this block in a prior round.  Updating it without
        # a polka (e.g. when reproposing a locked block without proof) would
        # expose a stale or attacker-supplied value as consensus state.
        self.valid_round = (
            valid_round if (valid_round >= 0 and polka is not None)
            else self.valid_round
        )
        if polka is not None:
            self.polka = polka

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
        if self.journal is not None:
            try:
                prior_persisted = self.journal.get(
                    vote.height, vote.round, vote.phase, vote.validator)
                if (prior_persisted is not None
                        and prior_persisted != vote.block_hash):
                    raise BFTError(
                        "validator equivocated in the persisted vote journal")
                self.journal.record(
                    vote.height, vote.round, vote.phase, vote.validator,
                    vote.block_hash)
            except BFTError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise BFTError(f"vote journal rejected the vote: {exc}") from exc
        self._by_validator[key] = vote.block_hash
        self._votes[(vote.height, vote.round, vote.phase,
                     vote.validator, vote.block_hash)] = vote
        if (vote.phase == "precommit" and self.proposal is not None
                and self.has_precommit_quorum()):
            # Tendermint lock: once 2/3 precommit the proposed value, later
            # rounds may not replace it without a higher-round polka proof.
            self.locked_block = self.proposal
            self.locked_round = self.round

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

    def prevote_certificate(self) -> PolkaCertificate | None:
        if self.proposal_hash is None or not self.has_prevote_quorum():
            return None
        certificate = PolkaCertificate(
            chain_id=self.chain_id,
            height=self.height,
            round=self.round,
            block_hash=self.proposal_hash,
            votes=self.votes_for("prevote"),
        )
        if not certificate.has_threshold(len(self.validators), self.validators):
            return None
        self.valid_block = self.proposal
        self.valid_round = self.round
        self.polka = certificate
        # Tendermint lock: seeing a 2/3 prevote quorum locks the value before
        # this validator broadcasts a precommit. Waiting for local precommit
        # quorum is too late and can fork after a timeout.
        self.locked_block = self.proposal
        self.locked_round = self.round
        return certificate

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
        self.locked_block = self.proposal
        self.locked_round = self.round
        self.committed = True
        return certificate

    def commit(self, block: Block) -> CommitCertificate:
        if self.proposal is None or self.proposal.header.hash_hex() != block.header.hash_hex():
            raise BFTError("block is not the current proposal")
        certificate = self.commit_certificate()
        if certificate is None:
            raise BFTError("no precommit quorum")
        return certificate
