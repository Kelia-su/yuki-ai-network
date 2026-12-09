"""Versioned block, transaction and vote types for native consensus.

These are deliberately independent of ``NativeNode.NativeBlock``.  The current
testnode remains the reference implementation until a consensus migration is
accepted.  The fields here are the ones Phase 0 must freeze:

* full ``ledger_root`` and ``model_root``
* ``app_hash`` over both trees
* transaction root
* validator-set hash and finality certificate
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .. import canonical, merkle

DOMAIN_BLOCK = b"YUKI/consensus/block/v1"
DOMAIN_TX = b"YUKI/consensus/tx/v1"
DOMAIN_VOTE = b"YUKI/consensus/vote/v1"
DOMAIN_EMPTY_TX_ROOT = b"YUKI/consensus/empty-tx-root/v1"

EMPTY_TX_ROOT = hashlib.sha256(DOMAIN_EMPTY_TX_ROOT).digest()


class ConsensusError(ValueError):
    pass


def _digest(value: str, field: str) -> str:
    text = str(value)
    if len(text) != 64:
        raise ConsensusError(f"{field} must be a 64-character hex digest")
    try:
        bytes.fromhex(text)
    except ValueError as exc:
        raise ConsensusError(f"{field} must be valid hex") from exc
    return text.lower()


@dataclass(frozen=True)
class Transaction:
    tx_type: str
    chain_id: int
    nonce: int
    sender: str
    payload: Mapping[str, Any]
    signature: str = ""

    def __post_init__(self) -> None:
        if not self.tx_type:
            raise ConsensusError("tx_type must not be empty")
        if self.chain_id < 0 or self.nonce < 0:
            raise ConsensusError("chain_id and nonce must not be negative")
        _digest(self.sender, "sender")
        if not isinstance(self.payload, Mapping):
            raise ConsensusError("payload must be a mapping")
        if self.signature:
            _digest(self.signature, "signature")

    def body(self) -> dict:
        return {
            "domain": "yuki-consensus-tx/v1",
            "tx_type": self.tx_type,
            "chain_id": int(self.chain_id),
            "nonce": int(self.nonce),
            "sender": self.sender.lower(),
            "payload": dict(self.payload),
            "signature": self.signature.lower(),
        }

    def digest(self) -> bytes:
        return hashlib.sha256(
            DOMAIN_TX + b"|" + canonical.canonical_json(self.body())
        ).digest()

    def digest_hex(self) -> str:
        return self.digest().hex()


def block_tx_root(transactions: Iterable[Transaction]) -> bytes:
    items = list(transactions)
    if not items:
        return EMPTY_TX_ROOT
    return merkle.root([tx.digest() for tx in items])


@dataclass(frozen=True)
class BlockHeader:
    version: int
    chain_id: int
    height: int
    previous_hash: str
    app_hash: str
    ledger_root: str
    model_root: str
    params_hash: str
    tx_root: str
    timestamp: int
    proposer: str
    validator_set_hash: str
    signature: str = ""

    def __post_init__(self) -> None:
        if self.version < 1:
            raise ConsensusError("version must be positive")
        if self.chain_id < 0 or self.height < 0 or self.timestamp < 0:
            raise ConsensusError("chain_id, height and timestamp must not be negative")
        for name in ("previous_hash", "app_hash", "ledger_root", "model_root",
                     "params_hash", "tx_root", "proposer", "validator_set_hash"):
            _digest(getattr(self, name), name)
        if self.signature:
            _digest(self.signature, "signature")

    def payload(self) -> dict:
        return {
            "domain": "yuki-consensus-block-header/v1",
            "version": int(self.version),
            "chain_id": int(self.chain_id),
            "height": int(self.height),
            "previous_hash": self.previous_hash.lower(),
            "app_hash": self.app_hash.lower(),
            "ledger_root": self.ledger_root.lower(),
            "model_root": self.model_root.lower(),
            "params_hash": self.params_hash.lower(),
            "tx_root": self.tx_root.lower(),
            "timestamp": int(self.timestamp),
            "proposer": self.proposer.lower(),
            "validator_set_hash": self.validator_set_hash.lower(),
            "signature": self.signature.lower(),
        }

    def hash(self) -> bytes:
        return hashlib.sha256(
            DOMAIN_BLOCK + b"|" + canonical.canonical_json(self.payload())
        ).digest()

    def hash_hex(self) -> str:
        return self.hash().hex()


@dataclass(frozen=True)
class Block:
    header: BlockHeader
    transactions: tuple[Transaction, ...] = ()

    def __post_init__(self) -> None:
        if self.header.tx_root != block_tx_root(self.transactions).hex():
            raise ConsensusError("header tx_root does not match transactions")

    def to_dict(self) -> dict:
        return {
            "header": self.header.payload(),
            "transactions": [tx.body() for tx in self.transactions],
        }


@dataclass(frozen=True)
class Vote:
    validator: str
    height: int
    block_hash: str
    round: int
    phase: str
    signature: str

    def __post_init__(self) -> None:
        _digest(self.validator, "validator")
        _digest(self.block_hash, "block_hash")
        _digest(self.signature, "signature")
        if self.height < 0 or self.round < 0:
            raise ConsensusError("height and round must not be negative")
        if self.phase not in ("prevote", "precommit"):
            raise ConsensusError("phase must be prevote or precommit")

    def digest(self) -> bytes:
        return hashlib.sha256(
            DOMAIN_VOTE + b"|" + canonical.canonical_json({
                "validator": self.validator.lower(),
                "height": int(self.height),
                "block_hash": self.block_hash.lower(),
                "round": int(self.round),
                "phase": self.phase,
                "signature": self.signature.lower(),
            })
        ).digest()


@dataclass(frozen=True)
class CommitCertificate:
    height: int
    block_hash: str
    votes: tuple[Vote, ...]

    def __post_init__(self) -> None:
        _digest(self.block_hash, "block_hash")
        if self.height < 0:
            raise ConsensusError("height must not be negative")

    @property
    def precommits(self) -> tuple[Vote, ...]:
        return tuple(v for v in self.votes if v.phase == "precommit"
                     and v.height == self.height
                     and v.block_hash.lower() == self.block_hash.lower())

    def has_threshold(self, total_validators: int) -> bool:
        if total_validators <= 0:
            return False
        return len(self.precommits) >= (2 * total_validators + 2) // 3
