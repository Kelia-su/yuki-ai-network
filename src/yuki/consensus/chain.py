"""Minimal deterministic block chain for the native-consensus prototype.

The chain owns a ledger, validates heights/previous hashes/timestamps and
re-executes every transaction. It does not yet provide P2P or BFT finality; those
are separate modules so the state transition rules stay testable in isolation.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable, Mapping

from .. import canonical
from ..anchors import EMPTY_MODEL_ROOT
from ..crypto.hybrid import HybridPublicKey
from .ledger import Ledger, LedgerError
from .state import AppState
from .types import Block, BlockHeader, ConsensusError, Transaction, block_tx_root

DOMAIN_PARAMS = b"YUKI/consensus/params/v1"
DOMAIN_VALIDATORS = b"YUKI/consensus/validators/v1"
ZERO_HASH = "0" * 64
MAX_BLOCK_TIME_STEP = 300


class ChainError(ConsensusError):
    pass


def validator_set_hash(validators: Iterable[str]) -> str:
    items = list(validators)
    if not items:
        raise ChainError("validator set must not be empty")
    if len(set(items)) != len(items):
        raise ChainError("validator set contains duplicates")
    for item in items:
        if not isinstance(item, str) or len(item) != 64:
            raise ChainError("validator id must be a 64-character digest")
        try:
            bytes.fromhex(item)
        except ValueError as exc:
            raise ChainError("validator id must be valid hex") from exc
        if item != item.lower():
            raise ChainError("validator id must be lowercase")
    return hashlib.sha256(canonical.tagged(
        DOMAIN_VALIDATORS, canonical.canonical_json(items))).hexdigest()


def params_hash(chain_id: int, validators: Iterable[str],
                model_root: str = EMPTY_MODEL_ROOT.hex()) -> str:
    if isinstance(chain_id, bool) or not isinstance(chain_id, int) or chain_id < 0:
        raise ChainError("chain_id must be a non-negative integer")
    items = list(validators)
    if (not isinstance(model_root, str) or len(model_root) != 64
            or model_root != model_root.lower()):
        raise ChainError("model_root must be 64 lowercase hex characters")
    try:
        bytes.fromhex(model_root)
    except ValueError as exc:
        raise ChainError("model_root must be valid hex") from exc
    payload = {
        "domain": "yuki-consensus-params/v1",
        "chain_id": chain_id,
        "validators": items,
        "validator_set_hash": validator_set_hash(items),
        "model_root": model_root,
        "consensus": "tendermint-style-bft-prototype/v1",
    }
    return hashlib.sha256(canonical.tagged(
        DOMAIN_PARAMS, canonical.canonical_json(payload))).hexdigest()


@dataclass(frozen=True)
class ChainParams:
    chain_id: int
    validators: tuple[str, ...]
    model_root: str = EMPTY_MODEL_ROOT.hex()

    def __post_init__(self) -> None:
        if not self.validators:
            raise ChainError("validators must not be empty")
        validator_set_hash(self.validators)
        params_hash(self.chain_id, self.validators, self.model_root)

    @property
    def validator_hash(self) -> str:
        return validator_set_hash(self.validators)

    @property
    def params_hash(self) -> str:
        return params_hash(self.chain_id, self.validators, self.model_root)


class Chain:
    """Single-process chain state with genesis and deterministic append."""

    def __init__(self, params: ChainParams, genesis: Block,
                 balances: Mapping[str, int] | None = None,
                 account_keys: Mapping[str, HybridPublicKey] | None = None,
                 require_signatures: bool = True) -> None:
        if genesis.header.height != 0:
            raise ChainError("genesis height must be 0")
        if genesis.header.chain_id != params.chain_id:
            raise ChainError("genesis chain_id mismatch")
        # Rebuild the initial ledger from the caller's balances and verify the
        # genesis header commits exactly that state.
        if (genesis.header.version != 1 or genesis.header.height != 0
                or genesis.header.previous_hash != ZERO_HASH
                or genesis.transactions
                or genesis.header.proposer not in params.validators):
            raise ChainError("invalid genesis header")
        ledger = Ledger(require_signatures=require_signatures)
        for account, amount in (balances or {}).items():
            ledger.credit(account, amount,
                          (account_keys or {}).get(account))
        expected = AppState(
            ledger.root_hex(), params.model_root, params.params_hash).digest_hex()
        if genesis.header.app_hash != expected:
            raise ChainError("genesis app_hash does not match initial balances")
        if genesis.header.ledger_root != ledger.root_hex():
            raise ChainError("genesis ledger_root does not match balances")
        if genesis.header.model_root != params.model_root:
            raise ChainError("genesis model_root mismatch")
        if genesis.header.params_hash != params.params_hash:
            raise ChainError("genesis params_hash mismatch")
        if genesis.header.validator_set_hash != params.validator_hash:
            raise ChainError("genesis validator_set_hash mismatch")
        self.params = params
        self.require_signatures = bool(require_signatures)
        self.account_keys = dict(account_keys or {})
        self.ledger = ledger
        self.blocks: list[Block] = [genesis]
        self.head = genesis

    @classmethod
    def genesis(cls, params: ChainParams,
                balances: Mapping[str, int], *, timestamp: int = 0,
                account_keys: Mapping[str, HybridPublicKey] | None = None,
                require_signatures: bool = True) -> "Chain":
        ledger = Ledger(require_signatures=require_signatures)
        for account, amount in balances.items():
            ledger.credit(account, amount,
                          (account_keys or {}).get(account))
        header = BlockHeader(
            version=1,
            chain_id=params.chain_id,
            height=0,
            previous_hash=ZERO_HASH,
            app_hash=AppState(
                ledger.root_hex(), params.model_root,
                params.params_hash).digest_hex(),
            ledger_root=ledger.root_hex(),
            model_root=params.model_root,
            params_hash=params.params_hash,
            tx_root=block_tx_root(()).hex(),
            timestamp=timestamp,
            proposer=params.validators[0],
            validator_set_hash=params.validator_hash,
        )
        return cls(params, Block(header, ()), balances,
                   account_keys=account_keys,
                   require_signatures=require_signatures)

    def build_block(self, transactions: Iterable[Transaction], *,
                    timestamp: int, proposer: str,
                    signature: str = "") -> Block:
        """Build a candidate without mutating the current chain."""
        txs = tuple(transactions)
        if any(tx.chain_id != self.params.chain_id for tx in txs):
            raise ChainError("transaction chain_id mismatch")
        if timestamp <= self.head.header.timestamp:
            raise ChainError("block timestamp must increase")
        if timestamp - self.head.header.timestamp > MAX_BLOCK_TIME_STEP:
            raise ChainError("block timestamp step is too large")
        if proposer not in self.params.validators:
            raise ChainError("proposer is not a validator")
        ledger = self.ledger.clone()
        try:
            ledger.apply_all(txs)
        except LedgerError as exc:
            raise ChainError(f"transaction execution failed: {exc}") from exc
        app = AppState(
            ledger.root_hex(), self.params.model_root,
            self.params.params_hash).digest_hex()
        header = BlockHeader(
            version=1,
            chain_id=self.params.chain_id,
            height=self.head.header.height + 1,
            previous_hash=self.head.header.hash_hex(),
            app_hash=app,
            ledger_root=ledger.root_hex(),
            model_root=self.params.model_root,
            params_hash=self.params.params_hash,
            tx_root=block_tx_root(txs).hex(),
            timestamp=timestamp,
            proposer=proposer,
            validator_set_hash=self.params.validator_hash,
            signature=signature,
        )
        return Block(header, txs)

    def produce_block(self, transactions: Iterable[Transaction], *,
                      timestamp: int, proposer: str,
                      signature: str = "") -> Block:
        block = self.build_block(transactions, timestamp=timestamp,
                                 proposer=proposer, signature=signature)
        self.apply_block(block)
        return block

    def validate_block(self, block: Block) -> None:
        if block.header.version != 1:
            raise ChainError("block version mismatch")
        if block.header.chain_id != self.params.chain_id:
            raise ChainError("block chain_id mismatch")
        if block.header.proposer not in self.params.validators:
            raise ChainError("block proposer is not a validator")
        if block.header.height != self.head.header.height + 1:
            raise ChainError("block height is not head+1")
        if block.header.previous_hash != self.head.header.hash_hex():
            raise ChainError("block previous_hash does not match head")
        if block.header.timestamp <= self.head.header.timestamp:
            raise ChainError("block timestamp must increase")
        if block.header.timestamp - self.head.header.timestamp > MAX_BLOCK_TIME_STEP:
            raise ChainError("block timestamp step is too large")
        if block.header.validator_set_hash != self.params.validator_hash:
            raise ChainError("block validator_set_hash mismatch")
        if block.header.params_hash != self.params.params_hash:
            raise ChainError("block params_hash mismatch")
        if block.header.model_root != self.params.model_root:
            raise ChainError("block model_root mismatch")
        ledger = self.ledger.clone()
        try:
            ledger.apply_all(block.transactions)
        except LedgerError as exc:
            raise ChainError(f"transaction execution failed: {exc}") from exc
        expected = AppState(
            ledger.root_hex(), self.params.model_root,
            self.params.params_hash).digest_hex()
        if block.header.ledger_root != ledger.root_hex():
            raise ChainError("block ledger_root mismatch")
        if block.header.app_hash != expected:
            raise ChainError("block app_hash mismatch")

    def apply_block(self, block: Block) -> None:
        self.validate_block(block)
        ledger = self.ledger.clone()
        ledger.apply_all(block.transactions)
        self.ledger = ledger
        self.blocks.append(block)
        self.head = block

    def block_by_height(self, height: int) -> Block:
        if isinstance(height, bool) or not isinstance(height, int):
            raise ChainError("height must be an integer")
        if not 0 <= height < len(self.blocks):
            raise ChainError(f"unknown height: {height}")
        return self.blocks[height]
