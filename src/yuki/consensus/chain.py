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
                model_root: str = EMPTY_MODEL_ROOT.hex(), *,
                settlement_authority: str = "",
                treasury_account: str = "",
                audit_account: str = "",
                founder_account: str = "",
                settlement_cap: int = 0,
                auditor_accounts: tuple[str, ...] = (),
                beacon_operator: str = "",
                native_bundle_signer: str = "",
                native_network: str = "") -> str:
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
    settlement = {
        "settlement_authority": settlement_authority,
        "treasury_account": treasury_account,
        "audit_account": audit_account,
        "founder_account": founder_account,
    }
    if beacon_operator:
        if (not isinstance(beacon_operator, str) or len(beacon_operator) != 64
                or beacon_operator != beacon_operator.lower()):
            raise ChainError("beacon_operator must be 64 lowercase hex characters")
        try:
            bytes.fromhex(beacon_operator)
        except ValueError as exc:
            raise ChainError("beacon_operator must be valid hex") from exc
    if native_bundle_signer:
        if (not isinstance(native_bundle_signer, str)
                or len(native_bundle_signer) != 64
                or native_bundle_signer != native_bundle_signer.lower()):
            raise ChainError(
                "native_bundle_signer must be 64 lowercase hex characters")
        try:
            bytes.fromhex(native_bundle_signer)
        except ValueError as exc:
            raise ChainError("native_bundle_signer must be valid hex") from exc
    if native_network:
        if not isinstance(native_network, str) or not native_network:
            raise ChainError("native_network must be a non-empty string")
    payload = {
        "domain": "yuki-consensus-params/v1",
        "chain_id": chain_id,
        "validators": items,
        "validator_set_hash": validator_set_hash(items),
        "model_root": model_root,
        "settlement": settlement,
        "settlement_cap": settlement_cap,
        "auditor_accounts": list(auditor_accounts),
        "consensus": "tendermint-style-bft-prototype/v1",
    }
    if beacon_operator:
        payload["beacon_operator"] = beacon_operator
    if native_bundle_signer:
        payload["native_bundle_signer"] = native_bundle_signer
    if native_network:
        payload["native_network"] = native_network
    return hashlib.sha256(canonical.tagged(
        DOMAIN_PARAMS, canonical.canonical_json(payload))).hexdigest()


def _check_settlement_accounts(authority: str, treasury: str,
                                audit: str, founder: str) -> None:
    values = (authority, treasury, audit, founder)
    for label, value in zip(("settlement_authority", "treasury_account",
                             "audit_account", "founder_account"), values):
        if not isinstance(value, str) or len(value) != 64 or value != value.lower():
            raise ChainError(f"{label} must be 64 lowercase hex characters")
        try:
            bytes.fromhex(value)
        except ValueError as exc:
            raise ChainError(f"{label} must be valid hex") from exc
    if len(set(values)) != len(values):
        raise ChainError("settlement accounts must be distinct")


@dataclass(frozen=True)
class ChainParams:
    chain_id: int
    validators: tuple[str, ...]
    model_root: str = EMPTY_MODEL_ROOT.hex()
    settlement_authority: str = ""
    treasury_account: str = ""
    audit_account: str = ""
    founder_account: str = ""
    settlement_cap: int = 0
    auditor_accounts: tuple[str, ...] = ()
    beacon_operator: str = ""
    native_bundle_signer: str = ""
    native_network: str = ""

    def __post_init__(self) -> None:
        if not self.validators:
            raise ChainError("validators must not be empty")
        validator_set_hash(self.validators)
        settlement = (self.settlement_authority, self.treasury_account,
                      self.audit_account, self.founder_account)
        if any(settlement) and not all(settlement):
            raise ChainError("settlement accounts must be configured together")
        if all(settlement):
            _check_settlement_accounts(*settlement)
            if (isinstance(self.settlement_cap, bool)
                    or not isinstance(self.settlement_cap, int)
                    or not 0 < self.settlement_cap <= 2**63 - 1):
                raise ChainError(
                    "settlement_cap must be a positive integer when settlement is enabled")
        elif self.settlement_cap != 0:
            raise ChainError("settlement_cap requires settlement accounts")
        if self.auditor_accounts:
            if not all(settlement):
                raise ChainError("auditor_accounts require settlement accounts")
            for account in self.auditor_accounts:
                if (not isinstance(account, str) or len(account) != 64
                        or account != account.lower()):
                    raise ChainError(
                        "auditor account must be 64 lowercase hex characters")
                try:
                    bytes.fromhex(account)
                except ValueError as exc:
                    raise ChainError("auditor account must be valid hex") from exc
            if len(set(self.auditor_accounts)) != len(self.auditor_accounts):
                raise ChainError("auditor_accounts must be unique")
            if not set(self.auditor_accounts).isdisjoint(settlement):
                raise ChainError("auditor_accounts must not overlap settlement accounts")
        if self.beacon_operator:
            if (not isinstance(self.beacon_operator, str)
                    or len(self.beacon_operator) != 64
                    or self.beacon_operator != self.beacon_operator.lower()):
                raise ChainError(
                    "beacon_operator must be 64 lowercase hex characters")
            try:
                bytes.fromhex(self.beacon_operator)
            except ValueError as exc:
                raise ChainError("beacon_operator must be valid hex") from exc
        if self.native_bundle_signer:
            if (not isinstance(self.native_bundle_signer, str)
                    or len(self.native_bundle_signer) != 64
                    or self.native_bundle_signer
                    != self.native_bundle_signer.lower()):
                raise ChainError(
                    "native_bundle_signer must be 64 lowercase hex characters")
            try:
                bytes.fromhex(self.native_bundle_signer)
            except ValueError as exc:
                raise ChainError("native_bundle_signer must be valid hex") from exc
        if not isinstance(self.native_network, str):
            raise ChainError("native_network must be a string")
        params_hash(
            self.chain_id, self.validators, self.model_root,
            settlement_authority=self.settlement_authority,
            treasury_account=self.treasury_account,
            audit_account=self.audit_account,
            founder_account=self.founder_account,
            settlement_cap=self.settlement_cap,
            auditor_accounts=self.auditor_accounts,
            beacon_operator=self.beacon_operator,
            native_bundle_signer=self.native_bundle_signer,
            native_network=self.native_network)

    @property
    def validator_hash(self) -> str:
        return validator_set_hash(self.validators)

    @property
    def params_hash(self) -> str:
        return params_hash(
            self.chain_id, self.validators, self.model_root,
            settlement_authority=self.settlement_authority,
            treasury_account=self.treasury_account,
            audit_account=self.audit_account,
            founder_account=self.founder_account,
            settlement_cap=self.settlement_cap,
            auditor_accounts=self.auditor_accounts,
            beacon_operator=self.beacon_operator,
            native_bundle_signer=self.native_bundle_signer,
            native_network=self.native_network)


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
        ledger = Ledger(require_signatures=require_signatures,
                            settlement_cap=params.settlement_cap,
                            native_referee_accounts=params.auditor_accounts,
                            native_arbitrator=params.settlement_authority,
                            native_treasury=params.treasury_account,
                            native_beacon_operator=params.beacon_operator,
                            native_bundle_signer=params.native_bundle_signer,
                            native_network=params.native_network)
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
        ledger = Ledger(require_signatures=require_signatures,
                            settlement_cap=params.settlement_cap)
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
        self._validate_settlements(txs)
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
        self._validate_settlements(block.transactions)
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

    def _validate_settlements(self, transactions: Iterable[Transaction]) -> None:
        for tx in transactions:
            if tx.tx_type == "AUDIT_SETTLE":
                self._validate_audit_settlement(tx)
                continue
            if tx.tx_type != "SETTLE":
                continue
            params = self.params
            if not params.settlement_authority:
                raise ChainError(
                    "SETTLE is disabled until settlement accounts are configured")
            if tx.sender != params.settlement_authority:
                raise ChainError("SETTLE sender is not the settlement authority")
            payload = tx.payload
            for field in ("work_id", "manifest_digest"):
                value = payload.get(field)
                if (not isinstance(value, str) or len(value) != 64
                        or value != value.lower()):
                    raise ChainError(
                        f"SETTLE {field} must be 64 lowercase hex characters")
                try:
                    bytes.fromhex(value)
                except ValueError as exc:
                    raise ChainError(f"SETTLE {field} must be valid hex") from exc
            expected = {
                "treasury_account": params.treasury_account,
                "audit_account": params.audit_account,
                "founder_account": params.founder_account,
            }
            for field, value in expected.items():
                if payload.get(field) != value:
                    raise ChainError(f"SETTLE {field} is not the canonical account")

    def _validate_audit_settlement(self, tx: Transaction) -> None:
        params = self.params
        if not params.settlement_authority or not params.auditor_accounts:
            raise ChainError(
                "AUDIT_SETTLE is disabled until settlement/auditor accounts are configured")
        if tx.sender != params.settlement_authority:
            raise ChainError("AUDIT_SETTLE sender is not the settlement authority")
        payload = tx.payload
        if set(payload) != {"manifest_digest", "audit_id", "auditor", "amount"}:
            raise ChainError("AUDIT_SETTLE requires manifest_digest,audit_id,auditor,amount")
        for field in ("manifest_digest", "audit_id"):
            value = payload.get(field)
            if (not isinstance(value, str) or len(value) != 64
                    or value != value.lower()):
                raise ChainError(
                    f"AUDIT_SETTLE {field} must be 64 lowercase hex characters")
            try:
                bytes.fromhex(value)
            except ValueError as exc:
                raise ChainError(f"AUDIT_SETTLE {field} must be valid hex") from exc
        auditor = payload.get("auditor")
        if auditor not in params.auditor_accounts:
            raise ChainError("AUDIT_SETTLE auditor is not canonical")

    def block_by_height(self, height: int) -> Block:
        if isinstance(height, bool) or not isinstance(height, int):
            raise ChainError("height must be an integer")
        if not 0 <= height < len(self.blocks):
            raise ChainError(f"unknown height: {height}")
        return self.blocks[height]
