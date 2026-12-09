"""Deterministic account ledger for the native-consensus prototype.

This is intentionally small: integer balances, per-account nonces, transfers and
a canonical Merkle root over sorted account entries. It is the first executable
state machine behind the block types; it is not yet wired into ``NativeNode`` or
the Yuki reward ledger.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable, Mapping

from .. import canonical, merkle
from .types import ConsensusError, Transaction

DOMAIN_ACCOUNT = b"YUKI/consensus/account/v1"
DOMAIN_LEDGER_EMPTY = b"YUKI/consensus/ledger-empty/v1"
EMPTY_LEDGER_ROOT = hashlib.sha256(
    canonical.tagged(DOMAIN_LEDGER_EMPTY, b"empty")).digest()
MAX_BALANCE = 2**63 - 1


class LedgerError(ConsensusError):
    pass


def _account(value: str, field_name: str = "account") -> str:
    if not isinstance(value, str):
        raise LedgerError(f"{field_name} must be a string")
    if len(value) != 64:
        raise LedgerError(f"{field_name} must be a 64-character digest")
    try:
        bytes.fromhex(value)
    except ValueError as exc:
        raise LedgerError(f"{field_name} must be valid hex") from exc
    if value != value.lower():
        raise LedgerError(f"{field_name} must be lowercase")
    return value


def _amount(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LedgerError("amount must be an integer")
    if value <= 0 or value > MAX_BALANCE:
        raise LedgerError("amount must be in [1, 2^63-1]")
    return value


@dataclass
class Account:
    balance: int = 0
    nonce: int = 0

    def entry(self) -> dict:
        return {"balance": self.balance, "nonce": self.nonce}


class Ledger:
    """Mutable ledger state with an immutable snapshot method."""

    def __init__(self, accounts: Mapping[str, Account] | None = None) -> None:
        self.accounts: dict[str, Account] = {}
        if accounts:
            for key, value in accounts.items():
                self.accounts[_account(key)] = Account(
                    balance=int(value.balance), nonce=int(value.nonce))

    def clone(self) -> "Ledger":
        return Ledger(self.accounts)

    def balance(self, account: str) -> int:
        return self.accounts.get(_account(account), Account()).balance

    def nonce(self, account: str) -> int:
        return self.accounts.get(_account(account), Account()).nonce

    def credit(self, account: str, amount: int) -> None:
        """Trusted genesis/faucet primitive; not a transaction type."""
        address = _account(account)
        value = _amount(amount)
        current = self.accounts.get(address, Account())
        if current.balance + value > MAX_BALANCE:
            raise LedgerError("balance overflow")
        self.accounts[address] = Account(current.balance + value, current.nonce)

    def root(self) -> bytes:
        if not self.accounts:
            return EMPTY_LEDGER_ROOT
        items = []
        for account in sorted(self.accounts):
            state = self.accounts[account]
            if state.balance < 0 or state.nonce < 0:
                raise LedgerError("negative account state")
            items.append(canonical.canonical_json({
                "domain": "yuki-consensus-account/v1",
                "account": account,
                "balance": state.balance,
                "nonce": state.nonce,
            }))
        return merkle.root_of_data(items)

    def root_hex(self) -> str:
        return self.root().hex()

    def apply(self, tx: Transaction) -> None:
        if tx.tx_type != "TRANSFER":
            raise LedgerError(f"unsupported transaction type: {tx.tx_type}")
        payload = tx.payload
        if "to" not in payload or "amount" not in payload:
            raise LedgerError("TRANSFER requires to and amount")
        recipient = _account(payload["to"], "to")
        amount = _amount(payload["amount"])
        sender = _account(tx.sender, "sender")
        if sender == recipient:
            raise LedgerError("self-transfer is not allowed")
        account = self.accounts.get(sender)
        if account is None:
            raise LedgerError("sender account does not exist")
        if tx.nonce != account.nonce:
            raise LedgerError(
                f"nonce mismatch: expected {account.nonce}, got {tx.nonce}")
        if account.balance < amount:
            raise LedgerError("insufficient balance")
        receiver = self.accounts.get(recipient, Account())
        if receiver.balance + amount > MAX_BALANCE:
            raise LedgerError("balance overflow")
        self.accounts[sender] = Account(account.balance - amount, account.nonce + 1)
        self.accounts[recipient] = Account(
            receiver.balance + amount, receiver.nonce)

    def apply_all(self, transactions: Iterable[Transaction]) -> None:
        for tx in transactions:
            self.apply(tx)
