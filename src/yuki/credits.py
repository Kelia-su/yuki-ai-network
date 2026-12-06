"""Credits that become spendable only after N confirming blocks.

A payout is not a balance.  The block that settles a share can still be
reorganised, an audit may still be opened, and a delayed appeal may succeed - so
the design separates three quantities:

* **pending** - credited by a block, not spendable;
* **confirmed** - ``CONFIRMATIONS`` further blocks have been produced;
* **available** - confirmed minus what has been spent.

The ledger is intentionally dumb: it does not know about audits.  The pool is
responsible for crediting only audited-pass shares; this module only answers
"when does this amount actually belong to the account".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

from . import units

CONFIRMATIONS = 4


class CreditError(ValueError):
    pass


@dataclass
class Credit:
    account: bytes
    amount: Decimal
    block: int
    reason: str = ""
    confirmed_at: int | None = None
    reverted: bool = False

    @property
    def is_confirmed(self) -> bool:
        return self.confirmed_at is not None and not self.reverted


@dataclass
class CreditLedger:
    confirmations: int = CONFIRMATIONS
    _credits: list[Credit] = field(default_factory=list)
    _spent: dict[bytes, Decimal] = field(default_factory=dict)
    _height: int = -1

    def __post_init__(self) -> None:
        if self.confirmations < 1:
            raise CreditError("confirmations must be at least 1")

    # -- crediting ---------------------------------------------------------

    def advance(self, height: int) -> None:
        """Move to a block height, confirming whatever is old enough.

        Empty blocks still advance the chain, so this is separate from
        ``credit``: one block may carry several credits, and a block with no
        work still closes the confirmation window for earlier blocks.
        """
        if height != self._height + 1:
            raise CreditError(f"blocks advance one at a time: expected {self._height + 1}, got {height}")
        self._height = height
        self._refresh_confirmations()

    def credit(self, account: bytes, amount: Decimal, *, block: int | None = None, reason: str = "") -> Credit:
        account = bytes(account)
        if len(account) != 32:
            raise CreditError("account must be 32 bytes")
        value = units.floor8(units.parse(amount, field="credit"))
        if value <= units.ZERO:
            raise CreditError("credit must be positive")
        if block is not None and block != self._height:
            raise CreditError(f"credits belong to the current block {self._height}, got {block}")
        if self._height < 0:
            raise CreditError("advance to a block before crediting")
        item = Credit(account=account, amount=value, block=self._height, reason=reason)
        self._credits.append(item)
        return item

    def _refresh_confirmations(self) -> None:
        """Recompute confirmation from the current height for every credit.

        A reorganisation shortens the chain, so a credit that was confirmed can
        fall back below the threshold.  Recomputing (instead of only setting)
        makes the direction irrelevant: height is the single source of truth.
        """
        for item in self._credits:
            if item.reverted:
                item.confirmed_at = None
                continue
            if self._height - item.block >= self.confirmations:
                item.confirmed_at = item.block + self.confirmations
            else:
                item.confirmed_at = None

    # -- balances ----------------------------------------------------------

    def pending(self, account: bytes) -> Decimal:
        total = units.ZERO
        for item in self._credits:
            if item.account == bytes(account) and not item.is_confirmed and not item.reverted:
                total += item.amount
        return total

    def confirmed(self, account: bytes) -> Decimal:
        total = units.ZERO
        for item in self._credits:
            if item.account == bytes(account) and item.is_confirmed:
                total += item.amount
        return total

    def available(self, account: bytes) -> Decimal:
        return self.confirmed(account) - self._spent.get(bytes(account), units.ZERO)

    def spend(self, account: bytes, amount: Decimal) -> Decimal:
        value = units.floor8(units.parse(amount, field="spend"))
        if value > self.available(account):
            raise CreditError(
                f"available {units.format_amount(self.available(account))} < {units.format_amount(value)}"
            )
        self._spent[bytes(account)] = self._spent.get(bytes(account), units.ZERO) + value
        return value

    # -- reorg -------------------------------------------------------------

    def revert_from(self, block: int) -> list[Credit]:
        """Drop credits from blocks at or after ``block`` (reorganisation)."""
        if block < 0:
            raise CreditError("block must not be negative")
        reverted = []
        for item in self._credits:
            if item.block >= block and not item.reverted:
                item.reverted = True
                item.confirmed_at = None
                reverted.append(item)
        self._height = min(self._height, block - 1)
        self._refresh_confirmations()
        return reverted

    def height(self) -> int:
        return self._height

    def explanation(self, account: bytes) -> dict:
        return {
            "pending": units.format_amount(self.pending(account)),
            "confirmed": units.format_amount(self.confirmed(account)),
            "spent": units.format_amount(self._spent.get(bytes(account), units.ZERO)),
            "available": units.format_amount(self.available(account)),
            "confirmations_required": self.confirmations,
            "height": self._height,
        }
