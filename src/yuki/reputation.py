"""Credit-based deterrence: escrowed rewards and a decaying penalty instead of a bond.

The bond design requires a new miner to hold YUKI before earning any, which turns a
community network into a club of existing holders.  This module implements the
alternative that was requested:

* a reward is **held for a few blocks** after settlement, so a fraud found inside that
  window can still be taken back;
* a proven fraud also **reduces future rewards** by a factor: 0.9 for the first offence,
  0.9 * 0.9 for the second, and so on;
* the withheld part goes to a **reward pool** that pays challengers;
* the account recovers one penalty level after ``RECOVERY_BLOCKS`` consecutive blocks of
  clean work.

It is deliberately not a complete security argument.  Two limits are recorded in
``docs/credit-reputation.md`` and must be handled by the caller:

1. the hold window must cover the time in which fraud can still be discovered; the
   whitepaper's appeal window is seven days while block heights advance much faster;
2. an attacker who plans to abandon the account does not care about future multipliers,
   so the **total held amount per account must be capped** (``EscrowBook.exposure``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

from . import units

HOLD_BLOCKS = 5
PENALTY_FACTOR = Decimal("0.9")
RECOVERY_BLOCKS = 700
FLOOR_MULTIPLIER = Decimal("0.1")


class ReputationError(ValueError):
    pass


def _quantize(value: Decimal) -> Decimal:
    return units.floor_amount(value)


@dataclass
class Reputation:
    """Penalty levels and the clean-work counter that removes them."""

    strikes: int = 0
    good_blocks: int = 0

    def __post_init__(self) -> None:
        if self.strikes < 0 or self.good_blocks < 0:
            raise ReputationError("strikes and good_blocks must not be negative")

    def multiplier(self) -> Decimal:
        """0.9 ** strikes, never below ``FLOOR_MULTIPLIER``."""
        if self.strikes == 0:
            return Decimal("1")
        value = PENALTY_FACTOR ** self.strikes
        return max(FLOOR_MULTIPLIER, _quantize(value))

    def penalize(self) -> int:
        """Record a proven fraud and return the new strike count."""
        self.strikes += 1
        self.good_blocks = 0
        return self.strikes

    def record_good_block(self) -> bool:
        """Advance clean work by one block; True if a strike was removed."""
        if self.strikes == 0:
            self.good_blocks = 0
            return False
        self.good_blocks += 1
        if self.good_blocks >= RECOVERY_BLOCKS:
            self.strikes -= 1
            self.good_blocks = 0
            return True
        return False

    def to_dict(self) -> dict:
        return {"strikes": self.strikes, "good_blocks": self.good_blocks,
                "multiplier": str(self.multiplier())}

    @classmethod
    def from_dict(cls, data: dict) -> "Reputation":
        return cls(strikes=int(data.get("strikes", 0)),
                   good_blocks=int(data.get("good_blocks", 0)))


def split_reward(base: Decimal, reputation: Reputation) -> tuple[Decimal, Decimal]:
    """Split a gross reward into (paid now, withheld to the pool)."""
    value = _quantize(units.parse(base, field="reward"))
    if value <= units.ZERO:
        raise ReputationError("reward must be positive")
    paid = _quantize(value * reputation.multiplier())
    withheld = value - paid
    return paid, withheld


@dataclass
class Escrow:
    work_id: str
    account: bytes
    amount: Decimal
    block: int
    unlock_block: int
    status: str = "held"          # held | released | slashed


@dataclass
class EscrowBook:
    """Holds rewards until the challenge window has passed, or slashes them.

    ``mature`` releases everything whose unlock height has been reached; a challenge
    that is still open must be resolved before the caller releases that work, which is
    why ``release`` takes a work id rather than relying only on height.
    """

    hold_blocks: int = HOLD_BLOCKS
    _entries: dict[str, Escrow] = field(default_factory=dict)
    _slashed_total: Decimal = units.ZERO

    def __post_init__(self) -> None:
        if self.hold_blocks < 1:
            raise ReputationError("hold_blocks must be at least 1")

    def hold(self, account: bytes, work_id: str, amount: Decimal,
             block: int) -> Escrow:
        account = bytes(account)
        if len(account) != 32:
            raise ReputationError("account must be 32 bytes")
        if work_id in self._entries:
            raise ReputationError(f"work {work_id!r} already has an entry")
        value = _quantize(units.parse(amount, field="escrow"))
        if value <= units.ZERO:
            raise ReputationError("escrow amount must be positive")
        entry = Escrow(work_id=work_id, account=account, amount=value, block=int(block),
                       unlock_block=int(block) + self.hold_blocks)
        self._entries[work_id] = entry
        return entry

    def exposure(self, account: bytes) -> Decimal:
        """Total still held for an account, the bound on a one-shot attack."""
        total = units.ZERO
        for entry in self._entries.values():
            if entry.account == bytes(account) and entry.status == "held":
                total += entry.amount
        return total

    def mature(self, height: int) -> list[Escrow]:
        released = []
        for entry in self._entries.values():
            if entry.status == "held" and height >= entry.unlock_block:
                entry.status = "released"
                released.append(entry)
        return released

    def release(self, work_id: str, height: int) -> Escrow:
        entry = self._entries.get(work_id)
        if entry is None:
            raise ReputationError("unknown work")
        if entry.status != "held":
            raise ReputationError(f"work is {entry.status}, not held")
        if height < entry.unlock_block:
            raise ReputationError(
                f"work unlocks at block {entry.unlock_block}, current {height}")
        entry.status = "released"
        return entry

    def slash(self, work_id: str) -> Decimal:
        """Move a held reward to the challenger pool.  Only a held entry can be slashed.

        A released entry cannot be clawed back - that is the reason the hold window has
        to cover the discovery window, and why the caller must keep the exposure bounded.
        """
        entry = self._entries.get(work_id)
        if entry is None:
            raise ReputationError("unknown work")
        if entry.status != "held":
            raise ReputationError(f"work is {entry.status}, not held")
        entry.status = "slashed"
        self._slashed_total += entry.amount
        return entry.amount

    def pool(self) -> Decimal:
        return self._slashed_total

    def claim(self, amount: Decimal) -> Decimal:
        value = _quantize(units.parse(amount, field="claim"))
        if value <= units.ZERO:
            raise ReputationError("claim must be positive")
        if value > self._slashed_total:
            raise ReputationError(
                f"pool {units.format_amount(self._slashed_total)} < claim "
                f"{units.format_amount(value)}")
        self._slashed_total -= value
        return value

    def entry(self, work_id: str) -> Escrow | None:
        return self._entries.get(work_id)
