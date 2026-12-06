"""Reward fairness: class quotas, concave shares and entity caps.

The whitepaper fixes the daily emission and splits it by contribution share.
That alone is linear in hashrate: a card 7.5x faster earns 7.5x more.  This
module keeps the fixed pot and changes only *how shares are computed*:

1. ``alpha`` < 1 makes the token->share map concave, so speed still pays but
   sublinearly.
2. Class quotas reserve a fraction of the pot for consumer / mid / datacenter
   hardware before shares are computed inside each class.
3. ``entity_cap`` bounds any single account; excess is **unissued**, never
   redistributed (matching §14.3's rule that ineligible shares are not spread).

Everything is exact Decimal arithmetic and floors to 8 decimals.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from typing import Iterable

from . import units

CONSUMER = "consumer"
MID = "mid"
DATACENTER = "datacenter"
DEVICE_CLASSES = (CONSUMER, MID, DATACENTER)


class FairnessError(ValueError):
    pass


@dataclass(frozen=True)
class Contribution:
    account: bytes
    device_class: str
    tokens: int

    def __post_init__(self) -> None:
        canonical_fixed(self.account)
        if self.device_class not in DEVICE_CLASSES:
            raise FairnessError(f"unknown device class: {self.device_class!r}")
        if self.tokens <= 0:
            raise FairnessError("tokens must be positive")


def canonical_fixed(account: bytes) -> None:
    if not isinstance(account, (bytes, bytearray)) or len(account) != 32:
        raise FairnessError("account must be 32 bytes")


@dataclass(frozen=True)
class FairnessPolicy:
    alpha: Decimal = Decimal("1")
    class_split: bool = True
    class_quota: dict = None  # type: ignore[assignment]
    entity_cap: Decimal = Decimal("0.2")

    def __post_init__(self) -> None:
        object.__setattr__(self, "alpha", units.as_decimal(self.alpha))
        object.__setattr__(self, "entity_cap", units.as_decimal(self.entity_cap))
        quota = self.class_quota or {CONSUMER: Decimal("1"), MID: Decimal("0"), DATACENTER: Decimal("0")}
        normalised = {cls: units.as_decimal(value) for cls, value in quota.items()}
        if set(normalised) != set(DEVICE_CLASSES):
            raise FairnessError(f"quota must define exactly {DEVICE_CLASSES}")
        if sum(normalised.values()) != Decimal(1):
            raise FairnessError("class quotas must sum to 1")
        object.__setattr__(self, "class_quota", normalised)
        if not (Decimal("0") < self.alpha <= Decimal("1")):
            raise FairnessError("alpha must be in (0, 1]")
        if not (Decimal("0") < self.entity_cap <= Decimal("1")):
            raise FairnessError("entity_cap must be in (0, 1]")


@dataclass
class FairnessResult:
    day_cap: Decimal
    payouts: dict[bytes, Decimal]
    by_class: dict[str, Decimal]
    unissued: Decimal
    metrics: dict


def _share_weight(tokens: int, alpha: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = units.PRECISION
        if alpha == 1:
            return Decimal(tokens)
        return Decimal(tokens) ** alpha


def allocate(day_cap: Decimal, contributions: Iterable[Contribution], policy: FairnessPolicy) -> FairnessResult:
    cap = units.floor8(units.parse(day_cap, field="day_cap"))
    items = list(contributions)
    if not items:
        return FairnessResult(cap, {}, {cls: units.ZERO for cls in DEVICE_CLASSES}, cap, {"gini": 0.0, "top_share": 0.0})

    weights = {item.account: _share_weight(item.tokens, policy.alpha) for item in items}
    payouts: dict[bytes, Decimal] = {}
    by_class = {cls: units.ZERO for cls in DEVICE_CLASSES}

    if policy.class_split:
        groups = [(cls, [item for item in items if item.device_class == cls]) for cls in DEVICE_CLASSES]
    else:
        # Single pool: every device competes on the same weights.  This is the
        # baseline the quota schemes are compared against.
        groups = [(CONSUMER, items)]

    for device_class, members in groups:
        if not members:
            continue
        pool = cap if not policy.class_split else units.floor8(cap * policy.class_quota[device_class])
        total = sum(weights[item.account] for item in members)
        if total == 0:
            continue
        for item in members:
            amount = units.floor8(pool * weights[item.account] / total)
            payouts[item.account] = payouts.get(item.account, units.ZERO) + amount
            by_class[item.device_class] += amount

    limit = units.floor8(cap * policy.entity_cap)
    for account, amount in list(payouts.items()):
        if amount > limit:
            payouts[account] = limit
    paid = sum(payouts.values(), units.ZERO)
    unissued = cap - paid

    values = sorted(payouts.values())
    count = len(values)
    if count and sum(values) > 0:
        cumulative = units.ZERO
        acc = units.ZERO
        for index, value in enumerate(values, start=1):
            acc += value * index
        gini = float((Decimal(2) * acc / (Decimal(count) * sum(values))) - (Decimal(count + 1) / Decimal(count)))
    else:
        gini = 0.0
    top = max(payouts.values()) if payouts else units.ZERO
    metrics = {
        "gini": round(gini, 4),
        "top_share": round(float(top / cap), 4) if cap else 0.0,
        "unissued_share": round(float(unissued / cap), 4) if cap else 0.0,
        "class_share": {
            cls: round(float(amount / cap), 4) if cap else 0.0 for cls, amount in by_class.items()
        },
    }
    return FairnessResult(cap, payouts, by_class, unissued, metrics)
