"""YUKI issuance schedule (whitepaper Section 16.1-16.3).

The schedule is deliberately boring: a monthly geometric decay with a floor.
Boring is the point — every number here must be reproducible by an independent
implementer from the published parameters alone, so the whole module is pure
functions over a protocol month index.

    D(m) = max(1000 * 0.98 ** (m - 1), 50)          # daily gross cap
    m    = 1 + floor(d / 30)                        # d = 0 at activation

``D(m)`` is the *gross* cap: it includes the 1% protocol fee, and it is shared
across contribution pools.  Rounding to eight decimals happens at settlement,
not here; keeping the cap exact lets the cumulative totals reproduce the
whitepaper's Table 7.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext

from .units import PRECISION, ZERO, floor8, format_yuki

PROTOCOL_MONTH_DAYS = 30
INITIAL_DAILY_CAP = Decimal("1000")
MONTHLY_DECAY = Decimal("0.98")
TAIL_DAILY_CAP = Decimal("50")
SCHEDULE_MONTHS = 181
SCHEDULE_DAYS = SCHEDULE_MONTHS * PROTOCOL_MONTH_DAYS  # 5,430
TREASURY_FEE_RATE = Decimal("0.009")
FOUNDER_FEE_RATE = Decimal("0.001")
PROTOCOL_FEE_RATE = TREASURY_FEE_RATE + FOUNDER_FEE_RATE  # 0.01
AUDIT_FEE_RATE = Decimal("0.01")
NEW_ACCOUNT_SURCHARGE_RATE = Decimal("0.04")
USER_SHARE = Decimal("0.98")  # retained for older callers; work share is 1 - protocol - audit

# v5 BFT fee split: share of block fees going to validators (voters) collectively.
# The coordinator (proposer) keeps 1 - VOTER_FEE_SHARE.  When there are no
# validators (single-producer / v4 mode) this constant is not used.
VOTER_FEE_SHARE = Decimal("0.20")


#: Zero-premine genesis.  No YUKI exists at block 0.
GENESIS_ALLOCATION = Decimal("0")
#: Theoretical upper bound of contribution issuance over 181 protocol months.
#: Exact value (prec=50): 1474077.5185048655992608861844159174879769743190500
#: Whitepaper v0.8 Table 6 cites 1,474,077.51850486 (8-dp floor of the exact value).
#: This constant is the 8-decimal-place ceiling, which is the tightest valid upper bound
#: at that precision and matches the whitepaper figure to 8 significant decimal places.
CONTRIBUTION_UPPER_BOUND = Decimal("1474077.51850487")
#: Reference total supply upper bound without burns.  With zero premine this is
#: the contribution bound only; there is no genesis term.
TOTAL_SUPPLY_UPPER_BOUND = CONTRIBUTION_UPPER_BOUND


class ScheduleError(ValueError):
    pass


def protocol_month(day_index: int) -> int:
    """Protocol month for a zero-based settlement day (activation is day 0)."""
    if not isinstance(day_index, int) or isinstance(day_index, bool):
        raise ScheduleError("day index must be an integer")
    if day_index < 0:
        raise ScheduleError("day index must not be negative")
    return 1 + day_index // PROTOCOL_MONTH_DAYS


def day_index(month: int) -> int:
    """First settlement day of a protocol month."""
    _check_month(month)
    return (month - 1) * PROTOCOL_MONTH_DAYS


def _check_month(month: int) -> None:
    if not isinstance(month, int) or isinstance(month, bool):
        raise ScheduleError("protocol month must be an integer")
    if month < 1:
        raise ScheduleError(f"protocol month starts at 1, got {month}")
    if month > SCHEDULE_MONTHS:
        raise ScheduleError(
            f"protocol month {month} is past the {SCHEDULE_MONTHS}-month published schedule; "
            "tail issuance continues, use tail_daily_cap()"
        )


def daily_cap_exact(month: int) -> Decimal:
    """Exact (unrounded) daily gross cap ``D(m)``."""
    _check_month(month)
    with localcontext() as ctx:
        ctx.prec = PRECISION
        decaying = INITIAL_DAILY_CAP * (MONTHLY_DECAY ** (month - 1))
    return max(decaying, TAIL_DAILY_CAP)


def daily_cap(month: int) -> Decimal:
    """Daily gross cap rounded down to eight decimals (settlement view)."""
    return floor8(daily_cap_exact(month))


def tail_daily_cap() -> Decimal:
    """Daily cap after the published schedule ends (perpetual tail issuance)."""
    return TAIL_DAILY_CAP


def monthly_cap_exact(month: int) -> Decimal:
    _check_month(month)
    with localcontext() as ctx:
        ctx.prec = PRECISION
        return daily_cap_exact(month) * PROTOCOL_MONTH_DAYS


def monthly_cap(month: int) -> Decimal:
    """Monthly cap as printed in Table 7 (30 * exact daily cap)."""
    return floor8(monthly_cap_exact(month))


def cumulative_cap_exact(through_month: int) -> Decimal:
    """Sum of 30-day caps for protocol months 1..``through_month``."""
    _check_month(through_month)
    with localcontext() as ctx:
        ctx.prec = PRECISION
        total = ZERO
        for month in range(1, through_month + 1):
            total += daily_cap_exact(month) * PROTOCOL_MONTH_DAYS
    return total


def cumulative_cap(through_month: int) -> Decimal:
    return floor8(cumulative_cap_exact(through_month))


def total_scheduled_cap() -> Decimal:
    """Cumulative cap over the full 181-month schedule."""
    return cumulative_cap(SCHEDULE_MONTHS)


def cap_for_day(day: int) -> Decimal:
    """Daily gross cap for a settlement day index (tail behaviour after 5,430)."""
    if day < 0:
        raise ScheduleError("day index must not be negative")
    month = protocol_month(day)
    if month > SCHEDULE_MONTHS:
        return tail_daily_cap()
    return daily_cap(month)


def first_tail_month() -> int:
    """First protocol month in which the 50 YUKI floor binds (150)."""
    for month in range(1, SCHEDULE_MONTHS + 1):
        if daily_cap_exact(month) == TAIL_DAILY_CAP:
            return month
    raise ScheduleError("floor never binds within schedule")  # pragma: no cover


@dataclass(frozen=True)
class PoolShares:
    """Contribution-pool split of the daily cap (Section 14.2, 16.3).

    At L0 everything goes to training.  Once a separately accepted inference
    reward module takes effect, split 85/15 prospectively between the training and
    deployment pools (section 16A names the second pool "deployment"; the inference
    module is what activates it).  The split is a
    reward split, distinct from resource-time allocation.
    """

    training: Decimal = Decimal("1")
    deployment: Decimal = Decimal("0")

    def __post_init__(self) -> None:
        for name in ("training", "deployment"):
            value = getattr(self, name)
            if not isinstance(value, Decimal):
                raise ScheduleError(f"{name} share must be a Decimal")
            if value < ZERO or value > Decimal("1"):
                raise ScheduleError(f"{name} share out of range: {value}")
        if self.training + self.deployment != Decimal("1"):
            raise ScheduleError(
                "pool shares must sum to exactly 1, got "
                f"{self.training + self.deployment}"
            )

    @classmethod
    def l0(cls) -> "PoolShares":
        return cls(training=Decimal("1"), deployment=Decimal("0"))

    @classmethod
    def post_deployment(cls) -> "PoolShares":
        return cls(training=Decimal("0.85"), deployment=Decimal("0.15"))

    def share(self, pool: str) -> Decimal:
        try:
            return {"training": self.training, "deployment": self.deployment}[pool]
        except KeyError as exc:
            raise ScheduleError(f"unknown contribution pool: {pool!r}") from exc

    def gross_budget(self, day_cap: Decimal, pool: str) -> Decimal:
        """This pool's gross budget for a day cap, floored to 8 decimals."""
        with localcontext() as ctx:
            ctx.prec = PRECISION
            return floor8(day_cap * self.share(pool))


@dataclass(frozen=True)
class ScheduleMilestone:
    month: int
    daily_cap: Decimal
    monthly_cap: Decimal
    cumulative_cap: Decimal

    def as_row(self) -> tuple[str, str, str]:
        return (
            format_yuki(self.daily_cap),
            format_yuki(self.monthly_cap),
            format_yuki(self.cumulative_cap),
        )


def milestone(month: int) -> ScheduleMilestone:
    return ScheduleMilestone(
        month=month,
        daily_cap=daily_cap(month),
        monthly_cap=monthly_cap(month),
        cumulative_cap=cumulative_cap(month),
    )
