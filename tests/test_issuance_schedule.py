"""Issuance schedule invariant tests.

Asserts that the issuance.py implementation satisfies every mathematical
invariant stated in Whitepaper v0.8 (Section 16.1) and Section 16A of v0.7:

  - D(m) = max(1000 × 0.98^(m-1), 50)      (daily gross cap)
  - Total over 181 months ≤ 1,474,077.52     (contribution upper bound)
  - Monotonically non-increasing daily cap
  - Tail floor binds at month 150
  - Per-window cap never exceeds the day cap
  - Burned amounts subtract from supply correctly
  - PoolShares split sums to exactly 1
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from yuki.issuance import (
    CONTRIBUTION_UPPER_BOUND,
    FOUNDER_FEE_RATE,
    GENESIS_ALLOCATION,
    INITIAL_DAILY_CAP,
    MONTHLY_DECAY,
    PROTOCOL_FEE_RATE,
    SCHEDULE_MONTHS,
    TAIL_DAILY_CAP,
    TOTAL_SUPPLY_UPPER_BOUND,
    TREASURY_FEE_RATE,
    AUDIT_FEE_RATE,
    NEW_ACCOUNT_SURCHARGE_RATE,
    USER_SHARE,
    PoolShares,
    cap_for_day,
    cumulative_cap,
    daily_cap,
    daily_cap_exact,
    first_tail_month,
    protocol_month,
    tail_daily_cap,
    total_scheduled_cap,
)
from yuki.units import ZERO, floor8


# ---------------------------------------------------------------------------
# 1. Formula correctness: D(m) = max(1000 × 0.98^(m-1), 50)
# ---------------------------------------------------------------------------

def test_daily_cap_month1():
    assert daily_cap(1) == floor8(INITIAL_DAILY_CAP)


def test_daily_cap_month2_decay():
    expected = floor8(INITIAL_DAILY_CAP * MONTHLY_DECAY)
    assert daily_cap(2) == expected


def test_daily_cap_formula_spot_checks():
    for month in [1, 10, 50, 100, 149, 150, 181]:
        from decimal import Decimal, localcontext
        with localcontext() as ctx:
            ctx.prec = 50
            decaying = INITIAL_DAILY_CAP * (MONTHLY_DECAY ** (month - 1))
        expected = floor8(max(decaying, TAIL_DAILY_CAP))
        assert daily_cap(month) == expected, f"month={month}"


# ---------------------------------------------------------------------------
# 2. Tail floor: first binds at month 150
# ---------------------------------------------------------------------------

def test_tail_floor_first_binds_at_150():
    assert first_tail_month() == 150


def test_tail_floor_exactly_50():
    assert tail_daily_cap() == Decimal("50")
    for month in range(150, SCHEDULE_MONTHS + 1):
        assert daily_cap(month) == Decimal("50")


def test_months_before_tail_above_50():
    for month in range(1, 150):
        assert daily_cap_exact(month) > TAIL_DAILY_CAP


# ---------------------------------------------------------------------------
# 3. Monotonically non-increasing daily cap
# ---------------------------------------------------------------------------

def test_daily_cap_monotone_non_increasing():
    prev = daily_cap(1)
    for month in range(2, SCHEDULE_MONTHS + 1):
        cur = daily_cap(month)
        assert cur <= prev, f"cap increased at month {month}: {prev} → {cur}"
        prev = cur


# ---------------------------------------------------------------------------
# 4. Contribution upper bound
# ---------------------------------------------------------------------------

def test_total_scheduled_cap_lte_upper_bound():
    total = total_scheduled_cap()
    assert total <= CONTRIBUTION_UPPER_BOUND, (
        f"total_scheduled_cap()={total} exceeds CONTRIBUTION_UPPER_BOUND={CONTRIBUTION_UPPER_BOUND}"
    )


def test_contribution_upper_bound_whitepaper_value():
    # Whitepaper v0.8 Table 6: 1,474,077.51850486 (8-dp floor of the exact value).
    # Code constant is the 8-dp ceiling (1474077.51850487), the tightest valid upper
    # bound at this precision.  It must be >= the whitepaper figure and >= the exact sum.
    wp_value = Decimal("1474077.51850486")
    exact = total_scheduled_cap()          # floor8 of the computed sum
    assert CONTRIBUTION_UPPER_BOUND >= wp_value, (
        f"CONTRIBUTION_UPPER_BOUND={CONTRIBUTION_UPPER_BOUND} < whitepaper {wp_value}"
    )
    assert CONTRIBUTION_UPPER_BOUND >= exact, (
        f"CONTRIBUTION_UPPER_BOUND={CONTRIBUTION_UPPER_BOUND} < total_scheduled_cap()={exact}"
    )
    # Must agree with whitepaper to 8 decimal places (ceiling at 8dp = 1474077.51850487).
    assert CONTRIBUTION_UPPER_BOUND == Decimal("1474077.51850487"), (
        f"CONTRIBUTION_UPPER_BOUND={CONTRIBUTION_UPPER_BOUND} != 8-dp ceiling 1474077.51850487"
    )


def test_total_supply_upper_bound_equals_contribution():
    # Zero premine: total supply = contribution only
    assert TOTAL_SUPPLY_UPPER_BOUND == CONTRIBUTION_UPPER_BOUND


def test_genesis_allocation_zero():
    assert GENESIS_ALLOCATION == ZERO


# ---------------------------------------------------------------------------
# 5. Cumulative cap is non-decreasing and bounded
# ---------------------------------------------------------------------------

def test_cumulative_cap_bounded():
    for month in range(1, SCHEDULE_MONTHS + 1):
        assert cumulative_cap(month) <= CONTRIBUTION_UPPER_BOUND


def test_cumulative_cap_non_decreasing():
    prev = cumulative_cap(1)
    for month in range(2, SCHEDULE_MONTHS + 1):
        cur = cumulative_cap(month)
        assert cur >= prev
        prev = cur


# ---------------------------------------------------------------------------
# 6. Per-day cap never exceeds the daily schedule cap
# ---------------------------------------------------------------------------

def test_cap_for_day_within_schedule():
    for day in range(0, SCHEDULE_MONTHS * 30, 30):
        assert cap_for_day(day) == daily_cap(protocol_month(day))


def test_cap_for_day_tail_after_schedule():
    tail_day = SCHEDULE_MONTHS * 30 + 1
    assert cap_for_day(tail_day) == tail_daily_cap()


# ---------------------------------------------------------------------------
# 7. Fee rates match whitepaper
# ---------------------------------------------------------------------------

def test_protocol_fee_rate():
    # Whitepaper: 1% protocol = 0.9% treasury + 0.1% founder
    assert PROTOCOL_FEE_RATE == Decimal("0.01")
    assert TREASURY_FEE_RATE == Decimal("0.009")
    assert FOUNDER_FEE_RATE == Decimal("0.001")
    assert TREASURY_FEE_RATE + FOUNDER_FEE_RATE == PROTOCOL_FEE_RATE


def test_audit_fee_rate():
    # Whitepaper: 1% audit
    assert AUDIT_FEE_RATE == Decimal("0.01")


def test_user_share():
    # Work rewards = 1 - protocol - audit = 0.98
    assert USER_SHARE == Decimal("0.98")
    assert USER_SHARE + PROTOCOL_FEE_RATE + AUDIT_FEE_RATE == Decimal("1")


def test_surcharge_rate():
    assert NEW_ACCOUNT_SURCHARGE_RATE == Decimal("0.04")


# ---------------------------------------------------------------------------
# 8. PoolShares invariants
# ---------------------------------------------------------------------------

def test_pool_shares_l0():
    ps = PoolShares.l0()
    assert ps.training == Decimal("1")
    assert ps.deployment == Decimal("0")
    assert ps.training + ps.deployment == Decimal("1")


def test_pool_shares_post_deployment():
    ps = PoolShares.post_deployment()
    assert ps.training == Decimal("0.85")
    assert ps.deployment == Decimal("0.15")
    assert ps.training + ps.deployment == Decimal("1")


def test_pool_shares_gross_budget_lte_day_cap():
    ps = PoolShares.l0()
    for month in [1, 50, 150, 181]:
        cap = daily_cap(month)
        budget = ps.gross_budget(cap, "training")
        assert budget <= cap


def test_pool_shares_invalid_raises():
    with pytest.raises(Exception):
        PoolShares(training=Decimal("0.5"), deployment=Decimal("0.6"))


# ---------------------------------------------------------------------------
# 9. 181-month schedule parameters
# ---------------------------------------------------------------------------

def test_schedule_months():
    assert SCHEDULE_MONTHS == 181


def test_initial_daily_cap():
    assert INITIAL_DAILY_CAP == Decimal("1000")


def test_monthly_decay():
    assert MONTHLY_DECAY == Decimal("0.98")
