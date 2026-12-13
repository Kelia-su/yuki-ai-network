"""Tests for src/yuki/fairness.py"""
import sys
sys.path.insert(0, "src")

from decimal import Decimal
import pytest
from yuki.fairness import (
    CONSUMER, MID, DATACENTER,
    Contribution, FairnessPolicy, FairnessResult, FairnessError, allocate,
)
from yuki import units

CAP = Decimal("1000")
ACCT = [bytes([i] * 32) for i in range(1, 10)]

def _policy(**kw):
    return FairnessPolicy(**kw)

def _contrib(idx, device_class=CONSUMER, tokens=100):
    return Contribution(account=ACCT[idx], device_class=device_class, tokens=tokens)


def test_no_contributions_unissued_equals_cap():
    result = allocate(CAP, [], _policy())
    assert result.unissued == CAP
    assert result.payouts == {}


def test_five_equal_consumer_contributors_each_get_one_fifth():
    # Default policy: all consumer quota = 1.0, entity_cap = 0.2
    contribs = [_contrib(i) for i in range(5)]
    result = allocate(CAP, contribs, _policy())
    for acct, payout in result.payouts.items():
        # entity_cap is 0.2 * 1000 = 200; each should get exactly 200
        assert payout == units.floor8(CAP / 5)


def test_alpha_concave_doubling_tokens_does_not_double_reward():
    policy = _policy(
        alpha=Decimal("0.5"),
        class_quota={CONSUMER: Decimal("1"), MID: Decimal("0"), DATACENTER: Decimal("0")},
        entity_cap=Decimal("1"),
    )
    c1 = Contribution(account=ACCT[0], device_class=CONSUMER, tokens=100)
    c2 = Contribution(account=ACCT[1], device_class=CONSUMER, tokens=200)
    result = allocate(CAP, [c1, c2], policy)
    r1 = result.payouts[ACCT[0]]
    r2 = result.payouts[ACCT[1]]
    # With alpha=0.5, weight is sqrt(tokens). sqrt(200)/sqrt(100) = sqrt(2) ≈ 1.414
    # So r2/r1 ≈ 1.414, NOT 2.0
    assert r2 < r1 * 2, f"Expected concave payouts, got r1={r1} r2={r2}"
    assert r2 > r1, "Higher tokens should still earn more"


def test_entity_cap_applied():
    # One dominant contributor with 90% of tokens, entity_cap=0.1
    policy = _policy(
        entity_cap=Decimal("0.1"),
        class_quota={CONSUMER: Decimal("1"), MID: Decimal("0"), DATACENTER: Decimal("0")},
    )
    contribs = [
        Contribution(account=ACCT[0], device_class=CONSUMER, tokens=9000),
        Contribution(account=ACCT[1], device_class=CONSUMER, tokens=1000),
    ]
    result = allocate(CAP, contribs, policy)
    limit = units.floor8(CAP * Decimal("0.1"))
    assert result.payouts[ACCT[0]] == limit


def test_class_quota_separates_pools():
    # CONSUMER gets 50%, MID gets 50% of cap
    policy = _policy(
        class_quota={CONSUMER: Decimal("0.5"), MID: Decimal("0.5"), DATACENTER: Decimal("0")},
        entity_cap=Decimal("1"),
    )
    c_consumer = Contribution(account=ACCT[0], device_class=CONSUMER, tokens=100)
    c_mid = Contribution(account=ACCT[1], device_class=MID, tokens=100)
    result = allocate(CAP, [c_consumer, c_mid], policy)
    # Each gets their full half-pool (500 each), entity_cap=1 so no cap hit
    expected = units.floor8(CAP * Decimal("0.5"))
    assert result.payouts[ACCT[0]] == expected
    assert result.payouts[ACCT[1]] == expected


def test_class_split_false_single_pool():
    # With class_split=False all devices compete together regardless of class
    policy = FairnessPolicy(
        alpha=Decimal("1"),
        class_split=False,
        class_quota={CONSUMER: Decimal("1"), MID: Decimal("0"), DATACENTER: Decimal("0")},
        entity_cap=Decimal("1"),
    )
    c1 = Contribution(account=ACCT[0], device_class=CONSUMER, tokens=100)
    c2 = Contribution(account=ACCT[1], device_class=DATACENTER, tokens=100)
    result = allocate(CAP, [c1, c2], policy)
    # Equal tokens → equal payouts
    assert result.payouts[ACCT[0]] == result.payouts[ACCT[1]]


def test_gini_is_float_in_unit_interval():
    contribs = [_contrib(i, tokens=10 * (i + 1)) for i in range(5)]
    result = allocate(CAP, contribs, _policy(entity_cap=Decimal("1")))
    assert isinstance(result.metrics["gini"], float)
    assert 0.0 <= result.metrics["gini"] <= 1.0


def test_unissued_equals_cap_minus_sum_payouts():
    contribs = [_contrib(i) for i in range(3)]
    result = allocate(CAP, contribs, _policy())
    assert result.unissued == result.day_cap - sum(result.payouts.values(), units.ZERO)


def test_decimal_exactness_sum_plus_unissued_equals_cap():
    contribs = [_contrib(i, tokens=100 + i * 7) for i in range(4)]
    result = allocate(CAP, contribs, _policy(entity_cap=Decimal("1")))
    total = sum(result.payouts.values(), units.ZERO) + result.unissued
    assert total == result.day_cap


def test_invalid_device_class_raises():
    with pytest.raises(FairnessError, match="unknown device class"):
        Contribution(account=ACCT[0], device_class="quantum", tokens=100)


def test_alpha_out_of_range_raises():
    with pytest.raises(FairnessError, match="alpha"):
        FairnessPolicy(alpha=Decimal("0"))


def test_entity_cap_out_of_range_raises():
    with pytest.raises(FairnessError, match="entity_cap"):
        FairnessPolicy(entity_cap=Decimal("1.1"))
