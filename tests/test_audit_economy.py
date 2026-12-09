"""Audit units, junior/senior shares and deterministic pairing."""
from __future__ import annotations

from decimal import Decimal

import pytest

from yuki.audit_economy import (
    AUDIT_DIVISOR,
    AuditError,
    assign_pair,
    audit_cu,
    junior_share,
    split_audit_payment,
)


def test_audit_cu_uses_the_versioned_divisor():
    assert audit_cu(Decimal("141")) == Decimal("2.238095238095")
    assert audit_cu(AUDIT_DIVISOR) == Decimal("1")
    assert audit_cu(0) == Decimal("0")
    with pytest.raises(AuditError):
        audit_cu(-1)


def test_junior_share_grows_with_accuracy_and_experience():
    assert junior_share(Decimal("1"), 0) == Decimal("0.2")
    assert junior_share(Decimal("1"), 25) == Decimal("0.5")
    assert junior_share(Decimal("1"), 50) == Decimal("0.8")
    assert junior_share(Decimal("0.9"), 50) == Decimal("0.74")
    assert junior_share(Decimal("0"), 50) == Decimal("0.2")


def test_split_payment_sums_to_the_price():
    junior, senior = split_audit_payment(Decimal("0.5"), Decimal("1"), 25)
    assert junior == Decimal("0.25")
    assert senior == Decimal("0.25")
    assert junior + senior == Decimal("0.5")


def test_pairing_is_deterministic_and_disjoint():
    first = assign_pair("work-1", ["j1", "j2"], ["s1", "s2"], seed=b"beacon")
    second = assign_pair("work-1", ["j1", "j2"], ["s1", "s2"], seed=b"beacon")
    assert first == second
    assert first[0] not in ("s1", "s2")


def test_pairing_shares_a_pool_without_false_starvation_and_excludes_worker():
    junior, senior = assign_pair("work-overlap", ["a", "b"], ["a", "b"], seed=b"beacon")
    assert {junior, senior} == {"a", "b"}

    junior, senior = assign_pair(
        "work-overlap-exclude", ["a", "b"], ["a", "b", "c"],
        seed=b"beacon", exclude=["c"])
    assert junior in {"a", "b"} and senior in {"a", "b"} and junior != senior


def test_pairing_needs_both_sides():
    with pytest.raises(AuditError, match="junior"):
        assign_pair("work-1", [], ["s1"])
    with pytest.raises(AuditError, match="senior"):
        assign_pair("work-1", ["j1"], [])
