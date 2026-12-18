"""Issuance schedule, exact amounts and Merkle proofs.

The schedule tests are transcriptions of whitepaper Table 7.  They are the
cheapest possible guard against a well-meaning refactor changing who gets paid.
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from yuki import issuance, merkle, units
from yuki.units import AmountError

TABLE_7 = [
    # month, daily cap, monthly cap, cumulative cap
    (1, "1000.00", "30000.00", "30000.00"),
    (3, "960.40", "28812.00", "88212.00"),
    (6, "903.92", "27117.62", "171236.43"),
    (12, "800.73", "24021.94", "322924.91"),
    (24, "628.35", "18850.42", "576329.50"),
    (36, "493.07", "14792.24", "775180.31"),
    (60, "303.63", "9108.77", "1053670.29"),
    (120, "90.34", "2710.34", "1367193.19"),
    (150, "50.00", "1500.00", "1427577.52"),
    (181, "50.00", "1500.00", "1474077.52"),
]


@pytest.mark.parametrize("month, daily, monthly, cumulative", TABLE_7)
def test_table_7_schedule(month, daily, monthly, cumulative):
    assert issuance.milestone(month).as_row() == (daily, monthly, cumulative)


def test_total_scheduled_cap_matches_published_upper_bound():
    # 2-decimal display of the exact cumulative sum still rounds to 1474077.52.
    assert units.format_yuki(issuance.total_scheduled_cap(), places=2) == "1474077.52"
    # CONTRIBUTION_UPPER_BOUND is now the 8-dp ceiling of the exact sum (see D-1 in
    # issuance-audit.md); the constant is a strict upper bound, not the display string.
    assert issuance.CONTRIBUTION_UPPER_BOUND == Decimal("1474077.51850487")
    assert issuance.GENESIS_ALLOCATION == units.ZERO
    assert issuance.TOTAL_SUPPLY_UPPER_BOUND == issuance.CONTRIBUTION_UPPER_BOUND
    assert (
        issuance.GENESIS_ALLOCATION + issuance.CONTRIBUTION_UPPER_BOUND
        == issuance.TOTAL_SUPPLY_UPPER_BOUND
    )


def test_zero_premine_genesis_has_no_allocation():
    assert issuance.GENESIS_ALLOCATION == units.ZERO
    assert issuance.TOTAL_SUPPLY_UPPER_BOUND == issuance.CONTRIBUTION_UPPER_BOUND


def test_schedule_length():
    assert issuance.SCHEDULE_DAYS == 5430
    assert issuance.SCHEDULE_DAYS / 365 == pytest.approx(14.8767, abs=1e-4)


def test_tail_month_and_floor():
    assert issuance.first_tail_month() == 150
    # 149 months of decay are still above the floor, month 150 is clamped.
    assert issuance.daily_cap_exact(149) > issuance.TAIL_DAILY_CAP
    assert issuance.daily_cap_exact(150) == issuance.TAIL_DAILY_CAP
    assert issuance.daily_cap_exact(181) == issuance.TAIL_DAILY_CAP


def test_month_boundaries():
    assert issuance.protocol_month(0) == 1
    assert issuance.protocol_month(29) == 1
    assert issuance.protocol_month(30) == 2
    assert issuance.protocol_month(59) == 2
    assert issuance.protocol_month(60) == 3
    assert issuance.day_index(2) == 30


def test_cap_after_schedule_is_tail():
    assert issuance.cap_for_day(issuance.SCHEDULE_DAYS + 10) == Decimal("50")


def test_month_validation():
    with pytest.raises(issuance.ScheduleError):
        issuance.daily_cap(0)
    with pytest.raises(issuance.ScheduleError):
        issuance.daily_cap(182)


def test_pool_shares():
    l0 = issuance.PoolShares.l0()
    assert l0.gross_budget(Decimal("1000"), "training") == Decimal("1000")
    post = issuance.PoolShares.post_deployment()
    assert post.gross_budget(Decimal("1000"), "training") == Decimal("850")
    assert post.gross_budget(Decimal("1000"), "deployment") == Decimal("150")
    with pytest.raises(issuance.ScheduleError):
        issuance.PoolShares(training=Decimal("0.5"), deployment=Decimal("0.4"))
    with pytest.raises(issuance.ScheduleError):
        l0.gross_budget(Decimal("1"), "evaluation")


# --- units -----------------------------------------------------------------


def test_floor8_floors_and_never_rounds_up():
    assert units.floor8("0.999999999") == Decimal("0.999999999000")
    assert units.floor8("1.000000001") == Decimal("1.000000001000")
    assert units.floor8("2.5") == Decimal("2.5")


def test_display_rounding_is_not_settlement_rounding():
    assert units.format_yuki("628.347836", places=2) == "628.35"
    assert units.floor8("628.347836") == Decimal("628.34783600")


def test_rejects_excess_precision_and_floats():
    with pytest.raises(AmountError):
        units.parse("0.0000000000001")
    with pytest.raises(AmountError):
        units.parse(0.1)


def test_atomic_roundtrip():
    assert units.to_atomic("0.00000001") == 10_000
    assert units.from_atomic(1) == Decimal("0.000000000001")
    assert units.to_atomic(Decimal("1234.56789012")) == 1_234_567_890_120_000


# --- merkle ----------------------------------------------------------------


@pytest.mark.parametrize("size", list(range(1, 18)))
def test_every_proof_verifies(size):
    leaves = [f"leaf-{index}".encode() for index in range(size)]
    hashes = [merkle.leaf_hash(leaf) for leaf in leaves]
    root = merkle.root(hashes)
    for index, leaf in enumerate(leaves):
        path = merkle.audit_path(index, hashes)
        assert merkle.verify_inclusion(
            leaf, index=index, size=size, path=path, expected_root=root
        ), f"proof failed for leaf {index} of {size}"


def test_tampered_leaf_and_wrong_index_fail():
    leaves = [f"leaf-{index}".encode() for index in range(6)]
    hashes = [merkle.leaf_hash(leaf) for leaf in leaves]
    root = merkle.root(hashes)
    path = merkle.audit_path(2, hashes)
    assert not merkle.verify_inclusion(
        b"leaf-2-tampered", index=2, size=6, path=path, expected_root=root
    )
    assert not merkle.verify_inclusion(
        leaves[2], index=3, size=6, path=path, expected_root=root
    )
    assert not merkle.verify_inclusion(
        leaves[2], index=2, size=6, path=path[:-1], expected_root=root
    )


def test_leaf_and_node_domains_are_separated():
    assert merkle.leaf_hash(b"x") != merkle.node_hash(merkle.leaf_hash(b"x"), merkle.leaf_hash(b"x"))


def test_empty_tree_is_rejected():
    with pytest.raises(merkle.MerkleError):
        merkle.root([])
