"""Settlement math against whitepaper Table 9, plus freeze and idempotency rules."""

from __future__ import annotations

from decimal import Decimal

import pytest

from yuki import units
from yuki.issuance import PoolShares
from yuki.settlement import (
    ContributionEvent,
    DuplicateWorkUnit,
    ExecutionLedger,
    FreezeNotAllowed,
    ManifestExists,
    POOL_DEPLOYMENT,
    POOL_TRAINING,
    SettlementEngine,
    SettlementError,
    verify_manifest_digest,
)

from .conftest import fake_address


def build_engine(day: int, *, accounts: int, weight_each: int, pool: str = POOL_TRAINING) -> SettlementEngine:
    engine = SettlementEngine()
    for index in range(accounts):
        engine.add_event(
            ContributionEvent(
                event_id=f"e{index}",
                work_unit_id=f"w{index}",
                account=fake_address(index),
                pool=pool,
                weight=Decimal(weight_each),
                evidence_digest=bytes([index % 256]) * 32,
                settlement_day=day,
                accepted_height=10,
            )
        )
    engine.resolve_disputes(day)
    return engine


def freeze(engine: SettlementEngine, day: int, *, eligible=None, shares=None, current_day=None):
    return engine.freeze(
        day=day,
        pool=POOL_TRAINING,
        shares=shares or PoolShares.l0(),
        current_day=current_day if current_day is not None else day + 8,
        height=500,
        eligible=eligible if eligible is not None else [fake_address(i) for i in range(64)],
    )


# Table 9 scenarios D1, D2, D3, D4, D5, D6.
@pytest.mark.parametrize(
    "day, accounts, weight, expected_cap, expected_gross, expected_mine, expected_treasury",
    [
        (0, 10, 100, "1000", "1000", "98", "10"),          # D1
        (0, 50, 100, "1000", "1000", "19.6", "10"),        # D2
        (30, 10, 100, "980", "980", "96.04", "9.8"),       # D5
        (4470, 10, 100, "50", "50", "4.9", "0.5"),         # D6
    ],
)
def test_table_9_scenarios(day, accounts, weight, expected_cap, expected_gross, expected_mine, expected_treasury):
    engine = build_engine(day, accounts=accounts, weight_each=weight)
    manifest = freeze(engine, day)
    assert manifest.cap == Decimal(expected_cap)
    assert manifest.gross_budget == Decimal(expected_gross)
    assert manifest.entries[0].allocation == Decimal(expected_mine)
    assert manifest.treasury == Decimal(expected_treasury)
    assert manifest.unissued == units.ZERO


def test_founder_split_is_carved_from_the_protocol_fee():
    engine = SettlementEngine(
        fee_rate=Decimal("0.01"), audit_rate=Decimal("0.01"),
        founder_rate=Decimal("0.001"), surcharge_rate=Decimal("0"))
    account = fake_address(42)
    engine.add_event(ContributionEvent(
        "e-founder", "w-founder", account, POOL_TRAINING, Decimal("1"),
        b"f" * 32, 0, 10))
    engine.resolve_disputes(0)
    manifest = engine.freeze(
        day=0, pool=POOL_TRAINING, shares=PoolShares.l0(),
        current_day=8, height=500, eligible=[account],
        cap_override=Decimal("100"))
    assert manifest.entries[0].allocation == Decimal("98")
    assert manifest.treasury == Decimal("0.9")
    assert manifest.founder == Decimal("0.1")
    assert manifest.audit == Decimal("1")
    assert manifest.actual_issuance == Decimal("100")
    assert verify_manifest_digest(manifest)


def test_audit_fee_and_new_account_surcharge_split():
    """A new account pays 1% audit + 4% surcharge; a mature one pays 1%."""
    engine = SettlementEngine(fee_rate=Decimal("0.01"), audit_rate=Decimal("0.01"),
                              surcharge_rate=Decimal("0.04"))
    account = fake_address(42)
    engine.add_event(ContributionEvent(
        event_id="e-new", work_unit_id="w-new", account=account, pool=POOL_TRAINING,
        weight=Decimal("1"), evidence_digest=bytes([1]) * 32,
        settlement_day=0, accepted_height=10))
    engine.resolve_disputes(0)
    manifest = engine.freeze(
        day=0, pool=POOL_TRAINING, shares=PoolShares.l0(), current_day=8, height=500,
        eligible=[account], cap_override=Decimal("100"), surcharge_accounts=[account])
    assert manifest.entries[0].allocation == Decimal("94")
    assert manifest.treasury == Decimal("1")
    assert manifest.audit == Decimal("1")
    assert manifest.surcharge == Decimal("4")
    assert manifest.unissued == Decimal("0")
    assert manifest.actual_issuance == Decimal("100")

    mature = SettlementEngine(fee_rate=Decimal("0.01"), audit_rate=Decimal("0.01"),
                              surcharge_rate=Decimal("0.04"))
    mature.add_event(ContributionEvent(
        event_id="e-old", work_unit_id="w-old", account=account, pool=POOL_TRAINING,
        weight=Decimal("1"), evidence_digest=bytes([2]) * 32,
        settlement_day=0, accepted_height=10))
    mature.resolve_disputes(0)
    manifest = mature.freeze(
        day=0, pool=POOL_TRAINING, shares=PoolShares.l0(), current_day=8, height=500,
        eligible=[account], cap_override=Decimal("100"))
    assert manifest.entries[0].allocation == Decimal("98")
    assert manifest.treasury == Decimal("1")
    assert manifest.audit == Decimal("1")
    assert manifest.surcharge == Decimal("0")
    assert manifest.unissued == Decimal("0")


def test_d3_empty_pool_issues_nothing():
    engine = SettlementEngine()
    engine.resolve_disputes(0)
    manifest = freeze(engine, 0)
    assert manifest.actual_issuance == units.ZERO
    assert manifest.unissued == manifest.gross_budget


def test_d4_zero_weight_earns_zero_but_pool_still_issues():
    engine = build_engine(0, accounts=10, weight_each=100)
    manifest = freeze(engine, 0, eligible=[fake_address(0)])
    assert manifest.entries[0].allocation == Decimal("98")
    assert all(entry.allocation == units.ZERO for entry in manifest.entries[1:])
    # Ineligible shares stay unissued; they are not redistributed.
    assert manifest.user_total == Decimal("98")
    assert manifest.audit == Decimal("1")
    assert manifest.treasury == Decimal("1")
    assert manifest.unissued == Decimal("900")


def test_ineligible_accounts_stay_in_the_denominator():
    engine = build_engine(0, accounts=4, weight_each=100)
    manifest = freeze(engine, 0, eligible=[fake_address(0), fake_address(1)])
    assert [entry.allocation for entry in manifest.entries] == [
        Decimal("245"),
        Decimal("245"),
        units.ZERO,
        units.ZERO,
    ]
    assert manifest.user_total == Decimal("490")
    assert manifest.audit == Decimal("5")
    assert manifest.treasury == Decimal("5")
    assert manifest.unissued == Decimal("500")


def test_issuance_never_exceeds_the_pool_budget():
    for accounts, weight in [(1, 1), (7, 13), (99, 3), (3, 999999)]:
        engine = build_engine(0, accounts=accounts, weight_each=weight)
        manifest = freeze(engine, 0)
        assert manifest.actual_issuance <= manifest.gross_budget
        assert manifest.unissued >= units.ZERO
        assert manifest.user_total + manifest.treasury + manifest.audit + manifest.unissued == manifest.gross_budget


def test_every_recipient_has_a_valid_inclusion_proof():
    engine = build_engine(0, accounts=9, weight_each=37)
    manifest = freeze(engine, 0, eligible=[fake_address(i) for i in range(9)])
    assert len(manifest.entries) == 9
    for index in range(len(manifest.entries)):
        assert manifest.verify_entry(index)
    # A proof from another position must fail.
    assert not manifest.verify_entry(0, manifest.proof_for(1))


def test_manifest_digest_is_recomputable():
    engine = build_engine(0, accounts=5, weight_each=10)
    manifest = freeze(engine, 0)
    assert verify_manifest_digest(manifest)


def test_freeze_window_and_disputes():
    engine = build_engine(0, accounts=2, weight_each=10)
    with pytest.raises(FreezeNotAllowed):
        freeze(engine, 0, current_day=7)  # day ends at 1, + 7 days = 8
    assert freeze(engine, 0, current_day=8).day == 0


def test_unresolved_disputes_block_freezing():
    engine = SettlementEngine()
    engine.add_event(
        ContributionEvent("e", "w", fake_address(0), POOL_TRAINING, Decimal(1), b"d" * 32, 0, 0)
    )
    with pytest.raises(FreezeNotAllowed):
        freeze(engine, 0)


def test_duplicate_freeze_is_rejected():
    engine = build_engine(0, accounts=2, weight_each=10)
    freeze(engine, 0)
    with pytest.raises(ManifestExists):
        freeze(engine, 0)


def test_one_beneficiary_per_work_unit():
    engine = build_engine(0, accounts=1, weight_each=10)
    with pytest.raises(DuplicateWorkUnit):
        engine.add_event(
            ContributionEvent("other", "w0", fake_address(1), POOL_TRAINING, Decimal(10), b"x" * 32, 0, 0)
        )


def test_corrections_supersede_without_double_counting():
    engine = SettlementEngine()
    engine.add_event(
        ContributionEvent("e0", "w0", fake_address(0), POOL_TRAINING, Decimal(100), b"a" * 32, 0, 0)
    )
    engine.add_event(
        ContributionEvent("e1", "w1", fake_address(0), POOL_TRAINING, Decimal(100), b"b" * 32, 0, 0)
    )
    engine.correct("e0", weight=Decimal("300"), evidence_digest=b"c" * 32, accepted_height=5)
    engine.resolve_disputes(0)
    manifest = freeze(engine, 0, eligible=[fake_address(0)])
    assert manifest.denominator == Decimal("400")
    assert len(manifest.entries) == 2
    assert {entry.work_unit_id for entry in manifest.entries} == {"w0", "w1"}


def test_other_pool_is_not_skipped_when_training_is_empty():
    engine = SettlementEngine()
    engine.add_event(
        ContributionEvent("i0", "iw0", fake_address(1), POOL_DEPLOYMENT, Decimal(50), b"e" * 32, 0, 0)
    )
    engine.resolve_disputes(0)
    training = engine.freeze(
        day=0, pool=POOL_TRAINING, shares=PoolShares.post_deployment(),
        current_day=8, height=1, eligible=[fake_address(1)],
    )
    inference = engine.freeze(
        day=0, pool=POOL_DEPLOYMENT, shares=PoolShares.post_deployment(),
        current_day=8, height=1, eligible=[fake_address(1)],
    )
    assert training.user_total == units.ZERO
    assert inference.gross_budget == Decimal("150")
    assert inference.user_total == Decimal("147")


# --- execution ledger ------------------------------------------------------


def test_execution_is_idempotent():
    engine = build_engine(0, accounts=2, weight_each=10)
    manifest = freeze(engine, 0, eligible=[fake_address(0), fake_address(1)])
    ledger = ExecutionLedger(_RecordingRegistry(), treasury_account=fake_address(99))

    first = ledger.execute(manifest)
    second = ledger.execute(manifest)
    assert [item.key for item in first] == [item.key for item in second]
    assert len(ledger.instructions()) == len(first)
    assert len(ledger.registry.calls) == len(first)


def test_freeze_rejects_negative_and_non_finite_cap_override():
    for bad in (Decimal("-1"), Decimal("NaN"), Decimal("Infinity")):
        engine = build_engine(0, accounts=1, weight_each=10)
        with pytest.raises(SettlementError):
            engine.freeze(
                day=0,
                pool=POOL_TRAINING,
                shares=PoolShares.l0(),
                current_day=8,
                height=10,
                eligible=[fake_address(0)],
                cap_override=bad,
            )

    zero_engine = build_engine(0, accounts=1, weight_each=10)
    manifest = zero_engine.freeze(
        day=0,
        pool=POOL_TRAINING,
        shares=PoolShares.l0(),
        current_day=8,
        height=10,
        eligible=[fake_address(0)],
        cap_override=Decimal("0"),
    )
    assert manifest.actual_issuance == units.ZERO


def test_revert_confirmed_instruction_does_not_underflow_pending_supply():
    engine = build_engine(0, accounts=1, weight_each=10)
    manifest = freeze(engine, 0, eligible=[fake_address(0)])
    ledger = ExecutionLedger(_RecordingRegistry(), treasury_account=fake_address(99))
    instructions = ledger.execute(manifest)
    assert len(instructions) == 2

    for index, item in enumerate(instructions):
        tx_hash = f"tx-{index}"
        ledger.bind_transaction(item.key, tx_hash)
        ledger.confirm(tx_hash)
    assert ledger.supply.pending == units.ZERO
    assert ledger.supply.contribution_user == Decimal("980")
    assert ledger.supply.contribution_treasury == Decimal("10")

    for index, _ in enumerate(instructions):
        ledger.revert(f"tx-{index}")
    assert ledger.supply.pending == units.ZERO
    assert ledger.supply.contribution_user == units.ZERO
    assert ledger.supply.contribution_treasury == units.ZERO

    for index, item in enumerate(instructions):
        retried = ledger.retry(item.key)
        tx_hash = f"tx-retry-{index}"
        ledger.bind_transaction(retried.key, tx_hash)
        ledger.confirm(tx_hash)
    assert ledger.supply.pending == units.ZERO
    assert ledger.supply.contribution_user == Decimal("980")
    assert ledger.supply.contribution_treasury == Decimal("10")


def test_execution_pays_founder_separately():
    engine = SettlementEngine(
        fee_rate=Decimal("0.01"), audit_rate=Decimal("0.01"),
        founder_rate=Decimal("0.001"), surcharge_rate=Decimal("0"))
    account = fake_address(7)
    engine.add_event(ContributionEvent(
        "e-founder-exec", "w-founder-exec", account, POOL_TRAINING, Decimal("1"),
        b"g" * 32, 0, 10))
    engine.resolve_disputes(0)
    manifest = engine.freeze(
        day=0, pool=POOL_TRAINING, shares=PoolShares.l0(),
        current_day=8, height=500, eligible=[account],
        cap_override=Decimal("100"))
    registry = _RecordingRegistry()
    ledger = ExecutionLedger(
        registry, treasury_account=fake_address(98),
        founder_account=fake_address(99))
    instructions = ledger.execute(manifest)
    assert len(instructions) == 3
    for index, instruction in enumerate(instructions):
        ledger.bind_transaction(instruction.key, f"tx-founder-{index}")
        ledger.confirm(f"tx-founder-{index}")
    report = ledger.reconcile()
    assert report["confirmed_founder"] == "0.100000000000"
    assert report["confirmed_treasury"] == "0.900000000000"
    assert report["confirmed_user"] == "98.000000000000"
    assert report["confirmed_issuance"] == "99.000000000000"
    assert registry.minted == Decimal("99")


class _RecordingRegistry:
    """Minimal stand-in so the ledger logic can be tested without accounts."""

    def __init__(self) -> None:
        self.calls: list[tuple[bytes, Decimal]] = []
        self.minted = units.ZERO
        self.burned = units.ZERO

    def mint(self, address: bytes, amount: Decimal, *, reason: str = "") -> None:
        self.calls.append((address, amount))
        self.minted += amount

    def burn(self, address: bytes, amount: Decimal) -> None:
        self.burned += amount
