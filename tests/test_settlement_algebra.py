"""Settlement algebra: Σ payouts ≤ cap, proportional shares, surcharge, founder."""

from __future__ import annotations

from decimal import Decimal

import pytest

from yuki.issuance import AUDIT_FEE_RATE, PROTOCOL_FEE_RATE, PoolShares
from yuki.settlement import (
    ContributionEvent,
    ExecutionLedger,
    SettlementEngine,
    SettlementError,
    POOL_TRAINING,
)
from yuki.accounts import AccountRegistry
from yuki import units

from .conftest import fake_address, register_into

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

_SHARES = PoolShares.l0()
_EVIDENCE = b"\xab" * 32
_MIN_CURRENT_DAY = 9   # day 0 needs current_day >= 0+1+7=8, use 9 to be safe


def _engine(**kw) -> SettlementEngine:
    return SettlementEngine(**kw)


def _event(engine: SettlementEngine, *, eid: str, wuid: str, account: bytes,
           weight: str, day: int = 0) -> None:
    engine.add_event(ContributionEvent(
        event_id=eid,
        work_unit_id=wuid,
        account=account,
        pool=POOL_TRAINING,
        weight=Decimal(weight),
        evidence_digest=_EVIDENCE,
        settlement_day=day,
        accepted_height=1,
    ))


def _freeze(engine: SettlementEngine, *, day: int = 0, cap: str = "10",
            eligible: list[bytes]) -> object:
    engine.resolve_disputes(day)
    return engine.freeze(
        day=day,
        pool=POOL_TRAINING,
        shares=_SHARES,
        current_day=day + 1 + 7 + 1,   # always past the appeal window
        height=100,
        eligible=eligible,
        cap_override=Decimal(cap),
    )


# ---------------------------------------------------------------------------
# 1. single worker — disbursed amount ≤ cap, actual_issuance == user+treasury+audit
# ---------------------------------------------------------------------------

def test_single_worker_payout_does_not_exceed_cap():
    eng = _engine()
    addr = fake_address(1)
    _event(eng, eid="e1", wuid="wu1", account=addr, weight="8192")
    manifest = _freeze(eng, eligible=[addr], cap="10")

    assert manifest.actual_issuance <= manifest.cap
    assert manifest.unissued >= units.ZERO
    assert len(manifest.entries) == 1
    assert manifest.entries[0].eligible is True
    assert manifest.entries[0].allocation > units.ZERO
    # algebra: user_total + treasury + founder + audit + surcharge == actual_issuance
    assert manifest.actual_issuance == (
        manifest.user_total + manifest.treasury + manifest.founder
        + manifest.audit + manifest.surcharge
    )


def test_single_worker_unissued_equals_cap_minus_actual():
    eng = _engine()
    addr = fake_address(2)
    _event(eng, eid="e1", wuid="wu1", account=addr, weight="1000")
    manifest = _freeze(eng, eligible=[addr], cap="10")

    expected_unissued = manifest.cap - manifest.actual_issuance
    assert manifest.unissued == expected_unissued


# ---------------------------------------------------------------------------
# 2. multiple workers — proportional shares, Σ payouts ≤ cap
# ---------------------------------------------------------------------------

def test_three_workers_proportional_and_sum_within_cap():
    eng = _engine()
    a1, a2, a3 = fake_address(10), fake_address(11), fake_address(12)
    weights = {"wu1": ("e1", a1, "1000"), "wu2": ("e2", a2, "2000"), "wu3": ("e3", a3, "3000")}
    for wuid, (eid, addr, w) in weights.items():
        _event(eng, eid=eid, wuid=wuid, account=addr, weight=w)

    manifest = _freeze(eng, eligible=[a1, a2, a3], cap="10")

    assert manifest.actual_issuance <= manifest.cap
    total_alloc = sum(e.allocation for e in manifest.entries if e.eligible)
    assert total_alloc == manifest.user_total

    # a2 has double the weight of a1; a3 has triple — verify ordering
    alloc = {e.account: e.allocation for e in manifest.entries}
    assert alloc[a2] > alloc[a1]
    assert alloc[a3] > alloc[a2]


def test_ineligible_worker_stays_in_denominator_reducing_others():
    eng = _engine()
    a1, a2 = fake_address(20), fake_address(21)
    _event(eng, eid="e1", wuid="wu1", account=a1, weight="5000")
    _event(eng, eid="e2", wuid="wu2", account=a2, weight="5000")

    # only a1 is eligible; a2's weight stays in denominator (not redistributed)
    manifest_partial = _freeze(eng, eligible=[a1], cap="10")
    alloc_partial = manifest_partial.entries[0].allocation  # a1 only

    # compare with both eligible
    eng2 = _engine()
    _event(eng2, eid="e1", wuid="wu1", account=a1, weight="5000")
    _event(eng2, eid="e2", wuid="wu2", account=a2, weight="5000")
    manifest_full = _freeze(eng2, eligible=[a1, a2], cap="10")
    alloc_a1_full = next(e.allocation for e in manifest_full.entries if e.account == a1)

    # partial eligibility keeps denominator full → a1 gets same as full case
    assert alloc_partial == alloc_a1_full


# ---------------------------------------------------------------------------
# 3. surcharge — deducted from allocation, counted separately
# ---------------------------------------------------------------------------

def test_surcharge_reduces_allocation_and_is_tracked():
    eng = _engine(surcharge_rate=Decimal("0.04"))
    addr = fake_address(30)
    _event(eng, eid="e1", wuid="wu1", account=addr, weight="1000")
    eng.resolve_disputes(0)
    manifest = eng.freeze(
        day=0,
        pool=POOL_TRAINING,
        shares=_SHARES,
        current_day=9,
        height=100,
        eligible=[addr],
        cap_override=Decimal("10"),
        surcharge_accounts=[addr],
    )
    assert manifest.surcharge > units.ZERO
    # actual_issuance still balanced
    assert manifest.actual_issuance == (
        manifest.user_total + manifest.treasury + manifest.founder
        + manifest.audit + manifest.surcharge
    )
    assert manifest.actual_issuance <= manifest.cap


# ---------------------------------------------------------------------------
# 4. founder_rate = 0 → all fee goes to treasury, founder == 0
# ---------------------------------------------------------------------------

def test_founder_rate_zero_nothing_to_founder():
    eng = _engine(founder_rate=Decimal("0"))
    addr = fake_address(40)
    _event(eng, eid="e1", wuid="wu1", account=addr, weight="1000")
    manifest = _freeze(eng, eligible=[addr])

    assert manifest.founder == units.ZERO
    # treasury gets full fee share
    assert manifest.treasury > units.ZERO


# ---------------------------------------------------------------------------
# 5. founder_rate > 0 → founder gets exactly that fraction
# ---------------------------------------------------------------------------

def test_founder_rate_positive_exact_split():
    founder_rate = Decimal("0.001")
    eng = _engine(founder_rate=founder_rate)
    addr = fake_address(50)
    _event(eng, eid="e1", wuid="wu1", account=addr, weight="1000")
    manifest = _freeze(eng, eligible=[addr])

    # founder / (treasury + founder) == founder_rate / fee_rate
    if manifest.treasury + manifest.founder > units.ZERO:
        actual_ratio = manifest.founder / (manifest.treasury + manifest.founder)
        expected_ratio = founder_rate / PROTOCOL_FEE_RATE
        assert abs(actual_ratio - expected_ratio) < Decimal("0.0000001")

    assert manifest.actual_issuance <= manifest.cap


# ---------------------------------------------------------------------------
# 6. ExecutionLedger pays out user, treasury, founder to registered accounts
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def ecosystem():
    """Three registered accounts: worker, treasury, founder."""
    from yuki.crypto import Wallet
    worker_w = Wallet.generate(account="settle-worker")
    treasury_w = Wallet.generate(account="settle-treasury")
    founder_w = Wallet.generate(account="settle-founder")
    registry = AccountRegistry()
    worker = register_into(registry, worker_w)
    treasury = register_into(registry, treasury_w)
    founder = register_into(registry, founder_w)
    return registry, worker, treasury, founder


def test_execution_ledger_credits_all_accounts(ecosystem):
    eng = _engine(founder_rate=Decimal("0.001"))
    registry, worker, treasury, founder = ecosystem
    _event(eng, eid="e1", wuid="wu1", account=worker, weight="1000")
    manifest = _freeze(eng, eligible=[worker])

    ledger = ExecutionLedger(
        registry,
        treasury_account=treasury,
        founder_account=founder,
    )
    instructions = ledger.execute(manifest)

    keys = {i.key for i in instructions}
    assert any(worker.hex() in k for k in keys)
    if manifest.treasury > units.ZERO:
        assert any(treasury.hex() in k for k in keys)
        assert registry.account(treasury).balance == manifest.treasury
    if manifest.founder > units.ZERO:
        assert any(founder.hex() in k for k in keys)
        assert registry.account(founder).balance == manifest.founder
    assert registry.account(worker).balance == manifest.user_total


def keys_union(instructions):
    return instructions


# ---------------------------------------------------------------------------
# 7. idempotent execution — running execute() twice does not double-mint
# ---------------------------------------------------------------------------

def test_execution_is_idempotent(ecosystem):
    eng = _engine()
    registry, worker, treasury, _founder = ecosystem
    _event(eng, eid="e1", wuid="wu1", account=worker, weight="1000")
    manifest = _freeze(eng, eligible=[worker])

    ledger = ExecutionLedger(registry, treasury_account=treasury)
    ledger.execute(manifest)
    worker_after_first = registry.account(worker).balance
    treasury_after_first = registry.account(treasury).balance

    # second call must be a no-op for every account
    ledger.execute(manifest)
    assert registry.account(worker).balance == worker_after_first
    assert registry.account(treasury).balance == treasury_after_first


# ---------------------------------------------------------------------------
# 8. empty pool (no events) — actual_issuance == 0, unissued == gross
# ---------------------------------------------------------------------------

def test_empty_pool_all_unissued():
    eng = _engine()
    eng.resolve_disputes(0)
    manifest = eng.freeze(
        day=0, pool=POOL_TRAINING, shares=_SHARES,
        current_day=9, height=100, eligible=[], cap_override=Decimal("10"),
    )
    assert manifest.actual_issuance == units.ZERO
    assert manifest.unissued == manifest.gross_budget


# ---------------------------------------------------------------------------
# 9. manifest digest round-trip
# ---------------------------------------------------------------------------

def test_manifest_digest_verifies():
    from yuki.settlement import verify_manifest_digest
    eng = _engine()
    addr = fake_address(80)
    _event(eng, eid="e1", wuid="wu1", account=addr, weight="1000")
    manifest = _freeze(eng, eligible=[addr])
    assert verify_manifest_digest(manifest)
