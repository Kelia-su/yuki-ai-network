"""The three gaps: 12-decimal block headers, enforced day budget, signed shares."""

from __future__ import annotations

import types
from decimal import Decimal

import pytest

from yuki import units
from yuki.chain import build_block, sign_block
from yuki.crypto import HybridKeyPair
from yuki.settlement import DayBudget, SettlementError, SettlementEngine
from yuki.shares import DuplicateShare, Share, ShareError, ShareLedger, artefact_digest
from yuki.issuance import PoolShares
from yuki.settlement import ContributionEvent, POOL_TRAINING

# --- 1. block header precision --------------------------------------------


def manifest():
    return types.SimpleNamespace(
        day=0,
        cap=Decimal("0.000000000001"),
        denominator=Decimal("1000000000000"),
        user_total=Decimal("0.000000000001"),
        treasury=Decimal("0.000000000000"),
        unissued=Decimal("0"),
        digest=bytes(32),
        leaf_root=bytes([1]) * 32,
    )


def test_block_header_keeps_twelve_decimals():
    producer = HybridKeyPair.generate()
    header = sign_block(build_block(None, manifest(), slot=0, signer=producer), producer)
    assert header.cap == "0.000000000001"
    assert header.user_total == "0.000000000001"
    assert header.cap != "0.00000000"


def test_block_header_roundtrip_preserves_amounts():
    from yuki.chain import BlockHeader

    producer = HybridKeyPair.generate()
    header = sign_block(build_block(None, manifest(), slot=0, signer=producer), producer)
    restored = BlockHeader.from_dict(header.to_dict())
    assert restored.cap == header.cap and restored.hash == header.hash


# --- 2. day budget ---------------------------------------------------------


def test_window_cap_may_not_exceed_the_day_cap():
    engine = SettlementEngine()
    engine.add_event(ContributionEvent("e", "w", bytes([1]) * 32, POOL_TRAINING,
                                       Decimal(10), bytes([2]) * 32, 0, 1))
    engine.resolve_disputes(0)
    day_cap = __import__("yuki.issuance", fromlist=["cap_for_day"]).cap_for_day(0)
    with pytest.raises(SettlementError):
        engine.freeze(day=0, pool=POOL_TRAINING, shares=PoolShares.l0(), current_day=8,
                      height=1, eligible=[bytes([1]) * 32], cap_override=day_cap * 2)


def test_day_budget_refuses_overspend():
    budget = DayBudget(0)
    tenth = units.floor8(budget.cap / 100)
    for _ in range(100):
        budget.take(tenth)
    assert budget.remaining < units.floor8(Decimal("0.00000001"))
    with pytest.raises(SettlementError):
        budget.take(tenth)


def test_day_budget_accumulates_windows():
    budget = DayBudget(0, cap=Decimal("10"))
    budget.take(Decimal("4"))
    budget.take(Decimal("4"))
    assert budget.spent == Decimal("8")
    with pytest.raises(SettlementError):
        budget.take(Decimal("3"))


# --- 3. signed shares ------------------------------------------------------

ACCOUNT = bytes([7]) * 32


def share(tokens: int = 100, unit: str = "u0", digest: bytes = bytes([9]) * 32) -> Share:
    return Share(account=ACCOUNT, work_unit_id=unit, tokens=tokens, evidence_digest=digest)


def test_signed_share_is_accepted_once():
    key_pair = HybridKeyPair.generate()
    ledger = ShareLedger()
    signed = share().sign(key_pair)
    ledger.submit(signed, key_pair.public_key)
    assert ledger.totals()[ACCOUNT] == 100
    with pytest.raises(DuplicateShare):
        ledger.submit(signed, key_pair.public_key)


def test_tampered_tokens_break_the_signature():
    key_pair = HybridKeyPair.generate()
    signed = share(tokens=100).sign(key_pair)
    forged_share = Share(account=ACCOUNT, work_unit_id="u0", tokens=100_000,
                         evidence_digest=bytes([9]) * 32)
    forged = type(signed)(share=forged_share, signature=signed.signature)
    with pytest.raises(ShareError):
        ShareLedger().submit(forged, key_pair.public_key)


def test_share_from_another_key_is_rejected():
    miner = HybridKeyPair.generate()
    other = HybridKeyPair.generate()
    signed = share().sign(miner)
    with pytest.raises(ShareError):
        ShareLedger().submit(signed, other.public_key)


def test_zero_evidence_digest_is_rejected():
    with pytest.raises(ShareError):
        Share(account=ACCOUNT, work_unit_id="u0", tokens=10, evidence_digest=bytes(32))


def test_artefact_digest_is_checked(tmp_path):
    key_pair = HybridKeyPair.generate()
    artefact = tmp_path / "unit.pt"
    artefact.write_bytes(b"real result bytes")
    digest = artefact_digest(artefact)
    signed = share(digest=digest).sign(key_pair)
    ledger = ShareLedger()
    ledger.submit(signed, key_pair.public_key, artefact=artefact.read_bytes())

    tampered = type(signed)(share=Share(account=ACCOUNT, work_unit_id="u1", tokens=100,
                                        evidence_digest=digest), signature=signed.signature)
    with pytest.raises(ShareError):
        ShareLedger().submit(tampered, key_pair.public_key, artefact=b"different bytes")
