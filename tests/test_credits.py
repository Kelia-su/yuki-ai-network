"""Credits must wait for four blocks, and only audited-pass shares may credit."""

from __future__ import annotations

from decimal import Decimal

import pytest

from yuki.audit import AUDITED_PASS, AUDIT_FAILED, Auditor, Submission, TaskSpec, delta_digest
from yuki.credits import CONFIRMATIONS, CreditError, CreditLedger

ACCOUNT = bytes([4]) * 32
OTHER = bytes([5]) * 32


def one_credit(amount: str = "10") -> CreditLedger:
    ledger = CreditLedger()
    ledger.advance(0)
    ledger.credit(ACCOUNT, Decimal(amount))
    return ledger


def test_credit_is_pending_at_first():
    ledger = one_credit()
    assert ledger.pending(ACCOUNT) == Decimal("10")
    assert ledger.confirmed(ACCOUNT) == Decimal("0")
    assert ledger.available(ACCOUNT) == Decimal("0")


def test_credit_confirms_after_four_blocks():
    ledger = one_credit()
    for block in range(1, CONFIRMATIONS):
        ledger.advance(block)
        ledger.credit(OTHER, Decimal("1"))
        assert ledger.confirmed(ACCOUNT) == Decimal("0"), f"confirmed too early at block {block}"
    ledger.advance(CONFIRMATIONS)
    ledger.credit(OTHER, Decimal("1"))
    assert ledger.confirmed(ACCOUNT) == Decimal("10")
    assert ledger.available(ACCOUNT) == Decimal("10")


def test_spending_requires_confirmation():
    ledger = one_credit()
    with pytest.raises(CreditError):
        ledger.spend(ACCOUNT, Decimal("1"))
    for block in range(1, CONFIRMATIONS + 1):
        ledger.advance(block)
        ledger.credit(OTHER, Decimal("1"))
    ledger.spend(ACCOUNT, Decimal("4"))
    assert ledger.available(ACCOUNT) == Decimal("6")


def test_credits_must_be_in_block_order():
    ledger = CreditLedger()
    with pytest.raises(CreditError):
        ledger.advance(5)


def test_reorg_reverts_pending_and_confirmed():
    ledger = one_credit()
    for block in range(1, CONFIRMATIONS + 1):
        ledger.advance(block)
        ledger.credit(OTHER, Decimal("1"))
    assert ledger.available(ACCOUNT) == Decimal("10")

    reverted = ledger.revert_from(0)
    assert len(reverted) == CONFIRMATIONS + 1
    assert ledger.available(ACCOUNT) == Decimal("0")
    assert ledger.height() == -1


def test_negative_or_zero_credit_is_rejected():
    ledger = CreditLedger()
    ledger.advance(0)
    with pytest.raises(CreditError):
        ledger.credit(ACCOUNT, Decimal("0"))


def test_explanation_reports_each_quantity():
    ledger = one_credit("2.5")
    info = ledger.explanation(ACCOUNT)
    assert info["pending"] == "2.500000000000"
    assert info["available"] == "0.000000000000"
    assert info["confirmations_required"] == 4


# --- only audited shares may be credited -----------------------------------


def spec() -> TaskSpec:
    return TaskSpec(task_id="t", base_digest="a" * 64, shard_digest="b" * 64,
                    data_order="o", code_version="c", steps=5, batch=2,
                    optimizer="sgd", seed=1)


def delta(value: float) -> dict:
    import numpy as np

    return {"w": np.full((2, 2), value)}


def test_pool_credits_only_audited_pass():
    task = spec()
    auditor = Auditor()
    honest, cheater = bytes([6]) * 32, bytes([7]) * 32
    honest_delta = delta(0.1)
    fake_delta = delta(0.9)
    auditor.submit(Submission(task.task_id, honest, honest_delta, delta_digest(honest_delta)), task)
    auditor.submit(Submission(task.task_id, cheater, fake_delta, delta_digest(fake_delta)), task)
    auditor.audit(honest, task, lambda _t: delta(0.1))
    auditor.audit(cheater, task, lambda _t: delta(0.1))

    ledger = CreditLedger()
    ledger.advance(0)
    for submission in auditor.settle_eligible():
        ledger.credit(submission.account, Decimal("5"))

    assert ledger.pending(honest) == Decimal("5")
    assert ledger.pending(cheater) == Decimal("0")
    assert [record.status for record in auditor.records()] == [AUDITED_PASS, AUDIT_FAILED]


def test_several_credits_in_one_block():
    ledger = CreditLedger()
    ledger.advance(0)
    ledger.credit(ACCOUNT, Decimal("3"))
    ledger.credit(OTHER, Decimal("4"))
    ledger.credit(ACCOUNT, Decimal("1"))
    assert ledger.pending(ACCOUNT) == Decimal("4")
    assert ledger.pending(OTHER) == Decimal("4")
    assert ledger.height() == 0


def test_empty_block_still_confirms():
    ledger = one_credit()
    for block in range(1, CONFIRMATIONS + 1):
        ledger.advance(block)  # no credits at all
    assert ledger.available(ACCOUNT) == Decimal("10")


def test_reorg_removes_confirmation_of_surviving_credits():
    """Reported bug: after revert_from(2), a block-0 credit stayed available."""
    ledger = CreditLedger()
    ledger.advance(0)
    ledger.credit(ACCOUNT, Decimal("10"))
    for block in range(1, CONFIRMATIONS + 1):
        ledger.advance(block)
    assert ledger.available(ACCOUNT) == Decimal("10")

    ledger.revert_from(2)                  # chain shortens to height 1
    assert ledger.height() == 1
    assert ledger.confirmed(ACCOUNT) == Decimal("0")
    assert ledger.available(ACCOUNT) == Decimal("0")
    assert ledger.pending(ACCOUNT) == Decimal("10")  # still owed, just unconfirmed

    for block in range(2, CONFIRMATIONS + 1):          # chain grows back
        ledger.advance(block)
    assert ledger.available(ACCOUNT) == Decimal("10")
