"""Tests for src/yuki/work.py"""
import sys
sys.path.insert(0, "src")

import hashlib
import pytest
from yuki.work import WorkError, DuplicateWork, RejectedWork, TrainingWorkLedger
from yuki.training import TrainConfig, train_worker


def _make_result(run_id="run1", worker=0, shard=0, steps=4):
    cfg = TrainConfig(vocab=8, context=2, embed=4, hidden=8, batch=4, corpus_size=200, eval_batches=2)
    return train_worker(cfg, run_id=run_id, worker=worker, shard=shard, steps=steps)


def test_work_error_is_value_error():
    assert issubclass(WorkError, ValueError)


def test_duplicate_work_is_work_error():
    assert issubclass(DuplicateWork, WorkError)


def test_rejected_work_is_work_error():
    assert issubclass(RejectedWork, WorkError)


def test_valid_result_produces_accepted_work():
    ledger = TrainingWorkLedger(verify=False)
    result = _make_result()
    account = bytes(range(32))
    work = ledger.submit(result, account)
    assert work.tokens == result.tokens
    assert work.work_unit_id == result.work_unit_id
    assert work.account == account


def test_duplicate_submission_raises():
    ledger = TrainingWorkLedger(verify=False)
    result = _make_result()
    account = bytes(range(32))
    ledger.submit(result, account)
    with pytest.raises(DuplicateWork):
        ledger.submit(result, account)


def test_tokens_mismatch_raises_rejected_work():
    """Tamper tokens field to not equal steps * batch."""
    ledger = TrainingWorkLedger(verify=False)
    result = _make_result(steps=4)
    # steps=4, batch=4 → tokens should be 16; override with wrong value
    import dataclasses
    bad = dataclasses.replace(result, tokens=result.tokens + 1)
    account = bytes(range(32))
    with pytest.raises(RejectedWork, match="tokens"):
        ledger.submit(bad, account)


def test_zero_steps_raises_rejected_work():
    ledger = TrainingWorkLedger(verify=False)
    result = _make_result(steps=4)
    import dataclasses
    bad = dataclasses.replace(result, steps=0, tokens=0)
    account = bytes(range(32))
    with pytest.raises(RejectedWork, match="steps"):
        ledger.submit(bad, account)


def test_to_event_produces_contribution_event():
    ledger = TrainingWorkLedger(verify=False)
    result = _make_result()
    account = bytes(range(32))
    work = ledger.submit(result, account)
    event = work.to_event(settlement_day=1, accepted_height=10)
    assert event.work_unit_id == work.work_unit_id
    assert int(event.weight) == work.tokens


def test_total_tokens_sums_all_accepted():
    ledger = TrainingWorkLedger(verify=False)
    account = bytes(range(32))
    r1 = _make_result(run_id="run1", worker=0, steps=4)
    r2 = _make_result(run_id="run2", worker=1, steps=4)
    ledger.submit(r1, account)
    ledger.submit(r2, account)
    assert ledger.total_tokens() == r1.tokens + r2.tokens


def test_bad_account_length_raises():
    ledger = TrainingWorkLedger(verify=False)
    result = _make_result()
    with pytest.raises(Exception):
        ledger.submit(result, b"short")
