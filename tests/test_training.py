"""Measured training: determinism, resume, verification and work acceptance."""

from __future__ import annotations

import numpy as np
import pytest

from yuki.training import (
    PARAM_NAMES,
    TrainConfig,
    Trainer,
    average_params,
    build_corpus,
    evaluate,
    init_params,
    params_digest,
    serialize_params,
    train_worker,
    verify_result,
)
from yuki.work import DuplicateWork, RejectedWork, TrainingWorkLedger

from .conftest import fake_address

CFG = TrainConfig(lr=0.3)


def test_corpus_is_deterministic_and_shard_dependent():
    first = build_corpus(CFG, size=500)
    second = build_corpus(CFG, size=500)
    other = build_corpus(CFG, seed_offset=1, size=500)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)
    # The transition rule is shared: both corpora stay inside the same vocabulary.
    assert first.max() < CFG.vocab and other.max() < CFG.vocab


def test_params_serialisation_roundtrips():
    params = init_params(CFG)
    blob = serialize_params(params)
    from yuki.training import deserialize_params

    restored = deserialize_params(blob)
    assert set(restored) == set(PARAM_NAMES)
    assert params_digest(params) == params_digest(restored)


def test_training_reduces_loss():
    trainer = Trainer(CFG, worker=0)
    before = evaluate(trainer.params, CFG, build_corpus(CFG, seed_offset=1000, size=4096))
    losses = trainer.train_steps(80, tokens=build_corpus(CFG))
    after = evaluate(trainer.params, CFG, build_corpus(CFG, seed_offset=1000, size=4096))
    assert after < before - 0.5, f"loss did not fall: {before:.3f} -> {after:.3f}"
    assert losses[-1] < losses[0]


def test_token_accounting_matches_steps_times_batch():
    result = train_worker(CFG, run_id="run-t", worker=0, shard=0, steps=25)
    assert result.tokens == 25 * CFG.batch
    assert result.steps == 25
    assert len(result.losses) == 25


def test_same_spec_produces_identical_digest():
    first = train_worker(CFG, run_id="run-d", worker=0, shard=0, steps=20)
    second = train_worker(CFG, run_id="run-d", worker=0, shard=0, steps=20)
    assert first.weights_digest == second.weights_digest
    assert first.val_loss == second.val_loss


def test_different_worker_or_shard_differs():
    left = train_worker(CFG, run_id="run-x", worker=0, shard=0, steps=15)
    right = train_worker(CFG, run_id="run-x", worker=1, shard=1, steps=15)
    assert left.weights_digest != right.weights_digest


def test_checkpoint_resume_is_bitwise_identical():
    tokens = build_corpus(CFG)
    straight = Trainer(CFG, worker=0)
    straight.train_steps(30, tokens=tokens)

    resumed = Trainer(CFG, worker=0)
    resumed.train_steps(20, tokens=tokens)
    checkpoint = resumed.checkpoint()
    continued = Trainer.from_checkpoint(checkpoint)
    continued.train_steps(10, tokens=tokens)

    assert params_digest(continued.params) == params_digest(straight.params)
    assert continued.step == 30


def test_serialised_checkpoint_survives_a_round_trip():
    trainer = Trainer(CFG, worker=2)
    trainer.train_steps(5, tokens=build_corpus(CFG))
    checkpoint = trainer.checkpoint()
    restored = Trainer.from_checkpoint(checkpoint)
    assert params_digest(restored.params) == params_digest(trainer.params)
    assert restored.worker == 2 and restored.step == 5


def test_verification_accepts_valid_result():
    result = train_worker(CFG, run_id="run-v", worker=0, shard=0, steps=20)
    assert verify_result(result)


def test_verification_rejects_tampered_weights():
    result = train_worker(CFG, run_id="run-v", worker=0, shard=0, steps=10)
    tampered = bytearray(result.weights)
    tampered[-8] ^= 0x01
    forged = type(result)(
        **{**result.__dict__, "weights": bytes(tampered)}
    )
    assert not verify_result(forged)


def test_verification_rejects_misreported_loss():
    result = train_worker(CFG, run_id="run-v", worker=0, shard=0, steps=10)
    forged = type(result)(**{**result.__dict__, "val_loss": result.val_loss - 1.0})
    assert not verify_result(forged)


def test_averaging_does_not_degrade_both_workers():
    left = train_worker(CFG, run_id="run-f", worker=0, shard=0, steps=40)
    right = train_worker(CFG, run_id="run-f", worker=1, shard=1, steps=40)
    averaged = average_params([left, right])
    val = evaluate(averaged, CFG, build_corpus(CFG, seed_offset=1000, size=4096))
    assert np.isfinite(val)
    assert val <= max(left.val_loss, right.val_loss) + 0.05


def test_work_ledger_accepts_once():
    ledger = TrainingWorkLedger()
    result = train_worker(CFG, run_id="run-w", worker=0, shard=0, steps=12)
    work = ledger.submit(result, fake_address(1))
    assert work.tokens == result.tokens
    assert ledger.total_tokens() == result.tokens
    with pytest.raises(DuplicateWork):
        ledger.submit(result, fake_address(1))


def test_work_ledger_rejects_inflated_tokens():
    ledger = TrainingWorkLedger()
    result = train_worker(CFG, run_id="run-w", worker=0, shard=0, steps=12)
    inflated = type(result)(**{**result.__dict__, "tokens": result.tokens * 2})
    with pytest.raises(RejectedWork):
        ledger.submit(inflated, fake_address(1))


def test_work_ledger_rejects_failed_verification():
    ledger = TrainingWorkLedger()
    result = train_worker(CFG, run_id="run-w", worker=0, shard=0, steps=12)
    forged = type(result)(**{**result.__dict__, "val_loss": result.val_loss + 1.0})
    with pytest.raises(RejectedWork):
        ledger.submit(forged, fake_address(1))


def test_work_becomes_a_contribution_event():
    ledger = TrainingWorkLedger()
    result = train_worker(CFG, run_id="run-e", worker=0, shard=0, steps=10)
    work = ledger.submit(result, fake_address(3))
    event = work.to_event(settlement_day=0, accepted_height=1)
    assert event.weight == result.tokens
    assert event.evidence_digest == result.weights_digest
    assert event.work_unit_id == result.work_unit_id
