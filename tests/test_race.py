"""Boundary behaviour of the race mechanism (commit-reveal, gate, dual pool)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from yuki import units
from yuki.race import RaceEngine, RaceError, RacePolicy
from yuki.training import TrainConfig, build_corpus, evaluate, init_params, train_worker

CFG = TrainConfig(lr=0.5)
DAY_CAP = units.as_decimal(1000)
POLICY = RacePolicy(quality_delta=0.10)


@pytest.fixture(scope="module")
def world():
    cfg = CFG
    baseline = evaluate(init_params(cfg), cfg, build_corpus(cfg, seed_offset=1000, size=4096))
    results = {
        "short": train_worker(cfg, run_id="t", worker=1, shard=1, steps=4),
        "slow": train_worker(cfg, run_id="t", worker=2, shard=2, steps=60),
        "good": train_worker(cfg, run_id="t", worker=3, shard=0, steps=90),
        "best": train_worker(cfg, run_id="t", worker=4, shard=0, steps=120),
    }
    return baseline, results


def account(index: int) -> bytes:
    return bytes([index + 1]) * 32


def engine(baseline, *, policy: RacePolicy = POLICY) -> RaceEngine:
    return RaceEngine(policy=policy, day_cap=DAY_CAP, baseline_loss=baseline)


def test_duplicate_commitment_is_rejected(world):
    baseline, results = world
    race = engine(baseline)
    race.commit(account(0), "unit", results["good"], at=10)
    with pytest.raises(RaceError):
        race.commit(account(0), "unit", results["best"], at=11)


def test_reveal_without_commitment_is_rejected(world):
    baseline, results = world
    race = engine(baseline)
    with pytest.raises(RaceError):
        race.reveal(account(0), "unit", results["good"], at=10)


def test_double_reveal_is_rejected(world):
    baseline, results = world
    race = engine(baseline)
    race.commit(account(0), "unit", results["good"], at=10)
    race.reveal(account(0), "unit", results["good"], at=12)
    with pytest.raises(RaceError):
        race.reveal(account(0), "unit", results["good"], at=13)


def test_revealing_different_weights_than_committed_is_invalid(world):
    baseline, results = world
    race = engine(baseline)
    race.commit(account(0), "unit", results["good"], at=10)
    reveal = race.reveal(account(0), "unit", results["best"], at=12)
    assert not reveal.valid
    assert "commitment" in reveal.reason


def test_quality_gate_is_a_threshold_not_a_score(world):
    baseline, results = world
    short = results["short"]
    # Set delta so the short run lands exactly on the threshold: equality passes.
    boundary = baseline - short.val_loss
    race = engine(baseline, policy=RacePolicy(quality_delta=boundary))
    race.commit(account(0), "unit", short, at=1)
    assert race.reveal(account(0), "unit", short, at=2).valid

    strict = engine(baseline, policy=RacePolicy(quality_delta=boundary + 1e-6))
    strict.commit(account(0), "unit", short, at=1)
    reveal = strict.reveal(account(0), "unit", short, at=2)
    assert not reveal.valid and "quality" in reveal.reason


def test_tie_window_is_inclusive_and_excludes_next_millisecond(world):
    baseline, results = world
    race = engine(baseline)
    for index, (name, at) in enumerate((("good", 100), ("best", 130))):
        race.commit(account(index), f"unit{index}", results[name], at=at)
        race.reveal(account(index), f"unit{index}", results[name], at=at)
    settlement = race.settle()
    assert settlement.metrics["winner_group"] == 2

    late = engine(baseline)
    for index, (name, at) in enumerate((("good", 100), ("best", 131))):
        late.commit(account(index), f"unit{index}", results[name], at=at)
        late.reveal(account(index), f"unit{index}", results[name], at=at)
    assert late.settle().metrics["winner_group"] == 1


def test_plagiarism_earns_nothing(world):
    baseline, results = world
    race = engine(baseline)
    for index in (0, 1):
        race.commit(account(index), f"unit{index}", results["good"], at=10 + index)
    first = race.reveal(account(0), "unit0", results["good"], at=10)
    second = race.reveal(account(1), "unit1", results["good"], at=11)
    assert first.valid and not second.valid
    assert "plagiarised" in second.reason
    settlement = race.settle()
    assert account(1) not in settlement.payouts


def test_settle_is_idempotent_and_closes_the_race(world):
    baseline, results = world
    race = engine(baseline)
    race.commit(account(0), "unit", results["good"], at=10)
    race.reveal(account(0), "unit", results["good"], at=11)
    first = race.settle()
    assert race.settle() is first
    race.commit(account(1), "other", results["good"], at=12)
    with pytest.raises(RaceError):
        race.reveal(account(1), "other", results["good"], at=13)


def test_empty_race_issues_nothing(world):
    baseline, _results = world
    settlement = engine(baseline).settle()
    assert settlement.payouts == {}
    assert settlement.unissued == DAY_CAP


def test_supply_and_cap_invariants_hold(world):
    baseline, results = world
    race = engine(baseline)
    plan = [(0, "good", 10), (1, "best", 20), (2, "slow", 200)]
    for index, name, at in plan:
        race.commit(account(index), f"u{index}", results[name], at=at)
        race.reveal(account(index), f"u{index}", results[name], at=at)
    settlement = race.settle()

    assert settlement.total_paid() + settlement.unissued == DAY_CAP
    assert settlement.unissued >= units.ZERO
    assert all(amount >= units.ZERO for amount in settlement.payouts.values())

    cap = units.floor8(settlement.public_pool * POLICY.per_account_cap)
    for index in range(len(plan)):
        account_total = settlement.payouts.get(account(index), units.ZERO)
        # A winner may exceed the public cap through the race pool; the cap only
        # bounds the public-pool component, so assert the weaker total bound.
        assert account_total <= settlement.race_pool + cap
