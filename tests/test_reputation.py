"""Credit reputation: escrow, penalty multiplier and the challenger pool."""
from __future__ import annotations

from decimal import Decimal

import pytest

from yuki.reputation import (
    FLOOR_MULTIPLIER,
    RECOVERY_BLOCKS,
    EscrowBook,
    Reputation,
    ReputationError,
    split_reward,
)


def test_multiplier_progression_matches_the_requested_rule():
    state = Reputation()
    values = [state.multiplier()]
    for _ in range(4):
        state.penalize()
        values.append(state.multiplier())
    assert values[0] == Decimal("1")
    assert values[1] == Decimal("0.9")
    assert values[2] == Decimal("0.810")
    assert values[3] == Decimal("0.729")
    assert values[4] == Decimal("0.6561")


def test_multiplier_has_a_floor():
    state = Reputation(strikes=40)
    assert state.multiplier() == FLOOR_MULTIPLIER


def test_penalty_resets_clean_work():
    state = Reputation()
    state.record_good_block()
    state.penalize()
    assert state.good_blocks == 0
    assert state.strikes == 1


def test_seven_hundred_clean_blocks_remove_one_strike():
    state = Reputation(strikes=2)
    for _ in range(RECOVERY_BLOCKS - 1):
        state.record_good_block()
    assert state.strikes == 2
    assert state.record_good_block() is True
    assert state.strikes == 1
    assert state.good_blocks == 0


def test_clean_work_without_a_strike_does_not_count():
    state = Reputation()
    for _ in range(RECOVERY_BLOCKS):
        state.record_good_block()
    assert state.strikes == 0
    assert state.good_blocks == 0


def test_split_reward_pays_and_withholds_the_difference():
    full, cut = split_reward(Decimal("100"), Reputation())
    assert full == Decimal("100") and cut == Decimal("0")

    penalised = Reputation(strikes=1)
    paid, withheld = split_reward(Decimal("100"), penalised)
    assert paid == Decimal("90")
    assert withheld == Decimal("10")


def test_split_reward_is_exact_at_twelve_decimals():
    paid, withheld = split_reward(Decimal("0.000000000001"), Reputation(strikes=1))
    assert paid + withheld == Decimal("0.000000000001")


def test_reward_must_be_positive():
    with pytest.raises(ReputationError):
        split_reward(Decimal("0"), Reputation())


def _account():
    return b"\x01" * 32


def test_escrow_holds_for_five_blocks_then_releases():
    book = EscrowBook()
    entry = book.hold(_account(), "w1", Decimal("100"), block=10)
    assert entry.unlock_block == 15
    with pytest.raises(ReputationError, match="unlocks at block 15"):
        book.release("w1", 14)
    released = book.mature(15)
    assert [item.work_id for item in released] == ["w1"]
    assert book.entry("w1").status == "released"


def test_slash_moves_a_held_reward_to_the_pool():
    book = EscrowBook()
    book.hold(_account(), "w1", Decimal("100"), block=10)
    assert book.pool() == Decimal("0")
    assert book.slash("w1") == Decimal("100")
    assert book.pool() == Decimal("100")
    with pytest.raises(ReputationError, match="not held"):
        book.slash("w1")


def test_released_rewards_cannot_be_clawed_back():
    """This is why the hold window must cover discovery: released is final."""
    book = EscrowBook()
    book.hold(_account(), "w1", Decimal("100"), block=10)
    book.mature(15)
    with pytest.raises(ReputationError, match="not held"):
        book.slash("w1")


def test_exposure_bounds_a_one_shot_attack():
    book = EscrowBook()
    book.hold(_account(), "w1", Decimal("100"), block=10)
    book.hold(_account(), "w2", Decimal("50"), block=10)
    assert book.exposure(_account()) == Decimal("150")
    book.mature(15)
    assert book.exposure(_account()) == Decimal("0")


def test_pool_claims_are_bounded():
    book = EscrowBook()
    book.hold(_account(), "w1", Decimal("100"), block=10)
    book.slash("w1")
    assert book.claim(Decimal("40")) == Decimal("40")
    assert book.pool() == Decimal("60")
    with pytest.raises(ReputationError, match="< claim"):
        book.claim(Decimal("61"))


def test_duplicate_work_is_rejected():
    book = EscrowBook()
    book.hold(_account(), "w1", Decimal("1"), block=1)
    with pytest.raises(ReputationError, match="already has an entry"):
        book.hold(_account(), "w1", Decimal("1"), block=1)
