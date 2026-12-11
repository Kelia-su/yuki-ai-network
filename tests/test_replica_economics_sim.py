"""Replica economics model: seeded Monte Carlo and the closed-form break-even.

The model is deliberately small: one fabricated replica group per trial, an independent
spot-check draw, and a bond forfeited when the group is caught.  The tests pin the parts
that must not drift silently - reproduction, the 0/1 boundaries, conservation, and the
direction the required audit rate moves as the bond changes.
"""
from __future__ import annotations

from decimal import Decimal

import pytest

from scripts.replica_economics_sim import (
    RATE_QUANTUM,
    EconomicsError,
    break_even_audit_rate,
    cheat_expected,
    expected_profit,
    group_reward,
    main,
    min_audit_rate,
    min_bond_for,
    simulate,
    standard_error,
)

# The defaults the documentation uses: three slots, 0.5 cost, 10 bond.
REPLICAS = 3
COST = Decimal("0.5")
BOND = Decimal("10")
RATE = 0.05


def run(**overrides):
    """Simulate with the documented defaults unless a test overrides a field."""
    arguments = dict(
        audit_rate=RATE,
        replicas=REPLICAS,
        cheat_cost=COST,
        slash_bond=BOND,
        trials=200,
        seed=20261211,
    )
    arguments.update(overrides)
    return simulate(**arguments)


def test_default_group_reward_is_one_weight_unit_per_slot():
    assert group_reward(REPLICAS) == Decimal("3")
    assert group_reward(2) == Decimal("2")
    with pytest.raises(EconomicsError):
        group_reward(1)
    with pytest.raises(EconomicsError):
        group_reward(9)


def test_seeded_run_is_reproducible():
    first = run(seed=7, trials=40, audit_rate=0.3)
    second = run(seed=7, trials=40, audit_rate=0.3)
    assert first == second
    assert first.caught + first.escaped == first.trials


def test_a_different_seed_changes_the_draw():
    first = run(seed=7, trials=40, audit_rate=0.3)
    other = run(seed=1, trials=40, audit_rate=0.3)
    assert other != first, "the seed must influence the spot-check sequence"


def test_zero_audit_rate_never_catches_and_earns_the_full_margin():
    result = run(audit_rate=0.0, trials=100)
    assert result.caught == 0
    assert result.escaped == 100
    assert result.forfeit_total == Decimal("0")
    assert result.reward_total == group_reward(REPLICAS) * 100
    assert result.cheat_cost_total == COST * 100
    assert result.net_profit == Decimal("250")
    assert expected_profit(
        0.0, replicas=REPLICAS, cheat_cost=COST, slash_bond=BOND) == Decimal("2.5")
    assert cheat_expected(
        0.0, replicas=REPLICAS, cheat_cost=COST) == Decimal("2.5")


def test_full_audit_rate_catches_every_group_and_forfeits_every_bond():
    result = run(audit_rate=1.0, trials=100)
    assert result.caught == 100
    assert result.escaped == 0
    assert result.reward_total == Decimal("0")
    assert result.forfeit_total == BOND * 100
    assert result.cheat_cost_total == COST * 100
    assert result.net_profit == Decimal("-1050")
    full = expected_profit(1.0, replicas=REPLICAS, cheat_cost=COST, slash_bond=BOND)
    assert full == Decimal("-10.5")
    assert cheat_expected(
        1.0, replicas=REPLICAS, cheat_cost=COST) == Decimal("-0.5")
    assert cheat_expected(1.0, replicas=REPLICAS, cheat_cost=COST) < BOND


def test_accounting_is_conserved_and_contains_no_nans():
    result = run(trials=500)
    amounts = (
        result.reward_total,
        result.cheat_cost_total,
        result.forfeit_total,
        result.net_profit,
        result.mean_profit,
    )
    assert all(isinstance(amount, Decimal) for amount in amounts)
    assert all(amount.is_finite() for amount in amounts)
    assert result.net_profit == (
        result.reward_total - result.cheat_cost_total - result.forfeit_total)
    assert result.reward_total >= 0
    assert result.cheat_cost_total >= 0
    assert result.forfeit_total >= 0
    assert result.caught + result.escaped == result.trials
    assert Decimal("0") <= result.caught_rate <= Decimal("1")

    analytic = (
        cheat_expected(RATE, replicas=REPLICAS, cheat_cost=COST),
        expected_profit(RATE, replicas=REPLICAS, cheat_cost=COST, slash_bond=BOND),
        break_even_audit_rate(replicas=REPLICAS, cheat_cost=COST, slash_bond=BOND),
    )
    assert all(isinstance(value, Decimal) and value.is_finite() for value in analytic)


def test_money_uses_decimal_not_float():
    result = simulate(
        audit_rate=0.0, replicas=REPLICAS, cheat_cost="0.1", slash_bond="1",
        trials=3, seed=0)
    assert result.cheat_cost_total == Decimal("0.3"), "0.1 * 3 is not 0.3 in binary floats"
    with pytest.raises(ValueError):
        simulate(audit_rate=0.0, replicas=REPLICAS, cheat_cost=0.1,
                 slash_bond="1", trials=3, seed=0)


def test_seeded_monte_carlo_agrees_with_the_analytic_expectation():
    result = run(trials=20_000, seed=20261211)
    analytic = expected_profit(RATE, replicas=REPLICAS, cheat_cost=COST, slash_bond=BOND)
    difference = result.net_profit - analytic * result.trials
    bound = standard_error(
        result, replicas=REPLICAS, cheat_cost=COST, slash_bond=BOND) * 3
    assert difference.copy_abs() <= bound
    assert (result.mean_profit - analytic).copy_abs() < Decimal("0.05")


def test_break_even_rate_falls_as_the_bond_rises():
    multipliers = (
        Decimal("0.5"), Decimal("1"), Decimal("2"), Decimal("5"), Decimal("10"),
        Decimal("100"),
    )
    bonds = [multiplier * BOND for multiplier in multipliers]
    exact = [break_even_audit_rate(
        replicas=REPLICAS, cheat_cost=COST, slash_bond=bond) for bond in bonds]
    reported = [min_audit_rate(bond, replicas=REPLICAS, cheat_cost=COST)
                for bond in bonds]
    assert all(left > right for left, right in zip(exact, exact[1:]))
    assert all(left >= right for left, right in zip(reported, reported[1:]))
    assert all(Decimal("0") <= rate <= Decimal("1") for rate in exact + reported)


def test_reported_minimum_rate_is_safe_and_close_to_the_break_even():
    for multiplier in (Decimal("0.5"), Decimal("1"), Decimal("10"), Decimal("100")):
        bond = multiplier * BOND
        exact = break_even_audit_rate(
            replicas=REPLICAS, cheat_cost=COST, slash_bond=bond)
        reported = min_audit_rate(bond, replicas=REPLICAS, cheat_cost=COST)
        assert reported >= exact
        assert reported - exact < RATE_QUANTUM
        assert expected_profit(
            reported, replicas=REPLICAS, cheat_cost=COST, slash_bond=bond) <= Decimal("0")


def test_margin_below_cost_needs_no_audit():
    expensive = "5"
    assert break_even_audit_rate(
        replicas=REPLICAS, cheat_cost=expensive, slash_bond=BOND) == Decimal("0")
    assert min_audit_rate(
        BOND, replicas=REPLICAS, cheat_cost=expensive) == Decimal("0")
    assert expected_profit(
        0.0, replicas=REPLICAS, cheat_cost=expensive, slash_bond=BOND) == Decimal("-2")
    assert min_bond_for(
        0.5, replicas=REPLICAS, cheat_cost=expensive) is None


def test_required_bond_matches_the_deterrence_formula():
    minimum = min_bond_for(RATE, replicas=REPLICAS, cheat_cost=COST)
    assert minimum is not None
    below = minimum - Decimal("0.001")
    above = minimum + Decimal("0.001")
    cheat = cheat_expected(RATE, replicas=REPLICAS, cheat_cost=COST)
    rate = Decimal(str(RATE))
    assert cheat < rate * above, "a bond above the minimum deters"
    assert cheat > rate * below, "a bond below the minimum leaves a positive gain"
    assert expected_profit(
        RATE, replicas=REPLICAS, cheat_cost=COST, slash_bond=above) < Decimal("0")
    assert expected_profit(
        RATE, replicas=REPLICAS, cheat_cost=COST, slash_bond=below) > Decimal("0")


@pytest.mark.parametrize(("rate", "bond"), [
    (0.0, "10"), (0.05, "10"), (0.2, "10"), (1.0, "10"), (0.05, "47"),
])
def test_the_docs_formula_is_the_profit_sign(rate, bond):
    """cheat_expected < audit_rate * slash_bond must be exactly expected_profit < 0."""
    rate_decimal = Decimal(str(rate))
    bond_decimal = Decimal(bond)
    cheat = cheat_expected(rate, replicas=REPLICAS, cheat_cost=COST)
    profit = expected_profit(
        rate, replicas=REPLICAS, cheat_cost=COST, slash_bond=bond_decimal)
    assert (cheat < rate_decimal * bond_decimal) == (profit < Decimal("0"))


def test_zero_bond_break_even_uses_only_the_margin():
    exact = break_even_audit_rate(replicas=REPLICAS, cheat_cost=COST, slash_bond="0")
    expected = Decimal("2.5") / Decimal("3")
    assert abs(exact - expected) < Decimal("1e-12")
    assert expected_profit(
        exact, replicas=REPLICAS, cheat_cost=COST, slash_bond="0").copy_abs() < Decimal("1e-11")


def test_degenerate_parameters_are_rejected():
    with pytest.raises(EconomicsError):
        run(audit_rate=1.5)
    with pytest.raises(EconomicsError):
        run(audit_rate=float("nan"))
    with pytest.raises(EconomicsError):
        run(replicas=1)
    with pytest.raises(EconomicsError):
        run(trials=0)
    with pytest.raises(ValueError):
        run(cheat_cost="-1")
    with pytest.raises(ValueError):
        run(slash_bond="-1")
    with pytest.raises(EconomicsError):
        run(audit_rate=True)


def test_cli_prints_the_formula_break_even_and_bond_table(capsys):
    assert main(["--trials", "200", "--seed", "1"]) == 0
    output = capsys.readouterr().out
    assert "cheat_expected" in output
    assert "break-even rate" in output
    assert "minimum audit rate vs slash bond" in output
    assert "not a production calibration" in output


def test_cli_rejects_bad_parameters_without_a_traceback(capsys):
    assert main(["--replicas", "9"]) == 2
    captured = capsys.readouterr()
    assert "error:" in captured.err
    assert "replicas" in captured.err
