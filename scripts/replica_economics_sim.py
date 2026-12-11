"""Replica economics Monte Carlo for Yuki.

    python scripts/replica_economics_sim.py
    python scripts/replica_economics_sim.py --cheat-cost 0.5 --audit-rate 0.05 \\
        --slash-bond 10 --replicas 3 --trials 10000 --seed 20261211

The unit of attack is one fabricated replica group: an attacker makes every slot of a
group report an agreeing result that was never computed.  The coordinator accepts the
group unless an independent spot-check replays it, so per fabricated group

    cheat_expected  = (1 - audit_rate) * group_reward - cheat_cost
    expected_profit = cheat_expected - audit_rate * slash_bond

and cheating is deterred when ``cheat_expected < audit_rate * slash_bond``.  The script
reports that comparison, the break-even audit rate and a table of the minimum audit rate
for a range of bonds.

This is a model, not a production calibration.  Rewards are normalised to one settlement
weight unit per replica slot, a spot-check is assumed to detect every fabrication, and
nothing here reads chain state or changes the protocol.  See
``docs/replica-economics-simulation.md`` for the assumptions and the limits of the claim.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal, localcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yuki import units  # noqa: E402

#: A replica group holds 2..8 slots in the protocol (``NativeNode.create_replica_group``).
MIN_REPLICAS = 2
MAX_REPLICAS = 8

#: The model normalises a group's settlement weight to one unit per slot, so a fabricated
#: group of n slots claims n units.  Every other amount is quoted in the same unit; the
#: break-even rate is a ratio, so the absolute value of the unit cancels.
WEIGHT_PER_SLOT = units.as_decimal(1)

DEFAULT_TRIALS = 10_000
MAX_TRIALS = 1_000_000
DEFAULT_SEED = 20261211

#: Multipliers of ``--slash-bond`` shown in the minimum-audit-rate table.
BOND_MULTIPLIERS = (
    units.as_decimal("0.5"),
    units.as_decimal(1),
    units.as_decimal(2),
    units.as_decimal(5),
    units.as_decimal(10),
    units.as_decimal(100),
)

#: Display grid for probabilities, also used by :func:`min_audit_rate` to round the
#: configuration minimum *up*: at or above the shown rate expected profit is non-positive.
RATE_QUANTUM = Decimal("0.000001")

#: Display precision for amounts; settlement itself uses ``units.DECIMALS`` (1e-12).
AMOUNT_PLACES = 6


class EconomicsError(ValueError):
    """Bad parameters or a degenerate case the model refuses to guess about."""


# -- parameter validation ----------------------------------------------------

def _rate(value) -> Decimal:
    """Accept a probability as int/str/Decimal/float and return an exact Decimal."""
    if isinstance(value, bool):
        raise EconomicsError("audit rate must be a number in [0, 1]")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise EconomicsError("audit rate must be finite")
        rate = Decimal(str(value))
    elif isinstance(value, (int, Decimal, str)):
        try:
            rate = Decimal(value)
        except (ArithmeticError, ValueError) as exc:
            raise EconomicsError(f"not an audit rate: {value!r}") from exc
    else:
        raise EconomicsError(
            f"unsupported audit rate type {type(value).__name__}; "
            "pass int, str, Decimal or float"
        )
    if not rate.is_finite():
        raise EconomicsError("audit rate must be finite")
    if not (units.ZERO <= rate <= units.as_decimal(1)):
        raise EconomicsError(f"audit rate must be in [0, 1]: {rate}")
    return rate


def _replicas(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EconomicsError("replicas must be an integer")
    if not MIN_REPLICAS <= value <= MAX_REPLICAS:
        raise EconomicsError(
            f"replicas must be in [{MIN_REPLICAS}, {MAX_REPLICAS}] to match the "
            "protocol's replica-group slot count"
        )
    return value


def _trials(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EconomicsError("trials must be an integer")
    if not 1 <= value <= MAX_TRIALS:
        raise EconomicsError(f"trials must be in [1, {MAX_TRIALS}]")
    return value


def _amount(value, *, field: str) -> Decimal:
    """Parse a non-negative amount with the package's decimal money rules."""
    return units.parse(value, field=field)


def _divide(numerator: Decimal, denominator: Decimal) -> Decimal:
    """Exact-as-the-context-allows division, without touching global context."""
    with localcontext() as ctx:
        ctx.prec = units.PRECISION
        return numerator / denominator


# -- analytic model ----------------------------------------------------------

def group_reward(replicas: int) -> Decimal:
    """Settlement weight a fabricated group of ``replicas`` slots claims."""
    return units.floor_amount(WEIGHT_PER_SLOT * _replicas(replicas))


def cheat_expected(audit_rate, *, replicas: int, cheat_cost) -> Decimal:
    """Expected profit per group before the bond forfeiture.

    ``(1 - audit_rate) * group_reward - cheat_cost``.  The fabrication cost is paid on
    every attempt, including one that is caught, and a caught group earns no reward.
    """
    rate = _rate(audit_rate)
    reward = group_reward(replicas)
    cost = _amount(cheat_cost, field="cheat_cost")
    with localcontext() as ctx:
        ctx.prec = units.PRECISION
        return (units.as_decimal(1) - rate) * reward - cost


def expected_profit(audit_rate, *, replicas: int, cheat_cost, slash_bond) -> Decimal:
    """Expected profit per fabricated group: ``cheat_expected - audit_rate * bond``."""
    rate = _rate(audit_rate)
    bond = _amount(slash_bond, field="slash_bond")
    with localcontext() as ctx:
        ctx.prec = units.PRECISION
        return cheat_expected(rate, replicas=replicas, cheat_cost=cheat_cost) - rate * bond


def break_even_audit_rate(*, replicas: int, cheat_cost, slash_bond) -> Decimal:
    """Rate a at which expected profit is exactly zero.

    Solving ``(1 - a) * R - C = a * B`` gives ``a = (R - C) / (R + B)``.  When the
    reward does not exceed the cost (``R <= C``) cheating is unprofitable even at a
    zero audit rate and this returns zero.
    """
    reward = group_reward(replicas)
    cost = _amount(cheat_cost, field="cheat_cost")
    bond = _amount(slash_bond, field="slash_bond")
    margin = reward - cost
    if margin <= units.ZERO:
        return units.ZERO
    return _divide(margin, reward + bond)


def min_audit_rate(bond, *, replicas: int, cheat_cost) -> Decimal:
    """Break-even rate for ``bond``, rounded up to ``RATE_QUANTUM``.

    This is the number to put in a configuration: a rate at or above it cannot leave the
    attacker a positive expected profit.  The rounding is upward, so it never understates
    the audit the model asks for.
    """
    raw = break_even_audit_rate(
        replicas=replicas, cheat_cost=cheat_cost, slash_bond=bond)
    with localcontext() as ctx:
        ctx.prec = units.PRECISION
        return raw.quantize(RATE_QUANTUM, rounding=ROUND_CEILING)


def min_bond_for(audit_rate, *, replicas: int, cheat_cost) -> Decimal | None:
    """Smallest bond strictly above this value that deters, or None if none can.

    From ``cheat_expected < audit_rate * bond``: ``bond > cheat_expected / audit_rate``.
    At a zero audit rate, or when ``cheat_expected <= 0``, no finite bond is needed.
    """
    rate = _rate(audit_rate)
    gain = cheat_expected(rate, replicas=replicas, cheat_cost=cheat_cost)
    if rate == units.ZERO or gain <= units.ZERO:
        return None
    return _divide(gain, rate)


# -- Monte Carlo -------------------------------------------------------------

@dataclass(frozen=True)
class Simulation:
    """Outcome of one seeded run of fabricated groups.

    All money fields are exact :class:`~decimal.Decimal` amounts.  ``net_profit`` is
    derived from the recorded components and is not stored, so an accounting mismatch
    cannot be represented: ``net = rewards - costs - forfeits`` by construction.
    """

    trials: int
    replicas: int
    audit_rate: Decimal
    caught: int
    escaped: int
    reward_total: Decimal
    cheat_cost_total: Decimal
    forfeit_total: Decimal

    @property
    def net_profit(self) -> Decimal:
        """Total simulated profit across all trials."""
        return self.reward_total - self.cheat_cost_total - self.forfeit_total

    @property
    def mean_profit(self) -> Decimal:
        """Simulated profit per fabricated group."""
        return _divide(self.net_profit, Decimal(self.trials))

    @property
    def caught_rate(self) -> Decimal:
        """Share of groups that were spot-checked."""
        return _divide(Decimal(self.caught), Decimal(self.trials))


def simulate(*, audit_rate, replicas: int, cheat_cost, slash_bond,
             trials: int = DEFAULT_TRIALS, seed: int = DEFAULT_SEED) -> Simulation:
    """Run ``trials`` independent Bernoulli spot-checks over fabricated groups.

    The draw is an independent ``random()`` per group from a local ``random.Random``, so
    the same arguments always reproduce the same run and no global RNG state is touched.
    """
    rate = _rate(audit_rate)
    slots = _replicas(replicas)
    cost = _amount(cheat_cost, field="cheat_cost")
    bond = _amount(slash_bond, field="slash_bond")
    count = _trials(trials)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise EconomicsError("seed must be an integer")
    if not -2 ** 63 <= seed < 2 ** 63:
        raise EconomicsError("seed must fit a signed 64-bit integer")

    reward = group_reward(slots)
    rng = random.Random(seed)
    threshold = float(rate)
    caught = 0
    for _ in range(count):
        if rng.random() < threshold:
            caught += 1
    escaped = count - caught
    return Simulation(
        trials=count,
        replicas=slots,
        audit_rate=rate,
        caught=caught,
        escaped=escaped,
        reward_total=reward * escaped,
        cheat_cost_total=cost * count,
        forfeit_total=bond * caught,
    )


def standard_error(simulation: Simulation, *, replicas: int, cheat_cost,
                   slash_bond) -> Decimal:
    """Standard error of the total net profit under the model's two-point distribution.

    Used only to check that the seeded Monte Carlo total is within chance of the formula;
    unlike the amounts it is a statistical bound, not a protocol quantity.
    """
    rate = simulation.audit_rate
    tail = units.as_decimal(1) - rate
    reward = group_reward(replicas)
    cost = _amount(cheat_cost, field="cheat_cost")
    bond = _amount(slash_bond, field="slash_bond")
    mean = expected_profit(rate, replicas=replicas, cheat_cost=cheat_cost,
                           slash_bond=slash_bond)
    accepted = reward - cost - mean
    inspected = -(cost + bond) - mean
    with localcontext() as ctx:
        ctx.prec = units.PRECISION
        variance = tail * accepted * accepted + rate * inspected * inspected
        return (variance * Decimal(simulation.trials)).sqrt()


# -- output ------------------------------------------------------------------

def format_rate(rate: Decimal) -> str:
    """Short display rendering of a probability.

    This is presentation only: the safe, rounded-up value for configuration is
    :func:`min_audit_rate`, which rounds before it returns.
    """
    with localcontext() as ctx:
        ctx.prec = units.PRECISION
        shown = rate.quantize(RATE_QUANTUM, rounding=ROUND_HALF_UP)
        return format(shown, "f")


def format_percent(rate: Decimal) -> str:
    """Human percentage rendering of a probability."""
    return f"{format(rate * Decimal(100), '.4f')}%"


def _money(value: Decimal) -> str:
    return units.format_amount(value, places=AMOUNT_PLACES)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Monte Carlo model of fabricated replica groups versus an independent "
            "spot-check and a forfeited bond. This is a model, not production "
            "calibration."
        ),
    )
    parser.add_argument(
        "--cheat-cost", default="0.5",
        help="decimal cost of fabricating one group in weight units (default: 0.5)")
    parser.add_argument(
        "--audit-rate", type=float, default=0.05,
        help="independent spot-check probability per group in [0, 1] (default: 0.05)")
    parser.add_argument(
        "--slash-bond", default="10",
        help="decimal bond forfeited per caught group, weight units (default: 10)")
    parser.add_argument(
        "--replicas", type=int, default=3,
        help=f"slots per fabricated group in [{MIN_REPLICAS}, {MAX_REPLICAS}] "
             "(default: 3)")
    parser.add_argument(
        "--trials", type=int, default=DEFAULT_TRIALS,
        help=f"fabricated groups to simulate, at most {MAX_TRIALS} "
             f"(default: {DEFAULT_TRIALS})")
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED,
        help=f"seed for the local random.Random (default: {DEFAULT_SEED})")
    return parser


def _print_inputs(slots: int, rate: Decimal, cost: Decimal, bond: Decimal,
                  trials: int, seed: int) -> None:
    print("replica economics model - fabricated groups vs independent spot-check")
    print("(a model, not a production calibration; amounts are exact decimals)")
    print()
    print("inputs")
    print(f"  replicas            {slots} slots, one weight unit per slot -> "
          f"group reward {_money(group_reward(slots))}")
    print(f"  cheat cost          {_money(cost)} per fabricated group")
    print(f"  slash bond          {_money(bond)} per caught group")
    print(f"  audit rate          {format_rate(rate)} ({format_percent(rate)}), "
          "independent per group")
    print(f"  trials              {trials}")
    print(f"  seed                {seed}")


def _print_simulation(simulation: Simulation) -> None:
    print()
    print("monte carlo")
    print(f"  fabricated groups   {simulation.trials}")
    print(f"  spot-checked        {simulation.caught} "
          f"({format_percent(simulation.caught_rate)})")
    print(f"  escaped             {simulation.escaped}")
    print(f"  rewards earned      {_money(simulation.reward_total)}")
    print(f"  cheat costs paid    {_money(simulation.cheat_cost_total)}")
    print(f"  bonds forfeited     {_money(simulation.forfeit_total)}")
    print(f"  net profit          {_money(simulation.net_profit)}")
    print(f"  mean per group      {_money(simulation.mean_profit)}")


def _print_analytic(slots: int, rate: Decimal, cost: Decimal, bond: Decimal,
                    trials: int) -> None:
    reward = group_reward(slots)
    cheat = cheat_expected(rate, replicas=slots, cheat_cost=cost)
    profit = expected_profit(rate, replicas=slots, cheat_cost=cost, slash_bond=bond)
    break_even = break_even_audit_rate(
        replicas=slots, cheat_cost=cost, slash_bond=bond)
    print()
    print("analytic")
    print(f"  cheat_expected      = (1 - {format_rate(rate)}) * {_money(reward)} - "
          f"{_money(cost)} = {_money(cheat)}")
    print(f"  expected_profit     = {_money(cheat)} - {format_rate(rate)} * "
          f"{_money(bond)} = {_money(profit)} per group")
    print(f"  expected net        = {_money(profit * trials)} over {trials} groups")
    print(f"  break-even rate     = ({_money(reward)} - {_money(cost)}) / "
          f"({_money(reward)} + {_money(bond)}) = {format_rate(break_even)}")
    if reward <= cost:
        print("                        reward <= cheat cost, so the break-even rate is "
              "zero by convention")
    print()

    threshold = rate * bond
    if profit < units.ZERO:
        verdict = "deterred: cheat_expected < audit_rate * slash_bond"
    elif profit == units.ZERO:
        verdict = "break-even: cheat_expected == audit_rate * slash_bond"
    else:
        verdict = "PROFITABLE: cheat_expected > audit_rate * slash_bond"
    print(f"  condition           {_money(cheat)} < {_money(threshold)}? -> {verdict}")

    if cheat <= units.ZERO:
        print("  current rate        cheating is unprofitable even with no bond")
    elif rate == units.ZERO:
        print("  current rate        0: no finite bond can deter a positive cheat gain")
    else:
        required = min_bond_for(rate, replicas=slots, cheat_cost=cost)
        print(f"  current rate        a bond above {_money(required)} would deter "
              f"at {format_rate(rate)}")


def _print_bond_table(slots: int, rate: Decimal, cost: Decimal, bond: Decimal) -> None:
    print()
    print("minimum audit rate vs slash bond")
    print("  (rates at or above the listed value keep expected profit non-positive;")
    print(f"   profit is per group at the current rate of {format_percent(rate)})")
    header = (f"  {'bond':>12}  {'min audit rate':>14}  "
              f"{'profit at current rate':>22}  status")
    print(header)
    for multiplier in BOND_MULTIPLIERS:
        row_bond = units.floor_amount(bond * multiplier)
        required = min_audit_rate(row_bond, replicas=slots, cheat_cost=cost)
        profit = expected_profit(rate, replicas=slots, cheat_cost=cost,
                                 slash_bond=row_bond)
        note = "deterred" if profit < units.ZERO else (
            "break-even" if profit == units.ZERO else "profitable")
        print(f"  {_money(row_bond):>12}  {format_rate(required):>14}  "
              f"{_money(profit):>22}  {note}")


def _print_check(simulation: Simulation, *,
                 replicas: int, cheat_cost, slash_bond) -> None:
    profit = expected_profit(simulation.audit_rate, replicas=replicas,
                             cheat_cost=cheat_cost, slash_bond=slash_bond)
    expected_total = profit * simulation.trials
    difference = simulation.net_profit - expected_total
    sigma = standard_error(simulation, replicas=replicas,
                           cheat_cost=cheat_cost, slash_bond=slash_bond)
    limit = sigma * Decimal(3)
    if limit > units.ZERO:
        inside = difference.copy_abs() <= limit
    else:
        inside = difference == units.ZERO
    print()
    print("seeded monte carlo vs analytic")
    print(f"  simulated net       {_money(simulation.net_profit)}")
    print(f"  expected net        {_money(expected_total)}")
    print(f"  difference          {_money(difference)} "
          f"(3-sigma bound {_money(limit)}) -> {'consistent' if inside else 'review'}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        slots = _replicas(args.replicas)
        rate = _rate(args.audit_rate)
        cost = _amount(args.cheat_cost, field="cheat_cost")
        bond = _amount(args.slash_bond, field="slash_bond")
        trials = _trials(args.trials)
        simulation = simulate(audit_rate=rate, replicas=slots, cheat_cost=cost,
                              slash_bond=bond, trials=trials, seed=args.seed)
    except (EconomicsError, units.AmountError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    _print_inputs(slots, rate, cost, bond, trials, args.seed)
    _print_simulation(simulation)
    _print_analytic(slots, rate, cost, bond, trials)
    _print_bond_table(slots, rate, cost, bond)
    _print_check(simulation, replicas=slots, cheat_cost=cost, slash_bond=bond)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
