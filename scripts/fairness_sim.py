"""Compare reward schemes on a mixed fleet (consumer / mid / datacenter).

    python scripts/fairness_sim.py

The pot is fixed (the whitepaper's daily cap); only the share computation
changes.  Prints payouts, Gini and the share each device class captures.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yuki import units  # noqa: E402
from yuki.fairness import (  # noqa: E402
    CONSUMER,
    DATACENTER,
    MID,
    Contribution,
    FairnessPolicy,
    allocate,
)

DAY_CAP = units.as_decimal(1000)
# throughput in units/hour relative to a 3070
SPEED = {CONSUMER: 1.0, MID: 1.3, DATACENTER: 7.5}


def fleet():
    plan = []
    for index in range(20):
        plan.append((CONSUMER, index, 60))
    for index in range(10):
        plan.append((MID, 100 + index, int(60 * SPEED[MID])))
    plan.append((DATACENTER, 900, int(60 * SPEED[DATACENTER])))
    return [
        Contribution(account=bytes([kind_index]) + bytes(31), device_class=kind, tokens=tokens)
        for kind_index, (kind, _index, tokens) in enumerate(plan)
    ]


SCHEMES = {
    "linear (token share)": FairnessPolicy(alpha="1", class_split=False, entity_cap="1"),
    "alpha 0.7": FairnessPolicy(alpha="0.7", class_split=False, entity_cap="1"),
    "quota 70/20/10": FairnessPolicy(alpha="1", class_quota={CONSUMER: "0.7", MID: "0.2", DATACENTER: "0.1"}, entity_cap="1"),
    "quota + alpha 0.7 + cap 20%": FairnessPolicy(
        alpha="0.7",
        class_quota={CONSUMER: "0.7", MID: "0.2", DATACENTER: "0.1"},
        entity_cap="0.2",
    ),
}


def main() -> int:
    contributions = fleet()
    print(f"fleet: 20 consumer (60 u), 10 mid (78 u), 1 datacenter (450 u) | pot {units.format_amount(DAY_CAP, places=0)}\n")
    header = f"{'scheme':<30} {'gini':>6} {'top':>6} {'unissued':>9} {'consumer':>9} {'mid':>7} {'dc':>6}"
    print(header)
    for name, policy in SCHEMES.items():
        result = allocate(DAY_CAP, contributions, policy)
        m = result.metrics
        print(
            f"{name:<30} {m['gini']:>6.3f} {m['top_share']:>6.3f} {m['unissued_share']:>9.3f} "
            f"{m['class_share'][CONSUMER]:>9.3f} {m['class_share'][MID]:>7.3f} {m['class_share'][DATACENTER]:>6.3f}"
        )

    print("\nper-account payouts under the recommended scheme")
    result = allocate(DAY_CAP, contributions, SCHEMES["quota + alpha 0.7 + cap 20%"])
    groups: dict[str, list] = {cls: [] for cls in (CONSUMER, MID, DATACENTER)}
    for item in contributions:
        groups[item.device_class].append(result.payouts.get(item.account, units.ZERO))
    for cls, values in groups.items():
        average = sum(values, units.ZERO) / len(values)
        print(f"  {cls:<11} n={len(values):>2}  avg {units.format_amount(average, places=2):>9}  max {units.format_amount(max(values), places=2)}")
    print(f"\n  unissued {units.format_amount(result.unissued, places=2)} + paid {units.format_amount(DAY_CAP - result.unissued, places=2)} == {units.format_amount(DAY_CAP, places=2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
