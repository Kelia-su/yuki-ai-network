"""Race-mechanism simulation: does the design survive contact with behaviour?

Run:  python scripts/race_sim.py
Prints the settlement and the three rates the design has to keep sane:
plagiarism, non-winner (late) rate and per-account cap hits.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yuki.race import RaceEngine, RacePolicy  # noqa: E402
from yuki.training import TrainConfig, build_corpus, evaluate, init_params, train_worker  # noqa: E402
from yuki import units  # noqa: E402

DAY_CAP = units.as_decimal(1000)
POLICY = RacePolicy(quality_delta=0.10)


def main() -> int:
    cfg = TrainConfig(lr=0.5)
    baseline = evaluate(init_params(cfg), cfg, build_corpus(cfg, seed_offset=1000, size=4096))
    engine = RaceEngine(policy=POLICY, day_cap=DAY_CAP, baseline_loss=baseline)
    print(f"day cap {units.format_amount(DAY_CAP, places=2)} | baseline val loss {baseline:.3f} | "
          f"gate <= {baseline - POLICY.quality_delta:.3f}")

    # (account, steps, reveal time, copies worker 0?)
    plan = [
        (0, 120, 10, False),   # fast and thorough -> likely winner
        (1, 90, 25, False),    # just inside the tie window
        (2, 60, 90, False),    # valid, clearly late
        (3, 60, 95, True),     # copies worker 0's weights -> plagiarism
        (4, 5, 12, False),     # starts fast, quality gate rejects
        (5, 600, 400, False),  # huge token share -> cap should bite
        (6, 80, 180, False),   # late
        (7, 70, 240, False),   # late
    ]
    results = {}
    for account, steps, at, copies in plan:
        if copies:
            results[account] = results[0]
        else:
            results[account] = train_worker(
                cfg, run_id="sim", worker=account, shard=account % 3, steps=steps
            )
        engine.commit(bytes([account + 1]) * 32, f"sim-w{account}", results[account], at=at)

    for account, steps, at, _copies in plan:
        reveal = engine.reveal(bytes([account + 1]) * 32, f"sim-w{account}", results[account], at=at)
        tag = "valid" if reveal.valid else f"REJECT ({reveal.reason})"
        print(f"  account {account}: {steps:>3} steps, {reveal.tokens:>5} tokens, "
              f"val {reveal.val_loss:.3f}, revealed at {at:>3} -> {tag}")

    settlement = engine.settle()
    print("\nsettlement")
    for account in sorted(settlement.payouts, key=lambda a: a[0]):
        print(f"  account {account[0] - 1}: {units.format_amount(settlement.payouts[account])}")
    print(f"  race paid {units.format_amount(settlement.race_paid)} | "
          f"public paid {units.format_amount(settlement.public_paid)} | "
          f"unissued {units.format_amount(settlement.unissued)}")

    print("\nmetrics")
    for key, value in settlement.metrics.items():
        print(f"  {key:<20} {value}")

    # Invariants: never pay more than the cap, never exceed the per-account cap.
    cap = units.floor8(settlement.public_pool * POLICY.per_account_cap)
    assert settlement.total_paid() + settlement.unissued == DAY_CAP, "supply mismatch"
    for account, amount in settlement.payouts.items():
        assert amount >= units.ZERO, f"negative payout for {account.hex()[:8]}"
    print(f"\n  total paid {units.format_amount(settlement.total_paid())} + unissued "
          f"{units.format_amount(settlement.unissued)} == {units.format_amount(DAY_CAP)}  OK")
    print(f"  public per-account cap {units.format_amount(cap)} respected: "
          f"{max(settlement.payouts.values()) <= settlement.race_pool + cap}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
