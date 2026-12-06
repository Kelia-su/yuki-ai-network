"""Policy sweep for the race layer, using real trained checkpoints.

Training is done once (eight distinct runs); only the allocation policy varies.
That keeps the sweep honest — every reveal passes the real quality gate and
verification — while staying fast enough to scan a grid.

    python scripts/race_sweep.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yuki import units  # noqa: E402
from yuki.race import RaceEngine, RacePolicy  # noqa: E402
from yuki.training import TrainConfig, build_corpus, evaluate, init_params, train_worker  # noqa: E402

DAY_CAP = units.as_decimal(1000)
CFG = TrainConfig(lr=0.5)
REVEAL_TIMES = (10, 18, 45, 150, 400, 12, 260, 90)
STEPS = (140, 110, 90, 70, 60, 50, 40, 30)


def build_world():
    baseline = evaluate(init_params(CFG), CFG, build_corpus(CFG, seed_offset=1000, size=4096))
    results = [
        train_worker(CFG, run_id="sweep", worker=index, shard=index % 4, steps=steps)
        for index, steps in enumerate(STEPS)
    ]
    return baseline, results


def run(policy: RacePolicy, baseline, results):
    engine = RaceEngine(policy=policy, day_cap=DAY_CAP, baseline_loss=baseline)
    for index, (result, at) in enumerate(zip(results, REVEAL_TIMES)):
        engine.commit(bytes([index + 1]) * 32, f"u{index}", result, at=at)
        engine.reveal(bytes([index + 1]) * 32, f"u{index}", result, at=at)
    settlement = engine.settle()
    top = max(settlement.payouts.values()) if settlement.payouts else units.ZERO
    return settlement, top


def main() -> int:
    baseline, results = build_world()
    print(f"8 real checkpoints | baseline {baseline:.3f} | gate <= {baseline - 0.10:.3f}")
    print(f"{'race':>5} {'tie':>4} {'cap':>5} | {'winners':>7} {'cap_hits':>8} "
          f"{'unissued':>10} {'top_share':>10} {'non_win':>8}")
    rows = []
    for race_share in ("0.5", "0.7", "0.85"):
        for tie_window in (0, 30, 120):
            for cap in ("0.10", "0.20", "0.50"):
                policy = RacePolicy(
                    race_share=units.as_decimal(race_share),
                    tie_window=tie_window,
                    per_account_cap=units.as_decimal(cap),
                )
                settlement, top = run(policy, baseline, results)
                metrics = settlement.metrics
                top_share = float(top / DAY_CAP)
                rows.append(
                    (race_share, tie_window, cap, metrics["winner_group"],
                     metrics["cap_hits"], float(settlement.unissued), top_share,
                     metrics["non_winner_rate"])
                )
                print(
                    f"{race_share:>5} {tie_window:>4} {cap:>5} | {metrics['winner_group']:>7} "
                    f"{metrics['cap_hits']:>8} {float(settlement.unissued):>10.2f} "
                    f"{top_share:>10.3f} {metrics['non_winner_rate']:>8.2f}"
                )

    best = min(rows, key=lambda row: (row[4], -row[6]))
    print(f"\nfewest cap hits: race={best[0]} tie={best[1]} cap={best[2]} "
          f"(cap_hits={best[4]}, top_share={best[6]:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
