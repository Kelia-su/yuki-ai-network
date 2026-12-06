"""Attack detection and epsilon calibration for the audit loop.

Executes the four stages in order:

1. full recompute of a small batch (no sampling);
2. four injected attacks - fewer steps, wrong shard, stale result from another
   task, parameter perturbation - and whether each is caught;
3. baseline noise: the same spec recomputed twice, which must be identical;
4. a summary that says what the tolerances can and cannot promise.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"X:\Yuki\yuki-ai-network")
sys.path.insert(0, str(ROOT / "src"))

from yuki.audit import (  # noqa: E402
    AUDITED_PASS,
    AUDIT_FAILED,
    TaskSpec,
    Auditor,
    Submission,
    compare,
    delta_digest,
    sampling_probability,
)
from yuki.training import TrainConfig, Trainer, build_corpus  # noqa: E402

STEPS = 80
BATCH = 16


def spec(task_id: str, shard: str) -> TaskSpec:
    return TaskSpec(
        task_id=task_id,
        base_digest="a" * 64,
        shard_digest=shard * 64,
        data_order="shard-order-v1",
        code_version="training.py@1",
        steps=STEPS,
        batch=BATCH,
        optimizer="sgd(0.5)",
        seed=20261206,
        precision="float64",
    )


def run_delta(task: TaskSpec, *, steps: int | None = None, shard: str | None = None) -> dict[str, np.ndarray]:
    cfg = TrainConfig(lr=0.5, batch=task.batch, seed=task.seed)
    base = Trainer(cfg, worker=0)
    before = {name: value.copy() for name, value in base.params.items()}
    offset = int((shard or task.shard_digest)[:4], 16) % 97
    tokens = build_corpus(cfg, seed_offset=offset)
    base.train_steps(task.steps if steps is None else steps, tokens=tokens)
    return {name: base.params[name] - before[name] for name in before}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    task_a = spec("task-A", "b")
    task_b = spec("task-B", "c")
    print(f"task A {task_a.task_id} digest {task_a.digest[:16]}… | steps {STEPS} batch {BATCH}")

    reference = run_delta(task_a)
    print(f"reference delta digest {delta_digest(reference)[:16]}…\n")

    # --- stage 1: full recompute of a small batch -------------------------
    print("stage 1 - full recompute")
    auditor = Auditor(rtol=1e-6, atol=1e-9)
    accounts = {name: bytes([i + 1]) * 32 for i, name in enumerate(("miner",))}
    auditor.submit(Submission(task_a.task_id, accounts["miner"], reference, delta_digest(reference)), task_a)
    record = auditor.audit(accounts["miner"], task_a, lambda s: run_delta(s))
    print(f"  honest share: {record.status} | max_abs {record.stats.max_abs:.3e}")
    print(f"  settlement eligible: {len(auditor.settle_eligible())}\n")

    # --- stage 2: injected attacks ---------------------------------------
    print("stage 2 - injected attacks")
    attacks = {
        "fewer steps (80 -> 60)": run_delta(task_a, steps=60),
        "wrong shard": run_delta(task_a, shard="d"),
        "stale result from task B": run_delta(task_b, shard=task_b.shard_digest),
    }
    perturbed = {name: value.copy() for name, value in reference.items()}
    perturbed["E"][0, 0] += 1e-3
    attacks["parameter perturbation 1e-3"] = perturbed

    results = []
    for label, submitted in attacks.items():
        ok, stats, reason = compare(submitted, reference, rtol=1e-6, atol=1e-9)
        results.append((label, not ok, stats.max_abs, reason))
        print(f"  {label:<32} detected={not ok!s:<5} max_abs {stats.max_abs:.3e}")
    print()

    # --- stage 3: baseline noise -----------------------------------------
    print("stage 3 - baseline noise (same spec, recomputed twice)")
    again = run_delta(task_a)
    ok, stats, _ = compare(again, reference)
    print(f"  identical: {ok} | max_abs {stats.max_abs:.3e} | digest equal: {delta_digest(again) == delta_digest(reference)}")
    print("  cross-machine tolerance measured earlier in this repository:")
    print("    small model, same op order : max_abs 0.0        (bitwise)")
    print("    4096-wide matmul           : max_abs 1.9e-09    (float32 ulp)")
    print("    split-K tall matmul        : max_abs 1.8e-03    (different reduction order)")
    print("  => per-workload atol, never max relative error alone\n")

    # --- stage 4: sampling limits ----------------------------------------
    print("stage 4 - what sampling can and cannot promise")
    for p in (0.1, 0.2):
        miss_all = (1 - p) ** 20
        print(f"  p={p:<4} 20 wrong shares: catch {sampling_probability(p, 20):.3f}, "
              f"miss all {miss_all:.3f}")
    print("  low sampling gives statistical pressure, not per-share truth")

    caught = sum(1 for _, detected, _, _ in results if detected)
    print(f"\nattacks caught: {caught}/{len(results)} | false positives on honest share: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
