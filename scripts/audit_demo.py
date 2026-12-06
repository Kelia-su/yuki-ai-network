"""Task-locked share, full replay, tolerance check, audit record, settlement gate.

Run:  python scripts/audit_demo.py

Uses the numpy training loop as the "task": the pool fixes the spec, the miner
reports a delta, the auditor recomputes the whole short segment from the fixed
baseline and only audited-pass shares reach settlement.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"X:\Yuki\yuki-ai-network")
sys.path.insert(0, str(ROOT / "src"))

from yuki import units  # noqa: E402
from yuki.audit import (  # noqa: E402
    AUDITED_PASS,
    AUDIT_FAILED,
    NOT_SAMPLED,
    PENDING_REVIEW,
    TaskSpec,
    Auditor,
    Submission,
    delta_digest,
    sampling_probability,
)
from yuki.training import TrainConfig, Trainer, build_corpus  # noqa: E402

STEPS = 120


def base_and_corpus(spec: TaskSpec):
    cfg = TrainConfig(lr=0.5, batch=spec.batch, seed=spec.seed)
    base = Trainer(cfg, worker=0)
    before = {name: value.copy() for name, value in base.params.items()}
    tokens = build_corpus(cfg, seed_offset=int(spec.shard_digest[:4], 16) % 97)
    return cfg, base, before, tokens


def run_steps(spec: TaskSpec, steps: int) -> dict[str, np.ndarray]:
    cfg, trainer, before, tokens = base_and_corpus(spec)
    trainer.train_steps(steps, tokens=tokens)
    return {name: trainer.params[name] - before[name] for name in before}


def recompute(spec: TaskSpec) -> dict[str, np.ndarray]:
    return run_steps(spec, spec.steps)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    spec = TaskSpec(
        task_id="task-0001",
        base_digest="a" * 64,
        shard_digest="b" * 64,
        data_order="shard-order-v1",
        code_version="training.py@1",
        steps=STEPS,
        batch=16,
        optimizer="sgd(0.5)",
        seed=20261206,
        precision="float64",
    )
    print(f"task {spec.task_id} steps {spec.steps} batch {spec.batch} seed {spec.seed}")
    print(f"spec digest {spec.digest[:16]}…\n")

    honest = run_steps(spec, spec.steps)
    lazy = run_steps(spec, spec.steps - 20)      # ran fewer steps than claimed
    wrong_shard = run_steps(spec, spec.steps)    # same steps, different data would differ

    auditor = Auditor(rtol=1e-6, atol=1e-9)
    accounts = {name: bytes([index + 1]) * 32 for index, name in enumerate(("honest", "lazy", "unjudged"))}

    auditor.submit(Submission(spec.task_id, accounts["honest"], honest, delta_digest(honest)), spec)
    auditor.submit(Submission(spec.task_id, accounts["lazy"], lazy, delta_digest(lazy),
                              status="received"), spec)
    auditor.submit(Submission(spec.task_id, accounts["unjudged"], wrong_shard,
                              delta_digest(wrong_shard)), spec)

    honest_record = auditor.audit(accounts["honest"], spec, recompute)
    lazy_record = auditor.audit(accounts["lazy"], spec, recompute)
    auditor.mark_not_sampled(accounts["unjudged"], spec)

    print(f"honest:      {honest_record.status:<14} {honest_record.reason}")
    print(f"  stats      max_abs {honest_record.stats.max_abs:.3e} mean_rel {honest_record.stats.mean_rel:.3e}")
    print(f"lazy:        {lazy_record.status:<14} {lazy_record.reason}")
    print(f"  stats      max_abs {lazy_record.stats.max_abs:.3e}")
    print(f"unjudged:    {auditor.records()[2].status:<14} {auditor.records()[2].reason}")

    eligible = auditor.settle_eligible()
    print(f"\nsettlement eligible: {len(eligible)} of {len(auditor.records())} "
          f"({[record.status for record in auditor.records()]})")
    print(f"status counts: {auditor.status_counts()}")

    print("\nsampling math (independent failures, caught if sampled):")
    for p in (0.1, 0.2, 1.0):
        print(f"  p={p:<4} 20 bad shares -> probability at least one caught "
              f"{sampling_probability(p, 20):.3f}")

    print("\nconclusion: a not-sampled share is not a pass, and a failed audit is a "
          "review trigger, not an automatic conviction.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
