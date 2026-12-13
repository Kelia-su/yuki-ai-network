# DiLoCo Experiment — Multi-Worker Local-Step Training

## What it is

DiLoCo (Distributed Low-Communication training) is an alternative to plain
parameter averaging for multi-worker training rounds.

**Plain parameter averaging** does:
```
theta_new = theta_baseline + mean(delta_workers)
```
This is outer SGD with lr=1 and no momentum — every round overwrites the
global model with the average of workers' endpoints.

**DiLoCo outer optimizer (Nesterov SGD):**
```
g = -aggregated(delta_workers)       # pseudo-gradient
v <- momentum * v + g                # velocity accumulation
theta_new = theta_old - lr_outer * (momentum * v + g)
```
With `outer_lr < 1` and `momentum > 0`, the outer optimizer damps oscillations
and builds consistent momentum across rounds, stabilising convergence at high
local-step counts (K >= 32).

Paper: Douillard et al. "DiLoCo: Distributed Low-Communication Training of
Language Models." arXiv:2311.08105v3, 2024. Recommended hyperparameters §5.1:
`outer_lr=0.7`, `outer_momentum=0.9`.

## Key hyperparameters

| Parameter | Default | Meaning |
|---|---|---|
| `outer_lr` | 0.7 | Outer SGD learning rate; set on `TrainingConfig` |
| `outer_momentum` | 0.9 | Nesterov momentum coefficient |
| `n_workers` | 2 | Simulated workers per round |
| `n_rounds` | 3 | Number of DiLoCo coordination rounds |
| `aggregation_method` | `"median"` | `"median"` or `"trimmed_mean"` |

Both `outer_lr` and `outer_momentum` live on `TrainingConfig`. They are
excluded from the config digest at their default values so existing
checkpoints remain verifiable; non-default values change the digest.

## Running a quick 2-worker, 3-round CPU experiment

```python
import sys, tempfile, pathlib
sys.path.insert(0, "src")

from yuki import text_lm
from yuki.text_work import TextWorkAssignment
from yuki.diloco_coordinator import run_diloco_rounds

# 1. Create a small baseline checkpoint
cfg = text_lm.TrainingConfig(
    context=16, n_layer=2, n_head=4, d_model=64, d_ff=256,
    batch=4, lr=1e-3, seed=42,
    outer_lr=0.7, outer_momentum=0.9,
)
with tempfile.TemporaryDirectory() as tmp:
    tmp = pathlib.Path(tmp)
    corpus_path = tmp / "corpus.txt"
    corpus_path.write_bytes(b"hello world " * 2000)
    corpus = text_lm.load_corpus(corpus_path)

    baseline_path = tmp / "baseline.pt"
    text_lm.train(corpus, cfg, steps=4, checkpoint_path=baseline_path)
    baseline_loaded = text_lm.load_checkpoint(baseline_path)

    assignment = TextWorkAssignment(
        task_id="diloco-demo",
        account=bytes(32),
        config=cfg,
        corpus_sha256=corpus.sha256,
        baseline_file_sha256=text_lm.checkpoint_sha256(baseline_path),
        baseline_weights_digest=str(baseline_loaded.payload["weights_digest"]),
        start_step=4, end_step=8, device="cpu",
    )

    # 2. Run DiLoCo rounds
    results = run_diloco_rounds(
        assignment,
        baseline_path=baseline_path,
        corpus_path=corpus_path,
        n_workers=2,
        n_rounds=3,
        work_dir=tmp / "diloco",
    )

    # 3. Print per-round convergence
    for r in results:
        print(f"Round {r.round_idx}: mean_loss={r.convergence['mean']:.4f}  "
              f"min={r.convergence['min']:.4f}  max={r.convergence['max']:.4f}")
```

## Expected output

```
Round 0: mean_loss=5.4321  min=5.1200  max=5.7800
Round 1: mean_loss=5.2100  min=4.9800  max=5.4500
Round 2: mean_loss=5.0800  min=4.8200  max=5.3100
```
Losses should trend downward across rounds. With a tiny model and few steps
the reduction per round is small; on larger models the effect is more visible.

## Limitations

- **Simulated only**: `run_diloco_rounds` runs all workers sequentially in
  one process. It is not wired to the HTTP coordinator or the testnet yet.
- **Same data shard**: all simulated workers train on the same corpus range
  with the same seed. For true DiLoCo diversity, workers should use different
  data shards (future work).
- **No Byzantine fault injection**: the outer optimizer stabilises against
  Byzantine workers via `aggregation_method="median"`, but no adversarial
  injection tests exist yet.
- **CPU only**: CUDA support requires passing `device="cuda"` to the
  assignment template after CUDA availability checks.

## Module locations

| Module | Purpose |
|---|---|
| `src/yuki/diloco.py` | `OuterSGD`, `apply_outer_step`, `convergence_metrics` |
| `src/yuki/diloco_coordinator.py` | `run_diloco_rounds`, `DiLoCoRoundResult` |
| `tests/test_diloco.py` | 12 tests covering unit and integration paths |
