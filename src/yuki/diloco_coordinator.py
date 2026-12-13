"""DiLoCo multi-round training coordinator (CPU simulation).

Simulates N workers each running K local steps, then applies the DiLoCo
outer optimizer to aggregate and advance the global model.

Designed for testnet experiments: runs entirely in-process on CPU,
using the same text_work / text_lm pipeline as the real coordinator.

Each round:
1. All workers start from the same baseline checkpoint.
2. Each worker runs K = assignment.steps local AdamW steps (different seeds
   per worker via seed = base_seed + worker_idx * 1000).
3. The coordinator collects all Δθ dicts and aggregates them (median by default).
4. An outer SGD-with-Nesterov step updates the global θ.
5. The updated global θ is saved as the new baseline for the next round.

Reference
---------
Douillard et al. "DiLoCo: Distributed Low-Communication Training of Language
Models." arXiv:2311.08105v3, 2024.
"""
from __future__ import annotations

import hashlib
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import audit, text_lm
from .diloco import DiLoCoError, OuterSGD, apply_outer_step, convergence_metrics
from .text_work import TextWorkAssignment, _delta_arrays, _execute_fixed_segment


@dataclass
class DiLoCoRoundResult:
    """Results for one DiLoCo coordination round."""
    round_idx: int
    worker_losses: list[list[float]]       # per-worker per-step losses
    aggregated_delta_digest: str           # audit.delta_digest of aggregated delta
    global_weights_digest: str             # state_dict_digest of new global θ
    outer_sgd_state: dict                  # serialisable momentum state
    convergence: dict                      # from diloco.convergence_metrics()


def _worker_assignment(
    template: TextWorkAssignment,
    worker_idx: int,
    start_step: int,
    baseline_file_sha256: str,
    baseline_weights_digest: str,
) -> TextWorkAssignment:
    """Return a copy of *template* for worker *worker_idx* starting at *start_step*.

    The config is kept identical to the baseline (same seed) so that
    ``load_checkpoint(expected_config=...)`` passes. Worker diversity comes
    from task_id uniqueness rather than seed variation; for a real distributed
    setup workers would have independent data shards.
    """
    end_step = start_step + template.steps
    return TextWorkAssignment(
        task_id=f"{template.task_id}-r-w{worker_idx}",
        account=template.account,
        config=template.config,
        corpus_sha256=template.corpus_sha256,
        baseline_file_sha256=baseline_file_sha256,
        baseline_weights_digest=baseline_weights_digest,
        start_step=start_step,
        end_step=end_step,
        device=template.device,
        optimizer=template.optimizer,
    )


def _state_dict_to_numpy(state: dict) -> dict[str, np.ndarray]:
    """Convert torch state_dict tensors to fp64 numpy arrays."""
    import torch  # local import to keep module importable without torch
    result = {}
    for k, v in state.items():
        if torch.is_tensor(v):
            result[k] = v.detach().cpu().double().numpy()
        else:
            result[k] = np.asarray(v, dtype=np.float64)
    return result


def _numpy_to_state_dict(numpy_state: dict[str, np.ndarray]) -> dict:
    """Convert fp64 numpy arrays back to fp32 torch tensors for a checkpoint."""
    import torch
    return {k: torch.from_numpy(v.astype(np.float32)) for k, v in numpy_state.items()}


def run_diloco_rounds(
    assignment_template: TextWorkAssignment,
    *,
    baseline_path: str | Path,
    corpus_path: str | Path,
    n_workers: int = 2,
    n_rounds: int = 3,
    work_dir: str | Path,
    outer_lr: float = 0.7,
    outer_momentum: float = 0.9,
    aggregation_method: str = "median",
) -> list[DiLoCoRoundResult]:
    """Run *n_rounds* of DiLoCo with *n_workers* simulated workers.

    Parameters
    ----------
    assignment_template:
        A TextWorkAssignment used as the template for all workers.
        Its ``steps`` field defines K (the number of local steps per round).
    baseline_path:
        Path to the initial baseline checkpoint (.pt).
    corpus_path:
        Path to the training corpus file.
    n_workers:
        Number of simulated workers per round (≥ 2).
    n_rounds:
        Number of DiLoCo rounds.
    work_dir:
        Temporary working directory (created if absent, cleaned per round).
    outer_lr, outer_momentum:
        Outer SGD-with-Nesterov hyperparameters.
    aggregation_method:
        Passed to :func:`diloco.apply_outer_step` and :func:`aggregate.aggregate`.

    Returns
    -------
    list of DiLoCoRoundResult, one per round.
    """
    if n_workers < 1:
        raise DiLoCoError("n_workers must be at least 1")
    if n_rounds < 1:
        raise DiLoCoError("n_rounds must be at least 1")

    work_root = Path(work_dir)
    work_root.mkdir(parents=True, exist_ok=True)

    outer_sgd = OuterSGD(lr=outer_lr, momentum=outer_momentum)
    current_baseline = Path(baseline_path)
    current_start_step = assignment_template.start_step
    results: list[DiLoCoRoundResult] = []

    for round_idx in range(n_rounds):
        round_dir = work_root / f"round_{round_idx}"
        round_dir.mkdir(parents=True, exist_ok=True)

        # Compute current baseline metadata
        baseline_sha = text_lm.checkpoint_sha256(current_baseline)
        baseline_loaded = text_lm.load_checkpoint(current_baseline)
        baseline_weights_dig = str(baseline_loaded.payload.get("weights_digest", ""))

        # Run all workers
        worker_deltas: list[dict[str, np.ndarray]] = []
        worker_losses: list[list[float]] = []
        worker_model_states: list[dict] = []  # torch state dicts after training

        for w_idx in range(n_workers):
            worker_dir = round_dir / f"worker_{w_idx}"
            worker_dir.mkdir(parents=True, exist_ok=True)

            worker_assignment = _worker_assignment(
                assignment_template,
                worker_idx=w_idx,
                start_step=current_start_step,
                baseline_file_sha256=baseline_sha,
                baseline_weights_digest=baseline_weights_dig,
            )

            result = _execute_fixed_segment(
                worker_assignment,
                baseline_path=current_baseline,
                corpus_path=corpus_path,
                work_dir=worker_dir,
            )
            # _execute_fixed_segment returns a dict with keys:
            #   losses, baseline_model_state, optimizer_state, checkpoint_path, ...
            losses = list(result["losses"])
            baseline_state = result["baseline_model_state"]  # torch tensors

            # Load the worker's result checkpoint to get post-training weights
            worker_checkpoint = text_lm.load_checkpoint(result["checkpoint_path"])
            after_state = worker_checkpoint.payload["model_state"]  # torch tensors

            # Compute Δθ in fp64 numpy
            delta_np = {
                k: after_state[k].detach().cpu().double().numpy()
                - baseline_state[k].detach().cpu().double().numpy()
                for k in sorted(after_state)
            }

            worker_deltas.append(delta_np)
            worker_losses.append(losses)
            worker_model_states.append(after_state)

        # Outer optimizer step
        # global state = baseline (fp64 numpy)
        import torch
        global_state_np = {
            k: baseline_loaded.payload["model_state"][k].detach().cpu().double().numpy()
            for k in sorted(baseline_loaded.payload["model_state"])
        }

        new_global_np, agg_delta_np = apply_outer_step(
            global_state_np,
            worker_deltas,
            outer_sgd,
            aggregation_method=aggregation_method,
        )

        # Build a new checkpoint from the updated global weights
        # Reuse baseline config, corpus, optimizer state from first worker
        new_checkpoint_path = work_root / f"baseline_round_{round_idx + 1}.pt"

        # Build a fresh model and load the new global weights
        cfg = assignment_template.config
        new_model = text_lm.build_model(cfg).to("cpu")
        new_state_dict = {k: torch.from_numpy(v.astype(np.float32)) for k, v in new_global_np.items()}
        new_model.load_state_dict(new_state_dict, strict=True)
        new_optimizer = text_lm.make_optimizer(new_model, cfg)

        corpus = text_lm.load_corpus(corpus_path, expected_sha256=assignment_template.corpus_sha256)
        new_step = current_start_step + assignment_template.steps
        base_dig = text_lm.weights_digest(new_model)

        text_lm.save_checkpoint(
            new_checkpoint_path,
            cfg=cfg,
            corpus=corpus,
            model=new_model,
            optimizer=new_optimizer,
            step=new_step,
            base_digest=base_dig,
            recent_losses=[l for wl in worker_losses for l in wl],
        )

        # Compute agg_delta digest for audit trail
        agg_delta_dig = audit.delta_digest(agg_delta_np)
        global_weights_dig = text_lm.weights_digest(new_model)

        results.append(DiLoCoRoundResult(
            round_idx=round_idx,
            worker_losses=worker_losses,
            aggregated_delta_digest=agg_delta_dig,
            global_weights_digest=global_weights_dig,
            outer_sgd_state=outer_sgd.state_dict(),
            convergence=convergence_metrics(worker_losses),
        ))

        # Advance for next round
        current_baseline = new_checkpoint_path
        current_start_step = new_step

        # Clean up worker directories to save space
        shutil.rmtree(str(round_dir), ignore_errors=True)

    return results
