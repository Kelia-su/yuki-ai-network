"""DiLoCo outer optimiser for multi-worker coordinate rounds.

Each worker trains K local steps from a shared baseline and submits Δθ.
The coordinator aggregates the deltas (via aggregate.py) and applies an
outer SGD-with-Nesterov step to produce the new global θ.

This module is pure-numpy, device-agnostic.  It never touches torch directly;
callers convert between state_dict tensors and numpy arrays using the same
_delta_arrays / _reconstruct helpers used by text_work.py.

Reference
---------
Douillard et al. "DiLoCo: Distributed Low-Communication Training of Language
Models." arXiv:2311.08105v3, 2024.  Outer-optimizer hyperparameters from §5.1:
  lr_outer = 0.7, Nesterov momentum = 0.9.
"""
from __future__ import annotations

import math

import numpy as np

from . import aggregate as _agg


class DiLoCoError(ValueError):
    """Raised for invalid DiLoCo parameters or incompatible state."""


# ---------------------------------------------------------------------------
# Outer SGD with Nesterov momentum
# ---------------------------------------------------------------------------

class OuterSGD:
    """SGD with Nesterov momentum applied to aggregated pseudo-gradients.

    Parameters
    ----------
    lr : float
        Outer learning rate (default 0.7, paper §5.1).
    momentum : float
        Nesterov momentum coefficient (default 0.9, paper §5.1).

    Update rule (Nesterov form used in PyTorch / the paper)
    --------------------------------------------------------
    Given pseudo-gradient g = -aggregated_delta (workers descended, so their
    delta points *downward*; negate to get the gradient direction):

        v_new = momentum * v_old + g
        θ_new = θ_old - lr * (momentum * v_new + g)

    When momentum = 0 this simplifies to θ_new = θ_old - lr * g, which
    with lr = 1 equals plain parameter averaging (θ_new = θ_old + aggregated_delta).
    """

    def __init__(self, lr: float = 0.7, momentum: float = 0.9) -> None:
        if not math.isfinite(lr) or not 0.0 < lr <= 2.0:
            raise DiLoCoError("outer_lr must be finite and in (0, 2.0]")
        if not math.isfinite(momentum) or not 0.0 <= momentum < 1.0:
            raise DiLoCoError("outer_momentum must be finite and in [0, 1)")
        self.lr = float(lr)
        self.momentum = float(momentum)
        # velocity buffers: {param_name: np.ndarray}
        self._velocity: dict[str, np.ndarray] = {}

    def step(
        self,
        global_state: dict[str, np.ndarray],
        aggregated_delta: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        """Apply one outer step and return the new θ_global.

        Parameters
        ----------
        global_state:
            Current θ_global as a dict of fp64 numpy arrays (sorted keys).
        aggregated_delta:
            Coordinate-wise aggregated Δθ from all workers (fp64 numpy).

        Returns
        -------
        new_global_state : dict[str, np.ndarray]
            Updated global parameters, same keys and shapes as *global_state*.
        """
        if set(global_state) != set(aggregated_delta):
            raise DiLoCoError("global_state and aggregated_delta have different keys")

        new_state: dict[str, np.ndarray] = {}
        # Build the new velocity buffers locally and swap them in only after
        # every tensor has been processed: a mid-loop raise (shape mismatch,
        # non-finite delta) must not leave keys 0..N-1 updated and the rest
        # stale, which would corrupt the next round's momentum.
        new_velocity: dict[str, np.ndarray] = {}
        for name in sorted(global_state):
            theta = global_state[name].astype(np.float64)
            delta = aggregated_delta[name].astype(np.float64)
            if theta.shape != delta.shape:
                raise DiLoCoError(
                    f"shape mismatch for '{name}': global_state {theta.shape} "
                    f"vs aggregated_delta {delta.shape}"
                )
            if not np.all(np.isfinite(delta)):
                raise DiLoCoError(
                    f"aggregated_delta contains NaN or Inf for key '{name}'"
                )
            # pseudo-gradient: workers moved θ by +delta (descent direction),
            # so the gradient is -delta
            g = -delta
            v_old = self._velocity.get(name, np.zeros_like(theta))
            v_new = self.momentum * v_old + g
            new_velocity[name] = v_new
            # Nesterov correction: look ahead by one momentum step
            theta_new = theta - self.lr * (self.momentum * v_new + g)
            new_state[name] = theta_new
        self._velocity = new_velocity
        return new_state

    def state_dict(self) -> dict:
        """Return a JSON-serialisable snapshot of velocity buffers."""
        return {
            "lr": self.lr,
            "momentum": self.momentum,
            "velocity": {k: v.tolist() for k, v in self._velocity.items()},
        }

    def load_state_dict(self, d: dict) -> None:
        """Restore velocity buffers from a *state_dict* snapshot."""
        if not isinstance(d, dict):
            raise DiLoCoError("state_dict must be a mapping")
        new_lr = float(d.get("lr", self.lr))
        if not math.isfinite(new_lr) or not 0.0 < new_lr <= 2.0:
            raise DiLoCoError("outer_lr in state_dict must be finite and in (0, 2.0]")
        new_momentum = float(d.get("momentum", self.momentum))
        if not math.isfinite(new_momentum) or not 0.0 <= new_momentum < 1.0:
            raise DiLoCoError("outer_momentum in state_dict must be finite and in [0, 1)")
        raw_vel = d.get("velocity", {})
        if not isinstance(raw_vel, dict):
            raise DiLoCoError("velocity in state_dict must be a mapping")
        new_velocity: dict[str, np.ndarray] = {}
        for k, v in raw_vel.items():
            arr = np.array(v, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise DiLoCoError(
                    f"velocity for key '{k}' contains NaN or Inf"
                )
            new_velocity[k] = arr
        self.lr = new_lr
        self.momentum = new_momentum
        self._velocity = new_velocity


# ---------------------------------------------------------------------------
# High-level helper: aggregate + outer step in one call
# ---------------------------------------------------------------------------

def apply_outer_step(
    global_state: dict[str, np.ndarray],
    worker_deltas: list[dict[str, np.ndarray]],
    outer_sgd: OuterSGD,
    *,
    aggregation_method: str = "median",
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Aggregate worker deltas and apply one outer SGD step.

    Parameters
    ----------
    global_state:
        Current θ_global (fp64 numpy arrays).
    worker_deltas:
        List of Δθ dicts, one per worker.
    outer_sgd:
        OuterSGD instance (mutated in-place by its velocity buffers).
    aggregation_method:
        Passed to :func:`aggregate.aggregate`.

    Returns
    -------
    (new_global_state, aggregated_delta)
        Both as dicts of fp64 numpy arrays.
    """
    if not worker_deltas:
        raise DiLoCoError("worker_deltas must be non-empty")
    agg_delta = _agg.aggregate(worker_deltas, method=aggregation_method)
    # Upcast to fp64 for outer step arithmetic
    agg_delta_f64 = {k: v.astype(np.float64) for k, v in agg_delta.items()}
    global_f64 = {k: v.astype(np.float64) for k, v in global_state.items()}
    new_global = outer_sgd.step(global_f64, agg_delta_f64)
    return new_global, agg_delta_f64


# ---------------------------------------------------------------------------
# Convergence metrics helper
# ---------------------------------------------------------------------------

def convergence_metrics(
    losses_per_worker: list[list[float]],
) -> dict:
    """Compute mean, min, max loss across all workers and all steps.

    Parameters
    ----------
    losses_per_worker:
        List of per-worker loss lists (each of length K = local steps).

    Returns
    -------
    dict with keys: mean, min, max, n_workers, steps_per_worker, all_losses
    """
    if not losses_per_worker:
        return {"mean": float("nan"), "min": float("nan"), "max": float("nan"),
                "n_workers": 0, "steps_per_worker": 0, "all_losses": []}
    flat = [l for worker in losses_per_worker for l in worker]
    if not flat:
        return {"mean": float("nan"), "min": float("nan"), "max": float("nan"),
                "n_workers": len(losses_per_worker), "steps_per_worker": 0, "all_losses": []}
    return {
        "mean": float(np.mean(flat)),
        "min": float(np.min(flat)),
        "max": float(np.max(flat)),
        "n_workers": len(losses_per_worker),
        "steps_per_worker": len(losses_per_worker[0]),
        "all_losses": flat,
    }
