"""Coordinate-wise delta aggregation with Byzantine-fault tolerance.

The replica path currently just compares whether workers *agree* (replication.py
compare_replicas).  When they do, each slot earns its share independently; there
is no aggregated model produced here.  This module adds a *merge* step that can
optionally be called after a group is accepted to produce a single aggregated
delta from N replicas:

  - ``aggregate_median``  : coordinate-wise median — one adversarial worker
                            cannot displace the aggregate by more than the gap
                            between adjacent order statistics.
  - ``aggregate_trimmed_mean`` : drop top/bottom ``trim`` fraction per
                            coordinate, then average the rest.
  - ``aggregate``          : dispatcher; reads YUKI_AGGREGATION_METHOD from the
                            environment (default "median") and
                            YUKI_AGGREGATION_TRIM (default 0.2).

Determinism guarantee: both methods sort the input arrays along the worker axis
using numpy operations that are stable and produce bit-identical results for the
same inputs in the same Python process.

This module is pure numpy and does not import torch.
"""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np


class AggregationError(ValueError):
    """Raised for incompatible delta dicts or invalid parameters."""


def _validate(deltas: Sequence[dict[str, np.ndarray]]) -> list[str]:
    """Return sorted key list; raise AggregationError on mismatches."""
    if not deltas:
        raise AggregationError("deltas must be non-empty")
    keys = sorted(deltas[0].keys())
    if set(keys) != set(deltas[0].keys()):
        pass  # keys is already sorted from deltas[0]
    for i, d in enumerate(deltas[1:], start=1):
        if set(d.keys()) != set(keys):
            raise AggregationError(
                f"delta {i} has keys {sorted(d.keys())} but expected {keys}")
        for k in keys:
            if d[k].shape != deltas[0][k].shape:
                raise AggregationError(
                    f"delta {i} tensor {k!r} has shape {d[k].shape}, "
                    f"expected {deltas[0][k].shape}")
    # Reject deltas containing non-finite values: a single NaN or Inf can
    # poison the entire aggregation round (median or trimmed-mean both
    # propagate NaN).  Reject before the aggregation call so the error is
    # attributed to the submitting delta, not to the aggregator.
    for i, d in enumerate(deltas):
        for k in keys:
            arr = d[k]
            if not np.all(np.isfinite(arr)):
                raise AggregationError(
                    f"delta {i} tensor {k!r} contains NaN or Inf")
    return keys


def aggregate_median(
    deltas: list[dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Coordinate-wise median over *deltas*.

    All dicts must share identical key sets and tensor shapes.  The result dtype
    matches the input dtype (float32 inputs → float32 output).
    """
    keys = _validate(deltas)
    if len(deltas) == 1:
        return {k: deltas[0][k].copy() for k in keys}
    result = {}
    for k in keys:
        # Stack along a new leading axis → shape (N, *tensor_shape)
        stacked = np.stack([d[k].astype(np.float64) for d in deltas], axis=0)
        med = np.median(stacked, axis=0)
        result[k] = med.astype(deltas[0][k].dtype)
    return result


def aggregate_trimmed_mean(
    deltas: list[dict[str, np.ndarray]],
    trim: float,
) -> dict[str, np.ndarray]:
    """Coordinate-wise trimmed mean.

    Drops the highest and lowest ``trim`` fraction of workers per coordinate
    before averaging.  ``trim`` must be in [0, 0.5); trim=0 is an ordinary mean.
    Raises ``AggregationError`` for trim outside that range.
    """
    if not isinstance(trim, (int, float)) or isinstance(trim, bool):
        raise AggregationError("trim must be a float")
    trim = float(trim)
    if trim < 0 or trim >= 0.5:
        raise AggregationError("trim must be in [0, 0.5)")
    keys = _validate(deltas)
    if len(deltas) == 1:
        return {k: deltas[0][k].copy() for k in keys}
    n = len(deltas)
    k_drop = int(np.floor(trim * n))
    # With a small cohort, rounding can yield k_drop==0 even when
    # trim>0, which leaves a single adversarial outlier completely
    # untrimmed.  Enforce at least one dropped value per tail.
    if trim > 0.0 and k_drop == 0 and n >= 2:
        k_drop = 1
    result = {}
    for name in keys:
        stacked = np.stack([d[name].astype(np.float64) for d in deltas], axis=0)
        # Sort along the worker axis for each coordinate independently
        sorted_stack = np.sort(stacked, axis=0)
        if k_drop > 0:
            trimmed = sorted_stack[k_drop: n - k_drop]
        else:
            trimmed = sorted_stack
        if trimmed.shape[0] == 0:
            # Edge case: trim so aggressive nothing remains — use median
            mean = np.median(stacked, axis=0)
        else:
            mean = trimmed.mean(axis=0)
        result[name] = mean.astype(deltas[0][name].dtype)
    return result


def aggregate(
    deltas: list[dict[str, np.ndarray]],
    method: str = "median",
    trim: float = 0.2,
) -> dict[str, np.ndarray]:
    """Aggregate *deltas* using *method*.

    Reads ``YUKI_AGGREGATION_METHOD`` from the environment to override
    *method* (default ``"median"``).  Reads ``YUKI_AGGREGATION_TRIM`` to
    override *trim* (default ``0.2``).  ``method`` must be ``"median"`` or
    ``"trimmed_mean"``.
    """
    env_method = os.environ.get("YUKI_AGGREGATION_METHOD")
    if env_method is not None:
        method = env_method.strip()
    env_trim = os.environ.get("YUKI_AGGREGATION_TRIM")
    if env_trim is not None:
        try:
            trim = float(env_trim)
        except ValueError as exc:
            raise AggregationError(
                f"YUKI_AGGREGATION_TRIM must be a float, got {env_trim!r}") from exc
    if method == "median":
        return aggregate_median(deltas)
    if method == "trimmed_mean":
        return aggregate_trimmed_mean(deltas, trim)
    raise AggregationError(
        f"unknown aggregation method {method!r}; use 'median' or 'trimmed_mean'")
