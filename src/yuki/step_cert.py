"""Step-certificate Merkle tree for Gensyn-Verde-style bisection auditing.

Design
------
Every training step produces one *step certificate*: a compact hash that
commits to the model weights AND the input batch used at that step.  After K
steps the worker builds a Merkle tree over the K leaf hashes and includes the
root in its evidence header.

An independent auditor (or challenger) can:
1. Compare Merkle roots — if equal the whole segment is considered verified
   without re-examining every step.
2. If the roots differ, run a *bisection* to find the *first diverging step*
   using O(log K) oracle calls, then replay only that one step (O(1/K) of full
   replay cost).

Security argument
-----------------
A worker cannot forge a Merkle root that matches the auditor's root unless
every step certificate matches — meaning every intermediate weight state and
input batch were the same.  A dishonest worker can produce a fake root that
passes the root check with probability at most 2^-256 per attempt (SHA-256
collision resistance).

Leaf format
-----------
Each leaf commits to:
  step_index   (8 bytes, big-endian uint64)
  batch_seed   (32 bytes) — hash of the sample-start indices used at this step
  weights_hash (32 bytes) — SHA-256 of fp32 model weights after the optimizer
                            step, using the same byte order as state_dict_digest

The leaf is then hashed via merkle.leaf_hash() with domain separation.

Usage
-----
During training (inside run_steps or _execute_fixed_segment):

    tracker = StepCertTracker(start_step=assignment.start_step)
    for step in range(start_step, end_step):
        ... train ...
        tracker.record(step, batch_starts, model)
    root = tracker.merkle_root()
    certificates = tracker.leaf_data_list()  # kept locally, not uploaded

In evidence header:
    "step_merkle_root": root.hex()

Bisection helpers (used by challenger / arbiter, not worker):
    loc = bisect_first_divergence(root_a, root_b, step_oracle)
"""

from __future__ import annotations

import hashlib
import struct
from typing import Callable, Sequence

import numpy as np

from . import canonical, merkle

STEP_CERT_DOMAIN = b"YUKI/v1/step-certificate"


# ---------------------------------------------------------------------------
# Leaf construction
# ---------------------------------------------------------------------------

def _batch_seed(starts: Sequence[int]) -> bytes:
    """Deterministic 32-byte commitment to the batch indices for this step."""
    h = hashlib.sha256(STEP_CERT_DOMAIN)
    h.update(struct.pack(">I", len(starts)))
    for s in starts:
        h.update(struct.pack(">I", int(s)))
    return h.digest()


def _weights_hash_from_state(state: dict) -> bytes:
    """SHA-256 over sorted (key, fp32 bytes) of a model state dict.

    Uses the same layout as text_lm.state_dict_digest but truncated to fp32
    so the hash is device-agnostic (fp64 training keeps double precision
    internally but the commitment uses the fp32 projection, matching what
    the auditor and worker agree on when cross-backend tolerance is in play).
    """
    import torch as _torch
    h = hashlib.sha256(STEP_CERT_DOMAIN)
    for key in sorted(state):
        t = state[key]
        if _torch.is_tensor(t):
            arr = t.detach().cpu().float().numpy()
        else:
            arr = np.asarray(t, dtype=np.float32)
        h.update(f"{key}|".encode())
        h.update(arr.tobytes())
    return h.digest()


def make_leaf_data(step_index: int, batch_starts: Sequence[int],
                   model_state: dict) -> bytes:
    """Build the 72-byte raw leaf payload for one step.

    Format: 8B step_index | 32B batch_seed | 32B weights_hash
    """
    step_bytes = struct.pack(">Q", int(step_index))
    bseed = _batch_seed(batch_starts)
    whash = _weights_hash_from_state(model_state)
    return step_bytes + bseed + whash


# ---------------------------------------------------------------------------
# StepCertTracker — used by the worker during training
# ---------------------------------------------------------------------------

class StepCertTracker:
    """Accumulate per-step leaf data and build the final Merkle tree.

    Call ``record()`` after every optimizer step in order.  Call
    ``merkle_root()`` once training is finished.
    """

    def __init__(self, start_step: int) -> None:
        self._start_step = int(start_step)
        self._leaves: list[bytes] = []   # raw leaf payloads (72 bytes each)

    def record(self, step_index: int, batch_starts: Sequence[int],
               model_state: dict) -> None:
        """Hash this step's state and append its leaf."""
        expected = self._start_step + len(self._leaves)
        if step_index != expected:
            raise ValueError(
                f"step_index {step_index} out of order "
                f"(expected {expected})")
        leaf_data = make_leaf_data(step_index, batch_starts, model_state)
        self._leaves.append(leaf_data)

    def leaf_hashes(self) -> list[bytes]:
        return [merkle.leaf_hash(ld) for ld in self._leaves]

    def merkle_root(self) -> bytes:
        """32-byte Merkle root over all recorded steps."""
        if not self._leaves:
            raise ValueError("no steps recorded")
        return merkle.root(self.leaf_hashes())

    def leaf_data_list(self) -> list[bytes]:
        """Return raw leaf payloads for local storage (not sent in evidence)."""
        return list(self._leaves)

    @property
    def step_count(self) -> int:
        return len(self._leaves)


# ---------------------------------------------------------------------------
# Merkle root comparison — fast-path check
# ---------------------------------------------------------------------------

def roots_match(root_a: bytes, root_b: bytes) -> bool:
    """True iff both 32-byte Merkle roots are identical."""
    if len(root_a) != 32 or len(root_b) != 32:
        raise ValueError("roots must be 32-byte SHA-256 digests")
    return root_a == root_b


# ---------------------------------------------------------------------------
# Bisection — O(log K) dispute localisation
# ---------------------------------------------------------------------------

def bisect_first_divergence(
    worker_leaves: list[bytes],
    auditor_leaves: list[bytes],
) -> int:
    """Return the index of the *first* leaf where the two sequences diverge.

    Both sequences must have the same length ≥ 1 and represent raw leaf
    payloads (not pre-hashed).  Raises ``ValueError`` if they are identical.

    This is a pure-Python simulation of the bisection game: the arbiter
    calls this after collecting both parties' leaf_data_list().  In the
    network protocol, the arbiter would instead issue O(log K) challenge
    messages asking each party to reveal the sub-root of a range.

    Complexity: O(K) in this implementation because we have both full leaf
    lists.  The *network* protocol only exchanges O(log K) messages.
    """
    if len(worker_leaves) != len(auditor_leaves):
        raise ValueError("leaf lists have different lengths")
    if not worker_leaves:
        raise ValueError("empty leaf list")

    worker_hashes = [merkle.leaf_hash(ld) for ld in worker_leaves]
    auditor_hashes = [merkle.leaf_hash(ld) for ld in auditor_leaves]

    if worker_hashes == auditor_hashes:
        raise ValueError("leaf lists are identical — no divergence")

    # Binary search over prefix root hashes.
    lo, hi = 0, len(worker_leaves) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        # Compare roots of worker[lo..mid] and auditor[lo..mid]
        w_sub = merkle.root(worker_hashes[lo : mid + 1])
        a_sub = merkle.root(auditor_hashes[lo : mid + 1])
        if w_sub != a_sub:
            hi = mid          # divergence is in [lo, mid]
        else:
            lo = mid + 1      # [lo, mid] agree, divergence is in [mid+1, hi]
    return lo


# ---------------------------------------------------------------------------
# Protocol helpers for the arbiter
# ---------------------------------------------------------------------------

def verify_step_inclusion(
    leaf_data: bytes,
    *,
    index: int,
    total_steps: int,
    path: list[bytes],
    expected_root: bytes,
) -> bool:
    """Verify that one leaf is part of the claimed Merkle root.

    Workers submit (leaf_data, path) for a challenged step; the arbiter
    verifies inclusion before trusting the leaf's contents.
    """
    return merkle.verify_inclusion(
        leaf_data,
        index=index,
        size=total_steps,
        path=path,
        expected_root=expected_root,
    )


def step_index_from_leaf(leaf_data: bytes) -> int:
    """Extract the step index embedded in a raw leaf payload."""
    if len(leaf_data) != 72:
        raise ValueError(f"leaf_data must be 72 bytes, got {len(leaf_data)}")
    return struct.unpack(">Q", leaf_data[:8])[0]


def weights_hash_from_leaf(leaf_data: bytes) -> bytes:
    """Extract the 32-byte weights hash from a raw leaf payload."""
    if len(leaf_data) != 72:
        raise ValueError(f"leaf_data must be 72 bytes, got {len(leaf_data)}")
    return leaf_data[40:72]


def batch_seed_from_leaf(leaf_data: bytes) -> bytes:
    """Extract the 32-byte batch seed from a raw leaf payload."""
    if len(leaf_data) != 72:
        raise ValueError(f"leaf_data must be 72 bytes, got {len(leaf_data)}")
    return leaf_data[8:40]
