"""Replicated execution: the same segment computed on several backends, then compared.

Why this exists
---------------

A single tolerance cannot both accept an honest 2060 and reject a dishonest 5090: the
cross-device difference and the "I skipped one step" signal live in the same range for
long segments.  Replication avoids the question.  A segment is handed to two or more
independent workers, each on whatever GPU it has; their evidence is compared against
each other rather than against a known-good replay.  Honest devices agree because they
are doing the same arithmetic on the same data; a worker that skipped work disagrees
with everyone.

Measured on a 32-step segment (d_model 256, batch 32, float32, deterministic):

    RTX 3070 (Windows) vs RTX 5060 (Windows)   1.36e-05
    RTX 3070 (Windows) vs RTX 5060 (Linux)     1.23e-05
    RTX 5060 (Windows) vs RTX 5060 (Linux)     1.12e-05
    one skipped step out of 32                6.44e-04

So an agreement tolerance around 1e-4 separates honest devices from a one-step cheat by
roughly fifty times, across models and across operating systems.  The tolerance is a
property of the *segment length*, not of a particular pair of cards: divergence grows
with steps (128 steps: 2.6e-04, 512 steps: 8.4e-03), which is why replicated segments
must be short.

What this module does not do
----------------------------

It compares evidence bytes; it does not decide rewards, does not know whether the
workers are independent, and cannot detect collusion.  Those are protocol questions:
replication is only as good as the independence of the replicas and the cost of
disagreeing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import text_work


class ReplicationError(ValueError):
    """The replicas cannot be compared at all (different work, shapes, formats)."""


class ReplicationPolicyError(ReplicationError):
    """No replication policy exists for this segment length."""


#: Calibrated on this testnet (d_model 256, batch 32, float32, deterministic).
#: Each entry is (max_steps, atol) where the honest cross-device spread is at least
#: three times below the point where a one-step skip would pass.
_TOLERANCE_BY_STEPS = (
    (64, 1e-4),    # 32-step measurement: gap 1.4e-05, one-step signal 6.4e-04
    (128, 1e-3),   # 128-step measurement: gap 2.6e-04, one-step signal 2.6e-03
)


def tolerance_for_steps(steps: int, *, rtol: float = 1e-9) -> dict:
    """Return the replication agreement tolerance for a segment length.

    Raises ``ReplicationPolicyError`` beyond the calibrated range instead of guessing:
    a tolerance that is merely plausible is how a network ends up accepting theft.
    """
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ReplicationPolicyError("steps must be a positive integer")
    for limit, atol in _TOLERANCE_BY_STEPS:
        if steps <= limit:
            return {"steps": steps, "atol": atol, "rtol": rtol, "supported": True}
    raise ReplicationPolicyError(
        f"no replicated-segment policy for {steps} steps: cross-device divergence grows "
        "with segment length and exceeds any useful detection threshold; use a shorter "
        "segment or same-backend auditing")


@dataclass
class ReplicationVerdict:
    """Outcome of comparing replicas of one segment."""

    assignment_digest: str
    replicas: int
    agree: bool
    rtol: float
    atol: float
    worst_abs: float
    worst_ratio: float
    worst_pair: tuple[int, int]
    worst_tensor: str
    pairwise: list[list[float]] = field(default_factory=list)
    outlier: int | None = None
    status: str = "consensus"
    worst_abs_pair: tuple[int, int] = (0, 1)
    worst_abs_tensor: str = ""

    def to_dict(self) -> dict:
        return {
            "assignment_digest": self.assignment_digest,
            "replicas": self.replicas,
            "agree": self.agree,
            "rtol": self.rtol,
            "atol": self.atol,
            "worst_abs": self.worst_abs,
            "worst_ratio": self.worst_ratio,
            "worst_pair": list(self.worst_pair),
            "worst_tensor": self.worst_tensor,
            "outlier": self.outlier,
            "status": self.status,
            "worst_abs_pair": list(self.worst_abs_pair),
            "worst_abs_tensor": self.worst_abs_tensor,
            "pairwise": self.pairwise,
        }


def _parse(evidence: bytes) -> tuple[dict, dict[str, np.ndarray]]:
    header, delta = text_work.parse_evidence(evidence)
    if not header.get("assignment_digest"):
        raise ReplicationError("evidence has no assignment digest")
    return header, delta


def compare_replicas(
    evidences: list[bytes],
    *,
    rtol: float = 1e-9,
    atol: float = 1e-4,
    by: str = "coordinate",
) -> ReplicationVerdict:
    """Compare evidence from two or more replicas of the same segment.

    ``atol`` defaults to the measured 32-step cross-device envelope with roughly seven
    times headroom; callers sealing a different segment length must pass a tolerance
    calibrated for that length instead.
    """
    if len(evidences) < 2:
        raise ReplicationError("replication needs at least two results")
    if not 0.0 <= rtol <= 1.0 or not 0.0 <= atol <= 1.0:
        raise ReplicationError("tolerances must be in [0, 1]")

    if by not in ("coordinate", "assignment"):
        raise ReplicationError("by must be 'coordinate' or 'assignment'")
    parsed = [_parse(evidence) for evidence in evidences]
    key = "coordinate_digest" if by == "coordinate" else "assignment_digest"
    digest = str(parsed[0][0].get(key, ""))
    if not digest:
        raise ReplicationError(f"evidence has no {key}")
    for header, _ in parsed[1:]:
        other = str(header.get(key, ""))
        if other != digest:
            raise ReplicationError(
                f"replicas belong to different {by}s: "
                f"{digest[:12]}... vs {other[:12]}...")

    names = set(parsed[0][1])
    for _, delta in parsed[1:]:
        if set(delta) != names:
            raise ReplicationError("replicas have different tensor sets")
    for index, (_, delta) in enumerate(parsed):
        for name in names:
            if delta[name].shape != parsed[0][1][name].shape:
                raise ReplicationError(
                    f"replica {index} tensor {name} has shape {delta[name].shape}, "
                    f"expected {parsed[0][1][name].shape}")

    count = len(parsed)
    pairwise = [[0.0] * count for _ in range(count)]
    worst_ratio = 0.0
    worst_abs = 0.0
    worst_pair = (0, 1)
    worst_tensor = ""
    worst_abs_pair = (0, 1)
    worst_abs_tensor = ""
    for left in range(count):
        for right in range(left + 1, count):
            left_delta = parsed[left][1]
            right_delta = parsed[right][1]
            pair_ratio = 0.0
            pair_abs = 0.0
            pair_abs_tensor = ""
            pair_tensor = ""
            for name in sorted(names):
                allowed = atol + rtol * np.abs(left_delta[name])
                difference = np.abs(left_delta[name] - right_delta[name])
                ratio = float((difference / allowed).max())
                absolute = float(difference.max())
                if ratio > pair_ratio:
                    pair_ratio, pair_tensor = ratio, name
                if absolute > pair_abs:
                    pair_abs = absolute
                    pair_abs_tensor = name
            pairwise[left][right] = pairwise[right][left] = pair_ratio
            if pair_ratio > worst_ratio:
                worst_ratio = pair_ratio
                worst_pair, worst_tensor = (left, right), pair_tensor
            if pair_abs > worst_abs:
                worst_abs = pair_abs
                worst_abs_pair = (left, right)
                worst_abs_tensor = pair_abs_tensor

    agree = worst_ratio <= 1.0
    outlier = None
    status = "consensus" if agree else "ambiguous"
    if not agree and count >= 3:
        # Match replica_protocol.compare_deltas: name an outlier only when one
        # replica is far from every other while the remaining replicas agree.
        candidates = []
        for index in range(count):
            others = [j for j in range(count) if j != index]
            far_from_all = all(pairwise[index][j] > 1.0 for j in others)
            others_agree = all(
                pairwise[a][b] <= 1.0
                for a in others for b in others if a < b)
            if far_from_all and others_agree:
                candidates.append(index)
        if len(candidates) == 1:
            outlier = candidates[0]
            status = "dispute"
    return ReplicationVerdict(
        assignment_digest=digest,
        replicas=count,
        agree=agree,
        rtol=rtol,
        atol=atol,
        worst_abs=worst_abs,
        worst_ratio=worst_ratio,
        worst_pair=worst_pair,
        worst_tensor=worst_tensor,
        pairwise=pairwise,
        outlier=outlier,
        status=status,
        worst_abs_pair=worst_abs_pair,
        worst_abs_tensor=worst_abs_tensor,
    )
