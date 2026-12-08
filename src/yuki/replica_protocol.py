"""Replica protocol: random assignment, commit-reveal, tolerance comparison, arbitration.

This is the GPU mutual-audit path that replaces replaying every submission on the CPU:

1. each segment is assigned to several independent workers by a deterministic random
   draw over (work key, worker id), so nobody can pick a friendly partner;
2. a worker commits a hash of its result before anyone reveals values, so a worker
   cannot copy another's output and claim it as its own;
3. the coordinator compares the revealed deltas with the replication tolerance
   (``replication.tolerance_for_steps``); all replicas within tolerance is a consensus,
   anything else is a dispute;
4. only a dispute needs the CPU canonical replay as arbiter;
5. the arbiter slashes the replicas that disagree with the canonical result and pays the
   honest ones from the slashed bond.

The rule is deliberately **all agree**, not a majority vote: with three replicas and two
colluding miners a 2-of-3 majority would accept a fabricated result.  Disagreement is
therefore always worth an arbitration, which is rare when the network is honest and
cheap compared with replaying every step.

This module is transport- and storage-agnostic; the coordinator wires it to its own
tables later.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal
from typing import Sequence

from .replication import ReplicationPolicyError, tolerance_for_steps

COMMIT_DOMAIN = b"YUKI/v0.7/replica-commit"


class ReplicaError(ValueError):
    """Malformed assignment, commitment or reveal."""


@dataclass(frozen=True)
class Assignment:
    work_key: str
    replicas: tuple[str, ...]
    seed: bytes = b""

    def __post_init__(self) -> None:
        if not self.replicas:
            raise ReplicaError("an assignment needs at least one replica")
        if len(set(self.replicas)) != len(self.replicas):
            raise ReplicaError("replicas must be distinct workers")


@dataclass(frozen=True)
class Verdict:
    status: str                    # consensus | dispute | ambiguous
    outliers: tuple[int, ...]      # positions in the compared sequence
    max_difference: float
    tolerance: float

    @property
    def accepted(self) -> bool:
        return self.status == "consensus"


def assign_replicas(work_key: str, workers: Sequence[str], count: int = 3,
                    seed: bytes = b"") -> Assignment:
    """Pick ``count`` distinct workers by hashing (seed, work_key, worker).

    Ordering by hash rather than by worker name keeps the choice unpredictable until the
    seed is fixed, and the caller can fix the seed from a public beacon so neither the
    coordinator nor the worker can steer it after the fact.
    """
    if count < 1:
        raise ReplicaError("count must be positive")
    unique = sorted(set(workers))
    if len(unique) < count:
        raise ReplicaError(f"need {count} distinct workers, have {len(unique)}")
    scored = sorted(
        unique,
        key=lambda worker: hashlib.sha256(
            b"|".join((seed, work_key.encode(), worker.encode()))).digest(),
    )
    return Assignment(work_key=work_key, replicas=tuple(scored[:count]), seed=seed)


def delta_digest(delta: Sequence[float]) -> str:
    """Canonical digest of a numeric delta, used in the commit-reveal step."""
    payload = json.dumps([float(value) for value in delta],
                         separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(hashlib.sha256(COMMIT_DOMAIN).digest() + payload).hexdigest()


def make_commitment(worker: str, work_key: str, delta: Sequence[float],
                    nonce: bytes) -> str:
    """Commit to a result without revealing it."""
    if not nonce:
        raise ReplicaError("nonce must not be empty")
    material = b"|".join((worker.encode(), work_key.encode(),
                          delta_digest(delta).encode(), nonce))
    return hashlib.sha256(hashlib.sha256(COMMIT_DOMAIN).digest() + material).hexdigest()


def verify_commitment(worker: str, work_key: str, delta: Sequence[float],
                      nonce: bytes, commitment: str) -> bool:
    return make_commitment(worker, work_key, delta, nonce) == commitment


def compare_deltas(deltas: Sequence[Sequence[float]], *, steps: int,
                   atol: float | None = None) -> Verdict:
    """Compare replica deltas with the calibrated tolerance.

    Two values are "the same" when every component differs by at most ``atol`` (the
    replication tolerance already accounts for honest cross-device drift).  A single
    replica that differs from all others is an outlier; anything messier is ambiguous
    and still goes to arbitration.
    """
    if len(deltas) < 2:
        raise ReplicaError("comparison needs at least two replicas")
    lengths = {len(delta) for delta in deltas}
    if len(lengths) != 1:
        raise ReplicaError("replica deltas have different lengths")
    if atol is None:
        try:
            atol = tolerance_for_steps(steps)["atol"]
        except ReplicationPolicyError:
            raise
    if atol <= 0:
        raise ReplicaError("atol must be positive")

    def distance(left: Sequence[float], right: Sequence[float]) -> float:
        return max(abs(a - b) for a, b in zip(left, right))

    pairwise = [[0.0] * len(deltas) for _ in deltas]
    maximum = 0.0
    for i in range(len(deltas)):
        for j in range(i + 1, len(deltas)):
            value = distance(deltas[i], deltas[j])
            pairwise[i][j] = pairwise[j][i] = value
            maximum = max(maximum, value)

    if maximum <= atol:
        return Verdict("consensus", (), maximum, atol)

    # Is there exactly one replica that is far from every other replica, while the
    # remaining replicas agree among themselves?
    candidates = []
    for index in range(len(deltas)):
        others = [j for j in range(len(deltas)) if j != index]
        far_from_all = all(pairwise[index][j] > atol for j in others)
        others_agree = all(pairwise[a][b] <= atol
                           for a in others for b in others if a < b)
        if far_from_all and others_agree:
            candidates.append(index)
    if len(candidates) == 1:
        return Verdict("dispute", tuple(candidates), maximum, atol)
    return Verdict("ambiguous", tuple(range(len(deltas))), maximum, atol)


@dataclass(frozen=True)
class Reveal:
    worker: str
    delta: tuple[float, ...]
    nonce: bytes


def evaluate(assignment: Assignment, steps: int,
             commitments: dict[str, str],
             reveals: Sequence[Reveal],
             *, atol: float | None = None) -> Verdict:
    """Check every replica committed and revealed, then compare the deltas.

    A missing commitment, a missing reveal or a reveal that does not match its
    commitment is treated as a dispute: the replica has broken the protocol and the
    arbiter should decide, never a silent acceptance.
    """
    by_worker = {reveal.worker: reveal for reveal in reveals}
    if len(by_worker) != len(reveals):
        raise ReplicaError("a worker revealed twice")
    if set(by_worker) != set(assignment.replicas):
        missing = set(assignment.replicas) - set(by_worker)
        extra = set(by_worker) - set(assignment.replicas)
        raise ReplicaError(f"reveals do not match the assignment "
                           f"(missing={sorted(missing)}, extra={sorted(extra)})")
    for worker in assignment.replicas:
        commitment = commitments.get(worker)
        if commitment is None:
            raise ReplicaError(f"worker {worker} did not commit")
        reveal = by_worker[worker]
        if not verify_commitment(worker, assignment.work_key, reveal.delta,
                                 reveal.nonce, commitment):
            raise ReplicaError(f"worker {worker} reveal does not match its commitment")
    return compare_deltas([by_worker[worker].delta for worker in assignment.replicas],
                          steps=steps, atol=atol)


@dataclass(frozen=True)
class Arbitration:
    """What the arbiter does after replaying the canonical result."""
    honest: tuple[str, ...]
    slashed: tuple[str, ...]
    bounty: Decimal
    per_honest: Decimal


def arbitrate(assignment: Assignment, verdict: Verdict,
              canonical_matches: Sequence[str], *, bond: Decimal) -> Arbitration:
    """Slash replicas that disagree with the canonical replay and pay the honest ones.

    ``canonical_matches`` are the workers whose revealed delta matches the canonical
    result within tolerance.  The bonded amount of each slashed worker is pooled and
    split among the honest replicas; with no honest replica the pool is left for the
    protocol treasury by returning an empty ``per_honest`` split.
    """
    if bond <= 0:
        raise ReplicaError("bond must be positive")
    if verdict.accepted:
        raise ReplicaError("a consensus verdict needs no arbitration")
    matches = set(canonical_matches) - (set(canonical_matches) - set(assignment.replicas))
    honest = tuple(worker for worker in assignment.replicas if worker in matches)
    slashed = tuple(worker for worker in assignment.replicas if worker not in matches)
    bounty = bond * len(slashed)
    per_honest = bounty / len(honest) if honest else Decimal("0")
    return Arbitration(honest=honest, slashed=slashed, bounty=bounty,
                       per_honest=per_honest)
