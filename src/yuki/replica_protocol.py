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
import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Mapping, Sequence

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



# -- layer 1: cheap plausibility before any comparison -----------------------

@dataclass(frozen=True)
class Plausibility:
    ok: bool
    reason: str = ""


def plausibility_check(delta: Sequence[float], *, min_norm: float = 1e-12,
                       optimizer_state: Sequence[float] | None = None,
                       loss_trace: Sequence[float] | None = None) -> Plausibility:
    """Reject degenerate submissions without replaying the segment.

    This is a filter, not a proof.  An attacker who adds a small noise vector passes it;
    the point is to make the cheapest attack - upload zeros, upload the baseline, upload
    a constant - cost a bond instead of a CPU replay, and to keep the audit queue from
    being flooded with trivial junk.
    """
    values = [float(value) for value in delta]
    if not values:
        return Plausibility(False, "delta is empty")
    if any(not math.isfinite(value) for value in values):
        return Plausibility(False, "delta contains a non-finite value")
    norm = math.sqrt(math.fsum(value * value for value in values))
    if loss_trace is not None and len(loss_trace) >= 2:
        if any(not math.isfinite(float(value)) for value in loss_trace):
            return Plausibility(False, "loss trace contains a non-finite value")
        decrease = float(loss_trace[0]) - float(loss_trace[-1])
        if decrease > 1e-6 and norm <= min_norm:
            return Plausibility(False, "loss decreased but the delta is zero")
    if norm <= min_norm:
        return Plausibility(False, f"delta is effectively zero (norm {norm:.3e})")
    if optimizer_state is not None:
        moments = [float(value) for value in optimizer_state]
        if moments and not any(value != 0.0 for value in moments):
            return Plausibility(False, "optimizer state is all zero")
    return Plausibility(True)


# -- layer 2: deterministic random spot-check of accepted consensus ----------

def spot_check_selected(work_key: str, rate: float, seed: bytes = b"") -> bool:
    """Deterministic draw: would this accepted consensus be replayed on the CPU?

    ``rate`` is the fraction of accepted segments to replay.  The draw depends on the
    public seed and the work key, so an attacker cannot predict which segments are safe
    before committing, and a verifier can reproduce the selection afterwards.
    """
    if not 0.0 <= rate <= 1.0:
        raise ReplicaError("spot-check rate must be in [0, 1]")
    if rate <= 0.0:
        return False
    if rate >= 1.0:
        return True
    draw = int.from_bytes(
        hashlib.sha256(b"|".join((seed, work_key.encode(), b"spot-check"))).digest(), "big")
    return draw < rate * (1 << 256)


# -- layer 3: bond sizing so fraud has negative expected value ---------------

def minimum_bond(reward: Decimal, spot_check_rate: float) -> Decimal:
    """Bond required for ``reward`` to be unprofitable under spot checks.

    Expected profit of a fabricated consensus is ``(1 - q) * reward`` and the expected
    loss is ``q * bond``; requiring the loss to exceed the profit gives
    ``bond > reward * (1 - q) / q``.
    """
    if reward <= 0:
        raise ReplicaError("reward must be positive")
    if not 0.0 < spot_check_rate <= 1.0:
        raise ReplicaError("spot-check rate must be in (0, 1]")
    return reward * Decimal(str(1.0 - spot_check_rate)) / Decimal(str(spot_check_rate))


def validate_bond_policy(reward: Decimal, spot_check_rate: float,
                         bond: Decimal) -> Decimal:
    """Return the minimum bond and refuse a policy that lets fraud pay.

    A network that sets the bond below this line is not made safe by a low spot-check
    rate; it is made cheap to attack.  Refusing the configuration is the point.
    """
    required = minimum_bond(reward, spot_check_rate)
    if bond <= required:
        raise ReplicaError(
            f"bond {bond} is not above the required {required} for reward {reward} "
            f"at spot-check rate {spot_check_rate}")
    return required


# -- the combined adjudication ----------------------------------------------

@dataclass(frozen=True)
class Adjudication:
    verdict: Verdict
    status: str                     # accepted | spot_check | dispute
    reasons: tuple[str, ...] = ()

    @property
    def needs_cpu(self) -> bool:
        return self.status != "accepted"


def adjudicate(assignment: Assignment, steps: int,
               commitments: Mapping[str, str],
               reveals: Sequence[Reveal],
               *, spot_check_rate: float = 0.0, seed: bytes = b"",
               atol: float | None = None,
               optimizer_states: Mapping[str, Sequence[float]] | None = None,
               loss_traces: Mapping[str, Sequence[float]] | None = None,
               min_norm: float = 1e-12) -> Adjudication:
    """Plausibility filter, replica comparison, then a spot-check decision.

    The order matters: degenerate submissions are rejected before the expensive path,
    a disagreement goes to arbitration, and an accepted consensus is still replayed with
    probability ``spot_check_rate``.  Only ``accepted`` needs no CPU.
    """
    reasons = []
    for reveal in reveals:
        report = plausibility_check(
            reveal.delta, min_norm=min_norm,
            optimizer_state=(optimizer_states or {}).get(reveal.worker),
            loss_trace=(loss_traces or {}).get(reveal.worker))
        if not report.ok:
            reasons.append(f"{reveal.worker}: {report.reason}")
    if reasons:
        # A degenerate submission is a dispute, never a silent rejection: the arbiter
        # decides whether it was an attack or a broken worker.
        return Adjudication(Verdict("dispute", tuple(range(len(reveals))), 0.0,
                                    atol if atol is not None else 0.0),
                            "dispute", tuple(reasons))
    verdict = evaluate(assignment, steps, commitments, reveals, atol=atol)
    if not verdict.accepted:
        return Adjudication(verdict, "dispute")
    if spot_check_selected(assignment.work_key, spot_check_rate, seed):
        return Adjudication(verdict, "spot_check")
    return Adjudication(verdict, "accepted")
