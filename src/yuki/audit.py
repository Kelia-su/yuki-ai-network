"""Task-locked shares, deterministic replay and audit records.

The gap this closes: a miner could submit a self-consistent result that does not
belong to the task it claimed.  Signatures and hashes cannot detect that, because
the result is only checked against itself.

Design, in the order it must happen:

1. **The pool fixes the task.**  A ``TaskSpec`` binds the baseline checkpoint,
   the data shard, the data order, the code version, steps, batch, optimiser,
   seed and numeric precision.  The miner receives it; it cannot name its own.
2. **Results are committed before the sample is drawn.**  The share carries the
   task id and the digest of the parameter delta.  Sampling happens afterwards,
   so the miner cannot react to being chosen.
3. **Replay the whole short segment.**  For this model size a share is a few
   hundred steps: recompute it from the trusted baseline instead of trusting any
   intermediate checkpoint.
4. **Judgement uses element-wise tolerances**, plus NaN/Inf/shape/completeness
   checks.  Mean error alone cannot catch a single huge deviation.
5. **Only an audited-pass share may settle.**  "Not sampled" is not "verified",
   and a failure goes to review before rejection, because the auditor's own
   environment may be the problem.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Callable, Mapping

import numpy as np

from . import canonical

RECEIVED = "received"
AUDITED_PASS = "audited_pass"
NOT_SAMPLED = "not_sampled"
AUDIT_FAILED = "audit_failed"
PENDING_REVIEW = "pending_review"

TERMINAL = (AUDITED_PASS, NOT_SAMPLED, AUDIT_FAILED)


class AuditError(ValueError):
    pass


@dataclass(frozen=True)
class TaskSpec:
    """Everything needed to reproduce a share, fixed by the pool."""

    task_id: str
    base_digest: str
    shard_digest: str
    data_order: str
    code_version: str
    steps: int
    batch: int
    optimizer: str
    seed: int
    precision: str = "float64"

    def __post_init__(self) -> None:
        for name in ("task_id", "base_digest", "shard_digest", "data_order", "code_version", "optimizer"):
            if not getattr(self, name):
                raise AuditError(f"{name} must not be empty")
        if self.steps <= 0 or self.batch <= 0:
            raise AuditError("steps and batch must be positive")
        if self.precision not in ("float32", "float64"):
            raise AuditError("precision must be float32 or float64")

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "task_id": self.task_id,
            "base_digest": self.base_digest,
            "shard_digest": self.shard_digest,
            "data_order": self.data_order,
            "code_version": self.code_version,
            "steps": self.steps,
            "batch": self.batch,
            "optimizer": self.optimizer,
            "seed": self.seed,
            "precision": self.precision,
        }

    @property
    def digest(self) -> str:
        return hashlib.sha256(
            canonical.tagged(b"YUKI/v0.7/task-spec", canonical.canonical_json(self.to_dict()))
        ).hexdigest()

    @property
    def work_units(self) -> int:
        """Task-derived work: every step predicts ``batch`` targets."""
        return self.steps * self.batch


def delta_digest(delta: Mapping[str, np.ndarray]) -> str:
    """Canonical digest of a parameter delta, shape-aware and order-stable."""
    parts = []
    for name in sorted(delta):
        array = np.ascontiguousarray(delta[name], dtype="<f8")
        parts.append(
            canonical.blob(name.encode())
            + canonical.u32(array.ndim)
            + b"".join(canonical.u32(size) for size in array.shape)
            + array.tobytes()
        )
    return hashlib.sha256(canonical.tagged(b"YUKI/v0.7/delta", b"".join(parts))).hexdigest()


@dataclass
class Submission:
    task_id: str
    account: bytes
    delta: dict[str, np.ndarray]
    claimed_digest: str
    signature: bytes = b""
    status: str = RECEIVED
    reason: str = ""
    #: Optional per-work binding.  The pool always fills these; legacy callers
    #: that leave them empty retain the old (account, task)-scoped behaviour.
    work_unit_id: str = ""
    spec_digest: str = ""
    artefact_digest: bytes = b""


@dataclass
class AuditStats:
    max_abs: float = 0.0
    mean_abs: float = 0.0
    max_rel: float = 0.0
    mean_rel: float = 0.0
    #: Global Delta-W metrics: ||submitted - recomputed||_2 / ||recomputed||_2
    #: and cosine similarity between the two full delta vectors.
    relative_l2: float = 0.0
    cosine: float = 0.0
    tensors: int = 0
    elements: int = 0

    def to_dict(self) -> dict:
        return {
            "max_abs": canonical.decimal_text(self.max_abs),
            "mean_abs": canonical.decimal_text(self.mean_abs),
            "max_rel": canonical.decimal_text(self.max_rel),
            "mean_rel": canonical.decimal_text(self.mean_rel),
            "relative_l2": canonical.decimal_text(self.relative_l2),
            "cosine": canonical.decimal_text(self.cosine),
            "tensors": self.tensors,
            "elements": self.elements,
        }


@dataclass
class AuditRecord:
    task_id: str
    account: bytes
    status: str
    stats: AuditStats
    reason: str = ""
    recomputed_digest: str = ""
    auditor: str = "pool"
    history: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "account": self.account.hex(),
            "status": self.status,
            "reason": self.reason,
            "recomputed_digest": self.recomputed_digest,
            "auditor": self.auditor,
            "stats": self.stats.to_dict(),
            "history": self.history,
        }


def compare(
    submitted: Mapping[str, np.ndarray],
    recomputed: Mapping[str, np.ndarray],
    *,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    max_relative_l2: float | None = None,
    min_cosine: float | None = None,
) -> tuple[bool, AuditStats, str]:
    """Element-wise comparison with structural checks before tolerances."""
    if set(submitted) != set(recomputed):
        missing = set(recomputed) - set(submitted)
        extra = set(submitted) - set(recomputed)
        return False, AuditStats(), f"tensor set mismatch (missing={sorted(missing)}, extra={sorted(extra)})"

    stats = AuditStats(tensors=len(submitted))
    total_rel = 0.0
    total_abs = 0.0
    diff_sq = 0.0
    submitted_sq = 0.0
    recomputed_sq = 0.0
    dot = 0.0
    for name in sorted(submitted):
        a = np.asarray(submitted[name], dtype=np.float64)
        b = np.asarray(recomputed[name], dtype=np.float64)
        if a.shape != b.shape:
            return False, stats, f"{name}: shape {a.shape} != {b.shape}"
        if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
            return False, stats, f"{name}: contains NaN or Inf"
        diff = np.abs(a - b)
        scale = np.maximum(np.abs(a), np.abs(b))
        tolerance = atol + rtol * scale
        bad = diff > tolerance
        stats.elements += a.size
        stats.max_abs = max(stats.max_abs, float(diff.max()) if diff.size else 0.0)
        stats.mean_abs += float(diff.mean()) if diff.size else 0.0
        if diff.size:
            rel = np.divide(diff, scale, out=np.zeros_like(diff), where=scale > 0)
            stats.max_rel = max(stats.max_rel, float(rel.max()))
            total_rel += float(rel.sum())
        total_abs += float(diff.sum())
        diff_sq += float(np.sum((a - b) ** 2))
        submitted_sq += float(np.sum(a ** 2))
        recomputed_sq += float(np.sum(b ** 2))
        dot += float(np.sum(a * b))
        if bad.any():
            index = int(np.argmax(bad))
            return False, stats, f"{name}: {int(bad.sum())} elements outside tolerance (first at {index})"
    stats.mean_rel = total_rel / stats.elements if stats.elements else 0.0
    stats.mean_abs = total_abs / stats.elements if stats.elements else 0.0
    stats.relative_l2 = (math.sqrt(diff_sq) /
                         max(math.sqrt(recomputed_sq), 1e-300))
    stats.cosine = (dot /
                    max(math.sqrt(submitted_sq) * math.sqrt(recomputed_sq), 1e-300))
    if max_relative_l2 is not None and stats.relative_l2 > max_relative_l2:
        return False, stats, (
            f"global delta relative L2 {stats.relative_l2:.3e} exceeds "
            f"{max_relative_l2:.3e}")
    if min_cosine is not None and stats.cosine < min_cosine:
        return False, stats, (
            f"delta cosine {stats.cosine:.6f} below {min_cosine:.6f}")
    return True, stats, "within tolerance"


class Auditor:
    """Holds submissions and decides which may settle."""

    def __init__(self, *, rtol: float = 1e-6, atol: float = 1e-8) -> None:
        self.rtol = rtol
        self.atol = atol
        self._records: dict[tuple[bytes, str], AuditRecord] = {}
        self._submissions: dict[tuple[bytes, str], Submission] = {}
        # The spec digest is pinned at submission time: an auditor cannot swap in
        # an easier task afterwards, and the parameters are copied so the caller
        # cannot mutate them between the audit and the payout.
        self._spec_digest: dict[tuple[bytes, str], str] = {}
        self._snapshot: dict[tuple[bytes, str], dict[str, np.ndarray]] = {}

    # -- submission --------------------------------------------------------

    def submit(self, submission: Submission, spec: TaskSpec) -> AuditRecord:
        if submission.task_id != spec.task_id:
            raise AuditError(f"submission is for task {submission.task_id}, not {spec.task_id}")
        if submission.spec_digest and submission.spec_digest != spec.digest:
            raise AuditError("submission spec digest does not match the fixed task spec")
        if submission.work_unit_id and not submission.spec_digest:
            raise AuditError("a bound work unit must carry its fixed spec digest")
        if submission.artefact_digest:
            canonical.fixed(submission.artefact_digest, 32, field="artefact_digest")
        actual = delta_digest(submission.delta)
        if actual != submission.claimed_digest:
            raise AuditError("claimed delta digest does not match the submitted parameters")
        key = (submission.account, submission.task_id)
        if key in self._submissions:
            raise AuditError("this account already submitted for the task")
        submission.delta = {name: np.array(value, copy=True) for name, value in submission.delta.items()}
        self._submissions[key] = submission
        self._spec_digest[key] = spec.digest
        self._snapshot[key] = {name: np.array(value, copy=True) for name, value in submission.delta.items()}
        record = AuditRecord(
            task_id=spec.task_id,
            account=submission.account,
            status=RECEIVED,
            stats=AuditStats(),
            reason="committed before audit sampling",
            history=[RECEIVED],
        )
        self._records[key] = record
        return record

    # -- audit -------------------------------------------------------------

    def audit(
        self,
        account: bytes,
        spec: TaskSpec,
        recompute: Callable[[TaskSpec], Mapping[str, np.ndarray]],
    ) -> AuditRecord:
        key = (account, spec.task_id)
        if key not in self._submissions:
            raise AuditError("no submission to audit for this account and task")
        record = self._records[key]
        if spec.digest != self._spec_digest[key]:
            raise AuditError(
                "task spec changed since submission: the auditor must replay the "
                "spec that was committed to, not a different one"
            )
        try:
            recomputed = recompute(spec)
        except Exception as exc:  # noqa: BLE001 - auditor failure is not guilt
            record.status = PENDING_REVIEW
            record.reason = f"auditor could not recompute: {type(exc).__name__}: {exc}"
            record.history.append(PENDING_REVIEW)
            return record

        ok, stats, reason = compare(self._snapshot[key], recomputed, rtol=self.rtol, atol=self.atol)
        record.stats = stats
        record.recomputed_digest = delta_digest(recomputed)
        record.reason = reason
        record.status = AUDITED_PASS if ok else AUDIT_FAILED
        record.history.append(record.status)
        return record

    def mark_not_sampled(self, account: bytes, spec: TaskSpec) -> AuditRecord:
        key = (account, spec.task_id)
        record = self._records[key]
        if record.status != RECEIVED:
            raise AuditError(f"cannot mark {record.status} as not sampled")
        record.status = NOT_SAMPLED
        record.reason = "outside the sampled subset; not a verification pass"
        record.history.append(NOT_SAMPLED)
        return record

    # -- settlement --------------------------------------------------------

    def settle_eligible(self) -> list[Submission]:
        """Only audited-pass shares may be paid; everything else waits."""
        eligible = []
        for (account, task_id), record in self._records.items():
            if record.status != AUDITED_PASS:
                continue
            key = (account, task_id)
            submission = self._submissions[key]
            # Re-verify at payout time: a submission mutated after the audit must
            # not stay eligible.
            if delta_digest(submission.delta) != submission.claimed_digest:
                record.status = PENDING_REVIEW
                record.reason = "parameters changed after the audit"
                record.history.append(PENDING_REVIEW)
                continue
            if delta_digest(self._snapshot[key]) != submission.claimed_digest:
                record.status = PENDING_REVIEW
                record.reason = "audited snapshot no longer matches the claim"
                record.history.append(PENDING_REVIEW)
                continue
            eligible.append(submission)
        return eligible

    def records(self) -> list[AuditRecord]:
        return list(self._records.values())

    def status_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for record in self._records.values():
            counts[record.status] = counts.get(record.status, 0) + 1
        return counts


def sampling_probability(p: float, m: int) -> float:
    """Probability that at least one of m bad shares is caught."""
    if not 0 <= p <= 1:
        raise AuditError("p must be in [0, 1]")
    return 1.0 - (1.0 - p) ** m
