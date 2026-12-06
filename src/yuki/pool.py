"""Reusable pool service: one audited work item, one settlement event.

The earlier demo joined audit eligibility to the ledger's *account totals*.
That let an account's unaudited shares increase the weight of its one audited
submission.  This module keeps the join at the level of a single work item:

* a v2 share is signed over task id, fixed spec digest, work-unit id, token
  claim and result-byte digest;
* the pool issues one deterministic assignment per ``(account, spec digest)``,
  so a new work-unit id cannot re-claim the same specified work;
* work weight is ``spec.steps * spec.batch``, not the miner's token claim;
* the artefact is fetched by its content id, checked against the signed digest,
  replayed, and the audit record is bound to that work item;
* only ``audited_pass`` work can become a ``ContributionEvent``.

This is still an in-process prototype.  Assignments, work records and audit
records are not persisted; a restart loses them.  Replay auditing is not a
training proof and does not establish that useful work happened off-protocol.
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Callable, Mapping

import numpy as np

from . import canonical, units
from .artefacts import ArtefactError, ArtefactStore
from .audit import (
    AUDITED_PASS,
    RECEIVED,
    AuditRecord,
    Auditor,
    Submission,
    TaskSpec,
    delta_digest,
)
from .crypto.hybrid import HybridPublicKey
from .settlement import ContributionEvent, POOL_TRAINING
from .shares import SHARE_VERSION, Share, ShareError, SignedShare


class PoolError(ValueError):
    """The pool cannot accept this work item."""


class UnknownTask(PoolError):
    pass


class UnknownAccount(PoolError):
    pass


class TaskExists(PoolError):
    pass


class DuplicateWork(PoolError):
    pass


class SettlementWindowMismatch(PoolError):
    """A work item was already bound to a different settlement day."""


def _digest(domain: bytes, payload: bytes) -> bytes:
    return hashlib.sha256(canonical.tagged(domain, payload)).digest()


def _audit_record_digest(record: AuditRecord) -> bytes:
    """Stable digest of the audit conclusion (no floats in canonical JSON)."""
    payload = {
        "task_id": record.task_id,
        "account": record.account.hex(),
        "status": record.status,
        "reason": record.reason,
        "recomputed_digest": record.recomputed_digest,
        "auditor": record.auditor,
        "history": list(record.history),
        "stats": {
            "tensors": record.stats.tensors,
            "elements": record.stats.elements,
            "max_abs": f"{record.stats.max_abs:.17g}",
            "mean_abs": f"{record.stats.mean_abs:.17g}",
        },
    }
    return _digest(b"YUKI/v0.8/audit-record", canonical.canonical_json(payload))


@dataclass(frozen=True)
class PoolTask:
    spec: TaskSpec
    recompute: Callable[[TaskSpec], Mapping[str, np.ndarray]]

    def __post_init__(self) -> None:
        if not callable(self.recompute):
            raise PoolError("recompute must be callable")

    @property
    def weight(self) -> Decimal:
        return units.as_decimal(self.spec.work_units)


@dataclass(frozen=True)
class Assignment:
    task_id: str
    spec_digest: str
    account: bytes
    assignment_id: str
    work_unit_id: str
    weight: Decimal

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "spec_digest": self.spec_digest,
            "account": self.account.hex(),
            "assignment_id": self.assignment_id,
            "work_unit_id": self.work_unit_id,
            "weight": units.format_amount(self.weight),
        }


@dataclass(frozen=True)
class WorkRecord:
    """One signed share, its audit record and its settlement identity."""

    task_id: str
    spec_digest: str
    account: bytes
    work_unit_id: str
    assignment_id: str
    artefact_id: str
    artefact_digest: bytes
    result_digest: bytes
    weight: Decimal
    status: str
    reason: str
    audit_record_digest: bytes
    event_id: str
    settlement_day: int | None = None
    settlement_version: int | None = None

    @property
    def settleable(self) -> bool:
        return (
            self.status == AUDITED_PASS
            and len(self.result_digest) == 32
            and self.result_digest != b"\x00" * 32
        )

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "spec_digest": self.spec_digest,
            "account": self.account.hex(),
            "work_unit_id": self.work_unit_id,
            "assignment_id": self.assignment_id,
            "artefact_id": self.artefact_id,
            "artefact_digest": self.artefact_digest.hex(),
            "result_digest": self.result_digest.hex(),
            "weight": units.format_amount(self.weight),
            "status": self.status,
            "reason": self.reason,
            "audit_record_digest": self.audit_record_digest.hex(),
            "event_id": self.event_id,
            "settlement_day": self.settlement_day,
            "settlement_version": self.settlement_version,
        }


class PoolService:
    """In-process orchestration of assignment, ingestion, audit and events."""

    def __init__(
        self,
        store: ArtefactStore,
        *,
        auditor: Auditor | None = None,
    ) -> None:
        self.store = store
        self.auditor = auditor or Auditor()
        self._tasks: dict[str, PoolTask] = {}
        self._accounts: dict[bytes, HybridPublicKey] = {}
        self._works: dict[tuple[bytes, str], WorkRecord] = {}
        self._units: set[str] = set()
        self._results: set[tuple[bytes, bytes]] = set()
        self._lock = threading.RLock()

    # -- registration ------------------------------------------------------

    def register_task(
        self,
        spec: TaskSpec,
        recompute: Callable[[TaskSpec], Mapping[str, np.ndarray]],
    ) -> PoolTask:
        with self._lock:
            if spec.task_id in self._tasks:
                raise TaskExists(f"task {spec.task_id} is already registered")
            task = PoolTask(spec=spec, recompute=recompute)
            self._tasks[spec.task_id] = task
            return task

    def register_account(self, account: bytes, public_key: HybridPublicKey) -> None:
        with self._lock:
            account = canonical.fixed(account, 32, field="account")
            known = self._accounts.get(account)
            if known is not None and known != public_key:
                raise PoolError("account is already registered with a different key")
            self._accounts[account] = public_key

    def task(self, task_id: str) -> PoolTask:
        try:
            return self._tasks[task_id]
        except KeyError:
            raise UnknownTask(f"unknown task: {task_id}") from None

    def assignment(self, task_id: str, account: bytes) -> Assignment:
        """Deterministic one-work-per-(account, spec) assignment."""
        with self._lock:
            task = self.task(task_id)
            account = canonical.fixed(account, 32, field="account")
            if account not in self._accounts:
                raise UnknownAccount(f"account {account.hex()[:12]}… is not registered")
            payload = canonical.canonical_json(
                {
                    "account": account.hex(),
                    "spec_digest": task.spec.digest,
                    "task_id": task.spec.task_id,
                }
            )
            digest = _digest(b"YUKI/v0.8/assignment", payload).hex()
            return Assignment(
                task_id=task.spec.task_id,
                spec_digest=task.spec.digest,
                account=account,
                assignment_id=f"as-{digest}",
                work_unit_id=f"wu-{digest}",
                weight=task.weight,
            )

    # -- ingestion and audit ----------------------------------------------

    def submit(
        self,
        signed: SignedShare,
        *,
        artefact_id: str,
        audit: bool = True,
    ) -> WorkRecord:
        """Accept one v2 share and (by default) audit it synchronously.

        ``audit=False`` records the submission for a caller that owns a durable
        queue; it never makes the work settleable by itself.
        """
        share = signed.share
        with self._lock:
            if share.version != SHARE_VERSION:
                raise PoolError(
                    "unbound share v1 is transport-only; sign a v2 share with task_id "
                    "and spec_digest"
                )
            task = self.task(share.task_id)
            if share.spec_digest != task.spec.digest:
                raise PoolError("share spec digest does not match the registered task")
            public_key = self._accounts.get(share.account)
            if public_key is None:
                raise UnknownAccount(f"account {share.account.hex()[:12]}… is not registered")

            assignment = self.assignment(task.spec.task_id, share.account)
            if share.work_unit_id != assignment.work_unit_id:
                raise PoolError(
                    "work_unit_id is not the pool assignment for this account and spec"
                )
            if share.tokens != task.spec.work_units:
                raise PoolError(
                    f"declared tokens {share.tokens} do not equal task-derived work "
                    f"{task.spec.work_units}"
                )

            key = (share.account, task.spec.digest)
            result_key = (share.account, share.evidence_digest)
            if (
                key in self._works
                or share.work_unit_id in self._units
                or result_key in self._results
            ):
                raise DuplicateWork("this work item is already submitted")

            try:
                signed.verify(public_key)
            except Exception as exc:  # noqa: BLE001 - normalise hybrid errors
                raise ShareError(f"share signature rejected: {exc}") from exc

            artefact_id = str(artefact_id)
            if (
                len(artefact_id) != 64
                or any(char not in "0123456789abcdef" for char in artefact_id)
            ):
                raise PoolError("artefact_id must be a 64-character lowercase sha256 hex digest")

            try:
                delta = self.store.fetch(artefact_id, expected_digest=share.evidence_digest)
            except ArtefactError as exc:
                raise PoolError(str(exc)) from exc

            submission = Submission(
                task_id=share.task_id,
                account=share.account,
                delta=delta,
                claimed_digest=delta_digest(delta),
                signature=signed.signature.to_bytes(),
                work_unit_id=share.work_unit_id,
                spec_digest=share.spec_digest,
                artefact_digest=share.evidence_digest,
            )
            record = self.auditor.submit(submission, task.spec)
            if audit:
                record = self.auditor.audit(share.account, task.spec, task.recompute)

            work = self._make_work(task, share, assignment, record, artefact_id)
            self._works[key] = work
            self._units.add(share.work_unit_id)
            self._results.add(result_key)
            return work

    def audit_work(self, account: bytes, task_id: str) -> WorkRecord:
        """Run a queued audit; only a queued ``RECEIVED`` item is eligible."""
        with self._lock:
            task = self.task(task_id)
            key = (bytes(account), task.spec.digest)
            work = self._works.get(key)
            if work is None:
                raise PoolError("no submitted work for this account and task")
            if work.status != RECEIVED:
                raise PoolError(f"work is already {work.status}")
            record = self.auditor.audit(work.account, task.spec, task.recompute)
            updated = self._make_work(
                task,
                self._share_for(work),
                self.assignment(task_id, work.account),
                record,
                work.artefact_id,
            )
            self._works[key] = updated
            return updated

    def mark_not_sampled(self, account: bytes, task_id: str) -> WorkRecord:
        """Mark a queued submission outside the sample; never a pass."""
        with self._lock:
            task = self.task(task_id)
            key = (bytes(account), task.spec.digest)
            work = self._works.get(key)
            if work is None:
                raise PoolError("no submitted work for this account and task")
            record = self.auditor.mark_not_sampled(work.account, task.spec)
            updated = replace(
                work,
                status=record.status,
                reason=record.reason,
                audit_record_digest=_audit_record_digest(record),
            )
            self._works[key] = updated
            return updated

    @staticmethod
    def _share_for(work: WorkRecord) -> Share:
        return Share(
            account=work.account,
            work_unit_id=work.work_unit_id,
            tokens=int(work.weight),
            evidence_digest=work.artefact_digest,
            task_id=work.task_id,
            spec_digest=work.spec_digest,
        )

    def _make_work(
        self,
        task: PoolTask,
        share: Share,
        assignment: Assignment,
        record: AuditRecord,
        artefact_id: str,
    ) -> WorkRecord:
        result_digest = (
            bytes.fromhex(record.recomputed_digest) if record.recomputed_digest else b""
        )
        event_payload = canonical.canonical_json(
            {
                "account": share.account.hex(),
                "artefact_digest": share.evidence_digest.hex(),
                "result_digest": result_digest.hex(),
                "spec_digest": task.spec.digest,
                "work_unit_id": assignment.work_unit_id,
            }
        )
        return WorkRecord(
            task_id=task.spec.task_id,
            spec_digest=task.spec.digest,
            account=share.account,
            work_unit_id=assignment.work_unit_id,
            assignment_id=assignment.assignment_id,
            artefact_id=artefact_id,
            artefact_digest=share.evidence_digest,
            result_digest=result_digest,
            weight=task.weight,
            status=record.status,
            reason=record.reason,
            audit_record_digest=_audit_record_digest(record),
            event_id=f"ev-{_digest(b'YUKI/v0.8/event', event_payload).hex()}",
        )

    # -- settlement --------------------------------------------------------

    def settleable(self) -> list[WorkRecord]:
        """Re-check every bound work item against the live audit record."""
        with self._lock:
            eligible = {
                (submission.account, submission.task_id)
                for submission in self.auditor.settle_eligible()
            }
            records = {
                (record.account, record.task_id): record for record in self.auditor.records()
            }
            result: list[WorkRecord] = []
            for work in self._works.values():
                if work.status != AUDITED_PASS or (work.account, work.task_id) not in eligible:
                    continue
                record = records.get((work.account, work.task_id))
                if record is None or record.status != AUDITED_PASS:
                    continue
                if _audit_record_digest(record) != work.audit_record_digest:
                    continue
                task = self._tasks.get(work.task_id)
                if task is None or work.weight != task.weight:
                    continue
                if len(work.result_digest) != 32 or work.result_digest == b"\x00" * 32:
                    continue
                result.append(work)
            return sorted(result, key=lambda item: (item.account, item.work_unit_id))

    def contribution_events(
        self,
        *,
        day: int,
        manifest_version: int = 1,
        accepted_height: int = 1,
    ) -> list[ContributionEvent]:
        """Export events for one settlement window and bind the work to it.

        The first export binds ``(settlement_day, manifest_version)`` but does
        not mark the work as paid, so a failed send or a new engine can retry
        the *same* window and get the same event ids.  Exporting the same work
        for another day or manifest version raises: a work item has exactly one
        settlement window and cannot be replayed across windows.
        """
        if day < 0:
            raise PoolError("settlement day must not be negative")
        if manifest_version < 1:
            raise PoolError("manifest version must be at least 1")
        with self._lock:
            works = self.settleable()
            for work in works:
                if work.settlement_day is not None and work.settlement_day != day:
                    raise SettlementWindowMismatch(
                        f"work {work.work_unit_id} is bound to day {work.settlement_day}, "
                        f"not day {day}"
                    )
                if (
                    work.settlement_version is not None
                    and work.settlement_version != manifest_version
                ):
                    raise SettlementWindowMismatch(
                        f"work {work.work_unit_id} is bound to manifest version "
                        f"{work.settlement_version}, not {manifest_version}"
                    )
            bound: list[WorkRecord] = []
            for work in works:
                if work.settlement_day is None:
                    work = replace(
                        work,
                        settlement_day=day,
                        settlement_version=manifest_version,
                    )
                    self._works[(work.account, work.spec_digest)] = work
                bound.append(work)
            return [
                ContributionEvent(
                    event_id=work.event_id,
                    work_unit_id=work.work_unit_id,
                    account=work.account,
                    pool=POOL_TRAINING,
                    weight=work.weight,
                    evidence_digest=work.result_digest,
                    settlement_day=day,
                    accepted_height=accepted_height,
                )
                for work in bound
            ]

    def works(self) -> tuple[WorkRecord, ...]:
        with self._lock:
            return tuple(self._works.values())
