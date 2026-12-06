"""Work-unit leases, fencing tokens and append-only replay (Roadmap stage 1).

The failure this prevents is mundane and expensive: a worker whose lease
expired keeps training and submits anyway, or a scheduler reassigns the same
unit while the old worker is still writing.  Both produce duplicate work that
looks valid.  Fencing solves it by making the lease *generation* part of the
submission: only the highest generation can be accepted, no matter what
timestamps or network delays say.

Replay matters for the same reason.  Every state change is an append-only event;
rebuilding from the log must produce byte-identical state, otherwise an
operator restart silently rewrites who owns which unit.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Iterable

from . import canonical


class LeaseError(ValueError):
    pass


class UnknownWorkUnit(LeaseError):
    pass


class LeaseExpired(LeaseError):
    pass


class StaleFence(LeaseError):
    pass


class DuplicateBeneficiary(LeaseError):
    pass


@dataclass(frozen=True)
class Lease:
    work_unit_id: str
    worker: str
    generation: int
    issued_at: int
    expires_at: int
    task_digest: bytes

    def __post_init__(self) -> None:
        if not self.work_unit_id or not self.worker:
            raise LeaseError("work_unit_id and worker must not be empty")
        if self.generation < 1:
            raise LeaseError("generation starts at 1")
        if self.expires_at <= self.issued_at:
            raise LeaseError("lease must expire after it is issued")
        canonical.fixed(self.task_digest, 32, field="task_digest")


@dataclass(frozen=True)
class Event:
    seq: int
    kind: str
    payload: dict

    def digest(self) -> bytes:
        return hashlib.sha256(
            canonical.tagged(
                b"YUKI/v0.7/lease-event",
                canonical.canonical_json({"seq": self.seq, "kind": self.kind, "payload": self.payload}),
            )
        ).digest()


@dataclass
class EventLog:
    """Append-only log; ``seq`` is contiguous so gaps are detectable."""

    events: list[Event] = field(default_factory=list)

    def append(self, kind: str, payload: dict) -> Event:
        event = Event(seq=len(self.events) + 1, kind=kind, payload=payload)
        # Force canonicalisability now rather than at replay time.
        canonical.canonical_json(event.payload)
        self.events.append(event)
        return event

    def validate(self) -> None:
        for index, event in enumerate(self.events, start=1):
            if event.seq != index:
                raise LeaseError(f"event log gap at {index}: found seq {event.seq}")

    def head_digest(self) -> bytes:
        if not self.events:
            return b"\x00" * 32
        return self.events[-1].digest()


@dataclass(frozen=True)
class Submission:
    work_unit_id: str
    worker: str
    beneficiary: bytes
    generation: int
    evidence_digest: bytes
    accepted_at: int


class LeaseManager:
    """Deterministic lease state machine.

    All time is passed in explicitly (``now``); nothing reads the wall clock,
    which is what makes replay exact.
    """

    def __init__(self, log: EventLog | None = None) -> None:
        self.log = log if log is not None else EventLog()
        self._generation: dict[str, int] = {}
        self._lease: dict[str, Lease] = {}
        self._revoked: set[str] = set()
        self._submissions: dict[str, Submission] = {}
        if self.log.events:
            self._replay()

    # -- commands ----------------------------------------------------------

    def assign(
        self,
        work_unit_id: str,
        worker: str,
        *,
        task_digest: bytes,
        now: int,
        ttl: int,
    ) -> Lease:
        if not work_unit_id or not worker:
            raise LeaseError("work_unit_id and worker must not be empty")
        if ttl <= 0:
            raise LeaseError("ttl must be positive")
        if work_unit_id in self._submissions:
            raise LeaseError(f"work unit {work_unit_id} is already complete")
        generation = self._generation.get(work_unit_id, 0) + 1
        lease = Lease(
            work_unit_id=work_unit_id,
            worker=worker,
            generation=generation,
            issued_at=now,
            expires_at=now + ttl,
            task_digest=bytes(task_digest),
        )
        self._commit(
            "assign",
            {
                "work_unit_id": work_unit_id,
                "worker": worker,
                "generation": generation,
                "issued_at": now,
                "expires_at": now + ttl,
                "task_digest": bytes(task_digest).hex(),
            },
        )
        return lease

    def renew(self, lease: Lease, *, now: int, ttl: int) -> Lease:
        self._validate(lease, now=now)
        if ttl <= 0:
            raise LeaseError("ttl must be positive")
        renewed = Lease(
            work_unit_id=lease.work_unit_id,
            worker=lease.worker,
            generation=lease.generation,
            issued_at=now,
            expires_at=now + ttl,
            task_digest=lease.task_digest,
        )
        self._commit(
            "renew",
            {
                "work_unit_id": lease.work_unit_id,
                "generation": lease.generation,
                "issued_at": now,
                "expires_at": now + ttl,
            },
        )
        return renewed

    def complete(
        self,
        lease: Lease,
        *,
        beneficiary: bytes,
        evidence_digest: bytes,
        now: int,
    ) -> Submission:
        """Accept exactly one completion per work unit.

        Re-submitting from the same beneficiary is idempotent; a *different*
        beneficiary is rejected rather than overwritten — ownership disputes go
        through the appeal path, not through last-write-wins.
        """
        self._validate(lease, now=now)
        canonical.fixed(beneficiary, 32, field="beneficiary")
        canonical.fixed(evidence_digest, 32, field="evidence_digest")
        existing = self._submissions.get(lease.work_unit_id)
        if existing is not None:
            if existing.beneficiary != bytes(beneficiary):
                raise DuplicateBeneficiary(
                    f"work unit {lease.work_unit_id} already completed by "
                    f"{existing.beneficiary.hex()}"
                )
            return existing
        submission = Submission(
            work_unit_id=lease.work_unit_id,
            worker=lease.worker,
            beneficiary=bytes(beneficiary),
            generation=lease.generation,
            evidence_digest=bytes(evidence_digest),
            accepted_at=now,
        )
        self._commit(
            "complete",
            {
                "work_unit_id": lease.work_unit_id,
                "worker": lease.worker,
                "beneficiary": bytes(beneficiary).hex(),
                "generation": lease.generation,
                "evidence_digest": bytes(evidence_digest).hex(),
                "accepted_at": now,
            },
        )
        return submission

    def revoke(self, work_unit_id: str) -> None:
        if work_unit_id not in self._generation:
            raise UnknownWorkUnit(work_unit_id)
        self._commit("revoke", {"work_unit_id": work_unit_id})

    # -- queries -----------------------------------------------------------

    def lease(self, work_unit_id: str) -> Lease | None:
        return self._lease.get(work_unit_id)

    def submission(self, work_unit_id: str) -> Submission | None:
        return self._submissions.get(work_unit_id)

    def submissions(self) -> tuple[Submission, ...]:
        return tuple(self._submissions.values())

    def generation(self, work_unit_id: str) -> int:
        return self._generation.get(work_unit_id, 0)

    def is_revoked(self, work_unit_id: str) -> bool:
        return work_unit_id in self._revoked

    def state_digest(self) -> bytes:
        """Stable fingerprint of live state (used to prove replay fidelity)."""
        state = {
            "generation": dict(sorted(self._generation.items())),
            "revoked": sorted(self._revoked),
            "leases": {
                unit: {
                    "worker": lease.worker,
                    "generation": lease.generation,
                    "issued_at": lease.issued_at,
                    "expires_at": lease.expires_at,
                    "task_digest": lease.task_digest.hex(),
                }
                for unit, lease in sorted(self._lease.items())
            },
            "submissions": {
                unit: {
                    "worker": submission.worker,
                    "beneficiary": submission.beneficiary.hex(),
                    "generation": submission.generation,
                    "evidence_digest": submission.evidence_digest.hex(),
                    "accepted_at": submission.accepted_at,
                }
                for unit, submission in sorted(self._submissions.items())
            },
        }
        return hashlib.sha256(
            canonical.tagged(b"YUKI/v0.7/lease-state", canonical.canonical_json(state))
        ).digest()

    # -- internals ---------------------------------------------------------

    def _validate(self, lease: Lease, *, now: int) -> None:
        if lease.work_unit_id in self._revoked:
            raise LeaseError(f"work unit {lease.work_unit_id} is revoked")
        current = self._generation.get(lease.work_unit_id)
        if current is None:
            raise UnknownWorkUnit(lease.work_unit_id)
        if lease.generation != current:
            raise StaleFence(
                f"stale fencing token {lease.generation} for {lease.work_unit_id}; "
                f"current generation is {current}"
            )
        if now >= lease.expires_at:
            raise LeaseExpired(
                f"lease for {lease.work_unit_id} expired at {lease.expires_at} (now {now})"
            )

    def _commit(self, kind: str, payload: dict) -> None:
        event = self.log.append(kind, payload)
        self._apply(event)

    def _replay(self) -> None:
        self.log.validate()
        for event in self.log.events:
            self._apply(event)

    def _apply(self, event: Event) -> None:
        payload = event.payload
        kind = event.kind
        if kind == "assign":
            unit = payload["work_unit_id"]
            self._generation[unit] = payload["generation"]
            self._lease[unit] = Lease(
                work_unit_id=unit,
                worker=payload["worker"],
                generation=payload["generation"],
                issued_at=payload["issued_at"],
                expires_at=payload["expires_at"],
                task_digest=bytes.fromhex(payload["task_digest"]),
            )
            self._revoked.discard(unit)
        elif kind == "renew":
            unit = payload["work_unit_id"]
            existing = self._lease[unit]
            self._lease[unit] = Lease(
                work_unit_id=unit,
                worker=existing.worker,
                generation=payload["generation"],
                issued_at=payload["issued_at"],
                expires_at=payload["expires_at"],
                task_digest=existing.task_digest,
            )
        elif kind == "complete":
            unit = payload["work_unit_id"]
            self._submissions[unit] = Submission(
                work_unit_id=unit,
                worker=payload["worker"],
                beneficiary=bytes.fromhex(payload["beneficiary"]),
                generation=payload["generation"],
                evidence_digest=bytes.fromhex(payload["evidence_digest"]),
                accepted_at=payload["accepted_at"],
            )
        elif kind == "revoke":
            unit = payload["work_unit_id"]
            self._revoked.add(unit)
            self._lease.pop(unit, None)
        else:  # pragma: no cover - defensive
            raise LeaseError(f"unknown event kind: {kind}")


def replay(events: Iterable[Event]) -> LeaseManager:
    return LeaseManager(EventLog(list(events)))
