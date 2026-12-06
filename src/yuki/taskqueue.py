"""Task queue with leases and fencing tokens.

The resident worker should not be handed units by a coordinator that happens to
be alive; it should *claim* work from a queue, exactly like a miner polling a
pool.  This module is the queue half of that:

* a unit is **pending** until a worker claims it, then **leased** with a
  deadline and a fencing token;
* completion requires the current token, so a worker whose lease expired and was
  reassigned cannot overwrite the new owner's result;
* expired leases return to **pending** with an incremented attempt counter, so a
  crashed worker costs time, not correctness.

Deliberately in-memory plus JSON persistence: no external queue system, because
the prototype must run on a 1.2 GiB VPS.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

PENDING = "pending"
LEASED = "leased"
DONE = "done"
FAILED = "failed"


class TaskQueueError(ValueError):
    pass


@dataclass
class Task:
    unit_id: str
    steps: int
    seed: int
    state: str = PENDING
    token: int = 0
    worker: str | None = None
    deadline: int = 0
    attempts: int = 0
    result: dict | None = None

    def to_dict(self) -> dict:
        return {
            "unit_id": self.unit_id,
            "steps": self.steps,
            "seed": self.seed,
            "state": self.state,
            "token": self.token,
            "worker": self.worker,
            "deadline": self.deadline,
            "attempts": self.attempts,
            "result": self.result,
        }


@dataclass
class TaskQueue:
    tasks: dict[str, Task] = field(default_factory=dict)
    _next_token: int = 1

    # -- construction ------------------------------------------------------

    @classmethod
    def from_specs(cls, specs: list[tuple[str, int, int]]) -> "TaskQueue":
        """specs: (unit_id, steps, seed)."""
        queue = cls()
        for unit_id, steps, seed in specs:
            if unit_id in queue.tasks:
                raise TaskQueueError(f"duplicate unit {unit_id}")
            if steps <= 0:
                raise TaskQueueError("steps must be positive")
            queue.tasks[unit_id] = Task(unit_id=unit_id, steps=steps, seed=seed)
        return queue

    # -- worker side -------------------------------------------------------

    def claim(self, worker: str, *, now: int, lease_seconds: int) -> tuple[Task, int] | None:
        if lease_seconds <= 0:
            raise TaskQueueError("lease must be positive")
        for task in self.tasks.values():
            if task.state == PENDING:
                task.state = LEASED
                task.token = self._next_token
                self._next_token += 1
                task.worker = worker
                task.deadline = now + lease_seconds
                task.attempts += 1
                return task, task.token
        return None

    def complete(self, worker: str, unit_id: str, token: int, result: dict, *, now: int) -> Task:
        task = self._require(unit_id)
        if task.state != LEASED:
            raise TaskQueueError(f"unit {unit_id} is {task.state}, not leased")
        if task.token != token:
            raise TaskQueueError(f"stale fencing token for {unit_id} (lease was reassigned)")
        if task.worker != worker:
            raise TaskQueueError(f"unit {unit_id} is leased to {task.worker}, not {worker}")
        task.state = DONE
        task.result = result
        task.worker = worker
        task.deadline = now
        return task

    def fail(self, worker: str, unit_id: str, token: int, reason: str, *, now: int) -> Task:
        task = self._require(unit_id)
        if task.state != LEASED or task.token != token:
            raise TaskQueueError(f"cannot fail {unit_id}: lease no longer valid")
        task.state = FAILED
        task.result = {"error": reason}
        task.deadline = now
        return task

    # -- coordinator side --------------------------------------------------

    def reclaim_expired(self, *, now: int) -> list[str]:
        """Leases past their deadline go back to pending for another attempt."""
        recovered = []
        for task in self.tasks.values():
            if task.state == LEASED and now >= task.deadline:
                task.state = PENDING
                task.worker = None
                recovered.append(task.unit_id)
        return recovered

    def pending(self) -> list[Task]:
        return [task for task in self.tasks.values() if task.state == PENDING]

    def done(self) -> list[Task]:
        return [task for task in self.tasks.values() if task.state == DONE]

    def stats(self) -> dict:
        counts: dict[str, int] = {}
        for task in self.tasks.values():
            counts[task.state] = counts.get(task.state, 0) + 1
        return {
            "total": len(self.tasks),
            "by_state": counts,
            "attempts": sum(task.attempts for task in self.tasks.values()),
        }

    # -- persistence -------------------------------------------------------

    def to_dict(self) -> dict:
        return {"next_token": self._next_token, "tasks": [task.to_dict() for task in self.tasks.values()]}

    @classmethod
    def from_dict(cls, data: dict) -> "TaskQueue":
        queue = cls()
        for raw in data.get("tasks", []):
            task = Task(
                unit_id=raw["unit_id"],
                steps=int(raw["steps"]),
                seed=int(raw["seed"]),
                state=raw.get("state", PENDING),
                token=int(raw.get("token", 0)),
                worker=raw.get("worker"),
                deadline=int(raw.get("deadline", 0)),
                attempts=int(raw.get("attempts", 0)),
                result=raw.get("result"),
            )
            queue.tasks[task.unit_id] = task
        queue._next_token = int(data.get("next_token", 1))
        return queue

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "TaskQueue":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def _require(self, unit_id: str) -> Task:
        try:
            return self.tasks[unit_id]
        except KeyError:
            raise TaskQueueError(f"unknown unit {unit_id}") from None
