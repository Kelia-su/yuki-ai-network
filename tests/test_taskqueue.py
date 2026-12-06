"""Task queue: leases, fencing tokens, retry and persistence."""

from __future__ import annotations

import pytest

from yuki.taskqueue import (
    DONE,
    FAILED,
    LEASED,
    PENDING,
    TaskQueue,
    TaskQueueError,
)


def queue(units: int = 3) -> TaskQueue:
    return TaskQueue.from_specs([(f"u{index}", 10, 100 + index) for index in range(units)])


def test_claim_and_complete():
    tasks = queue(1)
    task, token = tasks.claim("3070", now=0, lease_seconds=60)
    assert task.state == LEASED and task.token == token > 0
    tasks.complete("3070", "u0", token, {"loss": 1.0}, now=5)
    assert tasks.tasks["u0"].state == DONE
    assert tasks.stats()["by_state"][DONE] == 1


def test_claim_returns_none_when_empty():
    tasks = queue(1)
    tasks.claim("3070", now=0, lease_seconds=60)
    assert tasks.claim("5060", now=1, lease_seconds=60) is None


def test_duplicate_completion_is_rejected():
    tasks = queue(1)
    _task, token = tasks.claim("3070", now=0, lease_seconds=60)
    tasks.complete("3070", "u0", token, {"loss": 1.0}, now=5)
    with pytest.raises(TaskQueueError):
        tasks.complete("3070", "u0", token, {"loss": 0.9}, now=6)


def test_wrong_worker_cannot_complete():
    tasks = queue(1)
    _task, token = tasks.claim("3070", now=0, lease_seconds=60)
    with pytest.raises(TaskQueueError):
        tasks.complete("5060", "u0", token, {}, now=5)


def test_expired_lease_is_reclaimed_and_fenced():
    tasks = queue(1)
    _task, old_token = tasks.claim("3070", now=0, lease_seconds=10)
    assert tasks.reclaim_expired(now=11) == ["u0"]
    assert tasks.tasks["u0"].state == PENDING

    _task, new_token = tasks.claim("5060", now=12, lease_seconds=60)
    assert new_token > old_token
    # The old worker coming back late must not be able to claim the result.
    with pytest.raises(TaskQueueError):
        tasks.complete("3070", "u0", old_token, {"loss": 1.0}, now=13)
    tasks.complete("5060", "u0", new_token, {"loss": 1.0}, now=14)


def test_reclaimed_lease_counts_attempts():
    tasks = queue(1)
    tasks.claim("3070", now=0, lease_seconds=10)
    tasks.reclaim_expired(now=11)
    tasks.claim("3070", now=12, lease_seconds=10)
    assert tasks.tasks["u0"].attempts == 2


def test_fail_marks_task_failed():
    tasks = queue(1)
    _task, token = tasks.claim("3070", now=0, lease_seconds=60)
    tasks.fail("3070", "u0", token, "cuda oom", now=5)
    assert tasks.tasks["u0"].state == FAILED
    assert tasks.tasks["u0"].result == {"error": "cuda oom"}


def test_persistence_roundtrip():
    tasks = queue(3)
    tasks.claim("3070", now=0, lease_seconds=60)
    restored = TaskQueue.from_dict(tasks.to_dict())
    assert restored.stats() == tasks.stats()
    # Token counter must keep advancing after a reload.
    second, token = restored.claim("5060", now=1, lease_seconds=60)
    assert token == 2
    assert second.unit_id == "u1"


def test_duplicate_spec_is_rejected():
    with pytest.raises(TaskQueueError):
        TaskQueue.from_specs([("u0", 10, 1), ("u0", 10, 2)])


def test_unknown_unit_and_bad_lease_are_rejected():
    tasks = queue(1)
    with pytest.raises(TaskQueueError):
        tasks.claim("w", now=0, lease_seconds=0)
    with pytest.raises(TaskQueueError):
        tasks.complete("w", "nope", 1, {}, now=0)
