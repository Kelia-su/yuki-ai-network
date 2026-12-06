"""Lease fencing, single-beneficiary enforcement and deterministic replay."""

from __future__ import annotations

import pytest

from yuki.leases import (
    DuplicateBeneficiary,
    EventLog,
    LeaseExpired,
    LeaseManager,
    StaleFence,
    UnknownWorkUnit,
)

from .conftest import fake_address


def test_assign_and_complete():
    manager = LeaseManager()
    lease = manager.assign("unit-1", "worker-a", task_digest=b"t" * 32, now=0, ttl=10)
    submission = manager.complete(
        lease, beneficiary=fake_address(1), evidence_digest=b"e" * 32, now=3
    )
    assert submission.beneficiary == fake_address(1)
    assert manager.submission("unit-1") == submission


def test_reassigned_unit_fences_the_old_worker():
    manager = LeaseManager()
    old = manager.assign("unit-1", "worker-a", task_digest=b"t" * 32, now=0, ttl=10)
    new = manager.assign("unit-1", "worker-b", task_digest=b"t" * 32, now=1, ttl=10)
    assert new.generation == old.generation + 1
    with pytest.raises(StaleFence):
        manager.complete(old, beneficiary=fake_address(2), evidence_digest=b"e" * 32, now=2)
    manager.complete(new, beneficiary=fake_address(2), evidence_digest=b"e" * 32, now=2)


def test_expired_lease_is_rejected():
    manager = LeaseManager()
    lease = manager.assign("unit-1", "worker-a", task_digest=b"t" * 32, now=0, ttl=5)
    with pytest.raises(LeaseExpired):
        manager.complete(lease, beneficiary=fake_address(1), evidence_digest=b"e" * 32, now=5)
    # Renewal extends the same generation.
    renewed = manager.renew(lease, now=4, ttl=10)
    manager.complete(renewed, beneficiary=fake_address(1), evidence_digest=b"e" * 32, now=4)


def test_one_beneficiary_per_unit():
    manager = LeaseManager()
    lease = manager.assign("unit-1", "worker-a", task_digest=b"t" * 32, now=0, ttl=100)
    manager.complete(lease, beneficiary=fake_address(1), evidence_digest=b"e" * 32, now=1)
    # Same beneficiary: idempotent.
    again = manager.complete(lease, beneficiary=fake_address(1), evidence_digest=b"e" * 32, now=1)
    assert again.beneficiary == fake_address(1)
    # Different beneficiary: rejected, never overwritten.
    with pytest.raises(DuplicateBeneficiary):
        manager.complete(lease, beneficiary=fake_address(2), evidence_digest=b"f" * 32, now=1)


def test_cannot_assign_completed_unit():
    manager = LeaseManager()
    lease = manager.assign("unit-1", "worker-a", task_digest=b"t" * 32, now=0, ttl=100)
    manager.complete(lease, beneficiary=fake_address(1), evidence_digest=b"e" * 32, now=1)
    with pytest.raises(Exception):
        manager.assign("unit-1", "worker-b", task_digest=b"t" * 32, now=2, ttl=100)


def test_revocation_blocks_further_work():
    manager = LeaseManager()
    lease = manager.assign("unit-1", "worker-a", task_digest=b"t" * 32, now=0, ttl=100)
    manager.revoke("unit-1")
    assert manager.is_revoked("unit-1")
    with pytest.raises(Exception):
        manager.complete(lease, beneficiary=fake_address(1), evidence_digest=b"e" * 32, now=1)


def test_unknown_unit():
    manager = LeaseManager()
    with pytest.raises(UnknownWorkUnit):
        manager.revoke("nope")


def make_history() -> LeaseManager:
    manager = LeaseManager()
    first = manager.assign("unit-1", "worker-a", task_digest=b"t" * 32, now=0, ttl=10)
    manager.complete(first, beneficiary=fake_address(1), evidence_digest=b"e" * 32, now=2)
    second = manager.assign("unit-2", "worker-b", task_digest=b"u" * 32, now=3, ttl=10)
    manager.renew(second, now=4, ttl=20)
    manager.assign("unit-3", "worker-c", task_digest=b"v" * 32, now=5, ttl=10)
    manager.revoke("unit-3")
    return manager


def test_replay_reconstructs_identical_state():
    original = make_history()
    replayed = LeaseManager(EventLog(list(original.log.events)))
    assert replayed.state_digest() == original.state_digest()
    assert replayed.submission("unit-1") == original.submission("unit-1")


def test_event_log_detects_gaps():
    manager = make_history()
    events = list(manager.log.events)
    broken = EventLog(events[:1] + events[2:])
    with pytest.raises(Exception):
        LeaseManager(broken)


def test_deterministic_across_two_builds():
    assert make_history().state_digest() == make_history().state_digest()
