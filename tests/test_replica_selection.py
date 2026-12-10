import hashlib

import pytest

from yuki.replica_selection import select_replica_workers


@pytest.fixture
def workers():
    return [{"account": bytes([i]) * 32, "worker_public_key": bytes([i + 20]) * 32}
            for i in range(10)]


def test_selection_is_deterministic_in_slot_order(workers):
    original = [dict(worker) for worker in workers]
    expected = sorted(workers, key=lambda worker: hashlib.sha256(
        b"yuki-replica-select/v1" + b"seed" + worker["account"]
        + worker["worker_public_key"]).digest())[:3]
    assert select_replica_workers(workers, 3, b"seed") == expected
    assert select_replica_workers(list(reversed(workers)), 3, b"seed") == expected
    assert workers == original


def test_selection_has_distinct_accounts_and_keys(workers):
    selected = select_replica_workers(workers, len(workers), b"seed")
    assert len(selected) == len(workers)
    for field in ("account", "worker_public_key"):
        assert len({worker[field] for worker in selected}) == len(selected)


def test_selection_is_seed_sensitive(workers):
    assert select_replica_workers(workers, 3, b"one") != select_replica_workers(
        workers, 3, b"two")


@pytest.mark.parametrize("pool_size,count", [(0, 2), (1, 2), (3, 4)])
def test_selection_rejects_insufficient_pool(workers, pool_size, count):
    with pytest.raises(ValueError, match="need"):
        select_replica_workers(workers[:pool_size], count, b"seed")


@pytest.mark.parametrize("count", [-1, 0, 1])
def test_selection_rejects_count_below_two(workers, count):
    with pytest.raises(ValueError, match="at least 2"):
        select_replica_workers(workers, count, b"seed")


@pytest.mark.parametrize("field", ["account", "worker_public_key", "both"])
def test_selection_rejects_duplicate_identity_anywhere_in_pool(workers, field):
    for name in ("account", "worker_public_key"):
        if field in (name, "both"):
            workers[-1][name] = workers[-2][name]
    with pytest.raises(ValueError, match="duplicate"):
        select_replica_workers(workers, 2, b"seed")


@pytest.mark.parametrize("field", ["account", "worker_public_key"])
def test_selection_requires_byte_identities(workers, field):
    workers[0][field] = "not bytes"
    with pytest.raises(ValueError, match="must be bytes"):
        select_replica_workers(workers, 2, b"seed")
