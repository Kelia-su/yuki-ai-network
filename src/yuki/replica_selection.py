"""Pure worker selection policy; callers supply the pool and public seed."""
from __future__ import annotations

import hashlib
from typing import Sequence


def select_replica_workers(workers: Sequence[dict], count: int, seed: bytes) -> list:
    """Return workers in hash-ranked slot order without changing the input.

    Accounts and public keys must each be unique throughout the candidate pool.
    The caller must fix the pool and use an independently chosen public seed.
    """
    if not isinstance(count, int) or isinstance(count, bool) or count < 2:
        raise ValueError("count must be an integer of at least 2")
    if len(workers) < count:
        raise ValueError(f"need {count} workers, have {len(workers)}")
    if not isinstance(seed, bytes):
        raise ValueError("seed must be bytes")
    accounts = set()
    keys = set()
    for worker in workers:
        account = worker.get("account")
        key = worker.get("worker_public_key")
        if not isinstance(account, bytes) or not isinstance(key, bytes):
            raise ValueError("account and worker_public_key must be bytes")
        if account in accounts or key in keys:
            raise ValueError("duplicate worker account or public key")
        accounts.add(account)
        keys.add(key)

    def rank(worker):
        account, key = worker["account"], worker["worker_public_key"]
        digest = hashlib.sha256(
            b"yuki-replica-select/v1" + seed + account + key).digest()
        return digest, account, key

    return sorted(workers, key=rank)[:count]
