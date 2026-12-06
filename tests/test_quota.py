"""Free-quota reservations: atomicity, concurrency caps and timeout safety."""

from __future__ import annotations

import threading

import pytest

from yuki.quota import (
    ConcurrencyExceeded,
    ExecutionStillRunning,
    QuotaExceeded,
    QuotaManager,
    QuotaPolicy,
    ReservationStateError,
)

from .conftest import fake_address

PERIOD = "2026-12"
MODEL = "yuki-mini"


def manager(limit: int = 1000, concurrency: int = 4) -> QuotaManager:
    quotas = QuotaManager()
    quotas.set_policy(QuotaPolicy(model=MODEL, period=PERIOD, limit_tokens=limit, max_concurrency=concurrency))
    return quotas


def test_reserve_settle_releases_the_remainder():
    quotas = manager()
    account = fake_address(1)
    reservation = quotas.reserve(
        account, period=PERIOD, model=MODEL, input_tokens=100, max_output_tokens=400, now=0, ttl=60
    )
    assert quotas.usage(account, period=PERIOD, model=MODEL)["held"] == 500
    quotas.settle(reservation.reservation_id, delivered_input=90, delivered_output=250)
    usage = quotas.usage(account, period=PERIOD, model=MODEL)
    assert usage["used"] == 340
    assert usage["held"] == 0
    assert usage["in_flight"] == 0
    assert usage["remaining"] == 660


def test_quota_exceeded_is_rejected_atomically():
    quotas = manager(limit=500)
    account = fake_address(1)
    quotas.reserve(account, period=PERIOD, model=MODEL, input_tokens=100, max_output_tokens=400, now=0, ttl=60)
    with pytest.raises(QuotaExceeded):
        quotas.reserve(account, period=PERIOD, model=MODEL, input_tokens=1, max_output_tokens=0, now=1, ttl=60)
    assert quotas.usage(account, period=PERIOD, model=MODEL)["held"] == 500


def test_concurrency_cap():
    quotas = manager(limit=10_000, concurrency=2)
    account = fake_address(1)
    for _ in range(2):
        quotas.reserve(account, period=PERIOD, model=MODEL, input_tokens=10, max_output_tokens=10, now=0, ttl=60)
    with pytest.raises(ConcurrencyExceeded):
        quotas.reserve(account, period=PERIOD, model=MODEL, input_tokens=10, max_output_tokens=10, now=0, ttl=60)


def test_timeout_cannot_release_while_execution_may_still_run():
    quotas = manager()
    account = fake_address(1)
    reservation = quotas.reserve(
        account, period=PERIOD, model=MODEL, input_tokens=100, max_output_tokens=100, now=0, ttl=5
    )
    # Past the TTL, but the generation may still be running.
    with pytest.raises(ExecutionStillRunning):
        quotas.release(reservation.reservation_id, execution_stopped=False)
    assert quotas.usage(account, period=PERIOD, model=MODEL)["held"] == 200
    # Once execution is confirmed stopped, capacity returns.
    quotas.release(reservation.reservation_id, execution_stopped=True)
    assert quotas.usage(account, period=PERIOD, model=MODEL)["held"] == 0


def test_server_fault_consumes_nothing():
    quotas = manager()
    account = fake_address(1)
    reservation = quotas.reserve(
        account, period=PERIOD, model=MODEL, input_tokens=100, max_output_tokens=100, now=0, ttl=60
    )
    quotas.settle(reservation.reservation_id, delivered_input=0, delivered_output=0)
    usage = quotas.usage(account, period=PERIOD, model=MODEL)
    assert usage["used"] == 0
    assert usage["remaining"] == 1000


def test_delivered_output_cannot_exceed_reservation():
    quotas = manager()
    account = fake_address(1)
    reservation = quotas.reserve(
        account, period=PERIOD, model=MODEL, input_tokens=10, max_output_tokens=10, now=0, ttl=60
    )
    with pytest.raises(Exception):
        quotas.settle(reservation.reservation_id, delivered_input=10, delivered_output=11)


def test_double_settle_is_rejected():
    quotas = manager()
    account = fake_address(1)
    reservation = quotas.reserve(
        account, period=PERIOD, model=MODEL, input_tokens=10, max_output_tokens=10, now=0, ttl=60
    )
    quotas.settle(reservation.reservation_id, delivered_input=5, delivered_output=5)
    with pytest.raises(ReservationStateError):
        quotas.settle(reservation.reservation_id, delivered_input=5, delivered_output=5)


def test_concurrent_reservations_never_oversubscribe():
    quotas = manager(limit=1000, concurrency=50)
    account = fake_address(1)
    successes: list[str] = []
    failures: list[Exception] = []
    lock = threading.Lock()

    def worker() -> None:
        try:
            reservation = quotas.reserve(
                account, period=PERIOD, model=MODEL, input_tokens=50, max_output_tokens=50, now=0, ttl=60
            )
            with lock:
                successes.append(reservation.reservation_id)
        except Exception as exc:  # noqa: BLE001
            with lock:
                failures.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    usage = quotas.usage(account, period=PERIOD, model=MODEL)
    assert usage["held"] <= 1000
    assert len(successes) == 10
    assert all(isinstance(exc, QuotaExceeded) for exc in failures)
