"""Free-quota reservations with atomic accounting (Section 15.3-15.4).

The invariant that matters: a request reserves *estimated input plus maximum
output* before it runs, and the reservation is settled against measured usage
afterwards.  If you reserve only the estimate and the model ignores its output
limit, you have over-committed capacity you never accounted for.

Three failure modes are handled explicitly:

* **Double spending on timeout.**  An expired reservation is not immediately
  returned to the pool.  ``release`` requires confirmation that execution
  stopped (``execution_stopped=True``); otherwise the capacity stays held,
  because a still-running generation that later reports usage would otherwise
  be spent twice.
* **Server faults cost nothing.**  Settling a failed request with zero
  delivered tokens releases the whole reservation.
* **Concurrency caps.**  Per-account and global in-flight counts are enforced
  under the same lock as the token accounting.
"""

from __future__ import annotations

import hashlib
import threading
import uuid
from dataclasses import dataclass

from . import canonical

HELD = "held"
SETTLED = "settled"
RELEASED = "released"


class QuotaError(ValueError):
    pass


class QuotaExceeded(QuotaError):
    pass


class ConcurrencyExceeded(QuotaError):
    pass


class UnknownReservation(QuotaError):
    pass


class ReservationStateError(QuotaError):
    pass


class ExecutionStillRunning(QuotaError):
    pass


@dataclass(frozen=True)
class QuotaPolicy:
    model: str
    period: str
    limit_tokens: int
    max_concurrency: int = 4

    def __post_init__(self) -> None:
        if not self.model:
            raise QuotaError("model must not be empty")
        if not self.period:
            raise QuotaError("period must not be empty")
        if self.limit_tokens <= 0:
            raise QuotaError("limit_tokens must be positive")
        if self.max_concurrency < 1:
            raise QuotaError("max_concurrency must be at least 1")

    @property
    def key(self) -> tuple[str, str]:
        return (self.period, self.model)


@dataclass
class Reservation:
    reservation_id: str
    account: bytes
    policy_key: tuple[str, str]
    reserved_input: int
    reserved_output: int
    created_at: int
    expires_at: int
    state: str = HELD
    delivered_input: int = 0
    delivered_output: int = 0

    @property
    def held_tokens(self) -> int:
        return self.reserved_input + self.reserved_output

    @property
    def charged_tokens(self) -> int:
        return self.delivered_input + self.delivered_output

    def summary(self) -> dict:
        return {
            "reservation_id": self.reservation_id,
            "account": self.account.hex(),
            "model": self.policy_key[1],
            "period": self.policy_key[0],
            "state": self.state,
            "reserved": self.held_tokens,
            "delivered": self.charged_tokens,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
        }


@dataclass
class _Usage:
    used_tokens: int = 0
    held_tokens: int = 0
    in_flight: int = 0


class QuotaManager:
    """Thread-safe free-quota accounting.

    ``global_max_concurrency`` mirrors Section 15.4's global hard cap; it is
    optional so small tests can ignore it.
    """

    def __init__(self, *, global_max_concurrency: int | None = None) -> None:
        if global_max_concurrency is not None and global_max_concurrency < 1:
            raise QuotaError("global_max_concurrency must be at least 1")
        self._lock = threading.RLock()
        self._policies: dict[tuple[str, str], QuotaPolicy] = {}
        self._usage: dict[tuple[bytes, tuple[str, str]], _Usage] = {}
        self._reservations: dict[str, Reservation] = {}
        self._global_in_flight = 0
        self.global_max_concurrency = global_max_concurrency

    # -- configuration -----------------------------------------------------

    def set_policy(self, policy: QuotaPolicy) -> None:
        with self._lock:
            self._policies[policy.key] = policy

    def policy(self, period: str, model: str) -> QuotaPolicy:
        try:
            return self._policies[(period, model)]
        except KeyError:
            raise QuotaError(f"no quota policy for period {period} model {model}") from None

    # -- operations --------------------------------------------------------

    def reserve(
        self,
        account: bytes,
        *,
        period: str,
        model: str,
        input_tokens: int,
        max_output_tokens: int,
        now: int,
        ttl: int,
    ) -> Reservation:
        canonical.fixed(account, 32, field="account")
        if input_tokens < 0 or max_output_tokens < 0:
            raise QuotaError("token counts must not be negative")
        if input_tokens + max_output_tokens <= 0:
            raise QuotaError("reservation must be non-empty")
        if ttl <= 0:
            raise QuotaError("ttl must be positive")
        policy = self.policy(period, model)
        amount = input_tokens + max_output_tokens
        with self._lock:
            usage = self._usage.setdefault((bytes(account), policy.key), _Usage())
            total_used = usage.used_tokens + usage.held_tokens + amount
            if total_used > policy.limit_tokens:
                raise QuotaExceeded(
                    f"quota exceeded for {account.hex()[:8]} model {model}: "
                    f"{usage.used_tokens + usage.held_tokens} used/held + {amount} > {policy.limit_tokens}"
                )
            if usage.in_flight + 1 > policy.max_concurrency:
                raise ConcurrencyExceeded(
                    f"per-account concurrency {policy.max_concurrency} reached"
                )
            if (
                self.global_max_concurrency is not None
                and self._global_in_flight + 1 > self.global_max_concurrency
            ):
                raise ConcurrencyExceeded("global concurrency cap reached")
            reservation = Reservation(
                reservation_id=uuid.uuid4().hex,
                account=bytes(account),
                policy_key=policy.key,
                reserved_input=input_tokens,
                reserved_output=max_output_tokens,
                created_at=now,
                expires_at=now + ttl,
            )
            usage.held_tokens += amount
            usage.in_flight += 1
            self._global_in_flight += 1
            self._reservations[reservation.reservation_id] = reservation
            return reservation

    def settle(
        self,
        reservation_id: str,
        *,
        delivered_input: int,
        delivered_output: int,
    ) -> Reservation:
        """Charge measured usage and release the reservation's remainder."""
        if delivered_input < 0 or delivered_output < 0:
            raise QuotaError("delivered tokens must not be negative")
        with self._lock:
            reservation = self._require(reservation_id)
            if reservation.state != HELD:
                raise ReservationStateError(
                    f"reservation {reservation_id} is already {reservation.state}"
                )
            if delivered_input > reservation.reserved_input:
                raise QuotaError("delivered input exceeds the reserved estimate")
            if delivered_output > reservation.reserved_output:
                raise QuotaError("delivered output exceeds the reserved maximum")
            usage = self._usage[(reservation.account, reservation.policy_key)]
            usage.held_tokens -= reservation.held_tokens
            usage.used_tokens += delivered_input + delivered_output
            usage.in_flight -= 1
            self._global_in_flight -= 1
            reservation.delivered_input = delivered_input
            reservation.delivered_output = delivered_output
            reservation.state = SETTLED
            return reservation

    def release(self, reservation_id: str, *, execution_stopped: bool) -> Reservation:
        """Return reserved capacity — but only once execution has stopped.

        ``execution_stopped=False`` is the timeout case: the caller cannot prove
        the generation ended, so releasing would let the same capacity be
        promised twice.  The reservation stays held and the caller is told so.
        """
        with self._lock:
            reservation = self._require(reservation_id)
            if reservation.state != HELD:
                raise ReservationStateError(
                    f"reservation {reservation_id} is already {reservation.state}"
                )
            if not execution_stopped:
                raise ExecutionStillRunning(
                    f"reservation {reservation_id} cannot be released while execution may still run"
                )
            usage = self._usage[(reservation.account, reservation.policy_key)]
            usage.held_tokens -= reservation.held_tokens
            usage.in_flight -= 1
            self._global_in_flight -= 1
            reservation.state = RELEASED
            return reservation

    # -- queries -----------------------------------------------------------

    def usage(self, account: bytes, *, period: str, model: str) -> dict:
        with self._lock:
            usage = self._usage.get((bytes(account), (period, model)))
            policy = self.policy(period, model)
            if usage is None:
                return {
                    "used": 0,
                    "held": 0,
                    "in_flight": 0,
                    "limit": policy.limit_tokens,
                    "remaining": policy.limit_tokens,
                }
            return {
                "used": usage.used_tokens,
                "held": usage.held_tokens,
                "in_flight": usage.in_flight,
                "limit": policy.limit_tokens,
                "remaining": policy.limit_tokens - usage.used_tokens - usage.held_tokens,
            }

    def reservation(self, reservation_id: str) -> Reservation:
        with self._lock:
            return self._require(reservation_id)

    def _require(self, reservation_id: str) -> Reservation:
        try:
            return self._reservations[reservation_id]
        except KeyError:
            raise UnknownReservation(reservation_id) from None

    def state_digest(self) -> bytes:
        """Deterministic fingerprint of accounting state (for invariant tests)."""
        with self._lock:
            payload = {
                "usage": {
                    f"{account.hex()}:{key[0]}:{key[1]}": {
                        "used": usage.used_tokens,
                        "held": usage.held_tokens,
                        "in_flight": usage.in_flight,
                    }
                    for (account, key), usage in sorted(self._usage.items())
                },
                "reservations": {
                    rid: {
                        "state": reservation.state,
                        "held": reservation.held_tokens,
                        "delivered": reservation.charged_tokens,
                    }
                    for rid, reservation in sorted(self._reservations.items())
                },
            }
            return hashlib.sha256(
                canonical.tagged(b"YUKI/v0.7/quota-state", canonical.canonical_json(payload))
            ).digest()
