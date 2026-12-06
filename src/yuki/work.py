"""Bridge from measured training to settlement contribution events.

The point of this module is narrow: settlement must consume *measured* tokens
and a verifiable evidence digest, not a number a worker typed.  Everything that
decides whether work is acceptable lives here, so the settlement engine can stay
ignorant of training internals.

What is checked:

* the result's parameters hash to the claimed digest;
* the validation loss recomputes from those parameters;
* claimed tokens equal ``steps * batch`` — a worker cannot round up;
* a work unit is accepted once (same rule as the settlement engine).

What is not checked: whether the worker used the assigned shard, or whether the
gradients came from real data.  That requires independent verification.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from . import canonical
from .settlement import ContributionEvent
from .training import TrainingResult, verify_result


class WorkError(ValueError):
    pass


class DuplicateWork(WorkError):
    pass


class RejectedWork(WorkError):
    pass


@dataclass(frozen=True)
class AcceptedWork:
    work_unit_id: str
    account: bytes
    tokens: int
    evidence_digest: bytes
    val_loss: float
    worker: int
    shard: int

    def to_event(self, *, settlement_day: int, accepted_height: int, pool: str = "training") -> ContributionEvent:
        return ContributionEvent(
            event_id=f"work:{self.work_unit_id}",
            work_unit_id=self.work_unit_id,
            account=self.account,
            pool=pool,
            weight=Decimal(int(self.tokens)),
            evidence_digest=self.evidence_digest,
            settlement_day=settlement_day,
            accepted_height=accepted_height,
        )



class TrainingWorkLedger:
    """Accepts verified training results exactly once."""

    def __init__(self, *, verify: bool = True) -> None:
        self.verify = verify
        self._accepted: dict[str, AcceptedWork] = {}

    def submit(self, result: TrainingResult, account: bytes) -> AcceptedWork:
        canonical.fixed(account, 32, field="account")
        if result.work_unit_id in self._accepted:
            raise DuplicateWork(f"work unit already accepted: {result.work_unit_id}")
        if result.tokens != result.steps * result.batch:
            raise RejectedWork(
                f"claimed {result.tokens} tokens but {result.steps} steps x {result.batch} batch "
                f"= {result.steps * result.batch}"
            )
        if result.steps <= 0:
            raise RejectedWork("work unit contains no complete optimizer steps")
        if self.verify and not verify_result(result):
            raise RejectedWork(f"verification failed for {result.work_unit_id}")
        work = AcceptedWork(
            work_unit_id=result.work_unit_id,
            account=bytes(account),
            tokens=result.tokens,
            evidence_digest=result.weights_digest,
            val_loss=result.val_loss,
            worker=result.worker,
            shard=result.shard,
        )
        self._accepted[result.work_unit_id] = work
        return work

    def accepted(self) -> tuple[AcceptedWork, ...]:
        return tuple(self._accepted.values())

    def total_tokens(self) -> int:
        return sum(work.tokens for work in self._accepted.values())
