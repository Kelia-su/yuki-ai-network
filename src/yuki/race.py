"""Commit-reveal race rewards with a quality gate (experimental variant).

This is **not** the whitepaper's issuance rule.  Section 14 pays every eligible
account by effective-token share; this module adds a race layer on top for
experiments: commit a hash first, reveal later, and only verified work that
passes a quality threshold may compete.  The public pool keeps the proportional
rule, with a per-account cap.

Three properties the design depends on:

* **Commit before seeing others' work.**  A commitment is a hash of the weights;
  revealing different weights than committed is a rejection.
* **Quality is a gate, not a score.**  The gate is deterministic: recompute the
  validation loss, compare against ``baseline - delta``, and reject on failure.
  A low-quality submission can never occupy the race position.
* **Copying is a rejection, not a race loss.**  If two accounts reveal the same
  weights digest, the later reveal is invalid and does not earn anything.

Timestamps are passed in by the caller and must come from an external anchor in
a real deployment; a local clock can be rewritten.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from decimal import Decimal

from . import canonical, units
from .training import TrainingResult, verify_result


class RaceError(ValueError):
    pass


@dataclass(frozen=True)
class RacePolicy:
    race_share: Decimal = Decimal("0.7")
    winner_share: Decimal = Decimal("0.8")
    tie_window: int = 30
    per_account_cap: Decimal = Decimal("0.2")
    quality_delta: float = 0.10

    def __post_init__(self) -> None:
        if not Decimal(0) < self.race_share < Decimal(1):
            raise RaceError("race_share must be in (0, 1)")
        if not Decimal(0) < self.winner_share <= Decimal(1):
            raise RaceError("winner_share must be in (0, 1]")
        if self.tie_window < 0:
            raise RaceError("tie_window must not be negative")
        if not Decimal(0) < self.per_account_cap <= Decimal(1):
            raise RaceError("per_account_cap must be in (0, 1]")
        if self.quality_delta <= 0:
            raise RaceError("quality_delta must be positive")

    @property
    def public_share(self) -> Decimal:
        return Decimal(1) - self.race_share


@dataclass
class Reveal:
    account: bytes
    work_unit_id: str
    tokens: int
    val_loss: float
    weights_digest: bytes
    at: int
    valid: bool = False
    reason: str = ""


@dataclass
class Commitment:
    account: bytes
    work_unit_id: str
    digest: bytes
    at: int
    revealed: bool = False


@dataclass
class RaceSettlement:
    day_cap: Decimal
    race_pool: Decimal
    public_pool: Decimal
    payouts: dict[bytes, Decimal]
    winner_group: list[bytes]
    race_paid: Decimal
    public_paid: Decimal
    unissued: Decimal
    metrics: dict = field(default_factory=dict)

    def total_paid(self) -> Decimal:
        return sum(self.payouts.values(), units.ZERO)


class RaceEngine:
    def __init__(self, *, policy: RacePolicy, day_cap: Decimal, baseline_loss: float) -> None:
        self.policy = policy
        self.day_cap = units.floor8(units.parse(day_cap, field="day_cap"))
        self.baseline_loss = float(baseline_loss)
        self._commitments: dict[tuple[bytes, str], Commitment] = {}
        self._reveals: list[Reveal] = []
        self._digest_owner: dict[bytes, bytes] = {}
        self._settled: RaceSettlement | None = None

    # -- phase 1 -----------------------------------------------------------

    @staticmethod
    def commitment_of(result: TrainingResult) -> bytes:
        """Commit to the weights without revealing them."""
        return hashlib.sha256(
            canonical.tagged(b"YUKI/v0.7/race-commitment", result.weights)
        ).digest()

    def commit(self, account: bytes, work_unit_id: str, result: TrainingResult, *, at: int) -> Commitment:
        canonical.fixed(account, 32, field="account")
        key = (bytes(account), work_unit_id)
        if key in self._commitments:
            raise RaceError(f"duplicate commitment for {work_unit_id}")
        commitment = Commitment(
            account=bytes(account),
            work_unit_id=work_unit_id,
            digest=self.commitment_of(result),
            at=at,
        )
        self._commitments[key] = commitment
        return commitment

    # -- phase 2 -----------------------------------------------------------

    def reveal(self, account: bytes, work_unit_id: str, result: TrainingResult, *, at: int) -> Reveal:
        canonical.fixed(account, 32, field="account")
        if self._settled is not None:
            raise RaceError("race already settled")
        key = (bytes(account), work_unit_id)
        commitment = self._commitments.get(key)
        if commitment is None:
            raise RaceError(f"no commitment for {work_unit_id}")
        if commitment.revealed:
            raise RaceError(f"{work_unit_id} already revealed")

        digest = result.weights_digest
        reason = ""
        if self.commitment_of(result) != commitment.digest:
            reason = "revealed weights do not match the commitment"
        elif result.tokens != result.steps * result.batch:
            reason = "token count does not match steps x batch"
        elif not verify_result(result):
            reason = "verification failed"
        elif result.val_loss > self.baseline_loss - self.policy.quality_delta:
            reason = "quality gate failed"
        elif digest in self._digest_owner and self._digest_owner[digest] != bytes(account):
            reason = "plagiarised weights already revealed by another account"

        reveal = Reveal(
            account=bytes(account),
            work_unit_id=work_unit_id,
            tokens=result.tokens,
            val_loss=result.val_loss,
            weights_digest=digest,
            at=at,
            valid=not reason,
            reason=reason,
        )
        commitment.revealed = True
        self._reveals.append(reveal)
        if reveal.valid and digest not in self._digest_owner:
            self._digest_owner[digest] = bytes(account)
        return reveal

    # -- settlement --------------------------------------------------------

    def settle(self) -> RaceSettlement:
        if self._settled is not None:
            return self._settled
        valid = [reveal for reveal in self._reveals if reveal.valid]
        policy = self.policy
        race_pool = units.floor8(self.day_cap * policy.race_share)
        public_pool = units.floor8(self.day_cap * policy.public_share)

        payouts: dict[bytes, Decimal] = {}
        winner_group: list[bytes] = []
        race_paid = units.ZERO
        public_paid = units.ZERO
        cap_hits = 0

        if valid:
            joined = sorted(valid, key=lambda reveal: (reveal.at, reveal.weights_digest))
            first_at = joined[0].at
            winner_group = [
                reveal.account for reveal in joined if reveal.at <= first_at + policy.tie_window
            ]
            winner_pot = units.floor8(race_pool * policy.winner_share)
            per_winner = units.floor8(winner_pot / len(winner_group))
            for account in winner_group:
                payouts[account] = payouts.get(account, units.ZERO) + per_winner
            race_paid = units.floor8(per_winner * len(winner_group))

            # Remaining race budget: proportional to tokens among non-winners.
            others = [reveal for reveal in joined if reveal.account not in winner_group]
            leftover = race_pool - race_paid
            if others and leftover > units.ZERO:
                total_tokens = sum(reveal.tokens for reveal in others)
                for reveal in others:
                    amount = units.floor8(leftover * Decimal(reveal.tokens) / Decimal(total_tokens))
                    payouts[reveal.account] = payouts.get(reveal.account, units.ZERO) + amount
                    race_paid += amount

            total_tokens = sum(reveal.tokens for reveal in valid)
            cap = units.floor8(public_pool * policy.per_account_cap)
            for account in {reveal.account for reveal in valid}:
                tokens = sum(reveal.tokens for reveal in valid if reveal.account == account)
                amount = units.floor8(public_pool * Decimal(tokens) / Decimal(total_tokens))
                if amount > cap:
                    amount = cap
                    cap_hits += 1
                payouts[account] = payouts.get(account, units.ZERO) + amount
                public_paid += amount

        unissued = self.day_cap - (race_paid + public_paid)
        metrics = {
            "committed": len(self._commitments),
            "revealed": len(self._reveals),
            "valid": len(valid),
            "invalid": len(self._reveals) - len(valid),
            "plagiarised": sum(1 for r in self._reveals if "plagiarised" in r.reason),
            "quality_rejected": sum(1 for r in self._reveals if "quality" in r.reason),
            "commitment_mismatch": sum(1 for r in self._reveals if "commitment" in r.reason),
            "non_winner_rate": round(
                (len(valid) - len(winner_group)) / len(valid), 4
            ) if valid else 0.0,
            "cap_hits": cap_hits,
            "winner_group": len(winner_group),
        }
        self._settled = RaceSettlement(
            day_cap=self.day_cap,
            race_pool=race_pool,
            public_pool=public_pool,
            payouts=payouts,
            winner_group=winner_group,
            race_paid=race_paid,
            public_paid=public_paid,
            unissued=unissued,
            metrics=metrics,
        )
        return self._settled
