"""Contribution statistics, freezing, settlement and idempotent execution.

Implements Section 14 and Section 16.4-16.5 of the whitepaper as an in-process
simulation:

    base    = 1 - fee_rate - audit_rate
    R_i     = floor8(base * G_p * w_i / sum(w))        eligible accounts
    R_i     = 0                                        ineligible, in denominator
    F_p     = floor8(sum(R_i) * fee_rate / base)        treasury issuance
    A_p     = floor8(sum(R_i) * audit_rate / base)      audit reserve
    total   = sum(R_i) + F_p + A_p <= G_p
    unissued = G_p - total

Three properties this module is built around:

1. **The denominator is frozen with the weights.**  Ineligible accounts stay in
   the denominator and their share is *not* redistributed; it becomes unissued
   allowance.  Redistributing would silently change every other recipient's
   payout after the fact.
2. **Execution is idempotent.**  An instruction is keyed by
   ``(day, pool, account, manifest_version)``.  Replaying the same frozen
   manifest — after a crash, a timeout or a reorg — must never mint twice.
3. **Floors, not rounding.**  Amounts are floored to 8 decimals and remainders
   are unissued.  Rounding up would eventually issue more than the cap.

What this does *not* implement: consensus, real finality, on-chain proofs,
data availability, truthful-work verification, or appeals as a legal process.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from decimal import Decimal, localcontext
from typing import Iterable, Sequence

from . import CHAIN_ID, canonical, issuance, merkle, units
from .accounts import AccountRegistry
from .issuance import AUDIT_FEE_RATE, PROTOCOL_FEE_RATE, PoolShares

POOL_TRAINING = "training"
POOL_DEPLOYMENT = "deployment"
VALID_POOLS = (POOL_TRAINING, POOL_DEPLOYMENT)

#: Appeals may be filed for seven days after the settlement day ends; the whole
#: day is frozen only after that window closes and every dispute is resolved.
APPEAL_WINDOW_DAYS = 7

STATUS_PENDING = "pending"
STATUS_CONFIRMED = "confirmed"
STATUS_REVERTED = "reverted"


class SettlementError(ValueError):
    pass


class DuplicateWorkUnit(SettlementError):
    pass


class FreezeNotAllowed(SettlementError):
    pass


class ManifestExists(SettlementError):
    pass


class UnknownManifest(SettlementError):
    pass


class ExecutionError(SettlementError):
    pass


# ---------------------------------------------------------------------------
# events
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContributionEvent:
    """An accepted unit of work assigned to exactly one settlement day.

    ``event_id`` identifies the record; ``work_unit_id`` identifies the work.
    A work unit has one final beneficiary, enforced by the engine — changing an
    execution ID cannot create a second training reward.
    """

    event_id: str
    work_unit_id: str
    account: bytes
    pool: str
    weight: Decimal
    evidence_digest: bytes
    settlement_day: int
    accepted_height: int
    correction_of: str | None = None

    def __post_init__(self) -> None:
        if not self.event_id:
            raise SettlementError("event_id must not be empty")
        if not self.work_unit_id:
            raise SettlementError("work_unit_id must not be empty")
        canonical.fixed(self.account, 32, field="account")
        canonical.fixed(self.evidence_digest, 32, field="evidence_digest")
        if self.pool not in VALID_POOLS:
            raise SettlementError(f"unknown pool: {self.pool!r}")
        units.parse(self.weight, field="weight")
        if self.weight < units.ZERO:
            raise SettlementError("weight must not be negative")
        if self.settlement_day < 0:
            raise SettlementError("settlement_day must not be negative")


@dataclass(frozen=True)
class SettlementEntry:
    account: bytes
    work_unit_id: str
    weight: Decimal
    eligible: bool
    allocation: Decimal
    claim_id: str
    evidence_digest: bytes

    def leaf_payload(self, *, chain_id: int, day: int, pool: str, manifest_version: int) -> dict:
        return {
            "domain": "yuki-settlement-leaf/v1",
            "chain_id": chain_id,
            "day": day,
            "pool": pool,
            "manifest_version": manifest_version,
            "account": self.account.hex(),
            "work_unit_id": self.work_unit_id,
            "evidence_digest": self.evidence_digest.hex(),
            "eligible": self.eligible,
            "allocation": units.format_amount(self.allocation),
            "claim_id": self.claim_id,
        }


# ---------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SettlementManifest:
    day: int
    pool: str
    manifest_version: int
    cap: Decimal
    gross_budget: Decimal
    denominator: Decimal
    entries: tuple[SettlementEntry, ...]
    user_total: Decimal
    treasury: Decimal
    unissued: Decimal
    fee_rate: Decimal
    leaf_root: bytes
    digest: bytes
    frozen_at_height: int
    chain_id: int = CHAIN_ID
    audit: Decimal = units.ZERO
    surcharge: Decimal = units.ZERO
    audit_rate: Decimal = units.ZERO
    surcharge_rate: Decimal = units.ZERO
    founder: Decimal = units.ZERO
    founder_rate: Decimal = units.ZERO

    @property
    def actual_issuance(self) -> Decimal:
        return self.user_total + self.treasury + self.founder + self.audit + self.surcharge

    def leaves(self) -> list[bytes]:
        return [
            canonical.canonical_json(
                entry.leaf_payload(
                    chain_id=self.chain_id,
                    day=self.day,
                    pool=self.pool,
                    manifest_version=self.manifest_version,
                )
            )
            for entry in self.entries
        ]

    def proof_for(self, index: int) -> list[bytes]:
        return merkle.audit_path(index, [merkle.leaf_hash(leaf) for leaf in self.leaves()])

    def verify_entry(self, index: int, path: Sequence[bytes] | None = None) -> bool:
        leaves = self.leaves()
        if not 0 <= index < len(leaves):
            return False
        proofs = list(path) if path is not None else self.proof_for(index)
        return merkle.verify_inclusion(
            leaves[index],
            index=index,
            size=len(leaves),
            path=proofs,
            expected_root=self.leaf_root,
        )

    def summary(self) -> dict:
        return {
            "day": self.day,
            "pool": self.pool,
            "manifest_version": self.manifest_version,
            "cap": units.format_amount(self.cap),
            "gross_budget": units.format_amount(self.gross_budget),
            "denominator": units.format_amount(self.denominator),
            "recipients": len(self.entries),
            "eligible_recipients": sum(1 for entry in self.entries if entry.eligible),
            "user_total": units.format_amount(self.user_total),
            "treasury": units.format_amount(self.treasury),
            "founder": units.format_amount(self.founder),
            "audit": units.format_amount(self.audit),
            "surcharge": units.format_amount(self.surcharge),
            "actual_issuance": units.format_amount(self.actual_issuance),
            "unissued": units.format_amount(self.unissued),
            "leaf_root": self.leaf_root.hex(),
            "digest": self.digest.hex(),
        }

    def to_dict(self) -> dict:
        """Full, reconstructable serialisation (amounts stay decimal strings).

        Audit exports must be byte-reproducible: no floats, no locale-dependent
        formatting, no clock reads.
        """
        return {
            "domain": "yuki-settlement-manifest/v1",
            "chain_id": self.chain_id,
            "day": self.day,
            "pool": self.pool,
            "manifest_version": self.manifest_version,
            "cap": units.format_amount(self.cap),
            "gross_budget": units.format_amount(self.gross_budget),
            "denominator": units.format_amount(self.denominator),
            "fee_rate": units.format_amount(self.fee_rate),
            "founder_rate": units.format_amount(self.founder_rate),
            "audit_rate": units.format_amount(self.audit_rate),
            "surcharge_rate": units.format_amount(self.surcharge_rate),
            "user_total": units.format_amount(self.user_total),
            "treasury": units.format_amount(self.treasury),
            "founder": units.format_amount(self.founder),
            "audit": units.format_amount(self.audit),
            "surcharge": units.format_amount(self.surcharge),
            "unissued": units.format_amount(self.unissued),
            "leaf_root": self.leaf_root.hex(),
            "digest": self.digest.hex(),
            "frozen_at_height": self.frozen_at_height,
            "entries": [
                {
                    **entry.leaf_payload(
                        chain_id=self.chain_id,
                        day=self.day,
                        pool=self.pool,
                        manifest_version=self.manifest_version,
                    ),
                    "weight": units.format_amount(entry.weight),
                }
                for entry in self.entries
            ],
        }


def _manifest_digest(manifest: SettlementManifest) -> bytes:
    payload = {
        "domain": "yuki-settlement-manifest/v1",
        "chain_id": manifest.chain_id,
        "day": manifest.day,
        "pool": manifest.pool,
        "manifest_version": manifest.manifest_version,
        "cap": units.format_amount(manifest.cap),
        "gross_budget": units.format_amount(manifest.gross_budget),
        "denominator": units.format_amount(manifest.denominator),
        "fee_rate": units.format_amount(manifest.fee_rate),
        "user_total": units.format_amount(manifest.user_total),
        "treasury": units.format_amount(manifest.treasury),
        "founder": units.format_amount(manifest.founder),
        "audit": units.format_amount(manifest.audit),
        "surcharge": units.format_amount(manifest.surcharge),
        "founder_rate": units.format_amount(manifest.founder_rate),
        "audit_rate": units.format_amount(manifest.audit_rate),
        "surcharge_rate": units.format_amount(manifest.surcharge_rate),
        "unissued": units.format_amount(manifest.unissued),
        "leaf_root": manifest.leaf_root.hex(),
        "entries": [
            entry.leaf_payload(
                chain_id=manifest.chain_id,
                day=manifest.day,
                pool=manifest.pool,
                manifest_version=manifest.manifest_version,
            )
            for entry in manifest.entries
        ],
    }
    return hashlib.sha256(
        canonical.tagged(canonical.DOMAIN_SETTLEMENT_MANIFEST, canonical.canonical_json(payload))
    ).digest()


def verify_manifest_digest(manifest: SettlementManifest) -> bool:
    """Recompute the digest from the manifest contents and compare."""
    return _manifest_digest(manifest) == manifest.digest


# ---------------------------------------------------------------------------
# engine
# ---------------------------------------------------------------------------


class SettlementEngine:
    def __init__(self, *, chain_id: int = CHAIN_ID, fee_rate: Decimal = PROTOCOL_FEE_RATE,
                 audit_rate: Decimal = AUDIT_FEE_RATE,
                 founder_rate: Decimal = units.ZERO,
                 surcharge_rate: Decimal = units.ZERO) -> None:
        self.chain_id = chain_id
        self.fee_rate = units.parse(fee_rate, field="fee_rate")
        self.audit_rate = units.parse(audit_rate, field="audit_rate")
        self.surcharge_rate = units.parse(surcharge_rate, field="surcharge_rate")
        self.founder_rate = units.parse(founder_rate, field="founder_rate")
        if not (units.ZERO <= self.founder_rate <= self.fee_rate):
            raise SettlementError("founder_rate must be in [0, fee_rate]")
        if not (units.ZERO <= self.fee_rate < Decimal("1")):
            raise SettlementError("fee_rate must be in [0, 1)")
        if not (units.ZERO <= self.audit_rate < Decimal("1")):
            raise SettlementError("audit_rate must be in [0, 1)")
        if not (units.ZERO <= self.surcharge_rate < Decimal("1")):
            raise SettlementError("surcharge_rate must be in [0, 1)")
        if self.fee_rate + self.audit_rate + self.surcharge_rate >= Decimal("1"):
            raise SettlementError("protocol, audit and surcharge rates must sum to less than 1")
        self._events: dict[str, ContributionEvent] = {}
        self._unit_owner: dict[str, str] = {}
        self._resolved_days: set[int] = set()
        self._manifests: dict[tuple[int, str], SettlementManifest] = {}
        self._correction_seq = 0

    # -- events ------------------------------------------------------------

    def add_event(self, event: ContributionEvent) -> None:
        if event.event_id in self._events:
            raise SettlementError(f"duplicate event_id: {event.event_id}")
        if event.work_unit_id in self._unit_owner:
            raise DuplicateWorkUnit(
                f"work unit {event.work_unit_id} already has a beneficiary "
                f"({self._unit_owner[event.work_unit_id]})"
            )
        if event.correction_of is not None and event.correction_of not in self._events:
            raise SettlementError(f"correction references unknown event: {event.correction_of}")
        self._events[event.event_id] = event
        self._unit_owner[event.work_unit_id] = event.event_id

    def correct(self, original_event_id: str, *, weight: Decimal, evidence_digest: bytes, accepted_height: int) -> ContributionEvent:
        """Append a correction that supersedes ``original_event_id``.

        Append-only: the original event stays in the log, but only the latest
        correction in a chain counts toward the denominator.  ``work_unit_id``
        is unchanged, so a correction cannot be used to claim the same work
        twice under a new unit.
        """
        if original_event_id not in self._events:
            raise SettlementError(f"unknown event to correct: {original_event_id}")
        latest = self._latest_in_chain(original_event_id)
        self._correction_seq += 1
        corrected = ContributionEvent(
            event_id=f"{latest.event_id}/c{self._correction_seq}",
            work_unit_id=latest.work_unit_id,
            account=latest.account,
            pool=latest.pool,
            weight=weight,
            evidence_digest=evidence_digest,
            settlement_day=latest.settlement_day,
            accepted_height=accepted_height,
            correction_of=latest.event_id,
        )
        self._events[corrected.event_id] = corrected
        self._unit_owner[corrected.work_unit_id] = corrected.event_id
        return corrected

    def _latest_in_chain(self, event_id: str) -> ContributionEvent:
        current = self._events[event_id]
        while True:
            child = next(
                (e for e in self._events.values() if e.correction_of == current.event_id),
                None,
            )
            if child is None:
                return current
            current = child

    def events(self) -> tuple[ContributionEvent, ...]:
        return tuple(self._events.values())

    def events_for(self, day: int, pool: str) -> list[ContributionEvent]:
        latest_ids = {
            self._unit_owner[event.work_unit_id] for event in self._events.values()
        }
        return sorted(
            (
                event
                for event_id, event in self._events.items()
                if event_id in latest_ids and event.settlement_day == day and event.pool == pool
            ),
            key=lambda e: (e.account, e.work_unit_id),
        )

    # -- disputes ----------------------------------------------------------

    def resolve_disputes(self, day: int) -> None:
        self._resolved_days.add(day)

    def disputes_resolved(self, day: int) -> bool:
        return day in self._resolved_days

    # -- freezing ----------------------------------------------------------

    def freeze(
        self,
        *,
        day: int,
        pool: str,
        shares: PoolShares,
        current_day: int,
        height: int,
        eligible: Iterable[bytes],
        manifest_version: int = 1,
        cap_override: Decimal | None = None,
        surcharge_accounts: Iterable[bytes] = (),
        surcharge_work_units: Iterable[str] = (),
    ) -> SettlementManifest:
        """Freeze one (day, pool) batch.  Raises rather than silently adjusting."""
        if pool not in VALID_POOLS:
            raise SettlementError(f"unknown pool: {pool!r}")
        if day < 0:
            raise SettlementError("day must not be negative")
        if (day, pool) in self._manifests:
            raise ManifestExists(f"manifest already frozen for day {day} pool {pool}")
        if manifest_version < 1:
            raise SettlementError("manifest_version starts at 1")
        # The settlement day ends at day+1; freeze only after the full window.
        earliest = day + 1 + APPEAL_WINDOW_DAYS
        if current_day < earliest:
            raise FreezeNotAllowed(
                f"day {day} cannot be frozen before day {earliest} (current day {current_day})"
            )
        if not self.disputes_resolved(day):
            raise FreezeNotAllowed(f"day {day} still has unresolved disputes")

        # A settlement window may be a day or a smaller block.  The window cap
        # may never exceed the day cap, and several windows of the same day must
        # not add up to more than it either: the caller passes a DayBudget, which
        # refuses the allocation when the remaining allowance is exhausted.
        day_cap = issuance.cap_for_day(day)
        if cap_override is None:
            cap = day_cap
        else:
            raw_cap = units.as_decimal(cap_override)
            if not raw_cap.is_finite() or raw_cap < units.ZERO:
                raise SettlementError("cap_override must be finite and non-negative")
            cap = units.floor8(raw_cap)
            if cap > day_cap:
                raise SettlementError(
                    f"window cap {units.format_amount(cap)} exceeds the day cap "
                    f"{units.format_amount(day_cap)}"
                )
        gross = shares.gross_budget(cap, pool)
        events = self.events_for(day, pool)
        eligible_set = {bytes(address) for address in eligible}

        denominator = units.ZERO
        for event in events:
            denominator += event.weight
        denominator = units.parse(denominator, field="denominator")

        entries: list[SettlementEntry] = []
        user_total = units.ZERO
        surcharge_total = units.ZERO
        surcharge_set = {bytes(address) for address in surcharge_accounts}
        surcharge_units = {str(unit) for unit in surcharge_work_units}
        if denominator > units.ZERO:
            with localcontext() as ctx:
                ctx.prec = units.PRECISION
                for event in events:
                    is_eligible = event.account in eligible_set and event.weight > units.ZERO
                    allocation = units.ZERO
                    if is_eligible:
                        share = gross * event.weight / denominator
                        surcharge = units.ZERO
                        if (event.account in surcharge_set
                                or event.work_unit_id in surcharge_units):
                            surcharge = units.floor8(share * self.surcharge_rate)
                            surcharge_total += surcharge
                        rate = self.fee_rate + self.audit_rate
                        allocation = units.floor8(share * (Decimal("1") - rate) - surcharge)
                        if allocation < units.ZERO:
                            allocation = units.ZERO
                    claim_id = self._claim_id(day, pool, manifest_version, event)
                    entries.append(
                        SettlementEntry(
                            account=event.account,
                            work_unit_id=event.work_unit_id,
                            weight=event.weight,
                            eligible=is_eligible,
                            allocation=allocation,
                            claim_id=claim_id,
                            evidence_digest=event.evidence_digest,
                        )
                    )
                    user_total += allocation
            user_total = units.floor8(user_total)
            surcharge_total = units.floor8(surcharge_total)

        work_total = user_total + surcharge_total
        base_share = Decimal("1") - self.fee_rate - self.audit_rate
        # founder_rate is 0 when no founder account is configured (NativeNode
        # passes FOUNDER_FEE_RATE=0.001 only when self.founder_account is not
        # None).  The protocol fee is 1% total: 0.1% founder + 0.9% treasury
        # when a founder account is registered, or 0% + 1% otherwise.
        # SettlementEngine.founder_rate defaults to zero so standalone callers
        # without a founder account never accidentally generate founder payouts.
        treasury_rate = self.fee_rate - self.founder_rate
        if work_total > units.ZERO:
            treasury = units.floor8(work_total * treasury_rate / base_share)
            founder = units.floor8(work_total * self.founder_rate / base_share)
            audit = units.floor8(work_total * self.audit_rate / base_share)
        else:
            treasury = units.ZERO
            founder = units.ZERO
            audit = units.ZERO
        unissued = gross - (user_total + treasury + founder + audit + surcharge_total)
        if unissued < units.ZERO:
            raise SettlementError(
                "internal accounting error: issuance exceeds the pool budget "
                f"({units.format_amount(unissued)})"
            )

        leaf_data = [
            canonical.canonical_json(
                entry.leaf_payload(
                    chain_id=self.chain_id,
                    day=day,
                    pool=pool,
                    manifest_version=manifest_version,
                )
            )
            for entry in entries
        ]
        if leaf_data:
            leaf_root = merkle.root_of_data(leaf_data)
        else:
            # Empty pool: no leaves.  Use the canonical empty root so the field
            # is still a fixed 32 bytes.  No leaf can ever prove inclusion in it.
            leaf_root = merkle.leaf_hash(b"")

        draft = SettlementManifest(
            day=day,
            pool=pool,
            manifest_version=manifest_version,
            cap=cap,
            gross_budget=gross,
            denominator=denominator,
            entries=tuple(entries),
            user_total=user_total,
            treasury=treasury,
            founder=founder,
            unissued=unissued,
            fee_rate=self.fee_rate,
            audit=audit,
            surcharge=surcharge_total,
            audit_rate=self.audit_rate,
            founder_rate=self.founder_rate,
            surcharge_rate=self.surcharge_rate,
            leaf_root=leaf_root,
            digest=b"\x00" * 32,
            frozen_at_height=height,
            chain_id=self.chain_id,
        )
        manifest = SettlementManifest(
            **{**draft.__dict__, "digest": _manifest_digest(draft)}
        )
        self._manifests[(day, pool)] = manifest
        return manifest

    def _claim_id(self, day: int, pool: str, version: int, event: ContributionEvent) -> str:
        payload = (
            canonical.u32(day)
            + canonical.blob(pool.encode())
            + canonical.u32(version)
            + event.account
            + canonical.blob(event.work_unit_id.encode())
        )
        digest = hashlib.sha256(
            canonical.tagged(canonical.DOMAIN_SETTLEMENT_LEAF, payload)
        ).digest()
        return digest.hex()

    # -- lookups -----------------------------------------------------------

    def manifest(self, day: int, pool: str) -> SettlementManifest:
        try:
            return self._manifests[(day, pool)]
        except KeyError:
            raise UnknownManifest(f"no frozen manifest for day {day} pool {pool}") from None

    def manifests(self) -> tuple[SettlementManifest, ...]:
        return tuple(self._manifests.values())


# ---------------------------------------------------------------------------
# execution ledger
# ---------------------------------------------------------------------------


@dataclass
class ExecutionInstruction:
    key: str
    day: int
    pool: str
    account: bytes
    manifest_version: int
    amount: Decimal
    status: str = STATUS_PENDING
    tx_hash: str | None = None
    attempts: int = 0
    last_error: str | None = None

    @property
    def idempotency_key(self) -> str:
        return self.key


@dataclass
class SupplyState:
    genesis: Decimal = units.ZERO
    contribution_user: Decimal = units.ZERO
    contribution_treasury: Decimal = units.ZERO
    contribution_founder: Decimal = units.ZERO
    burned: Decimal = units.ZERO
    pending: Decimal = units.ZERO

    @property
    def confirmed_issuance(self) -> Decimal:
        return (self.contribution_user + self.contribution_treasury
                + self.contribution_founder)

    @property
    def total_supply(self) -> Decimal:
        return self.genesis + self.confirmed_issuance - self.burned


class ExecutionLedger:
    """Idempotent executor for frozen manifests (Section 16.4(5)-(7)).

    ``execute`` never mints twice for the same instruction key.  A reverted
    instruction may be retried, and that retry still shares the key — the
    *frozen* allocation is what gets retried, not a recomputed one.
    """

    def __init__(
        self,
        registry: AccountRegistry,
        *,
        chain_id: int = CHAIN_ID,
        treasury_account: bytes | None = None,
        founder_account: bytes | None = None,
    ) -> None:
        self.registry = registry
        self.chain_id = chain_id
        self.treasury_account = (
            bytes(treasury_account) if treasury_account is not None else None
        )
        self.founder_account = (
            bytes(founder_account) if founder_account is not None else None
        )
        if self.treasury_account is not None:
            canonical.fixed(self.treasury_account, 32, field="treasury account")
        if self.founder_account is not None:
            canonical.fixed(self.founder_account, 32, field="founder account")
        self._instructions: dict[str, ExecutionInstruction] = {}
        self._tx_index: dict[str, str] = {}
        self.supply = SupplyState()

    def set_genesis(self, amount: Decimal) -> None:
        self.supply.genesis = units.parse(amount, field="genesis")

    def instructions(self) -> tuple[ExecutionInstruction, ...]:
        return tuple(self._instructions.values())

    def get(self, key: str) -> ExecutionInstruction | None:
        return self._instructions.get(key)

    def lookup_by_tx(self, tx_hash: str) -> ExecutionInstruction | None:
        key = self._tx_index.get(tx_hash)
        return self._instructions.get(key) if key else None

    @staticmethod
    def instruction_key(day: int, pool: str, account: bytes, manifest_version: int) -> str:
        return f"{day}:{pool}:{account.hex()}:v{manifest_version}"

    def execute(self, manifest: SettlementManifest) -> list[ExecutionInstruction]:
        if manifest.chain_id != self.chain_id:
            raise ExecutionError("manifest chain id mismatch")
        produced: list[ExecutionInstruction] = []
        # One instruction per (day, pool, account, version): several work units of the
        # same account must be paid together, otherwise the idempotency key
        # silently collapses them and the account is underpaid.
        totals: dict[str, Decimal] = {}
        for entry in manifest.entries:
            if entry.allocation == units.ZERO:
                continue
            entry_key = self.instruction_key(
                manifest.day, manifest.pool, entry.account, manifest.manifest_version
            )
            totals[entry_key] = totals.get(entry_key, units.ZERO) + entry.allocation
        for key, total in totals.items():
            account = bytes.fromhex(key.split(":")[2])
            entry = type("Entry", (), {"account": account, "allocation": total})()
            existing = self._instructions.get(key)
            if existing is not None:
                if existing.amount != entry.allocation:
                    raise ExecutionError(
                        f"instruction {key} already exists with a different amount; "
                        "a frozen manifest must not be redefined"
                    )
                produced.append(existing)
                continue
            instruction = ExecutionInstruction(
                key=key,
                day=manifest.day,
                pool=manifest.pool,
                account=entry.account,
                manifest_version=manifest.manifest_version,
                amount=entry.allocation,
            )
            self._instructions[key] = instruction
            self._pay(instruction)
            produced.append(instruction)
        # Treasury issuance is 1% of user rewards for the pool.  It must go to a
        # real account: "treasury" is an accounting role, not a magic balance.
        if manifest.treasury > units.ZERO:
            if self.treasury_account is None:
                raise ExecutionError(
                    "manifest carries treasury issuance but no treasury account is configured"
                )
            key = self.instruction_key(
                manifest.day,
                f"treasury:{manifest.pool}",
                self.treasury_account,
                manifest.manifest_version,
            )
            existing = self._instructions.get(key)
            if existing is not None:
                if existing.amount != manifest.treasury:
                    raise ExecutionError(
                        f"treasury instruction {key} already exists with a different amount"
                    )
                produced.append(existing)
            else:
                instruction = ExecutionInstruction(
                    key=key,
                    day=manifest.day,
                    pool=f"treasury:{manifest.pool}",
                    account=self.treasury_account,
                    manifest_version=manifest.manifest_version,
                    amount=manifest.treasury,
                )
                self._instructions[key] = instruction
                self._pay(instruction)
                produced.append(instruction)
        if manifest.founder > units.ZERO:
            if self.founder_account is None:
                raise ExecutionError(
                    "manifest carries founder issuance but no founder account is configured"
                )
            key = self.instruction_key(
                manifest.day,
                f"founder:{manifest.pool}",
                self.founder_account,
                manifest.manifest_version,
            )
            existing = self._instructions.get(key)
            if existing is not None:
                if existing.amount != manifest.founder:
                    raise ExecutionError(
                        f"founder instruction {key} already exists with a different amount"
                    )
                produced.append(existing)
            else:
                instruction = ExecutionInstruction(
                    key=key,
                    day=manifest.day,
                    pool=f"founder:{manifest.pool}",
                    account=self.founder_account,
                    manifest_version=manifest.manifest_version,
                    amount=manifest.founder,
                )
                self._instructions[key] = instruction
                self._pay(instruction)
                produced.append(instruction)
        return produced

    def _pay(self, instruction: ExecutionInstruction) -> None:
        instruction.attempts += 1
        try:
            self.registry.mint(instruction.account, instruction.amount, reason="settlement")
        except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
            instruction.last_error = str(exc)
            instruction.status = STATUS_REVERTED
            raise ExecutionError(f"minting failed for {instruction.key}: {exc}") from exc
        instruction.status = STATUS_PENDING
        self.supply.pending += instruction.amount

    def confirm(self, tx_hash: str) -> None:
        key = self._tx_index.get(tx_hash)
        if key is None:
            raise ExecutionError(f"unknown transaction {tx_hash}")
        instruction = self._instructions[key]
        if instruction.status == STATUS_CONFIRMED:
            return  # idempotent
        if instruction.status != STATUS_PENDING:
            raise ExecutionError(f"cannot confirm instruction in state {instruction.status}")
        instruction.status = STATUS_CONFIRMED
        self.supply.pending -= instruction.amount
        if instruction.pool.startswith("treasury:"):
            self.supply.contribution_treasury += instruction.amount
        elif instruction.pool.startswith("founder:"):
            self.supply.contribution_founder += instruction.amount
        else:
            self.supply.contribution_user += instruction.amount

    def revert(self, tx_hash: str) -> None:
        """Drop an unconfirmed instruction back to reverted (reorg path)."""
        key = self._tx_index.get(tx_hash)
        if key is None:
            raise ExecutionError(f"unknown transaction {tx_hash}")
        instruction = self._instructions[key]
        if instruction.status == STATUS_REVERTED:
            return
        if instruction.status not in (STATUS_PENDING, STATUS_CONFIRMED):
            raise ExecutionError(f"cannot revert instruction in state {instruction.status}")
        self.registry.burn(instruction.account, instruction.amount)
        if instruction.status == STATUS_PENDING:
            self.supply.pending -= instruction.amount
        else:
            if instruction.pool.startswith("treasury:"):
                self.supply.contribution_treasury -= instruction.amount
            elif instruction.pool.startswith("founder:"):
                self.supply.contribution_founder -= instruction.amount
            else:
                self.supply.contribution_user -= instruction.amount
        instruction.status = STATUS_REVERTED

    def retry(self, key: str) -> ExecutionInstruction:
        """Re-pay a reverted instruction — same key, same frozen amount.

        This is the reorg/timeout recovery path from Section 16.4(5): the
        original instruction is retried idempotently, never recomputed and
        never duplicated.
        """
        instruction = self._instructions.get(key)
        if instruction is None:
            raise ExecutionError(f"unknown instruction {key}")
        if instruction.status == STATUS_PENDING:
            return instruction
        if instruction.status != STATUS_REVERTED:
            raise ExecutionError(
                f"instruction {key} is {instruction.status}; only reverted instructions retry"
            )
        instruction.tx_hash = None
        self._pay(instruction)
        return instruction

    def bind_transaction(self, key: str, tx_hash: str) -> None:
        instruction = self._instructions.get(key)
        if instruction is None:
            raise ExecutionError(f"unknown instruction {key}")
        if instruction.tx_hash is not None and instruction.tx_hash != tx_hash:
            raise ExecutionError(f"instruction {key} already bound to {instruction.tx_hash}")
        instruction.tx_hash = tx_hash
        self._tx_index[tx_hash] = key

    def reconcile(self) -> dict:
        """Contribution issuance = user + treasury + founder; supply tallies."""
        confirmed_user = units.ZERO
        confirmed_treasury = units.ZERO
        confirmed_founder = units.ZERO
        pending = units.ZERO
        reverted = units.ZERO
        for instruction in self._instructions.values():
            if instruction.status == STATUS_CONFIRMED:
                if instruction.pool.startswith("treasury:"):
                    confirmed_treasury += instruction.amount
                elif instruction.pool.startswith("founder:"):
                    confirmed_founder += instruction.amount
                else:
                    confirmed_user += instruction.amount
            elif instruction.status == STATUS_PENDING:
                pending += instruction.amount
            elif instruction.status == STATUS_REVERTED:
                reverted += instruction.amount
        total = confirmed_user + confirmed_treasury + confirmed_founder
        return {
            "confirmed_user": units.format_amount(confirmed_user),
            "confirmed_treasury": units.format_amount(confirmed_treasury),
            "confirmed_founder": units.format_amount(confirmed_founder),
            "confirmed_issuance": units.format_amount(total),
            "pending": units.format_amount(pending),
            "reverted": units.format_amount(reverted),
            "genesis": units.format_amount(self.supply.genesis),
            "burned": units.format_amount(self.supply.burned),
            "total_supply": units.format_amount(self.supply.total_supply),
            "registry_minted": units.format_amount(self.registry.minted),
        }


class DayBudget:
    """Tracks how much of one settlement day's cap has been spent by windows."""

    def __init__(self, day: int, cap: Decimal | None = None) -> None:
        self.day = day
        self.cap = units.floor8(issuance.cap_for_day(day)) if cap is None else units.floor8(cap)
        self.spent = units.ZERO
        self.windows: list[Decimal] = []

    @property
    def remaining(self) -> Decimal:
        return self.cap - self.spent

    def take(self, requested: Decimal) -> Decimal:
        amount = units.floor8(requested)
        if amount <= units.ZERO:
            raise SettlementError("window budget must be positive")
        if amount > self.remaining:
            raise SettlementError(
                f"day {self.day} has {units.format_amount(self.remaining)} left, "
                f"window asked for {units.format_amount(amount)}"
            )
        self.spent += amount
        self.windows.append(amount)
        return amount
