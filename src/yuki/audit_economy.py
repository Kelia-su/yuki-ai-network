"""Audit units, junior/senior pairing and payment splitting (spec v1).

This module is the pure part of the audit economy.  The database side lives in
``node_store`` (audit_pool, audit_rewards) and ``native_node.issue_audit_task``; keeping
the formulas here makes them testable without a node.

Spec v1 fixes:

* one compute unit (CU) is one reference GPU-second of canonical training;
* audit CPU seconds are divided by 63 to express them in CU;
* a new auditor's share starts at 0.2 and rises with accuracy and experience to 0.8;
* pairing is deterministic from a future seed and never pairs the same worker.
"""
from __future__ import annotations

import hashlib
from decimal import Decimal

from . import units

SPEC_VERSION = 1
AUDIT_DIVISOR = Decimal("63")
#: Nominal YUKI per CU.  The coordinator may override this when it funds a window.
AUDIT_CU_RATE = Decimal("0.01")
JUNIOR_MIN = Decimal("0.2")
JUNIOR_MAX = Decimal("0.8")
RAMP_AUDITS = 50
ACCURACY_WINDOW = 50


class AuditError(ValueError):
    pass


def audit_cu(cpu_seconds, *, divisor: Decimal = AUDIT_DIVISOR) -> Decimal:
    """Convert measured CPU audit seconds into compute units."""
    seconds = units.as_decimal(cpu_seconds)
    if seconds < units.ZERO:
        raise AuditError("cpu_seconds must not be negative")
    if divisor <= units.ZERO:
        raise AuditError("divisor must be positive")
    return units.floor_amount(seconds / divisor)


def junior_share(accuracy, audits) -> Decimal:
    """alpha = clamp(0.2 + 0.6 * accuracy * min(1, audits/50), 0.2, 0.8)."""
    accuracy = units.as_decimal(accuracy)
    if not (units.ZERO <= accuracy <= Decimal("1")):
        raise AuditError("accuracy must be in [0, 1]")
    count = int(audits)
    if count < 0:
        raise AuditError("audits must not be negative")
    experience = min(Decimal("1"), Decimal(count) / Decimal(RAMP_AUDITS))
    value = JUNIOR_MIN + Decimal("0.6") * accuracy * experience
    return max(JUNIOR_MIN, min(JUNIOR_MAX, units.floor_amount(value)))


def split_audit_payment(price, accuracy, audits) -> tuple[Decimal, Decimal]:
    """Return (junior, senior) shares of one audit task price."""
    value = units.floor_amount(units.parse(price, field="audit price"))
    if value <= units.ZERO:
        raise AuditError("audit price must be positive")
    share = junior_share(accuracy, audits)
    junior = units.floor_amount(value * share)
    senior = value - junior
    return junior, senior


def assign_pair(work_key: str, juniors, seniors, seed: bytes = b"",
                exclude=()) -> tuple[str, str]:
    """Pick one junior and one senior deterministically.

    Only the selected junior is removed from the senior pool.  Filtering every
    junior out of the senior list was wrong when the two pools share members: it
    could report "no senior auditors" even though a valid senior existed.  The
    worker that submitted the work can be excluded explicitly.
    """
    blocked = {str(worker) for worker in exclude}
    junior_pool = sorted({str(worker) for worker in juniors} - blocked)
    if not junior_pool:
        raise AuditError("no junior auditors available")

    def pick(pool):
        return min(pool, key=lambda worker: hashlib.sha256(
            b"|".join((seed, work_key.encode(), worker.encode()))).digest())

    junior = pick(junior_pool)
    senior_pool = sorted({str(worker) for worker in seniors} - {junior} - blocked)
    if not senior_pool:
        raise AuditError("no senior auditors available")
    return junior, pick(senior_pool)
