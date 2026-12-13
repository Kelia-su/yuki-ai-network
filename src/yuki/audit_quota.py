"""Duty-audit quota: a worker must audit others to keep submitting training.

Policy module, deliberately separate from the replay verifier in
:mod:`yuki.text_work`.  The quota ledger only *counts*; it never judges a
result.  Judgement stays with the replay path (coordinator audit, CPU referee,
challenge).  The quota decides one thing: may this account submit *new*
training work right now?

Semantics:

* ``train_count`` counts accepted training submissions (audited or
  pending_review — both represent real accepted work).
* ``audit_count`` counts peer-audit verdicts the coordinator credited to the
  account.  A credit requires the verdict to match the stored audit outcome
  for that work and the auditor to be a different account than the worker
  that produced the work (no self-audit credit).
* ``grace`` exempts the first submissions of a fresh account so a new worker
  can enter the pool at all: required = ceil(max(0, train - grace) * ratio).
* ratio 0 disables enforcement entirely (default).

Honest limits:

* Counting an audit credit is *not* proof the auditor replayed anything by
  itself.  The verdict endpoint binds the credit to the stored audit outcome
  and to the auditor's account signature, and the coordinator's own replay
  remains the settleability gate.  A production hardening should bind the
  credit to a replay artifact the worker cannot echo without running the
  replay (for same-backend auditors: the auditor checkpoint digest), and add
  a slash for verdicts later contradicted by a challenge.
"""

from __future__ import annotations

import math
import os
import sqlite3
from typing import Any, Mapping


class AuditQuotaError(ValueError):
    """Quota not met: the account must complete peer audits first."""


def parse_ratio(environ: Mapping[str, str] | None = None) -> float:
    """Read YUKI_AUDIT_QUOTA_RATIO from the environment; 0 disables quota."""
    env = os.environ if environ is None else environ
    raw = env.get("YUKI_AUDIT_QUOTA_RATIO", "0") or "0"
    try:
        ratio = float(raw)
    except (TypeError, ValueError) as exc:
        raise AuditQuotaError("YUKI_AUDIT_QUOTA_RATIO must be a float in [0, 1]") from exc
    if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
        raise AuditQuotaError("YUKI_AUDIT_QUOTA_RATIO must be a float in [0, 1]")
    return ratio


def parse_grace(environ: Mapping[str, str] | None = None) -> int:
    """Read YUKI_AUDIT_QUOTA_GRACE (default 2); nonnegative integer."""
    env = os.environ if environ is None else environ
    raw = env.get("YUKI_AUDIT_QUOTA_GRACE", "2") or "2"
    try:
        grace = int(raw)
    except (TypeError, ValueError) as exc:
        raise AuditQuotaError("YUKI_AUDIT_QUOTA_GRACE must be a nonnegative integer") from exc
    if grace < 0:
        raise AuditQuotaError("YUKI_AUDIT_QUOTA_GRACE must be a nonnegative integer")
    return grace


def ensure_table(conn: sqlite3.Connection) -> None:
    conn.execute("""CREATE TABLE IF NOT EXISTS audit_quota(
        account BLOB PRIMARY KEY,
        train_count INTEGER NOT NULL DEFAULT 0,
        audit_count INTEGER NOT NULL DEFAULT 0)""")


def status(conn: sqlite3.Connection, account: bytes, *,
           ratio: float, grace: int) -> dict[str, Any]:
    """Read-only quota snapshot for one account."""
    row = conn.execute(
        "SELECT train_count, audit_count FROM audit_quota WHERE account=?",
        (bytes(account),)).fetchone()
    train = 0 if row is None else int(row["train_count"])
    audits = 0 if row is None else int(row["audit_count"])
    billable = max(0, train - grace)
    required = math.ceil(billable * ratio) if ratio > 0 else 0
    return {
        "train_count": train,
        "audit_count": audits,
        "required_audits": required,
        "grace": grace,
        "ratio": ratio,
        "compliant": audits >= required,
    }


def require_quota(conn: sqlite3.Connection, account: bytes, *,
                  ratio: float, grace: int) -> None:
    """Raise AuditQuotaError when the account may not submit new training."""
    if ratio <= 0:
        return
    snap = status(conn, account, ratio=ratio, grace=grace)
    if not snap["compliant"]:
        raise AuditQuotaError(
            "audit quota not met: "
            f"{snap['audit_count']}/{snap['required_audits']} peer audits done "
            f"({snap['train_count']} training submissions, ratio {ratio}, "
            f"grace {grace}); complete peer audits before submitting new work")


def record_train(conn: sqlite3.Connection, account: bytes) -> None:
    """Count one accepted training submission for the account."""
    conn.execute(
        "INSERT INTO audit_quota(account, train_count, audit_count) VALUES(?, 1, 0) "
        "ON CONFLICT(account) DO UPDATE SET train_count = train_count + 1",
        (bytes(account),))


def record_audit(conn: sqlite3.Connection, account: bytes) -> None:
    """Count one credited peer-audit verdict for the account."""
    conn.execute(
        "INSERT INTO audit_quota(account, train_count, audit_count) VALUES(?, 0, 1) "
        "ON CONFLICT(account) DO UPDATE SET audit_count = audit_count + 1",
        (bytes(account),))
