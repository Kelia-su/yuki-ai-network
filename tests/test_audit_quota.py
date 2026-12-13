"""Duty-audit quota unit tests (pure SQLite policy module)."""

from __future__ import annotations

import sqlite3

import pytest

from yuki import audit_quota as q


ACCOUNT = bytes(range(32))
OTHER = bytes(range(32, 64))


def _conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    q.ensure_table(conn)
    return conn


def test_ratio_and_grace_parsing():
    assert q.parse_ratio({}) == 0.0
    assert q.parse_ratio({"YUKI_AUDIT_QUOTA_RATIO": "0.5"}) == 0.5
    assert q.parse_ratio({"YUKI_AUDIT_QUOTA_RATIO": "1"}) == 1.0
    for bad in ("-1", "2", "abc", "nan"):
        with pytest.raises(q.AuditQuotaError):
            q.parse_ratio({"YUKI_AUDIT_QUOTA_RATIO": bad})
    assert q.parse_grace({}) == 2
    assert q.parse_grace({"YUKI_AUDIT_QUOTA_GRACE": "10"}) == 10
    with pytest.raises(q.AuditQuotaError):
        q.parse_grace({"YUKI_AUDIT_QUOTA_GRACE": "-1"})


def test_ratio_zero_disables_enforcement():
    conn = _conn()
    for _ in range(50):
        q.record_train(conn, ACCOUNT)
    q.require_quota(conn, ACCOUNT, ratio=0.0, grace=0)  # never raises


def test_grace_allows_first_submissions():
    conn = _conn()
    for _ in range(3):  # grace=2 covers the first two billable trains
        q.record_train(conn, ACCOUNT)
    snap = q.status(conn, ACCOUNT, ratio=0.5, grace=2)
    assert snap["train_count"] == 3
    assert snap["required_audits"] == 1  # ceil((3-2) * 0.5)
    assert snap["compliant"] is False
    with pytest.raises(q.AuditQuotaError):
        q.require_quota(conn, ACCOUNT, ratio=0.5, grace=2)
    # Completing one credited audit restores compliance.
    q.record_audit(conn, ACCOUNT)
    snap = q.status(conn, ACCOUNT, ratio=0.5, grace=2)
    assert snap["required_audits"] == 1
    assert snap["compliant"] is True
    q.require_quota(conn, ACCOUNT, ratio=0.5, grace=2)  # no raise


def test_required_grows_with_train_count():
    conn = _conn()
    for _ in range(12):
        q.record_train(conn, ACCOUNT)
    snap = q.status(conn, ACCOUNT, ratio=0.5, grace=2)
    assert snap["required_audits"] == 5  # ceil((12-2) * 0.5)
    for _ in range(5):
        q.record_audit(conn, ACCOUNT)
    q.require_quota(conn, ACCOUNT, ratio=0.5, grace=2)
    q.record_train(conn, ACCOUNT)
    with pytest.raises(q.AuditQuotaError):
        q.require_quota(conn, ACCOUNT, ratio=0.5, grace=2)


def test_accounts_are_tracked_separately():
    conn = _conn()
    for _ in range(4):
        q.record_train(conn, ACCOUNT)
    snap_other = q.status(conn, OTHER, ratio=0.5, grace=0)
    assert snap_other["train_count"] == 0
    assert snap_other["compliant"] is True
    q.require_quota(conn, OTHER, ratio=0.5, grace=0)


def test_ceil_rounds_up_odd_counts():
    conn = _conn()
    for _ in range(5):  # billable 5, ratio 0.3 -> ceil(1.5) = 2
        q.record_train(conn, ACCOUNT)
    snap = q.status(conn, ACCOUNT, ratio=0.3, grace=0)
    assert snap["required_audits"] == 2
