"""Deterministic commitment over the native node's consensus state tables.

This is the bridge between the prototype's ``ledger_root`` concept and the real
SQLite testnode. It deliberately does not change the v2 native block format yet:
``NativeNode.state_commitment()`` exposes the root, and a future block-version
bump can put it into the header.

Excluded tables are append-only transport/history logs (``meta``, ``blocks``,
``transactions``), not current consensus state.
"""
from __future__ import annotations

import hashlib
import sqlite3
from . import canonical, merkle

DOMAIN_TABLE = b"YUKI/native/state-table/v1"
DOMAIN_STATE = b"YUKI/native/state-root/v1"
DOMAIN_EMPTY = b"YUKI/native/state-empty/v1"

# Order is part of the commitment format.
STATE_TABLES: tuple[str, ...] = (
    "node_state",
    "tasks",
    "works",
    "settlement_windows",
    "rewards",
    "frozen_days",
    "sealed_windows",
    "work_shares",
    "bonds",
    "treasury_payouts",
    "audit_pool",
    "devices",
    "bans",
    "text_commitments",
    "audit_usage",
    "audit_rewards",
    "audit_payouts",
    "disputes",
    "faucet_mints",
    "challenges",
)


class NativeStateError(ValueError):
    pass


def _canonical_value(value):
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"type": "bytes", "value": bytes(value).hex()}
    if isinstance(value, float):
        # SQLite REAL values (for example audit_usage.seconds) are not allowed
        # directly in canonical JSON; tag and decimalize them explicitly.
        return {"type": "real", "value": canonical.decimal_text(value)}
    if isinstance(value, (str, int)) or value is None:
        return value
    raise NativeStateError(f"unsupported SQLite value type: {type(value).__name__}")


def _table_rows(conn: sqlite3.Connection, table: str) -> list[dict]:
    try:
        rows = conn.execute(f"SELECT * FROM {table}").fetchall()
    except sqlite3.Error as exc:
        raise NativeStateError(f"cannot read state table {table}: {exc}") from exc
    items = []
    for row in rows:
        data = {str(key): _canonical_value(row[key]) for key in row.keys()}
        items.append(data)
    items.sort(key=canonical.canonical_json)
    return items


def table_root(conn: sqlite3.Connection, table: str) -> bytes:
    if table not in STATE_TABLES:
        raise NativeStateError(f"unknown state table: {table}")
    rows = _table_rows(conn, table)
    if not rows:
        items = [canonical.tagged(DOMAIN_TABLE, table.encode("utf-8") + b"|empty")]
    else:
        items = [canonical.canonical_json(row) for row in rows]
    return merkle.root_of_data(items)


def ledger_root(conn: sqlite3.Connection) -> bytes:
    table_roots = []
    for table in STATE_TABLES:
        table_roots.append(canonical.tagged(
            DOMAIN_TABLE, table.encode("utf-8") + b"|" + table_root(conn, table)))
    return hashlib.sha256(canonical.tagged(
        DOMAIN_STATE, b"".join(table_roots))).digest()


def ledger_root_hex(conn: sqlite3.Connection) -> str:
    return ledger_root(conn).hex()


def snapshot(conn: sqlite3.Connection) -> dict:
    """Return the canonical table contents used by the commitment."""
    return {table: _table_rows(conn, table) for table in STATE_TABLES}
