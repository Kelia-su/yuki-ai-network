"""Tests for the deterministic native state commitment."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from yuki.crypto.hybrid import HybridKeyPair
from yuki.native_node import NativeNode
from yuki.native_state import (
    AUTOINCREMENT_ID_TABLES, STATE_TABLES, NativeStateError,
    ledger_root_hex, snapshot, table_root)


def make_node(tmp_path: Path) -> NativeNode:
    return NativeNode(
        tmp_path / "native.db",
        network="yuki-testnet",
        producer_key=HybridKeyPair.generate(),
        clock_day=0,
    )


def test_native_state_commitment_is_stable_and_changes_with_state(tmp_path):
    node = make_node(tmp_path)
    try:
        first = node.state_commitment()
        assert len(first) == 64
        assert first == node.state_commitment()
        assert node.status()["state_commitment"] == first
        with node.store.transaction() as conn:
            row = conn.execute(
                "SELECT current_day FROM node_state WHERE id = 1").fetchone()
            assert row is not None
            conn.execute(
                "UPDATE node_state SET current_day = ? WHERE id = 1",
                (int(row["current_day"]) + 1,))
        second = node.state_commitment()
        assert second != first
        assert node.reconcile()["state_commitment"] == second
    finally:
        node.store.close()


def test_autoincrement_ids_do_not_change_table_root():
    def database(offset: int):
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.execute(
            "CREATE TABLE rewards(id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "work_id TEXT, amount TEXT)")
        for i in range(offset):
            conn.execute("INSERT INTO rewards(work_id, amount) VALUES(?, ?)",
                         (f"old-{i}", "0"))
        conn.execute("DELETE FROM rewards")
        conn.execute("INSERT INTO rewards(work_id, amount) VALUES('w1', '10')")
        conn.execute("INSERT INTO rewards(work_id, amount) VALUES('w2', '20')")
        return conn
    one = database(0)
    two = database(7)
    try:
        assert one.execute("SELECT id FROM rewards").fetchall()[0]["id"] == 1
        assert two.execute("SELECT id FROM rewards").fetchall()[0]["id"] == 8
        assert table_root(one, "rewards") == table_root(two, "rewards")
    finally:
        one.close()
        two.close()
    assert "rewards" in AUTOINCREMENT_ID_TABLES


def test_audit_usage_and_real_values_are_not_consensus_state():
    assert "audit_usage" not in STATE_TABLES
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("CREATE TABLE works(id INTEGER, seconds REAL)")
        conn.execute("INSERT INTO works(id, seconds) VALUES(1, 0.5)")
        with pytest.raises(NativeStateError):
            table_root(conn, "works")
        with pytest.raises(NativeStateError):
            table_root(conn, "audit_usage")
    finally:
        conn.close()


def test_native_state_snapshot_covers_all_tables(tmp_path):
    node = make_node(tmp_path)
    try:
        with node.store.read() as conn:
            data = snapshot(conn)
            assert set(data) == set(STATE_TABLES)
            assert isinstance(table_root(conn, "works"), bytes)
            assert len(ledger_root_hex(conn)) == 64
    finally:
        node.store.close()
