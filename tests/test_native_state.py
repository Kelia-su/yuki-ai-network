"""Tests for the deterministic native state commitment."""
from __future__ import annotations

from pathlib import Path

from yuki.crypto.hybrid import HybridKeyPair
from yuki.native_node import NativeNode
from yuki.native_state import STATE_TABLES, ledger_root_hex, snapshot, table_root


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
