"""Schema versioning: old databases migrate, newer ones are refused."""

from __future__ import annotations

import sqlite3

import pytest

from yuki.node_store import SCHEMA_VERSION, NodeStore, NodeStoreError


def _store(tmp_path, name="node.db") -> NodeStore:
    return NodeStore(tmp_path / name, network="yuki-testnet")


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def test_fresh_database_has_current_version_and_pool_columns(tmp_path):
    NodeStore(tmp_path / "node.db", network="yuki-testnet").close()
    conn = sqlite3.connect(tmp_path / "node.db")
    try:
        version = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0]
        assert int(version) == SCHEMA_VERSION
        assert "pool" in _columns(conn, "sealed_windows")
        assert "pool" in _columns(conn, "treasury_payouts")
    finally:
        conn.close()


def test_version_1_database_is_migrated_in_place(tmp_path):
    """A database written before two-pool settlement must gain the column."""
    path = tmp_path / "old.db"
    NodeStore(path, network="yuki-testnet").close()
    conn = sqlite3.connect(path)
    try:
        # Rewind: pretend the file predates the pool columns.
        conn.execute("ALTER TABLE sealed_windows RENAME TO sealed_windows_v2")
        conn.execute("""CREATE TABLE sealed_windows (
            day INTEGER NOT NULL, window_id TEXT NOT NULL, cap TEXT NOT NULL,
            manifest_version INTEGER NOT NULL, manifest_digest TEXT NOT NULL,
            sealed_digest TEXT NOT NULL, manifest_json TEXT NOT NULL,
            sealed_height INTEGER NOT NULL, status TEXT NOT NULL)""")
        conn.execute("INSERT INTO sealed_windows VALUES(0,'w','10',1,'d','s','{}',0,'sealed')")
        conn.execute("DROP TABLE sealed_windows_v2")
        conn.execute("UPDATE meta SET value='1' WHERE key='schema_version'")
        conn.commit()
    finally:
        conn.close()

    NodeStore(path, network="yuki-testnet").close()

    conn = sqlite3.connect(path)
    try:
        assert "pool" in _columns(conn, "sealed_windows")
        assert "pool" in _columns(conn, "treasury_payouts")
        pool = conn.execute("SELECT pool FROM sealed_windows").fetchone()[0]
        assert pool == "training", "existing rows belong to the training pool"
        version = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0]
        assert int(version) == SCHEMA_VERSION
    finally:
        conn.close()


def test_migration_is_idempotent(tmp_path):
    path = tmp_path / "node.db"
    NodeStore(path, network="yuki-testnet").close()
    for _ in range(3):
        NodeStore(path, network="yuki-testnet").close()


def test_newer_database_is_refused(tmp_path):
    path = tmp_path / "future.db"
    NodeStore(path, network="yuki-testnet").close()
    conn = sqlite3.connect(path)
    try:
        conn.execute("UPDATE meta SET value=? WHERE key='schema_version'",
                     (str(SCHEMA_VERSION + 1),))
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(NodeStoreError):
        NodeStore(path, network="yuki-testnet")


def test_database_without_a_version_row_but_with_old_columns_is_migrated(tmp_path):
    """Gemini's review: a pre-versioning file has no row, yet still needs the column."""
    path = tmp_path / "legacy.db"
    NodeStore(path, network="yuki-testnet").close()
    conn = sqlite3.connect(path)
    try:
        conn.execute("ALTER TABLE sealed_windows RENAME TO sealed_windows_new")
        conn.execute("""CREATE TABLE sealed_windows (
            day INTEGER NOT NULL, window_id TEXT NOT NULL, cap TEXT NOT NULL,
            manifest_version INTEGER NOT NULL, manifest_digest TEXT NOT NULL,
            sealed_digest TEXT NOT NULL, manifest_json TEXT NOT NULL,
            sealed_height INTEGER NOT NULL, status TEXT NOT NULL)""")
        conn.execute("INSERT INTO sealed_windows VALUES(0,'w','10',1,'d','s','{}',0,'sealed')")
        conn.execute("DROP TABLE sealed_windows_new")
        conn.execute("DELETE FROM meta WHERE key='schema_version'")
        conn.commit()
    finally:
        conn.close()

    NodeStore(path, network="yuki-testnet").close()

    conn = sqlite3.connect(path)
    try:
        assert "pool" in _columns(conn, "sealed_windows")
        assert conn.execute("SELECT pool FROM sealed_windows").fetchone()[0] == "training"
        version = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0]
        assert int(version) == SCHEMA_VERSION
    finally:
        conn.close()
