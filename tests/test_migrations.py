"""Schema versioning: old databases migrate, newer ones are refused."""

from __future__ import annotations

import sqlite3

import pytest

from yuki.node_store import SCHEMA, SCHEMA_VERSION, NodeStore, NodeStoreError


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
        assert {"worker_public_key", "worker_account"} <= _columns(conn, "replica_slots")
        for name in ("referee_verified", "spot_checked"):
            info = {row[1]: row for row in conn.execute("PRAGMA table_info(replica_groups)")}
            assert info[name][2:5] == ("INTEGER", 1, "0")
        for table, column in (("replica_groups", "total_weight"),
                              ("replica_slots", "share_weight")):
            info = {row[1]: row for row in conn.execute(f"PRAGMA table_info({table})")}
            assert info[column][2:5] == ("TEXT", 1, "'0'")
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
        assert {"worker_public_key", "worker_account"} <= _columns(conn, "replica_slots")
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


@pytest.mark.parametrize("version", [23, None])
def test_v24_replica_verification_migration_preserves_rows(tmp_path, version):
    path = tmp_path / "v23-replicas.db"
    _store(tmp_path, path.name).close()
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("ALTER TABLE replica_groups DROP COLUMN referee_verified")
        conn.execute("ALTER TABLE replica_groups DROP COLUMN spot_checked")
        for index, status in enumerate(("collecting", "accepted", "arbitrated")):
            coordinate = str(index) * 64
            conn.execute(
                "INSERT INTO replica_groups(coordinate_digest, steps, slot_count, status, "
                "verdict_json, created_height, settlement_day, window_id, total_weight, "
                "assignment_account, finalized_height) VALUES(?, 1, 2, ?, '{}', 0, 0, 'legacy', '10', ?, ?)",
                (coordinate, status, b"a" * 32, None if index == 0 else 2))
            for slot in range(2):
                conn.execute(
                    "INSERT INTO replica_slots(coordinate_digest, slot, account, backend_hash, "
                    "commitment, evidence_digest, checkpoint_sha256, result_digest, status, share_weight) "
                    "VALUES(?, ?, ?, ?, ?, '', '', '', 'committed', '5')",
                    (coordinate, slot, bytes([slot + 1]) * 32, "b" * 64, "c" * 64))
        before_groups = [dict(row) for row in conn.execute("SELECT * FROM replica_groups ORDER BY coordinate_digest")]
        before_slots = [dict(row) for row in conn.execute("SELECT * FROM replica_slots ORDER BY coordinate_digest, slot")]
        if version is None:
            conn.execute("DELETE FROM meta WHERE key='schema_version'")
        else:
            conn.execute("UPDATE meta SET value=? WHERE key='schema_version'", (str(version),))
    for _ in range(2):
        store = _store(tmp_path, path.name)
        try:
            with store.read() as conn:
                assert int(conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0]) == SCHEMA_VERSION
                groups = conn.execute("SELECT * FROM replica_groups ORDER BY coordinate_digest").fetchall()
                assert [{key: row[key] for key in before_groups[0]} for row in groups] == before_groups
                assert all(row["referee_verified"] == row["spot_checked"] == 0 for row in groups)
                assert [dict(row) for row in conn.execute("SELECT * FROM replica_slots ORDER BY coordinate_digest, slot")] == before_slots
        finally:
            store.close()


@pytest.mark.parametrize("version", [None, 15, 16])
@pytest.mark.parametrize("shape", ["missing", "nullable", "integer", "current"])
def test_replica_weights_migrate_preserving_rows(tmp_path, version, shape):
    path = tmp_path / "replicas.db"
    NodeStore(path, network="yuki-testnet").close()
    with sqlite3.connect(path) as conn:
        conn.execute("DROP TABLE replica_slots")
        conn.execute("DROP TABLE replica_groups")
        for table, weight in (("replica_groups", "total_weight"),
                              ("replica_slots", "share_weight")):
            ddl = "CREATE TABLE " + table + " (" + SCHEMA.split(
                f"CREATE TABLE IF NOT EXISTS {table} (", 1)[1].split(";", 1)[0]
            if shape == "missing":
                ddl = ddl.replace(",\n    total_weight TEXT NOT NULL DEFAULT '0'", "")
                ddl = ddl.replace("    share_weight TEXT NOT NULL DEFAULT '0',\n", "")
            elif shape == "nullable":
                ddl = ddl.replace(f"{weight} TEXT NOT NULL DEFAULT '0'", f"{weight} TEXT")
            elif shape == "integer":
                ddl = ddl.replace(f"{weight} TEXT NOT NULL DEFAULT '0'", f"{weight} INTEGER DEFAULT 0")
            conn.execute(ddl)
        conn.execute(
            "INSERT INTO replica_groups(coordinate_digest, steps, slot_count, status, "
            "verdict_json, created_height, settlement_day, window_id) "
            "VALUES(?, 1, 2, 'accepted', '{}', 7, 0, 'legacy')", ("a" * 64,))
        for i in range(2):
            conn.execute(
                "INSERT INTO replica_slots(coordinate_digest, slot, account, backend_hash, "
                "commitment, evidence_digest, checkpoint_sha256, result_digest, status) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, 'accepted')",
                ("a" * 64, i, bytes([i + 1]) * 32, "b" * 64, "c" * 64,
                 "d" * 64, "e" * 64, "f" * 64))
        if shape == "current":
            conn.execute("UPDATE replica_groups SET total_weight='10'")
            conn.execute("UPDATE replica_slots SET share_weight='5'")
        if version is None:
            conn.execute("DELETE FROM meta WHERE key='schema_version'")
        else:
            conn.execute("UPDATE meta SET value=? WHERE key='schema_version'", (str(version),))
    for _ in range(2):
        store = NodeStore(path, network="yuki-testnet")
        try:
            with store.read() as conn:
                assert int(conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0]) == SCHEMA_VERSION
                group = conn.execute("SELECT * FROM replica_groups").fetchone()
                assert group["total_weight"] == ("10" if shape == "current" else "0")
                assert (group["status"], group["verdict_json"], group["created_height"]) == ("accepted", "{}", 7)
                slots = conn.execute("SELECT * FROM replica_slots ORDER BY slot").fetchall()
                assert len(slots) == 2
                for i, slot in enumerate(slots):
                    assert slot["share_weight"] == ("5" if shape == "current" else "0")
                    assert slot["account"] == bytes([i + 1]) * 32
                    assert slot["status"] == "accepted"
                    assert slot["evidence_digest"] == "d" * 64
                for table, weight in (("replica_groups", "total_weight"),
                                      ("replica_slots", "share_weight")):
                    info = {row["name"]: row for row in conn.execute(f"PRAGMA table_info({table})")}
                    assert (info[weight]["type"], info[weight]["notnull"], info[weight]["dflt_value"]) == ("TEXT", 1, "'0'")
                assert not conn.execute("PRAGMA foreign_key_check").fetchall()
        finally:
            store.close()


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


def test_version_2_keys_are_rebuilt_to_include_the_pool(tmp_path):
    """A window must be sealable by two pools for the same day without colliding."""
    path = tmp_path / "v2.db"
    NodeStore(path, network="yuki-testnet").close()

    conn = sqlite3.connect(path)
    try:
        # Rewind to the version-2 shape: pool exists but is not part of the key.
        conn.execute("ALTER TABLE sealed_windows RENAME TO old_sealed")
        conn.execute("""CREATE TABLE sealed_windows (
            day INTEGER NOT NULL, window_id TEXT NOT NULL,
            pool TEXT NOT NULL DEFAULT 'training', cap TEXT NOT NULL,
            manifest_version INTEGER NOT NULL, manifest_digest TEXT NOT NULL,
            sealed_digest TEXT NOT NULL, manifest_json TEXT NOT NULL,
            sealed_height INTEGER NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('sealed', 'reverted')),
            PRIMARY KEY (day, window_id))""")
        conn.execute("INSERT INTO sealed_windows VALUES(0,'w','training','10',1,'d','s','{}',0,'sealed')")
        conn.execute("DROP TABLE old_sealed")
        conn.execute("ALTER TABLE treasury_payouts RENAME TO old_payouts")
        conn.execute("""CREATE TABLE treasury_payouts (
            id INTEGER PRIMARY KEY AUTOINCREMENT, day INTEGER NOT NULL,
            window_id TEXT NOT NULL, pool TEXT NOT NULL DEFAULT 'training',
            account BLOB NOT NULL, amount TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('pending','frozen','confirmed','reverted')),
            frozen_height INTEGER, confirmed_height INTEGER,
            UNIQUE (day, window_id))""")
        conn.execute("INSERT INTO treasury_payouts(day, window_id, account, amount, status) "
                     "VALUES(0,'w',?, '0.1', 'confirmed')", (b'\x11' * 32,))
        conn.execute("DROP TABLE old_payouts")
        conn.execute("UPDATE meta SET value='2' WHERE key='schema_version'")
        conn.commit()
    finally:
        conn.close()

    NodeStore(path, network="yuki-testnet").close()

    conn = sqlite3.connect(path)
    try:
        # The old row survived, and a second pool can now seal the same window.
        row = conn.execute("SELECT pool, cap FROM sealed_windows").fetchone()
        assert row == ("training", "10")
        conn.execute("INSERT INTO sealed_windows VALUES(0,'w','deployment','0.5',1,'d2','s2','{}',0,'sealed')")
        conn.commit()
        assert conn.execute("SELECT COUNT(*) FROM sealed_windows").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM treasury_payouts").fetchone()[0] == 1
        version = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0]
        assert int(version) == SCHEMA_VERSION
    finally:
        conn.close()


def test_version_2_shape_without_a_version_row_still_upgrades_the_key(tmp_path):
    """Gemini's review: the pool column existing is not proof the key is current."""
    path = tmp_path / "v2-norow.db"
    NodeStore(path, network="yuki-testnet").close()
    conn = sqlite3.connect(path)
    try:
        conn.execute("ALTER TABLE sealed_windows RENAME TO old_sealed")
        conn.execute("""CREATE TABLE sealed_windows (
            day INTEGER NOT NULL, window_id TEXT NOT NULL,
            pool TEXT NOT NULL DEFAULT 'training', cap TEXT NOT NULL,
            manifest_version INTEGER NOT NULL, manifest_digest TEXT NOT NULL,
            sealed_digest TEXT NOT NULL, manifest_json TEXT NOT NULL,
            sealed_height INTEGER NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('sealed', 'reverted')),
            PRIMARY KEY (day, window_id))""")
        conn.execute("INSERT INTO sealed_windows VALUES(0,'w','training','10',1,'d','s','{}',0,'sealed')")
        conn.execute("DROP TABLE old_sealed")
        conn.execute("DELETE FROM meta WHERE key='schema_version'")
        conn.commit()
    finally:
        conn.close()

    NodeStore(path, network="yuki-testnet").close()

    conn = sqlite3.connect(path)
    try:
        conn.execute("INSERT INTO sealed_windows VALUES(0,'w','deployment','0.5',1,'d2','s2','{}',0,'sealed')")
        conn.commit()
        assert conn.execute("SELECT COUNT(*) FROM sealed_windows").fetchone()[0] == 2
    finally:
        conn.close()


@pytest.mark.parametrize("version", [20, None])
def test_v20_worker_binding_migration_preserves_and_rejects_legacy(tmp_path, version):
    from yuki.crypto.hybrid import HybridKeyPair
    from yuki.native_node import NativeNode, NativeNodeError

    path = tmp_path / "v20-workers.db"
    producer_key = HybridKeyPair.generate()
    node = NativeNode(path, network="yuki-testnet", producer_key=producer_key)
    with node.store.transaction() as conn:
        conn.execute("ALTER TABLE replica_slots DROP COLUMN worker_public_key")
        conn.execute("ALTER TABLE replica_slots DROP COLUMN worker_account")
        conn.execute("INSERT INTO replica_groups(coordinate_digest, steps, slot_count, status, "
                     "created_height, settlement_day, window_id, total_weight) "
                     "VALUES(?, 1, 2, 'collecting', 0, 0, 'legacy', '10')", ("a" * 64,))
        for index in range(2):
            conn.execute("INSERT INTO replica_slots(coordinate_digest, slot, account, "
                         "backend_hash, commitment, evidence_digest, checkpoint_sha256, "
                         "result_digest, status, share_weight) "
                         "VALUES(?, ?, ?, ?, ?, '', '', '', 'committed', '5')",
                         ("a" * 64, index, bytes([index + 1]) * 32, "b" * 64, "c" * 64))
        if version is None:
            conn.execute("DELETE FROM meta WHERE key='schema_version'")
        else:
            conn.execute("UPDATE meta SET value='20' WHERE key='schema_version'")
        before = [dict(row) for row in conn.execute("SELECT * FROM replica_slots ORDER BY slot")]
    node.store.close()
    for _ in range(2):
        node = NativeNode(path, network="yuki-testnet", producer_key=producer_key)
        try:
            with node.store.read() as conn:
                assert conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == str(SCHEMA_VERSION)
                rows = conn.execute("SELECT * FROM replica_slots ORDER BY slot").fetchall()
                for old, row in zip(before, rows):
                    assert {name: row[name] for name in old} == old
                    assert row["worker_public_key"] == row["worker_account"] == b""
            with pytest.raises(NativeNodeError, match="legacy"):
                node.record_replica_reveal("a" * 64, 0, evidence_digest="d" * 64,
                    checkpoint_sha256="e" * 64, result_digest="f" * 64, worker_signature=b"")
        finally:
            node.store.close()


@pytest.mark.parametrize("version", [22, None])
def test_v23_assignment_binding_preserves_and_rejects_legacy(tmp_path, version):
    from yuki.crypto.hybrid import HybridKeyPair
    from yuki.native_node import NativeNode, NativeNodeError

    path = tmp_path / "v22-assignment.db"
    producer = HybridKeyPair.generate()
    node = NativeNode(path, network="yuki-testnet", producer_key=producer)
    coordinate = "a" * 64
    with node.store.transaction() as conn:
        conn.execute("ALTER TABLE replica_groups DROP COLUMN assignment_account")
        conn.execute("ALTER TABLE replica_groups DROP COLUMN allow_unregistered_workers")
        conn.execute(
            "INSERT INTO replica_groups(coordinate_digest, steps, slot_count, status, "
            "created_height, settlement_day, window_id, total_weight, require_commitment) "
            "VALUES(?, 1, 2, 'collecting', 0, 0, 'legacy', '10', 0)", (coordinate,))
        for slot in range(2):
            conn.execute(
                "INSERT INTO replica_slots(coordinate_digest, slot, account, backend_hash, "
                "commitment, evidence_digest, checkpoint_sha256, result_digest, status, "
                "share_weight, worker_public_key, worker_account) "
                "VALUES(?, ?, ?, ?, ?, '', '', '', 'committed', '5', ?, ?)",
                (coordinate, slot, bytes([slot + 1]) * 32, "b" * 64, "c" * 64,
                 producer.public_key.to_bytes(), bytes([slot + 3]) * 32))
        before_group = dict(conn.execute("SELECT * FROM replica_groups").fetchone())
        before_slots = [dict(row) for row in conn.execute("SELECT * FROM replica_slots ORDER BY slot")]
        if version is None:
            conn.execute("DELETE FROM meta WHERE key='schema_version'")
        else:
            conn.execute("UPDATE meta SET value='22' WHERE key='schema_version'")
    node.store.close()
    for _ in range(2):
        node = NativeNode(path, network="yuki-testnet", producer_key=producer)
        try:
            with node.store.read() as conn:
                assert int(conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0]) == SCHEMA_VERSION
                row = conn.execute("SELECT * FROM replica_groups").fetchone()
                assert {name: row[name] for name in before_group} == before_group
                assert row["assignment_account"] == b""
                assert row["allow_unregistered_workers"] == 0
                columns = {r["name"]: r for r in conn.execute("PRAGMA table_info(replica_groups)")}
                assert columns["assignment_account"]["notnull"] == 1
                assert columns["assignment_account"]["dflt_value"] == "X''"
                assert columns["allow_unregistered_workers"]["notnull"] == 1
                assert columns["allow_unregistered_workers"]["dflt_value"] == "0"
                assert [dict(r) for r in conn.execute("SELECT * FROM replica_slots ORDER BY slot")] == before_slots
            with pytest.raises(NativeNodeError, match="legacy group"):
                node.record_replica_reveal(coordinate, 0, evidence_digest="d" * 64,
                    checkpoint_sha256="e" * 64, result_digest="f" * 64, worker_signature=b"")
            with pytest.raises(NativeNodeError, match="legacy group"):
                node.evaluate_replica_group(coordinate, [])
        finally:
            node.store.close()
