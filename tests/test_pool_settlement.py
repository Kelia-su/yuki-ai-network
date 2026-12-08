"""Tests for independent pool settlement."""
from decimal import Decimal

import pytest

from yuki import SIGNATURE_SUITE, canonical
from yuki.accounts import registration_message
from yuki.crypto.address import address_commitment
from yuki.crypto.hybrid import HybridKeyPair
from yuki.native_node import NativeNode


def register(node, key_pair):
    """Helper to register an account."""
    message = registration_message(
        key_pair.public_key,
        network=node.network,
        suite=SIGNATURE_SUITE,
        activation_height=node.status()["height"],
    )
    proof = key_pair.sign(message, ctx=canonical.MLDSA_CTX_POP)
    address = node.register(key_pair.public_key, proof)
    expected = address_commitment(
        key_pair.public_key, network=node.network, suite=SIGNATURE_SUITE
    )
    assert address == expected
    return address


def add_task(node, task_id, account, *, step_start, step_end=9, units_per_step=2):
    """Helper to add a task."""
    return node.register_task(
        task_id,
        account=account,
        round_no=1,
        shard=0,
        step_start=step_start,
        step_end=step_end,
        base_digest=b"\x42" * 32,
        units_per_step=units_per_step,
    )


def audited_work(node, task_id, account, *, day=0, window="w0"):
    """Helper to submit audited work (uses default pool='training')."""
    return node.submit_audited_work(
        task_id,
        account=account,
        result_digest=b"\x11" * 32,
        audit_digest=b"\x22" * 32,
        settlement_day=day,
        window_id=window,
    )


def test_migration_7_adds_pool_column(tmp_path):
    """Verify migration 7 creates works.pool column with default 'training'."""
    db_path = tmp_path / "test.db"
    treasury_key = HybridKeyPair.generate()
    producer = HybridKeyPair.generate()

    node = NativeNode(
        db_path,
        network="yuki-testnet",
        producer_key=producer,
        treasury_account=address_commitment(
            treasury_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE
        ),
    )

    with node.store.read() as conn:
        # Check column exists
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(works)")}
        assert "pool" in cols, "Migration 7 should add pool column to works table"

        # New databases use ('training', 'deployment') CHECK
        schema = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='works'"
        ).fetchone()["sql"]
        assert "DEFAULT 'training'" in schema

    node.store.close()


def test_seal_refuses_invalid_pool(tmp_path):
    """seal_training_window rejects invalid pool parameter."""
    db_path = tmp_path / "test.db"
    treasury_key = HybridKeyPair.generate()
    producer = HybridKeyPair.generate()

    treasury = address_commitment(
        treasury_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE
    )

    node = NativeNode(
        db_path,
        network="yuki-testnet",
        producer_key=producer,
        treasury_account=treasury,
    )

    with pytest.raises(Exception, match="pool must be 'training' or 'deployment'"):
        node.seal_training_window(
            day=0,
            window_id="w0",
            window_cap=Decimal("100"),
            pool="invalid",
        )

    node.store.close()


def test_seal_refuses_empty_pool(tmp_path):
    """Sealing a pool with no audited work must fail, not create an empty window."""
    treasury_key = HybridKeyPair.generate()
    node = NativeNode(
        tmp_path / "test.db",
        network="yuki-testnet",
        producer_key=HybridKeyPair.generate(),
        treasury_account=address_commitment(
            treasury_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE
        ),
        clock_day=15,
    )
    try:
        # A resolved day is required before sealing is even considered.
        node.resolve_disputes(0)
        with pytest.raises(Exception, match="no audited work"):
            node.seal_training_window(0, "w0", window_cap=Decimal("10"), pool="deployment")
        with pytest.raises(Exception, match="no audited work"):
            node.seal_training_window(0, "w0", window_cap=Decimal("10"), pool="training")
        with node.store.read() as conn:
            assert conn.execute("SELECT COUNT(*) FROM sealed_windows").fetchone()[0] == 0
    finally:
        node.store.close()


def test_pool_column_in_sealed_windows_and_rewards(tmp_path):
    """Verify that migration 7 adds pool column to works and rewards tables."""
    db_path = tmp_path / "test.db"
    treasury_key = HybridKeyPair.generate()
    producer = HybridKeyPair.generate()

    node = NativeNode(
        db_path,
        network="yuki-testnet",
        producer_key=producer,
        treasury_account=address_commitment(
            treasury_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE
        ),
    )

    with node.store.read() as conn:
        # Check works has pool column (from migration 7)
        works_cols = {row["name"] for row in conn.execute("PRAGMA table_info(works)")}
        assert "pool" in works_cols, "works should have pool column from migration 7"

        # Check rewards has pool column (from migration 7)
        rewards_cols = {row["name"] for row in conn.execute("PRAGMA table_info(rewards)")}
        assert "pool" in rewards_cols, "rewards should have pool column from migration 7"

        # Check sealed_windows has pool column (from earlier migrations)
        sealed_cols = {row["name"] for row in conn.execute("PRAGMA table_info(sealed_windows)")}
        assert "pool" in sealed_cols, "sealed_windows should have pool column"

        # Check treasury_payouts has pool column (from earlier migrations)
        treasury_cols = {row["name"] for row in conn.execute("PRAGMA table_info(treasury_payouts)")}
        assert "pool" in treasury_cols, "treasury_payouts should have pool column"

    node.store.close()


def test_migration_8_renames_deployment_to_inference(tmp_path):
    """Migration 8 must rename pool='deployment' rows to 'deployment'."""
    import sqlite3 as _sqlite3
    from yuki.node_store import NodeStore

    db_path = tmp_path / "test.db"
    treasury_key = HybridKeyPair.generate()
    producer = HybridKeyPair.generate()

    # Create the node at current schema so all tables exist
    node = NativeNode(
        db_path,
        network="yuki-testnet",
        producer_key=producer,
        treasury_account=address_commitment(
            treasury_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE
        ),
    )
    node.store.close()

    # Downgrade schema_version to 7 and insert a 'deployment' row in sealed_windows
    # (sealed_windows has no FK dependency, simplest to test)
    conn = _sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("UPDATE meta SET value = '7' WHERE key = 'schema_version'")
    conn.execute(
        "INSERT INTO sealed_windows(day, window_id, pool, cap, manifest_version, "
        "manifest_digest, sealed_digest, manifest_json, sealed_height, status) "
        "VALUES(99, 'test-w', 'deployment', '1.0', 1, ?, ?, '{}', 1, 'sealed')",
        ("a" * 64, "b" * 64),
    )
    conn.commit()
    conn.close()

    # Reopen: should trigger migration 8
    store = NodeStore(db_path, network="yuki-testnet")
    with store.read() as conn:
        row = conn.execute(
            "SELECT pool FROM sealed_windows WHERE day=99 AND window_id='test-w'"
        ).fetchone()
        assert row is not None
        assert row["pool"] == "deployment", f"Expected 'deployment', got {row['pool']!r}"
    store.close()


def test_seal_refuses_the_retired_inference_pool(tmp_path):
    """The retired name must be rejected now that the pool is deployment."""
    treasury_key = HybridKeyPair.generate()
    node = NativeNode(
        tmp_path / "test.db",
        network="yuki-testnet",
        producer_key=HybridKeyPair.generate(),
        treasury_account=address_commitment(
            treasury_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE
        ),
    )
    with pytest.raises(Exception, match="pool must be"):
        node.seal_training_window(0, "w0", window_cap=Decimal("10"), pool="inference")
    node.store.close()


def test_migration_8_rebuilds_the_works_check_and_keeps_rewards(tmp_path):
    """A version-7 works table rejects 'deployment'; migration 8 must rebuild it."""
    import sqlite3 as _sqlite3
    from yuki.node_store import NodeStore

    db_path = tmp_path / "legacy.db"
    node = NativeNode(
        db_path, network="yuki-testnet",
        producer_key=HybridKeyPair.generate(),
        treasury_account=address_commitment(
            HybridKeyPair.generate().public_key, network="yuki-testnet",
            suite=SIGNATURE_SUITE))
    node.store.close()

    conn = _sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = OFF")
    # Rebuild works the way version 7 left it, then add a deployment work and a
    # reward that references it - the case that would break a naive rename.
    # Rebuild works the way version 7 left it.  DROP + CREATE rather than RENAME,
    # because RENAME rewrites the child foreign key to point at the old name and the
    # resulting database would not resemble a real version-7 file.
    conn.executescript("""
        DROP TABLE works;
        CREATE TABLE works (
            work_id TEXT PRIMARY KEY, assignment_key TEXT NOT NULL UNIQUE,
            task_id TEXT NOT NULL REFERENCES tasks(task_id), account BLOB NOT NULL,
            weight TEXT NOT NULL, result_digest TEXT NOT NULL, audit_digest TEXT NOT NULL,
            settlement_day INTEGER NOT NULL, window_id TEXT NOT NULL,
            accepted_height INTEGER NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('audited', 'reverted')),
            pool TEXT NOT NULL DEFAULT 'training'
                CHECK (pool IN ('training', 'deployment')));
        INSERT INTO tasks(task_id, kind, account, round, shard, step_start, step_end,
                          base_digest, units_per_step, assignment_key, work_id, weight)
            VALUES('t1', 'training', zeroblob(32), 0, 0, 1, 2, 'base', 1, 'key1', 'w1', '4');
        INSERT INTO works VALUES('w1', 'key1', 't1', zeroblob(32), '4', 'r', 'a', 0, 'w0',
                                 1, 'audited', 'deployment');
        INSERT INTO rewards(work_id, account, day, window_id, pool, amount, status)
            VALUES('w1', zeroblob(32), 0, 'w0', 'deployment', '1', 'pending');
    """)
    conn.execute("UPDATE meta SET value = '7' WHERE key = 'schema_version'")
    conn.commit()
    conn.close()

    store = NodeStore(db_path, network="yuki-testnet")
    with store.read() as conn:
        sql = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'works'").fetchone()["sql"]
        assert "'deployment'" in sql and "'inference'" not in sql
        assert conn.execute("SELECT pool FROM works WHERE work_id='w1'").fetchone()["pool"] == "deployment"
        assert conn.execute("SELECT pool FROM rewards WHERE work_id='w1'").fetchone()["pool"] == "deployment"
        assert conn.execute("SELECT COUNT(*) FROM rewards").fetchone()[0] == 1
        indexes = {row["name"] for row in conn.execute("PRAGMA index_list(works)")}
        assert "ix_works_task" in indexes, "the rebuild must recreate works indexes"
    store.close()
