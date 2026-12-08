"""Tests for independent pool settlement."""
from decimal import Decimal

import pytest

from yuki import SIGNATURE_SUITE
from yuki.crypto.address import address_commitment
from yuki.crypto.hybrid import HybridKeyPair
from yuki.native_node import NativeNode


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

        # Check schema constraint
        schema = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='works'"
        ).fetchone()["sql"]
        assert "CHECK (pool IN ('training', 'deployment'))" in schema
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

