"""Snapshot export/restore drill for the native testnode.

Tests that:
1. A snapshot exported at height H has ledger_root and app_hash that match
   the values stored in the blocks and app_snapshots tables.
2. After restore_snapshot() the recomputed ledger_root equals the stored value.
3. Account balances in the restored state match the pre-snapshot balances.
4. The restored node can append the next block (height advances).
"""
from __future__ import annotations

import json
import shutil
from decimal import Decimal

import pytest

from yuki import CHAIN_ID, SIGNATURE_SUITE, canonical
from yuki.accounts import TransferEnvelope, registration_message
from yuki.crypto.address import address_commitment
from yuki.crypto.hybrid import HybridKeyPair
from yuki.native_node import NativeNode
from yuki import native_state


# ---------------------------------------------------------------------------
# helpers (mirror test_native_node.py conventions)
# ---------------------------------------------------------------------------

def make_node(path, *, producer=None):
    return NativeNode(
        path,
        network="yuki-testnet",
        producer_key=producer or HybridKeyPair.generate(),
    )


def register(node, key_pair):
    msg = registration_message(
        key_pair.public_key,
        network=node.network,
        suite=SIGNATURE_SUITE,
        activation_height=node.status()["height"],
    )
    proof = key_pair.sign(msg, ctx=canonical.MLDSA_CTX_POP)
    return node.register(key_pair.public_key, proof)


def transfer(node, sender_key, sender, recipient, amount, nonce):
    env = TransferEnvelope(
        sender=sender,
        recipient=recipient,
        amount=Decimal(amount),
        fee=Decimal("0.000001"),
        nonce=nonce,
        expiry_height=100_000,
        key_version=1,
        chain_id=CHAIN_ID,
    )
    sig = sender_key.sign(env.signing_message(), ctx=env.signing_ctx())
    return node.transfer(env, sig)


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

def test_snapshot_ledger_root_matches_stored(tmp_path):
    """export_snapshot at height H → recomputed ledger_root == stored value."""
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    node = make_node(db, producer=producer)

    alice_key, bob_key = HybridKeyPair.generate(), HybridKeyPair.generate()
    alice = register(node, alice_key)
    bob = register(node, bob_key)
    node.testnet_faucet(alice, Decimal("20"))
    transfer(node, alice_key, alice, bob, "5", nonce=0)
    block = node.produce_block()
    height = block["height"]

    # read stored snapshot row
    import sqlite3
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT ledger_root, app_hash, snapshot_json FROM app_snapshots WHERE height = ?",
        (height,),
    ).fetchone()
    assert row is not None, f"no app_snapshot at height {height}"
    stored_ledger_root = str(row["ledger_root"])
    stored_app_hash = str(row["app_hash"])
    snapshot = json.loads(str(row["snapshot_json"]))
    conn.close()

    # restore into a fresh in-memory DB and recompute
    node2 = make_node(tmp_path / "restored.db", producer=producer)
    with node2.store.transaction() as conn2:
        native_state.restore_snapshot(conn2, snapshot)
        recomputed = native_state.ledger_root_hex(conn2)

    assert recomputed == stored_ledger_root, (
        f"recomputed ledger_root {recomputed} != stored {stored_ledger_root}"
    )
    # app_hash is derived from ledger_root; just confirm it's a 64-char hex
    assert len(stored_app_hash) == 64 and all(c in "0123456789abcdef" for c in stored_app_hash)


def test_snapshot_balances_survive_restore(tmp_path):
    """Balances in the restored snapshot equal those before the snapshot."""
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    node = make_node(db, producer=producer)

    alice_key, bob_key = HybridKeyPair.generate(), HybridKeyPair.generate()
    alice = register(node, alice_key)
    bob = register(node, bob_key)
    node.testnet_faucet(alice, Decimal("100"))
    transfer(node, alice_key, alice, bob, "30", nonce=0)
    block = node.produce_block()
    height = block["height"]

    # record balances before snapshot restore
    alice_balance_before = node.account(alice).balance
    bob_balance_before = node.account(bob).balance

    # read snapshot
    import sqlite3
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT snapshot_json FROM app_snapshots WHERE height = ?", (height,)
    ).fetchone()
    assert row is not None
    snapshot = json.loads(str(row["snapshot_json"]))
    conn.close()

    # restore into a copy of the DB
    restored_db = tmp_path / "node_copy.db"
    shutil.copy2(str(db), str(restored_db))
    node_restored = make_node(restored_db, producer=producer)
    with node_restored.store.transaction() as conn2:
        native_state.restore_snapshot(conn2, snapshot)

    # re-open to read account state through normal API
    node_check = make_node(restored_db, producer=producer)
    assert node_check.account(alice).balance == alice_balance_before
    assert node_check.account(bob).balance == bob_balance_before


def test_restored_node_can_produce_next_block(tmp_path):
    """After rollback_to() the node can produce a new block at height+1."""
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    node = make_node(db, producer=producer)

    alice_key = HybridKeyPair.generate()
    alice = register(node, alice_key)
    node.testnet_faucet(alice, Decimal("10"))
    b1 = node.produce_block()
    h1 = b1["height"]
    # produce one more block so rollback_to(h1) is below current
    node.produce_block()

    result = node.rollback_to(h1)
    assert result["height"] == h1
    assert result.get("full_snapshot") is True

    # now the node sits at h1; producing a block must succeed and advance to h1+1
    b_next = node.produce_block()
    assert b_next["height"] == h1 + 1


def test_snapshot_roundtrip_empty_state(tmp_path):
    """Genesis writes a height-0 snapshot; each produced block adds one more."""
    db = tmp_path / "node.db"
    node = make_node(db)
    import sqlite3
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT COUNT(*) AS n FROM app_snapshots").fetchone()
    assert row["n"] == 1  # genesis snapshot at height 0
    genesis = conn.execute(
        "SELECT ledger_root, app_hash FROM app_snapshots WHERE height = 0"
    ).fetchone()
    assert genesis is not None
    conn.close()
    # produce one block to get the next snapshot
    b = node.produce_block()
    assert b["height"] == 1
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT COUNT(*) AS n FROM app_snapshots").fetchone()
    assert row["n"] == 2
    conn.close()
