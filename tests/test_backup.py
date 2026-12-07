"""Backups: a consistent snapshot, a verified one, and nothing torn."""

from __future__ import annotations

import gzip
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

from yuki.crypto.hybrid import HybridKeyPair
from yuki.crypto.wallet import Wallet
from yuki.native_node import NativeNode

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "backup_node.py"
PYTHON = Path(sys.executable)


def make_node(tmp_path: Path) -> NativeNode:
    treasury = Wallet.generate(account="backup-treasury", network="yuki-testnet")
    return NativeNode(tmp_path / "testnet.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate(),
                      treasury_account=treasury.address())


def test_backup_produces_a_verified_gzip_snapshot(tmp_path):
    node = make_node(tmp_path)
    node.store.close()
    out = tmp_path / "backup" / "node.db"
    run = subprocess.run([str(PYTHON), "-B", str(SCRIPT), "--data-dir", str(tmp_path),
                          "--out", str(out)], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    archive = tmp_path / "backup" / "node.db.gz"
    assert archive.is_file()
    restored = tmp_path / "restored.db"
    with gzip.open(archive, "rb") as src, restored.open("wb") as dst:
        dst.write(src.read())
    conn = sqlite3.connect(restored)
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert conn.execute("SELECT COUNT(*) FROM blocks").fetchone()[0] >= 1
    finally:
        conn.close()


def test_backup_refuses_a_missing_database(tmp_path):
    run = subprocess.run([str(PYTHON), "-B", str(SCRIPT), "--data-dir", str(tmp_path),
                          "--out", str(tmp_path / "x")], capture_output=True, text=True, timeout=60)
    assert run.returncode == 1
    assert "no database" in run.stdout


def test_snapshot_is_consistent_while_a_writer_runs(tmp_path):
    """The online backup API must not see a half-written transaction."""
    node = make_node(tmp_path)
    stop = threading.Event()

    def writer():
        while not stop.is_set():
            try:
                node.produce_block()
            except Exception:  # noqa: BLE001 - the point is load, not outcome
                pass

    thread = threading.Thread(target=writer, daemon=True)
    thread.start()
    try:
        time.sleep(0.2)
        out = tmp_path / "hot" / "node.db"
        run = subprocess.run([str(PYTHON), "-B", str(SCRIPT), "--data-dir", str(tmp_path),
                              "--out", str(out)], capture_output=True, text=True, timeout=120)
        assert run.returncode == 0, run.stdout + run.stderr
        assert "integrity   ok" in run.stdout
    finally:
        stop.set()
        thread.join(5)
        node.store.close()
