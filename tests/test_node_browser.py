from __future__ import annotations

import importlib.util
from pathlib import Path
import sqlite3

import pytest

from yuki.crypto.hybrid import HybridKeyPair
from yuki.native_node import NativeNode

ROOT = Path(__file__).resolve().parents[1]


def _module():
    path = ROOT / "deploy" / "node-browser" / "app.py"
    spec = importlib.util.spec_from_file_location("yuki_node_browser", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_browser_reads_live_node_database_read_only(tmp_path):
    db = tmp_path / "node.db"
    node = NativeNode(db, network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    node.produce_block()
    node.store.close()
    browser = _module()
    conn = browser.connect(db)
    try:
        data = browser.overview(conn)
        assert data["height"] == 1
        assert data["latest_block"]["height"] == 1
        assert browser.block(conn, 1)["height"] == 1
        assert browser.replica_group(conn, "a" * 64) is None
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("INSERT INTO meta(key, value) VALUES('x', 'y')")
    finally:
        conn.close()
