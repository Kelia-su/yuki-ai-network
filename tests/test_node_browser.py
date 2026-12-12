from __future__ import annotations

import importlib.util
from pathlib import Path
import http.client
import sqlite3
import threading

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


def test_browser_http_routes_read_live_state(tmp_path):
    db = tmp_path / "node.db"
    node = NativeNode(db, network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    node.produce_block()
    node.store.close()
    browser = _module()
    browser.Handler.db_path = str(db)
    server = browser.ThreadingHTTPServer(("127.0.0.1", 0), browser.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
        conn.request("GET", "/api/overview")
        response = conn.getresponse()
        assert response.status == 200
        body = response.read().decode("utf-8")
        assert '"height": 1' in body
        conn.request("GET", "/api/block/1")
        response = conn.getresponse()
        assert response.status == 200
        conn.request("GET", "/api/block/99")
        response = conn.getresponse()
        assert response.status == 404
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_browser_serializes_blob_and_escapes_html(tmp_path, monkeypatch):
    browser = _module()
    assert browser._dumps({"blob": b"\x01\x02"}) == b'{"blob": "0102"}'
    assert b"&lt;script&gt;" in browser._html("<script>", "")
    db = tmp_path / "empty.db"
    sqlite3.connect(db).close()
    browser.Handler.db_path = str(db)
    monkeypatch.setattr(
        browser, "replica_group",
        lambda conn, coordinate: {"group": {"blob": b"\x03"},
                                  "slots": [], "attestations": []})
    server = browser.ThreadingHTTPServer(("127.0.0.1", 0), browser.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
        conn.request("GET", "/api/replica/" + "a" * 64)
        response = conn.getresponse()
        assert response.status == 200
        assert b'"blob": "03"' in response.read()
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
