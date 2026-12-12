from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import http.client
import socket
import sqlite3
import threading

import pytest

from yuki.crypto.hybrid import HybridKeyPair
from yuki.http_limits import (
    DEFAULT_MAX_CONCURRENT_REQUESTS,
    DEFAULT_REQUEST_QUEUE_SIZE,
)
from yuki.native_node import NativeNode

ROOT = Path(__file__).resolve().parents[1]


def _module():
    path = ROOT / "deploy" / "node-browser" / "app.py"
    spec = importlib.util.spec_from_file_location("yuki_node_browser", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _web_module(monkeypatch):
    monkeypatch.setenv("YUKI_SRC", str(ROOT / "src"))
    path = ROOT / "deploy" / "web" / "app.py"
    spec = importlib.util.spec_from_file_location("yuki_web_dashboard", path)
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


# -- bounded transport and panel headers for the deploy apps ----------------


def test_browser_server_applies_bounded_transport_and_security_headers(tmp_path):
    db = tmp_path / "node.db"
    node = NativeNode(db, network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    node.produce_block()
    node.store.close()
    browser = _module()
    browser.Handler.db_path = str(db)
    server = browser.ThreadingHTTPServer(("127.0.0.1", 0), browser.Handler)
    browser.configure_server(server)
    assert server.request_gate.max_concurrent == DEFAULT_MAX_CONCURRENT_REQUESTS
    assert server.request_queue_size == DEFAULT_REQUEST_QUEUE_SIZE
    assert 0 < browser.Handler.timeout <= 30
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
        conn.request("GET", "/api/overview")
        response = conn.getresponse()
        body = response.read()
        assert response.status == 200
        assert b'"height": 1' in body
        assert response.getheader("X-Content-Type-Options") == "nosniff"
        assert "default-src 'none'" in (response.getheader("Content-Security-Policy") or "")
        conn.request("GET", "/")
        response = conn.getresponse()
        page = response.read()
        assert response.status == 200
        assert b"Yuki node browser" in page
        assert response.getheader("X-Frame-Options") == "DENY"
        assert "frame-ancestors 'none'" in response.getheader("Content-Security-Policy")
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(10)


def test_browser_rejects_excess_connections_with_retryable_503(tmp_path):
    browser = _module()
    server = browser.ThreadingHTTPServer(("127.0.0.1", 0), browser.Handler)
    browser.configure_server(server)
    gate = server.request_gate
    acquired = 0
    while gate.try_acquire():
        acquired += 1
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert acquired == DEFAULT_MAX_CONCURRENT_REQUESTS
        with socket.create_connection(
                ("127.0.0.1", server.server_address[1]), timeout=10) as conn:
            conn.sendall(b"GET /api/overview HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            stream = conn.makefile("rb")
            status_line = stream.readline().decode("ascii")
            headers = {}
            while True:
                line = stream.readline().decode("ascii")
                if line in ("\r\n", "\n", ""):
                    break
                name, _, value = line.partition(":")
                headers[name.strip().lower()] = value.strip()
        assert " 503 " in status_line, status_line
        assert headers.get("retry-after") == "2"
        # The rejected peer never acquired or leaked a slot.
        assert gate.in_flight == acquired
    finally:
        for _ in range(acquired):
            gate.release()
        server.shutdown()
        server.server_close()
        thread.join(10)


def _web_state():
    """Snapshot-fallback shaped state carrying hostile strings."""
    return {
        "mode": "snapshot",
        "generated_at": "2026-12-12T00:00:00+00:00",
        "network": "yuki-testnet",
        "schedule": [
            {"month": "<script>alert(1)</script>", "daily": "1000.00",
             "monthly": "30000.00", "cumulative": "30000.00"},
        ],
        "totals": {
            "contribution": "<script>cap</script>",
            "genesis": "1100000.00",
            "supply": "1830000.00",
            "days": "181",
            "months": "181",
        },
        "settlement": {
            "day": 0,
            "pool": "training",
            "version": 2,
            "cap": "150.00",
            "gross": "150.00",
            "denominator": "1000.00",
            "user_total": "148.50",
            "treasury": "1.50",
            "unissued": "0.00",
            "root": "aa" * 32,
            "digest": "<img src=x onerror=alert(1)>",
            "digest_ok": True,
            "entries": [
                {"account": "<img src=x onerror=alert(1)>",
                 "weight": "500.00", "share": "50.00%",
                 "allocation": "74.25", "proof_ok": True},
            ],
        },
        "training": {
            "workers": [
                {"worker": "<script>w</script>", "steps": 5, "tokens": 3,
                 "first_loss": 1.0, "last_loss": 0.5, "val_loss": 0.4,
                 "config_digest": "<b>d</b>"},
            ],
            "total_tokens": 10,
            "averaged_val_loss": 0.42,
            "verified": True,
        },
        "error": "<script>e</script>",
    }


def test_web_dashboard_escapes_snapshot_html_and_bounds_server(monkeypatch):
    web = _web_module(monkeypatch)
    state = _web_state()
    page = web.render(state)
    assert "<script>" not in page
    assert "<img" not in page
    assert "&lt;script&gt;" in page
    assert "&lt;img" in page
    assert "&lt;b&gt;d&lt;/b&gt;" in page
    assert "&lt;script&gt;e&lt;/script&gt;" in page

    server = web.ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
    server.state = state
    web.configure_server(server)
    assert server.request_gate.max_concurrent == DEFAULT_MAX_CONCURRENT_REQUESTS
    assert server.request_queue_size == DEFAULT_REQUEST_QUEUE_SIZE
    assert 0 < web.Handler.timeout <= 30
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
        conn.request("GET", "/")
        response = conn.getresponse()
        body = response.read()
        assert response.status == 200
        assert "default-src 'none'" in (response.getheader("Content-Security-Policy") or "")
        assert response.getheader("X-Content-Type-Options") == "nosniff"
        assert b"<script>" not in body and b"&lt;script&gt;" in body
        conn.request("GET", "/api/state")
        response = conn.getresponse()
        payload = json.loads(response.read())
        assert response.status == 200
        assert payload["schedule"][0]["month"] == "<script>alert(1)</script>"
        conn.request("GET", "/healthz")
        response = conn.getresponse()
        assert response.status == 200
        assert response.read() == b"ok\n"
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(10)
