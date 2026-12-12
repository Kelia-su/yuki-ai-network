#!/usr/bin/env python3
"""Read-only Yuki node browser over a SQLite node database."""
from __future__ import annotations

import argparse
import html
import json
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

DEFAULT_DB = "yuki-node.db"


def connect(path: str | Path) -> sqlite3.Connection:
    uri = f"file:{Path(path).as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    return conn


def _json_default(value):
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).hex()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _dumps(value) -> bytes:
    return json.dumps(value, sort_keys=True, default=_json_default).encode()


def _one(conn, sql: str, params=()):
    row = conn.execute(sql, params).fetchone()
    return None if row is None else dict(row)


def _all(conn, sql: str, params=()):
    return [dict(row) for row in conn.execute(sql, params).fetchall()]


def overview(conn: sqlite3.Connection) -> dict:
    state = _one(conn, "SELECT height, current_day, state_root FROM node_state WHERE id=1")
    accounts = 0
    if state is not None:
        row = _one(conn, "SELECT registry_json FROM node_state WHERE id=1")
        try:
            accounts = len(json.loads(row["registry_json"]).get("accounts", {}))
        except (KeyError, TypeError, ValueError):
            accounts = 0
    latest = _one(conn, "SELECT * FROM blocks WHERE canonical=1 ORDER BY height DESC LIMIT 1")
    return {
        "height": None if state is None else int(state["height"]),
        "current_day": None if state is None else int(state["current_day"]),
        "state_root": None if state is None else str(state["state_root"]),
        "accounts": accounts,
        "latest_block": latest,
        "replica_groups": {row["status"]: int(row["n"]) for row in _all(
            conn, "SELECT status, COUNT(*) AS n FROM replica_groups GROUP BY status")},
        "referee_attestations": int(_one(
            conn, "SELECT COUNT(*) AS n FROM replica_referee_attestations")["n"]),
        "beacons": int(_one(conn, "SELECT COUNT(*) AS n FROM replica_beacons")["n"]),
        "sealed_windows": int(_one(conn, "SELECT COUNT(*) AS n FROM sealed_windows")["n"]),
        "evidence_blobs": int(_one(conn, "SELECT COUNT(*) AS n FROM replica_evidence")["n"]),
    }


def block(conn: sqlite3.Connection, height: int) -> dict | None:
    return _one(conn, "SELECT * FROM blocks WHERE height=? AND canonical=1", (height,))


def replica_group(conn: sqlite3.Connection, coordinate: str) -> dict | None:
    group = _one(conn, "SELECT * FROM replica_groups WHERE coordinate_digest=?", (coordinate,))
    if group is None:
        return None
    slots = _all(conn, "SELECT * FROM replica_slots WHERE coordinate_digest=? ORDER BY slot",
                 (coordinate,))
    attestations = _all(
        conn, "SELECT slot, passed, replay_digest, referee FROM replica_referee_attestations "
              "WHERE coordinate_digest=? ORDER BY slot", (coordinate,))
    return {"group": group, "slots": slots, "attestations": attestations}


def _html(title: str, body: str) -> bytes:
    safe_title = html.escape(str(title))
    return (f"<!doctype html><meta charset=utf-8><title>{safe_title}</title>"
            "<style>body{background:#0b0f14;color:#d7e0ea;font:15px system-ui;"
            "max-width:1000px;margin:2rem auto;padding:0 1rem}"
            "code,.mono{font-family:ui-monospace;color:#9fb0c3}"
            "table{width:100%;border-collapse:collapse}td,th{padding:6px;"
            "border-bottom:1px solid #1e2833;text-align:left}"
            "a{color:#7fb2ff}</style>"
            f"<h1>{safe_title}</h1>{body}").encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    db_path = DEFAULT_DB

    def _send(self, status: int, payload: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        conn = connect(self.db_path)
        try:
            if path == "/api/overview":
                self._send(200, _dumps(overview(conn)), "application/json")
                return
            if path.startswith("/api/block/"):
                height = int(path.rsplit("/", 1)[1])
                row = block(conn, height)
                self._send(200 if row else 404,
                           _dumps(row) if row else b'{"error":"unknown block"}',
                           "application/json")
                return
            if path.startswith("/api/replica/"):
                coordinate = unquote(path.rsplit("/", 1)[1])
                row = replica_group(conn, coordinate)
                self._send(200 if row else 404,
                           _dumps(row) if row else b'{"error":"unknown replica group"}',
                           "application/json")
                return
            data = overview(conn)
            esc = html.escape
            body = (
                f"<p>height <b>{esc(str(data['height']))}</b> "
                f"day <b>{esc(str(data['current_day']))}</b> "
                f"accounts <b>{esc(str(data['accounts']))}</b></p>"
                f"<p>replica <span class=mono>{esc(str(data['replica_groups']))}</span> "
                f"referee attestations <b>{esc(str(data['referee_attestations']))}</b> "
                f"beacons <b>{esc(str(data['beacons']))}</b> "
                f"sealed <b>{esc(str(data['sealed_windows']))}</b></p>"
                f"<p><a href=/api/overview>api/overview</a></p>"
                f"<p class=mono>{esc(str(data['state_root']))}</p>"
            )
            self._send(200, _html("Yuki node browser", body), "text/html; charset=utf-8")
        except (ValueError, sqlite3.Error) as exc:
            self._send(500, json.dumps({"error": str(exc)}).encode(), "application/json")
        finally:
            conn.close()


def serve(db_path: str, host: str, port: int) -> None:
    Handler.db_path = db_path
    server = ThreadingHTTPServer((host, port), Handler)
    server.serve_forever()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=DEFAULT_DB)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8020)
    args = parser.parse_args()
    serve(args.db, args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
