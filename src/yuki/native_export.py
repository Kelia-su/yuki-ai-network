"""Deterministic export of NativeNode state for a future consensus bridge.

This module reads a node database read-only and emits canonical JSON for
accounts, replica groups/slots, challenges, referee attestations and beacons.
It does not execute transactions on ConsensusNode and does not claim that a
state digest is a consensus app_hash.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from . import canonical


def _connect(path: str | Path) -> sqlite3.Connection:
    uri = f"file:{Path(path).as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _jsonable(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _rows(conn, sql: str, params=()) -> list[dict]:
    try:
        return [dict(row) for row in conn.execute(sql, params).fetchall()]
    except sqlite3.OperationalError:
        return []


def export_state(db_path: str | Path) -> dict:
    conn = _connect(db_path)
    try:
        state = conn.execute("SELECT * FROM node_state WHERE id=1").fetchone()
        registry_json = str(state["registry_json"]) if state is not None else "{}"
        try:
            registry = json.loads(registry_json)
        except ValueError as exc:
            raise ValueError("registry_json is not valid JSON") from exc
        accounts = registry.get("accounts", {})
        document = {
            "domain": "yuki-native-export/v1",
            "height": None if state is None else int(state["height"]),
            "current_day": None if state is None else int(state["current_day"]),
            "state_root": None if state is None else str(state["state_root"]),
            "accounts": _jsonable(accounts),
            "replica_groups": _jsonable(_rows(
                conn, "SELECT * FROM replica_groups ORDER BY created_height, coordinate_digest")),
            "replica_slots": _jsonable(_rows(
                conn, "SELECT * FROM replica_slots ORDER BY coordinate_digest, slot")),
            "replica_challenges": _jsonable(_rows(
                conn, "SELECT * FROM replica_challenges ORDER BY created_height, id")),
            "referee_attestations": _jsonable(_rows(
                conn, "SELECT * FROM replica_referee_attestations "
                      "ORDER BY created_height, attestation_id")),
            "beacons": _jsonable(_rows(
                conn, "SELECT * FROM replica_beacons ORDER BY height")),
            "assignment_envelopes": _jsonable(_rows(
                conn, "SELECT * FROM replica_assignment_envelopes ORDER BY created_height, assignment_id")),
        }
    finally:
        conn.close()
    body = canonical.canonical_json(document)
    return {
        "document": document,
        "state_digest": hashlib.sha256(
            canonical.tagged(b"YUKI/native-export/v1", body)).hexdigest(),
    }


def write_export(db_path: str | Path, out_path: str | Path) -> dict:
    result = export_state(db_path)
    Path(out_path).write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result
