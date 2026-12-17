"""Deterministic commitment over the native node's consensus state tables.

This is the bridge between the prototype's ``ledger_root`` concept and the real
SQLite testnode. Native block v3 carries this root together with model_root,
params_hash and a composite app_hash; v2 blocks remain readable.

Excluded tables are append-only transport/history logs (``meta``, ``blocks``,
``transactions``) and the local ``audit_usage`` wall-clock quota table. Proxy
AUTOINCREMENT ids are excluded from their eight state tables because SQLite does
not rewind sqlite_sequence after delete/rollback; the root is content-addressed.
"""
from __future__ import annotations

import hashlib
import re
import sqlite3
from . import canonical, merkle

DOMAIN_TABLE = b"YUKI/native/state-table/v1"
DOMAIN_STATE = b"YUKI/native/state-root/v1"
DOMAIN_PARAMS = b"YUKI/native/params/v1"
DOMAIN_PARAMS_V2 = b"YUKI/native/params/v2"
DOMAIN_VALIDATOR_SET = b"YUKI/native/validator-set/v1"

# Proxy AUTOINCREMENT ids are local allocation artifacts: SQLite does not
# rewind sqlite_sequence on DELETE/rollback, so two nodes with identical logical
# state can have different ids. They must never enter the consensus root.
AUTOINCREMENT_ID_TABLES = frozenset({
    "rewards",
    "bonds",
    "treasury_payouts",
    "audit_pool",
    "audit_rewards",
    "audit_payouts",
    "faucet_mints",
    "challenges",
})

# Order is part of the commitment format. audit_usage.seconds is a local wall-
# clock DoS quota, not consensus state; it is deliberately excluded.
STATE_TABLES: tuple[str, ...] = (
    "node_state",
    "tasks",
    "works",
    "settlement_windows",
    "rewards",
    "frozen_days",
    "sealed_windows",
    "work_shares",
    "bonds",
    "treasury_payouts",
    "audit_pool",
    "devices",
    "bans",
    "text_commitments",
    "audit_rewards",
    "audit_payouts",
    "disputes",
    "faucet_mints",
    "challenges",
    "replica_groups",
    "replica_slots",
    "replica_challenges",
    "replica_workers",
    "replica_assignments",
    "replica_assignment_envelopes",
    "replica_evidence",
    "replica_referee_attestations",
    "replica_beacons",
)

# Snapshot covers consensus state only. ``transactions`` is a historical log;
# rollback keeps those rows and marks post-target entries reverted instead of
# deleting the API-visible history. Snapshot restore validates column names and
# strict value wrappers before inserting.
SNAPSHOT_TABLES = STATE_TABLES


_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX_PRODUCER = re.compile(r"^[0-9a-f]+$")


class NativeStateError(ValueError):
    pass


def _canonical_value(value):
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"type": "bytes", "value": bytes(value).hex()}
    if isinstance(value, float):
        raise NativeStateError(
            "REAL values are not allowed in consensus state; "
            "use a deterministic integer or keep the table local")
    if isinstance(value, (str, int)) or value is None:
        return value
    raise NativeStateError(f"unsupported SQLite value type: {type(value).__name__}")


def _table_rows(conn: sqlite3.Connection, table: str) -> list[dict]:
    try:
        rows = conn.execute(f"SELECT * FROM {table}").fetchall()
    except sqlite3.Error as exc:
        raise NativeStateError(f"cannot read state table {table}: {exc}") from exc
    items = []
    for row in rows:
        data = {}
        for key in row.keys():
            name = str(key)
            if name == "id" and table in AUTOINCREMENT_ID_TABLES:
                continue
            data[name] = _canonical_value(row[key])
        items.append(data)
    items.sort(key=canonical.canonical_json)
    return items


def table_root(conn: sqlite3.Connection, table: str) -> bytes:
    if table not in STATE_TABLES:
        raise NativeStateError(f"unknown state table: {table}")
    rows = _table_rows(conn, table)
    if not rows:
        items = [canonical.tagged(DOMAIN_TABLE, table.encode("utf-8") + b"|empty")]
    else:
        items = [canonical.canonical_json(row) for row in rows]
    return merkle.root_of_data(items)


def ledger_root(conn: sqlite3.Connection) -> bytes:
    table_roots = []
    for table in STATE_TABLES:
        table_roots.append(canonical.tagged(
            DOMAIN_TABLE, table.encode("utf-8") + b"|" + table_root(conn, table)))
    return hashlib.sha256(canonical.tagged(
        DOMAIN_STATE, b"".join(table_roots))).digest()


def ledger_root_hex(conn: sqlite3.Connection) -> str:
    return ledger_root(conn).hex()


def validator_set_hash(validators: list[str]) -> str:
    """SHA-256 of canonical JSON of sorted validator public keys."""
    if not isinstance(validators, list) or not validators:
        raise NativeStateError("validators must be a non-empty list")
    if any(not isinstance(item, str) or not _HEX_PRODUCER.fullmatch(item)
           for item in validators):
        raise NativeStateError("validators must be lowercase hex public keys")
    if len(set(validators)) != len(validators):
        raise NativeStateError("validators must be unique")
    return hashlib.sha256(canonical.tagged(
        DOMAIN_VALIDATOR_SET, canonical.canonical_json(sorted(validators))
    )).hexdigest()


def params_hash(chain_id: int, network: str, producer: str | None = None,
                *, validator_set_hash: str | None = None) -> str:
    if not isinstance(chain_id, int) or isinstance(chain_id, bool) or chain_id < 0:
        raise NativeStateError("chain_id must be a non-negative integer")
    if not isinstance(network, str) or not network:
        raise NativeStateError("network must be a non-empty string")
    if producer is None and validator_set_hash is None:
        raise NativeStateError("either producer or validator_set_hash is required")
    if producer is not None and validator_set_hash is not None:
        raise NativeStateError("producer and validator_set_hash are mutually exclusive")
    if validator_set_hash is not None:
        if not isinstance(validator_set_hash, str) or not _HEX64.fullmatch(validator_set_hash):
            raise NativeStateError("validator_set_hash must be 64 lowercase hex characters")
        return hashlib.sha256(canonical.tagged(
            DOMAIN_PARAMS_V2, canonical.canonical_json({
                "chain_id": chain_id,
                "network": network,
                "validator_set_hash": validator_set_hash,
            }))).hexdigest()
    if (not isinstance(producer, str) or len(producer) < 128
            or len(producer) % 2 or not _HEX_PRODUCER.fullmatch(producer)):
        raise NativeStateError(
            "producer must be an even-length lowercase hex public key")
    try:
        bytes.fromhex(producer)
    except ValueError as exc:
        raise NativeStateError("producer must be valid hex") from exc
    return hashlib.sha256(canonical.tagged(
        DOMAIN_PARAMS, canonical.canonical_json({
            "chain_id": chain_id,
            "network": network,
            "producer": producer,
        }))).hexdigest()


def app_commitment(ledger_root_hex: str, model_root_hex: str,
                   params_hash_hex: str) -> str:
    for name, value in (("ledger_root", ledger_root_hex),
                        ("model_root", model_root_hex),
                        ("params_hash", params_hash_hex)):
        if not isinstance(value, str) or not _HEX64.fullmatch(value):
            raise NativeStateError(f"{name} must be 64 lowercase hex characters")
    # Reuse the consensus state domain so native and prototype app_hash are one
    # formula when the same three roots are committed.
    from .consensus.state import AppState
    return AppState(ledger_root_hex, model_root_hex, params_hash_hex).digest_hex()


def snapshot(conn: sqlite3.Connection) -> dict:
    """Return the canonical table contents used by the commitment."""
    return {table: _table_rows(conn, table) for table in STATE_TABLES}


def _encode_snapshot_value(value):
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"type": "blob", "value": bytes(value).hex()}
    if isinstance(value, float):
        raise NativeStateError("REAL values cannot be saved in app snapshots")
    if isinstance(value, (str, int)) or value is None:
        return value
    raise NativeStateError(f"unsupported snapshot value: {type(value).__name__}")


def _decode_snapshot_value(value):
    if isinstance(value, dict):
        if set(value) != {"type", "value"} or value.get("type") != "blob":
            raise NativeStateError("invalid snapshot blob wrapper")
        blob = value.get("value")
        if not isinstance(blob, str) or len(blob) % 2:
            raise NativeStateError("invalid snapshot blob hex")
        try:
            return bytes.fromhex(blob)
        except ValueError as exc:
            raise NativeStateError("invalid snapshot blob hex") from exc
    if isinstance(value, bool):
        raise NativeStateError("invalid boolean snapshot value")
    if isinstance(value, (str, int)) or value is None:
        return value
    raise NativeStateError("invalid snapshot value")


def export_snapshot(conn: sqlite3.Connection) -> dict:
    """Full row snapshot of consensus state for rollback."""
    result = {}
    for table in SNAPSHOT_TABLES:
        try:
            rows = conn.execute(f"SELECT * FROM {table}").fetchall()
        except sqlite3.Error as exc:
            raise NativeStateError(f"cannot snapshot {table}: {exc}") from exc
        result[table] = [
            {str(key): _encode_snapshot_value(row[key]) for key in row.keys()}
            for row in rows
        ]
    return result


def restore_snapshot(conn: sqlite3.Connection, snapshot: dict) -> None:
    if not isinstance(snapshot, dict) or set(snapshot) != set(SNAPSHOT_TABLES):
        raise NativeStateError("snapshot tables do not match SNAPSHOT_TABLES")
    conn.execute("PRAGMA defer_foreign_keys = ON")
    for table in reversed(SNAPSHOT_TABLES):
        conn.execute(f"DELETE FROM {table}")
    for table in SNAPSHOT_TABLES:
        rows = snapshot[table]
        if not isinstance(rows, list):
            raise NativeStateError(f"snapshot table {table} is not a list")
        for row in rows:
            if not isinstance(row, dict) or not row:
                raise NativeStateError(f"invalid snapshot row in {table}")
            actual = {str(info["name"]) for info in conn.execute(
                f"PRAGMA table_info({table})").fetchall()}
            columns = list(row)
            if any(column not in actual for column in columns) or not columns:
                raise NativeStateError(f"snapshot has unknown/empty columns for {table}")
            values = [_decode_snapshot_value(row[column]) for column in columns]
            placeholders = ",".join("?" for _ in columns)
            quoted = ",".join(f'"{column}"' for column in columns)
            conn.execute(
                f"INSERT INTO {table}({quoted}) VALUES({placeholders})", values)
