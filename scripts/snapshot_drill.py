#!/usr/bin/env python3
"""Offline snapshot verification drill.

Reads the latest (or a specified) snapshot from the node database, recomputes
the ledger_root, and compares it against the stored value.  Exits 0 on PASS,
1 on mismatch or error.

Usage:
    python scripts/snapshot_drill.py --data-dir /srv/yuki-testnet/data
    python scripts/snapshot_drill.py --data-dir /srv/yuki-testnet/data --height 42
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from yuki import native_state  # noqa: E402


def _connect(db_path: Path) -> sqlite3.Connection:
    if not db_path.is_file():
        print(f"FAIL  database not found: {db_path}", file=sys.stderr)
        sys.exit(1)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify native node app-snapshot integrity.")
    parser.add_argument(
        "--data-dir",
        required=True,
        help="Node data directory (contains the *.db file and node-config.json)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Snapshot height to verify (default: latest stored snapshot)",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    # locate the database (testnet.db or devnet.db)
    candidates = list(data_dir.glob("*.db"))
    if not candidates:
        print(f"FAIL  no .db file found in {data_dir}", file=sys.stderr)
        sys.exit(1)
    db_path = max(candidates, key=lambda p: p.stat().st_size)

    conn = _connect(db_path)

    if args.height is not None:
        row = conn.execute(
            "SELECT height, ledger_root, app_hash, snapshot_json "
            "FROM app_snapshots WHERE height = ?",
            (args.height,),
        ).fetchone()
        if row is None:
            print(f"FAIL  no snapshot at height {args.height}", file=sys.stderr)
            conn.close()
            sys.exit(1)
    else:
        row = conn.execute(
            "SELECT height, ledger_root, app_hash, snapshot_json "
            "FROM app_snapshots ORDER BY height DESC LIMIT 1"
        ).fetchone()
        if row is None:
            print("FAIL  no snapshots found in database", file=sys.stderr)
            conn.close()
            sys.exit(1)

    height = int(row["height"])
    stored_ledger_root = str(row["ledger_root"])
    stored_app_hash = str(row["app_hash"])

    print(f"Verifying snapshot at height {height}")
    print(f"  stored ledger_root : {stored_ledger_root}")
    print(f"  stored app_hash    : {stored_app_hash}")

    # restore into a scratch in-memory database using the same schema
    mem = sqlite3.connect(":memory:")
    mem.row_factory = sqlite3.Row

    # copy schema from the real DB (table definitions only)
    for ddl_row in conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL"
    ).fetchall():
        try:
            mem.execute(str(ddl_row["sql"]))
        except sqlite3.OperationalError:
            pass

    try:
        snapshot = json.loads(str(row["snapshot_json"]))
        native_state.restore_snapshot(mem, snapshot)
        recomputed = native_state.ledger_root_hex(mem)
    except Exception as exc:
        print(f"FAIL  snapshot restore/recompute error: {exc}", file=sys.stderr)
        conn.close()
        mem.close()
        sys.exit(1)

    mem.close()
    conn.close()

    print(f"  recomputed ledger_root: {recomputed}")

    if recomputed == stored_ledger_root:
        print("PASS  ledger_root matches stored value")
        sys.exit(0)
    else:
        print("FAIL  ledger_root MISMATCH", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
