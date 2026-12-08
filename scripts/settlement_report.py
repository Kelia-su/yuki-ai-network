"""settlement_report.py — Read-only settlement diagnostic tool.

This script queries a Yuki node's SQLite database directly (no yuki package
imports) and prints a per-day, per-(window_id, pool) settlement summary.  It
is a diagnosis aid and monitoring helper, NOT part of the settlement logic.
Running it has no side effects: the database is opened read-only.

Usage:
    python scripts/settlement_report.py --db PATH [--json] [--day DAY]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path


def _connect_readonly(path: str) -> sqlite3.Connection:
    p = Path(path)
    if not p.exists():
        print(f"error: database not found: {path}", file=sys.stderr)
        sys.exit(1)
    try:
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn
    except sqlite3.OperationalError as exc:
        print(f"error: cannot open database: {exc}", file=sys.stderr)
        sys.exit(1)


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def _fmt(amount: str | None) -> str:
    if amount is None:
        return "0"
    try:
        return str(Decimal(str(amount)).normalize())
    except InvalidOperation:
        return str(amount)


def _collect(conn: sqlite3.Connection, day_filter: int | None) -> list[dict]:
    for tbl in ("sealed_windows", "rewards", "treasury_payouts", "works"):
        if not _table_exists(conn, tbl):
            print(f"error: table '{tbl}' not found — is this a Yuki schema-8 database?",
                  file=sys.stderr)
            sys.exit(1)

    day_clause = "WHERE sw.day = ?" if day_filter is not None else ""
    params = (day_filter,) if day_filter is not None else ()

    sealed_rows = conn.execute(
        f"""SELECT sw.day, sw.window_id, sw.pool,
               sw.status, sw.cap, sw.manifest_version
            FROM sealed_windows sw
            {day_clause}
            ORDER BY sw.day, sw.window_id, sw.pool""",
        params,
    ).fetchall()

    # Also pick up days that have works but no sealed window yet
    if day_filter is not None:
        unsealed_params = (day_filter,)
        unsealed_clause = "WHERE w.settlement_day = ?"
    else:
        unsealed_params = ()
        unsealed_clause = ""

    work_days = conn.execute(
        f"""SELECT DISTINCT w.settlement_day AS day, w.window_id, w.pool
            FROM works w
            LEFT JOIN sealed_windows sw
              ON sw.day = w.settlement_day AND sw.window_id = w.window_id AND sw.pool = w.pool
            {unsealed_clause}
            WHERE sw.day IS NULL
            ORDER BY w.settlement_day, w.window_id, w.pool""",
        unsealed_params,
    ).fetchall()

    keys = {(r["day"], r["window_id"], r["pool"]): dict(r) for r in sealed_rows}
    for r in work_days:
        k = (r["day"], r["window_id"], r["pool"])
        if k not in keys:
            keys[k] = {
                "day": r["day"], "window_id": r["window_id"], "pool": r["pool"],
                "status": "unsealed", "cap": None, "manifest_version": None,
            }

    results = []
    for (day, window_id, pool), base in sorted(keys.items()):
        # rewards
        rew = conn.execute(
            "SELECT COUNT(*) AS cnt, SUM(CAST(amount AS REAL)) AS total "
            "FROM rewards WHERE day=? AND window_id=? AND pool=?",
            (day, window_id, pool),
        ).fetchone()
        # treasury
        tre = conn.execute(
            "SELECT SUM(CAST(amount AS REAL)) AS total "
            "FROM treasury_payouts WHERE day=? AND window_id=? AND pool=?",
            (day, window_id, pool),
        ).fetchone()
        # works by status
        work_rows = conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM works "
            "WHERE settlement_day=? AND window_id=? AND pool=? GROUP BY status",
            (day, window_id, pool),
        ).fetchall()
        works_by_status = {r["status"]: r["cnt"] for r in work_rows}

        results.append({
            "day": day,
            "window_id": window_id,
            "pool": pool,
            "sealed_status": base.get("status"),
            "cap": _fmt(base.get("cap")),
            "manifest_version": base.get("manifest_version"),
            "reward_count": rew["cnt"] or 0,
            "reward_total": _fmt(str(rew["total"])) if rew["total"] is not None else "0",
            "treasury_total": _fmt(str(tre["total"])) if tre["total"] is not None else "0",
            "works_by_status": works_by_status,
        })

    return results


def _print_table(rows: list[dict]) -> None:
    if not rows:
        print("(no rows)")
        return
    for r in rows:
        works_str = ", ".join(f"{s}:{n}" for s, n in sorted(r["works_by_status"].items()))
        print(
            f"day={r['day']}  window={r['window_id']}  pool={r['pool']}\n"
            f"  sealed={r['sealed_status']}  cap={r['cap']}  manifest_v={r['manifest_version']}\n"
            f"  rewards: {r['reward_count']} rows, total={r['reward_total']}\n"
            f"  treasury: {r['treasury_total']}\n"
            f"  works: {works_str or '(none)'}\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", required=True, help="Path to node SQLite database")
    parser.add_argument("--json", action="store_true", dest="as_json",
                        help="Output machine-readable JSON")
    parser.add_argument("--day", type=int, default=None,
                        help="Filter to a specific settlement day")
    args = parser.parse_args()

    conn = _connect_readonly(args.db)
    try:
        rows = _collect(conn, args.day)
    except SystemExit:
        raise
    except Exception as exc:
        print(f"error: unexpected query failure: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        conn.close()

    if args.as_json:
        print(json.dumps(rows, indent=2))
    else:
        _print_table(rows)


if __name__ == "__main__":
    main()
