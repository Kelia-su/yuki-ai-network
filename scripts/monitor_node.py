"""monitor_node.py — Yuki node health and disk monitor.

Polls /health and optional disk metrics at a configurable interval.
Outputs one structured JSON line per check cycle to stdout; human-readable
WARNING lines go to stderr on alert.

Usage:
    python scripts/monitor_node.py --url http://127.0.0.1:38025
    python scripts/monitor_node.py --url http://... --data-dir /srv/yuki --once
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _fetch_health(url: str, timeout: float = 8.0) -> dict | None:
    try:
        req = Request(url.rstrip("/") + "/health",
                      headers={"User-Agent": "yuki-monitor/1.0"})
        with urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except (URLError, OSError, ValueError):
        return None


def _db_path(data_dir: Path) -> Path | None:
    """Return the first .db file found in data_dir, or None."""
    for p in data_dir.glob("*.db"):
        return p
    return None


def check_once(url: str, data_dir: Path | None,
               prev_height: int | None,
               stall_count: int, stall_limit: int,
               db_warn_mb: float, disk_free_mb: float) -> tuple[dict, int, int]:
    """
    Returns (log_record, new_prev_height, new_stall_count).
    """
    alerts: list[str] = []

    health = _fetch_health(url)
    height: int | None = None
    day: int | None = None
    blocks: int | None = None

    if health is None:
        alerts.append("health_unreachable")
        new_stall = stall_count + 1
    else:
        height = health.get("height")
        day = health.get("day")
        blocks = health.get("blocks")
        if prev_height is not None and height == prev_height:
            new_stall = stall_count + 1
            if new_stall >= stall_limit:
                alerts.append(f"chain_stalled_at_height_{height}")
        else:
            new_stall = 0

    new_prev = height if height is not None else prev_height

    db_mb: float | None = None
    disk_free: float | None = None
    if data_dir is not None:
        db_file = _db_path(data_dir)
        if db_file is not None:
            try:
                db_mb = db_file.stat().st_size / (1024 * 1024)
                if db_mb > db_warn_mb:
                    alerts.append(f"db_size_{db_mb:.1f}mb_exceeds_{db_warn_mb}mb")
            except OSError:
                pass
        try:
            usage = shutil.disk_usage(str(data_dir))
            disk_free = usage.free / (1024 * 1024)
            if disk_free < disk_free_mb:
                alerts.append(f"disk_free_{disk_free:.0f}mb_below_{disk_free_mb}mb")
        except OSError:
            pass

    record = {
        "ts": _now(),
        "event": "check",
        "height": height,
        "day": day,
        "blocks": blocks,
        "db_mb": round(db_mb, 2) if db_mb is not None else None,
        "disk_free_mb": round(disk_free, 0) if disk_free is not None else None,
        "alerts": alerts,
    }
    return record, new_prev, new_stall


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Yuki node health and disk monitor."
    )
    parser.add_argument("--url", default="http://127.0.0.1:38025",
                        help="coordinator base URL (default: http://127.0.0.1:38025)")
    parser.add_argument("--interval", type=float, default=30.0,
                        help="poll interval in seconds (default: 30)")
    parser.add_argument("--data-dir", default=None,
                        help="node data directory to monitor for DB size and disk space")
    parser.add_argument("--stall-blocks", type=int, default=3,
                        help="consecutive unchanged-height checks before stall alert (default: 3)")
    parser.add_argument("--db-warn-mb", type=float, default=500.0,
                        help="DB file size alert threshold in MB (default: 500)")
    parser.add_argument("--disk-free-mb", type=float, default=1000.0,
                        help="disk free space alert threshold in MB (default: 1000)")
    parser.add_argument("--once", action="store_true",
                        help="run a single check and exit (exit code 1 if any alert)")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir) if args.data_dir else None
    stop = False

    def _handle_sigint(sig, frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _handle_sigint)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sigint)

    prev_height: int | None = None
    stall_count = 0

    while True:
        record, prev_height, stall_count = check_once(
            args.url, data_dir, prev_height,
            stall_count, args.stall_blocks,
            args.db_warn_mb, args.disk_free_mb,
        )
        print(json.dumps(record, separators=(",", ":")), flush=True)

        if record["alerts"]:
            for alert in record["alerts"]:
                print(f"WARNING [{record['ts']}] {alert}", file=sys.stderr, flush=True)

        if args.once:
            return 1 if record["alerts"] else 0

        deadline = time.monotonic() + args.interval
        while not stop and time.monotonic() < deadline:
            time.sleep(0.5)
        if stop:
            break

    return 0


if __name__ == "__main__":
    sys.exit(main())
