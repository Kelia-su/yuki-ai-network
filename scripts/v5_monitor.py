"""v5_monitor.py — Multi-node v5 consensus health monitor.

Polls ``GET /head`` on one or more nodes at a configurable interval,
writes one CSV row per tick, and prints structured JSON alerts to stderr
when it detects:

* the same height on ``STALL_THRESHOLD`` (or ``--stall-threshold``)
  consecutive ticks on a node — a genuine block halt
* a block with version < 5 (v4 fallback) after at least one v5 block
* cross-node hash mismatches (same height, different hashes)
* a node becoming unreachable

Usage::

    # monitor two nodes for 7 days, one sample every 30 s
    python scripts/v5_monitor.py \\
        --nodes http://127.0.0.1:38025 http://10.0.0.101:38025 \\
        --duration 604800 --interval 30 --csv /tmp/soak.csv

    # quick smoke run (60 s, single node)
    python scripts/v5_monitor.py --nodes http://127.0.0.1:38025 \\
        --duration 60 --interval 5
"""
from __future__ import annotations

import argparse
import csv
import json
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

DEFAULT_INTERVAL = 30.0       # seconds between ticks
DEFAULT_DURATION = 7 * 24 * 3600  # one week
_FETCH_TIMEOUT = 8.0
_V5_VERSION = 5
# A single same-height tick is normal when the polling interval is shorter
# than the block interval.  Only alert after this many consecutive equal-height
# ticks, so short polls don't generate noise.
STALL_THRESHOLD = 3


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------

def fetch_head(url: str, timeout: float = _FETCH_TIMEOUT) -> dict | None:
    """Return the JSON dict from ``GET /head``, or None on any error."""
    try:
        req = Request(url.rstrip("/") + "/head",
                      headers={"User-Agent": "yuki-v5-monitor/1.0"})
        with urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read(64 * 1024))
    except (URLError, OSError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Alert formatting
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _alert(event: str, **fields: Any) -> None:
    """Print a JSON alert line to stderr."""
    print(json.dumps({"ts": _now_iso(), "event": event, **fields}),
          file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Single-tick analysis
# ---------------------------------------------------------------------------

def analyse_tick(
    node_url: str,
    head: dict | None,
    prev_height: int | None,
    saw_v5: bool,
    stall_streak: int = 0,
    stall_threshold: int = STALL_THRESHOLD,
) -> tuple[int | None, bool, list[str], int]:
    """Inspect one fetched ``/head`` response.

    Returns ``(new_height, new_saw_v5, problems, new_stall_streak)`` where
    *problems* is a list of event-name strings (empty on a clean tick).

    ``stall_streak`` counts consecutive ticks where the height did not advance.
    A ``stall`` event is only emitted after ``stall_threshold`` consecutive
    equal-height ticks so short polls (interval < block interval) don't produce
    false-positive alerts on every normal wait tick.  ``stall_threshold``
    defaults to the module-level ``STALL_THRESHOLD`` but can be overridden
    per call so the CLI's ``--stall-threshold`` propagates cleanly.

    Unreachable and bad-schema ticks preserve the current streak so a node
    that flaps between reachable and unreachable while stuck at a fixed height
    still accumulates toward the threshold.
    """
    problems: list[str] = []

    if head is None:
        problems.append("unreachable")
        # Preserve the stall streak: a transient unreachable tick must not
        # reset progress toward the stall threshold.  The node may be
        # momentarily unresponsive while still stuck at the same height.
        return prev_height, saw_v5, problems, stall_streak

    height = head.get("height")
    version = head.get("version")

    if isinstance(height, bool) or not isinstance(height, int):
        problems.append("bad-head-schema")
        # Same reasoning as unreachable: preserve streak on schema errors.
        return prev_height, saw_v5, problems, stall_streak

    # Height must be non-decreasing; a decrease means a reorg or restart.
    new_stall_streak = 0
    if prev_height is not None and height < prev_height:
        problems.append("height-decreased")
    elif prev_height is not None and height == prev_height:
        new_stall_streak = stall_streak + 1
        if new_stall_streak >= stall_threshold:
            problems.append("stall")
            new_stall_streak = 0  # reset after firing so it re-arms cleanly

    # v4 fallback detection: once we see a v5 block, any subsequent non-v5
    # block is a protocol downgrade.
    new_saw_v5 = saw_v5
    if isinstance(version, int):
        if version >= _V5_VERSION:
            new_saw_v5 = True
        elif saw_v5:
            problems.append("v4-fallback")

    return height, new_saw_v5, problems, new_stall_streak


def check_cross_node_consistency(
    node_urls: list[str],
    heights: dict[str, int | None],
    hashes: dict[str, str | None],
) -> list[tuple[str, str]]:
    """Return ``(node_a, node_b)`` pairs whose hashes disagree at the same height.

    Only pairs where both have a known height and that height matches are
    checked; pairs where either height is unknown are skipped.
    """
    mismatches: list[tuple[str, str]] = []
    urls = [u for u in node_urls if heights.get(u) is not None]
    for i, a in enumerate(urls):
        for b in urls[i + 1:]:
            # A node that was unreachable this tick keeps its last known
            # height but has no hash; comparing a real hash against None
            # would raise a false cross-node-mismatch (fork) alarm.  Only
            # compare pairs where both hashes are actually known.
            if (heights[a] == heights[b]
                    and hashes.get(a) is not None
                    and hashes.get(b) is not None
                    and hashes.get(a) != hashes.get(b)):
                mismatches.append((a, b))
    return mismatches


# ---------------------------------------------------------------------------
# CSV writer
# ---------------------------------------------------------------------------

CSV_FIELDS = ["ts", "node", "height", "hash", "version", "problems"]


def open_csv(path: Path) -> tuple[Any, Any]:
    """Open ``path`` for append, return ``(file_handle, csv.DictWriter)``."""
    new = not path.exists()
    fh = path.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
    if new:
        writer.writeheader()
    return fh, writer


# ---------------------------------------------------------------------------
# Main monitoring loop
# ---------------------------------------------------------------------------

def run_monitor(
    node_urls: list[str],
    *,
    duration: float,
    interval: float,
    csv_path: Path | None = None,
    stall_threshold: int = STALL_THRESHOLD,
    _stop_event=None,       # used in tests to break the loop early
) -> dict[str, int]:
    """Poll nodes and return a summary dict (event counts)."""
    deadline = time.monotonic() + duration
    prev_heights: dict[str, int | None] = {u: None for u in node_urls}
    saw_v5: dict[str, bool] = {u: False for u in node_urls}
    stall_streaks: dict[str, int] = {u: 0 for u in node_urls}
    counters: dict[str, int] = {}

    csv_fh, csv_writer = (None, None)
    if csv_path is not None:
        csv_fh, csv_writer = open_csv(csv_path)

    try:
        while time.monotonic() < deadline:
            if _stop_event is not None and _stop_event.is_set():
                break

            tick_ts = _now_iso()
            heights: dict[str, int | None] = {}
            hashes: dict[str, str | None] = {}

            for url in node_urls:
                head = fetch_head(url)
                height, new_saw_v5, problems, new_streak = analyse_tick(
                    url, head, prev_heights[url], saw_v5[url],
                    stall_streak=stall_streaks[url],
                    stall_threshold=stall_threshold,
                )
                prev_heights[url] = height
                saw_v5[url] = new_saw_v5
                stall_streaks[url] = new_streak
                heights[url] = height
                hashes[url] = head.get("hash") if head else None

                for prob in problems:
                    _alert(prob, node=url, height=height)
                    counters[prob] = counters.get(prob, 0) + 1

                if csv_writer is not None:
                    csv_writer.writerow({
                        "ts": tick_ts,
                        "node": url,
                        "height": height if height is not None else "",
                        "hash": hashes[url] or "",
                        "version": head.get("version", "") if head else "",
                        "problems": "|".join(problems),
                    })

            mismatches = check_cross_node_consistency(node_urls, heights, hashes)
            for a, b in mismatches:
                _alert("cross-node-mismatch",
                       node_a=a, node_b=b,
                       height_a=heights[a], height_b=heights[b],
                       hash_a=hashes[a], hash_b=hashes[b])
                counters["cross-node-mismatch"] = (
                    counters.get("cross-node-mismatch", 0) + 1)

            if csv_fh is not None:
                csv_fh.flush()

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(interval, remaining))
    finally:
        if csv_fh is not None:
            csv_fh.close()

    return counters


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Poll /head on Yuki nodes and report v5 health.")
    parser.add_argument(
        "--nodes", nargs="+", required=True, metavar="URL",
        help="one or more node base URLs to poll")
    parser.add_argument(
        "--duration", type=float, default=float(DEFAULT_DURATION),
        help=f"total monitoring time in seconds (default {DEFAULT_DURATION})")
    parser.add_argument(
        "--interval", type=float, default=DEFAULT_INTERVAL,
        help=f"seconds between ticks (default {DEFAULT_INTERVAL})")
    parser.add_argument(
        "--csv", metavar="PATH", default=None,
        help="append one CSV row per tick to this file")
    parser.add_argument(
        "--stall-threshold", type=int, default=STALL_THRESHOLD,
        metavar="N",
        help=f"alert after N consecutive equal-height ticks (default {STALL_THRESHOLD})")
    args = parser.parse_args(argv)

    if args.interval <= 0:
        print("--interval must be positive", file=sys.stderr)
        return 2
    if args.duration <= 0:
        print("--duration must be positive", file=sys.stderr)
        return 2
    if args.stall_threshold < 1:
        print("--stall-threshold must be at least 1", file=sys.stderr)
        return 2

    csv_path = Path(args.csv) if args.csv else None

    def _sigterm(_sig, _frame):
        sys.exit(0)

    signal.signal(signal.SIGTERM, _sigterm)

    counters = run_monitor(
        args.nodes,
        duration=args.duration,
        interval=args.interval,
        csv_path=csv_path,
        stall_threshold=args.stall_threshold,
    )
    print(json.dumps({"event": "monitor-done", "ts": _now_iso(),
                      "counters": counters}))
    return 0 if not counters else 1


if __name__ == "__main__":
    sys.exit(main())
