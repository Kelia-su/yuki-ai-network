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
from http.client import HTTPException
import json
import math
import re
import signal
import sys
import tempfile
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

DEFAULT_INTERVAL = 30.0       # seconds between ticks
DEFAULT_DURATION = 7 * 24 * 3600  # one week
TARGET_GROWTH = 20160
MAX_BACKFILL = 128
_FETCH_TIMEOUT = 8.0
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
_V5_VERSION = 5
# A single same-height tick is normal when the polling interval is shorter
# than the block interval.  Only alert after this many consecutive equal-height
# ticks, so short polls don't generate noise.
STALL_THRESHOLD = 3


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------

class ResponseError(ValueError):
    pass


def _fetch(url: str, path: str, timeout: float = _FETCH_TIMEOUT) -> dict | None:
    try:
        req = Request(url.rstrip("/") + path,
                      headers={"User-Agent": "yuki-v5-monitor/1.0"})
        with urlopen(req, timeout=timeout) as resp:
            if url.startswith("https://") and resp.geturl() != req.full_url:
                return None
            body = resp.read(MAX_RESPONSE_BYTES + 1)
    except (URLError, OSError, HTTPException, ValueError):
        return None
    if len(body) > MAX_RESPONSE_BYTES:
        raise ResponseError("response-too-large")
    try:
        value = json.loads(body)
    except (ValueError, RecursionError) as exc:
        raise ResponseError("bad-response-json") from exc
    if not isinstance(value, dict):
        raise ResponseError("bad-response-schema")
    return value


def fetch_head(url: str, timeout: float = _FETCH_TIMEOUT) -> dict | None:
    return _fetch(url, "/head", timeout)


class StrictVerifier:
    def __init__(self, trust: dict):
        from yuki.consensus.signing import Validator, validator_id
        from yuki.crypto.hybrid import HybridPublicKey

        if not isinstance(trust, dict):
            raise ValueError("expected a trust object")
        self.chain_id = trust.get("chain_id")
        keys = trust.get("validators")
        if (type(self.chain_id) is not int or self.chain_id < 0 or not isinstance(keys, list)
                or len(keys) != 3 or not all(isinstance(key, str) for key in keys)):
            raise ValueError("expected chain_id and three validator public keys")
        self.keys = {}
        self.validators = {}
        for key in keys:
            public = HybridPublicKey.from_bytes(bytes.fromhex(key))
            identity = validator_id(public)
            self.keys[public.to_bytes().hex()] = identity
            self.validators[identity] = Validator(identity, public)
        if len(self.validators) != 3:
            raise ValueError("expected three distinct validators")

    def identity(self, health: dict) -> str:
        producer = health.get("producer")
        if (type(health.get("chain_id")) is not int or health["chain_id"] != self.chain_id
                or health.get("validators") != list(self.keys)
                or not isinstance(producer, str) or producer not in self.keys):
            raise ResponseError("unexpected-node")
        return self.keys[producer]

    def verify(self, data: dict, height: int) -> str:
        from yuki.consensus.types import CommitCertificate
        from yuki.native_node import DOMAIN_NATIVE_BLOCK_SIGN_V5, NativeBlock

        if type(data.get("version")) is not int or data["version"] != _V5_VERSION:
            raise ResponseError("non-v5-block")
        try:
            block = NativeBlock.from_dict(data)
            if block.height != height:
                raise ResponseError("wrong-height")
            digest = block.hash
            proposer = self.validators[self.keys[block.producer]]
            if not proposer.verify(block.signing_message(), block.signature, ctx=DOMAIN_NATIVE_BLOCK_SIGN_V5):
                raise ResponseError("invalid-proposer-signature")
            cert = CommitCertificate.from_dict(json.loads(block.commit_cert_json))
            if (cert.chain_id != self.chain_id or cert.height != height or cert.block_hash != digest
                    or not cert.has_threshold(3, list(self.validators), verify_sigs=True,
                                              validator_public_keys=self.validators)):
                raise ResponseError("invalid-quorum")
            return digest
        except ResponseError:
            raise
        except (KeyError, ValueError, TypeError, RecursionError, OverflowError) as exc:
            raise ResponseError("invalid-block") from exc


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
    digest = head.get("hash")

    if (type(height) is not int or height < 0 or type(version) is not int
            or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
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
                try:
                    head = fetch_head(url)
                    height, new_saw_v5, problems, new_streak = analyse_tick(
                        url, head, prev_heights[url], saw_v5[url],
                        stall_streak=stall_streaks[url],
                        stall_threshold=stall_threshold,
                    )
                except ResponseError as exc:
                    head, problems = None, [str(exc)]
                    height, new_saw_v5, new_streak = prev_heights[url], saw_v5[url], stall_streaks[url]
                prev_heights[url] = height
                saw_v5[url] = new_saw_v5
                stall_streaks[url] = new_streak
                heights[url] = height
                hashes[url] = head.get("hash") if head and "bad-head-schema" not in problems else None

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


def _strict_urls(urls: list[str]) -> list[str]:
    normalized = []
    for url in urls:
        parts = urlsplit(url)
        if (parts.scheme != "https" or not parts.hostname or parts.username is not None
                or parts.query or parts.fragment or parts.port == 0):
            raise ValueError("strict mode requires HTTPS base URLs without credentials or query strings")
        host = parts.hostname
        if ":" in host:
            host = f"[{host}]"
        port = f":{parts.port}" if parts.port not in (None, 443) else ""
        normalized.append(f"https://{host}{port}{parts.path.rstrip('/')}")
    if len(normalized) != 3 or len(set(normalized)) != 3:
        raise ValueError("strict mode requires three distinct nodes")
    return normalized


class ChainWindow:
    def __init__(self, urls, verifier):
        self.verifier = verifier
        self.hashes: dict[int, str] = {}
        self.nodes = {url: {"identity": None, "start": None, "end": None, "verified_through": None,
                            "growth": 0, "unverified": 0, "stall_streak": 0} for url in urls}

    def sample(self, url, stall_threshold):
        node = self.nodes[url]
        health = _fetch(url, "/health")
        if health is None:
            raise ResponseError("health-unreachable")
        identity = self.verifier.identity(health)
        if node["identity"] is None:
            if any(other["identity"] == identity for other in self.nodes.values()):
                raise ResponseError("duplicate-node")
            node["identity"] = identity
        elif node["identity"] != identity:
            raise ResponseError("node-changed")
        head = fetch_head(url)
        previous = node["verified_through"]
        height, _, problems, streak = analyse_tick(url, head, previous, previous is not None,
                                                   node["stall_streak"], stall_threshold)
        node["stall_streak"] = streak
        if head is None or "bad-head-schema" in problems:
            raise ResponseError(problems[0])
        if node["start"] is None:
            node["start"] = height
        node["end"] = height
        node["growth"] = height - node["start"]
        first = height if previous is None else min(previous + 1, height)
        node["unverified"] = height - first + 1
        if problems:
            raise ResponseError(problems[0])
        if height - first > MAX_BACKFILL:
            raise ResponseError("backfill-limit")
        for current in range(first, height + 1):
            data = head if current == height else _fetch(url, f"/block/{current}")
            if data is None:
                raise ResponseError("block-unavailable")
            digest = self.verifier.verify(data, current)
            if self.hashes.setdefault(current, digest) != digest:
                raise ResponseError("cross-node-mismatch")
            if current - 1 in self.hashes and data.get("previous_hash") != self.hashes[current - 1]:
                raise ResponseError("broken-link")
            node["verified_through"] = current
            node["unverified"] -= 1
        return head

    def common_growth(self):
        if any(node["verified_through"] is None for node in self.nodes.values()):
            return 0
        return max(0, min(node["verified_through"] for node in self.nodes.values())
                   - max(node["start"] for node in self.nodes.values()))


def _write_report(path, result):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as output:
        temp = Path(output.name)
        json.dump(result, output, indent=2, sort_keys=True)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def run_strict(args, csv_path):
    urls = _strict_urls(args.nodes)
    report_path = args.report.resolve()
    if report_path == args.trust.resolve() or (csv_path and csv_path.resolve() in
                                                (report_path, args.trust.resolve())):
        raise ValueError("trust, CSV and report must be separate files")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    try:
        verifier = StrictVerifier(json.loads(args.trust.read_text(encoding="utf-8-sig")))
    finally:
        sys.path.pop(0)
    window = ChainWindow(urls, verifier)
    result = {"chain_check": "incomplete", "deployment_acceptance": "unverified",
              "peer_tls": "unverified", "ledger_replay": "not-performed", "rpc_tls": "https",
              "chain_id": verifier.chain_id, "nodes": window.nodes, "started_at": _now_iso(),
              "required_seconds": DEFAULT_DURATION, "required_growth": TARGET_GROWTH,
              "max_sampling_gap_seconds": 0, "sampling_gap_limit_seconds": 2 * args.interval,
              "requested_seconds": args.duration, "elapsed_seconds": 0, "ticks": 0}
    with report_path.open("x", encoding="utf-8") as output:
        json.dump(result, output)
    run_started = time.monotonic()
    started = None
    previous_tick = None
    try:
        with ExitStack() as stack:
            writer = None
            if csv_path:
                stream, writer = open_csv(csv_path)
                stack.enter_context(stream)
            while True:
                tick = time.monotonic()
                if previous_tick is not None:
                    gap = tick - previous_tick
                    result["max_sampling_gap_seconds"] = max(result["max_sampling_gap_seconds"], gap)
                    if gap > result["sampling_gap_limit_seconds"]:
                        result.update(chain_check="failed", reason="sampling-gap")
                        _alert("sampling-gap", gap_seconds=gap, limit_seconds=result["sampling_gap_limit_seconds"])
                        break
                previous_tick = tick
                final = started is not None and tick - started >= args.duration
                for url in urls:
                    head = window.sample(url, args.stall_threshold)
                    if writer:
                        writer.writerow({"ts": _now_iso(), "node": url, "height": head["height"],
                                         "hash": head["hash"], "version": head["version"]})
                if writer:
                    stream.flush()
                result["ticks"] += 1
                if started is None:
                    started = time.monotonic()
                result["elapsed_seconds"] = max(0, tick - started)
                result["common_growth"] = window.common_growth()
                if final:
                    if result["elapsed_seconds"] < DEFAULT_DURATION or args.duration < DEFAULT_DURATION:
                        result["reason"] = "short-duration"
                    elif result["common_growth"] < TARGET_GROWTH:
                        result.update(chain_check="failed", reason="insufficient-growth")
                    else:
                        result["chain_check"] = "passed"
                    break
                _write_report(report_path, result)
                delay = min(tick + args.interval, started + args.duration) - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
    except KeyboardInterrupt:
        result.update(chain_check="interrupted", reason="interrupted")
    except ResponseError as exc:
        result.update(chain_check="failed", reason=str(exc), failed_node=url)
        _alert(str(exc), node=url)
    except OSError:
        result.update(chain_check="failed", reason="io-error")
    result["elapsed_seconds"] = max(0, time.monotonic() - (started if started is not None else run_started))
    result.update(ended_at=_now_iso(), common_growth=window.common_growth())
    _write_report(report_path, result)
    print(json.dumps({"event": "monitor-done", "chain_check": result["chain_check"],
                      "deployment_acceptance": result["deployment_acceptance"]}))
    return {"passed": 0, "failed": 1, "incomplete": 3, "interrupted": 130}[result["chain_check"]]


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
    parser.add_argument("--strict-v5", action="store_true", help="verify a three-node v5 chain window")
    parser.add_argument("--trust", type=Path, help="trusted chain_id and validators JSON")
    parser.add_argument("--report", type=Path, help="new strict chain report JSON path")
    args = parser.parse_args(argv)

    if not math.isfinite(args.interval) or args.interval <= 0:
        print("--interval must be positive", file=sys.stderr)
        return 2
    if not math.isfinite(args.duration) or args.duration <= 0:
        print("--duration must be positive", file=sys.stderr)
        return 2
    if args.stall_threshold < 1:
        print("--stall-threshold must be at least 1", file=sys.stderr)
        return 2

    csv_path = Path(args.csv) if args.csv else None

    if args.strict_v5:
        if not args.report or not args.trust:
            print("--strict-v5 requires --trust and --report", file=sys.stderr)
            return 2
        previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            return run_strict(args, csv_path)
        except (OSError, ValueError, ImportError) as exc:
            print(f"Cannot run strict monitor: {exc}", file=sys.stderr)
            return 2
        finally:
            signal.signal(signal.SIGTERM, previous)
    if args.report or args.trust:
        print("--report and --trust require --strict-v5", file=sys.stderr)
        return 2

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
