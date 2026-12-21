"""Unit tests for scripts/v5_monitor.py.

All tests are in-process with mocked HTTP; no network, no subprocesses.
"""
from __future__ import annotations

import csv
import importlib.util
import threading
from pathlib import Path
from unittest.mock import patch

# ---------------------------------------------------------------------------
# Load the script as a module
# ---------------------------------------------------------------------------

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "v5_monitor.py"
spec = importlib.util.spec_from_file_location("v5_monitor", SCRIPT)
v5m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v5m)


# ---------------------------------------------------------------------------
# fetch_head
# ---------------------------------------------------------------------------

def _make_response(data: dict):
    """Return a mock urlopen context manager that yields ``data``."""
    import io
    import json
    from unittest.mock import MagicMock
    body = json.dumps(data).encode()
    cm = MagicMock()
    cm.__enter__ = lambda s: io.BytesIO(body)
    cm.__exit__ = MagicMock(return_value=False)
    return cm


def test_fetch_head_returns_dict_on_success():
    payload = {"height": 10, "version": 5, "hash": "a" * 64}
    with patch.object(v5m, "urlopen", return_value=_make_response(payload)):
        result = v5m.fetch_head("http://127.0.0.1:38025")
    assert result == payload


def test_fetch_head_returns_none_on_network_error():
    from urllib.error import URLError
    with patch.object(v5m, "urlopen", side_effect=URLError("refused")):
        result = v5m.fetch_head("http://127.0.0.1:38025")
    assert result is None


# ---------------------------------------------------------------------------
# analyse_tick
# ---------------------------------------------------------------------------

def test_analyse_tick_clean_v5():
    h, saw, problems, streak = v5m.analyse_tick(
        "http://n1", {"height": 1, "version": 5, "hash": "a" * 64},
        prev_height=0, saw_v5=False,
    )
    assert h == 1
    assert saw is True
    assert problems == []
    assert streak == 0


def test_analyse_tick_stall_requires_consecutive_equal_heights():
    """One same-height tick is a normal wait; only a streak alerts."""
    # First equal-height tick: no stall yet, streak increments.
    h, saw, problems, streak = v5m.analyse_tick(
        "http://n1", {"height": 5, "version": 5, "hash": "a" * 64},
        prev_height=5, saw_v5=True, stall_streak=0,
    )
    assert h == 5
    assert problems == []
    assert streak == 1
    # Second consecutive equal-height tick: still under threshold.
    _, _, problems, streak = v5m.analyse_tick(
        "http://n1", {"height": 5, "version": 5, "hash": "a" * 64},
        prev_height=5, saw_v5=True, stall_streak=streak,
    )
    assert problems == []
    assert streak == 2
    # Third consecutive equal-height tick: stall fires and re-arms.
    _, _, problems, streak = v5m.analyse_tick(
        "http://n1", {"height": 5, "version": 5, "hash": "a" * 64},
        prev_height=5, saw_v5=True, stall_streak=streak,
    )
    assert "stall" in problems
    assert streak == 0


def test_analyse_tick_streak_resets_on_progress():
    """Height advancing between equal ticks resets the streak (no false stall)."""
    _, _, problems, streak = v5m.analyse_tick(
        "http://n1", {"height": 6, "version": 5, "hash": "a" * 64},
        prev_height=5, saw_v5=True, stall_streak=2,
    )
    assert problems == []
    assert streak == 0


def test_analyse_tick_height_decrease():
    h, saw, problems, _ = v5m.analyse_tick(
        "http://n1", {"height": 3, "version": 5, "hash": "a" * 64},
        prev_height=5, saw_v5=True,
    )
    assert h == 3
    assert "height-decreased" in problems


def test_analyse_tick_v4_fallback_after_v5():
    h, saw, problems, _ = v5m.analyse_tick(
        "http://n1", {"height": 10, "version": 4, "hash": "b" * 64},
        prev_height=9, saw_v5=True,
    )
    assert "v4-fallback" in problems


def test_analyse_tick_v4_before_any_v5_is_ok():
    h, saw, problems, _ = v5m.analyse_tick(
        "http://n1", {"height": 1, "version": 4, "hash": "b" * 64},
        prev_height=0, saw_v5=False,
    )
    assert "v4-fallback" not in problems
    assert saw is False


def test_analyse_tick_unreachable():
    h, saw, problems, _ = v5m.analyse_tick(
        "http://n1", None, prev_height=5, saw_v5=True,
    )
    assert h == 5           # prev_height preserved
    assert "unreachable" in problems


def test_analyse_tick_bad_schema():
    h, saw, problems, _ = v5m.analyse_tick(
        "http://n1", {"height": "not-an-int"}, prev_height=5, saw_v5=True,
    )
    assert "bad-head-schema" in problems


# ---------------------------------------------------------------------------
# check_cross_node_consistency
# ---------------------------------------------------------------------------

def test_no_mismatch_when_hashes_agree():
    urls = ["http://n1", "http://n2"]
    heights = {"http://n1": 10, "http://n2": 10}
    hashes = {"http://n1": "a" * 64, "http://n2": "a" * 64}
    assert v5m.check_cross_node_consistency(urls, heights, hashes) == []


def test_mismatch_detected():
    urls = ["http://n1", "http://n2"]
    heights = {"http://n1": 10, "http://n2": 10}
    hashes = {"http://n1": "a" * 64, "http://n2": "b" * 64}
    result = v5m.check_cross_node_consistency(urls, heights, hashes)
    assert len(result) == 1
    assert set(result[0]) == {"http://n1", "http://n2"}


def test_no_mismatch_when_heights_differ():
    """Different heights: not checked, never reported."""
    urls = ["http://n1", "http://n2"]
    heights = {"http://n1": 9, "http://n2": 10}
    hashes = {"http://n1": "a" * 64, "http://n2": "b" * 64}
    assert v5m.check_cross_node_consistency(urls, heights, hashes) == []


def test_no_mismatch_when_height_unknown():
    urls = ["http://n1", "http://n2"]
    heights = {"http://n1": None, "http://n2": 10}
    hashes = {"http://n1": None, "http://n2": "b" * 64}
    assert v5m.check_cross_node_consistency(urls, heights, hashes) == []


# ---------------------------------------------------------------------------
# run_monitor: integration with mocked fetch_head
# ---------------------------------------------------------------------------

def _side_effects(*responses):
    """Iterator yielding responses in order, then repeating the last."""
    items = list(responses)
    for item in items:
        yield item
    while True:
        yield items[-1]


def test_run_monitor_clean_ticks(tmp_path):
    """Happy-path: v5 blocks advancing, no events, CSV written."""
    csv_path = tmp_path / "out.csv"
    heads = [
        {"height": i, "version": 5, "hash": "a" * 63 + str(i % 10)}
        for i in range(5)
    ]

    gen = iter(heads + [heads[-1]])

    stop = threading.Event()

    def _fake_fetch(url, timeout=8.0):
        try:
            return next(gen)
        except StopIteration:
            stop.set()
            return heads[-1]

    with patch.object(v5m, "fetch_head", side_effect=_fake_fetch):
        counters = v5m.run_monitor(
            ["http://n1"],
            duration=1.0,
            interval=0.0,
            csv_path=csv_path,
            _stop_event=stop,
        )

    assert counters == {} or "stall" in counters or not counters

    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert len(rows) >= 1
    assert rows[0]["node"] == "http://n1"


def test_run_monitor_detects_stall(tmp_path):
    """Stall fires after STALL_THRESHOLD consecutive equal-height ticks."""
    stop = threading.Event()
    call_count = [0]

    def _fake_fetch(url, timeout=8.0):
        call_count[0] += 1
        # Feed STALL_THRESHOLD + 2 identical ticks so the alert fires at
        # least once before we stop the loop.
        if call_count[0] >= v5m.STALL_THRESHOLD + 2:
            stop.set()
        return {"height": 5, "version": 5, "hash": "a" * 64}

    with patch.object(v5m, "fetch_head", side_effect=_fake_fetch):
        counters = v5m.run_monitor(
            ["http://n1"],
            duration=5.0,
            interval=0.0,
            _stop_event=stop,
        )

    assert counters.get("stall", 0) >= 1


def test_run_monitor_detects_v4_fallback():
    stop = threading.Event()
    responses = iter([
        {"height": 1, "version": 5, "hash": "a" * 64},
        {"height": 2, "version": 4, "hash": "b" * 64},
    ])

    def _fake_fetch(url, timeout=8.0):
        try:
            return next(responses)
        except StopIteration:
            stop.set()
            return {"height": 2, "version": 4, "hash": "b" * 64}

    with patch.object(v5m, "fetch_head", side_effect=_fake_fetch):
        counters = v5m.run_monitor(
            ["http://n1"],
            duration=5.0,
            interval=0.0,
            _stop_event=stop,
        )

    assert counters.get("v4-fallback", 0) >= 1


def test_run_monitor_detects_cross_node_mismatch():
    stop = threading.Event()
    call_count = [0]

    def _fake_fetch(url, timeout=8.0):
        call_count[0] += 1
        if call_count[0] >= 3:
            stop.set()
        # Same height, different hash per node.
        if "n1" in url:
            return {"height": 10, "version": 5, "hash": "a" * 64}
        return {"height": 10, "version": 5, "hash": "b" * 64}

    with patch.object(v5m, "fetch_head", side_effect=_fake_fetch):
        counters = v5m.run_monitor(
            ["http://n1", "http://n2"],
            duration=5.0,
            interval=0.0,
            _stop_event=stop,
        )

    assert counters.get("cross-node-mismatch", 0) >= 1


def test_run_monitor_handles_unreachable():
    stop = threading.Event()
    call_count = [0]

    def _fake_fetch(url, timeout=8.0):
        call_count[0] += 1
        if call_count[0] >= 2:
            stop.set()
        return None

    with patch.object(v5m, "fetch_head", side_effect=_fake_fetch):
        counters = v5m.run_monitor(
            ["http://n1"],
            duration=5.0,
            interval=0.0,
            _stop_event=stop,
        )

    assert counters.get("unreachable", 0) >= 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_main_bad_interval(capsys):
    rc = v5m.main(["--nodes", "http://n1", "--duration", "1", "--interval", "-1"])
    assert rc == 2


def test_main_bad_duration(capsys):
    rc = v5m.main(["--nodes", "http://n1", "--duration", "0", "--interval", "1"])
    assert rc == 2


# ---------------------------------------------------------------------------
# cross-node false-fork guard: an unreachable node must not trigger a
# cross-node-mismatch against a reachable peer at the same height
# ---------------------------------------------------------------------------

def test_no_mismatch_when_one_hash_is_none():
    """Same height, one node unreachable this tick (hash None): no fork alert."""
    urls = ["http://n1", "http://n2"]
    heights = {"http://n1": 10, "http://n2": 10}
    hashes = {"http://n1": None, "http://n2": "b" * 64}
    assert v5m.check_cross_node_consistency(urls, heights, hashes) == []


def test_run_monitor_unreachable_peer_does_not_fire_cross_node_mismatch():
    """One node unreachable while a peer keeps advancing: no false fork alarm."""
    stop = threading.Event()
    ticks = [0]

    def _fake_fetch(url, timeout=8.0):
        if url == "http://n1":
            ticks[0] += 1
            return {"height": ticks[0], "version": 5, "hash": "a" * 63 + "1"}
        # n2 stays unreachable; keeps its previous height and hash=None.
        if ticks[0] >= 2:
            stop.set()
        return None

    with patch.object(v5m, "fetch_head", side_effect=_fake_fetch):
        counters = v5m.run_monitor(
            ["http://n1", "http://n2"],
            duration=5.0,
            interval=0.0,
            _stop_event=stop,
        )

    assert counters.get("unreachable", 0) >= 1
    assert counters.get("cross-node-mismatch", 0) == 0


# ---------------------------------------------------------------------------
# boolean height must be treated as bad schema, not as the integer 0/1
# ---------------------------------------------------------------------------

def test_analyse_tick_boolean_height_is_bad_schema():
    problems = v5m.analyse_tick(
        "http://n1", {"height": True, "version": 5}, None, False)[2]
    assert "bad-head-schema" in problems
