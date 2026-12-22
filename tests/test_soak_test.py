"""Unit tests for scripts/v5_monitor.py.

All tests are in-process with mocked HTTP; no network, no subprocesses.
"""
from __future__ import annotations

import csv
import importlib.util
import io
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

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


@pytest.fixture(scope="module")
def signed_head(tmp_path_factory):
    from tests.test_v5_verify_block import _build_cert, _make_cluster, _open_node
    from yuki.consensus.signing import validator_id
    from yuki.native_rpc import block_view

    keys, public = _make_cluster()
    node = _open_node(tmp_path_factory.mktemp("monitor") / "test.db", keys[1], public)
    try:
        height, digest, pin = node.v5_proposal_hash()
        cert = _build_cert(digest, height, node.chain_id, keys,
                           [validator_id(key.public_key) for key in keys])
        node.produce_block(commit_cert=cert, pin=pin)
        return node.status_light(), block_view(node)
    finally:
        node.store.close()


def test_verify_signed_head(signed_head):
    health, block = signed_head
    verifier = v5m.StrictVerifier(health)
    assert verifier.identity(health) in verifier.validators
    assert verifier.verify(block, 1) == block["hash"]
    cert = json.loads(block["commit_cert_json"])
    cert["votes"].pop()
    for changes in ({"commit_cert_json": json.dumps(cert)}, {"commit_cert_json": ""},
                    {"signature": "00"}, {"hash": ""}, {"ledger_root": "changed"}, {"version": 4}):
        with pytest.raises(v5m.ResponseError):
            verifier.verify({**block, **changes}, 1)


URLS = ["https://first", "https://second", "https://third"]


def _simulated_block(height):
    return {"height": height, "version": 5, "hash": f"{height:064x}", "previous_hash": f"{height - 1:064x}"}


@pytest.mark.parametrize("urls", [URLS[:2], [*URLS[:2], "https://FIRST:443/"],
                                  [*URLS[:2], "http://third"], [*URLS[:2], "https://name@third"]])
def test_strict_rejects_invalid_nodes(urls):
    with pytest.raises(ValueError):
        v5m._strict_urls(urls)


@pytest.mark.parametrize("option", ["--interval", "--duration"])
@pytest.mark.parametrize("value", ["nan", "inf", "-1"])
def test_invalid_timing(option, value):
    assert v5m.main(["--nodes", *URLS, option, value]) == 2


@pytest.fixture
def strict_run(tmp_path, signed_head, monkeypatch):
    health, signed = signed_head
    trust = tmp_path / "trust.json"
    trust.write_text(json.dumps({key: health[key] for key in ("chain_id", "validators")}), encoding="utf-8")
    report = tmp_path / "report.json"
    clock = SimpleNamespace(now=0)

    def advance(delay):
        clock.now += delay

    monkeypatch.setattr(v5m, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=advance))

    def run(change=None, duration=60, interval=30, real=False):
        def fetch(url, path, timeout=8):
            if path == "/health":
                data = {**health, "producer": health["validators"][URLS.index(url)]}
            elif real:
                data = signed
            else:
                height = 1 + int(clock.now // 30) if path == "/head" else int(path.split("/")[-1])
                data = _simulated_block(height)
            return change(url, path, data) if change else data

        def verify(self, data, height):
            assert data["height"] == height
            return data["hash"]

        if not real:
            monkeypatch.setattr(v5m.StrictVerifier, "verify", verify)
        monkeypatch.setattr(v5m, "_fetch", fetch)
        code = v5m.main(["--strict-v5", "--nodes", *URLS, "--trust", str(trust), "--report", str(report),
                         "--duration", str(duration), "--interval", str(interval)])
        return code, json.loads(report.read_text(encoding="utf-8"))

    return run


def test_strict_final_sample_and_scope(strict_run):
    code, report = strict_run(duration=604800, interval=3600)
    assert code == 0 and report["chain_check"] == "passed"
    assert report["common_growth"] == 20160 and report["elapsed_seconds"] == 604800
    assert report["max_sampling_gap_seconds"] == 3600 and report["ticks"] == 169
    assert report["peer_tls"] == report["deployment_acceptance"] == "unverified"
    assert report["ledger_replay"] == "not-performed"
    for node in report["nodes"].values():
        assert (node["start"], node["end"], node["verified_through"], node["unverified"]) == (1, 20161, 20161, 0)


@pytest.mark.parametrize("gap", [1800, 1801])
def test_strict_sampling_gap(strict_run, monkeypatch, gap):
    advance = v5m.time.sleep

    def delayed_once(delay):
        advance(gap)
        monkeypatch.setattr(v5m.time, "sleep", advance)

    monkeypatch.setattr(v5m.time, "sleep", delayed_once)
    code, report = strict_run(duration=604800, interval=900)
    if gap == 1800:
        assert code == 0 and report["common_growth"] == 20160
    else:
        assert code == 1 and report["chain_check"] == "failed"
        assert report["reason"] == "sampling-gap"
        assert report["elapsed_seconds"] == gap
    assert report["max_sampling_gap_seconds"] == gap
    assert report["sampling_gap_limit_seconds"] == 1800


@pytest.mark.parametrize("error,code_expected,reason", [
    (KeyboardInterrupt, 130, "interrupted"), (OSError, 1, "io-error"),
    (v5m.ResponseError("bad-response-json"), 1, "bad-response-json"),
])
def test_strict_elapsed_at_failure(strict_run, error, code_expected, reason):
    def fail_during_sample(url, path, data):
        if path == "/head" and data["height"] == 2:
            v5m.time.sleep(7)
            raise error
        return data

    code, report = strict_run(fail_during_sample)
    assert code == code_expected and report["reason"] == reason
    assert report["elapsed_seconds"] == 37 and report["ticks"] == 1


def test_strict_short_run_with_real_signatures(strict_run):
    code, report = strict_run(real=True, duration=1)
    assert code == 3 and report["chain_check"] == "incomplete"
    assert report["reason"] == "short-duration"


def test_strict_missing_last_block(strict_run):
    def lag(url, path, data):
        if url == URLS[2] and data.get("height") == 20161:
            return _simulated_block(20160)
        return data

    code, report = strict_run(lag, duration=604800, interval=3600)
    assert code == 1 and report["reason"] == "insufficient-growth"
    assert report["common_growth"] == 20159


@pytest.mark.parametrize("problem", ["non-v5-block", "v4-fallback", "block-unavailable", "broken-link",
                                     "cross-node-mismatch", "duplicate-node", "interrupted"])
def test_strict_failures(strict_run, signed_head, problem):
    def change(url, path, data):
        if problem == "duplicate-node" and path == "/health":
            return {**data, "producer": signed_head[0]["validators"][0]}
        if problem == "non-v5-block" and path == "/head":
            return {**data, "version": 4}
        if problem == "v4-fallback" and path == "/head" and data["height"] > 1:
            return {**data, "version": 4}
        if path == "/block/2" and url == URLS[2]:
            if problem == "block-unavailable":
                return None
            if problem == "broken-link":
                return {**data, "previous_hash": "wrong"}
            if problem == "cross-node-mismatch":
                return {**data, "hash": "different"}
            if problem == "interrupted":
                raise KeyboardInterrupt
        return data

    code, report = strict_run(change, interval=60, real=problem == "non-v5-block")
    assert code == (130 if problem == "interrupted" else 1)
    assert report["reason"] == problem
    if problem == "block-unavailable":
        assert report["nodes"][URLS[2]]["unverified"] == 2


def test_strict_backfill_limit(strict_run):
    code, report = strict_run(duration=7200, interval=7200)
    assert code == 1 and report["reason"] == "backfill-limit"


def test_full_head_over_64_kib():
    payload = {"height": 12, "version": 5, "commit_cert_json": "x" * 66000}
    with patch.object(v5m, "urlopen", return_value=_make_response(payload)):
        assert v5m.fetch_head("http://n1") == payload


@pytest.mark.parametrize("body,event", [(b"{", "bad-response-json"), (b"[]", "bad-response-schema"),
                                         (b"x" * 101, "response-too-large")])
def test_response_errors_are_not_network_errors(body, event):
    stop = threading.Event()

    def respond(*args, **kwargs):
        stop.set()
        return io.BytesIO(body)

    with patch.object(v5m, "MAX_RESPONSE_BYTES", 100), patch.object(v5m, "urlopen", side_effect=respond):
        assert v5m.run_monitor(["http://n1"], duration=1, interval=0, _stop_event=stop) == {event: 1}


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


@pytest.mark.parametrize("fields", [{}, {"hash": None}, {"hash": 123}, {"hash": ""},
                                    {"hash": "a" * 63}, {"hash": "a" * 65}, {"hash": "g" * 64},
                                    {"hash": "A" * 64}, {"hash": "a" * 63 + "\n"}])
def test_run_monitor_invalid_hash_preserves_state(fields):
    stop = threading.Event()
    valid = {"height": 5, "version": 4, "hash": "a" * 64}
    bad = {"height": 6, "version": 5, **fields}
    heads = iter([valid, valid, bad, valid])
    peer_heights = iter([3, 4, 6, 7])

    def fetch(url):
        if url == URLS[0]:
            return next(heads)
        height = next(peer_heights)
        if height == 7:
            stop.set()
        return {**valid, "height": height, "hash": "b" * 64}

    with patch.object(v5m, "fetch_head", side_effect=fetch):
        counters = v5m.run_monitor(URLS[:2], duration=5, interval=0, stall_threshold=2, _stop_event=stop)
    assert counters == {"bad-head-schema": 1, "stall": 1}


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
        "http://n1", {"height": True, "version": 5, "hash": "a" * 64}, None, False)[2]
    assert "bad-head-schema" in problems
