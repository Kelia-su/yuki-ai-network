from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def _run_script(script, *args):
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONPATH"] = str(ROOT / "src")
    last = None
    for _attempt in range(2):
        last = subprocess.run(
            [sys.executable, "-B", str(ROOT / "scripts" / script), *args],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
            check=False)
        if last.returncode == 0:
            return last
    return last


def _run_harness(*args):
    return _run_script("four_process_consensus.py", *args)


def test_four_os_processes_agree_on_app_hash():
    result = _run_harness()
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["processes"] == 4
    assert payload["height"] == 1
    assert len(payload["block_hash"]) == 64
    assert len(payload["ledger_root"]) == 64


def test_offline_leader_and_state_sync_rejoin():
    result = _run_harness(
        "--offline-index", "1", "--sync-restart", "--round-timeout", "5")
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["processes"] == 4
    assert payload["sync_restart"] is True
    assert payload["height"] == 1


def test_two_of_four_stalls_without_quorum():
    result = _run_script("four_process_stall.py")
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["online"] == 2
    assert payload["quorum"] == 3
    assert payload["committed"] is False
