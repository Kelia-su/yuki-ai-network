from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_four_os_processes_agree_on_app_hash():
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONPATH"] = str(ROOT / "src")
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts" / "four_process_consensus.py")],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=90,
        check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["processes"] == 4
    assert payload["height"] == 1
    assert len(payload["block_hash"]) == 64
    assert len(payload["ledger_root"]) == 64


def test_offline_leader_and_state_sync_rejoin():
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONPATH"] = str(ROOT / "src")
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts" / "four_process_consensus.py"),
         "--offline-index", "1", "--sync-restart", "--round-timeout", "5"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
        check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["processes"] == 4
    assert payload["sync_restart"] is True
    assert payload["height"] == 1
