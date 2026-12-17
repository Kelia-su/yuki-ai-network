"""P2P stress scenario tests.

Runs scripts/p2p_stress.py as a subprocess (multi-process harness) and asserts
the JSON report for the normal and partition scenarios.  These are integration
tests: they spawn real OS processes and TCP sockets on loopback only.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "p2p_stress.py"
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"


def _run(scenario: str, extra: list[str] | None = None) -> dict:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONPATH"] = str(ROOT / "src")
    python = str(VENV_PY) if VENV_PY.exists() else sys.executable
    argv = [python, str(SCRIPT), "--scenario", scenario]
    if extra:
        argv.extend(extra)
    proc = subprocess.run(
        argv, capture_output=True, text=True,
        timeout=90, env=env, cwd=str(ROOT),
    )
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        raise AssertionError(
            f"scenario {scenario!r} produced non-JSON output "
            f"(rc={proc.returncode}):\nstdout={proc.stdout[-2000:]}\n"
            f"stderr={proc.stderr[-2000:]}")


def test_p2p_normal_consensus():
    report = _run("normal")
    assert report["passed"] is True, report
    assert all(h >= 5 for h in report["heights"]), report
    assert len(report["heights"]) == 4, report


def test_p2p_partition_no_fork():
    report = _run("partition", ["--partition-seconds", "3"])
    heights = report["heights"]
    assert len(heights) == 4, report
    # Heights may differ while lagging nodes catch up, but the run must not
    # report a fork, and every committed node must share one canonical chain.
    assert report["passed"] is True, report
    assert "FORK" not in report.get("notes", ""), report
