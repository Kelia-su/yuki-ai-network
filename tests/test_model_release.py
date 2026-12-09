"""Verify that the published research checkpoint stays self-consistent."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys


def test_research_model_release_verifies() -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    release = root / "release" / "yuki-genesis-0.1-research"
    verifier = root / "scripts" / "verify_model_release.py"
    result = subprocess.run(
        [sys.executable, "-B", str(verifier), str(release)],
        cwd=root, capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["verified"] is True
    assert payload["release"] == "yuki-genesis-0.1-research"
    assert payload["step"] == 10752
