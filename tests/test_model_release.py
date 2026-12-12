"""Verify that the published research checkpoint stays self-consistent."""
from __future__ import annotations

import json
import pathlib
import shutil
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


def test_release_verifies_after_lf_checkout(tmp_path) -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    source = root / "release" / "yuki-genesis-0.1-research"
    target = tmp_path / "release"
    shutil.copytree(source, target)
    for name in ("manifest.json", "MODEL_CARD.md", "LICENSE", "NOTICE.md",
                 "README.md", "checksums.txt", "release.sha256"):
        path = target / name
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    result = subprocess.run(
        [sys.executable, "-B", str(root / "scripts" / "verify_model_release.py"),
         str(target)],
        cwd=root, capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["verified"] is True
