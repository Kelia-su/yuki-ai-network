#!/usr/bin/env python3
"""Verify a Yuki research model release without evaluating quality."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from yuki import text_lm  # noqa: E402


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


TEXT_SUFFIXES = {".json", ".md", ".txt"}
TEXT_NAMES = {"LICENSE", "NOTICE"}


def _text_variants(path: pathlib.Path) -> set[str]:
    if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in TEXT_NAMES:
        return set()
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    crlf = lf.replace(b"\n", b"\r\n")
    return {hashlib.sha256(value).hexdigest() for value in (raw, lf, crlf)}


def matches_checksum(path: pathlib.Path, expected: str) -> bool:
    if sha256(path) == expected:
        return True
    return expected in _text_variants(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("release_dir", type=pathlib.Path)
    args = parser.parse_args()
    root = args.release_dir.resolve()
    manifest_path = root / "manifest.json"
    checksums_path = root / "checksums.txt"
    if not manifest_path.is_file() or not checksums_path.is_file():
        print("release is missing manifest.json or checksums.txt", file=sys.stderr)
        return 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    declared = {}
    for line in checksums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        declared[name] = digest

    failures = []
    root_resolved = root.resolve()
    for name, expected in declared.items():
        path = (root / name).resolve()
        try:
            path.relative_to(root_resolved)
        except ValueError:
            failures.append(f"unsafe path outside release: {name}")
            continue
        if not path.is_file():
            failures.append(f"missing file: {name}")
            continue
        actual = sha256(path)
        if not matches_checksum(path, expected):
            failures.append(f"{name}: checksum {actual} != {expected}")

    model_path = root / "model.pt"
    checkpoint = manifest["checkpoint"]
    actual_model_sha = sha256(model_path)
    if actual_model_sha != checkpoint["sha256"]:
        failures.append(
            f"model.pt: manifest sha {checkpoint['sha256']} != {actual_model_sha}")
    if model_path.stat().st_size != int(checkpoint["bytes"]):
        failures.append("model.pt: size does not match manifest")

    try:
        loaded = text_lm.load_checkpoint(model_path)
    except Exception as exc:  # noqa: BLE001
        failures.append(f"checkpoint rejected: {type(exc).__name__}: {exc}")
        loaded = None
    if loaded is not None:
        if loaded.step != int(checkpoint["step"]):
            failures.append(f"checkpoint step {loaded.step} != {checkpoint['step']}")
        if loaded.config.digest() != checkpoint["config_digest"]:
            failures.append("checkpoint config digest does not match manifest")
        if loaded.payload.get("weights_digest") != checkpoint["weights_digest"]:
            failures.append("checkpoint weights digest does not match manifest")

    result = {
        "release": manifest.get("model_id"),
        "verified": not failures,
        "files": len(declared),
        "step": None if loaded is None else loaded.step,
        "failures": failures,
    }
    print(json.dumps(result, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
