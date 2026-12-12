"""Offline unit tests for the job-bundle training probe's local file handling.

No network, no training: only the atomic cache-write helpers used by
``scripts/job_bundle_train_probe.py --offline-slice``.
"""
from __future__ import annotations

import hashlib

import pytest

from scripts import job_bundle_train_probe as probe

CONFIG = {
    "context": 64, "n_layer": 1, "n_head": 2, "d_model": 64,
    "d_ff": 128, "batch": 4, "eval_batch": 4, "lr": 0.01,
    "weight_decay": 0.0, "seed": 20261212, "precision": "float32",
}


def _names(directory):
    return sorted(path.name for path in directory.iterdir())


def test_atomic_write_bytes_replaces_target_without_leftovers(tmp_path):
    target = tmp_path / "slice.bin"
    target.write_bytes(b"old")

    probe.atomic_write_bytes(target, b"new")

    assert target.read_bytes() == b"new"
    assert _names(tmp_path) == ["slice.bin"]


def test_atomic_write_bytes_keeps_target_and_cleans_temp_on_failure(
        tmp_path, monkeypatch):
    target = tmp_path / "slice.bin"
    target.write_bytes(b"old")

    def denied_replace(_temporary, _destination):
        raise PermissionError("replace denied")

    monkeypatch.setattr(probe, "atomic_replace", denied_replace)

    with pytest.raises(PermissionError):
        probe.atomic_write_bytes(target, b"new")

    assert target.read_bytes() == b"old"
    assert _names(tmp_path) == ["slice.bin"]


def test_build_job_offline_slice_is_written_atomically(tmp_path, monkeypatch):
    raw = b"the quick brown fox jumps over the lazy dog\n" * 64
    expected = hashlib.sha256(raw).hexdigest()
    offline = tmp_path / "offline.txt"
    offline.write_bytes(raw)
    cache = tmp_path / "index-cache"
    calls = []
    real_write = probe.atomic_write_bytes

    def recording(path, data):
        calls.append((path, data))
        real_write(path, data)

    monkeypatch.setattr(probe, "atomic_write_bytes", recording)

    job = probe.build_job(
        0, 0, len(raw), cache, CONFIG, "config-digest", offline_slice=offline)

    target = cache / f"{expected}.bin"
    assert job["slice_sha256"] == expected
    assert job["byte_start"] == 0
    assert job["byte_length"] == len(raw)
    assert job["slice_path"] == str(target)
    assert target.read_bytes() == raw
    assert calls == [(target, raw)]
    assert _names(cache) == [f"{expected}.bin"]


def test_stage_worker_slice_writes_once_and_is_idempotent(tmp_path, monkeypatch):
    raw = b"worker cache slice bytes"
    expected = hashlib.sha256(raw).hexdigest()
    slice_path = tmp_path / "index-cache" / f"{expected}.bin"
    slice_path.parent.mkdir()
    slice_path.write_bytes(raw)
    worker_cache = tmp_path / "worker-cache"
    calls = []
    real_write = probe.atomic_write_bytes

    def recording(path, data):
        calls.append((path, data))
        real_write(path, data)

    monkeypatch.setattr(probe, "atomic_write_bytes", recording)
    job = {"slice_sha256": expected, "slice_path": str(slice_path)}

    first = probe.stage_worker_slice(job, worker_cache)
    second = probe.stage_worker_slice(job, worker_cache)

    assert first == second == worker_cache / f"{expected}.bin"
    assert first.read_bytes() == raw
    assert calls == [(first, raw)]
    assert _names(worker_cache) == [f"{expected}.bin"]
