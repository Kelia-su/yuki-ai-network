"""Unit tests for the multi-process GPU worker pool (dry-run only).

These tests never import torch and never touch a GPU. They exercise the real
``spawn`` parent/worker path with two workers and four one-step jobs, then check
determinism across runs, cache-marker accounting, duplicate/unsafe/malformed
bundle rejection, the result-file contract and the summary shape.

Process count is kept deliberately small: the success-path fixtures run the
CLI twice (two workers each), and every rejection test fails validation before
any worker process is started.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "gpu_worker_pool.py"

SUMMARY_FIELDS = {
    "workers",
    "jobs",
    "seconds",
    "throughput_jobs_per_s",
    "results",
    "cache_hits",
    "utilization_samples",
}

RESULT_FIELDS = {
    "job_id",
    "worker",
    "device",
    "slice_sha256",
    "input_sha256",
    "result_digest",
    "result",
    "seconds",
}


def _load_module():
    spec = importlib.util.spec_from_file_location("gpu_worker_pool", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pool = _load_module()


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sample_job(index: int = 0) -> dict:
    return {
        "job_id": f"job-{index:03d}",
        "slice_sha256": _sha256(f"slice-{index}"),
        "input_sha256": _sha256(f"input-{index}"),
        "steps": 1,
        "width": 8,
        "batch": 2,
        "seed": index,
    }


def _sample_bundle(jobs: int = 4) -> dict:
    return {
        "bundle_id": "unit-test-bundle",
        "jobs": [_sample_job(index) for index in range(jobs)],
    }


def _write_bundle(directory: Path, bundle: dict) -> Path:
    path = directory / "bundle.json"
    path.write_text(json.dumps(bundle), encoding="utf-8")
    return path


def _invoke(*argv: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT), *argv],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        cwd=str(REPO_ROOT),
    )


def _run_argv(bundle: Path, cache_dir: Path, out_dir: Path) -> list[str]:
    return [
        "run",
        "--dry-run",
        "--workers", "2",
        "--gpu", "0",
        "--bundle", str(bundle),
        "--cache-dir", str(cache_dir),
        "--device", "cpu",
        "--out", str(out_dir),
    ]


@pytest.fixture(scope="module")
def run_root(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("gpu-pool")


@pytest.fixture(scope="module")
def first_run(run_root: Path) -> dict:
    bundle_data = _sample_bundle()
    bundle_path = _write_bundle(run_root, bundle_data)
    cache_dir = run_root / "cache"
    out_dir = run_root / "out-1"
    completed = _invoke(*_run_argv(bundle_path, cache_dir, out_dir))
    assert completed.returncode == 0, (
        f"first dry-run failed ({completed.returncode}): {completed.stderr}")
    return {
        "bundle_data": bundle_data,
        "bundle_path": bundle_path,
        "cache_dir": cache_dir,
        "out_dir": out_dir,
        "summary": json.loads(completed.stdout),
    }


@pytest.fixture(scope="module")
def second_run(first_run: dict, run_root: Path) -> dict:
    out_dir = run_root / "out-2"
    completed = _invoke(
        *_run_argv(first_run["bundle_path"], first_run["cache_dir"], out_dir))
    assert completed.returncode == 0, (
        f"second dry-run failed ({completed.returncode}): {completed.stderr}")
    return {"out_dir": out_dir, "summary": json.loads(completed.stdout)}


def _read_result(out_dir: Path, job_id: str) -> dict:
    return json.loads(
        (out_dir / "results" / f"{job_id}.json").read_text(encoding="utf-8"))


# --- success path -----------------------------------------------------------


def test_dry_run_two_workers_four_jobs_all_unique(first_run):
    bundle = first_run["bundle_data"]
    out_dir = first_run["out_dir"]
    payloads = [_read_result(out_dir, job["job_id"]) for job in bundle["jobs"]]

    assert len(payloads) == 4
    assert len({payload["job_id"] for payload in payloads}) == 4
    assert len({payload["result_digest"] for payload in payloads}) == 4
    assert sorted(payload["job_id"] for payload in payloads) == [
        job["job_id"] for job in bundle["jobs"]]

    for job, payload in zip(bundle["jobs"], payloads):
        assert RESULT_FIELDS <= set(payload)
        assert payload["job_id"] == job["job_id"]
        assert payload["slice_sha256"] == job["slice_sha256"]
        assert payload["input_sha256"] == job["input_sha256"]
        assert payload["device"] == "cpu"
        assert 0 <= payload["worker"] < 2
        assert payload["result_digest"] == pool.result_digest(payload["result"])
        assert isinstance(payload["result"], list)
        assert len(payload["result"]) == job["width"]
        assert payload["seconds"] >= 0

    summary = first_run["summary"]
    assert summary["workers"] == 2
    assert summary["jobs"] == 4
    assert summary["results"] == 4


def test_rerun_result_digests_are_stable(first_run, second_run):
    for job in first_run["bundle_data"]["jobs"]:
        first = _read_result(first_run["out_dir"], job["job_id"])
        second = _read_result(second_run["out_dir"], job["job_id"])
        assert first["result_digest"] == second["result_digest"]
        assert first["result"] == second["result"]


def test_cache_markers_and_second_run_cache_hits(first_run, second_run):
    assert first_run["summary"]["cache_hits"] == 0
    assert second_run["summary"]["cache_hits"] == 4 > 0

    markers = sorted(first_run["cache_dir"].glob("*.marker"))
    expected = {
        job["slice_sha256"] + ".marker"
        for job in first_run["bundle_data"]["jobs"]}
    assert {marker.name for marker in markers} == expected


def test_summary_structure(first_run):
    summary = first_run["summary"]
    assert set(summary) == SUMMARY_FIELDS
    assert isinstance(summary["workers"], int)
    assert isinstance(summary["jobs"], int)
    assert isinstance(summary["results"], int)
    assert isinstance(summary["cache_hits"], int)
    assert isinstance(summary["utilization_samples"], int)
    assert isinstance(summary["seconds"], (int, float))
    assert isinstance(summary["throughput_jobs_per_s"], (int, float))
    assert summary["seconds"] >= 0
    assert summary["throughput_jobs_per_s"] > 0
    # --monitor was not requested, so there is no utilization JSONL.
    assert summary["utilization_samples"] == 0


# --- bundle rejection -------------------------------------------------------


def test_duplicate_job_id_rejected(tmp_path, capsys):
    bundle = _sample_bundle()
    bundle["jobs"][1]["job_id"] = bundle["jobs"][0]["job_id"]
    bundle_path = _write_bundle(tmp_path, bundle)

    with pytest.raises(pool.BundleError, match="duplicate job_id"):
        pool.validate_bundle(bundle)

    code = pool.main([
        "run",
        "--dry-run",
        "--workers", "2",
        "--bundle", str(bundle_path),
        "--cache-dir", str(tmp_path / "cache"),
        "--out", str(tmp_path / "out"),
    ])
    assert code == 2
    assert "duplicate job_id" in capsys.readouterr().err


@pytest.mark.parametrize("job_id", [
    "",
    ".hidden",
    "..",
    "../escape",
    "a/b",
    "a\\b",
    "job id",
    "job\nid",
    "job.",
    "CON",
    "con",
    "LPT1",
    "x" * 129,
])
def test_unsafe_job_id_rejected(job_id):
    bundle = _sample_bundle(jobs=1)
    bundle["jobs"][0]["job_id"] = job_id
    with pytest.raises(pool.BundleError):
        pool.validate_bundle(bundle)


def test_missing_bundle_rejected(tmp_path, capsys):
    code = pool.main([
        "run",
        "--dry-run",
        "--workers", "1",
        "--bundle", str(tmp_path / "does-not-exist.json"),
        "--cache-dir", str(tmp_path / "cache"),
        "--out", str(tmp_path / "out"),
    ])
    assert code == 2
    assert "bundle" in capsys.readouterr().err.lower()


@pytest.mark.parametrize("payload", [
    "not json at all",
    json.dumps([1, 2, 3]),
    json.dumps({}),
    json.dumps({"bundle_id": "b"}),
    json.dumps({"bundle_id": "b", "jobs": []}),
    json.dumps({"bundle_id": "b", "jobs": "nope"}),
    json.dumps({"bundle_id": "", "jobs": [_sample_job()]}),
    json.dumps({"bundle_id": "b", "jobs": [{"job_id": "j"}]}),
    json.dumps({"bundle_id": "b", "jobs": [
        {**_sample_job(), "steps": 0}]}),
    json.dumps({"bundle_id": "b", "jobs": [
        {**_sample_job(), "width": "8"}]}),
    json.dumps({"bundle_id": "b", "jobs": [
        {**_sample_job(), "slice_sha256": ""}]}),
    json.dumps({"bundle_id": "b", "jobs": [
        {**_sample_job(), "result": [1.0, "x"]}]}),
    json.dumps({"bundle_id": "b", "jobs": [
        {**_sample_job(), "result": []}]}),
])
def test_malformed_bundle_rejected(tmp_path, payload):
    path = tmp_path / "bundle.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(pool.BundleError):
        pool.validate_bundle(pool.load_bundle(path))


def test_utf8_bom_bundle_is_accepted(tmp_path):
    path = tmp_path / "bundle.json"
    path.write_text(
        "\ufeff" + json.dumps(_sample_bundle(jobs=1)), encoding="utf-8")
    normalized = pool.validate_bundle(pool.load_bundle(path))
    assert normalized["bundle_id"] == "unit-test-bundle"
    assert len(normalized["jobs"]) == 1


def test_malformed_bundle_cli_returns_2(tmp_path, capsys):
    path = tmp_path / "bundle.json"
    path.write_text("{broken json", encoding="utf-8")
    code = pool.main([
        "run",
        "--dry-run",
        "--workers", "1",
        "--bundle", str(path),
        "--cache-dir", str(tmp_path / "cache"),
        "--out", str(tmp_path / "out"),
    ])
    assert code == 2
    assert "not valid JSON" in capsys.readouterr().err


# --- result comparison helpers and monitor resilience -----------------------


def test_bundle_declared_expected_result_is_accepted():
    job = _sample_job()
    expected = pool.dry_run_result(job)
    assert expected == pool.dry_run_result(job)  # no RNG: deterministic
    normalized = pool.validate_bundle(
        {"bundle_id": "b", "jobs": [{**job, "result": expected}]})
    assert normalized["jobs"][0]["result"] == expected
    assert pool._results_match(expected, expected, 1e-9)
    assert not pool._results_match(expected, expected[:-1], 1e-9)
    assert not pool._results_match(1.0, expected, 1e-9)


def test_monitor_missing_nvidia_smi_writes_error_record(tmp_path, monkeypatch):
    def raise_missing(*_args, **_kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(pool.subprocess, "run", raise_missing)
    monitor = pool._Monitor(tmp_path, "0")
    monitor._sample_once()

    assert monitor.samples == 0
    lines = (tmp_path / "gpu-utilization.jsonl").read_text(
        encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert "error" in record
    assert "nvidia-smi" in record["error"]
