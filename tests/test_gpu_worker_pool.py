"""Unit tests for the multi-process GPU worker pool.

The dry-run tests never import torch and never touch a GPU. They exercise the
real ``spawn`` parent/worker path with two workers and four one-step jobs, then
check determinism across runs, cache-marker accounting, duplicate/unsafe/
malformed bundle rejection, the result-file contract and the summary shape.

The real-backend tests stay torch/network-free through three seams: bundle
validation only imports ``yuki.text_lm`` (numpy, no torch), the evidence reader
works on plain bytes, and ``_WorkerRuntime``/``_worker_main`` accept an
injected ``real_runner`` so the digest-only/include-evidence result plumbing and
the parent-side evidence verification run against fakes.

Process count is kept deliberately small: the success-path fixtures run the
CLI twice (two workers each), and every rejection test fails validation before
any worker process is started.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import queue as queue_module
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

# --- real backend: helpers --------------------------------------------------


_SMALL_CONFIG = {
    "context": 8,
    "n_layer": 1,
    "n_head": 1,
    "d_model": 8,
    "d_ff": 8,
    "batch": 1,
    "eval_batch": 1,
    "lr": 1e-3,
    "weight_decay": 0.0,
    "seed": 7,
    "precision": "float32",
}


def _sample_real_job(index: int = 0) -> dict:
    """A real-mode job: the legacy dry-run fields plus locator/assignment."""
    job = _sample_job(index)
    slice_sha256 = _sha256(f"slice-{index}")
    job.update({
        "slice_sha256": slice_sha256,
        "source_url": f"https://example.org/dataset-{index}.bin",
        "byte_start": index * 1024,
        "byte_length": 1024,
        "baseline_path": f"cache/baseline-{index}.pt",
        "baseline_file_sha256": _sha256(f"baseline-file-{index}"),
        "baseline_weights_digest": _sha256(f"baseline-weights-{index}"),
        "assignment": {
            "task_id": f"task-{index}",
            "account_hex": "ab" * 32,
            "config": dict(_SMALL_CONFIG),
            "corpus_sha256": slice_sha256,
            "baseline_file_sha256": _sha256(f"baseline-file-{index}"),
            "baseline_weights_digest": _sha256(f"baseline-weights-{index}"),
            "start_step": 2,
            "end_step": 4,
            "device": "cpu",
            "optimizer": "adamw",
        },
    })
    return job


def _sample_real_bundle(jobs: int = 1) -> dict:
    return {
        "bundle_id": "unit-test-real-bundle",
        "jobs": [_sample_real_job(index) for index in range(jobs)],
    }


def _validated_real_job(index: int = 0) -> dict:
    """Normalised single real job, as the parent would hold it."""
    bundle = _sample_real_bundle(1)
    bundle["jobs"][0]["job_id"] = f"job-{index:03d}"
    return pool.validate_bundle(bundle, real_mode=True)["jobs"][0]


def _mutate_path(bundle: dict, path: tuple, value) -> dict:
    """Deep-copied bundle with one nested path replaced."""
    mutated = copy.deepcopy(bundle)
    target = mutated["jobs"][0]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return mutated


def _artifact(out_dir: Path, job_id: str, data: bytes,
              attempt: str = "0123456789abcdef") -> Path:
    relative = pool.artifact_relative_path(job_id, attempt)
    path = out_dir / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return relative


def _fake_real_runner(out_dir: Path, evidence: bytes = b"fake-evidence",
                      cache_hit: bool = True):
    """A torch-free runner that writes one evidence artifact per job."""

    def runner(job: dict) -> dict:
        job_id = job["job_id"]
        relative = _artifact(out_dir, job_id, evidence)
        assignment = job["assignment"]
        return {
            "assignment_digest": _sha256(f"assignment-{job_id}"),
            "evidence_sha256": _sha256_bytes(evidence),
            "delta_digest": _sha256(f"delta-{job_id}"),
            "checkpoint_sha256": _sha256(f"checkpoint-{job_id}"),
            "step": assignment["end_step"],
            "losses": [0.5] * (assignment["end_step"] - assignment["start_step"]),
            "evidence_path": relative.as_posix(),
            "cache_hit": cache_hit,
        }

    return runner


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parser_argv(bundle: Path, cache: Path, out: Path,
                 *extra: str) -> list[str]:
    return [
        "run",
        "--workers", "1",
        "--bundle", str(bundle),
        "--cache-dir", str(cache),
        "--device", "cpu",
        "--out", str(out),
        *extra,
    ]


# --- real backend: bundle validation ----------------------------------------


def test_real_bundle_validation_accepts_and_normalises():
    bundle = _sample_real_bundle(2)
    job = bundle["jobs"][0]
    job["slice_sha256"] = job["slice_sha256"].upper()
    job["assignment"]["corpus_sha256"] = (
        job["assignment"]["corpus_sha256"].upper())
    job["assignment"]["account_hex"] = "CD" * 32
    job["assignment"]["unknown_extra"] = "ignored"

    normalized = pool.validate_bundle(bundle, real_mode=True)
    real_job = normalized["jobs"][0]

    assert real_job["source_url"] == "https://example.org/dataset-0.bin"
    assert real_job["byte_start"] == 0
    assert real_job["byte_length"] == 1024
    assert real_job["baseline_path"] == "cache/baseline-0.pt"
    assert real_job["slice_sha256"] == job["slice_sha256"].lower()
    assert real_job["baseline_file_sha256"] == job["baseline_file_sha256"]
    assert real_job["baseline_weights_digest"] == job["baseline_weights_digest"]

    assignment = real_job["assignment"]
    assert assignment["corpus_sha256"] == real_job["slice_sha256"]
    assert assignment["account_hex"] == "cd" * 32
    assert assignment["start_step"] == 2
    assert assignment["end_step"] == 4
    assert assignment["device"] == "cpu"
    assert assignment["optimizer"] == "adamw"
    assert "unknown_extra" not in assignment
    # TrainingConfig.from_dict fills validated defaults and coerces numbers.
    assert assignment["config"]["context"] == 8
    assert assignment["config"]["precision"] == "float32"
    assert assignment["config"]["dropout"] == 0.0
    # Core fields always present; execution-mode and DiLoCo fields
    # are included only when non-default, so test a subset.
    assert {
        "context", "n_layer", "n_head", "d_model", "d_ff", "dropout",
        "batch", "lr", "weight_decay", "seed", "precision",
        "train_fraction", "val_fraction", "eval_batch",
    }.issubset(set(assignment["config"]))


def test_real_mode_accepts_compact_job_and_derives_legacy_fields():
    """A probe-shaped real bundle needs only the real-mode schema."""
    bundle = {"bundle_id": "compact-real", "jobs": [_sample_real_job(0)]}
    for field in ("input_sha256", "steps", "width", "batch", "seed"):
        del bundle["jobs"][0][field]

    with pytest.raises(pool.BundleError, match="missing required field"):
        pool.validate_bundle(bundle)  # dry-run still requires the compact set

    job = pool.validate_bundle(bundle, real_mode=True)["jobs"][0]
    assert job["steps"] == 2  # assignment end_step - start_step
    assert job["width"] == _SMALL_CONFIG["d_model"]
    assert job["batch"] == _SMALL_CONFIG["batch"]
    assert job["seed"] == _SMALL_CONFIG["seed"]
    assert job["input_sha256"] == pool.sha256_hex(
        pool._canonical_json_bytes(job["assignment"]))


@pytest.mark.parametrize(("field", "value", "message"), [
    ("steps", 0, "steps must be between"),
    ("steps", True, "steps must be an integer"),
    ("width", "8", "width must be an integer"),
    ("batch", 0, "batch must be between"),
    ("seed", -1, "seed must be between"),
    ("input_sha256", "", "non-empty string"),
])
def test_real_mode_still_validates_legacy_fields_when_present(field, value,
                                                              message):
    bundle = _mutate_path(_sample_real_bundle(1), (field,), value)
    with pytest.raises(pool.BundleError, match=message):
        pool.validate_bundle(bundle, real_mode=True)


def test_real_fields_are_ignored_in_dry_run():
    bundle = _sample_real_bundle(1)
    dry_run_job = pool.validate_bundle(bundle)["jobs"][0]
    assert "source_url" not in dry_run_job
    assert "assignment" not in dry_run_job
    assert "baseline_path" not in dry_run_job

    compact = {
        "bundle_id": "compact",
        "jobs": [{
            key: bundle["jobs"][0][key]
            for key in ("job_id", "slice_sha256", "input_sha256",
                        "steps", "width", "batch", "seed")
        }],
    }
    assert pool.validate_bundle(compact)["jobs"][0]["job_id"] == "job-000"


@pytest.mark.parametrize("field", [
    "source_url",
    "byte_start",
    "byte_length",
    "baseline_path",
    "baseline_file_sha256",
    "baseline_weights_digest",
    "assignment",
])
def test_real_mode_requires_locator_fields(field):
    bundle = _sample_real_bundle(1)
    del bundle["jobs"][0][field]
    with pytest.raises(pool.BundleError,
                       match="missing required real-mode field"):
        pool.validate_bundle(bundle, real_mode=True)
    # The legacy dry-run schema does not need any of these fields.
    assert pool.validate_bundle(bundle)["jobs"][0]["job_id"] == "job-000"


@pytest.mark.parametrize("field", list(pool.ASSIGNMENT_REQUIRED_FIELDS))
def test_real_mode_requires_assignment_fields(field):
    bundle = _sample_real_bundle(1)
    del bundle["jobs"][0]["assignment"][field]
    with pytest.raises(pool.BundleError,
                       match="assignment is missing required field"):
        pool.validate_bundle(bundle, real_mode=True)


@pytest.mark.parametrize(("path", "value", "message"), [
    (("source_url",), "http://example.org/data.bin", "https scheme"),
    (("source_url",), "https://user:pw@example.org/data.bin", "userinfo"),
    (("source_url",), "https://example.org/data.bin#frag", "fragment"),
    (("source_url",), "https://example.org:8443/data.bin", "port 443"),
    (("byte_start",), -1, "byte_start must be between"),
    (("byte_length",), 0, "byte_length must be between"),
    (("byte_length",), pool.MAX_SLICE_BYTES + 1,
     "byte_length must be between"),
    (("baseline_path",), "", "non-empty"),
    (("baseline_file_sha256",), "not-a-digest", "64 hexadecimal"),
    (("baseline_weights_digest",), "a" * 63, "64 hexadecimal"),
    (("assignment",), "not-an-object", "assignment must be a JSON object"),
    (("assignment", "task_id"), "", "non-empty"),
    (("assignment", "account_hex"), "zz" * 32, "64 hexadecimal"),
    (("assignment", "config"), "not-an-object",
     "config must be a JSON object"),
    (("assignment", "config", "unknown_key"), 1,
     "not a valid TrainingConfig"),
    (("assignment", "config", "lr"), 0.0, "not a valid TrainingConfig"),
    (("assignment", "corpus_sha256"), _sha256("other-slice"),
     "does not match the job slice_sha256"),
    (("assignment", "baseline_file_sha256"), _sha256("other-file"),
     "does not match the job baseline_file_sha256"),
    (("assignment", "baseline_weights_digest"), _sha256("other-weights"),
     "does not match the job baseline_weights_digest"),
    (("assignment", "start_step"), -1, "start_step must be between"),
    (("assignment", "end_step"), 0, "end_step must be between"),
    (("assignment", "device"), "tpu", "device must be 'cpu' or 'cuda'"),
    (("assignment", "optimizer"), "sgd", "optimizer must be 'adamw'"),
])
def test_real_mode_rejects_invalid_fields(path, value, message):
    bundle = _mutate_path(_sample_real_bundle(1), path, value)
    with pytest.raises(pool.BundleError, match=message):
        pool.validate_bundle(bundle, real_mode=True)


def test_real_mode_rejects_bad_step_range_and_long_segment():
    bundle = _mutate_path(_sample_real_bundle(1), ("assignment", "end_step"), 2)
    with pytest.raises(pool.BundleError,
                       match="end_step must be greater than start_step"):
        pool.validate_bundle(bundle, real_mode=True)

    too_long = _sample_real_bundle(1)
    too_long["jobs"][0]["assignment"]["start_step"] = 0
    too_long["jobs"][0]["assignment"]["end_step"] = 10_000
    with pytest.raises(pool.BundleError, match="exceeds the replayable maximum"):
        pool.validate_bundle(too_long, real_mode=True)


def test_real_mode_run_arguments_and_cli_rejections(tmp_path, capsys):
    # --real-backend and --dry-run are mutually exclusive.
    code = pool.main(_parser_argv(
        tmp_path / "bundle.json", tmp_path / "cache", tmp_path / "out",
        "--dry-run", "--real-backend", "--allow-hosts", "example.org"))
    assert code == 2
    assert "mutually exclusive" in capsys.readouterr().err

    # Real mode needs an explicit host allowlist before any bundle is read.
    real_bundle = _write_bundle(tmp_path, _sample_real_bundle(1))
    code = pool.main(_parser_argv(
        real_bundle, tmp_path / "cache", tmp_path / "out", "--real-backend"))
    assert code == 2
    assert "--allow-hosts" in capsys.readouterr().err

    # A legacy dry-run bundle is accepted by --dry-run but rejected for real.
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    legacy = _write_bundle(legacy_dir, _sample_bundle(1))
    code = pool.main(_parser_argv(
        legacy, tmp_path / "cache", tmp_path / "out",
        "--real-backend", "--allow-hosts", "example.org"))
    assert code == 2
    assert "real-mode field" in capsys.readouterr().err


def test_real_mode_rejects_device_mismatch(tmp_path, capsys):
    bundle = _sample_real_bundle(1)
    bundle["jobs"][0]["assignment"]["device"] = "cuda"
    path = _write_bundle(tmp_path, bundle)
    code = pool.main(_parser_argv(
        path, tmp_path / "cache", tmp_path / "out",
        "--real-backend", "--allow-hosts", "example.org", "--device", "cpu"))
    assert code == 2
    assert "does not match --device" in capsys.readouterr().err


def test_backend_flag_resolution():
    def namespace(**kwargs):
        import argparse
        return argparse.Namespace(**kwargs)

    assert pool._resolve_dry_run(
        namespace(dry_run=False, real_backend=False, backend=None)) is False
    assert pool._resolve_dry_run(
        namespace(dry_run=True, real_backend=False, backend=None)) is True
    assert pool._resolve_dry_run(
        namespace(dry_run=False, real_backend=True, backend=None)) is False
    assert pool._resolve_dry_run(
        namespace(dry_run=False, real_backend=False, backend="dry-run")) is True
    assert pool._resolve_dry_run(
        namespace(dry_run=False, real_backend=False, backend="real")) is False
    with pytest.raises(pool.BundleError, match="mutually exclusive"):
        pool._resolve_dry_run(
            namespace(dry_run=True, real_backend=True, backend=None))

    parser = pool.build_parser()
    args = parser.parse_args([
        "run", "--backend", "real", "--allow-hosts", "example.org",
        "--include-evidence", "--bundle", "b.json",
        "--cache-dir", "c", "--out", "o",
    ])
    assert args.real_backend is False
    assert args.include_evidence is True
    assert pool._resolve_dry_run(args) is False


def test_parse_allow_hosts():
    assert pool._parse_allow_hosts(None) == ()
    assert pool._parse_allow_hosts(" Example.ORG, .cdn.example.org ,example.org") \
        == ("example.org", ".cdn.example.org")
    for bad in ("", ",", "example.org,,other.org", "example.org/path",
                "http://example.org", "example org"):
        with pytest.raises(pool.BundleError):
            pool._parse_allow_hosts(bad)


# --- real backend: on-demand evidence transfer ------------------------------


def _evidence_result(relative: Path, data: bytes, **extra) -> dict:
    result = {
        "evidence_sha256": _sha256_bytes(data),
        "evidence_path": relative.as_posix(),
    }
    result.update(extra)
    return result


def test_load_evidence_reads_and_verifies_artifact(tmp_path):
    out_dir = tmp_path / "out"
    data = b"real-evidence-bytes"
    relative = _artifact(out_dir, "job-000", data)

    assert pool.load_evidence(
        _evidence_result(relative, data), out_dir=out_dir) == data
    # The full result-file payload is accepted too (nested result unwrapped).
    assert pool.load_evidence(
        {"job_id": "job-000",
         "result": _evidence_result(relative, data)},
        out_dir=out_dir) == data
    # An absolute path inside out/artifacts is accepted.
    absolute = out_dir / relative
    assert pool.load_evidence(
        {"evidence_sha256": _sha256_bytes(data),
         "evidence_path": str(absolute)},
        out_dir=out_dir) == data


def test_load_evidence_rejects_tamper_missing_and_bad_digests(tmp_path):
    out_dir = tmp_path / "out"
    data = b"evidence-bytes"
    relative = _artifact(out_dir, "job-000", data)
    result = _evidence_result(relative, data)

    tampered = dict(result, evidence_sha256=_sha256_bytes(b"other-bytes"))
    with pytest.raises(pool.PoolRunError, match="does not match evidence_sha256"):
        pool.load_evidence(tampered, out_dir=out_dir)

    (out_dir / relative).write_bytes(b"tampered")
    with pytest.raises(pool.PoolRunError, match="does not match evidence_sha256"):
        pool.load_evidence(result, out_dir=out_dir)

    (out_dir / relative).unlink()
    with pytest.raises(pool.PoolRunError, match="missing"):
        pool.load_evidence(result, out_dir=out_dir)

    for bad_digest in ("xyz", "", 123):
        with pytest.raises(pool.PoolRunError):
            pool.load_evidence(
                {"evidence_sha256": bad_digest,
                 "evidence_path": relative.as_posix()},
                out_dir=out_dir)

    with pytest.raises(pool.PoolRunError, match="no evidence_path"):
        pool.load_evidence({"evidence_sha256": _sha256_bytes(data)},
                           out_dir=out_dir)


def test_load_evidence_rejects_path_traversal(tmp_path):
    out_dir = tmp_path / "out"
    artifact_data = b"evidence"
    _artifact(out_dir, "job-000", artifact_data)
    digest = _sha256_bytes(artifact_data)
    outside = tmp_path / "outside.bin"
    outside.write_bytes(artifact_data)

    bad_paths = [
        "../outside.bin",
        "../../outside.bin",
        "artifacts/../outside.bin",
        str(outside),
        "evil\x00.bin",
    ]
    for bad_path in bad_paths:
        with pytest.raises(pool.PoolRunError):
            pool.load_evidence(
                {"evidence_sha256": digest, "evidence_path": bad_path},
                out_dir=out_dir)
        with pytest.raises(pool.PoolRunError):
            pool.load_evidence(
                {"evidence_sha256": digest, "evidence_path": bad_path,
                 "evidence_b64": base64.b64encode(artifact_data).decode()},
                out_dir=out_dir)

    # A relative path needs the pool out directory; without it the helper must
    # refuse rather than guess a base directory.
    with pytest.raises(pool.PoolRunError, match="out directory"):
        pool.load_evidence({
            "evidence_sha256": digest,
            "evidence_path": "artifacts/job-000/evidence.bin",
        })


def test_load_evidence_embedded_mode(tmp_path):
    out_dir = tmp_path / "out"
    data = b"embedded-evidence"
    relative = _artifact(out_dir, "job-000", data)
    encoded = base64.b64encode(data).decode("ascii")
    result = {"evidence_sha256": _sha256_bytes(data),
              "evidence_path": relative.as_posix(),
              "evidence_b64": encoded}

    assert pool.load_evidence(result, out_dir=out_dir) == data
    # Embedded bytes are self-contained; the artifact is not required.
    assert pool.load_evidence(
        {"evidence_sha256": _sha256_bytes(data),
         "evidence_b64": encoded}) == data

    tampered = dict(result, evidence_b64=base64.b64encode(b"other").decode())
    with pytest.raises(pool.PoolRunError, match="embedded evidence"):
        pool.load_evidence(tampered, out_dir=out_dir)

    # A tampered artifact is detected even when the embedded bytes are valid.
    (out_dir / relative).write_bytes(b"tampered-artifact")
    with pytest.raises(pool.PoolRunError, match="does not match the embedded"):
        pool.load_evidence(result, out_dir=out_dir)

    invalid = dict(result, evidence_b64="not base64 !!!")
    with pytest.raises(pool.PoolRunError, match="not valid base64"):
        pool.load_evidence(invalid, out_dir=out_dir)

    with pytest.raises(pool.PoolRunError, match="evidence_b64"):
        pool.load_evidence(dict(result, evidence_b64=123), out_dir=out_dir)


# --- real backend: injectable runner and parent verification ---------------


def test_injected_real_runner_digest_only(tmp_path, monkeypatch):
    job = _validated_real_job()
    out_dir = tmp_path / "out"

    def no_torch():
        raise AssertionError("the injected real runner must not import torch")

    def no_yuki():
        raise AssertionError("the injected real runner must not import yuki")

    monkeypatch.setattr(pool, "_import_torch", no_torch)
    monkeypatch.setattr(pool, "_import_yuki_modules", no_yuki)

    evidence = b"injected-evidence"
    runtime = pool._WorkerRuntime(
        dry_run=False,
        requested_device="cpu",
        cache_dir=tmp_path / "cache",
        worker_name="worker-0",
        real_runner=_fake_real_runner(out_dir, evidence),
        out_dir=out_dir,
    )
    result, cache_hit = runtime.execute(job)

    assert cache_hit is True
    assert runtime.device == "cpu"
    assert set(result) == set(pool.REAL_RESULT_REQUIRED_FIELDS)
    assert "evidence_b64" not in result
    assert result["assignment_digest"] == _sha256(f"assignment-{job['job_id']}")
    assert result["evidence_sha256"] == _sha256_bytes(evidence)
    assert result["step"] == job["assignment"]["end_step"]
    assert result["losses"] == [0.5, 0.5]
    assert result["evidence_path"].startswith("artifacts/")
    assert result["evidence_path"] == "artifacts/job-000/0123456789abcdef.bin"
    assert pool.result_digest(result)
    assert pool.load_evidence(result, out_dir=out_dir) == evidence


def test_injected_real_runner_include_evidence(tmp_path, monkeypatch):
    job = _validated_real_job()
    out_dir = tmp_path / "out"
    evidence = b"included-evidence-bytes"
    monkeypatch.setattr(pool, "_import_torch", lambda: pytest.fail("torch"))
    runtime = pool._WorkerRuntime(
        dry_run=False,
        requested_device="cpu",
        cache_dir=tmp_path / "cache",
        worker_name="worker-0",
        real_runner=_fake_real_runner(out_dir, evidence),
        out_dir=out_dir,
        include_evidence=True,
    )
    result, cache_hit = runtime.execute(job)

    assert cache_hit is True
    assert set(result) == set(pool.REAL_RESULT_REQUIRED_FIELDS) | {
        "evidence_b64"}
    decoded = base64.b64decode(result["evidence_b64"])
    assert decoded == evidence
    assert pool.load_evidence(result, out_dir=out_dir) == evidence


@pytest.mark.parametrize("outcome", [
    ["not", "a", "mapping"],
    {"assignment_digest": "x"},
])
def test_injected_real_runner_rejects_bad_outcomes(tmp_path, outcome):
    job = _validated_real_job()
    runtime = pool._WorkerRuntime(
        dry_run=False,
        requested_device="cpu",
        cache_dir=tmp_path / "cache",
        worker_name="worker-0",
        real_runner=lambda job: outcome,
        out_dir=tmp_path / "out",
    )
    with pytest.raises(pool.PoolRunError):
        runtime.execute(job)


def test_injected_real_runner_rejects_bad_cache_hit(tmp_path):
    job = _validated_real_job()

    for bad_cache_hit in (None, "yes", 1):
        def bad_runner(job, value=bad_cache_hit):
            result = _fake_real_runner(tmp_path / "out", cache_hit=False)(job)
            if value is None:
                del result["cache_hit"]
            else:
                result["cache_hit"] = value
            return result

        runtime = pool._WorkerRuntime(
            dry_run=False,
            requested_device="cpu",
            cache_dir=tmp_path / "cache",
            worker_name="worker-0",
            real_runner=bad_runner,
            out_dir=tmp_path / "out",
        )
        with pytest.raises(pool.PoolRunError, match="cache_hit"):
            runtime.execute(job)


def test_injected_real_runner_evidence_rules(tmp_path):
    job = _validated_real_job()
    out_dir = tmp_path / "out"
    evidence = b"evidence"
    base = _fake_real_runner(out_dir, evidence)(job)

    def runtime_with(overrides, include_evidence):
        def runner(job):
            result = dict(base)
            result.update(overrides)
            return result

        return pool._WorkerRuntime(
            dry_run=False,
            requested_device="cpu",
            cache_dir=tmp_path / "cache",
            worker_name="worker-0",
            real_runner=runner,
            out_dir=out_dir,
            include_evidence=include_evidence,
        )

    # Digest-only mode refuses a runner that already embedded evidence.
    with pytest.raises(pool.PoolRunError, match="without --include-evidence"):
        runtime_with(
            {"evidence_b64": base64.b64encode(evidence).decode()}, False
        ).execute(job)

    # Include mode refuses a result whose evidence artifact is missing.
    missing_dir = tmp_path / "missing-out"
    runtime = pool._WorkerRuntime(
        dry_run=False,
        requested_device="cpu",
        cache_dir=tmp_path / "cache",
        worker_name="worker-0",
        real_runner=lambda job: dict(base),
        out_dir=missing_dir,
        include_evidence=True,
    )
    with pytest.raises(pool.PoolRunError):
        runtime.execute(job)

    # Include mode refuses tampered embedded bytes.
    with pytest.raises(pool.PoolRunError, match="embedded evidence"):
        runtime_with(
            {"evidence_b64": base64.b64encode(b"other").decode()}, True
        ).execute(job)


def _run_fake_worker(tmp_path, *, include_evidence: bool,
                     evidence: bytes = b"worker-main-evidence",
                     cache_hit: bool = False):
    """Run one in-process fake worker and read back its result file."""
    job = _validated_real_job()
    out_dir = tmp_path / "out"
    results_dir = out_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    def fake_runner(payload_job):
        relative = _artifact(out_dir, payload_job["job_id"], evidence)
        assignment = payload_job["assignment"]
        return {
            "assignment_digest": _sha256(f"assignment-{payload_job['job_id']}"),
            "evidence_sha256": _sha256_bytes(evidence),
            "delta_digest": _sha256(f"delta-{payload_job['job_id']}"),
            "checkpoint_sha256": _sha256(f"checkpoint-{payload_job['job_id']}"),
            "step": assignment["end_step"],
            "losses": [0.5] * (
                assignment["end_step"] - assignment["start_step"]),
            "evidence_path": relative.as_posix(),
            "cache_hit": cache_hit,
        }

    config = {
        "gpu": "0",
        "device": "cpu",
        "dry_run": False,
        "cache_dir": str(tmp_path / "cache"),
        "results_dir": str(results_dir),
        "out_dir": str(out_dir),
        "allow_hosts": ["example.org"],
        "include_evidence": include_evidence,
        "real_runner": fake_runner,
    }
    job_queue = queue_module.Queue()
    report_queue = queue_module.Queue()
    job_queue.put(job)
    job_queue.put(None)
    pool._worker_main(0, job_queue, report_queue, config)
    receipts = []
    while not report_queue.empty():
        receipts.append(report_queue.get())
    reports = {receipt["job_id"]: receipt for receipt in receipts}
    payload = json.loads(
        (results_dir / f"{job['job_id']}.json").read_text(encoding="utf-8"))
    return job, out_dir, results_dir, reports, payload


def test_worker_main_real_metadata_digest_only_and_parent_verify(tmp_path):
    job, out_dir, results_dir, reports, payload = _run_fake_worker(
        tmp_path, include_evidence=False)

    assert payload["format"] == pool.RESULT_FORMAT
    assert payload["cache_hit"] is False
    assert set(payload["result"]) == set(pool.REAL_RESULT_REQUIRED_FIELDS)
    assert "evidence_b64" not in payload["result"]
    assert payload["result"]["evidence_path"].startswith("artifacts/")
    assert payload["result_digest"] == pool.result_digest(payload["result"])
    assert pool.load_evidence(payload, out_dir=out_dir) \
        == b"worker-main-evidence"

    verified = pool._verify_results(
        [job], results_dir, reports, 1, dry_run=False, out_dir=out_dir)
    assert len(verified) == 1
    assert verified[0]["job_id"] == job["job_id"]
    assert reports[job["job_id"]]["cache_hit"] is False


def test_worker_main_real_metadata_include_evidence_and_parent_verify(tmp_path):
    job, out_dir, results_dir, reports, payload = _run_fake_worker(
        tmp_path, include_evidence=True, cache_hit=True)

    assert payload["cache_hit"] is True
    assert "evidence_b64" in payload["result"]
    assert base64.b64decode(payload["result"]["evidence_b64"]) \
        == b"worker-main-evidence"
    verified = pool._verify_results(
        [job], results_dir, reports, 1, dry_run=False, out_dir=out_dir)
    assert len(verified) == 1


def test_parent_verification_rejects_tampered_evidence(tmp_path):
    job, out_dir, results_dir, reports, payload = _run_fake_worker(
        tmp_path, include_evidence=False)
    artifact = out_dir / payload["result"]["evidence_path"]
    artifact.write_bytes(b"tampered-evidence")

    with pytest.raises(pool.PoolRunError,
                       match="match evidence_sha256"):
        pool._verify_results(
            [job], results_dir, reports, 1, dry_run=False, out_dir=out_dir)

    artifact.unlink()
    with pytest.raises(pool.PoolRunError, match="evidence file is missing"):
        pool._verify_results(
            [job], results_dir, reports, 1, dry_run=False, out_dir=out_dir)


def _rewrite_result(results_dir: Path, job_id: str, mutate,
                    *, recompute_digest: bool = False) -> dict:
    path = results_dir / f"{job_id}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    mutate(payload)
    if recompute_digest:
        payload["result_digest"] = pool.result_digest(payload["result"])
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return payload


@pytest.mark.parametrize(("mutation", "message"), [
    (("evidence_path", "../escape.bin"), "outside"),
    (("evidence_path", "artifacts/../../escape.bin"), "outside"),
    (("evidence_sha256", "0" * 64), "match evidence_sha256"),
    (("step", 3), "does not match the assignment end_step"),
    (("losses", [0.5]), "covers 2 steps"),
    (("assignment_digest", "xyz"), "64 hexadecimal"),
])
def test_parent_verification_rejects_bad_real_results(tmp_path, mutation,
                                                      message):
    job, out_dir, results_dir, reports, _payload = _run_fake_worker(
        tmp_path, include_evidence=False)
    field, value = mutation
    payload = _rewrite_result(
        results_dir, job["job_id"],
        lambda stored: stored["result"].__setitem__(field, value),
        recompute_digest=True)
    # A self-consistent file+receipt pair must still fail the semantic checks.
    reports[job["job_id"]]["result_digest"] = payload["result_digest"]

    with pytest.raises(pool.PoolRunError, match=message):
        pool._verify_results(
            [job], results_dir, reports, 1, dry_run=False, out_dir=out_dir)


def test_parent_verification_rejects_non_canonical_result(tmp_path):
    job, out_dir, results_dir, reports, _payload = _run_fake_worker(
        tmp_path, include_evidence=False)
    _rewrite_result(
        results_dir, job["job_id"],
        lambda stored: stored["result"].__setitem__(
            "losses", [0.5, float("nan")]))

    with pytest.raises(pool.PoolRunError, match="not canonical JSON"):
        pool._verify_results(
            [job], results_dir, reports, 1, dry_run=False, out_dir=out_dir)


def test_parent_verification_rejects_changed_digest_chain(tmp_path):
    job, out_dir, results_dir, reports, payload = _run_fake_worker(
        tmp_path, include_evidence=False)
    _rewrite_result(
        results_dir, job["job_id"],
        lambda stored: stored["result"].__setitem__(
            "checkpoint_sha256", "1" * 64))

    with pytest.raises(pool.PoolRunError,
                       match="result digest does not match"):
        pool._verify_results(
            [job], results_dir, reports, 1, dry_run=False, out_dir=out_dir)


def test_parent_verification_requires_out_dir_for_real_results(tmp_path):
    job, _out_dir, results_dir, reports, _payload = _run_fake_worker(
        tmp_path, include_evidence=False)
    with pytest.raises(pool.PoolRunError, match="output directory"):
        pool._verify_results(
            [job], results_dir, reports, 1, dry_run=False, out_dir=None)
