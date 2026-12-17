#!/usr/bin/env python3
"""Reusable multi-process GPU worker pool for the VPS-only job-bundle design.

The VPS never trains. It publishes one small JSON job bundle (``bundle_id`` plus
a list of fixed jobs). Each GPU host runs this script, which fans that bundle
out over a fixed number of worker processes. Every worker owns one deterministic
round-robin shard, writes exactly one JSON result per job to
``<out>/results/<job_id>.json`` and sends a small receipt back to the parent.
The parent is the only component allowed to decide the run succeeded: it
validates the bundle before anything starts, guarantees that each job id is
processed exactly once, re-derives every result digest from the file that was
actually written, and prints one JSON summary.

Backends
--------

* ``--dry-run`` never imports torch and never touches a GPU. The "model" is a
  deterministic SHA-256 transform of the job descriptor, so CI and unit tests
  exercise the full parent/worker/cache/monitor machinery with a small number
  of processes.
* The real backend (the default; also selectable with ``--real-backend`` or
  ``--backend real``) fetches each job's byte range through
  :mod:`yuki.datafetch`, builds a :class:`yuki.text_work.TextWorkAssignment`
  from the bundle, and runs ``yuki.text_work.run_worker_segment`` in
  ``<out>/work/<job_id>/<attempt-uuid>``. Torch is imported only inside the
  spawned worker process, after ``CUDA_VISIBLE_DEVICES`` has been set.
* Real bundles must carry the real-mode locator/assignment fields validated by
  :func:`validate_bundle` when ``real_mode=True``: a public HTTPS
  ``source_url`` plus byte range, the worker-local ``baseline_path`` and
  baseline digests, and the fixed ``assignment`` (task id, account, config,
  corpus/baseline digests, step range, device, optimizer). The legacy compact
  fields from the dry-run contract (``input_sha256``, ``steps``, ``width``,
  ``batch``, ``seed``) stay required for ``--dry-run``; in real mode they are
  optional and derived from the assignment when omitted.
* Evidence transfer is digest-only by default: each result file records
  ``evidence_sha256`` and a relative path under ``<out>/artifacts``, and the
  bytes stay on the worker host. ``--include-evidence`` additionally embeds the
  base64 evidence bytes in the result file for tests/small jobs.
  :func:`load_evidence` is the on-demand reader: it resolves the artifact path,
  re-reads the bytes and verifies the SHA-256 instead of trusting the digest a
  worker declared.

Worker process lifecycle
------------------------

Each child is started with the ``spawn`` multiprocessing context. As its first
action the child sets ``CUDA_VISIBLE_DEVICES`` from ``--gpu``; only after that
does it import torch (the real backend reaches torch through ``text_work``),
so the process sees exactly the configured physical GPU as ``cuda:0`` and never
touches a GPU in dry-run mode. The parent pre-computes a deterministic
round-robin shard per worker before start, so job attribution, result digests
and the summary are reproducible for a given bundle and worker count.

Prefetch
--------

Each worker keeps exactly one result write in flight. After finishing a job it
hands the result file to a single background writer thread and *immediately*
pulls the next job descriptor from its queue; the writer performs the atomic
JSON write (and the receipt to the parent) while the worker is already waiting
for, or serialising, the next descriptor. This hides queue/IPC and file-write
latency behind the next job and is the shape the real backend will keep once
``run_worker_segment`` is plugged in: a multi-second CUDA segment can run while
the previous result is being flushed. Bounded lookahead (one descriptor) means
memory use stays flat regardless of bundle size.

Result file contract
--------------------

One JSON object per job with at least::

    job_id, worker, device, slice_sha256, input_sha256,
    result_digest, result, seconds

plus ``format`` and ``cache_hit``. ``result_digest`` is the SHA-256 of the
canonical JSON encoding of ``result`` (sorted keys, compact separators, no
NaN/Infinity). The parent recomputes it from the bytes on disk and cross-checks
the worker receipt, so a truncated or rewritten file is detected rather than
trusted.

In dry-run mode ``result`` is the deterministic mock vector. With the real
backend it is an object with the fields::

    assignment_digest, evidence_sha256, delta_digest, checkpoint_sha256,
    step, losses, evidence_path          # + evidence_b64 with --include-evidence

``evidence_path`` is a relative path (``artifacts/<job_id>/<attempt-uuid>.bin``)
resolved against ``--out``; the parent rejects a path that escapes
``<out>/artifacts``. The parent re-reads that file and verifies
``evidence_sha256`` rather than trusting the declared digest. The real
``result`` also carries the transient ``cache_hit`` flag in the result-file
payload (top-level), but not inside the digest-covered ``result`` value, so a
warm cache does not change ``result_digest``.

Cache markers
-------------

The parent creates ``--cache-dir``. It is slicing-cache space shared by all
workers of the host. In dry-run each worker writes an atomic marker file keyed
by ``slice_sha256`` (named after the digest when it is a 64-char hex string,
otherwise a hashed file name) and reports ``cache_hit`` when the marker already
existed. The second run over the same cache therefore reports hits without
touching the network. With the real backend the same directory is the
``datafetch`` slice cache (``<slice_sha256>.bin``); a ``cache_hit`` means a
cache file whose bytes already hash to the requested slice digest was found, so
``fetch_slice`` can return it without DNS or HTTP.

Monitor
-------

``--monitor`` starts a daemon thread that samples
``nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader``
once per second (restricted to ``--gpu``) and appends one JSON line per sample
to ``<out>/gpu-utilization.jsonl``. A missing or failing ``nvidia-smi`` becomes
an error record in the same JSONL and never aborts the run; the summary reports
only successful utilization samples.
"""
from __future__ import annotations

import argparse
import base64
import functools
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue as queue_module
import re
import subprocess
import sys
import threading
import time
import traceback
from typing import Any, Callable, Mapping
import uuid
from urllib.parse import urlsplit

#: Version tag written into internal receipts; bump only with a format change.
RESULT_FORMAT = "yuki-gpu-job-result/v1"

#: Hard limit for one run's ``--workers``.
MAX_WORKERS = 64

#: Bundle size limits so a malformed bundle cannot exhaust memory/paths.
MAX_BUNDLE_JOBS = 100_000
MAX_JOB_ID_LENGTH = 128
MAX_DIGEST_FIELD_LENGTH = 256
MAX_STEPS = 10_000_000
MAX_WIDTH = 65_536
MAX_BATCH = 4_096
MAX_URL_LENGTH = 4_096
MAX_PATH_LENGTH = 4_096
MAX_TASK_ID_LENGTH = 256
MAX_STEP_INDEX = 2**63 - 1

#: Largest slice a worker may fetch; mirrors ``datafetch.MAX_SLICE_BYTES``.
MAX_SLICE_BYTES = 64 * 1024 * 1024

#: Guard so a corrupt/hostile result cannot make the parent read forever.
MAX_EVIDENCE_BYTES = 256 * 1024 * 1024

#: Real-backend output layout, always below the ``--out`` directory.
ARTIFACTS_DIRNAME = "artifacts"
WORK_DIRNAME = "work"

#: Seconds the parent waits for all worker receipts before failing the run.
DEFAULT_RESULT_TIMEOUT = 600.0

#: GPU utilization sampling period and nvidia-smi call timeout.
MONITOR_INTERVAL_SECONDS = 1.0
MONITOR_COMMAND_TIMEOUT = 5.0

#: Fields every written result file must contain.
RESULT_REQUIRED_FIELDS = (
    "job_id",
    "worker",
    "device",
    "slice_sha256",
    "input_sha256",
    "result_digest",
    "result",
    "seconds",
)

#: Fields the digest-covered ``result`` object must contain with the real
#: backend (``evidence_b64`` is added by ``--include-evidence``).
REAL_RESULT_REQUIRED_FIELDS = (
    "assignment_digest",
    "evidence_sha256",
    "delta_digest",
    "checkpoint_sha256",
    "step",
    "losses",
    "evidence_path",
)

#: Exactly the assignment keys a real-mode bundle job must provide.
ASSIGNMENT_REQUIRED_FIELDS = (
    "task_id",
    "account_hex",
    "config",
    "corpus_sha256",
    "baseline_file_sha256",
    "baseline_weights_digest",
    "start_step",
    "end_step",
    "device",
    "optimizer",
)

#: Exactly the keys of the JSON summary printed by the CLI.
SUMMARY_FIELDS = (
    "workers",
    "jobs",
    "seconds",
    "throughput_jobs_per_s",
    "results",
    "cache_hits",
    "utilization_samples",
)

_JOB_ID_PATTERN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,126}[A-Za-z0-9])?")
_GPU_PATTERN = re.compile(r"[0-9]+(?:,[0-9]+)*")
_DEVICE_PATTERN = re.compile(r"(?:cpu|cuda(?::[0-9]+)?)")
_HEX_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")
_WINDOWS_RESERVED_NAMES = frozenset({"CON", "PRN", "AUX", "NUL"})
_WINDOWS_RESERVED_PREFIX = re.compile(r"(?:COM|LPT)[1-9]")


class BundleError(ValueError):
    """The bundle or the command line is malformed (CLI exit code 2)."""


class PoolRunError(RuntimeError):
    """A worker failed, timed out or wrote inconsistent results (exit code 1)."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def sha256_hex(data: bytes) -> str:
    """Return the lowercase hex SHA-256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    """Deterministic JSON encoding used for result digests and policy checks."""
    try:
        text = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"value is not canonical JSON: {exc}") from None
    return text.encode("utf-8")


def result_digest(result: Any) -> str:
    """SHA-256 of the canonical JSON encoding of a job result.

    This is intentionally independent of key order, whitespace and of which
    process wrote the file, so a re-run over the same job must reproduce the
    same digest. It is a stability check, not a signature or consensus anchor.
    """
    return sha256_hex(_canonical_json_bytes(result))


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically replace ``path`` with ``data`` (temp file plus os.replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(temporary, "wb") as handle:
            handle.write(data)
            handle.flush()
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except OSError:
            pass


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_bytes(
        path,
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        + b"\n",
    )


# ---------------------------------------------------------------------------
# Bundle loading and validation
# ---------------------------------------------------------------------------


def load_bundle(path: str | os.PathLike[str]) -> Any:
    """Read a bundle file and return the decoded JSON value.

    I/O and JSON syntax failures are reported as :class:`BundleError` so the
    CLI can distinguish them from worker failures. A UTF-8 BOM is tolerated
    (``utf-8-sig``) because operator tooling on Windows commonly writes one.
    """
    bundle_path = Path(path)
    try:
        raw = bundle_path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise BundleError(f"bundle file not found: {bundle_path}") from None
    except OSError as exc:
        raise BundleError(f"cannot read bundle {bundle_path}: {exc}") from None
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise BundleError(
            f"bundle is not valid JSON ({bundle_path}): {exc}") from None


def _require_int(value: Any, field: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BundleError(f"{field} must be an integer")
    if value < minimum or value > maximum:
        raise BundleError(f"{field} must be between {minimum} and {maximum}")
    return value


def _require_text(value: Any, field: str,
                  *, max_length: int = MAX_DIGEST_FIELD_LENGTH) -> str:
    if not isinstance(value, str) or not value:
        raise BundleError(f"{field} must be a non-empty string")
    if len(value) > max_length:
        raise BundleError(f"{field} is longer than {max_length} characters")
    if any(ord(character) < 32 or ord(character) == 127 for character in value):
        raise BundleError(f"{field} contains control characters")
    return value


def _require_sha256(value: Any, field: str) -> str:
    """Require a 64-char hex SHA-256 digest and return it lowercased."""
    text = _require_text(value, field)
    if not _HEX_SHA256_PATTERN.fullmatch(text):
        raise BundleError(
            f"{field} must be 64 hexadecimal characters (SHA-256 digest)")
    return text.lower()


def _require_https_url(value: Any, field: str) -> str:
    """Validate a real-mode slice source URL without resolving or fetching it."""
    text = _require_text(value, field, max_length=MAX_URL_LENGTH)
    try:
        parts = urlsplit(text)
    except ValueError:
        raise BundleError(f"{field} is not a valid URL") from None
    if parts.scheme != "https":
        raise BundleError(f"{field} must use the https scheme")
    if not parts.hostname:
        raise BundleError(f"{field} must include a hostname")
    if parts.username is not None or parts.password is not None:
        raise BundleError(f"{field} must not contain userinfo")
    if parts.fragment:
        raise BundleError(f"{field} must not contain a fragment")
    try:
        port = parts.port
    except ValueError:
        raise BundleError(f"{field} contains an invalid port") from None
    if port is not None and port != 443:
        raise BundleError(f"{field} must use port 443")
    return text


def _require_expected_result(value: Any, field: str) -> float | int | list:
    if isinstance(value, bool):
        raise BundleError(f"{field} must be a number or a list of numbers")
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise BundleError(f"{field} must be a finite number")
        return value
    if not isinstance(value, list):
        raise BundleError(f"{field} must be a number or a list of numbers")
    if not value:
        raise BundleError(f"{field} must not be an empty list")
    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise BundleError(f"{field}[{index}] must be a number")
        if not math.isfinite(float(item)):
            raise BundleError(f"{field}[{index}] must be a finite number")
    return value


def _validate_training_config(text_lm: Any, raw_config: Any, field: str) -> dict:
    """Return the normalised ``TrainingConfig`` mapping for a bundle job."""
    if not isinstance(raw_config, dict):
        raise BundleError(f"{field} must be a JSON object")
    try:
        config = text_lm.TrainingConfig.from_dict(dict(raw_config))
    except (text_lm.TextLMError, TypeError, ValueError) as exc:
        raise BundleError(f"{field} is not a valid TrainingConfig: {exc}") from None
    return config.to_dict()


def _validate_real_job(job: dict[str, Any], raw_job: Mapping[str, Any],
                       prefix: str) -> dict[str, Any]:
    """Validate and normalise the real-mode locator/assignment fields.

    Called only when the pool runs the real backend. Every locator, baseline
    digest and assignment field the worker will use is checked here, including
    the cross-bindings between the top-level baseline fields and the nested
    assignment, so a malformed bundle fails before any worker or network I/O
    starts. ``--dry-run`` deliberately never calls this.
    """
    _datafetch, text_lm, text_work = _require_yuki_modules()

    required = ("source_url", "byte_start", "byte_length", "baseline_path",
                "baseline_file_sha256", "baseline_weights_digest", "assignment")
    missing = [field for field in required if field not in raw_job]
    if missing:
        raise BundleError(
            f"{prefix} is missing required real-mode field(s): "
            f"{', '.join(missing)}")

    job["slice_sha256"] = _require_sha256(
        job["slice_sha256"], f"{prefix}.slice_sha256")
    job["source_url"] = _require_https_url(
        raw_job["source_url"], f"{prefix}.source_url")
    job["byte_start"] = _require_int(
        raw_job["byte_start"], f"{prefix}.byte_start",
        minimum=0, maximum=MAX_STEP_INDEX)
    job["byte_length"] = _require_int(
        raw_job["byte_length"], f"{prefix}.byte_length",
        minimum=1, maximum=MAX_SLICE_BYTES)
    job["baseline_path"] = _require_text(
        raw_job["baseline_path"], f"{prefix}.baseline_path",
        max_length=MAX_PATH_LENGTH)
    job["baseline_file_sha256"] = _require_sha256(
        raw_job["baseline_file_sha256"], f"{prefix}.baseline_file_sha256")
    job["baseline_weights_digest"] = _require_sha256(
        raw_job["baseline_weights_digest"],
        f"{prefix}.baseline_weights_digest")

    raw_assignment = raw_job["assignment"]
    if not isinstance(raw_assignment, dict):
        raise BundleError(f"{prefix}.assignment must be a JSON object")
    missing = [field for field in ASSIGNMENT_REQUIRED_FIELDS
               if field not in raw_assignment]
    if missing:
        raise BundleError(
            f"{prefix}.assignment is missing required field(s): "
            f"{', '.join(missing)}")
    assignment_prefix = f"{prefix}.assignment"
    task_id = _require_text(
        raw_assignment["task_id"], f"{assignment_prefix}.task_id",
        max_length=MAX_TASK_ID_LENGTH)
    account_hex = _require_sha256(
        raw_assignment["account_hex"], f"{assignment_prefix}.account_hex")
    config = _validate_training_config(
        text_lm, raw_assignment["config"], f"{assignment_prefix}.config")
    corpus_sha256 = _require_sha256(
        raw_assignment["corpus_sha256"], f"{assignment_prefix}.corpus_sha256")
    assignment_baseline_file = _require_sha256(
        raw_assignment["baseline_file_sha256"],
        f"{assignment_prefix}.baseline_file_sha256")
    assignment_baseline_weights = _require_sha256(
        raw_assignment["baseline_weights_digest"],
        f"{assignment_prefix}.baseline_weights_digest")
    start_step = _require_int(
        raw_assignment["start_step"], f"{assignment_prefix}.start_step",
        minimum=0, maximum=MAX_STEP_INDEX)
    end_step = _require_int(
        raw_assignment["end_step"], f"{assignment_prefix}.end_step",
        minimum=1, maximum=MAX_STEP_INDEX)
    if end_step <= start_step:
        raise BundleError(
            f"{assignment_prefix}.end_step must be greater than start_step")
    max_recovery_steps = int(getattr(text_work, "MAX_RECOVERY_STEPS", 256))
    if end_step - start_step > max_recovery_steps:
        raise BundleError(
            f"{assignment_prefix} segment length {end_step - start_step} "
            f"exceeds the replayable maximum of {max_recovery_steps} steps")
    device = _require_text(
        raw_assignment["device"], f"{assignment_prefix}.device", max_length=16)
    if device not in ("cpu", "cuda"):
        raise BundleError(
            f"{assignment_prefix}.device must be 'cpu' or 'cuda'")
    optimizer = _require_text(
        raw_assignment["optimizer"], f"{assignment_prefix}.optimizer",
        max_length=32)
    if optimizer != "adamw":
        raise BundleError(
            f"{assignment_prefix}.optimizer must be 'adamw'")

    if corpus_sha256 != job["slice_sha256"]:
        raise BundleError(
            f"{assignment_prefix}.corpus_sha256 does not match the job "
            "slice_sha256")
    if assignment_baseline_file != job["baseline_file_sha256"]:
        raise BundleError(
            f"{assignment_prefix}.baseline_file_sha256 does not match the "
            "job baseline_file_sha256")
    if assignment_baseline_weights != job["baseline_weights_digest"]:
        raise BundleError(
            f"{assignment_prefix}.baseline_weights_digest does not match the "
            "job baseline_weights_digest")

    job["assignment"] = {
        "task_id": task_id,
        "account_hex": account_hex,
        "config": config,
        "corpus_sha256": corpus_sha256,
        "baseline_file_sha256": assignment_baseline_file,
        "baseline_weights_digest": assignment_baseline_weights,
        "start_step": start_step,
        "end_step": end_step,
        "device": device,
        "optimizer": optimizer,
    }
    return job


def _fill_legacy_fields(job: dict[str, Any], raw_job: Mapping[str, Any],
                        prefix: str) -> None:
    """Complete a real-mode job's legacy dry-run fields.

    Real-mode bundles only have to carry the locator/assignment fields; the
    legacy ``input_sha256``/``steps``/``width``/``batch``/``seed`` values are
    still part of the result-file contract, so they are validated when present
    and derived deterministically from the fixed assignment when omitted. This
    keeps the pre-existing dry-run schema strict while letting a VPS publish the
    compact probe-shaped real bundle.
    """
    assignment = job["assignment"]
    config = assignment["config"]
    segment_steps = assignment["end_step"] - assignment["start_step"]

    def legacy_int(name: str, derived: Any, minimum: int,
                   maximum: int) -> int:
        if name in raw_job:
            return _require_int(
                raw_job[name], f"{prefix}.{name}",
                minimum=minimum, maximum=maximum)
        value = derived
        if isinstance(value, bool) or not isinstance(value, int):
            value = minimum
        return min(max(value, minimum), maximum)

    job["steps"] = legacy_int("steps", segment_steps, 1, MAX_STEPS)
    job["width"] = legacy_int("width", config["d_model"], 1, MAX_WIDTH)
    job["batch"] = legacy_int("batch", config["batch"], 1, MAX_BATCH)
    job["seed"] = legacy_int("seed", config["seed"], 0, 2**63 - 1)
    if "input_sha256" in raw_job:
        job["input_sha256"] = _require_text(
            raw_job["input_sha256"], f"{prefix}.input_sha256")
    else:
        job["input_sha256"] = sha256_hex(
            _canonical_json_bytes(assignment))


def _validate_job(raw_job: Any, index: int,
                  *, real_mode: bool = False) -> dict[str, Any]:
    prefix = f"jobs[{index}]"
    if not isinstance(raw_job, dict):
        raise BundleError(f"{prefix} must be a JSON object")
    # The compact dry-run fields stay mandatory unless the real backend is in
    # use: a real bundle may carry only the locator/assignment schema and the
    # remaining identity fields are derived from the fixed assignment.
    required = ("job_id", "slice_sha256")
    if not real_mode:
        required = required + ("input_sha256", "steps", "width", "batch",
                               "seed")
    missing = [field for field in required if field not in raw_job]
    if missing:
        raise BundleError(
            f"{prefix} is missing required field(s): {', '.join(missing)}")

    job_id = raw_job["job_id"]
    if not isinstance(job_id, str) or not _JOB_ID_PATTERN.fullmatch(job_id):
        raise BundleError(
            f"{prefix}.job_id is unsafe or malformed: {job_id!r}; expected "
            f"1-{MAX_JOB_ID_LENGTH} characters of letters, digits, dot, "
            "underscore or dash, starting and ending with a letter or digit")
    reserved = job_id.split(".", 1)[0].upper()
    if reserved in _WINDOWS_RESERVED_NAMES or _WINDOWS_RESERVED_PREFIX.fullmatch(
            reserved):
        raise BundleError(
            f"{prefix}.job_id {job_id!r} is a reserved Windows device name")

    job: dict[str, Any] = {
        "job_id": job_id,
        "slice_sha256": _require_text(
            raw_job["slice_sha256"], f"{prefix}.slice_sha256"),
    }
    if real_mode:
        _validate_real_job(job, raw_job, prefix)
        _fill_legacy_fields(job, raw_job, prefix)
    else:
        job.update({
            "input_sha256": _require_text(
                raw_job["input_sha256"], f"{prefix}.input_sha256"),
            "steps": _require_int(
                raw_job["steps"], f"{prefix}.steps",
                minimum=1, maximum=MAX_STEPS),
            "width": _require_int(
                raw_job["width"], f"{prefix}.width",
                minimum=1, maximum=MAX_WIDTH),
            "batch": _require_int(
                raw_job["batch"], f"{prefix}.batch",
                minimum=1, maximum=MAX_BATCH),
            "seed": _require_int(
                raw_job["seed"], f"{prefix}.seed",
                minimum=0, maximum=2**63 - 1),
        })
    declared_result = raw_job.get("result")
    if declared_result is not None:
        job["result"] = _require_expected_result(
            declared_result, f"{prefix}.result")
    return job


def validate_bundle(bundle: Any, *,
                    real_mode: bool = False) -> dict[str, Any]:
    """Validate a decoded bundle and return a normalised copy.

    Rejects non-object bundles, an empty/malformed job list, missing or
    mistyped fields, duplicate ``job_id`` values and job ids that are unsafe as
    file names (path separators, control characters, traversal-like forms,
    reserved Windows device names). The normalised copy keeps only the fields
    the pool understands; unknown extra fields are ignored for forward
    compatibility.

    With ``real_mode=True`` every job must additionally carry the real-backend
    locator/assignment fields (``source_url``, byte range, baseline path and
    digests, nested ``assignment``); their nested cross-bindings are checked as
    well. The legacy compact fields (``input_sha256``, ``steps``, ``width``,
    ``batch``, ``seed``) become optional in real mode: when present they are
    validated as before, when absent they are derived deterministically from
    the fixed assignment so the result-file contract stays complete. With
    ``real_mode=False`` (``--dry-run``) the compact fields are required and the
    real fields are optional and ignored, so dry-run bundles keep the original
    schema.
    """
    if not isinstance(bundle, dict):
        raise BundleError("bundle must be a JSON object")
    bundle_id = bundle.get("bundle_id")
    if not isinstance(bundle_id, str) or not bundle_id.strip():
        raise BundleError("bundle.bundle_id must be a non-empty string")
    if len(bundle_id) > MAX_DIGEST_FIELD_LENGTH:
        raise BundleError("bundle.bundle_id is too long")
    raw_jobs = bundle.get("jobs")
    if not isinstance(raw_jobs, list) or not raw_jobs:
        raise BundleError("bundle.jobs must be a non-empty list")
    if len(raw_jobs) > MAX_BUNDLE_JOBS:
        raise BundleError(
            f"bundle.jobs exceeds the maximum of {MAX_BUNDLE_JOBS} jobs")

    jobs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw_job in enumerate(raw_jobs):
        job = _validate_job(raw_job, index, real_mode=real_mode)
        if job["job_id"] in seen:
            raise BundleError(
                f"duplicate job_id in bundle: {job['job_id']!r}")
        seen.add(job["job_id"])
        jobs.append(job)
    return {"bundle_id": bundle_id, "jobs": jobs}


# ---------------------------------------------------------------------------
# Deterministic mock result (dry-run) and the placeholder torch backend
# ---------------------------------------------------------------------------


def dry_run_result(job: Mapping[str, Any]) -> list[float]:
    """Deterministic torch-free mock result vector for one job.

    No RNG is involved: every output value is derived from a SHA-256 counter
    stream over the fixed job descriptor, so all processes, runs and hosts agree
    byte-for-byte. Tests use this to pre-compute a bundle-declared expected
    result if they want to exercise the parent's result comparison.
    """
    width = int(job["width"])
    material = "|".join(str(job[field]) for field in (
        "job_id", "slice_sha256", "input_sha256", "steps", "width", "batch",
        "seed"))
    values: list[float] = []
    counter = 0
    while len(values) < width:
        block = hashlib.sha256(
            f"{material}|{counter}".encode("utf-8")).digest()
        for offset in range(0, len(block), 4):
            if len(values) >= width:
                break
            raw = int.from_bytes(block[offset:offset + 4], "big")
            values.append(round(raw / 0xFFFFFFFF, 6))
        counter += 1
    return values


def _import_torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - dry-run tests never hit it
        raise PoolRunError(
            "torch is not installed; use --dry-run for a torch-free run: "
            f"{exc}") from None
    return torch


def _normalise_device(device: str) -> str:
    if device == "cpu":
        return "cpu"
    if device == "cuda":
        return "cuda:0"
    if _DEVICE_PATTERN.fullmatch(device):
        return device
    raise BundleError("--device must be 'cpu' or 'cuda[:N]'")


def _resolve_torch_device(torch_module: Any, requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    if not torch_module.cuda.is_available():
        raise PoolRunError(
            f"requested {requested} but this torch build/process has no CUDA "
            "device available")
    index = int(requested.split(":", 1)[1]) if ":" in requested else 0
    visible = torch_module.cuda.device_count()
    if index >= visible:
        raise PoolRunError(
            f"requested {requested} but only {visible} CUDA device(s) are "
            f"visible (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})")
    return requested


# ---------------------------------------------------------------------------
# Real backend: datafetch.fetch_slice + text_work.run_worker_segment
# ---------------------------------------------------------------------------
#
# ``_WorkerRuntime.execute`` is the only method that turns a bundle job into
# ``(result, cache_hit)``. The default real runner below fetches the job's byte
# range through ``yuki.datafetch``, builds a ``text_work.TextWorkAssignment``
# from the validated bundle assignment, runs exactly that fixed segment in
# ``<out>/work/<job_id>/<attempt-uuid>`` and copies the resulting evidence bytes
# to ``<out>/artifacts/<job_id>/<attempt-uuid>.bin``.
#
# ``yuki``, ``numpy`` and ``torch`` are imported lazily, inside the worker
# process, so a dry-run pool (and the dry-run unit tests) never pay for them and
# this module stays importable in torch-free CI. The runner is injectable via
# ``_WorkerRuntime(real_runner=...)`` so unit tests can exercise the full
# result/evidence plumbing without torch or network.

#: Cached lazy import of (datafetch, text_lm, text_work).
_YUKI_MODULES: tuple[Any, Any, Any] | None = None


def _ensure_repo_src_on_path() -> None:
    """Make ``src/`` importable when the script is run from a checkout."""
    source_root = Path(__file__).resolve().parents[1] / "src"
    if source_root.is_dir() and str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))


def _import_yuki_modules() -> tuple[Any, Any, Any]:
    """Import and cache the real-backend modules (never at module import time)."""
    global _YUKI_MODULES
    if _YUKI_MODULES is not None:
        return _YUKI_MODULES
    _ensure_repo_src_on_path()
    try:
        from yuki import datafetch, text_lm, text_work
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise PoolRunError(
            "the real backend requires the yuki package (install the "
            f"repository or run from a checkout): {exc}") from None
    _YUKI_MODULES = (datafetch, text_lm, text_work)
    return _YUKI_MODULES


def _require_yuki_modules() -> tuple[Any, Any, Any]:
    """Real-mode bundle validation variant: a missing yuki is a bundle error."""
    try:
        return _import_yuki_modules()
    except PoolRunError as exc:
        raise BundleError(str(exc)) from None


def _device_class(device: str) -> str:
    """Collapse ``cpu``/``cuda[:N]`` to the assignment's ``cpu``/``cuda``."""
    return "cpu" if device == "cpu" else "cuda"


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _slice_cache_is_valid(cache_path: Path, byte_length: int,
                          slice_sha256: str) -> bool:
    """True if ``cache_path`` already holds exactly the requested slice bytes.

    ``datafetch.fetch_slice`` verifies cached bytes itself; hashing here first
    lets the pool report an honest ``cache_hit`` instead of inferring one from
    the mere existence of a file name.
    """
    try:
        if not cache_path.is_file():
            return False
        if cache_path.stat().st_size != byte_length:
            return False
        return _file_sha256(cache_path) == slice_sha256
    except OSError:
        return False


def artifact_relative_path(job_id: str, attempt: str) -> Path:
    """Relative path of one evidence artifact, always below ``out/artifacts``."""
    return Path(ARTIFACTS_DIRNAME) / job_id / f"{attempt}.bin"


def _build_training_config(text_lm: Any, raw_config: Mapping[str, Any]) -> Any:
    """Construct a ``text_lm.TrainingConfig`` from validated bundle fields."""
    if not isinstance(raw_config, Mapping):
        raise PoolRunError("assignment config is not a mapping")
    try:
        return text_lm.TrainingConfig.from_dict(dict(raw_config))
    except (text_lm.TextLMError, TypeError, ValueError) as exc:
        raise PoolRunError(
            f"invalid TrainingConfig: {type(exc).__name__}: {exc}") from None


def _build_assignment(job: Mapping[str, Any]) -> Any:
    """Build the ``text_work.TextWorkAssignment`` a job describes."""
    _datafetch, text_lm, text_work = _import_yuki_modules()
    spec = job["assignment"]
    config = _build_training_config(text_lm, spec["config"])
    try:
        return text_work.TextWorkAssignment(
            task_id=spec["task_id"],
            account=bytes.fromhex(spec["account_hex"]),
            config=config,
            corpus_sha256=spec["corpus_sha256"],
            baseline_file_sha256=spec["baseline_file_sha256"],
            baseline_weights_digest=spec["baseline_weights_digest"],
            start_step=spec["start_step"],
            end_step=spec["end_step"],
            device=spec["device"],
            optimizer=spec["optimizer"],
        )
    except (text_work.TextWorkError, ValueError, TypeError) as exc:
        raise PoolRunError(
            f"job {job.get('job_id')!r}: invalid text-work assignment: "
            f"{type(exc).__name__}: {exc}") from None


def _run_real_job(job: Mapping[str, Any], *,
                  context: Mapping[str, Any]) -> dict[str, Any]:
    """Run one real fixed segment; return the digest-only result mapping.

    The returned mapping includes the transient ``cache_hit`` flag (extracted by
    ``_WorkerRuntime.execute`` so it never enters the digest-covered result) and
    a relative ``evidence_path`` for the on-demand evidence transfer. The
    evidence bytes are left in ``<out>/artifacts``; only ``--include-evidence``
    embeds them, and that is done by the runtime after this call.
    """
    datafetch, text_lm, text_work = _import_yuki_modules()
    job_id = str(job["job_id"])
    attempt = uuid.uuid4().hex
    out_dir = Path(str(context["out_dir"]))
    cache_dir = Path(str(context["cache_dir"]))
    device = str(context["device"])
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise PoolRunError(
            f"job {job_id!r}: cannot create slice cache {cache_dir}: "
            f"{type(exc).__name__}: {exc}") from None

    assignment = _build_assignment(job)
    if assignment.device != _device_class(device):
        raise PoolRunError(
            f"job {job_id!r}: assignment device {assignment.device!r} does not "
            f"match the pool device {device!r}")

    try:
        slice_ref = datafetch.SliceRef(
            source_url=job["source_url"],
            byte_start=job["byte_start"],
            byte_length=job["byte_length"],
            slice_sha256=job["slice_sha256"],
        )
    except (ValueError, TypeError) as exc:
        raise PoolRunError(
            f"job {job_id!r}: invalid slice reference: "
            f"{type(exc).__name__}: {exc}") from None
    cache_path = cache_dir / f"{slice_ref.slice_sha256}.bin"
    cache_hit = _slice_cache_is_valid(
        cache_path, slice_ref.byte_length, slice_ref.slice_sha256)
    try:
        corpus_path = datafetch.fetch_slice(
            slice_ref,
            allow_hosts=tuple(context.get("allow_hosts") or ()),
            cache_dir=cache_dir,
        )
    except datafetch.FetchError as exc:
        raise PoolRunError(
            f"job {job_id!r}: slice fetch failed: "
            f"{type(exc).__name__}: {exc}") from None

    work_dir = out_dir / WORK_DIRNAME / job_id / attempt
    try:
        segment = text_work.run_worker_segment(
            assignment,
            baseline_path=job["baseline_path"],
            corpus_path=corpus_path,
            work_dir=work_dir,
        )
    except (text_work.TextWorkError, text_lm.TextLMError, OSError) as exc:
        raise PoolRunError(
            f"job {job_id!r}: run_worker_segment failed: "
            f"{type(exc).__name__}: {exc}") from None

    try:
        evidence = Path(segment.evidence_path).read_bytes()
    except OSError as exc:
        raise PoolRunError(
            f"job {job_id!r}: cannot read the produced evidence: "
            f"{type(exc).__name__}: {exc}") from None
    evidence_sha256 = sha256_hex(evidence)
    if evidence_sha256 != str(segment.evidence_digest).lower():
        raise PoolRunError(
            f"job {job_id!r}: evidence bytes do not match the reported "
            "evidence digest")
    if int(segment.step) != int(assignment.end_step):
        raise PoolRunError(
            f"job {job_id!r}: produced checkpoint step "
            f"{segment.step!r} != assignment end_step {assignment.end_step!r}")
    if segment.assignment_digest != assignment.digest:
        raise PoolRunError(
            f"job {job_id!r}: produced evidence is bound to a different "
            "assignment digest")

    relative = artifact_relative_path(job_id, attempt)
    try:
        _atomic_write_bytes(out_dir / relative, evidence)
    except OSError as exc:
        raise PoolRunError(
            f"job {job_id!r}: cannot store evidence artifact: "
            f"{type(exc).__name__}: {exc}") from None
    try:
        Path(segment.evidence_path).unlink()
    except OSError:
        # The artifact copy is authoritative; a leftover scratch file is
        # harmless and must not fail an otherwise valid job.
        pass
    # Remove the work_dir scratch tree (checkpoints, intermediate tensors)
    # produced by run_worker_segment.  Without this cleanup the work/ subtree
    # accumulates one result.pt-sized directory per job, filling disk on
    # long-running pools.
    try:
        import shutil as _shutil
        _shutil.rmtree(work_dir, ignore_errors=True)
    except Exception:  # pragma: no cover - defensive, never raised by rmtree
        pass

    losses = [float(loss) for loss in segment.losses]
    if not all(math.isfinite(loss) for loss in losses):
        raise PoolRunError(f"job {job_id!r}: produced a non-finite loss")
    return {
        "assignment_digest": assignment.digest,
        "evidence_sha256": evidence_sha256,
        "delta_digest": str(segment.delta_digest),
        "checkpoint_sha256": str(segment.checkpoint_sha256),
        "step": int(segment.step),
        "losses": losses,
        "evidence_path": relative.as_posix(),
        "cache_hit": bool(cache_hit),
    }


# ---------------------------------------------------------------------------
# Evidence transfer: digest-only by default, on-demand bytes for disputes
# ---------------------------------------------------------------------------


def _evidence_digest_value(result: Mapping[str, Any]) -> str:
    """Return the declared evidence SHA-256 (accepting the older field name)."""
    raw = result.get("evidence_sha256")
    if raw is None:
        raw = result.get("evidence_digest")
    if not isinstance(raw, str):
        raise PoolRunError("result has no evidence_sha256 digest")
    text = raw.strip().lower()
    if not _HEX_SHA256_PATTERN.fullmatch(text):
        raise PoolRunError(
            "evidence_sha256 must be 64 hexadecimal characters")
    return text


def _resolve_evidence_path(raw_path: Any, *, out_dir: Any = None,
                           artifacts_dir: Any = None) -> Path:
    """Resolve a result's ``evidence_path`` and refuse to escape artifacts/.

    Relative paths are resolved against ``out_dir`` (the pool ``--out``
    directory) and must land inside ``<out>/artifacts``. Absolute paths are
    accepted only when they also land inside that artifacts subtree; any
    missing ``..`` traversal or symlink escape is rejected with
    :class:`PoolRunError` before a single byte is read.
    """
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise PoolRunError("evidence_path must be a non-empty string")
    if len(raw_path) > MAX_PATH_LENGTH:
        raise PoolRunError("evidence_path is too long")
    if any(ord(character) < 32 or ord(character) == 127
           for character in raw_path):
        raise PoolRunError("evidence_path contains control characters")

    path = Path(raw_path)
    out_root = Path(out_dir).resolve() if out_dir is not None else None
    if artifacts_dir is not None:
        artifacts_root = Path(artifacts_dir).resolve()
    elif out_root is not None:
        artifacts_root = (out_root / ARTIFACTS_DIRNAME).resolve()
    else:
        artifacts_root = None

    if path.is_absolute():
        resolved = path.resolve()
    else:
        if out_root is None:
            raise PoolRunError(
                "a relative evidence_path requires the pool out directory")
        resolved = (out_root / path).resolve()

    if artifacts_root is not None:
        try:
            resolved.relative_to(artifacts_root)
        except ValueError:
            raise PoolRunError(
                f"evidence_path {raw_path!r} is outside the "
                f"{ARTIFACTS_DIRNAME}/ directory") from None
    return resolved


def load_evidence(result: Mapping[str, Any], out_dir: Any = None, *,
                  artifacts_dir: Any = None) -> bytes:
    """Read and SHA-256-verify one job's evidence bytes on demand.

    This is the only supported way to turn a digest-only result into evidence
    bytes. ``result`` is the worker ``result`` object from a result file (or a
    whole result-file payload, whose nested ``result`` is unwrapped). When the
    result was produced with ``--include-evidence`` the embedded base64 bytes
    are decoded and verified; otherwise ``evidence_path`` is resolved against
    ``out_dir`` (or ``artifacts_dir``), the file is read and its SHA-256 is
    compared to ``evidence_sha256``. A mismatching digest, a missing file or a
    path that escapes ``artifacts/`` raises :class:`PoolRunError`; a declared
    digest is never trusted without reading the bytes.
    """
    if not isinstance(result, Mapping):
        raise PoolRunError("evidence result must be a mapping")
    if ("evidence_sha256" not in result and "evidence_digest" not in result
            and isinstance(result.get("result"), Mapping)):
        result = result["result"]
    expected = _evidence_digest_value(result)

    resolved: Path | None = None
    if result.get("evidence_path") is not None:
        # Validate the path even when embedded bytes are present: a traversal
        # path is a malformed result, not something to ignore because the bytes
        # happen to be available.
        resolved = _resolve_evidence_path(
            result.get("evidence_path"), out_dir=out_dir,
            artifacts_dir=artifacts_dir)

    embedded = result.get("evidence_b64")
    if embedded is not None:
        if not isinstance(embedded, str):
            raise PoolRunError("evidence_b64 must be a base64 string")
        try:
            data = base64.b64decode(embedded.encode("ascii"), validate=True)
        except (ValueError, UnicodeEncodeError) as exc:
            raise PoolRunError(
                f"evidence_b64 is not valid base64: {exc}") from None
        if sha256_hex(data) != expected:
            raise PoolRunError(
                "embedded evidence bytes do not match evidence_sha256")
        if resolved is not None and resolved.is_file():
            if sha256_hex(resolved.read_bytes()) != expected:
                raise PoolRunError(
                    "evidence artifact does not match the embedded evidence")
        return data

    if resolved is None:
        raise PoolRunError("result has no evidence_path")
    try:
        if resolved.stat().st_size > MAX_EVIDENCE_BYTES:
            raise PoolRunError(
                f"evidence file {resolved} exceeds {MAX_EVIDENCE_BYTES} bytes")
        data = resolved.read_bytes()
    except FileNotFoundError:
        raise PoolRunError(f"evidence file is missing: {resolved}") from None
    except OSError as exc:
        raise PoolRunError(
            f"cannot read evidence file {resolved}: "
            f"{type(exc).__name__}: {exc}") from None
    if sha256_hex(data) != expected:
        raise PoolRunError(
            f"evidence file {resolved} does not match evidence_sha256")
    return data


# ---------------------------------------------------------------------------
# Worker runtime (dry-run mock or the real datafetch + run_worker_segment path)
# ---------------------------------------------------------------------------


class _WorkerRuntime:
    """Per-process execution backend: dry-run mock or the real fixed segment.

    ``execute(job)`` returns ``(result, cache_hit)``. The dry-run branch owns
    the marker-file cache accounting. The real branch runs the configured
    ``real_runner`` (by default :func:`_run_real_job`), extracts the transient
    ``cache_hit`` flag and, with ``--include-evidence``, embeds the verified
    base64 evidence bytes in the digest-covered result.

    ``real_runner`` is injectable for torch-free unit tests: it must take one
    job mapping and return a real result mapping including a boolean
    ``cache_hit``. An injected runner is in-process test machinery only; the
    spawned worker always uses the default :func:`_run_real_job`.
    """

    def __init__(self, dry_run: bool, requested_device: str,
                 cache_dir: Path, worker_name: str, *,
                 real_runner: Callable[[Mapping[str, Any]],
                                       Mapping[str, Any]] | None = None,
                 out_dir: str | os.PathLike[str] | None = None,
                 allow_hosts: tuple[str, ...] = (),
                 include_evidence: bool = False) -> None:
        self.dry_run = dry_run
        self.requested_device = requested_device
        self._cache_dir = cache_dir
        self._worker_name = worker_name
        self._out_dir = Path(out_dir) if out_dir is not None else None
        self._include_evidence = bool(include_evidence)
        self._torch = None
        if dry_run:
            # Dry-run honestly reports CPU: the deterministic mock needs no
            # accelerator, so --device cuda:0 is ignored.
            self.device = "cpu"
            self._real_runner = None
            return
        normalised = _normalise_device(requested_device)
        if real_runner is not None:
            # Injected in-process backend: never import torch just for tests.
            self.device = normalised
            self._real_runner = real_runner
        else:
            self._torch = _import_torch()
            self.device = _resolve_torch_device(self._torch, normalised)
            if self._out_dir is None:
                raise PoolRunError(
                    "the real backend requires an output directory")
            context = {
                "device": self.device,
                "cache_dir": str(cache_dir),
                "out_dir": str(self._out_dir),
                "allow_hosts": tuple(allow_hosts),
            }
            self._real_runner = functools.partial(
                _run_real_job, context=context)

    def execute(self, job: Mapping[str, Any]) -> tuple[Any, bool]:
        if self.dry_run:
            return (
                dry_run_result(job),
                _touch_dry_run_cache(
                    self._cache_dir, job["slice_sha256"], self._worker_name),
            )
        outcome = self._real_runner(job)
        if not isinstance(outcome, Mapping):
            raise PoolRunError(
                f"job {job.get('job_id')!r}: real backend returned a "
                "non-mapping result")
        result = dict(outcome)
        cache_hit = result.pop("cache_hit", None)
        if not isinstance(cache_hit, bool):
            raise PoolRunError(
                f"job {job.get('job_id')!r}: real backend result must carry a "
                "boolean cache_hit")
        if self._include_evidence:
            if "evidence_b64" in result:
                if not isinstance(result["evidence_b64"], str):
                    raise PoolRunError(
                        f"job {job.get('job_id')!r}: evidence_b64 must be a "
                        "base64 string")
                # Verify the embedded bytes and any artifact on disk.
                load_evidence(result, out_dir=self._out_dir)
            else:
                evidence = load_evidence(result, out_dir=self._out_dir)
                result["evidence_b64"] = base64.b64encode(
                    evidence).decode("ascii")
        elif "evidence_b64" in result:
            raise PoolRunError(
                f"job {job.get('job_id')!r}: real backend returned embedded "
                "evidence without --include-evidence")
        try:
            result_digest(result)
        except ValueError as exc:
            raise PoolRunError(
                f"job {job.get('job_id')!r}: real result is not canonical "
                f"JSON: {exc}") from None
        return result, cache_hit


# ---------------------------------------------------------------------------
# Slice-cache accounting
# ---------------------------------------------------------------------------


def cache_marker_name(slice_sha256: str) -> str:
    """File name of the dry-run cache marker for ``slice_sha256``.

    Real bundles carry a 64-char hex digest, so the marker is directly keyed by
    it. Arbitrary slice ids are accepted by validation, so an opaque id is
    hashed first to keep the cache directory traversal-safe.
    """
    if _HEX_SHA256_PATTERN.fullmatch(slice_sha256):
        return slice_sha256.lower() + ".marker"
    return "id-" + sha256_hex(slice_sha256.encode("utf-8")) + ".marker"


def _touch_dry_run_cache(marker_dir: Path, slice_sha256: str,
                         worker_name: str) -> bool:
    """Create the dry-run slice marker; return True if it already existed."""
    marker_path = marker_dir / cache_marker_name(slice_sha256)
    if marker_path.exists():
        return True
    _atomic_write_json(marker_path, {
        "slice_sha256": slice_sha256,
        "created_by": worker_name,
        "created_at": round(time.time(), 3),
    })
    return False


# ---------------------------------------------------------------------------
# Worker process
# ---------------------------------------------------------------------------


class _ResultWriter:
    """Single background writer so a worker can prefetch its next job.

    The worker submits ``(job_id, payload)`` and immediately continues; the
    writer thread performs the atomic file write and only then sends the result
    receipt to the parent, so a receipt always refers to durable bytes.
    """

    def __init__(self, results_dir: Path, report_queue: Any,
                 worker_index: int) -> None:
        self._results_dir = results_dir
        self._report_queue = report_queue
        self._worker_index = worker_index
        self._items: queue_module.Queue = queue_module.Queue()
        self._thread = threading.Thread(
            target=self._write_loop,
            name=f"gpu-result-writer-{worker_index}",
            daemon=True,
        )
        self._thread.start()

    def submit(self, job_id: str, payload: Mapping[str, Any]) -> None:
        self._items.put((job_id, payload))

    def close(self) -> None:
        self._items.put(None)
        self._thread.join()

    def _write_loop(self) -> None:
        while True:
            item = self._items.get()
            if item is None:
                return
            job_id, payload = item
            try:
                _atomic_write_json(
                    self._results_dir / f"{job_id}.json", payload)
            except Exception as exc:
                self._report_queue.put({
                    "kind": "error",
                    "worker": self._worker_index,
                    "job_id": job_id,
                    "error": f"cannot write result file: "
                             f"{type(exc).__name__}: {exc}",
                })
                continue
            self._report_queue.put({
                "kind": "result",
                "worker": self._worker_index,
                "job_id": job_id,
                "result_digest": payload["result_digest"],
                "cache_hit": bool(payload["cache_hit"]),
                "seconds": payload["seconds"],
                "device": payload["device"],
            })


def _next_descriptor(job_queue: Any) -> Any:
    """Blocking pull of the next job descriptor, or None at the sentinel."""
    return job_queue.get()


def _worker_main(worker_index: int, job_queue: Any, report_queue: Any,
                 config: Mapping[str, Any]) -> None:
    """Entry point of one spawned worker process.

    Must stay a module-level function: the ``spawn`` context pickles it by
    name. The ``CUDA_VISIBLE_DEVICES`` assignment is deliberately the first
    statement, before any code path can import torch.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = str(config["gpu"])
    worker_name = f"worker-{worker_index}"
    results_dir = Path(config["results_dir"])
    try:
        runtime = _WorkerRuntime(
            dry_run=bool(config["dry_run"]),
            requested_device=str(config["device"]),
            cache_dir=Path(config["cache_dir"]),
            worker_name=worker_name,
            # In-process test seam only; a spawned process never receives a
            # callable in its config (it would not be picklable).
            real_runner=config.get("real_runner"),
            out_dir=config.get("out_dir"),
            allow_hosts=tuple(config.get("allow_hosts") or ()),
            include_evidence=bool(config.get("include_evidence", False)),
        )
    except BaseException:
        report_queue.put({
            "kind": "fatal",
            "worker": worker_index,
            "job_id": None,
            "error": traceback.format_exc(),
        })
        raise

    writer = _ResultWriter(results_dir, report_queue, worker_index)
    try:
        current = _next_descriptor(job_queue)
        while current is not None:
            started = time.perf_counter()
            result, cache_hit = runtime.execute(current)
            seconds = time.perf_counter() - started
            payload = {
                "format": RESULT_FORMAT,
                "job_id": current["job_id"],
                "worker": worker_index,
                "device": runtime.device,
                "slice_sha256": current["slice_sha256"],
                "input_sha256": current["input_sha256"],
                "result_digest": result_digest(result),
                "result": result,
                "seconds": round(seconds, 6),
                "cache_hit": cache_hit,
            }
            writer.submit(current["job_id"], payload)
            # Prefetch: the next descriptor is pulled while the writer thread
            # flushes the result that was just handed to it.
            current = _next_descriptor(job_queue)
    except BaseException:
        report_queue.put({
            "kind": "fatal",
            "worker": worker_index,
            "job_id": None,
            "error": traceback.format_exc(),
        })
        raise
    finally:
        writer.close()


# ---------------------------------------------------------------------------
# GPU utilization monitor
# ---------------------------------------------------------------------------


def _monitor_command(gpu: str) -> list[str]:
    """nvidia-smi query restricted to the first GPU named by ``--gpu``."""
    command = ["nvidia-smi"]
    first = str(gpu).split(",", 1)[0].strip()
    if first.isdigit():
        command.extend(["-i", first])
    command.extend([
        "--query-gpu=utilization.gpu,memory.used",
        "--format=csv,noheader",
    ])
    return command


def _parse_gpu_sample(line: str) -> tuple[int, int]:
    """Parse one ``utilization.gpu, memory.used`` CSV line into ints."""
    utilization_text, memory_text = [
        part.strip() for part in line.split(",", 1)]
    utilization = int(round(float(utilization_text.rstrip("%").strip())))
    memory = int(round(float(memory_text.split()[0])))
    return utilization, memory


class _Monitor:
    """Daemon thread sampling nvidia-smi once per second into JSONL.

    Sampling is best-effort by contract: a host without nvidia-smi, a driver
    error or a parse failure becomes an ``error`` record in the JSONL file and
    the run continues. ``samples`` counts successful utilization samples only.
    """

    def __init__(self, out_dir: Path, gpu: str) -> None:
        self._path = out_dir / "gpu-utilization.jsonl"
        self._gpu = str(gpu)
        self._command = _monitor_command(gpu)
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._loop, name="gpu-utilization-monitor", daemon=True)
        self.samples = 0
        self.errors = 0

    def start(self) -> "_Monitor":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=MONITOR_COMMAND_TIMEOUT + 1.0)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._sample_once()
            except Exception:
                # Monitoring must never abort or crash the pool run.
                self.errors += 1
            self._stop.wait(MONITOR_INTERVAL_SECONDS)

    def _sample_once(self) -> None:
        record: dict[str, Any] = {
            "timestamp": round(time.time(), 3),
            "gpu": self._gpu,
        }
        try:
            completed = subprocess.run(
                self._command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=MONITOR_COMMAND_TIMEOUT,
                check=False,
            )
        except FileNotFoundError:
            record["error"] = "nvidia-smi not found"
            self.errors += 1
            self._append(record)
            return
        except (OSError, subprocess.SubprocessError) as exc:
            record["error"] = (
                f"nvidia-smi could not be executed: {type(exc).__name__}: {exc}")
            self.errors += 1
            self._append(record)
            return
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            first_line = detail.splitlines()[0][:200] if detail else ""
            record["error"] = (
                f"nvidia-smi exited with status {completed.returncode}"
                + (f": {first_line}" if first_line else ""))
            self.errors += 1
            self._append(record)
            return
        lines = [line for line in (completed.stdout or "").splitlines()
                 if line.strip()]
        if not lines:
            record["error"] = "nvidia-smi produced no output"
            self.errors += 1
            self._append(record)
            return
        record["raw"] = lines[0].strip()
        try:
            utilization, memory = _parse_gpu_sample(record["raw"])
        except (ValueError, IndexError):
            record["error"] = "could not parse nvidia-smi output"
            self.errors += 1
            self._append(record)
            return
        record["utilization_gpu"] = utilization
        record["memory_used_mib"] = memory
        self.samples += 1
        self._append(record)

    def _append(self, record: Mapping[str, Any]) -> None:
        try:
            with open(self._path, "a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        except OSError:
            # Nowhere left to report the failure without breaking the run.
            self.errors += 1


def _start_monitor(out_dir: Path, gpu: str) -> _Monitor:
    return _Monitor(out_dir, gpu).start()


# ---------------------------------------------------------------------------
# Parent: reporting, verification and the run itself
# ---------------------------------------------------------------------------


def _absorb_report(message: Any, reports: dict[str, dict[str, Any]]) -> None:
    """Store one worker receipt; raise on duplicates or worker errors."""
    if not isinstance(message, dict):
        raise PoolRunError("worker sent a malformed report")
    kind = message.get("kind")
    if kind == "result":
        job_id = message.get("job_id")
        if not isinstance(job_id, str) or not job_id:
            raise PoolRunError("worker sent a result report without a job_id")
        if job_id in reports:
            raise PoolRunError(
                f"duplicate result reported for job {job_id!r}")
        reports[job_id] = message
        return
    if kind in {"fatal", "error"}:
        raise PoolRunError(
            f"worker {message.get('worker')} failed on job "
            f"{message.get('job_id')!r}: {message.get('error')}")
    raise PoolRunError(f"worker sent an unknown report kind: {kind!r}")


def _collect_reports(report_queue: Any, expected: int,
                     processes: list[Any],
                     *, timeout: float = DEFAULT_RESULT_TIMEOUT,
                     ) -> dict[str, dict[str, Any]]:
    """Collect exactly one receipt per job or fail the run."""
    reports: dict[str, dict[str, Any]] = {}
    deadline = time.monotonic() + timeout
    while len(reports) < expected:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise PoolRunError(
                f"timed out after {timeout:.0f}s waiting for "
                f"{expected - len(reports)} job result(s)")
        try:
            message = report_queue.get(timeout=min(1.0, remaining))
        except queue_module.Empty:
            if any(process.is_alive() for process in processes):
                continue
            # All workers are gone. Drain receipts that are already buffered,
            # then fail with the missing-job diagnostic.
            time.sleep(0.05)
            while True:
                try:
                    buffered = report_queue.get_nowait()
                except queue_module.Empty:
                    break
                _absorb_report(buffered, reports)
            codes = ", ".join(
                f"{process.name}={process.exitcode}"
                for process in processes)
            raise PoolRunError(
                "workers exited before reporting all results; "
                f"{expected - len(reports)} job(s) missing ({codes})")
        _absorb_report(message, reports)
    return reports


def _results_match(declared: Any, produced: Any, tolerance: float) -> bool:
    """Structural comparison with relative tolerance for declared results."""
    if isinstance(declared, list) or isinstance(produced, list):
        if not (isinstance(declared, list) and isinstance(produced, list)):
            return False
        if len(declared) != len(produced):
            return False
        return all(
            _results_match(left, right, tolerance)
            for left, right in zip(declared, produced))
    try:
        left = float(declared)
        right = float(produced)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(left) and math.isfinite(right)):
        return False
    return abs(left - right) <= tolerance * max(1.0, abs(left), abs(right))


def _verify_results(jobs: list[dict[str, Any]], results_dir: Path,
                    reports: Mapping[str, Mapping[str, Any]], workers: int,
                    *, dry_run: bool,
                    out_dir: Path | None = None) -> list[dict[str, Any]]:
    """Read every result file back and verify the full chain of custody.

    Checks required fields, identity fields against the bundle, the worker
    index range, that the digest written into the file equals a digest
    recomputed from the file's own ``result`` value, and that the same digest
    was reported by the worker. In dry-run mode a bundle-declared expected
    result is compared as before. With the real backend the digest-covered
    result object is additionally validated, its evidence path must stay inside
    ``<out>/artifacts`` and the evidence bytes are re-read and SHA-256-verified
    instead of trusting the worker-declared digest.
    """
    tolerance = 1e-9 if dry_run else 1e-6
    verified: list[dict[str, Any]] = []
    for job in jobs:
        job_id = job["job_id"]
        report = reports.get(job_id)
        if report is None:
            raise PoolRunError(f"no worker reported job {job_id!r}")
        result_path = results_dir / f"{job_id}.json"
        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise PoolRunError(
                f"worker reported job {job_id!r} but {result_path} is "
                "missing") from None
        except (OSError, json.JSONDecodeError) as exc:
            raise PoolRunError(
                f"cannot read result file for job {job_id!r}: {exc}") from None
        if not isinstance(payload, dict):
            raise PoolRunError(
                f"job {job_id!r}: result file is not a JSON object")
        missing = [field for field in RESULT_REQUIRED_FIELDS
                   if field not in payload]
        if missing:
            raise PoolRunError(
                f"job {job_id!r}: result file is missing field(s): "
                f"{', '.join(missing)}")
        if payload["job_id"] != job_id:
            raise PoolRunError(
                f"job {job_id!r}: result file claims job_id "
                f"{payload['job_id']!r}")
        if payload["slice_sha256"] != job["slice_sha256"]:
            raise PoolRunError(
                f"job {job_id!r}: slice digest mismatch in result file")
        if payload["input_sha256"] != job["input_sha256"]:
            raise PoolRunError(
                f"job {job_id!r}: input digest mismatch in result file")
        worker_index = payload["worker"]
        if isinstance(worker_index, bool) or not isinstance(worker_index, int) \
                or not 0 <= worker_index < workers:
            raise PoolRunError(
                f"job {job_id!r}: invalid worker index in result file: "
                f"{worker_index!r}")
        if worker_index != report["worker"]:
            raise PoolRunError(
                f"job {job_id!r}: receipt and result file disagree on the "
                "worker index")
        if payload["device"] != report["device"]:
            raise PoolRunError(
                f"job {job_id!r}: receipt and result file disagree on the "
                "device")
        seconds = payload["seconds"]
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) \
                or not math.isfinite(float(seconds)) or seconds < 0:
            raise PoolRunError(
                f"job {job_id!r}: invalid seconds in result file: {seconds!r}")
        try:
            recomputed = result_digest(payload["result"])
        except ValueError as exc:
            raise PoolRunError(
                f"job {job_id!r}: result is not canonical JSON: {exc}"
            ) from None
        if recomputed != payload["result_digest"]:
            raise PoolRunError(
                f"job {job_id!r}: result digest does not match the written "
                "result value")
        if recomputed != report["result_digest"]:
            raise PoolRunError(
                f"job {job_id!r}: worker receipt digest does not match the "
                "written result value")
        if dry_run:
            declared = job.get("result")
            if declared is not None and not _results_match(
                    declared, payload["result"], tolerance):
                raise PoolRunError(
                    f"job {job_id!r}: produced result does not match the "
                    "bundle-declared expected result")
        else:
            _verify_real_result(job, payload, out_dir)
        verified.append(payload)
    return verified


def _verify_real_result(job: Mapping[str, Any], payload: Mapping[str, Any],
                        out_dir: Path | None) -> None:
    """Verify one real-backend result object and its on-disk evidence.

    The evidence path must resolve inside ``<out>/artifacts`` (no traversal or
    absolute escape), the file must exist and its bytes must hash to the
    declared ``evidence_sha256``. The embedded bytes of ``--include-evidence``
    runs are decoded and checked against the same digest. Nothing declared by
    the worker is accepted without reading it.
    """
    job_id = job["job_id"]
    if out_dir is None:
        raise PoolRunError(
            f"job {job_id!r}: real-mode verification requires the pool "
            "output directory")
    result = payload.get("result")
    if not isinstance(result, dict):
        raise PoolRunError(
            f"job {job_id!r}: real-mode result must be a JSON object")
    missing = [field for field in REAL_RESULT_REQUIRED_FIELDS
               if field not in result]
    if missing:
        raise PoolRunError(
            f"job {job_id!r}: real result is missing field(s): "
            f"{', '.join(missing)}")

    for field in ("assignment_digest", "evidence_sha256", "delta_digest",
                  "checkpoint_sha256"):
        value = result[field]
        if not isinstance(value, str) \
                or not _HEX_SHA256_PATTERN.fullmatch(value):
            raise PoolRunError(
                f"job {job_id!r}: result.{field} must be 64 hexadecimal "
                "characters")

    assignment = job.get("assignment")
    if not isinstance(assignment, Mapping):
        raise PoolRunError(
            f"job {job_id!r}: real-mode job has no validated assignment")
    step = result["step"]
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise PoolRunError(
            f"job {job_id!r}: result.step must be a non-negative integer")
    if step != assignment["end_step"]:
        raise PoolRunError(
            f"job {job_id!r}: result.step {step} does not match the "
            f"assignment end_step {assignment['end_step']}")
    losses = result["losses"]
    if not isinstance(losses, list) or not losses:
        raise PoolRunError(
            f"job {job_id!r}: result.losses must be a non-empty list")
    expected_losses = assignment["end_step"] - assignment["start_step"]
    if len(losses) != expected_losses:
        raise PoolRunError(
            f"job {job_id!r}: result.losses has {len(losses)} entries but the "
            f"assignment covers {expected_losses} steps")
    for index, loss in enumerate(losses):
        if isinstance(loss, bool) or not isinstance(loss, (int, float)) \
                or not math.isfinite(float(loss)):
            raise PoolRunError(
                f"job {job_id!r}: result.losses[{index}] must be a finite "
                "number")

    evidence_sha256 = result["evidence_sha256"].lower()
    resolved = _resolve_evidence_path(
        result["evidence_path"], out_dir=out_dir)
    try:
        if resolved.stat().st_size > MAX_EVIDENCE_BYTES:
            raise PoolRunError(
                f"job {job_id!r}: evidence file is unreasonably large: "
                f"{resolved}")
        evidence = resolved.read_bytes()
    except FileNotFoundError:
        raise PoolRunError(
            f"job {job_id!r}: evidence file is missing: {resolved}") from None
    except OSError as exc:
        raise PoolRunError(
            f"job {job_id!r}: cannot read evidence file {resolved}: "
            f"{type(exc).__name__}: {exc}") from None
    if sha256_hex(evidence) != evidence_sha256:
        raise PoolRunError(
            f"job {job_id!r}: evidence bytes do not match evidence_sha256")

    if "evidence_b64" in result:
        embedded = result["evidence_b64"]
        if not isinstance(embedded, str):
            raise PoolRunError(
                f"job {job_id!r}: result.evidence_b64 must be a base64 string")
        try:
            decoded = base64.b64decode(
                embedded.encode("ascii"), validate=True)
        except (ValueError, UnicodeEncodeError) as exc:
            raise PoolRunError(
                f"job {job_id!r}: result.evidence_b64 is not valid base64: "
                f"{exc}") from None
        if sha256_hex(decoded) != evidence_sha256:
            raise PoolRunError(
                f"job {job_id!r}: embedded evidence bytes do not match "
                "evidence_sha256")
        if decoded != evidence:
            raise PoolRunError(
                f"job {job_id!r}: embedded evidence differs from the "
                "evidence artifact on disk")


def _resolve_dry_run(args: argparse.Namespace) -> bool:
    """Resolve the backend from ``--dry-run`` / ``--real-backend`` / ``--backend``.

    Real mode is the default (the placeholder torch backend was removed), so a
    run without an explicit backend uses ``datafetch`` + ``run_worker_segment``.
    ``--dry-run`` and ``--real-backend`` are mutually exclusive.
    """
    dry_run = bool(getattr(args, "dry_run", False))
    real_backend = bool(getattr(args, "real_backend", False))
    backend_choice = getattr(args, "backend", None)
    if backend_choice == "dry-run":
        dry_run = True
    elif backend_choice == "real":
        real_backend = True
    elif backend_choice not in (None, ""):
        raise BundleError("--backend must be 'dry-run' or 'real'")
    if dry_run and real_backend:
        raise BundleError(
            "--dry-run and --real-backend are mutually exclusive")
    return dry_run


def _parse_allow_hosts(raw: Any) -> tuple[str, ...]:
    """Parse and validate the comma-separated ``--allow-hosts`` allowlist."""
    if raw is None:
        return ()
    if not isinstance(raw, str):
        raise BundleError("--allow-hosts must be a comma-separated string")
    entries: list[str] = []
    for part in raw.split(","):
        host = part.strip().lower()
        if not host:
            raise BundleError("--allow-hosts contains an empty entry")
        if len(host) > 253:
            raise BundleError(f"--allow-hosts entry is too long: {host!r}")
        if any(character.isspace() or ord(character) < 32
               or ord(character) == 127 for character in host):
            raise BundleError(
                f"--allow-hosts entry contains whitespace or control "
                f"characters: {host!r}")
        if any(separator in host for separator in "/@:?#[]"):
            raise BundleError(
                f"--allow-hosts entry is not a hostname: {host!r}")
        if host.startswith(".") and len(host) == 1:
            raise BundleError("--allow-hosts entry must not be a bare dot")
        if host not in entries:
            entries.append(host)
    return tuple(entries)


def _validate_run_arguments(args: argparse.Namespace) -> None:
    workers = getattr(args, "workers", None)
    if isinstance(workers, bool) or not isinstance(workers, int) \
            or not 1 <= workers <= MAX_WORKERS:
        raise BundleError(
            f"--workers must be an integer between 1 and {MAX_WORKERS}")
    gpu = getattr(args, "gpu", None)
    if not isinstance(gpu, str) or not _GPU_PATTERN.fullmatch(gpu):
        raise BundleError(
            "--gpu must be a comma-separated list of GPU indices, e.g. 0 or 2,3")
    device = getattr(args, "device", None)
    if not isinstance(device, str) or not _DEVICE_PATTERN.fullmatch(device):
        raise BundleError("--device must be 'cpu' or 'cuda[:N]'")


def run_pool(args: argparse.Namespace) -> dict[str, Any]:
    """Validate the bundle, run the worker pool and return the summary."""
    _validate_run_arguments(args)
    dry_run = _resolve_dry_run(args)
    real_mode = not dry_run
    allow_hosts = _parse_allow_hosts(getattr(args, "allow_hosts", None))
    if real_mode and not allow_hosts:
        raise BundleError(
            "--allow-hosts must list at least one allowed HTTPS host when the "
            "real backend is used (comma-separated)")
    include_evidence = bool(getattr(args, "include_evidence", False))
    bundle = validate_bundle(load_bundle(args.bundle), real_mode=real_mode)
    jobs: list[dict[str, Any]] = bundle["jobs"]
    if real_mode:
        pool_device = _device_class(_normalise_device(str(args.device)))
        for job in jobs:
            assignment_device = job["assignment"]["device"]
            if assignment_device != pool_device:
                raise BundleError(
                    f"job {job['job_id']!r}: assignment device "
                    f"{assignment_device!r} does not match --device "
                    f"{str(args.device)!r}")

    out_dir = Path(args.out)
    results_dir = out_dir / "results"
    cache_dir = Path(args.cache_dir)
    try:
        results_dir.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        if real_mode:
            (out_dir / ARTIFACTS_DIRNAME).mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise BundleError(
            f"cannot create output or cache directory: {exc}") from None

    workers = int(args.workers)
    # Deterministic round-robin shard per worker: job position i goes to
    # worker i % workers. This keeps attribution and writes reproducible.
    assignments = [jobs[index::workers] for index in range(workers)]

    context = mp.get_context("spawn")
    report_queue = context.Queue()
    job_queues = [context.Queue() for _ in range(workers)]
    worker_config = {
        "gpu": str(args.gpu),
        "device": str(args.device),
        "dry_run": dry_run,
        "cache_dir": str(cache_dir),
        "results_dir": str(results_dir),
        "out_dir": str(out_dir),
        "allow_hosts": list(allow_hosts),
        "include_evidence": include_evidence,
    }
    monitor = _start_monitor(out_dir, args.gpu) \
        if bool(getattr(args, "monitor", False)) else None
    processes: list[Any] = []
    started = time.perf_counter()
    try:
        for worker_index in range(workers):
            job_queue = job_queues[worker_index]
            for job in assignments[worker_index]:
                job_queue.put(job)
            job_queue.put(None)  # stop sentinel after this worker's shard
            process = context.Process(
                target=_worker_main,
                args=(worker_index, job_queue, report_queue, worker_config),
                name=f"gpu-worker-{worker_index}",
            )
            process.start()
            processes.append(process)
        reports = _collect_reports(report_queue, len(jobs), processes)
        for process in processes:
            process.join(timeout=30.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5.0)
                if process.is_alive():
                    process.kill()  # SIGKILL: SIGTERM alone may not stop a GPU-locked worker
                    process.join(timeout=2.0)
                raise PoolRunError(
                    f"worker process {process.name} did not exit after "
                    "reporting its shard")
        failed = [process for process in processes if process.exitcode != 0]
        if failed:
            details = ", ".join(
                f"{process.name} ({process.exitcode})" for process in failed)
            raise PoolRunError(f"worker process(es) failed: {details}")
        elapsed = time.perf_counter() - started
        verified = _verify_results(
            jobs, results_dir, reports, workers,
            dry_run=dry_run, out_dir=out_dir)
    finally:
        if monitor is not None:
            monitor.stop()
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5.0)
                if process.is_alive():
                    process.kill()  # SIGKILL escalation for GPU-locked processes
                    process.join(timeout=2.0)
        for job_queue in job_queues:
            try:
                job_queue.cancel_join_thread()
                job_queue.close()
            except Exception:
                pass
        try:
            report_queue.close()
            report_queue.join_thread()
        except Exception:
            pass

    if monitor is not None:
        utilization_samples = monitor.samples
    else:
        utilization_samples = 0
    cache_hits = sum(
        1 for report in reports.values() if report.get("cache_hit"))
    throughput = (len(verified) / elapsed) if elapsed > 0 else 0.0
    return {
        "workers": workers,
        "jobs": len(jobs),
        "seconds": round(elapsed, 3),
        "throughput_jobs_per_s": round(throughput, 3),
        "results": len(verified),
        "cache_hits": cache_hits,
        "utilization_samples": utilization_samples,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu_worker_pool.py",
        description="Run one VPS job bundle on a local multi-process GPU "
                    "worker pool (real datafetch + text_work backend by "
                    "default; --dry-run for a torch-free mock run).",
    )
    # Accepted both before and after the subcommand so both documented forms
    # (`gpu_worker_pool.py --dry-run run ...` and `... run --dry-run`) work.
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="torch/GPU-free deterministic mock mode (can also follow 'run')",
    )
    parser.add_argument(
        "--real-backend",
        action="store_true",
        default=False,
        help="real datafetch + text_work.run_worker_segment backend "
             "(the default; can also follow 'run')",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    run_parser = subcommands.add_parser(
        "run", help="execute one job bundle")
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        default=argparse.SUPPRESS,
        help="torch/GPU-free deterministic mock mode",
    )
    run_parser.add_argument(
        "--real-backend",
        action="store_true",
        default=argparse.SUPPRESS,
        help="real datafetch + text_work.run_worker_segment backend "
             "(the default)",
    )
    run_parser.add_argument(
        "--backend", choices=("dry-run", "real"), default=None,
        help="explicit backend selector; equivalent to --dry-run / "
             "--real-backend")
    run_parser.add_argument(
        "--allow-hosts", default=None, metavar="HOST[,HOST...]",
        help="comma-separated HTTPS host allowlist for slice fetching "
             "(required with the real backend)")
    run_parser.add_argument(
        "--include-evidence", action="store_true", default=False,
        help="embed base64 evidence bytes in each result file for tests/small "
             "jobs; default is digest-only with artifacts under out/artifacts")
    run_parser.add_argument(
        "--workers", type=int, default=1,
        help="number of worker processes (default: 1)")
    run_parser.add_argument(
        "--gpu", default="0",
        help="CUDA_VISIBLE_DEVICES value exported to every worker, e.g. 0 "
             "or 2,3 (default: 0)")
    run_parser.add_argument(
        "--bundle", required=True, help="job bundle JSON file")
    run_parser.add_argument(
        "--cache-dir", required=True,
        help="shared slice-cache directory (created if missing)")
    run_parser.add_argument(
        "--device", default="cpu",
        help="compute device: cpu or cuda[:N] (default: cpu)")
    run_parser.add_argument(
        "--out", required=True,
        help="output directory for results/, artifacts/, work/ and "
             "gpu-utilization.jsonl")
    run_parser.add_argument(
        "--monitor", action="store_true",
        help="sample nvidia-smi every second into out/gpu-utilization.jsonl")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        summary = run_pool(args)
    except BundleError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except PoolRunError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 130
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
