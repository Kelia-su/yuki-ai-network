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

Design boundaries (deliberate for this phase):

* This module does not fetch slices, does not know the real training
  assignment format and does not touch consensus. Slice fetching (``datafetch``)
  and the real per-segment backend (``text_work.run_worker_segment``) are
  separate tasks; both are reached through the single ``_WorkerRuntime.execute``
  seam documented below.
* ``--dry-run`` never imports torch and never touches a GPU. The "model" is a
  deterministic SHA-256 transform of the job descriptor, so CI and unit tests
  exercise the full parent/worker/cache/monitor machinery with a small number
  of processes.
* The non-dry-run backend at this revision is a tiny deterministic torch model
  used as a placeholder for ``run_worker_segment``. It proves the process,
  device and write pipeline works; it is not a training-capability claim.

Worker process lifecycle
------------------------

Each child is started with the ``spawn`` multiprocessing context. As its first
action the child sets ``CUDA_VISIBLE_DEVICES`` from ``--gpu``; only after that
does it import torch, so the process sees exactly the configured physical GPU as
``cuda:0`` (and never touches a GPU in dry-run mode). The parent pre-computes a
deterministic round-robin shard per worker before start, so job attribution,
result digests and the summary are reproducible for a given bundle and worker
count.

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

Cache markers
-------------

The parent creates ``--cache-dir``. It is slicing-cache space shared by all
workers of the host. In dry-run each worker writes an atomic marker file keyed
by ``slice_sha256`` (named after the digest when it is a 64-char hex string,
otherwise a hashed file name) and reports ``cache_hit`` when the marker already
existed. The second run over the same cache therefore reports hits without
touching the network. The real datafetch layer will own the cache content; this
module only exercises the accounting contract.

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
from typing import Any, Mapping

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


def _validate_job(raw_job: Any, index: int) -> dict[str, Any]:
    prefix = f"jobs[{index}]"
    if not isinstance(raw_job, dict):
        raise BundleError(f"{prefix} must be a JSON object")
    required = ("job_id", "slice_sha256", "input_sha256",
                "steps", "width", "batch", "seed")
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
        "input_sha256": _require_text(
            raw_job["input_sha256"], f"{prefix}.input_sha256"),
        "steps": _require_int(
            raw_job["steps"], f"{prefix}.steps", minimum=1, maximum=MAX_STEPS),
        "width": _require_int(
            raw_job["width"], f"{prefix}.width", minimum=1, maximum=MAX_WIDTH),
        "batch": _require_int(
            raw_job["batch"], f"{prefix}.batch", minimum=1, maximum=MAX_BATCH),
        "seed": _require_int(
            raw_job["seed"], f"{prefix}.seed", minimum=0, maximum=2**63 - 1),
    }
    declared_result = raw_job.get("result")
    if declared_result is not None:
        job["result"] = _require_expected_result(
            declared_result, f"{prefix}.result")
    return job


def validate_bundle(bundle: Any) -> dict[str, Any]:
    """Validate a decoded bundle and return a normalised copy.

    Rejects non-object bundles, an empty/malformed job list, missing or
    mistyped fields, duplicate ``job_id`` values and job ids that are unsafe as
    file names (path separators, control characters, traversal-like forms,
    reserved Windows device names). The normalised copy keeps only the fields
    the pool understands; unknown extra fields are ignored for forward
    compatibility.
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
        job = _validate_job(raw_job, index)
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


def _run_torch_job(torch_module: Any, job: Mapping[str, Any],
                   device: str) -> float:
    """Placeholder real backend: a deterministic tiny torch model.

    The body is the integration seam: replace it with ``datafetch`` plus
    ``text_work.run_worker_segment`` once the real assignment mapping exists.
    Keep the shape (a JSON-serialisable number or list of numbers) and the
    deterministic seeding so the result-digest contract does not change.
    """
    try:
        torch_module.use_deterministic_algorithms(True, warn_only=True)
    except Exception:  # pragma: no cover - older torch builds
        pass
    seed = int(job["seed"])
    torch_module.manual_seed(seed)
    if device != "cpu":
        torch_module.cuda.manual_seed_all(seed)

    batch = int(job["batch"])
    width = int(job["width"])
    blocks = (batch * width + 31) // 32
    data = b"".join(
        hashlib.sha256(
            f"{job['input_sha256']}:{block}".encode("utf-8")).digest()
        for block in range(blocks)
    )[:batch * width]
    values = torch_module.tensor(
        [byte / 255.0 for byte in data], dtype=torch_module.float32)
    inputs = values.reshape(batch, width).to(device)
    targets = (-inputs.mean(dim=1, keepdim=True)).detach()

    model = torch_module.nn.Sequential(
        torch_module.nn.Linear(width, width),
        torch_module.nn.Tanh(),
        torch_module.nn.Linear(width, 1),
    ).to(device)
    optimizer = torch_module.optim.SGD(model.parameters(), lr=0.01)
    loss = None
    for _ in range(int(job["steps"])):
        optimizer.zero_grad()
        loss = torch_module.nn.functional.mse_loss(model(inputs), targets)
        loss.backward()
        optimizer.step()
    if loss is None:  # pragma: no cover - steps >= 1 is validated
        loss = torch_module.nn.functional.mse_loss(model(inputs), targets)
    return round(float(loss.detach().to("cpu")), 6)


# ---------------------------------------------------------------------------
# Integration seam for the real backend (run_worker_segment + datafetch)
# ---------------------------------------------------------------------------
#
# ``_WorkerRuntime.execute`` is the only method that turns a bundle job into
# ``(result, cache_hit)``. The real deployment replaces its non-dry-run branch
# and nothing else in this module changes (validation, sharding, prefetch,
# result files, digest verification, monitoring and the summary are all
# backend-agnostic):
#
#   slice_hit = datafetch.ensure_slice(job["slice_sha256"], job["input_sha256"])
#   assignment = text_work.assignment_from_dict(job["assignment"])
#   outcome = text_work.run_worker_segment(
#       assignment, baseline_path=..., corpus_path=..., work_dir=...)
#   return {
#       "assignment_digest": outcome.assignment_digest,
#       "evidence_digest": outcome.evidence_digest,
#       "delta_digest": outcome.delta_digest,
#       "checkpoint_sha256": outcome.checkpoint_sha256,
#       "step": outcome.step,
#       "losses": list(outcome.losses),
#   }, slice_hit
#
# Keep the return JSON-serialisable: ``result_digest`` is computed over it and
# re-verified from the written file. Do not import ``yuki`` or ``torch`` at
# module import time here: the pool must stay usable in torch-free CI.
# ---------------------------------------------------------------------------


class _WorkerRuntime:
    """Per-process execution backend: dry-run mock or the real torch model.

    ``execute(job)`` returns ``(result, cache_hit)``. The dry-run branch owns
    the marker-file cache accounting; the real branch is the seam where
    ``datafetch`` (slice cache) and ``text_work.run_worker_segment`` (training)
    are wired in.
    """

    def __init__(self, dry_run: bool, requested_device: str,
                 cache_dir: Path, worker_name: str) -> None:
        self.dry_run = dry_run
        self.requested_device = requested_device
        self._cache_dir = cache_dir
        self._worker_name = worker_name
        self._torch = None
        if dry_run:
            # Dry-run honestly reports CPU: the deterministic mock needs no
            # accelerator, so --device cuda:0 is ignored.
            self.device = "cpu"
        else:
            self._torch = _import_torch()
            self.device = _resolve_torch_device(
                self._torch, _normalise_device(requested_device))

    def execute(self, job: Mapping[str, Any]) -> tuple[Any, bool]:
        if self.dry_run:
            return (
                dry_run_result(job),
                _touch_dry_run_cache(
                    self._cache_dir, job["slice_sha256"], self._worker_name),
            )
        # Placeholder real backend; returns a torch loss and no datafetch
        # cache accounting yet. Replace with the datafetch/run_worker_segment
        # call shown in the integration seam note above.
        return _run_torch_job(self._torch, job, self.device), False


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
                    *, dry_run: bool) -> list[dict[str, Any]]:
    """Read every result file back and verify the full chain of custody.

    Checks required fields, identity fields against the bundle, the worker
    index range, that the digest written into the file equals a digest
    recomputed from the file's own ``result`` value, that the same digest was
    reported by the worker, and (when the bundle declares one) that the
    produced result matches the declared expected result.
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
        declared = job.get("result")
        if declared is not None and not _results_match(
                declared, payload["result"], tolerance):
            raise PoolRunError(
                f"job {job_id!r}: produced result does not match the "
                "bundle-declared expected result")
        verified.append(payload)
    return verified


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
    bundle = validate_bundle(load_bundle(args.bundle))
    jobs: list[dict[str, Any]] = bundle["jobs"]

    out_dir = Path(args.out)
    results_dir = out_dir / "results"
    cache_dir = Path(args.cache_dir)
    try:
        results_dir.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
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
        "dry_run": bool(getattr(args, "dry_run", False)),
        "cache_dir": str(cache_dir),
        "results_dir": str(results_dir),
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
            dry_run=bool(worker_config["dry_run"]))
    finally:
        if monitor is not None:
            monitor.stop()
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5.0)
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
                    "worker pool.",
    )
    # Accepted both before and after the subcommand so both documented forms
    # (`gpu_worker_pool.py --dry-run run ...` and `... run --dry-run`) work.
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="torch/GPU-free deterministic mock mode (can also follow 'run')",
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
        help="output directory for results/ and gpu-utilization.jsonl")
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
