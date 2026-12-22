"""Single-host, loopback-only two-hour training soak with fault injection.

This is a local acceptance driver, not a production launcher.  It starts two
child processes on this machine only:

* a coordinator (``NativeNode`` + ``TextCoordinator`` + HTTP server) that also
  runs a chained-feeder thread;
* the real CPU miner using ``python -m yuki.miner`` and an encrypted test wallet.

The coordinator binds ``127.0.0.1`` only.  No SSH, LAN, remote host
or Internet endpoint is used.  A short ``--smoke`` run is explicitly marked as
smoke-only and can never claim a two-hour pass.

All test passwords are generated in memory, passed to children through the
environment, and never written to a config, status file or log.
"""
from __future__ import annotations

import argparse
import base64
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal, localcontext
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import traceback
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# These variables must exist before torch/numpy are imported by any child.
if __name__ == "__main__":
    for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(_thread_var, "1")

from yuki import fileio, issuance, text_lm, text_work, units  # noqa: E402
from yuki.crypto.backup import (  # noqa: E402
    decrypt_backup,
    encrypt_backup,
    read_backup,
    write_backup,
)
from yuki.crypto.hybrid import HybridKeyPair  # noqa: E402
from yuki.crypto.wallet import Wallet  # noqa: E402
from yuki.native_node import NativeNode  # noqa: E402
from yuki.node_store import validate_database_path  # noqa: E402
from yuki.text_dispatch import (  # noqa: E402
    MINING_CONTEXT,
    TextCoordinator,
    atomic_blob,
    make_server,
    mining_message,
)

SCOPE = (
    "Single-host two-process local loopback 2-hour soak "
    "(127.0.0.1 only; NOT dual-machine LAN)"
)
PASSWORD_ENV = "YUKI_SOAK_PASSWORD"
WINDOW_ID = "soak-window"
NEW_ACCOUNT_WORKS = 20
SETTLEMENT_DAY = 0
WINDOW_CAP = "10"
DEFAULT_SECONDS = 7200.0
DEFAULT_SMOKE_SECONDS = 90.0
DEFAULT_STEPS = 256
DEFAULT_SMOKE_STEPS = 64
DEFAULT_ROOT = ROOT / "runs" / "soak"
MAX_SECONDS = 365 * 86400
DIGEST_RE = re.compile(r"[0-9a-f]{64}\Z")


class SoakError(RuntimeError):
    """A local acceptance assertion failed."""


class SoakCancelled(SoakError):
    """The operator requested a graceful cancel."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _log(message: str) -> None:
    print(f"[soak {time.strftime('%H:%M:%S')}] {message}", flush=True)


def _read_json(path: Path):
    return json.loads(fileio.read_text(path))


def _write_json(path: Path, value) -> None:
    payload = json.dumps(value, indent=2, sort_keys=True).encode("utf-8")
    atomic_blob(path, payload)


def _write_json_optional(path: Path, value) -> None:
    try:
        _write_json(path, value)
    except PermissionError as exc:
        _log(f"warning: optional telemetry write failed: {type(exc).__name__}: {exc}")


def _write_flag(path: Path) -> None:
    atomic_blob(path, b"1\n")


def _dir_size_bytes(path: Path) -> int:
    if not path.is_dir():
        return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                pass
    return total


def _disk_stats(run_dir: Path) -> dict:
    usage = shutil.disk_usage(run_dir)
    accepted_bytes = _dir_size_bytes(run_dir / "coordinator" / "accepted")
    objects_bytes = _dir_size_bytes(run_dir / "coordinator" / "objects")
    miner_bytes = _dir_size_bytes(run_dir / "miner")
    return {
        "drive_free_bytes": int(usage.free),
        "drive_free_gb": round(usage.free / (1024**3), 3),
        "accepted_mb": round(accepted_bytes / (1024**2), 2),
        "objects_mb": round(objects_bytes / (1024**2), 2),
        "miner_mb": round(miner_bytes / (1024**2), 2),
        "tracked_total_mb": round((accepted_bytes + objects_bytes + miner_bytes) / (1024**2), 2),
    }


def _tail(path: Path, limit: int = 2000) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text[-limit:]


def _env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(SRC) + (os.pathsep + existing if existing else "")
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["YUKI_ALLOW_CPU_TRAINING"] = "1"
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    if extra:
        env.update(extra)
    return env


# -- child processes -------------------------------------------------------


def _new_group_flags() -> int:
    return getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)


def _start_child(
    label: str, command: list[str], env: dict[str, str], logs: Path
) -> tuple[subprocess.Popen, object, Path]:
    log_path = logs / f"{label}.log"
    handle = log_path.open("a", encoding="utf-8")
    handle.write(f"\n=== start {label} at {_utc_now()} ===\n")
    handle.flush()
    proc = subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdout=handle,
        stderr=subprocess.STDOUT,
        creationflags=_new_group_flags(),
    )
    return proc, handle, log_path


def _stop_child(
    proc: subprocess.Popen | None,
    handle,
    label: str,
    *,
    expected: tuple[int, ...] | None = None,
    timeout: float = 180.0,
    allow_force: bool = True,
) -> int | None:
    if proc is None:
        if handle is not None and not getattr(handle, "closed", True):
            handle.close()
        return None
    returncode = proc.poll()
    try:
        if returncode is None:
            if os.name == "nt":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                proc.send_signal(signal.SIGTERM)
            try:
                returncode = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                if not allow_force:
                    raise SoakError(
                        f"{label} did not stop gracefully within {timeout:g}s"
                    )
                proc.terminate()
                try:
                    returncode = proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    returncode = proc.wait(timeout=10)
                raise SoakError(
                    f"{label} did not stop gracefully within {timeout:g}s; "
                    f"forced exit {returncode}"
                )
        else:
            returncode = int(returncode)
    finally:
        if handle is not None and not getattr(handle, "closed", False):
            handle.close()
    if expected is not None and returncode not in expected:
        raise SoakError(
            f"{label} exited {returncode}, expected one of {expected}"
        )
    return returncode


def _cleanup_child(proc: subprocess.Popen | None, handle, label: str) -> None:
    if proc is None:
        if handle is not None and not getattr(handle, "closed", True):
            handle.close()
        return
    try:
        _stop_child(proc, handle, label, expected=None, timeout=30)
    except BaseException as exc:
        _log(f"cleanup warning for {label}: {type(exc).__name__}: {exc}")
        try:
            if proc.poll() is None:
                proc.kill()
        except OSError:
            pass
        try:
            if handle is not None and not getattr(handle, "closed", False):
                handle.close()
        except OSError:
            pass


# -- local HTTP and SQLite helpers ----------------------------------------


def _http_call(
    url: str,
    *,
    payload=None,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> tuple[int, bytes]:
    request_headers = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        request_headers.setdefault("Content-Type", "application/json")
    request = Request(url, data=data, headers=request_headers)
    try:
        with urlopen(request, timeout=timeout) as response:
            return int(response.status), response.read()
    except HTTPError as exc:
        return int(exc.code), exc.read()


def _http_json(url: str, *, timeout: float = 30.0) -> dict:
    status, body = _http_call(url, timeout=timeout)
    if status != 200:
        raise SoakError(f"GET {url} returned {status}: {body[:400]!r}")
    try:
        value = json.loads(body)
    except ValueError as exc:
        raise SoakError(f"GET {url} did not return JSON") from exc
    if not isinstance(value, dict):
        raise SoakError(f"GET {url} did not return a JSON object")
    return value


def _db_query(db: Path, sql: str, params=()) -> list[dict]:
    uri = db.resolve().as_uri() + "?mode=ro"
    last: Exception | None = None
    for _ in range(4):
        try:
            conn = sqlite3.connect(uri, uri=True, timeout=10)
            conn.row_factory = sqlite3.Row
            try:
                return [dict(row) for row in conn.execute(sql, params).fetchall()]
            finally:
                conn.close()
        except sqlite3.Error as exc:
            last = exc
            time.sleep(0.2)
    raise SoakError(f"SQLite read failed for {db}: {last}")


def _db_scalar(db: Path, sql: str, params=()):
    rows = _db_query(db, sql, params)
    if not rows:
        return None
    return next(iter(rows[0].values()))


def _safe_count(db: Path, sql: str, params=()) -> int | None:
    try:
        value = _db_scalar(db, sql, params)
        return None if value is None else int(value)
    except (SoakError, sqlite3.Error, ValueError, TypeError):
        return None


def _works_count(db: Path) -> int | None:
    return _safe_count(db, "SELECT COUNT(*) AS n FROM works")


def _distinct_work_count(db: Path) -> int | None:
    return _safe_count(db, "SELECT COUNT(DISTINCT work_id) AS n FROM works")


def _work_counts(db: Path) -> tuple[int, int]:
    row = _db_query(db, "SELECT COUNT(*) AS total, COUNT(DISTINCT work_id) AS unique_ids FROM works")[0]
    return int(row["total"]), int(row["unique_ids"])


PENDING_SQL = (
    "SELECT COUNT(*) AS n FROM text_dispatch_tasks d "
    "LEFT JOIN works w ON w.task_id = d.task_id "
    "WHERE w.work_id IS NULL"
)


def _pending_count(db: Path) -> int | None:
    return _safe_count(db, PENDING_SQL)


def _work_count_for_id(db: Path, work_id: str) -> int:
    rows = _db_query(db, "SELECT COUNT(*) AS n FROM works WHERE work_id = ?", (work_id,))
    return int(rows[0]["n"])


# -- coordinator feeder ----------------------------------------------------


class SoakFeeder(threading.Thread):
    """Register one chained segment at a time from the latest accepted state."""

    def __init__(self, coordinator: TextCoordinator, config: dict, stop_event: threading.Event):
        super().__init__(name="soak-feeder", daemon=True)
        self.coordinator = coordinator
        self.node = coordinator.node
        self.runtime = coordinator.runtime
        self.config = config
        self.stop_event = stop_event
        self.stop_file = Path(config["run_dir"]) / "stop-feeding"
        self.progress_path = Path(config["run_dir"]) / "progress.json"
        self.worker = str(config["worker_account"])
        self.window_id = str(config["window_id"])
        self.completed = 0
        self.steps = int(config["steps"])
        self.corpus_path = Path(config["corpus"])
        self.initial_baseline = Path(config["baseline"])
        self.current_baseline = self.initial_baseline
        self.current_step: int | None = None
        self.latest_checkpoint: str | None = None
        self.pending_task_id: str | None = None
        self.pending_end_step: int | None = None
        self.error: str | None = None
        self.stopped = False

    def run(self) -> None:
        try:
            self._prepare()
            self._loop()
        except BaseException as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.stop_event.set()
            try:
                self._progress(error=self.error)
            except BaseException:
                pass

    def _prepare(self) -> None:
        corpus = text_lm.load_corpus(self.corpus_path)
        loaded = text_lm.load_checkpoint(
            self.initial_baseline, expected_corpus_sha256=corpus.sha256
        )
        self.current_step = int(loaded.step)
        tasks = self._tasks()
        completed: list[tuple[dict, dict, dict]] = []
        pending: list[tuple[dict, dict]] = []
        for row in tasks:
            try:
                descriptor = json.loads(str(row["descriptor"]))
            except ValueError:
                continue
            if descriptor.get("account") != self.worker:
                continue
            work = self._work(str(row["task_id"]))
            if work is None:
                pending.append((descriptor, row))
            else:
                completed.append((descriptor, row, work))
        self.completed = len(completed)
        if completed:
            descriptor, _row, work = max(
                completed, key=lambda item: int(item[0]["end_step"])
            )
            self.current_baseline = self._checkpoint_for_work(work)
            self.current_step = int(descriptor["end_step"])
            self.latest_checkpoint = str(self.current_baseline)
        if pending:
            descriptor, row = max(pending, key=lambda item: int(item[0]["end_step"]))
            self.pending_task_id = str(row["task_id"])
            self.pending_end_step = int(descriptor["end_step"])
        self._progress()

    def _next_window(self) -> str:
        if 0 < self.completed <= NEW_ACCOUNT_WORKS:
            if self.completed == 1:
                self.node.advance_test_clock(SETTLEMENT_DAY + 8)
                self.node.resolve_disputes(SETTLEMENT_DAY)
            self.node.seal_training_window(
                SETTLEMENT_DAY, f"{self.window_id}-{self.completed}",
                window_cap=Decimal(str(self.config["window_cap"])),
            )
        if self.completed < NEW_ACCOUNT_WORKS:
            return f"{self.window_id}-{self.completed + 1}"
        return self.window_id

    def _loop(self) -> None:
        while not self.stop_event.is_set():
            if self.stop_file.is_file():
                self.stopped = True
                self._progress()
                return
            if self.pending_task_id is not None:
                work = self._work(self.pending_task_id)
                if work is None:
                    self._progress()
                    time.sleep(1.0)
                    continue
                self.current_baseline = self._checkpoint_for_work(work)
                if self.pending_end_step is not None:
                    self.current_step = self.pending_end_step
                self.latest_checkpoint = str(self.current_baseline)
                self.completed += 1
                self.pending_task_id = None
                self.pending_end_step = None
            if not (Path(self.config["run_dir"]) / "worker-ready").is_file():
                self._progress()
                time.sleep(1.0)
                continue
            corpus = text_lm.load_corpus(self.corpus_path)
            loaded = text_lm.load_checkpoint(
                self.current_baseline, expected_corpus_sha256=corpus.sha256
            )
            start_step = int(loaded.step)
            end_step = start_step + self.steps
            assignment = text_work.TextWorkAssignment(
                task_id=f"soak-{start_step:08d}-{end_step:08d}",
                account=bytes.fromhex(self.worker),
                config=loaded.config,
                corpus_sha256=corpus.sha256,
                baseline_file_sha256=text_lm.checkpoint_sha256(self.current_baseline),
                baseline_weights_digest=loaded.payload["weights_digest"],
                start_step=start_step,
                end_step=end_step,
            )
            self.coordinator.register_task(
                assignment,
                baseline_path=self.current_baseline,
                corpus_path=self.corpus_path,
                settlement_day=SETTLEMENT_DAY,
                window_id=self._next_window(),
            )
            self.pending_task_id = assignment.task_id
            self.pending_end_step = end_step
            self.current_step = end_step
            self._progress()
            time.sleep(1.0)

    def _tasks(self) -> list[dict]:
        with self.node.store.read() as conn:
            return [
                dict(row)
                for row in conn.execute(
                    "SELECT * FROM text_dispatch_tasks ORDER BY rowid"
                ).fetchall()
            ]

    def _work(self, task_id: str) -> dict | None:
        with self.node.store.read() as conn:
            row = conn.execute(
                "SELECT * FROM works WHERE task_id = ? ORDER BY rowid DESC LIMIT 1",
                (task_id,),
            ).fetchone()
            if row is None:
                return None
            if row["status"] != "audited" or row["audit_mode"] not in ("replayed", "replicated"):
                raise SoakError(
                    f"task {task_id} cannot advance: status={row['status']}, "
                    f"audit_mode={row['audit_mode']}; check miner and coordinator backend fingerprints"
                )
            return dict(row)

    def _checkpoint_for_work(self, work: dict) -> Path:
        evidence_path = self.runtime / "accepted" / str(work["result_digest"])
        for _ in range(60):
            try:
                evidence = fileio.read_bytes(evidence_path)
                header, _tensors = text_work.parse_evidence(evidence)
                checkpoint_sha = str(header["result_checkpoint_sha256"])
                checkpoint_path = self.runtime / "accepted" / checkpoint_sha
                if checkpoint_path.is_file():
                    return checkpoint_path
            except (FileNotFoundError, OSError, ValueError, KeyError):
                pass
            time.sleep(0.2)
        raise SoakError(
            f"accepted checkpoint for work {work.get('work_id')!r} is unavailable"
        )

    def _progress(self, error: str | None = None) -> None:
        try:
            with self.node.store.read() as conn:
                accepted = int(
                    conn.execute("SELECT COUNT(*) AS n FROM works").fetchone()["n"]
                )
                pending = int(conn.execute(PENDING_SQL).fetchone()["n"])
        except (sqlite3.Error, TypeError):
            accepted = None
            pending = None
        write_progress = _write_json if self.stopped else _write_json_optional
        write_progress(
            self.progress_path,
            {
            "instance_id": self.config.get("instance_id"),
                "updated_at": _utc_now(),
                "accepted_works": accepted,
                "pending": pending,
                "current_step": self.current_step,
                "latest_checkpoint": self.latest_checkpoint,
                "pending_task_id": self.pending_task_id,
                "feeder_alive": True,
                "stopped": self.stopped,
                "error": error or self.error,
            },
        )


# -- coordinator subprocess ------------------------------------------------


def _coordinator_config(path: Path) -> dict:
    if not path.is_file():
        raise SoakError(f"coordinator config is missing: {path}")
    value = _read_json(path)
    required = {
        "network", "database", "runtime", "producer_backup", "producer_account",
        "producer_public", "worker_account", "treasury_account", "baseline",
        "baseline_step", "corpus", "steps", "window_id", "window_cap", "run_dir",
    }
    missing = required - set(value)
    if missing:
        raise SoakError(f"coordinator config misses fields: {sorted(missing)}")
    return value


def _run_coordinator(config_path: Path, port: int, instance_id: str = "") -> int:
    config = _coordinator_config(config_path)
    if not (0 <= int(port) <= 65535):
        raise SoakError("port must be between 0 and 65535")
    password = os.environ.get(PASSWORD_ENV)
    if not password:
        raise SoakError(f"{PASSWORD_ENV} is required in the coordinator environment")
    run_dir = validate_database_path(Path(config["run_dir"]) / "location").parent.resolve()
    database = validate_database_path(config["database"])
    runtime = validate_database_path(Path(config["runtime"]) / "location").parent.resolve()
    producer_path = Path(config["producer_backup"])
    blob = read_backup(producer_path)
    seed = decrypt_backup(blob, password)
    wallet = Wallet(
        seed, account=str(config["producer_account"]), network=str(config["network"])
    )
    key_pair = wallet.key_pair(1)
    if key_pair.public_key.to_bytes().hex() != str(config["producer_public"]):
        raise SoakError("recovered producer does not match the configured public key")
    treasury = bytes.fromhex(str(config["treasury_account"]))
    node = NativeNode(
        database,
        network=str(config["network"]),
        producer_key=key_pair,
        window_cap=Decimal(str(config["window_cap"])),
        treasury_account=treasury,
    )
    coordinator = TextCoordinator(node, runtime)
    stop = threading.Event()

    def handler(_signum, _frame):
        stop.set()

    previous = {}
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            previous[sig] = signal.signal(sig, handler)
        except (OSError, RuntimeError, ValueError):
            pass
    feeder = SoakFeeder(coordinator, {**config, "instance_id": instance_id}, stop)
    server = None
    try:
        server = make_server(coordinator, "127.0.0.1", int(port))
        server.daemon_threads = False
        server.timeout = 0.5
        feeder.start()
        _write_json(
            run_dir / "ready.json",
            {
                "pid": os.getpid(),
                "instance_id": str(instance_id),
                "host": "127.0.0.1",
                "port": int(server.server_port),
                "network": str(config["network"]),
                "producer": str(config["producer_public"]),
                "treasury": str(config["treasury_account"]),
                "worker": str(config["worker_account"]),
                "database": str(database),
                "runtime": str(runtime),
                "baseline_step": int(config["baseline_step"]),
                "started_at": _utc_now(),
            },
        )
        while not stop.is_set():
            server.handle_request()
    finally:
        stop.set()
        if feeder.is_alive():
            feeder.join(timeout=60)
        if server is not None:
            server.server_close()
        node.store.close()
        for sig, old in previous.items():
            try:
                signal.signal(sig, old)
            except (OSError, RuntimeError, ValueError):
                pass
    if feeder.error:
        print(f"feeder error: {feeder.error}", file=sys.stderr, flush=True)
        return 1
    return 0


# -- main-process helpers --------------------------------------------------


def _fresh_run_dir(value: str | None) -> Path:
    if value:
        candidate = Path(value)
    else:
        candidate = DEFAULT_ROOT / f"run-{secrets.token_hex(8)}"
    path = validate_database_path(candidate / "location").parent.resolve()
    if path.exists() and any(path.iterdir()):
        raise SoakError(f"run directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)
    (path / "logs").mkdir()
    return path


def _run_cli(
    label: str,
    module_args: list[str],
    env: dict[str, str],
    logs: Path,
    *,
    timeout: float = 600.0,
) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-u", "-B", "-m", *module_args]
    proc = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    (logs / f"{label}.log").write_text(
        f"$ {' '.join(command)}\n\n[stdout]\n{proc.stdout}\n[stderr]\n{proc.stderr}\n",
        encoding="utf-8",
    )
    if proc.returncode != 0:
        raise SoakError(
            f"{label} failed with {proc.returncode}: "
            f"{(proc.stderr or proc.stdout).strip()[-800:]}"
        )
    return proc


def _cli_json(
    label: str,
    module_args: list[str],
    env: dict[str, str],
    logs: Path,
    *,
    timeout: float = 600.0,
) -> dict:
    proc = _run_cli(label, module_args, env, logs, timeout=timeout)
    try:
        value = json.loads(proc.stdout)
    except ValueError as exc:
        raise SoakError(f"{label} did not print JSON") from exc
    if not isinstance(value, dict):
        raise SoakError(f"{label} did not print a JSON object")
    return value


def _loss_from_eval(value) -> float | None:
    if not isinstance(value, dict):
        return None
    for container_name in (None, "splits", "metrics"):
        container = value if container_name is None else value.get(container_name)
        if not isinstance(container, dict):
            continue
        for key in ("val", "validation"):
            entry = container.get(key)
            if isinstance(entry, dict) and isinstance(entry.get("loss"), (int, float)):
                return float(entry["loss"])
    for key in ("val_loss", "validation_loss"):
        if isinstance(value.get(key), (int, float)):
            return float(value[key])
    return None


def _prepare_baseline(
    run_dir: Path,
    corpus_path: Path,
    cache_path: Path | None,
    cache_eval: Path | None,
    env: dict[str, str],
) -> tuple[Path, int, float, str, str]:
    corpus = text_lm.load_corpus(corpus_path)
    baseline = run_dir / "baseline.pt"
    source = "cache"
    loaded = None
    baseline_val = None
    if cache_path is not None and cache_path.is_file():
        try:
            import shutil

            shutil.copyfile(cache_path, baseline)
            loaded = text_lm.load_checkpoint(
                baseline, expected_corpus_sha256=corpus.sha256
            )
            if loaded.config.precision != "float64":
                raise SoakError("cached baseline is not CPU float64")
        except Exception as exc:
            source = f"cache_invalid_fallback_trained ({type(exc).__name__})"
            loaded = None
    if loaded is None:
        if source == "cache":
            source = "trained_one_step"
        if baseline.exists():
            baseline.unlink()
        cfg = text_lm.TrainingConfig(precision="float64")
        report_path = run_dir / "baseline.report.json"
        report = text_lm.train(
            corpus,
            cfg,
            steps=1,
            checkpoint_path=baseline,
            report_path=report_path,
            device="cpu",
        )
        _write_json(report_path, report)
        loaded = text_lm.load_checkpoint(
            baseline, expected_corpus_sha256=corpus.sha256
        )
        try:
            baseline_val = report["metrics"]["validation"]["loss"]
        except (KeyError, TypeError):
            baseline_val = None
    elif cache_eval is not None:
        _log("--baseline-eval reports lack a checkpoint digest; re-evaluating the baseline on CPU")
    if baseline_val is None:
        result = text_lm.evaluate_checkpoint(
            corpus, baseline, splits=("val",), device="cpu"
        )
        baseline_val = result["splits"]["val"]["loss"]
        _write_json(run_dir / "baseline.evaluation.json", result)
    if type(baseline_val) not in (int, float) or not math.isfinite(baseline_val) or baseline_val < 0:
        raise SoakError("baseline validation loss must be a finite non-negative number")
    return baseline, int(loaded.step), float(baseline_val), source, loaded.config.precision


def _create_test_wallet(
    run_dir: Path, env: dict[str, str], logs: Path, label: str, account: str
) -> tuple[Path, str]:
    path = run_dir / f"{label}.yukibak"
    info = _cli_json(
        f"{label}-init",
        [
            "yuki.text_dispatch", "init-wallet",
            "--wallet", str(path),
            "--account", account,
            "--network", "yuki-testnet",
            "--password-env", PASSWORD_ENV,
        ],
        env, logs, timeout=180,
    )
    address = info.get("address")
    if not isinstance(address, str) or len(address) != 64:
        raise SoakError(f"{label} wallet did not produce a 32-byte address")
    return path, address


def _start_coordinator(
    run_dir: Path, env: dict[str, str], logs: Path, port: int
) -> tuple[subprocess.Popen, object, Path, str]:
    instance_id = secrets.token_hex(16)
    command = [
        sys.executable, "-u", "-B", str(Path(__file__).resolve()),
        "--coordinator",
        "--config", str(run_dir / "coordinator.json"),
        "--port", str(port),
        "--instance-id", instance_id,
    ]
    proc, handle, log_path = _start_child("coordinator", command, env, logs)
    return proc, handle, log_path, instance_id


def _start_miner(
    run_dir: Path, env: dict[str, str], logs: Path
) -> tuple[subprocess.Popen, object, Path]:
    command = [
        sys.executable, "-u", "-B", "-m", "yuki.miner",
        "--config", str(run_dir / "miner.json"),
    ]
    return _start_child("miner", command, env, logs)


def _wait_ready(
    proc: subprocess.Popen,
    run_dir: Path,
    log_path: Path,
    instance_id: str,
    timeout: float = 120.0,
) -> dict:
    ready_path = run_dir / "ready.json"
    deadline = time.monotonic() + timeout
    last_error = ""
    while time.monotonic() < deadline:
        _check_cancel(run_dir)
        if proc.poll() is not None:
            raise SoakError(
                f"coordinator exited early with {proc.returncode}:\n{_tail(log_path)}"
            )
        try:
            ready = _read_json(ready_path)
            if str(ready.get("instance_id", "")) == instance_id:
                health = _http_json(
                    f"http://{ready['host']}:{ready['port']}/health", timeout=3
                )
                if health.get("network") == "yuki-testnet":
                    return ready
                last_error = f"unexpected health payload: {health!r}"
            else:
                last_error = f"instance_id mismatch ({ready.get('instance_id')!r} != {instance_id!r})"
        except (OSError, ValueError, KeyError, TypeError, SoakError, URLError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        time.sleep(0.25)
    raise SoakError(
        f"coordinator did not become ready within {timeout:g}s (last={last_error})"
    )


def _check_cancel(run_dir: Path) -> None:
    if (run_dir / "cancel-request").is_file():
        raise SoakCancelled("cancel-request present")


def _sleep_checked(seconds: float, run_dir: Path) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        _check_cancel(run_dir)
        time.sleep(min(2.0, max(0.0, deadline - time.monotonic())))


def _wait_for_accepts(
    db: Path, before: int, timeout: float, run_dir: Path
) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        _check_cancel(run_dir)
        count = _works_count(db)
        if count is not None and count > before:
            return count
        time.sleep(2.0)
    raise SoakError(f"no new accepted work within {timeout:g}s (before={before})")


def _stop_feeding_and_drain(
    db: Path, run_dir: Path, instance_id: str, coordinator: subprocess.Popen,
    miner: subprocess.Popen, timeout: float,
) -> None:
    if not instance_id:
        raise SoakError("missing coordinator instance_id for drain")
    _write_flag(run_dir / "stop-feeding")
    deadline = time.monotonic() + timeout
    uri = db.resolve().as_uri() + "?mode=ro"
    stopped = False
    last = "waiting for feeder stop"
    while time.monotonic() < deadline:
        _check_cancel(run_dir)
        for label, process in (("coordinator", coordinator), ("miner", miner)):
            code = process.poll()
            if code is not None:
                raise SoakError(f"{label} exited with {code} during drain ({last}):\n"
                                f"{_tail(run_dir / 'logs' / f'{label}.log')}")
        try:
            if not stopped:
                last = "waiting for feeder stop in progress.json"
                progress = _read_json(run_dir / "progress.json")
                if isinstance(progress, dict):
                    current = progress.get("instance_id") == instance_id
                    if current and progress.get("error"):
                        raise SoakError(f"feeder failed during drain: {progress['error']}")
                    stopped = current and progress.get("stopped") is True
                    last += f" (instance_id={progress.get('instance_id')!r}, stopped={progress.get('stopped')!r})"
            if stopped:
                last = "reading SQLite drain counts"
                with closing(sqlite3.connect(uri, uri=True, timeout=0)) as connection:
                    pending, works = connection.execute(
                        f"SELECT ({PENDING_SQL}), (SELECT COUNT(*) FROM works)"
                    ).fetchone()
                last = f"pending={pending}, works={works}"
                if pending == 0:
                    last += ", reading miner-state.json"
                    state = _read_json(run_dir / "miner" / "miner-state.json")
                    accepted = state.get("accepted_unique") if isinstance(state, dict) else None
                    last += f", accepted_unique={accepted!r}"
                    if type(accepted) is int and accepted == works:
                        return
        except (OSError, ValueError, sqlite3.Error) as exc:
            last += f": {type(exc).__name__}: {exc}"
        time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))
    raise SoakError(f"drain timed out after {timeout:g}s for instance_id={instance_id}: {last}")


def _terminal_event(run_dir: Path, field: dict) -> None:
    line = {
        "event": "local-soak-progress",
        "at": _utc_now(),
        "run_dir": str(run_dir),
        "scope": SCOPE,
        **field,
    }
    try:
        with (run_dir / "progress.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line, sort_keys=True) + "\n")
    except OSError:
        pass


def _write_status(
    run_dir: Path, started_at: str, started: float, works: int | None,
    pending: int | None, faults_done: int, smoke: bool,
) -> dict:
    disk = _disk_stats(run_dir)
    payload = {
        "scope": SCOPE,
        "dual_machine_2h_soak": False,
        "smoke_only": smoke,
        "two_hour_passed": False,
        "started_at": started_at,
        "updated_at": _utc_now(),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "accepted_works": works,
        "pending": pending,
        "faults_done": faults_done,
        "disk": disk,
        "phase": "soak",
    }
    _write_json_optional(run_dir / "status.json", payload)
    _terminal_event(
        run_dir,
        {
            "elapsed_seconds": payload["elapsed_seconds"],
            "accepted_works": works,
            "pending": pending,
            "faults_done": faults_done,
            "smoke_only": smoke,
            "drive_free_gb": disk["drive_free_gb"],
            "tracked_total_mb": disk["tracked_total_mb"],
        },
    )
    return disk


def _due_faults(
    started: float,
    seconds: float,
    fault_specs,
):
    for fraction, kind in fault_specs:
        triggered_elapsed = time.monotonic() - started
        scheduled_elapsed = seconds * fraction
        if triggered_elapsed < scheduled_elapsed:
            break
        yield kind, scheduled_elapsed, triggered_elapsed


def _timing_summary(
    started: float,
    stop_feeding_requested: float,
    drain_finished: float,
    acceptance_finished: float,
) -> dict:
    return {
        "elapsed_seconds": round(acceptance_finished - started, 3),
        "run_window_seconds": round(stop_feeding_requested - started, 3),
        "drain_seconds": round(drain_finished - stop_feeding_requested, 3),
        "final_acceptance_seconds": round(acceptance_finished - drain_finished, 3),
    }


# -- faults ----------------------------------------------------------------


def _miner_network_errors(run_dir: Path) -> int:
    try:
        state = _read_json(run_dir / "miner" / "miner-state.json")
    except FileNotFoundError:
        return 0
    count = state.get("network_errors") if isinstance(state, dict) else None
    if type(count) is not int or count < 0:
        raise SoakError("invalid miner network_errors counter")
    return count


def _wait_for_outage(run_dir: Path, previous: int, timeout: float = 180.0) -> int:
    deadline = time.monotonic() + timeout
    while True:
        _check_cancel(run_dir)
        count = _miner_network_errors(run_dir)
        if count > previous:
            return count
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SoakError(f"miner did not record a new network error during outage (count={count})")
        _sleep_checked(min(0.5, remaining), run_dir)


def _fault_coordinator(
    run_dir: Path,
    env: dict[str, str],
    logs: Path,
    coordinator_proc: subprocess.Popen,
    coordinator_log,
    ready: dict,
    db: Path,
    scheduled_elapsed: float,
    triggered_elapsed: float,
    downtime: float,
) -> tuple[dict, subprocess.Popen, object, dict]:
    before_stop = _works_count(db) or 0
    errors_before = _miner_network_errors(run_dir)
    exit_code = _stop_child(
        coordinator_proc, coordinator_log, "coordinator", expected=(0,), timeout=180,
        allow_force=False,
    )
    before = _works_count(db) or before_stop
    stopped_at = time.monotonic()
    _sleep_checked(downtime, run_dir)
    errors_during = _wait_for_outage(run_dir, errors_before)
    actual_downtime = time.monotonic() - stopped_at
    recovery_started = time.monotonic()
    new_proc, new_log, log_path, new_instance = _start_coordinator(
        run_dir, env, logs, int(ready["port"])
    )
    try:
        new_ready = _wait_ready(new_proc, run_dir, log_path, new_instance)
        if new_ready.get("producer") != ready.get("producer"):
            raise SoakError("coordinator restart changed the producer public key")
        after = _wait_for_accepts(db, before, 180, run_dir)
    except BaseException:
        _cleanup_child(new_proc, new_log, "coordinator")
        raise
    record = {
        "name": "coordinator_stop_restart",
        "network_errors_before": errors_before,
        "network_errors_during": errors_during,
        "scheduled_elapsed": round(scheduled_elapsed, 3),
        "triggered_elapsed": round(triggered_elapsed, 3),
        "stop_exit": exit_code,
        "downtime_seconds": round(actual_downtime, 3),
        "recovery_seconds": round(time.monotonic() - recovery_started, 3),
        "producer_public_unchanged": True,
        "accepted_before_stop": before_stop,
        "accepted_before": before,
        "accepted_after": after,
        "new_accepts": after - before,
        "port": int(new_ready["port"]),
    }
    return record, new_proc, new_log, new_ready


def _fault_miner(
    run_dir: Path,
    env: dict[str, str],
    logs: Path,
    miner_proc: subprocess.Popen,
    miner_log,
    db: Path,
    scheduled_elapsed: float,
    triggered_elapsed: float,
) -> tuple[dict, subprocess.Popen, object]:
    before_stop = _works_count(db) or 0
    exit_code = _stop_child(
        miner_proc, miner_log, "miner", expected=(0, 130), timeout=180,
        allow_force=False,
    )
    before, distinct_before = _work_counts(db)
    new_proc, new_log, _ = _start_miner(run_dir, env, logs)
    try:
        _wait_for_accepts(db, before, 180, run_dir)
        after, distinct_after = _work_counts(db)
        if after <= before or distinct_after != after:
            raise SoakError(
                f"miner restart produced duplicate or ambiguous work rows: "
                f"before={before}, total={after}, distinct={distinct_after}"
            )
    except BaseException:
        _cleanup_child(new_proc, new_log, "miner")
        raise
    record = {
        "name": "miner_stop_restart",
        "scheduled_elapsed": round(scheduled_elapsed, 3),
        "triggered_elapsed": round(triggered_elapsed, 3),
        "stop_exit": exit_code,
        "accepted_before_stop": before_stop,
        "accepted_before": before,
        "accepted_after": after,
        "new_accepts": after - before,
        "distinct_work_ids_before": distinct_before,
        "distinct_work_ids_after": distinct_after,
        "duplicate_work": False,
    }
    return record, new_proc, new_log


def _pick_completed_payload(miner_dir: Path) -> Path:
    candidates = []
    for path in miner_dir.glob("*/result-request.json"):
        parent = path.parent
        if DIGEST_RE.fullmatch(parent.name) and (parent / "receipt.json").is_file():
            candidates.append((path.stat().st_mtime, path))
    if not candidates:
        raise SoakError("no completed result-request.json is available for probing")
    return max(candidates, key=lambda item: item[0])[1]


def _forged_mining_status(base: str, worker: str) -> int:
    stamp = int(time.time())
    account = bytes.fromhex(worker)
    fake = HybridKeyPair.generate()
    signature = fake.sign(
        mining_message("/mining/job", account, stamp), ctx=MINING_CONTEXT
    )
    status, _body = _http_call(
        base + "/mining/job",
        headers={
            "X-Yuki-Account": worker,
            "X-Yuki-Time": str(stamp),
            "X-Yuki-Signature": signature.to_bytes().hex(),
        },
        timeout=30,
    )
    return status


def _fault_probes(
    base: str,
    miner_dir: Path,
    db: Path,
    worker: str,
    scheduled_elapsed: float,
    triggered_elapsed: float,
    run_dir: Path,
) -> dict:
    before = _works_count(db) or 0
    payload_path = _pick_completed_payload(miner_dir)
    payload = _read_json(payload_path)
    if not isinstance(payload, dict):
        raise SoakError("saved result request is not a JSON object")
    saved_receipt = _read_json(payload_path.parent / "receipt.json")
    expected_work_id = saved_receipt.get("work_id")
    if not isinstance(expected_work_id, str) or not DIGEST_RE.fullmatch(expected_work_id.removeprefix("wu-")):
        raise SoakError("saved receipt has no valid work_id")
    count_before = _work_count_for_id(db, expected_work_id)
    if count_before != 1:
        raise SoakError(f"expected 1 existing work row for {expected_work_id}, got {count_before}")
    raw_status, raw_body = _http_call(base + "/text-result", payload=payload, timeout=180)
    if raw_status != 200:
        raise SoakError(f"raw result replay returned {raw_status}: {raw_body[:400]!r}")
    try:
        raw_receipt = json.loads(raw_body)
    except ValueError as exc:
        raise SoakError("raw result replay did not return JSON") from exc
    if raw_receipt.get("status") != "audited_pass":
        raise SoakError(f"raw result replay was not audited_pass: {raw_receipt!r}")
    work_id = raw_receipt.get("work_id")
    if work_id != expected_work_id:
        raise SoakError(f"raw result replay returned work_id {work_id!r}, expected {expected_work_id!r}")
    count_after = _work_count_for_id(db, work_id)
    if count_after != 1:
        raise SoakError("raw result replay duplicated a work row")
    tampered = dict(payload)
    tampered["passed"] = True
    tampered["rtol"] = 1
    tampered_status, _ = _http_call(base + "/text-result", payload=tampered, timeout=60)
    corrupt = dict(payload)
    corrupt["checkpoint"] = base64.b64encode(b"not-a-valid-checkpoint").decode("ascii")
    corrupt_status, _ = _http_call(base + "/text-result", payload=corrupt, timeout=60)
    forged_status = _forged_mining_status(base, worker)
    if tampered_status != 400:
        raise SoakError(f"tampered result returned {tampered_status}, expected 400")
    if corrupt_status != 400:
        raise SoakError(f"corrupt checkpoint returned {corrupt_status}, expected 400")
    if forged_status != 400:
        raise SoakError(f"forged mining signature returned {forged_status}, expected 400")
    after = _wait_for_accepts(db, before, 180, run_dir)
    return {
        "name": "result_and_identity_probes",
        "scheduled_elapsed": round(scheduled_elapsed, 3),
        "triggered_elapsed": round(triggered_elapsed, 3),
        "payload": str(payload_path),
        "raw_replay_status": raw_status,
        "raw_replay_work_id": work_id,
        "work_rows_for_id": count_after,
        "tampered_status": tampered_status,
        "corrupt_checkpoint_status": corrupt_status,
        "forged_mining_status": forged_status,
        "accepted_before": before,
        "accepted_after": after,
        "new_accepts": after - before,
    }


# -- settlement and final checks ------------------------------------------


def _latest_accepted_checkpoint(db: Path, runtime: Path) -> tuple[Path, str]:
    rows = _db_query(
        db, "SELECT result_digest FROM works ORDER BY rowid DESC LIMIT 1"
    )
    if not rows:
        raise SoakError("no accepted work is available for final evaluation")
    evidence_path = runtime / "accepted" / str(rows[0]["result_digest"])
    evidence = fileio.read_bytes(evidence_path)
    header, _tensors = text_work.parse_evidence(evidence)
    checkpoint_sha = str(header["result_checkpoint_sha256"])
    checkpoint_path = runtime / "accepted" / checkpoint_sha
    if not checkpoint_path.is_file():
        raise SoakError("final accepted checkpoint is not archived")
    return checkpoint_path, checkpoint_sha


def _verify_window(database: Path, window: str, cap: Decimal, introductory: bool) -> dict:
    params = (SETTLEMENT_DAY, window)
    rows = _db_query(
        database,
        "SELECT w.weight, r.amount, r.status FROM works w LEFT JOIN rewards r "
        "ON r.work_id = w.work_id AND r.day = w.settlement_day AND r.window_id = w.window_id "
        "WHERE w.settlement_day = ? AND w.window_id = ?", params,
    )
    weight = sum(Decimal(str(row["weight"])) for row in rows)
    if weight <= 0 or (introductory and len(rows) != 1):
        raise SoakError(f"invalid work count or weight in {window}")
    base = Decimal(1) - issuance.PROTOCOL_FEE_RATE - issuance.AUDIT_FEE_RATE
    with localcontext() as context:
        context.prec = 60
        rewards = surcharge = units.ZERO
        for row in rows:
            share = cap * Decimal(str(row["weight"])) / weight
            extra = units.floor8(share * issuance.NEW_ACCOUNT_SURCHARGE_RATE) if introductory else units.ZERO
            expected = units.floor8(share * base - extra)
            if row["status"] != "confirmed" or Decimal(str(row["amount"])) != expected:
                raise SoakError(f"incorrect or unconfirmed reward in {window}: expected {expected}")
            rewards += expected
            surcharge += extra
        treasury = units.floor8((rewards + surcharge) * issuance.PROTOCOL_FEE_RATE / base)
        audit = units.floor8((rewards + surcharge) * issuance.AUDIT_FEE_RATE / base)
    payouts = _db_query(database, "SELECT amount, status FROM treasury_payouts "
                        "WHERE day = ? AND window_id = ?", params)
    if (len(payouts) != 1 or payouts[0]["status"] != "confirmed"
            or Decimal(str(payouts[0]["amount"])) != treasury):
        raise SoakError(f"incorrect treasury payout in {window}")
    pool = _db_query(database, "SELECT source, amount FROM audit_pool "
                     "WHERE day = ? AND window_id = ?", params)
    expected_pool = {"base": audit}
    if surcharge:
        expected_pool["surcharge"] = surcharge
    if len(pool) != len(expected_pool) or any(
        expected_pool.get(row["source"]) != Decimal(str(row["amount"])) for row in pool
    ) or len({row["source"] for row in pool}) != len(pool):
        raise SoakError(f"incorrect audit pool in {window}")
    unissued = cap - rewards - treasury - audit - surcharge
    bound = (len(rows) / base + 2) * Decimal(1).scaleb(-units.DECIMALS)
    if not units.ZERO <= unissued < bound:
        raise SoakError(f"invalid rounding remainder in {window}: {unissued}")
    return dict(window_id=window, reward_rows=len(rows), rewards=rewards, treasury=treasury,
                audit=audit, surcharge=surcharge, unissued=unissued, bound=bound)


def _settle(run_dir: Path, config: dict, password: str) -> dict:
    database = Path(config["database"])
    blob = read_backup(Path(config["producer_backup"]))
    seed = decrypt_backup(blob, password)
    wallet = Wallet(
        seed, account=str(config["producer_account"]), network=str(config["network"])
    )
    node = NativeNode(
        database,
        network=str(config["network"]),
        producer_key=wallet.key_pair(1),
        window_cap=Decimal(str(config["window_cap"])),
        treasury_account=bytes.fromhex(str(config["treasury_account"])),
    )
    try:
        advance = node.advance_test_clock(SETTLEMENT_DAY + 8)
        node.resolve_disputes(SETTLEMENT_DAY)
        cap = Decimal(str(config["window_cap"]))
        count = _works_count(database)
        if not count:
            raise SoakError("cannot settle without accepted work")
        prefix = str(config["window_id"])
        windows = [f"{prefix}-{index + 1}" for index in range(min(count, NEW_ACCOUNT_WORKS))]
        if count > NEW_ACCOUNT_WORKS:
            windows.append(prefix)
        sealed = node.seal_training_window(SETTLEMENT_DAY, windows[-1], window_cap=cap)
        blocks = [node.produce_block() for _ in range(4)]
        reconcile = node.reconcile()
        worker_account = node.account(bytes.fromhex(str(config["worker_account"])))
        treasury_account = node.account(bytes.fromhex(str(config["treasury_account"])))
        worker_balance = units.format_amount(worker_account.balance)
        treasury_balance = units.format_amount(treasury_account.balance)
        totals = [_verify_window(database, window, cap, window != prefix) for window in windows]
        if (sum(item["reward_rows"] for item in totals) != count
                or _db_scalar(database, "SELECT COUNT(*) FROM rewards") != count):
            raise SoakError("reward count differs from accepted work count")
        if Decimal(worker_balance) != sum(item["rewards"] for item in totals):
            raise SoakError("worker balance differs from confirmed rewards")
        if Decimal(treasury_balance) != sum(item["treasury"] for item in totals):
            raise SoakError("treasury balance differs from confirmed payouts")
        unissued = sum(item["unissued"] for item in totals)
        bound = sum(item["bound"] for item in totals)

        if reconcile.get("reconciled") is not True:
            raise SoakError("node reconcile() is false after settlement")
        if reconcile.get("mint_sources_reconciled") is not True:
            raise SoakError("mint source reconciliation is not true after settlement")
        treasury_payout = sealed.get("treasury")
        if isinstance(treasury_payout, dict):
            treasury_payout = {
                str(key): str(value) for key, value in treasury_payout.items()
            }
        return {
            "window_id": windows[-1],
            "windows": [{key: str(value) if isinstance(value, Decimal) else value
                         for key, value in item.items()} for item in totals],
            "total_cap": str(cap * len(windows)),
            "window_cap": str(config["window_cap"]),
            "unpaid_allowance": str(unissued),
            "unpaid_bound": str(bound),
            "reward_rows": count,
            "advance": advance,
            "sealed": {
                "manifest_digest": str(sealed.get("manifest_digest", "")),
                "sealed_digest": str(sealed.get("sealed_digest", "")),
                "cap": str(sealed.get("cap", "")),
                "treasury": treasury_payout,
            },
            "blocks": [
                {
                    "height": int(block.get("height", 0)),
                    "hash": str(block.get("hash", "")),
                    "reward_ids": list(block.get("reward_ids", [])),
                }
                for block in blocks
            ],
            "height": int(node.status().get("height", 0)),
            "worker_balance": worker_balance,
            "treasury_balance": treasury_balance,
            "reconcile": {
                key: reconcile.get(key)
                for key in (
                    "reconciled", "mint_sources_reconciled", "total_supply",
                    "confirmed_rewards", "confirmed_treasury", "available_balances",
                    "fees_collected", "mint_source_identity",
                )
            },
        }
    finally:
        node.store.close()


def _assert_no_password_leak(run_dir: Path, password: str) -> None:
    for path in run_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".log", ".json", ".txt"}:
            continue
        if path.name == "result-request.json":
            try:
                if path.stat().st_size > 1024 * 1024:
                    continue
            except OSError:
                continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if password in text:
            raise SoakError(f"test password leaked into {path.relative_to(run_dir)}")


# -- main soak -------------------------------------------------------------


def _run_soak(args, run_dir: Path, password: str) -> dict:
    _check_cancel(run_dir)
    prepared_at = _utc_now()
    logs = run_dir / "logs"
    seconds = float(args.seconds)
    smoke = bool(args.smoke)
    env = _env({PASSWORD_ENV: password})
    corpus_source = Path(args.corpus)
    if not corpus_source.is_file():
        raise SoakError(f"corpus is missing: {corpus_source}")
    corpus = run_dir / "corpus.txt"
    corpus.write_bytes(corpus_source.read_bytes())
    corpus_info = text_lm.load_corpus(corpus)
    baseline, baseline_step, baseline_val, baseline_source, precision = _prepare_baseline(
        run_dir,
        corpus,
        args.baseline,
        args.baseline_eval,
        env,
    )

    _check_cancel(run_dir)
    worker_backup, worker_address = _create_test_wallet(
        run_dir, env, logs, "worker", "soak-worker"
    )
    treasury_backup, treasury_address = _create_test_wallet(
        run_dir, env, logs, "treasury", "soak-treasury"
    )
    producer_wallet = Wallet.generate(account="soak-producer", network="yuki-testnet")
    producer_public = producer_wallet.key_pair(1).public_key.to_bytes().hex()
    producer_backup = run_dir / "producer.yukibak"
    write_backup(
        producer_backup,
        encrypt_backup(
            producer_wallet.export_master_seed(),
            password,
            network="yuki-testnet",
            account="soak-producer",
        ),
    )

    config = {
        "network": "yuki-testnet",
        "database": str(run_dir / "soak.db"),
        "runtime": str(run_dir / "coordinator"),
        "producer_backup": str(producer_backup),
        "producer_account": "soak-producer",
        "producer_public": producer_public,
        "worker_account": worker_address,
        "treasury_account": treasury_address,
        "baseline": str(baseline),
        "baseline_step": baseline_step,
        "corpus": str(corpus),
        "steps": int(args.steps),
        "window_id": WINDOW_ID,
        "window_cap": WINDOW_CAP,
        "run_dir": str(run_dir),
    }
    _write_json(run_dir / "coordinator.json", config)

    coordinator_proc = None
    coordinator_log = None
    miner_proc = None
    miner_log = None
    coordinator_ready = None
    try:
        _check_cancel(run_dir)
        coordinator_proc, coordinator_log, coordinator_log_path, coord_instance = _start_coordinator(
            run_dir, env, logs, 0
        )
        coordinator_ready = _wait_ready(
            coordinator_proc, run_dir, coordinator_log_path, coord_instance
        )
        base = f"http://{coordinator_ready['host']}:{coordinator_ready['port']}"
        _cli_json(
            "worker-register",
            [
                "yuki.text_dispatch", "register-wallet",
                "--wallet", str(worker_backup),
                "--url", base,
                "--password-env", PASSWORD_ENV,
            ],
            env, logs, timeout=120,
        )
        _cli_json(
            "treasury-register",
            [
                "yuki.text_dispatch", "register-wallet",
                "--wallet", str(treasury_backup),
                "--url", base,
                "--password-env", PASSWORD_ENV,
            ],
            env, logs, timeout=120,
        )
        _write_flag(run_dir / "worker-ready")

        miner_config = {
            "url": base,
            "wallet": str(worker_backup),
            "password_env": PASSWORD_ENV,
            "user": worker_address,
            "threads": 1,
            "key_version": 1,
            "allow_lan": False,
            "status_interval": 30.0,
            "retry_pause": 1.0,
            "workdir": str(run_dir / "miner"),
        }
        _write_json(run_dir / "miner.json", miner_config)
        dry = _run_cli(
            "miner-dry-run",
            ["yuki.miner", "--config", str(run_dir / "miner.json"), "--dry-run"],
            env, logs, timeout=120,
        )
        if password in (dry.stdout + dry.stderr):
            raise SoakError("miner dry-run leaked the test password")

        _check_cancel(run_dir)
        miner_proc, miner_log, miner_log_path = _start_miner(run_dir, env, logs)
        started = time.monotonic()
        started_at = _utc_now()
        _log(f"soak started at {started_at}; seconds={seconds:g} smoke={smoke}")

        faults: list[dict] = []
        fault_specs = (
            (0.25, "coordinator"),
            (0.50, "miner"),
            (0.75, "probes"),
        )
        fault_index = 0
        next_status = time.monotonic()
        last_works = 0
        last_progress = started
        while True:
            _check_cancel(run_dir)
            if coordinator_proc.poll() is not None:
                raise SoakError(
                    f"coordinator exited unexpectedly with {coordinator_proc.returncode}:\n"
                    f"{_tail(coordinator_log_path)}"
                )
            if miner_proc.poll() is not None:
                raise SoakError(
                    f"miner exited unexpectedly with {miner_proc.returncode}:\n"
                    f"{_tail(miner_log_path)}"
                )
            now = time.monotonic()
            elapsed = now - started
            works = _works_count(Path(config["database"]))
            if works is not None and works > last_works:
                last_works = works
                last_progress = now
            if now - last_progress > float(args.stall_seconds):
                raise SoakError(
                    f"no new accepted work for {args.stall_seconds:g}s"
                )
            for kind, scheduled_elapsed, triggered_elapsed in _due_faults(
                started, seconds, fault_specs[fault_index:]
            ):
                _log(
                    f"fault {fault_index + 1}/3 ({kind}) scheduled at "
                    f"{scheduled_elapsed:.1f}s, triggered at {triggered_elapsed:.1f}s"
                )
                if kind == "coordinator":
                    record, coordinator_proc, coordinator_log, coordinator_ready = _fault_coordinator(
                        run_dir,
                        env,
                        logs,
                        coordinator_proc,
                        coordinator_log,
                        coordinator_ready,
                        Path(config["database"]),
                        scheduled_elapsed,
                        triggered_elapsed,
                        6.0 if smoke else 20.0,
                    )
                    base = f"http://{coordinator_ready['host']}:{coordinator_ready['port']}"
                elif kind == "miner":
                    record, miner_proc, miner_log = _fault_miner(
                        run_dir,
                        env,
                        logs,
                        miner_proc,
                        miner_log,
                        Path(config["database"]),
                        scheduled_elapsed,
                        triggered_elapsed,
                    )
                else:
                    assert coordinator_ready is not None
                    record = _fault_probes(
                        f"http://{coordinator_ready['host']}:{coordinator_ready['port']}",
                        run_dir / "miner",
                        Path(config["database"]),
                        worker_address,
                        scheduled_elapsed,
                        triggered_elapsed,
                        run_dir,
                    )
                faults.append(record)
                fault_index += 1
                last_works = _works_count(Path(config["database"])) or last_works
                last_progress = time.monotonic()
            now = time.monotonic()
            elapsed = now - started
            if elapsed >= seconds:
                break
            if now >= next_status:
                pending = _pending_count(Path(config["database"]))
                disk = _write_status(
                    run_dir, started_at, started, works, pending, fault_index, smoke
                )
                if disk["drive_free_bytes"] < 5 * (1024**3):
                    raise SoakError(
                        f"local disk free space dropped below 5 GB: {disk['drive_free_gb']} GB"
                    )
                next_status = now + 60.0
            time.sleep(2.0)

        _log("duration reached; stopping new work and draining pending tasks")
        stop_feeding_requested = time.monotonic()
        _stop_feeding_and_drain(
            Path(config["database"]), run_dir, coordinator_ready["instance_id"],
            coordinator_proc, miner_proc, 300.0,
        )
        drain_finished = time.monotonic()
        miner_exit = _stop_child(
            miner_proc, miner_log, "miner", expected=(0, 130), timeout=180
        )
        coordinator_exit = _stop_child(
            coordinator_proc, coordinator_log, "coordinator", expected=(0,), timeout=180
        )
        miner_proc = None
        coordinator_proc = None

        database = Path(config["database"])
        runtime = Path(config["runtime"])
        works = _works_count(database)
        distinct = _distinct_work_count(database)
        pending = _pending_count(database)
        if works is None or int(works) < 1:
            raise SoakError("no accepted work at final settlement")
        if distinct is None or int(distinct) != int(works):
            raise SoakError("work rows are not unique at final settlement")
        if pending != 0:
            raise SoakError("pending work remains after drain")
        submissions = runtime / "submissions"
        submissions_leftover = (
            sum(1 for _ in submissions.iterdir()) if submissions.is_dir() else 0
        )
        if submissions_leftover:
            raise SoakError(f"{submissions_leftover} submission scratch directories remain")
        training_leftover = sum(
            1
            for p in (run_dir / "miner").glob("*/training-*")
            if p.is_dir()
        )
        if training_leftover:
            raise SoakError(f"{training_leftover} miner training-* scratch directories remain")
        state_path = run_dir / "miner" / "miner-state.json"
        if not state_path.is_file():
            raise SoakError("miner-state.json is missing")
        miner_state = _read_json(state_path)
        if int(miner_state.get("accepted_unique", -1)) != int(works):
            raise SoakError("miner accepted_unique does not equal SQLite works")
        if int(miner_state.get("rejected_unique", -1)) != 0:
            raise SoakError("miner recorded a rejected unique job")
        if int(miner_state.get("network_errors", -1)) < 1:
            raise SoakError("network_errors did not record the injected outage")

        settlement = _settle(run_dir, config, password)
        final_checkpoint, final_checkpoint_sha = _latest_accepted_checkpoint(
            database, runtime
        )
        final_eval_proc = _run_cli(
            "final-text-lm-eval",
            [
                "yuki.text_lm", "eval",
                "--corpus", str(corpus),
                "--checkpoint", str(final_checkpoint),
                "--split", "val",
                "--device", "cpu",
            ],
            env, logs, timeout=600,
        )
        try:
            final_eval = json.loads(final_eval_proc.stdout)
        except ValueError as exc:
            raise SoakError("final text_lm eval did not print JSON") from exc
        final_val = _loss_from_eval(final_eval)
        if final_val is None:
            raise SoakError("final text_lm eval did not report validation loss")
        if not (final_val < baseline_val):
            raise SoakError(
                f"final validation loss {final_val:.6f} is not below baseline "
                f"{baseline_val:.6f}"
            )
        _assert_no_password_leak(run_dir, password)

        acceptance_finished = time.monotonic()
        timing = _timing_summary(
            started,
            stop_feeding_requested,
            drain_finished,
            acceptance_finished,
        )
        run_window = stop_feeding_requested - started
        checks = {
            "elapsed_seconds_at_least_requested": run_window >= seconds,
            "three_faults_executed": len(faults) == 3,
            "pending_drained": pending == 0,
            "submissions_clean": submissions_leftover == 0,
            "miner_training_dirs_clean": training_leftover == 0,
            "unique_works": int(distinct) == int(works),
            "miner_counts_match": int(miner_state["accepted_unique"]) == int(works),
            "no_rejections": int(miner_state["rejected_unique"]) == 0,
            "network_error_observed": int(miner_state["network_errors"]) >= 1,
            "settlement_reconciled": settlement["reconcile"]["reconciled"] is True,
            "mint_sources_reconciled": settlement["reconcile"]["mint_sources_reconciled"] is True,
            "cap_accounted_within_rounding": (
                Decimal(settlement["unpaid_allowance"]) >= 0
                and Decimal(settlement["unpaid_allowance"]) < Decimal(settlement["unpaid_bound"])
            ),
            "final_val_loss_below_baseline": final_val < baseline_val,
            "password_not_leaked": True,
        }
        if not all(checks.values()):
            raise SoakError(f"final checks failed: {checks}")
        two_hour_passed = bool(
            (not smoke)
            and seconds >= 7200.0
            and run_window >= 7200.0
            and all(checks.values())
        )
        return {
            "status": "passed",
            "scope": SCOPE,
            "dual_machine_2h_soak": False,
            "smoke_only": smoke,
            "two_hour_passed": two_hour_passed,
            "acceptance_kind": "smoke" if smoke else "full_2h",
            "prepared_at": prepared_at,
            "started_at": started_at,
            "finished_at": _utc_now(),
            **timing,
            "seconds_requested": seconds,
            "run_dir": str(run_dir),
            "environment": {
                "host": "local host",
                "bind": "127.0.0.1 only",
                "python": sys.version.split()[0],
                "torch": __import__("torch").__version__,
                "numpy": __import__("numpy").__version__,
                "precision": precision,
                "threads": 1,
            },
            "corpus": {
                "source": str(corpus_source),
                "local_copy": str(corpus),
                "bytes": len(corpus.read_bytes()),
                "sha256": corpus_info.sha256,
            },
            "baseline": {
                "path": str(baseline),
                "source": baseline_source,
                "step": baseline_step,
                "val_loss": baseline_val,
                "checkpoint_sha256": text_lm.checkpoint_sha256(baseline),
            },
            "miner": {
                "exit_code": miner_exit,
                "accepted_unique": int(miner_state["accepted_unique"]),
                "rejected_unique": int(miner_state["rejected_unique"]),
                "network_errors": int(miner_state["network_errors"]),
                "state": miner_state,
                "receipts": len(list((run_dir / "miner").glob("*/receipt.json"))),
            },
            "coordinator": {
                "exit_code": coordinator_exit,
                "port": int(coordinator_ready["port"]),
                "producer": str(coordinator_ready["producer"]),
            },
            "works": {
                "count": int(works),
                "distinct_work_ids": int(distinct),
                "pending": int(pending),
                "submissions_leftover": int(submissions_leftover),
                "miner_training_leftover": int(training_leftover),
            },
            "disk": _disk_stats(run_dir),
            "faults": faults,
            "settlement": settlement,
            "final_eval": {
                "checkpoint": str(final_checkpoint),
                "checkpoint_sha256": final_checkpoint_sha,
                "val_loss": final_val,
            },
            "checks": checks,
        }
    finally:
        _cleanup_child(miner_proc, miner_log, "miner")
        _cleanup_child(coordinator_proc, coordinator_log, "coordinator")


# -- CLI -------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local_soak_2h.py",
        description=(
            "Single-host loopback two-hour training soak. Not a dual-machine or "
            "production deployment."
        ),
    )
    parser.add_argument("--coordinator", action="store_true", help="internal coordinator subprocess")
    parser.add_argument("--config", default=None, help="internal coordinator config path")
    parser.add_argument("--port", type=int, default=0, help="internal coordinator port (0 = random)")
    parser.add_argument("--instance-id", default="", help="internal coordinator instance token")
    parser.add_argument("--run-dir", default=None, help="fresh absolute local run directory")
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--smoke", action="store_true", help="short smoke mode; never a 2h pass")
    parser.add_argument("--steps", type=int, default=None, help="training steps per chained segment")
    parser.add_argument("--corpus", type=Path, help="local corpus (required except for coordinator)")
    parser.add_argument("--baseline", type=Path, help="optional checkpoint; otherwise train one step")
    parser.add_argument("--baseline-eval", type=Path, help="legacy evaluation path; baseline is re-evaluated on CPU")
    parser.add_argument("--stall-seconds", type=float, default=300.0)
    return parser


def _failure_payload(exc: BaseException, smoke: bool, cancelled: bool) -> dict:
    return {
        "status": "cancelled" if cancelled else "failed",
        "scope": SCOPE,
        "dual_machine_2h_soak": False,
        "smoke_only": bool(smoke),
        "two_hour_passed": False,
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc(),
        "at": _utc_now(),
    }


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.coordinator:
        if not args.config:
            parser.error("--coordinator requires --config")
        try:
            return _run_coordinator(Path(args.config), int(args.port), str(args.instance_id))
        except BaseException as exc:
            print(f"coordinator error: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
    if args.seconds is None:
        args.seconds = DEFAULT_SMOKE_SECONDS if args.smoke else DEFAULT_SECONDS
    if args.steps is None:
        args.steps = DEFAULT_SMOKE_STEPS if args.smoke else DEFAULT_STEPS
    if not math.isfinite(args.seconds) or not 1 <= args.seconds <= MAX_SECONDS:
        parser.error("--seconds must be between 1 second and 365 days")
    if not args.smoke and args.seconds < 7200.0:
        parser.error("full soak requires --seconds >= 7200; use --smoke for a short run")
    if args.steps < 1:
        parser.error("--steps must be positive")
    if not math.isfinite(args.stall_seconds) or not 0 < args.stall_seconds <= MAX_SECONDS:
        parser.error("--stall-seconds must be positive and at most 365 days")
    if args.corpus is None:
        parser.error("--corpus is required for a local run")
    if args.baseline_eval is not None and args.baseline is None:
        parser.error("--baseline-eval requires --baseline")
    for option, path in (("--corpus", args.corpus), ("--baseline", args.baseline),
                         ("--baseline-eval", args.baseline_eval)):
        if path is not None and (not path.is_file() or not path.stat().st_size or not os.access(path, os.R_OK)):
            parser.error(f"{option} must be a readable nonempty file: {path}")
    password = secrets.token_urlsafe(32)
    try:
        run_dir = _fresh_run_dir(args.run_dir)
    except BaseException as exc:
        print(f"local soak cannot start: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    try:
        report = _run_soak(args, run_dir, password)
    except SoakCancelled as exc:
        _write_json(run_dir / "failure.json", _failure_payload(exc, args.smoke, True))
        print(f"local soak cancelled: {exc}", file=sys.stderr)
        return 2
    except BaseException as exc:
        try:
            _write_json(run_dir / "failure.json", _failure_payload(exc, args.smoke, False))
        except OSError:
            pass
        print(f"local soak failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    _write_json(run_dir / "acceptance.json", report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "scope": report["scope"],
                "dual_machine_2h_soak": report["dual_machine_2h_soak"],
                "smoke_only": report["smoke_only"],
                "two_hour_passed": report["two_hour_passed"],
                "run_dir": report["run_dir"],
                "acceptance": str(run_dir / "acceptance.json"),
                "elapsed_seconds": report["elapsed_seconds"],
                "works": report["works"]["count"],
                "faults": len(report["faults"]),
                "worker_balance": report["settlement"]["worker_balance"],
                "treasury_balance": report["settlement"]["treasury_balance"],
                "val_loss": report["final_eval"]["val_loss"],
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
