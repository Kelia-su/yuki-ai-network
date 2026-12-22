"""soak_test.py — Yuki soak test launcher.

Wraps scripts/local_soak_2h.py for long-running unattended runs.

Usage:
    # one-week soak (detached background process)
    python scripts/soak_test.py --data-dir runs/soak --corpus corpus.txt

    # 10-minute smoke run (foreground)
    python scripts/soak_test.py --smoke --corpus corpus.txt

    # check status of a running soak
    python scripts/soak_test.py --status --data-dir runs/soak

    # stop a running soak
    python scripts/soak_test.py --stop --data-dir runs/soak
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOAK_SCRIPT = ROOT / "scripts" / "local_soak_2h.py"
PYTHON = sys.executable

SMOKE_SECONDS = 600          # 10 minutes
DEFAULT_HOURS = 168          # 1 week
FULL_SECONDS = 7200
MAX_SECONDS = 365 * 86400
STARTUP_TIMEOUT = 360.0
WINDOWS = os.name == "nt"


def _pid_file(data_dir: Path) -> Path:
    return data_dir / "soak.pid"


def _log_file(data_dir: Path) -> Path:
    return data_dir / "soak.log"


def _valid_pid(pid: int) -> bool:
    return type(pid) is int and 0 < pid <= 0x7FFFFFFF


def _read_pid(data_dir: Path) -> int | None:
    try:
        value = _pid_file(data_dir).read_text(encoding="ascii").strip()
        pid = int(value) if value.isdecimal() else None
    except (FileNotFoundError, ValueError):
        return None
    return pid if pid is not None and _valid_pid(pid) else None


def _is_alive(pid: int) -> bool:
    if not _valid_pid(pid):
        return False
    try:
        if WINDOWS:
            import _winapi

            try:
                handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, pid)
            except OSError as exc:
                if exc.winerror == 87:
                    return False
                raise
            try:
                return _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT
            finally:
                _winapi.CloseHandle(handle)
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


@contextmanager
def _launch_lock(data_dir: Path):
    with (data_dir / "soak.lock").open("a+b") as lock:
        if WINDOWS:
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _clear_run(data_dir: Path) -> None:
    _pid_file(data_dir).unlink(missing_ok=True)
    (data_dir / "soak.run.json").unlink(missing_ok=True)


def _run_state(data_dir: Path) -> tuple[int | None, Path | None]:
    try:
        state = json.loads((data_dir / "soak.run.json").read_text(encoding="utf-8"))
        path = Path(state["run_dir"])
        if _valid_pid(state["pid"]) and path.is_absolute():
            return state["pid"], path
    except (FileNotFoundError, ValueError, TypeError, KeyError):
        pass
    return None, None


def _run_path(data_dir: Path, pid: int) -> Path | None:
    recorded, path = _run_state(data_dir)
    return path if recorded == pid else None


def _phase(run_dir: Path | None) -> str:
    if run_dir is None:
        return "unknown"
    if (run_dir / "failure.json").is_file():
        return "failed"
    if (run_dir / "acceptance.json").is_file():
        return "finished"
    if (run_dir / "cancel-request").is_file():
        return "cancelling"
    for name in ("progress.json", "status.json"):
        try:
            payload = json.loads((run_dir / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict):
            if payload.get("error"):
                return "failed"
            accepted = payload.get("accepted_works")
            if type(accepted) is int and accepted > 0:
                return "ready"
    return "starting"


def cmd_status(data_dir: Path) -> int:
    pid = _read_pid(data_dir)
    if pid is None:
        print("no soak.pid found — soak not running or data-dir wrong")
        return 1
    alive = _is_alive(pid)
    phase = _phase(_run_path(data_dir, pid)) if alive else "stopped"
    print(f"PID {pid}: {phase}")
    log = _log_file(data_dir)
    if log.exists():
        lines = log.read_text(errors="replace").splitlines()
        print(f"\nLast {min(20, len(lines))} lines of {log}:")
        for line in lines[-20:]:
            print(" ", line)
    return 0 if phase == "ready" else 1


def _request_cancel(run_dir: Path) -> None:
    (run_dir / "cancel-request").touch()


def cmd_stop(data_dir: Path) -> int:
    pid = _read_pid(data_dir)
    if pid is None:
        print("no soak.pid found")
        return 1
    if not _is_alive(pid):
        print(f"PID {pid} is not running")
        return 0
    run_dir = _run_path(data_dir, pid)
    if run_dir is None or not run_dir.is_dir() or _phase(run_dir) in ("finished", "failed"):
        print("No matching active run directory; refusing to cancel", file=sys.stderr)
        return 1
    _request_cancel(run_dir)
    print(f"Cancellation requested for {run_dir}; shutdown is asynchronous")
    return 0


def _background_options() -> dict:
    if not WINDOWS:
        return {"start_new_session": True}
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = subprocess.SW_HIDE
    return {"creationflags": subprocess.CREATE_NEW_CONSOLE, "startupinfo": startup}


def _wait_for_start(proc: subprocess.Popen, run_dir: Path, timeout: float) -> int:
    deadline = time.monotonic() + timeout
    while True:
        phase = _phase(run_dir)
        code = proc.poll()
        if code is not None:
            print(f"Soak exited during startup (exit {code})", file=sys.stderr)
            return 1
        if phase == "ready":
            print(f"Soak ready: PID={proc.pid}, first work accepted")
            return 0
        if phase != "starting":
            print(f"Soak {phase} during startup: {run_dir}", file=sys.stderr)
            return 1
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print(f"Startup timeout after {timeout:g}s: PID={proc.pid} still starting; "
                  "no accepted work yet, background process retained", file=sys.stderr)
            return 3
        time.sleep(min(0.5, remaining))


def cmd_run(
    data_dir: Path, duration_hours: float, smoke: bool, *, run_dir: Path | None = None,
    corpus: Path | None = None, baseline: Path | None = None, baseline_eval: Path | None = None,
    startup_timeout: float = STARTUP_TIMEOUT,
) -> int:
    if not math.isfinite(startup_timeout) or not 0 < startup_timeout <= 3600:
        raise ValueError("--startup-timeout must be positive and at most 3600 seconds")
    duration = duration_hours * 3600
    if not math.isfinite(duration) or not 1 <= duration <= MAX_SECONDS:
        raise ValueError("--duration-hours must correspond to 1 second through 365 days")
    if corpus is None:
        raise ValueError("--corpus is required for a local run")
    if baseline_eval is not None and baseline is None:
        raise ValueError("--baseline-eval requires --baseline")
    seconds = SMOKE_SECONDS if smoke else int(duration)
    data_dir = data_dir.resolve()
    run_dir = (run_dir or data_dir / f"run-{secrets.token_hex(8)}").resolve()
    if data_dir.is_relative_to(run_dir) or (run_dir.exists() and
                                            (not run_dir.is_dir() or any(run_dir.iterdir()))):
        raise ValueError(f"--run-dir must be a fresh directory separate from launcher files: {run_dir}")
    reserved = {data_dir / name for name in ("soak.pid", "soak.log", "soak.run.json", "soak.lock")}
    if any(run_dir.is_relative_to(path) for path in reserved):
        raise ValueError("--run-dir overlaps launcher state")
    cmd = [PYTHON, str(SOAK_SCRIPT), "--run-dir", str(run_dir), "--seconds", str(seconds)]
    for option, path in (("--corpus", corpus), ("--baseline", baseline), ("--baseline-eval", baseline_eval)):
        if path is not None:
            path = path.resolve()
            if path in reserved or not path.is_file() or not path.stat().st_size or not os.access(path, os.R_OK):
                raise ValueError(f"{option} must be a readable nonempty file: {path}")
            cmd.extend([option, str(path)])
    env = dict(os.environ, PYTHONUTF8="1", YUKI_ALLOW_CPU_TRAINING="1")
    data_dir.mkdir(parents=True, exist_ok=True)
    foreground = seconds < FULL_SECONDS
    with _launch_lock(data_dir):
        recorded, _ = _run_state(data_dir)
        for pid in {_read_pid(data_dir), recorded}:
            if pid is not None and _is_alive(pid):
                print(f"Soak already active: PID={pid}", file=sys.stderr)
                return 1
        _clear_run(data_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"Run directory: {run_dir}", flush=True)
        if foreground:
            print(f"Running smoke soak for {seconds}s (foreground)...", flush=True)
            proc = subprocess.Popen([*cmd, "--smoke"], env=env)
        else:
            log = _log_file(data_dir)
            with log.open("w", encoding="utf-8") as output:
                proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=output,
                                        stderr=subprocess.STDOUT, **_background_options())
        try:
            state = {"pid": proc.pid, "run_dir": str(run_dir)}
            (data_dir / "soak.run.json").write_text(json.dumps(state), encoding="utf-8")
            _pid_file(data_dir).write_text(str(proc.pid), encoding="ascii")
        except OSError:
            _request_cancel(run_dir)
            _clear_run(data_dir)
            raise
    try:
        if foreground:
            return proc.wait()
        print(f"Soak starting: PID={proc.pid}, log={log}", flush=True)
        return _wait_for_start(proc, run_dir, startup_timeout)
    finally:
        if proc.poll() is not None:
            with _launch_lock(data_dir):
                if _run_path(data_dir, proc.pid) == run_dir:
                    _clear_run(data_dir)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Yuki soak test launcher.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "runs" / "soak",
                        help="launcher state and parent of fresh run directories")
    parser.add_argument("--run-dir", type=Path, help="override the fresh run directory")
    parser.add_argument("--corpus", type=Path, help="local corpus (required to launch)")
    parser.add_argument("--baseline", type=Path, help="optional checkpoint; otherwise train one step")
    parser.add_argument("--baseline-eval", type=Path, help="optional evaluation for --baseline")
    parser.add_argument("--duration-hours", type=float, default=float(DEFAULT_HOURS),
                        help=f"soak duration in hours (default: {DEFAULT_HOURS} = 1 week)")
    parser.add_argument("--startup-timeout", type=float, default=STARTUP_TIMEOUT,
                        help="seconds to wait for first accepted work (default: 360; exit 3 if still starting)")
    parser.add_argument("--smoke", action="store_true",
                        help=f"short {SMOKE_SECONDS}s smoke run (foreground)")
    parser.add_argument("--status", action="store_true",
                        help="check status of a running soak")
    parser.add_argument("--stop", action="store_true",
                        help="stop a running soak")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)

    try:
        if args.status:
            return cmd_status(data_dir)
        if args.stop:
            return cmd_stop(data_dir)
        return cmd_run(data_dir, args.duration_hours, args.smoke, run_dir=args.run_dir,
                       corpus=args.corpus, baseline=args.baseline, baseline_eval=args.baseline_eval,
                       startup_timeout=args.startup_timeout)
    except (OSError, ValueError) as exc:
        print(f"Cannot launch soak: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
