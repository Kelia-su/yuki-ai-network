"""soak_test.py — Yuki soak test launcher.

Wraps scripts/local_soak_2h.py for long-running unattended runs.

Usage:
    # one-week soak (detached background process)
    python scripts/soak_test.py --data-dir /tmp/soak-run

    # 10-minute smoke run (foreground)
    python scripts/soak_test.py --smoke

    # check status of a running soak
    python scripts/soak_test.py --status --data-dir /tmp/soak-run

    # stop a running soak
    python scripts/soak_test.py --stop --data-dir /tmp/soak-run
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOAK_SCRIPT = ROOT / "scripts" / "local_soak_2h.py"
PYTHON = sys.executable

SMOKE_SECONDS = 600          # 10 minutes
DEFAULT_HOURS = 168          # 1 week


def _pid_file(data_dir: Path) -> Path:
    return data_dir / "soak.pid"


def _log_file(data_dir: Path) -> Path:
    return data_dir / "soak.log"


def _read_pid(data_dir: Path) -> int | None:
    p = _pid_file(data_dir)
    if not p.exists():
        return None
    try:
        return int(p.read_text().strip())
    except (ValueError, OSError):
        return None


def _is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


def cmd_status(data_dir: Path) -> int:
    pid = _read_pid(data_dir)
    if pid is None:
        print("no soak.pid found — soak not running or data-dir wrong")
        return 1
    alive = _is_alive(pid)
    print(f"PID {pid}: {'running' if alive else 'stopped'}")
    log = _log_file(data_dir)
    if log.exists():
        lines = log.read_text(errors="replace").splitlines()
        print(f"\nLast {min(20, len(lines))} lines of {log}:")
        for line in lines[-20:]:
            print(" ", line)
    return 0 if alive else 1


def cmd_stop(data_dir: Path) -> int:
    pid = _read_pid(data_dir)
    if pid is None:
        print("no soak.pid found")
        return 1
    if not _is_alive(pid):
        print(f"PID {pid} is not running")
        _pid_file(data_dir).unlink(missing_ok=True)
        return 0
    os.kill(pid, signal.SIGTERM)
    print(f"sent SIGTERM to PID {pid}")
    for _ in range(20):
        time.sleep(0.5)
        if not _is_alive(pid):
            print("process stopped")
            _pid_file(data_dir).unlink(missing_ok=True)
            return 0
    print("process did not stop within 10s")
    return 1


def cmd_run(data_dir: Path, duration_hours: float, smoke: bool) -> int:
    data_dir.mkdir(parents=True, exist_ok=True)

    if smoke or duration_hours * 3600 <= SMOKE_SECONDS * 2:
        # Foreground smoke run
        seconds = SMOKE_SECONDS if smoke else int(duration_hours * 3600)
        cmd = [PYTHON, str(SOAK_SCRIPT), "--smoke", "--seconds", str(seconds)]
        print(f"Running smoke soak for {seconds}s (foreground)...")
        return subprocess.call(cmd)

    # Long run: detach
    seconds = int(duration_hours * 3600)
    log = _log_file(data_dir)
    cmd = [PYTHON, str(SOAK_SCRIPT), "--seconds", str(seconds)]
    env = dict(os.environ, PYTHONUTF8="1")

    with open(log, "w") as fout:
        proc = subprocess.Popen(
            cmd,
            stdout=fout,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )

    _pid_file(data_dir).write_text(str(proc.pid))
    print(f"Soak started: PID={proc.pid}, duration={duration_hours:.1f}h")
    print(f"Log: {log}")
    print(f"Status: python scripts/soak_test.py --status --data-dir {data_dir}")
    print(f"Stop:   python scripts/soak_test.py --stop   --data-dir {data_dir}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Yuki soak test launcher.")
    parser.add_argument("--data-dir", default="/tmp/yuki-soak",
                        help="directory for PID file and log (default: /tmp/yuki-soak)")
    parser.add_argument("--duration-hours", type=float, default=float(DEFAULT_HOURS),
                        help=f"soak duration in hours (default: {DEFAULT_HOURS} = 1 week)")
    parser.add_argument("--smoke", action="store_true",
                        help=f"short {SMOKE_SECONDS}s smoke run (foreground)")
    parser.add_argument("--status", action="store_true",
                        help="check status of a running soak")
    parser.add_argument("--stop", action="store_true",
                        help="stop a running soak")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)

    if args.status:
        return cmd_status(data_dir)
    if args.stop:
        return cmd_stop(data_dir)
    return cmd_run(data_dir, args.duration_hours, args.smoke)


if __name__ == "__main__":
    sys.exit(main())
