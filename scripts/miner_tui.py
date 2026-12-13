#!/usr/bin/env python3
"""Yuki AI Network – XMRig-style TUI for the training miner.

Usage:
    python scripts/miner_tui.py [all yuki.miner options]
    python scripts/miner_tui.py --url http://relay:38080 \\
        --wallet D:/yuki/worker-101.yukibak --password-env YUKI_WORKER_PASSWORD \\
        --intensity 3

Keys while running:
    q  quit        h  help / keys        s  status snapshot
"""
from __future__ import annotations

import collections
import os
import re
import sys
import threading
import time
from decimal import Decimal
from pathlib import Path

# ── path setup ────────────────────────────────────────────────────────────────
_SCRIPTS = Path(__file__).resolve().parent
_SRC = _SCRIPTS.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# ── ANSI helpers ──────────────────────────────────────────────────────────────
RESET   = "\033[0m"
BOLD    = "\033[1m"
DIM     = "\033[2m"
RED     = "\033[31m"
GREEN   = "\033[32m"
YELLOW  = "\033[33m"
CYAN    = "\033[36m"
WHITE   = "\033[37m"
CLEAR   = "\033[2J\033[H"
HIDE_CURSOR = "\033[?25l"
SHOW_CURSOR = "\033[?25h"


def _enable_ansi() -> None:
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleMode(
                ctypes.windll.kernel32.GetStdHandle(-11), 7)
        except Exception:
            pass


def _term_width() -> int:
    try:
        import shutil
        return max(60, shutil.get_terminal_size().columns)
    except Exception:
        return 80


def _bar(fraction: float, width: int = 28) -> str:
    filled = int(min(fraction, 1.0) * width)
    return GREEN + "█" * filled + DIM + "░" * (width - filled) + RESET


def _fmt_dur(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    s = int(seconds)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


# ── Shared state ──────────────────────────────────────────────────────────────

class SharedState:
    """Thread-safe container read by the render loop, written by the miner thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # config (populated once at startup)
        self.account: str = "unknown"
        self.endpoint: str = "unknown"
        self.device: str = "cpu"
        self.torch_ver: str = "unknown"
        self.threads: int = 1
        self.intensity: int = 2
        self.intensity_label: str = "normal"
        self.intensity_steps: int = 32
        self.start_wall: float = time.time()
        # live stats (synced from session)
        self.accepted: int = 0
        self.rejected: int = 0
        self.idle_polls: int = 0
        self.retries: int = 0
        self.total_weight: Decimal = Decimal(0)
        self.end_to_end_seconds: float = 0.0
        # current job
        self.current_digest: str | None = None
        self.current_targets: int = 0
        self.current_task_id: str | None = None
        self.current_wall_start: float | None = None
        self.last_job_seconds: float | None = None  # duration of last completed job
        # log ring buffer
        self.log: collections.deque = collections.deque(maxlen=30)
        # miner session (set by runner thread)
        self.session = None
        # stop signal
        self.stopped: bool = False
        self.stop_reason: str = ""

    # ── thread-safe getters ──────────────────────────────────────────────────

    def snapshot(self) -> dict:
        with self._lock:
            return {k: v for k, v in self.__dict__.items()
                    if not k.startswith("_") and k not in ("log", "session")}

    def push_log(self, ts: str, msg: str) -> None:
        with self._lock:
            self.log.append((ts, msg))

    def log_snapshot(self) -> list:
        with self._lock:
            return list(self.log)

    def sync_from_session(self) -> None:
        sess = self.session
        if sess is None:
            return
        with self._lock:
            self.accepted     = sess.total_accepted
            self.rejected     = sess.total_rejected
            self.idle_polls   = sess.total_idle_polls
            self.retries      = sess.retries
            self.total_weight = sess.total_weight
            self.end_to_end_seconds = sess.end_to_end_seconds
            cur = sess._current
            if cur is not None:
                if self.current_digest != cur.assignment_digest[:16]:
                    # new job started
                    if self.current_wall_start is not None:
                        self.last_job_seconds = time.time() - self.current_wall_start
                    self.current_wall_start = time.time()
                self.current_digest  = cur.assignment_digest[:16]
                self.current_targets = cur.work_units
            else:
                if self.current_digest is not None and self.current_wall_start is not None:
                    self.last_job_seconds = time.time() - self.current_wall_start
                self.current_digest     = None
                self.current_wall_start = None
                self.current_task_id    = None


# ── Console interceptor ───────────────────────────────────────────────────────

_JOB_RE      = re.compile(r"\[job\]\s+(\w+)\s+targets=(\d+)")
_ACCEPT_RE   = re.compile(r"\[accepted\]")
_TASK_ID_RE  = re.compile(r"task[_\s]*id[=\s]+(\S+)")

def make_console(state: SharedState):
    def console(msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        state.push_log(ts, msg)
        with state._lock:
            m = _JOB_RE.search(msg)
            if m and state.current_wall_start is None:
                state.current_wall_start = time.time()
                state.current_digest = m.group(1)
                state.current_targets = int(m.group(2))
            mid = _TASK_ID_RE.search(msg)
            if mid:
                state.current_task_id = mid.group(1)
    return console


# ── Rendering ─────────────────────────────────────────────────────────────────

_YUKI_ART = (
    f"{YELLOW}  ╔╗ ╦ ╦╦╔═╦\n"
    f"  ╚╗╚╦╝╠╩╗║\n"
    f"  ╚╝ ╩ ╩ ╩╩═╝{RESET}"
)

def _ansi_len(s: str) -> int:
    return len(re.sub(r"\033\[[^m]*m", "", s))


def _pad(s: str, width: int) -> str:
    return s + " " * max(0, width - _ansi_len(s))


def render_frame(state: SharedState, W: int) -> list[str]:
    state.sync_from_session()
    snap = state.snapshot()
    log  = state.log_snapshot()

    lines: list[str] = []
    sep = DIM + "─" * W + RESET

    # ── header ────────────────────────────────────────────────────────────────
    ilabel = snap["intensity_label"]
    isteps = snap["intensity_steps"]
    igear  = snap["intensity"]

    lines.append(BOLD + "┌" + "─" * (W - 2) + "┐" + RESET)
    title = (f" {YELLOW}⬡  YUKI AI MINER{RESET}  "
             f"{DIM}│{RESET}  intensity: {CYAN}{igear}/{ilabel}{RESET}"
             f"  {DIM}({isteps} steps / task){RESET}")
    pad = W - 2 - _ansi_len(title)
    lines.append("│" + title + " " * max(0, pad) + "│")
    ep = snap["endpoint"][:45]
    acc = snap["account"][:16] + "..."
    ep_line = f" {DIM}endpoint {RESET}{CYAN}{ep}{RESET}  {DIM}account {RESET}{acc}"
    lines.append("│" + _pad(ep_line, W - 2) + "│")
    lines.append("└" + "─" * (W - 2) + "┘")
    lines.append("")

    # ── device / uptime ───────────────────────────────────────────────────────
    up = time.time() - snap["start_wall"]
    dev_line = (f"  {DIM}DEVICE  {RESET}{GREEN}{snap['device']}{RESET}"
                f"  {DIM}torch {RESET}{snap['torch_ver']}"
                f"  {DIM}threads {RESET}{snap['threads']}")
    up_line  = f"  {DIM}UPTIME  {RESET}{_fmt_dur(up)}"
    lines.append(dev_line)
    lines.append(up_line)
    lines.append("")

    # ── current job ───────────────────────────────────────────────────────────
    lines.append(sep)
    lines.append(BOLD + "  CURRENT JOB" + RESET)

    cdig   = snap["current_digest"]
    ctgt   = snap["current_targets"]
    cstart = snap["current_wall_start"]
    clast  = snap["last_job_seconds"]
    isteps_n = snap["intensity_steps"]

    if cdig and cstart:
        elapsed   = time.time() - cstart
        est_total = clast if clast else isteps_n * 2.5  # ~2.5s/step default
        fraction  = min(elapsed / est_total, 0.99) if est_total > 0 else 0
        pct       = int(fraction * 100)
        remain    = max(0.0, est_total - elapsed)

        tid = snap.get("current_task_id") or ""
        tid_part = f"  {DIM}task   {RESET}{WHITE}{cdig}...{RESET}"
        if tid:
            tid_part += f"  {DIM}({tid}){RESET}"
        lines.append(tid_part)
        lines.append(f"  {DIM}tokens {RESET}{ctgt:,}")
        lines.append(f"  {DIM}elapsed{RESET}  {_fmt_dur(elapsed)}"
                     f"   {DIM}est. remain{RESET}  ~{_fmt_dur(remain)}")
        bar_w = max(20, W - 20)
        lines.append(f"  {DIM}progress{RESET} {_bar(fraction, bar_w // 2)} "
                     f"{YELLOW}{pct}%{RESET}")
    else:
        lines.append(f"  {DIM}waiting for next job...{RESET}")

    lines.append("")

    # ── stats ─────────────────────────────────────────────────────────────────
    lines.append(sep)
    lines.append(BOLD + "  STATS" + RESET)

    acc_n  = snap["accepted"]
    rej_n  = snap["rejected"]
    idle_n = snap["idle_polls"]
    wt     = int(snap["total_weight"])
    e2e    = snap["end_to_end_seconds"]
    rate   = wt / e2e if e2e > 0 else 0.0

    rej_col = RED if rej_n > 0 else GREEN
    lines.append(
        f"  {DIM}accepted {RESET}{GREEN}{acc_n}{RESET}"
        f"   {DIM}rejected {RESET}{rej_col}{rej_n}{RESET}"
        f"   {DIM}idle polls {RESET}{idle_n}"
        f"   {DIM}retries {RESET}{snap['retries']}"
    )
    lines.append(
        f"  {DIM}tokens   {RESET}{wt:,}"
        f"   {DIM}avg speed {RESET}{CYAN}{rate:.1f} tok/s{RESET}"
        f"  {DIM}(end-to-end){RESET}"
    )
    lines.append("")

    # ── log ───────────────────────────────────────────────────────────────────
    lines.append(sep)
    lines.append(BOLD + "  LOG" + RESET)

    log_rows = log[-(max(5, W // 15)):]
    for ts, msg in log_rows:
        if "[accepted]" in msg:
            col = GREEN
        elif "[rejected]" in msg:
            col = RED
        elif "[job]" in msg:
            col = CYAN
        elif any(x in msg for x in ("[retry]", "[skip]", "[stop]")):
            col = YELLOW
        elif "error" in msg.lower():
            col = RED + DIM
        else:
            col = DIM
        raw = re.sub(r"\s+", " ", msg)[:W - 13]
        lines.append(f"  {DIM}{ts}{RESET}  {col}{raw}{RESET}")

    lines.append("")
    lines.append(sep)
    lines.append(f"  {DIM}q=quit   s=status snapshot   h=help{RESET}")

    return lines


# ── Render loop ───────────────────────────────────────────────────────────────

def render_loop(state: SharedState, stop: threading.Event) -> None:
    _enable_ansi()
    sys.stdout.write(HIDE_CURSOR)
    sys.stdout.flush()
    try:
        while not stop.is_set():
            W = _term_width()
            frame = render_frame(state, W)
            out = CLEAR + "\n".join(frame) + "\n"
            sys.stdout.write(out)
            sys.stdout.flush()
            time.sleep(0.5)
    finally:
        sys.stdout.write(SHOW_CURSOR)
        sys.stdout.flush()


# ── Keyboard input ────────────────────────────────────────────────────────────

def kbd_loop(state: SharedState, stop: threading.Event) -> None:
    if os.name == "nt":
        import msvcrt
        while not stop.is_set():
            if msvcrt.kbhit():
                try:
                    key = msvcrt.getch().decode("utf-8", errors="ignore").lower()
                except Exception:
                    key = ""
                _handle_key(key, state, stop)
            time.sleep(0.05)
    else:
        import select
        import termios
        import tty
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            while not stop.is_set():
                r, _, _ = select.select([sys.stdin], [], [], 0.05)
                if r:
                    key = sys.stdin.read(1).lower()
                    _handle_key(key, state, stop)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _handle_key(key: str, state: SharedState, stop: threading.Event) -> None:
    ts = time.strftime("%H:%M:%S")
    if key == "q":
        with state._lock:
            state.stop_reason = "user quit"
            state.stopped = True
        stop.set()
    elif key == "h":
        state.push_log(ts, "[help] keys: q=quit  s=status snapshot  h=help")
    elif key == "s":
        snap = state.snapshot()
        msg = (f"[snap] accepted={snap['accepted']} rejected={snap['rejected']} "
               f"tokens={int(snap['total_weight'])} idle_polls={snap['idle_polls']}")
        state.push_log(ts, msg)


# ── Main ──────────────────────────────────────────────────────────────────────

def main(argv=None) -> int:
    from yuki import miner as miner_mod
    from yuki.miner import (
        MinerError, WorkdirLock,
        apply_thread_environment, configure_cpu_backend,
        load_dispatch, load_wallet, parse_config, resolve_endpoint,
        INTENSITY_LABELS, INTENSITY_STEPS,
    )

    # ── parse config (re-use miner's parser) ──────────────────────────────────
    try:
        config, args = parse_config(argv)
    except SystemExit:
        return 0
    except (MinerError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        from yuki.miner import dry_run_summary, read_wallet_metadata
        base = resolve_endpoint(config, load_dispatch())
        print(dry_run_summary(config, base, read_wallet_metadata(config.wallet)))
        return 0

    apply_thread_environment(config.threads)
    dispatcher = load_dispatch()
    base = resolve_endpoint(config, dispatcher)

    # read password
    from yuki.miner import _read_password
    password = _read_password(config)
    try:
        wallet = load_wallet(config.wallet, password, config.key_version)
    finally:
        password = None

    if config.user and wallet.address().hex() != config.user:
        print("miner error: wallet address doesn't match --user", file=sys.stderr)
        return 1

    backend = configure_cpu_backend(config.threads)

    # ── build shared state ────────────────────────────────────────────────────
    state = SharedState()
    state.account        = wallet.address().hex()
    state.endpoint       = base
    state.device         = backend.device
    state.torch_ver      = backend.torch_version
    state.threads        = backend.threads
    state.intensity      = config.intensity
    state.intensity_label = INTENSITY_LABELS[config.intensity]
    state.intensity_steps = INTENSITY_STEPS[config.intensity]
    state.start_wall     = time.time()

    stop_event = threading.Event()
    console_fn = make_console(state)

    # ── start TUI threads ─────────────────────────────────────────────────────
    render_t = threading.Thread(target=render_loop, args=(state, stop_event), daemon=True)
    kbd_t    = threading.Thread(target=kbd_loop,    args=(state, stop_event), daemon=True)
    render_t.start()
    kbd_t.start()

    # ── run miner in background thread ────────────────────────────────────────
    from yuki.miner import MinerSession

    def run_miner() -> None:
        try:
            with WorkdirLock(config.workdir):
                session = MinerSession(
                    config, wallet, base, dispatcher,
                    backend=backend, console=console_fn)
                state.session = session
                session.run()
        except (MinerError, OSError, ValueError) as exc:
            with state._lock:
                state.stop_reason = str(exc)
            state.push_log(time.strftime("%H:%M:%S"), f"[error] {exc}")
        except Exception as exc:                      # noqa: BLE001
            with state._lock:
                state.stop_reason = str(exc)
            state.push_log(time.strftime("%H:%M:%S"), f"[fatal] {exc}")
        finally:
            stop_event.set()

    miner_t = threading.Thread(target=run_miner, daemon=True)
    miner_t.start()

    # ── wait ──────────────────────────────────────────────────────────────────
    try:
        stop_event.wait()
    except KeyboardInterrupt:
        with state._lock:
            state.stop_reason = "interrupted"
        stop_event.set()

    # restore terminal
    sys.stdout.write(SHOW_CURSOR + CLEAR)
    sys.stdout.flush()

    reason = state.stop_reason or "miner stopped"
    print(f"\nStopped: {reason}\n")

    snap = state.snapshot()
    print(f"Session summary  accepted={snap['accepted']} rejected={snap['rejected']}"
          f"  tokens={int(snap['total_weight'])}  uptime={_fmt_dur(time.time() - snap['start_wall'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
