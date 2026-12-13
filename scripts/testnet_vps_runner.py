#!/usr/bin/env python3
"""Yuki tYuki Testnet — VPS coordinator runner.

This script runs ON the VPS (uploaded by testnet_deploy.py).
It manages the full coordinator lifecycle.

Commands:
    python3 testnet_vps_runner.py init    # one-time setup
    python3 testnet_vps_runner.py serve   # start coordinator (foreground)
    python3 testnet_vps_runner.py status  # show balances and work status
    python3 testnet_vps_runner.py stop    # kill coordinator process
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

DATA_DIR = ROOT / "data"
RUNTIME_DIR = ROOT / "runtime"
WALLETS_DIR = ROOT / "wallets"
LOGS_DIR = ROOT / "logs"
FIXTURES_DIR = ROOT / "fixtures"
CONFIG_PATH = ROOT / "config.json"
PID_PATH = DATA_DIR / "server.pid"

NODE_PASSWORD = "tyuki-testnet-node-2026"
WORKER_PASSWORD = "tyuki-testnet-worker-2026"
WINDOW_ID = "tyuki-window-1"
WINDOW_CAP = "10000"
ASSIGNMENT_STEPS = 32
BASELINE_STEPS = 60

# Small but real model — same config must be used consistently
MODEL_ARGS = [
    "--context", "32", "--n-layer", "2", "--n-head", "2",
    "--d-model", "64", "--d-ff", "128", "--batch", "8",
    "--eval-batch", "8", "--lr", "0.003",
]


def _env(extra: dict | None = None) -> dict:
    e = os.environ.copy()
    e["PYTHONPATH"] = str(SRC)
    e["PYTHONUTF8"] = "1"
    e["PYTHONUNBUFFERED"] = "1"
    e["OMP_NUM_THREADS"] = "2"
    e["YUKI_NODE_PASSWORD"] = NODE_PASSWORD
    e["YUKI_WORKER_PASSWORD"] = WORKER_PASSWORD
    e["YUKI_ALLOW_CPU_TRAINING"] = "1"
    if extra:
        e.update(extra)
    return e


def _run(args: list, *, timeout: int = 600, label: str = "",
         ignore_error: bool = False) -> str:
    if label:
        print(f"  [{label}]", flush=True)
    cmd = [sys.executable, "-B"] + args
    r = subprocess.run(
        cmd, cwd=str(ROOT), env=_env(),
        capture_output=True, text=True, timeout=timeout,
    )
    if r.returncode != 0 and not ignore_error:
        snippet = (r.stderr or r.stdout or "")[-600:]
        raise RuntimeError(f"Command failed ({label or args[1]}):\n{snippet}")
    return r.stdout.strip()


def _run_json(args: list, *, timeout: int = 600, label: str = "") -> dict:
    return json.loads(_run(args, timeout=timeout, label=label))


def _wait_server(port: int, timeout: float = 45.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                json.loads(r.read())
            return
        except (URLError, json.JSONDecodeError, OSError):
            time.sleep(0.4)
    raise RuntimeError(f"Server on port {port} did not respond within {timeout:.0f}s")


def _wallet_address(wallet_path: Path) -> str:
    """Read the account address from an encrypted wallet backup."""
    from yuki.crypto.backup import decrypt_backup, inspect_backup
    from yuki.crypto.wallet import Wallet

    blob = wallet_path.read_bytes()
    seed = decrypt_backup(blob, WORKER_PASSWORD)
    meta = inspect_backup(blob)
    w = Wallet(seed, account=meta["account"],
               network=meta.get("network", "yuki-testnet"))
    return w.address().hex()


def _server_port() -> int | None:
    rt = DATA_DIR / "node-runtime.json"
    if not rt.exists():
        return None
    try:
        return int(json.loads(rt.read_text())["port"])
    except (KeyError, ValueError, json.JSONDecodeError):
        return None


# ---------------------------------------------------------------------------
# init
# ---------------------------------------------------------------------------

def cmd_init(_args):
    if CONFIG_PATH.exists():
        print("Node already initialized. Remove config.json to re-init.")
        return

    for d in (DATA_DIR, RUNTIME_DIR, WALLETS_DIR, LOGS_DIR, FIXTURES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # Minimal corpus embedded inline if fixture not present
    corpus_path = FIXTURES_DIR / "corpus.txt"
    if not corpus_path.exists():
        # Use Alice in Wonderland excerpt (public domain)
        excerpt = (
            "Alice was beginning to get very tired of sitting by her sister on the "
            "bank, and of having nothing to do: once or twice she had peeped into "
            "the book her sister was reading, but it had no pictures or conversations "
            "in it, and what is the use of a book, thought Alice, without pictures "
            "or conversations? So she was considering in her own mind (as well as "
            "she could, for the hot day made her feel very sleepy and stupid), "
            "whether the pleasure of making a daisy-chain would be worth the trouble "
            "of getting up and picking the daisies, when suddenly a White Rabbit with "
            "pink eyes ran close by her.\n"
        ) * 400
        corpus_path.write_text(excerpt, encoding="utf-8")

    # ---- Step 1: Train two independent baselines (different seeds) ----
    print("Step 1/8: Training baselines (CPU)...")
    baselines: dict[str, Path] = {}
    reports: dict[str, dict] = {}
    for machine, seed in (("101", "20261212"), ("154", "20261213")):
        bpath = RUNTIME_DIR / f"baseline-{machine}.pt"
        rpath = RUNTIME_DIR / f"baseline-{machine}-report.json"
        if bpath.exists():
            print(f"  Baseline-{machine}: already exists, skipping")
        else:
            _run(["-m", "yuki.text_lm", "train",
                  "--corpus", str(corpus_path),
                  "--checkpoint", str(bpath),
                  "--report", str(rpath),
                  "--steps", str(BASELINE_STEPS),
                  "--device", "cpu",
                  "--seed", seed,
                  *MODEL_ARGS],
                 label=f"train-baseline-{machine}", timeout=600)
            print(f"  Baseline-{machine}: done")
        baselines[machine] = bpath
        reports[machine] = json.loads(rpath.read_text())

    # ---- Step 2: Create worker wallets ----
    print("Step 2/8: Creating worker wallets...")
    workers: dict[str, str] = {}
    for machine in ("101", "154"):
        wpath = WALLETS_DIR / f"worker-{machine}.yukibak"
        if wpath.exists():
            workers[machine] = _wallet_address(wpath)
            print(f"  worker-{machine}: existing ({workers[machine][:16]}...)")
        else:
            info = _run_json(["-m", "yuki.text_dispatch", "init-wallet",
                              "--wallet", str(wpath),
                              "--account", f"worker-{machine}",
                              "--network", "yuki-testnet",
                              "--password-env", "YUKI_WORKER_PASSWORD"],
                             label=f"init-wallet-{machine}")
            workers[machine] = info["address"]
            print(f"  worker-{machine}: {workers[machine][:16]}...")

    # ---- Step 3: Create treasury wallet ----
    print("Step 3/8: Creating treasury wallet...")
    treasury_path = WALLETS_DIR / "treasury.yukibak"
    if treasury_path.exists():
        treasury_address = _wallet_address(treasury_path)
        print(f"  treasury: existing ({treasury_address[:16]}...)")
    else:
        tinfo = _run_json(["-m", "yuki.text_dispatch", "init-wallet",
                           "--wallet", str(treasury_path),
                           "--account", "testnet-treasury",
                           "--network", "yuki-testnet",
                           "--password-env", "YUKI_WORKER_PASSWORD"],
                          label="init-wallet-treasury")
        treasury_address = tinfo["address"]
        print(f"  treasury: {treasury_address[:16]}...")

    # ---- Step 4: Init node ----
    print("Step 4/8: Initializing NativeNode...")
    _run(["-m", "yuki.node_cli", "--data-dir", str(DATA_DIR),
          "init", "--network", "yuki-testnet",
          "--wallet-account", "testnet-producer",
          "--treasury", treasury_address,
          "--window-cap", WINDOW_CAP,
          "--password-env", "YUKI_NODE_PASSWORD"],
         label="node-init")

    # ---- Step 5: Temporarily start server to register wallets ----
    print("Step 5/8: Registering wallets (temporary server)...")
    serve_log = open(LOGS_DIR / "serve-register.log", "w")
    serve_proc = subprocess.Popen(
        [sys.executable, "-B", "-m", "yuki.node_cli",
         "--data-dir", str(DATA_DIR), "serve",
         "--password-env", "YUKI_NODE_PASSWORD",
         "--text-dispatch"],
        cwd=str(ROOT), env=_env(),
        stdout=serve_log, stderr=subprocess.STDOUT,
    )
    try:
        rt_path = DATA_DIR / "node-runtime.json"
        deadline = time.monotonic() + 40
        port = None
        while time.monotonic() < deadline:
            if serve_proc.poll() is not None:
                raise RuntimeError("Registration server exited early")
            if rt_path.exists():
                try:
                    port = int(json.loads(rt_path.read_text())["port"])
                    break
                except (KeyError, ValueError, json.JSONDecodeError):
                    pass
            time.sleep(0.3)
        if port is None:
            raise RuntimeError("Server did not write node-runtime.json")
        _wait_server(port)
        base = f"http://127.0.0.1:{port}"

        _run(["-m", "yuki.text_dispatch", "register-wallet",
              "--wallet", str(treasury_path), "--url", base,
              "--password-env", "YUKI_WORKER_PASSWORD"],
             label="register-treasury")
        for machine in ("101", "154"):
            _run(["-m", "yuki.text_dispatch", "register-wallet",
                  "--wallet", str(WALLETS_DIR / f"worker-{machine}.yukibak"),
                  "--url", base,
                  "--password-env", "YUKI_WORKER_PASSWORD"],
                 label=f"register-{machine}")
            print(f"  worker-{machine} registered")
    finally:
        serve_proc.terminate()
        serve_log.close()
        try:
            serve_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            serve_proc.kill()

    # ---- Step 6: Create task descriptors ----
    print("Step 6/8: Creating task descriptors...")
    assignments: dict[str, list] = {}
    for machine in ("101", "154"):
        assignments[machine] = []
        bpath = baselines[machine]
        total_steps = int(reports[machine]["run"]["total_steps"])
        task_id = f"tyuki-{machine}-r0"
        apath = RUNTIME_DIR / f"assignment-{machine}.json"
        if apath.exists():
            apath.unlink()
        make_out = _run_json(["-m", "yuki.text_dispatch", "make-task",
                              "--baseline", str(bpath),
                              "--corpus", str(corpus_path),
                              "--account", workers[machine],
                              "--steps", str(ASSIGNMENT_STEPS),
                              "--task-id", task_id,
                              "--device", "cuda",
                              "--out", str(apath)],
                             label=f"make-task-{machine}")
        assignments[machine].append({
            "task_id": task_id,
            "assignment_digest": make_out["assignment_digest"],
            "assignment_path": str(apath),
            "work_units": make_out["work_units"],
            "baseline": str(bpath),
            "start_step": total_steps,
            "end_step": total_steps + ASSIGNMENT_STEPS,
        })
        print(f"  worker-{machine}: task {task_id} digest={make_out['assignment_digest'][:16]}...")

    # ---- Step 7: Register tasks with node ----
    print("Step 7/8: Registering tasks on the chain...")
    for machine in ("101", "154"):
        for t in assignments[machine]:
            _run(["-m", "yuki.node_cli", "--data-dir", str(DATA_DIR),
                  "register-text-task",
                  "--assignment", t["assignment_path"],
                  "--baseline", t["baseline"],
                  "--corpus", str(corpus_path),
                  "--day", "0",
                  "--window-id", WINDOW_ID,
                  "--password-env", "YUKI_NODE_PASSWORD"],
                 label=f"register-{t['task_id']}")
            print(f"  Registered: {t['task_id']}")

    # ---- Step 8: Save config ----
    print("Step 8/8: Writing config.json...")
    config = {
        "network": "yuki-testnet",
        "token_symbol": "tYuki",
        "treasury_address": treasury_address,
        "workers": workers,
        "assignments": assignments,
        "window_id": WINDOW_ID,
        "corpus_path": str(corpus_path),
        "baseline_steps": BASELINE_STEPS,
        "assignment_steps": ASSIGNMENT_STEPS,
    }
    CONFIG_PATH.write_text(json.dumps(config, indent=2))

    print(f"\n{'='*60}")
    print("tYuki Testnet initialized!")
    print(f"  Token:    tYuki")
    print(f"  Treasury: {treasury_address[:20]}...")
    for m, addr in workers.items():
        adigest = assignments[m][0]["assignment_digest"]
        print(f"  Worker-{m}: {addr[:20]}...  task={adigest[:16]}...")
    print(f"{'='*60}")
    print("Next: python3 testnet_vps_runner.py serve")


# ---------------------------------------------------------------------------
# serve
# ---------------------------------------------------------------------------

def cmd_serve(_args):
    if not CONFIG_PATH.exists():
        raise SystemExit("Run 'init' first.")
    print("Starting tYuki coordinator...", flush=True)
    # Generate a lan.token if it doesn't exist yet
    lan_token_path = DATA_DIR / "lan.token"
    if not lan_token_path.exists():
        import secrets as _secrets
        lan_token_path.write_text(_secrets.token_urlsafe(48))
        print(f"  Generated lan.token")
    env = _env({"YUKI_AUDIT_PARALLEL": "2", "YUKI_TRUST_CROSS_BACKEND": "0"})
    proc = subprocess.Popen(
        [sys.executable, "-B", "-m", "yuki.node_cli",
         "--data-dir", str(DATA_DIR), "serve",
         "--password-env", "YUKI_NODE_PASSWORD",
         "--text-dispatch",
         "--allow-lan",
         "--lan-token-file", str(lan_token_path),
         "--host", "0.0.0.0",
         "--port", "38025"],
        cwd=str(ROOT), env=env,
    )
    PID_PATH.write_text(str(proc.pid))
    # Wait for startup
    deadline = time.monotonic() + 45
    port = None
    rt_path = DATA_DIR / "node-runtime.json"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise SystemExit("Coordinator exited unexpectedly")
        if rt_path.exists():
            try:
                port = int(json.loads(rt_path.read_text())["port"])
                break
            except (KeyError, ValueError, json.JSONDecodeError):
                pass
        time.sleep(0.3)
    if port is None:
        raise SystemExit("Server did not start in 45s")
    _wait_server(port)
    (DATA_DIR / "server.port").write_text(str(port))
    print(f"Coordinator running on 0.0.0.0:{port} (LAN mode)", flush=True)
    print(f"API: http://117.55.237.77:{port}/health (requires lan-token)", flush=True)
    print("Waiting for GPU workers to connect...", flush=True)
    try:
        proc.wait()
    except KeyboardInterrupt:
        print("\nStopping coordinator...")
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------

def cmd_status(_args):
    if not CONFIG_PATH.exists():
        print("Not initialized.")
        return
    cfg = json.loads(CONFIG_PATH.read_text())
    port = _server_port()
    if port is None:
        print("Coordinator: not running")
        return
    try:
        with urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            health = json.loads(r.read())
        print(f"Coordinator: running on port {port}")
        print(f"Network:     {health.get('network')}")
        print(f"Height:      {health.get('height')}")
        print(f"Token:       {cfg['token_symbol']}")
        print()
        for machine, address in cfg["workers"].items():
            try:
                with urlopen(f"http://127.0.0.1:{port}/balance/{address}",
                             timeout=3) as r:
                    bal = json.loads(r.read())
                print(f"Worker-{machine} ({address[:16]}...): "
                      f"{bal.get('balance', '0')} {cfg['token_symbol']}")
            except Exception:
                print(f"Worker-{machine}: balance unavailable")
    except Exception as exc:
        print(f"Coordinator: not reachable ({exc})")


# ---------------------------------------------------------------------------
# stop
# ---------------------------------------------------------------------------

def cmd_stop(_args):
    if PID_PATH.exists():
        pid = int(PID_PATH.read_text().strip())
        import signal as _signal
        try:
            os.kill(pid, _signal.SIGTERM)
            print(f"Sent SIGTERM to pid {pid}")
        except ProcessLookupError:
            print(f"Process {pid} not found")
        PID_PATH.unlink(missing_ok=True)
    else:
        print("No PID file; coordinator may not be running")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="tYuki Testnet VPS runner")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="one-time testnet initialization")
    sub.add_parser("serve", help="start coordinator server (foreground)")
    sub.add_parser("status", help="show testnet status")
    sub.add_parser("stop", help="stop coordinator process")
    args = parser.parse_args()
    {"init": cmd_init, "serve": cmd_serve,
     "status": cmd_status, "stop": cmd_stop}[args.cmd](args)


if __name__ == "__main__":
    main()
