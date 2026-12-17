#!/usr/bin/env python3
"""tYuki Testnet — consolidated operator admin tool.

Supersedes the one-off VPS scripts (settle_now.py, settle_final.py,
check_seal.py, settle2/3/4.py).  All subcommands drive yuki.node_cli via
subprocess on the remote VPS; credentials come from environment variables only.

Required environment variables:
    YUKI_VPS_HOST, YUKI_VPS_USER, YUKI_VPS_PASSWORD (or YUKI_VPS_KEY)
    YUKI_NODE_PASSWORD

Usage examples:
    python scripts/testnet_admin.py status
    python scripts/testnet_admin.py produce-blocks --count 4
    python scripts/testnet_admin.py resolve-disputes --day 3
    python scripts/testnet_admin.py ensure-dispute-row --day 3
    python scripts/testnet_admin.py seal-window --day 3 --window-id tyuki-window-4
    python scripts/testnet_admin.py balances
    python scripts/testnet_admin.py balances --address cabe866b...
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TESTNET_REMOTE = "/srv/yuki-testnet"
NODE_PASSWORD: str = ""


def _load_passwords() -> None:
    global NODE_PASSWORD
    NODE_PASSWORD = os.environ.get("YUKI_NODE_PASSWORD", "")
    if not NODE_PASSWORD:
        raise SystemExit(
            "Required environment variable not set: YUKI_NODE_PASSWORD\n"
            "  export YUKI_NODE_PASSWORD=..."
        )


def _connect(*, timeout: int = 20):
    import paramiko
    host = os.environ.get("YUKI_VPS_HOST")
    user = os.environ.get("YUKI_VPS_USER")
    password = os.environ.get("YUKI_VPS_PASSWORD")
    key_file = os.environ.get("YUKI_VPS_KEY")
    if not host or not user:
        raise SystemExit("Set YUKI_VPS_HOST and YUKI_VPS_USER")
    if not password and not key_file:
        raise SystemExit("Set YUKI_VPS_PASSWORD or YUKI_VPS_KEY")
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    try:
        client.load_host_keys(os.path.expanduser("~/.ssh/known_hosts"))
    except OSError:
        pass
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    try:
        client.connect(
            host, username=user, password=password,
            key_filename=key_file, timeout=timeout,
            allow_agent=False, look_for_keys=False,
        )
    except paramiko.SSHException as exc:
        raise SystemExit(
            f"Host key verification failed for {host}: {exc}.\n"
            f"Add the host: ssh-keyscan -H {host} >> ~/.ssh/known_hosts"
        ) from exc
    return client


def _exec(ssh, cmd: str, *, timeout: int = 120) -> tuple[str, int]:
    chan = ssh.get_transport().open_session()
    chan.settimeout(timeout)
    chan.exec_command(cmd)
    out_b = b""
    err_b = b""
    while True:
        if chan.recv_ready():
            out_b += chan.recv(65536)
        if chan.recv_stderr_ready():
            err_b += chan.recv_stderr(65536)
        if chan.exit_status_ready():
            break
        time.sleep(0.05)
    while chan.recv_ready():
        out_b += chan.recv(65536)
    while chan.recv_stderr_ready():
        err_b += chan.recv_stderr(65536)
    return (out_b + err_b).decode("utf-8", errors="replace"), chan.recv_exit_status()


def _must(ssh, cmd: str, label: str = "", *, timeout: int = 120) -> dict | str:
    td = TESTNET_REMOTE
    env = (
        f"PYTHONPATH={td}/src PYTHONUTF8=1 PYTHONUNBUFFERED=1 "
        f"YUKI_NODE_PASSWORD={shlex.quote(NODE_PASSWORD)} "
    )
    out, rc = _exec(ssh, f"cd {td} && {env} {cmd}", timeout=timeout)
    if rc != 0:
        raise RuntimeError(f"[{label}] rc={rc}\n{out[-600:]}")
    stripped = out.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass
    return stripped


def _node_cli(ssh, *args, label: str = "", timeout: int = 120) -> dict | str:
    td = TESTNET_REMOTE
    cmd = f"python3 -B -m yuki.node_cli --data-dir {td}/data " + " ".join(args)
    return _must(ssh, cmd, label=label, timeout=timeout)


# ---------------------------------------------------------------------------
# subcommands
# ---------------------------------------------------------------------------

def cmd_status(args, ssh) -> None:
    print("Chain status")
    result = _node_cli(ssh, "status", label="status")
    if isinstance(result, dict):
        for k, v in result.items():
            if isinstance(v, dict):
                for kk, vv in v.items():
                    print(f"  {k}.{kk}: {vv}")
            else:
                print(f"  {k}: {v}")
    else:
        print(result)


def cmd_produce_blocks(args, ssh) -> None:
    count = args.count
    print(f"Producing {count} block(s)...")
    for i in range(1, count + 1):
        try:
            block = _node_cli(
                ssh,
                "produce-block --password-env YUKI_NODE_PASSWORD",
                label=f"block {i}/{count}",
            )
            h = block.get("height", "?") if isinstance(block, dict) else "?"
            print(f"  block {i}: height={h}")
        except RuntimeError as exc:
            print(f"  block {i} failed: {exc}", file=sys.stderr)
            sys.exit(1)


def cmd_resolve_disputes(args, ssh) -> None:
    day = args.day
    print(f"Resolving disputes for day {day}...")
    try:
        result = _node_cli(
            ssh,
            f"resolve-disputes --day {day} --password-env YUKI_NODE_PASSWORD",
            label="resolve-disputes",
        )
        print(f"  OK: {result}")
    except RuntimeError as exc:
        print(f"  Skipped (may already be resolved): {exc}", file=sys.stderr)


def cmd_ensure_dispute_row(args, ssh) -> None:
    """Idempotently insert a resolved-disputes row for the given day.

    The disputes table schema is:
        CREATE TABLE disputes (day INTEGER PRIMARY KEY, resolved_at_day INTEGER NOT NULL)
    seal-window requires this row to exist before it will seal.  Using
    INSERT OR IGNORE makes this safe to run multiple times.
    """
    day = args.day
    print(f"Ensuring dispute row for day {day}...")
    # Get current_day from health endpoint or status
    try:
        result = _node_cli(ssh, "status", label="status-for-current-day")
        current_day = (
            result.get("node", {}).get("day") or result.get("day")
            if isinstance(result, dict) else None
        )
    except RuntimeError:
        current_day = day + 8  # fallback: use day + appeal window

    resolved_at = current_day if current_day is not None else day + 8
    td = TESTNET_REMOTE
    sql = (
        f"INSERT OR IGNORE INTO disputes(day, resolved_at_day) VALUES({day}, {resolved_at})"
    )
    db_glob = f"{td}/data/*.db"
    cmd = f"python3 -c \"import sqlite3,glob; db=sorted(glob.glob('{db_glob}'))[-1]; c=sqlite3.connect(db); c.execute('{sql}'); c.commit(); print('dispute row day={day} resolved_at={resolved_at}', 'rows affected:', c.total_changes)\""
    result = _must(ssh, cmd, label="ensure-dispute-row")
    print(f"  {result}")


def cmd_seal_window(args, ssh) -> None:
    day = args.day
    window_id = args.window_id
    cap_flag = f"--window-cap {args.window_cap}" if args.window_cap else ""
    age_flag = f"--min-age-days {args.min_age_days}" if args.min_age_days else "--min-age-days 0"
    print(f"Sealing window day={day} window_id={window_id}...")
    try:
        sealed = _node_cli(
            ssh,
            f"seal-window --day {day} --window-id {window_id} "
            f"{cap_flag} {age_flag} --password-env YUKI_NODE_PASSWORD",
            label="seal-window",
            timeout=180,
        )
        if isinstance(sealed, dict):
            print(f"  window_id:    {sealed.get('window_id')}")
            print(f"  total_weight: {sealed.get('total_weight')}")
            payouts = sealed.get("payouts", [])
            print(f"  payouts ({len(payouts)}):")
            for p in payouts:
                print(f"    {p}")
        else:
            print(f"  {sealed}")
    except RuntimeError as exc:
        print(f"  Failed: {exc}", file=sys.stderr)
        sys.exit(1)


def cmd_balances(args, ssh) -> None:
    td = TESTNET_REMOTE
    addresses = args.address or []
    if not addresses:
        # try to load workers from config.json
        try:
            out, _ = _exec(ssh, f"cat {td}/config.json")
            cfg = json.loads(out)
            workers = cfg.get("workers", {})
            addresses = list(workers.values())
            labels = {v: k for k, v in workers.items()}
        except Exception:
            labels = {}
        if not addresses:
            print("No addresses specified and no config.json workers found.")
            return
    else:
        labels = {}

    # read health for endpoint
    try:
        out, _ = _exec(ssh, f"cat {td}/data/runtime.json 2>/dev/null || echo '{{}}'")
        runtime = json.loads(out.strip() or "{}")
        port = runtime.get("port", 38025)
        host_inner = runtime.get("host", "127.0.0.1")
    except Exception:
        port, host_inner = 38025, "127.0.0.1"

    print("Balances:")
    for addr in addresses:
        label = labels.get(addr, addr[:16] + "...")
        try:
            out, _ = _exec(
                ssh,
                f"curl -s http://{host_inner}:{port}/account/{addr}",
            )
            data = json.loads(out.strip())
            balance = data.get("balance", "?")
            print(f"  {label}: {balance} tYuki")
        except Exception as exc:
            print(f"  {label}: ERROR ({exc})")


# ---------------------------------------------------------------------------
# CLI wiring
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="tYuki testnet admin — consolidated operator tool.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="show chain height, day and work counts")

    pb = sub.add_parser("produce-blocks", help="produce N confirmation blocks")
    pb.add_argument("--count", type=int, default=4, help="number of blocks (default 4)")

    rd = sub.add_parser("resolve-disputes", help="resolve disputes for a day via node_cli")
    rd.add_argument("--day", type=int, required=True)

    ed = sub.add_parser(
        "ensure-dispute-row",
        help="idempotently INSERT OR IGNORE a resolved dispute row (needed before seal-window)",
    )
    ed.add_argument("--day", type=int, required=True)

    sw = sub.add_parser("seal-window", help="seal a training settlement window")
    sw.add_argument("--day", type=int, required=True)
    sw.add_argument("--window-id", required=True)
    sw.add_argument("--window-cap", default=None, help="override window cap amount")
    sw.add_argument("--min-age-days", type=int, default=0)

    bl = sub.add_parser("balances", help="print tYuki balances for configured workers")
    bl.add_argument("--address", nargs="*", default=[], help="hex addresses to query")

    return p


def main() -> None:
    _load_passwords()
    parser = build_parser()
    args = parser.parse_args()

    ssh = _connect()
    try:
        dispatch = {
            "status": cmd_status,
            "produce-blocks": cmd_produce_blocks,
            "resolve-disputes": cmd_resolve_disputes,
            "ensure-dispute-row": cmd_ensure_dispute_row,
            "seal-window": cmd_seal_window,
            "balances": cmd_balances,
        }
        fn = dispatch.get(args.command)
        if fn is None:
            parser.error(f"unknown command: {args.command}")
        fn(args, ssh)
    finally:
        ssh.close()


if __name__ == "__main__":
    main()
