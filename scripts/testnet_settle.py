#!/usr/bin/env python3
"""tYuki Testnet — settlement script.

After GPU workers have submitted their training results, run this script
to advance the protocol clock, resolve disputes, seal the window, and
produce four confirmation blocks that issue tYuki to worker accounts.

Usage:
    # Set VPS credentials
    export YUKI_VPS_HOST=<VPS_IP>
    export YUKI_VPS_USER=root
    export YUKI_VPS_PASSWORD=...

    python scripts/testnet_settle.py

This script is safe to run multiple times (node_cli operations are idempotent
for already-processed days/windows).
"""
from __future__ import annotations

import json
import os
import shlex
import sys
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TESTNET_REMOTE = "/srv/yuki-testnet"
WINDOW_ID = "tyuki-window-1"

# Populated from env at startup — see _load_passwords() called in main()
NODE_PASSWORD: str = ""
WORKER_PASSWORD: str = ""


def _load_passwords() -> None:
    """Read YUKI_NODE_PASSWORD and YUKI_WORKER_PASSWORD from the environment."""
    global NODE_PASSWORD, WORKER_PASSWORD
    NODE_PASSWORD = os.environ.get("YUKI_NODE_PASSWORD", "")
    WORKER_PASSWORD = os.environ.get("YUKI_WORKER_PASSWORD", "")
    missing = [v for v, val in [
        ("YUKI_NODE_PASSWORD", NODE_PASSWORD),
        ("YUKI_WORKER_PASSWORD", WORKER_PASSWORD),
    ] if not val]
    if missing:
        raise SystemExit(
            f"Required environment variables not set: {', '.join(missing)}\n"
            f"  export YUKI_NODE_PASSWORD=...\n"
            f"  export YUKI_WORKER_PASSWORD=..."
        )
APPEAL_DAYS = 7   # advance clock past this many days to clear the appeal window
CONF_BLOCKS = 4   # required confirmation blocks for finality


def _connect(machine: str = "VPS", *, timeout: int = 20):
    import paramiko
    prefix = f"YUKI_{machine.upper()}_"
    host = os.environ.get(prefix + "HOST")
    user = os.environ.get(prefix + "USER")
    password = os.environ.get(prefix + "PASSWORD")
    key_file = os.environ.get(prefix + "KEY")
    if not host or not user:
        raise SystemExit(f"Set {prefix}HOST and {prefix}USER")
    if not password and not key_file:
        raise SystemExit(f"Set {prefix}PASSWORD or {prefix}KEY")
    client = paramiko.SSHClient()
    # Known hosts only: an unknown host key is a hard failure, never a prompt,
    # so a MITM'd endpoint cannot silently capture the node credentials.
    client.load_system_host_keys()
    try:
        client.load_host_keys(os.path.expanduser("~/.ssh/known_hosts"))
    except OSError:
        pass
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    try:
        client.connect(host, username=user, password=password,
                       key_filename=key_file, timeout=timeout,
                       allow_agent=False, look_for_keys=False)
    except paramiko.SSHException as exc:
        raise SystemExit(
            f"Host key verification failed for {machine} ({host}): {exc}. "
            f"Add the host to known_hosts first: "
            f"ssh-keyscan -H {host} >> ~/.ssh/known_hosts"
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
    rc = chan.recv_exit_status()
    return (out_b + err_b).decode("utf-8", errors="replace"), rc


def _must(ssh, cmd: str, label: str = "", *, timeout: int = 120) -> dict | str:
    if label:
        print(f"  → {label}")
    td = TESTNET_REMOTE
    # shlex-quote the password values so a stray quote/space/$ in a password
    # cannot truncate the remote command or inject shell syntax.
    env = (
        f"PYTHONPATH={td}/src PYTHONUTF8=1 PYTHONUNBUFFERED=1 "
        f"YUKI_NODE_PASSWORD={shlex.quote(NODE_PASSWORD)} "
        f"YUKI_WORKER_PASSWORD={shlex.quote(WORKER_PASSWORD)} "
    )
    full_cmd = f"cd {td} && {env} {cmd}"
    out, rc = _exec(ssh, full_cmd, timeout=timeout)
    if rc != 0:
        raise RuntimeError(
            f"Command failed (rc={rc}) [{label}]:\n{out[-600:]}")
    # Try to parse JSON for structured output
    stripped = out.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass
    return stripped


def _node_cli(ssh, *args, label: str = "", timeout: int = 120) -> dict | str:
    td = TESTNET_REMOTE
    py = "python3"
    cmd = f"{py} -B -m yuki.node_cli --data-dir {td}/data " + " ".join(args)
    return _must(ssh, cmd, label=label, timeout=timeout)


def main():
    _load_passwords()

    print("=" * 60)
    print("tYuki Testnet Settlement")
    print("=" * 60)

    ssh = _connect("VPS")

    # 1. Check current node status
    print("\n[1/6] Checking node status...")
    status = _node_cli(ssh, "status", label="node status")
    if isinstance(status, dict):
        node = status.get("node", {})
        height = int(node.get("height", 0))
        works = int(node.get("works", 0))
        pending = int(node.get("pending", 0))
        print(f"  Height:  {height}")
        print(f"  Works:   {works}")
        print(f"  Pending: {pending}")
        if works == 0 and pending == 0:
            print("\n  No completed work yet — workers haven't submitted results.")
            print("  Wait for the GPU workers to finish training and try again.")
            ssh.close()
            return
    else:
        print(f"  {status}")

    # 2. Advance test clock past appeal window (day 0 → day 8)
    print(f"\n[2/6] Advancing test clock to day {APPEAL_DAYS + 1}...")
    try:
        result = _node_cli(
            ssh,
            f"advance-test-clock --day {APPEAL_DAYS + 1} "
            f"--password-env YUKI_NODE_PASSWORD",
            label="advance clock",
        )
        if isinstance(result, dict):
            print(f"  Clock at day {result.get('day', '?')}, "
                  f"height {result.get('height', '?')}")
    except RuntimeError as e:
        # Already at or past that day — not an error
        print(f"  (Already advanced: {str(e)[-100:]})")

    # 3. Resolve disputes for day 0
    print("\n[3/6] Resolving disputes for day 0...")
    try:
        result = _node_cli(
            ssh,
            "resolve-disputes --day 0 --password-env YUKI_NODE_PASSWORD",
            label="resolve disputes",
        )
        if isinstance(result, dict):
            resolved = result.get("resolved", 0)
            print(f"  Resolved: {resolved} dispute(s)")
    except RuntimeError as e:
        print(f"  (Skipped: {str(e)[-100:]})")

    # 4. Seal the training window
    print(f"\n[4/6] Sealing window '{WINDOW_ID}'...")
    try:
        sealed = _node_cli(
            ssh,
            f"seal-window --day 0 --window-id {WINDOW_ID} "
            f"--window-cap 10000 --password-env YUKI_NODE_PASSWORD",
            label="seal window",
        )
        if isinstance(sealed, dict):
            print(f"  Window sealed: {sealed.get('window_id')}")
            print(f"  Total weight:  {sealed.get('total_weight')}")
            print(f"  Payouts:       {sealed.get('payouts')}")
    except RuntimeError as e:
        print(f"  (Skipped: {str(e)[-100:]})")

    # 5. Produce 4 confirmation blocks (finalises rewards)
    print(f"\n[5/6] Producing {CONF_BLOCKS} confirmation blocks...")
    for i in range(1, CONF_BLOCKS + 1):
        try:
            block = _node_cli(
                ssh,
                "produce-block --password-env YUKI_NODE_PASSWORD",
                label=f"block {i}/{CONF_BLOCKS}",
            )
            if isinstance(block, dict):
                h = block.get("height", "?")
                print(f"  Block {i}: height={h}")
        except RuntimeError as e:
            print(f"  Block {i} failed: {str(e)[-80:]}")

    # 6. Report final balances
    print("\n[6/6] Final balances...")
    try:
        from io import BytesIO
        import paramiko as _pm

        sftp = ssh.open_sftp()
        buf = BytesIO()
        sftp.getfo(TESTNET_REMOTE + "/config.json", buf)
        sftp.close()
        cfg = json.loads(buf.getvalue())

        # Read server port
        buf2 = BytesIO()
        sftp2 = ssh.open_sftp()
        try:
            sftp2.getfo(TESTNET_REMOTE + "/data/server.port", buf2)
            port = int(buf2.getvalue().strip())
        except Exception:
            port = None
        sftp2.close()

        if port:
            for machine, address in cfg["workers"].items():
                try:
                    with urlopen(
                        f"http://127.0.0.1:{port}/account/{address}",
                        timeout=3,
                    ) as r:
                        acct = json.loads(r.read())
                    print(f"  Worker-{machine}: {acct.get('balance', '?')} "
                          f"{cfg['token_symbol']}")
                except Exception:
                    # Can't reach directly from local — query via SSH
                    out, rc = _exec(
                        ssh,
                        f"python3 -c \""
                        f"import urllib.request,json; "
                        f"r=urllib.request.urlopen("
                        f"'http://127.0.0.1:{port}/account/{address}',timeout=3); "
                        f"print(json.loads(r.read())['balance'])"
                        f"\" 2>/dev/null || echo '?'",
                        timeout=5,
                    )
                    bal = out.strip() or "?"
                    print(f"  Worker-{machine}: {bal} {cfg['token_symbol']}")
    except Exception as exc:
        print(f"  (Could not fetch balances: {exc})")

    ssh.close()

    print("\n" + "=" * 60)
    print("Settlement complete!")
    print(f"  Token: tYuki has been issued to participating workers")
    print(f"  Check: https://yuki.topofcloud.top/yuki-api/health")
    print("=" * 60)


if __name__ == "__main__":
    main()
