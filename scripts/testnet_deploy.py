#!/usr/bin/env python3
"""tYuki Testnet — full deployment orchestrator.

Deploys the testnet coordinator to the VPS and starts GPU workers
on the LAN machines (101 / 154).

Required environment variables (never hardcode credentials here):
    YUKI_VPS_HOST, YUKI_VPS_USER, YUKI_VPS_PASSWORD
    YUKI_101_HOST, YUKI_101_USER, YUKI_101_PASSWORD
    YUKI_154_HOST, YUKI_154_USER, YUKI_154_PASSWORD

Usage:
    python scripts/testnet_deploy.py --phase all
    python scripts/testnet_deploy.py --phase vps      # VPS only
    python scripts/testnet_deploy.py --phase workers  # workers only (VPS already up)
    python scripts/testnet_deploy.py --phase status   # check health

The coordinator runs on 127.0.0.1:38025 on the VPS.
Workers connect via the SSH relay: run testnet_ssh_relay.py on the
relay host (192.168.1.103) to forward port 18765 → VPS 127.0.0.1:38025.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import tarfile
import time
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
FIXTURES = ROOT / "tests" / "fixtures"

TESTNET_REMOTE = "/srv/yuki-testnet"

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

# Caddy config snippet — added under yuki.topofcloud.top block
CADDY_SNIPPET_TMPL = (
    "    # tYuki testnet API — added by testnet_deploy.py\n"
    "    handle /yuki-api/* {{\n"
    "        uri strip_prefix /yuki-api\n"
    "        reverse_proxy 127.0.0.1:{port}\n"
    "    }}\n"
)

# Windows worker paths (machine 101) — package lives at D:\yuki\yuki\
WIN_PYTHON = r"D:\yuki\venv\Scripts\python.exe"
WIN_SRC = r"D:\yuki"           # PYTHONPATH: contains the yuki\ package folder
WIN_WORK = r"D:\yuki"

# Linux worker paths (machine 154) — package lives at /home/administrator/yuki/src/yuki/
LIN_PYTHON = "/home/administrator/yuki-venv/bin/python3"
LIN_SRC = "/home/administrator/yuki/src"   # PYTHONPATH
LIN_WORK = "/home/administrator/yuki-worker"


# ---------------------------------------------------------------------------
# SSH helpers
# ---------------------------------------------------------------------------

def _connect(machine: str, *, timeout: int = 20):
    """Connect to a named machine via YUKI_<MACHINE>_HOST/USER/PASSWORD env."""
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
    print(f"  Connected to {machine} ({host})", flush=True)
    return client


def _exec(ssh, cmd: str, *, timeout: int = 300,
          print_output: bool = True) -> tuple[str, str, int]:
    """Execute a command over SSH, return (stdout, stderr, rc)."""
    chan = ssh.get_transport().open_session()
    chan.settimeout(timeout)
    chan.exec_command(cmd)
    stdout_b = b""
    stderr_b = b""
    while True:
        if chan.recv_ready():
            stdout_b += chan.recv(65536)
        if chan.recv_stderr_ready():
            stderr_b += chan.recv_stderr(65536)
        if chan.exit_status_ready():
            break
        time.sleep(0.05)
    while chan.recv_ready():
        stdout_b += chan.recv(65536)
    while chan.recv_stderr_ready():
        stderr_b += chan.recv_stderr(65536)
    rc = chan.recv_exit_status()
    stdout = stdout_b.decode("utf-8", errors="replace")
    stderr = stderr_b.decode("utf-8", errors="replace")
    if print_output and stdout.strip():
        for line in stdout.strip().splitlines():
            print(f"    {line}")
    if print_output and stderr.strip():
        for line in stderr.strip().splitlines()[-5:]:
            print(f"    ERR: {line}")
    return stdout, stderr, rc


def _must(ssh, cmd: str, *, label: str = "", timeout: int = 300) -> str:
    if label:
        print(f"  → {label}")
    out, err, rc = _exec(ssh, cmd, timeout=timeout, print_output=False)
    if rc != 0:
        snippet = (err or out)[-500:]
        raise RuntimeError(f"Remote command failed (rc={rc}): {label}\n{snippet}")
    return out.strip()


# ---------------------------------------------------------------------------
# SFTP helpers
# ---------------------------------------------------------------------------

def _sftp_mkdir_p(sftp, remote_dir: str) -> None:
    parts = remote_dir.split("/")
    path = ""
    for part in parts:
        if not part:
            continue
        path = path + "/" + part
        try:
            sftp.stat(path)
        except FileNotFoundError:
            try:
                sftp.mkdir(path)
            except OSError:
                pass


def _sftp_upload_tree(sftp, local_dir: Path, remote_dir: str) -> int:
    """Upload a local directory tree to remote_dir. Returns file count."""
    count = 0
    for local_path in sorted(local_dir.rglob("*")):
        if any(p in ("__pycache__", ".git", ".pytest_cache")
               for p in local_path.parts):
            continue
        if local_path.suffix in (".pyc",):
            continue
        rel = local_path.relative_to(local_dir)
        remote_path = remote_dir + "/" + rel.as_posix()
        if local_path.is_dir():
            _sftp_mkdir_p(sftp, remote_path)
        else:
            _sftp_mkdir_p(sftp, remote_path.rsplit("/", 1)[0])
            sftp.put(str(local_path), remote_path)
            count += 1
    return count


def _sftp_put_file(sftp, local: Path, remote: str) -> None:
    _sftp_mkdir_p(sftp, remote.rsplit("/", 1)[0])
    sftp.put(str(local), remote)


def _sftp_get_text(sftp, remote: str) -> str:
    buf = BytesIO()
    sftp.getfo(remote, buf)
    return buf.getvalue().decode("utf-8", errors="replace")


def _sftp_put_text(sftp, text: str, remote: str) -> None:
    buf = BytesIO(text.encode("utf-8"))
    _sftp_mkdir_p(sftp, remote.rsplit("/", 1)[0])
    sftp.putfo(buf, remote)


def _sftp_mkdir_p_win(sftp, remote_dir: str) -> None:
    """Create directories on a Windows SFTP server (backslash paths)."""
    # paramiko on Windows SSH uses forward slashes too
    _sftp_mkdir_p(sftp, remote_dir.replace("\\", "/"))


def _sftp_upload_tree_win(sftp, local_dir: Path, remote_dir: str) -> int:
    """Upload tree to a Windows path (convert to forward slashes)."""
    return _sftp_upload_tree(sftp, local_dir, remote_dir.replace("\\", "/"))


# ---------------------------------------------------------------------------
# Phase: VPS setup
# ---------------------------------------------------------------------------

def phase_vps(ssh) -> dict:
    """Deploy source, init testnet, start coordinator. Returns config."""
    td = TESTNET_REMOTE
    sftp = ssh.open_sftp()

    print("Deploying yuki source to VPS...")
    _sftp_mkdir_p(sftp, td)
    _sftp_mkdir_p(sftp, td + "/src")
    _sftp_mkdir_p(sftp, td + "/fixtures")

    n = _sftp_upload_tree(sftp, SRC / "yuki", td + "/src/yuki")
    print(f"  {n} source files uploaded")

    # Upload runner script
    runner_local = ROOT / "scripts" / "testnet_vps_runner.py"
    _sftp_put_file(sftp, runner_local, td + "/testnet_vps_runner.py")
    print("  Runner script uploaded")

    # Upload Alice corpus if available
    corpus_fixture = FIXTURES / "alice_local_acceptance.txt"
    if corpus_fixture.exists():
        _sftp_put_file(sftp, corpus_fixture,
                       td + "/fixtures/alice_local_acceptance.txt")
        # Also create the symlink the runner expects
        _must(ssh, f"cp -f {td}/fixtures/alice_local_acceptance.txt "
              f"{td}/fixtures/corpus.txt 2>/dev/null || true")
    sftp.close()

    # Find Python 3.10+ with numpy/torch
    print("Checking Python environment on VPS...")
    py = None
    for candidate in (
        "/opt/yuki-live/.venv/bin/python3",
        "python3",
        "/usr/bin/python3",
        "/usr/local/bin/python3",
    ):
        out, _, rc = _exec(ssh,
            f"{candidate} -c \"import sys,numpy,torch; "
            f"print(sys.version_info[:2])\"",
            timeout=15, print_output=False)
        if rc == 0 and out.strip() >= "(3, 10)":
            py = candidate
            print(f"  Python: {candidate} {out.strip()}")
            break
    if py is None:
        # Try without torch (node may replay using numpy-only path)
        for candidate in (
            "/opt/yuki-live/.venv/bin/python3",
            "python3", "/usr/bin/python3",
        ):
            out, _, rc = _exec(ssh,
                f"{candidate} -c \"import sys,numpy; "
                f"print(sys.version_info[:2])\"",
                timeout=10, print_output=False)
            if rc == 0:
                py = candidate
                print(f"  Python (no torch): {candidate} {out.strip()}")
                break
    if py is None:
        raise RuntimeError("No usable Python 3.10+ found on VPS")

    # Run init (idempotent — skips if config.json exists)
    print("\nInitializing tYuki testnet on VPS...")
    # shlex-quote password values so a stray quote/space/$ cannot truncate the
    # remote command or inject shell syntax.
    env_prefix = (
        f"PYTHONPATH={td}/src "
        f"PYTHONUTF8=1 PYTHONUNBUFFERED=1 "
        f"OMP_NUM_THREADS=2 "
        f"YUKI_NODE_PASSWORD={shlex.quote(NODE_PASSWORD)} "
        f"YUKI_WORKER_PASSWORD={shlex.quote(WORKER_PASSWORD)} "
        f"YUKI_ALLOW_CPU_TRAINING=1 "
    )
    out = _must(ssh,
        f"cd {td} && {env_prefix}{py} testnet_vps_runner.py init 2>&1",
        label="testnet init", timeout=900)
    if out:
        for line in out.splitlines()[-15:]:
            print(f"    {line}")

    # Read config
    sftp = ssh.open_sftp()
    config_text = _sftp_get_text(sftp, td + "/config.json")
    config = json.loads(config_text)
    print(f"\n  Token:    {config['token_symbol']}")
    for m, addr in config["workers"].items():
        print(f"  Worker-{m}: {addr[:24]}...")

    # Start coordinator server in background via bash -c so env vars work.
    # The inner bash string carries shlex-quoted password assignments; the
    # whole string is then shlex-quoted once more for the outer login shell,
    # so quotes inside passwords cannot break out of either layer.
    inner = (
        f"export PYTHONPATH={td}/src "
        f"PYTHONUTF8=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 "
        f"YUKI_NODE_PASSWORD={shlex.quote(NODE_PASSWORD)} "
        f"YUKI_WORKER_PASSWORD={shlex.quote(WORKER_PASSWORD)} "
        f"YUKI_ALLOW_CPU_TRAINING=1 "
        f"YUKI_AUDIT_PARALLEL=2; "
        f"cd {td} && "
        f"nohup {py} testnet_vps_runner.py serve "
        f"> {td}/logs/serve.log 2>&1 &"
    )
    serve_cmd = f"bash -c {shlex.quote(inner)}"
    _exec(ssh, serve_cmd, timeout=10, print_output=False)

    # Wait up to 30s for the port file to appear
    deadline = time.time() + 30
    port = None
    while time.time() < deadline:
        time.sleep(1)
        out, _, rc = _exec(ssh,
            f"cat {td}/data/server.port 2>/dev/null || echo ''",
            print_output=False, timeout=5)
        if rc == 0 and out.strip().isdigit():
            port = int(out.strip())
            break

    if port is None:
        # Try reading from node-runtime.json
        out, _, rc = _exec(ssh,
            f"python3 -c \"import json; "
            f"print(json.load(open('{td}/data/node-runtime.json'))['port'])\" "
            f"2>/dev/null || echo ''",
            print_output=False, timeout=5)
        if rc == 0 and out.strip().isdigit():
            port = int(out.strip())

    if port is None:
        raise RuntimeError("Coordinator did not start within 30s")
    print(f"  Coordinator on port {port}")
    config["_port"] = port

    # Update Caddy config to proxy /yuki-api/* → node port
    _update_caddy(ssh, port)

    sftp.close()
    return config


def _update_caddy(ssh, port: int) -> None:
    """Add /yuki-api/* reverse_proxy to Caddy config and reload."""
    print(f"Updating Caddy to proxy /yuki-api/* → 127.0.0.1:{port}...")
    snippet = CADDY_SNIPPET_TMPL.format(port=port)

    for caddyfile in ("/etc/caddy/Caddyfile", "/etc/caddy/caddy.conf"):
        out, _, rc = _exec(ssh, f"test -f {caddyfile} && echo exists",
                           print_output=False, timeout=5)
        if rc == 0 and "exists" in out:
            # Read existing file
            current, _, rc = _exec(ssh, f"cat {caddyfile}",
                                   print_output=False, timeout=5)
            if "yuki-api" in current:
                # Already configured — update port
                # Remove old snippet and re-add with new port
                lines = current.splitlines()
                new_lines = []
                skip = False
                for line in lines:
                    if "tYuki testnet API" in line:
                        skip = True
                    if skip and line.strip() == "}":
                        skip = False
                        continue
                    if not skip:
                        new_lines.append(line)
                current = "\n".join(new_lines)
            # Insert snippet before the last closing brace of the domain block
            if "yuki.topofcloud.top" in current:
                # Find the closing } of the domain block and insert before it
                idx = current.rfind("}")
                updated = current[:idx] + snippet + "\n" + current[idx:]
            else:
                # Domain not found — append a new block
                updated = (current + "\n"
                           + f"yuki.topofcloud.top {{\n{snippet}}}\n")
            # Write updated config
            _must(ssh,
                f"cat > {caddyfile} << 'YUKICADDY'\n{updated}\nYUKICADDY",
                label="update Caddyfile", timeout=10)
            _must(ssh, "caddy reload --config /etc/caddy/Caddyfile || "
                  "systemctl reload caddy || "
                  "pkill -HUP caddy",
                  label="reload Caddy", timeout=15)
            print(f"  Caddy reloaded: /yuki-api/* → :{port}")
            return

    print("  Warning: Caddy config not found at standard paths; skip.")
    print(f"  Add this to your Caddyfile manually:\n{snippet}")


# ---------------------------------------------------------------------------
# Phase: start workers
# ---------------------------------------------------------------------------

def phase_workers(ssh_vps, ssh_101, ssh_154) -> None:
    """Deploy wallets and start miner workers on 101 and 154."""
    td = TESTNET_REMOTE
    sftp_vps = ssh_vps.open_sftp()
    config_text = _sftp_get_text(sftp_vps, td + "/config.json")
    config = json.loads(config_text)
    coordinator_url = "https://yuki.topofcloud.top/yuki-api"
    sftp_vps.close()

    for machine, ssh_worker in (("101", ssh_101), ("154", ssh_154)):
        if ssh_worker is None:
            print(f"  Worker-{machine}: skipped (no connection)")
            continue
        worker_address = config["workers"][machine]
        print(f"\nSetting up worker-{machine} ({worker_address[:20]}...)...")
        _start_worker(machine, ssh_worker, ssh_vps, config,
                      coordinator_url, worker_address)


def _start_worker(machine: str, ssh_worker, ssh_vps,
                  config: dict, coordinator_url: str,
                  worker_address: str) -> None:
    td_vps = TESTNET_REMOTE
    is_windows = machine == "101"

    # Determine remote paths
    if is_windows:
        work_dir = WIN_WORK
        pythonpath = WIN_SRC          # PYTHONPATH: D:\yuki (contains yuki\ package)
        wallet_dest = work_dir + "\\worker-{}.yukibak".format(machine)
        python_bin = WIN_PYTHON
        miner_dir = work_dir + r"\miner-work"
    else:
        work_dir = LIN_WORK
        pythonpath = LIN_SRC          # PYTHONPATH: /home/.../yuki/src
        wallet_dest = work_dir + f"/worker-{machine}.yukibak"
        python_bin = LIN_PYTHON
        miner_dir = work_dir + "/miner-work"

    # Upload worker wallet from VPS to worker machine
    print(f"  Uploading wallet to worker-{machine}...")
    sftp_vps = ssh_vps.open_sftp()
    wallet_data = BytesIO()
    sftp_vps.getfo(
        f"{td_vps}/wallets/worker-{machine}.yukibak", wallet_data)
    sftp_vps.close()

    sftp_worker = ssh_worker.open_sftp()
    wallet_data.seek(0)
    if is_windows:
        _sftp_mkdir_p_win(sftp_worker, work_dir)
    else:
        _sftp_mkdir_p(sftp_worker, work_dir)
    sftp_worker.putfo(wallet_data, wallet_dest)
    sftp_worker.close()

    # Sync the current source tree so worker modules match the coordinator
    print(f"  Syncing source to worker-{machine}...")
    sftp_worker = ssh_worker.open_sftp()
    if is_windows:
        n = _sftp_upload_tree_win(sftp_worker, SRC / "yuki",
                                   work_dir + "\\yuki")
    else:
        _sftp_mkdir_p(sftp_worker, LIN_SRC + "/yuki")
        n = _sftp_upload_tree(sftp_worker, SRC / "yuki", LIN_SRC + "/yuki")
    sftp_worker.close()
    print(f"    {n} files")

    # validate_endpoint requires loopback or RFC1918.
    # Workers connect through the SSH relay (testnet_ssh_relay.py on 192.168.1.103)
    # which forwards their requests to VPS 127.0.0.1:38025.
    # The miner --allow-lan flag and URL point at the relay's LAN address.
    vps_port = config.get("_port", 38025)
    relay_host = os.environ.get("YUKI_RELAY_HOST", "192.168.1.103")
    relay_port = int(os.environ.get("YUKI_RELAY_PORT", "18765"))
    lan_url = f"http://{relay_host}:{relay_port}"

    # No lan.token needed: the relay is on loopback/RFC1918 and the
    # coordinator runs in loopback mode (no --allow-lan).  Remove any
    # stale token file so the miner does not try to send it.
    for _token_dest in ("D:/yuki/lan.token", f"{work_dir}/lan.token"):
        pass  # nothing to distribute

    # Stop any stale miner from a previous launch attempt.
    if not is_windows:
        _exec(ssh_worker, "pkill -f yuki.miner || true", timeout=10,
              print_output=False)

    # Build miner command. On Windows, quote each `set "VAR=value"` so the
    # trailing space before `&&` is not folded into the password value.
    # cmd.exe has no analogue of shlex quoting: an embedded double quote or
    # percent sign cannot be escaped reliably inside `cmd /c "..."`, so such
    # passwords are rejected outright rather than spliced into the command.
    if is_windows:
        bad = [c for c in ('"', '%', '&', '|', '^') if c in WORKER_PASSWORD]
        if bad:
            raise SystemExit(
                "YUKI_WORKER_PASSWORD contains characters that cannot be "
                f"safely passed through the Windows cmd launcher: {bad!r}")
        launch_cmd = (
            f'cmd /c "set "YUKI_WORKER_PASSWORD={WORKER_PASSWORD}" && '
            f'set "PYTHONPATH={pythonpath}" && '
            f'md D:\\yuki\\miner-work 2>NUL & '
            f'{python_bin} -B -m yuki.miner '
            f'--allow-lan '
            f'-o {lan_url} '
            f'-u {worker_address} '
            f'--wallet D:\\yuki\\worker-{machine}.yukibak '
            f'--password-env YUKI_WORKER_PASSWORD '
            f'--workdir D:\\yuki\\miner-work '
            f'--max-jobs 5 '
            f'--status-interval 10 '
            f'--retry-pause 5 '
            f'> D:\\yuki\\miner-{machine}.log 2>&1"'
        )
    else:
        miner_cmd_bare = (
            f"{python_bin} -B -m yuki.miner "
            f"--allow-lan "
            f"-o {lan_url} "
            f"-u {worker_address} "
            f"--wallet {wallet_dest} "
            f"--password-env YUKI_WORKER_PASSWORD "
            f"--workdir {miner_dir} "
            f"--max-jobs 5 "
            f"--status-interval 10 "
            f"--retry-pause 5"
        )
        inner = (
            f"export YUKI_WORKER_PASSWORD={shlex.quote(WORKER_PASSWORD)} "
            f"PYTHONPATH={shlex.quote(pythonpath)}; "
            f"nohup {miner_cmd_bare} "
            f"> {shlex.quote(work_dir)}/miner-{machine}.log 2>&1 &"
        )
        launch_cmd = (
            f"mkdir -p {shlex.quote(miner_dir)} && "
            f"bash -c {shlex.quote(inner)}"
        )

    print(f"  Starting miner on worker-{machine}...")
    out, err, rc = _exec(ssh_worker, launch_cmd, timeout=30, print_output=False)
    if rc != 0 and err.strip():
        safe = err.encode("utf-8", errors="replace").decode("utf-8", "replace")
        print(f"    Warning: {safe[:200]}")
    print(f"  Worker-{machine} miner launched")
    log_path = (f"D:/yuki/miner-{machine}.log" if is_windows
                else f"{work_dir}/miner-{machine}.log")
    print(f"    Log: {log_path}")

def phase_status(ssh_vps) -> None:
    """Check coordinator health and show worker balances."""
    td = TESTNET_REMOTE
    env = (
        f"PYTHONPATH={td}/src PYTHONUTF8=1 "
        f"YUKI_NODE_PASSWORD={shlex.quote(NODE_PASSWORD)} "
        f"YUKI_WORKER_PASSWORD={shlex.quote(WORKER_PASSWORD)} "
    )
    out, _, _ = _exec(ssh_vps,
        f"cd {td} && {env} python3 testnet_vps_runner.py status 2>&1",
        print_output=False, timeout=10)
    print(out or "  (no output from status command)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="tYuki Testnet deployment")
    parser.add_argument(
        "--phase",
        choices=("all", "vps", "workers", "status"),
        default="all",
        help="Deployment phase to run (default: all)",
    )
    parser.add_argument(
        "--skip-101", action="store_true", help="Skip worker machine 101"
    )
    parser.add_argument(
        "--skip-154", action="store_true", help="Skip worker machine 154"
    )
    args = parser.parse_args()

    _load_passwords()

    print("=" * 60)
    print("tYuki Testnet Deployment")
    print("=" * 60)

    if args.phase in ("all", "vps", "status"):
        print("\n[VPS] Connecting to coordinator...")
        ssh_vps = _connect("VPS")

    if args.phase == "status":
        print("\n[Status]")
        phase_status(ssh_vps)
        ssh_vps.close()
        return

    if args.phase in ("all", "vps"):
        print("\n[VPS] Deploying coordinator...")
        config = phase_vps(ssh_vps)

    if args.phase in ("all", "workers"):
        if args.phase == "workers":
            # Need VPS connection to fetch config and wallets
            ssh_vps = _connect("VPS")

        ssh_101 = None
        ssh_154 = None

        if not args.skip_101:
            print("\n[Worker 101] Connecting...")
            try:
                ssh_101 = _connect("101")
            except Exception as e:
                print(f"  Warning: could not connect to 101: {e}")

        if not args.skip_154:
            print("\n[Worker 154] Connecting...")
            try:
                ssh_154 = _connect("154")
            except Exception as e:
                print(f"  Warning: could not connect to 154: {e}")

        print("\n[Workers] Starting GPU miners...")
        phase_workers(ssh_vps, ssh_101, ssh_154)

        if ssh_101:
            ssh_101.close()
        if ssh_154:
            ssh_154.close()

    if args.phase in ("all", "vps"):
        ssh_vps.close()

    print("\n" + "=" * 60)
    print("Deployment complete!")
    print("=" * 60)
    print("\nCoordinator: https://yuki.topofcloud.top/yuki-api/health")
    print("Token:       tYuki")
    print("\nAfter workers complete their jobs, run:")
    print("  python scripts/testnet_settle.py")
    print("  python scripts/testnet_deploy.py --phase status")


if __name__ == "__main__":
    main()
