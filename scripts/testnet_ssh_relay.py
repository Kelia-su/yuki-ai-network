#!/usr/bin/env python3
"""SSH-tunnel relay exposing the loopback VPS coordinator to the LAN.

The coordinator's endpoint validator only accepts loopback or RFC1918
IPv4, and the VPS has no RFC1918 address, so GPU workers can never point
at it directly.  This relay runs on a LAN host (192.168.1.103), listens
on an RFC1918 interface and forwards every connection through an SSH
direct-tcpip channel to the coordinator's loopback port on the VPS.

Worker requests stay individually signed (Ed25519 + ML-DSA headers), so
the extra plaintext hop does not weaken authentication.

Credentials come from the environment only:
    YUKI_VPS_HOST / YUKI_VPS_USER / YUKI_VPS_PASSWORD (or YUKI_VPS_KEY)
"""
from __future__ import annotations

import argparse
import os
import socket
import threading

import paramiko


def _connect_vps(timeout: int = 20) -> paramiko.SSHClient:
    host = os.environ.get("YUKI_VPS_HOST", "")
    user = os.environ.get("YUKI_VPS_USER", "")
    password = os.environ.get("YUKI_VPS_PASSWORD")
    key_file = os.environ.get("YUKI_VPS_KEY")
    if not host or not user:
        raise SystemExit("set YUKI_VPS_HOST and YUKI_VPS_USER")
    if not password and not key_file:
        raise SystemExit("set YUKI_VPS_PASSWORD or YUKI_VPS_KEY")
    client = paramiko.SSHClient()
    # Known hosts only: an unknown host key is a hard failure, never a prompt.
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
            f"Host key verification failed for VPS ({host}): {exc}. "
            f"Add the host to known_hosts first: "
            f"ssh-keyscan -H {host} >> ~/.ssh/known_hosts"
        ) from exc
    return client


def _copy(src, dst) -> None:
    """Copy bytes from src.recv to dst.sendall until EOF or error."""
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        # Signal the other direction to stop
        try:
            if hasattr(dst, 'shutdown'):
                dst.shutdown(socket.SHUT_WR)
            else:
                dst.close()
        except OSError:
            pass


def _handle(client: socket.socket, transport: paramiko.Transport,
            target_host: str, target_port: int) -> None:
    try:
        chan = transport.open_channel(
            "direct-tcpip", (target_host, target_port), ("127.0.0.1", 0))
    except (paramiko.SSHException, EOFError) as exc:
        print(f"  channel open failed: {exc}")
        try:
            client.close()
        except OSError:
            pass
        return
    # Two threads, one per direction; each closes its write-end on EOF
    t1 = threading.Thread(target=_copy, args=(client, chan), daemon=True)
    t2 = threading.Thread(target=_copy, args=(chan, client), daemon=True)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    for obj in (chan, client):
        try:
            obj.close()
        except OSError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="tYuki SSH tunnel relay")
    parser.add_argument("--listen-host", default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, required=True)
    parser.add_argument("--target-host", default="127.0.0.1",
                        help="coordinator host as seen from the VPS")
    parser.add_argument("--target-port", type=int, required=True)
    args = parser.parse_args()

    ssh = _connect_vps()
    transport = ssh.get_transport()
    transport.set_keepalive(15)

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.listen_host, args.listen_port))
    server.listen(64)
    print(f"ssh-relay {args.listen_host}:{args.listen_port} ->"
          f" vps:{args.target_host}:{args.target_port}", flush=True)
    while True:
        client, addr = server.accept()
        threading.Thread(
            target=_handle,
            args=(client, transport, args.target_host, args.target_port),
            daemon=True,
        ).start()


if __name__ == "__main__":
    main()
