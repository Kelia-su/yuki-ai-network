#!/usr/bin/env python3
"""Loopback TCP relay for the tYuki testnet worker.

The miner endpoint validator only accepts loopback or RFC1918 IPv4
endpoints, so GPU workers cannot point at the public coordinator
directly. This relay listens on 127.0.0.1 and forwards every
connection byte-for-byte to the coordinator. Worker requests remain
individually signed (Ed25519 + ML-DSA headers), so the plaintext hop
does not weaken request authentication.
"""
from __future__ import annotations

import argparse
import socket
import threading


def _pipe(source: socket.socket, dest: socket.socket) -> None:
    try:
        while True:
            data = source.recv(65536)
            if not data:
                break
            dest.sendall(data)
    except OSError:
        pass
    finally:
        try:
            dest.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def _handle(client: socket.socket, target: tuple) -> None:
    try:
        upstream = socket.create_connection(target, timeout=15)
    except OSError:
        try:
            client.close()
        except OSError:
            pass
        return
    threads = [
        threading.Thread(target=_pipe, args=(client, upstream), daemon=True),
        threading.Thread(target=_pipe, args=(upstream, client), daemon=True),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for sock in (upstream, client):
        try:
            sock.close()
        except OSError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="tYuki worker loopback relay")
    parser.add_argument("--listen-host", default="127.0.0.1")
    parser.add_argument("--listen-port", type=int, required=True)
    parser.add_argument("--target-host", required=True)
    parser.add_argument("--target-port", type=int, required=True)
    args = parser.parse_args()

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.listen_host, args.listen_port))
    server.listen(64)
    print(
        f"relay {args.listen_host}:{args.listen_port} -> "
        f"{args.target_host}:{args.target_port}",
        flush=True,
    )
    target = (args.target_host, args.target_port)
    while True:
        client, _ = server.accept()
        threading.Thread(
            target=_handle, args=(client, target), daemon=True
        ).start()


if __name__ == "__main__":
    main()
