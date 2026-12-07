"""TCP proxy that simulates WAN conditions for the migration drill.

Adds a fixed one-way delay per direction and an optional bandwidth cap, so a
loopback or LAN link behaves like a remote server link.  Everything is
application-level: no tc, no firewall rules, no root.

    python scripts/latency_proxy.py --listen 9100 --target 192.168.1.154:18472 \
        --delay-ms 40 --rate-mbps 20

Then point the miner (or an SSH tunnel) at 127.0.0.1:9100 instead of the target.
Stats are printed on Ctrl+C.
"""

from __future__ import annotations

import argparse
import socket
import threading
import time


class Shaper:
    """Token bucket shared by one direction."""

    def __init__(self, bytes_per_second: float) -> None:
        self.rate = bytes_per_second
        self.tokens = 0.0
        self.updated = time.monotonic()
        self.lock = threading.Lock()

    def consume(self, amount: int) -> None:
        if self.rate <= 0:
            return
        with self.lock:
            now = time.monotonic()
            self.tokens = min(self.rate, self.tokens + (now - self.updated) * self.rate)
            self.updated = now
            if self.tokens < amount:
                wait = (amount - self.tokens) / self.rate
                time.sleep(wait)
                self.tokens = 0.0
                self.updated = time.monotonic()
            else:
                self.tokens -= amount


def pump(source: socket.socket, sink: socket.socket, delay: float, shaper: Shaper,
         counter: list[int]) -> None:
    try:
        while True:
            chunk = source.recv(65536)
            if not chunk:
                break
            shaper.consume(len(chunk))
            if delay:
                time.sleep(delay)
            sink.sendall(chunk)
            counter[0] += len(chunk)
    except OSError:
        pass
    finally:
        for sock in (source, sink):
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


def handle(client: socket.socket, target: tuple[str, int], delay: float,
           upstream: Shaper, downstream: Shaper, totals: dict[str, int]) -> None:
    try:
        server = socket.create_connection(target, timeout=10)
    except OSError:
        client.close()
        return
    up = [0]
    down = [0]
    threads = [
        threading.Thread(target=pump, args=(client, server, delay, upstream, up), daemon=True),
        threading.Thread(target=pump, args=(server, client, delay, downstream, down), daemon=True),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    with threading.Lock():
        totals["up"] += up[0]
        totals["down"] += down[0]
    client.close()
    server.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--listen", type=int, default=9100)
    parser.add_argument("--target", required=True, help="host:port")
    parser.add_argument("--delay-ms", type=float, default=0.0, help="one way delay per direction")
    parser.add_argument("--rate-mbps", type=float, default=0.0, help="per direction cap, 0 = unlimited")
    args = parser.parse_args()

    host, _, port = args.target.rpartition(":")
    target = (host, int(port))
    delay = max(0.0, args.delay_ms) / 1000.0
    rate = args.rate_mbps * 1_000_000 / 8 if args.rate_mbps > 0 else 0.0
    totals = {"up": 0, "down": 0}

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", args.listen))
    listener.listen(64)
    print(f"proxy 127.0.0.1:{args.listen} -> {target[0]}:{target[1]} "
          f"delay {args.delay_ms}ms one-way, rate {args.rate_mbps} Mbps", flush=True)
    started = time.monotonic()
    try:
        while True:
            client, _ = listener.accept()
            threading.Thread(target=handle,
                             args=(client, target, delay, Shaper(rate), Shaper(rate), totals),
                             daemon=True).start()
    except KeyboardInterrupt:
        pass
    finally:
        elapsed = time.monotonic() - started
        print(f"closed after {elapsed:.1f}s, up {totals['up'] / 1e6:.2f} MB, "
              f"down {totals['down'] / 1e6:.2f} MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
