#!/usr/bin/env python3
"""Long-running signed spot-beacon submitter for the replica operator API."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import ssl
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yuki import CHAIN_ID, NETWORK_NAME  # noqa: E402
from yuki.crypto.hybrid import HybridKeyPair  # noqa: E402
from yuki.node_store import SUPPORTED_NETWORKS  # noqa: E402
from yuki.replica_beacon import SpotBeacon  # noqa: E402


def request(url: str, context: ssl.SSLContext, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method="GET" if data is None else "POST",
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, context=context, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--seed-ed", required=True)
    parser.add_argument("--seed-ml", required=True)
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--cert", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--ca", required=True)
    parser.add_argument("--network", choices=SUPPORTED_NETWORKS, default=NETWORK_NAME)
    parser.add_argument("--chain-id", type=int, default=CHAIN_ID)
    args = parser.parse_args()
    key = HybridKeyPair.from_seeds(
        bytes.fromhex(args.seed_ed), bytes.fromhex(args.seed_ml))
    context = ssl.create_default_context(cafile=args.ca)
    context.load_cert_chain(args.cert, args.key)
    base = args.url.rstrip("/")
    while True:
        status = request(base + "/replica/status", context)
        height = int(status["height"])
        beacon = SpotBeacon(
            height=height, value=os.urandom(32), chain_id=args.chain_id,
            network=args.network)
        payload = {
            "height": height,
            "value_hex": beacon.value.hex(),
            "signature_hex": beacon.sign(key).hex(),
        }
        try:
            request(base + "/replica/beacon", context, payload)
            print(f"beacon height={height}", flush=True)
        except urllib.error.HTTPError as exc:
            if exc.code == 400 and b"already recorded" in exc.read():
                pass
            else:
                print(f"beacon rejected: {exc.code} {exc.reason}", flush=True)
        time.sleep(max(0.1, args.interval))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
