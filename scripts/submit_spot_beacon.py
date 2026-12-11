#!/usr/bin/env python3
"""Submit one signed spot-check beacon to the replica operator API over mTLS."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import ssl
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yuki.crypto.hybrid import HybridKeyPair  # noqa: E402
from yuki.replica_beacon import SpotBeacon  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="https://host:port")
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--seed-ed", required=True, help="32-byte hex")
    parser.add_argument("--seed-ml", required=True, help="32-byte hex")
    parser.add_argument("--value-hex", default="")
    parser.add_argument("--cert", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--ca", required=True)
    args = parser.parse_args()
    value = bytes.fromhex(args.value_hex) if args.value_hex else os.urandom(32)
    key = HybridKeyPair.from_seeds(
        bytes.fromhex(args.seed_ed), bytes.fromhex(args.seed_ml))
    beacon = SpotBeacon(height=args.height, value=value)
    payload = json.dumps({
        "height": beacon.height,
        "value_hex": beacon.value.hex(),
        "signature_hex": beacon.sign(key).hex(),
    }).encode("utf-8")
    context = ssl.create_default_context(cafile=args.ca)
    context.load_cert_chain(args.cert, args.key)
    request = urllib.request.Request(
        args.url.rstrip("/") + "/replica/beacon", data=payload,
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, context=context, timeout=15) as response:
        print(response.read().decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
