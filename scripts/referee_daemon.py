#!/usr/bin/env python3
"""Run a long-lived replica referee loop over an existing node database."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yuki.crypto.hybrid import HybridKeyPair  # noqa: E402
from yuki.native_node import NativeNode  # noqa: E402
from yuki.referee_daemon import RefereeDaemon, load_resolver  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True)
    parser.add_argument("--network", default="yuki-testnet")
    parser.add_argument("--producer-seed-ed", required=True)
    parser.add_argument("--producer-seed-ml", required=True)
    parser.add_argument("--referee-seed-ed", required=True)
    parser.add_argument("--referee-seed-ml", required=True)
    parser.add_argument("--resolver", required=True, help="module:function")
    parser.add_argument("--threshold", type=int, default=2)
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    producer = HybridKeyPair.from_seeds(
        bytes.fromhex(args.producer_seed_ed), bytes.fromhex(args.producer_seed_ml))
    referee = HybridKeyPair.from_seeds(
        bytes.fromhex(args.referee_seed_ed), bytes.fromhex(args.referee_seed_ml))
    node = NativeNode(args.db, network=args.network,
                      producer_key=producer, referee_key=referee)
    try:
        daemon = RefereeDaemon(
            node, load_resolver(args.resolver), threshold=args.threshold)
        if args.once:
            print(json.dumps(daemon.run_once(), sort_keys=True))
            return 0
        daemon.run_forever(args.interval)
    finally:
        node.store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
