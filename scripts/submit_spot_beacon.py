#!/usr/bin/env python3
"""Submit one signed spot-check beacon to the replica operator API over mTLS.

A beacon signature binds a chain id and network.  The node rejects a beacon
when either value differs from its own defaults, so ``--chain-id`` and
``--network`` default to those node values and are validated before any TLS
connection is opened.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import ssl
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yuki import CHAIN_ID, NETWORK_NAME  # noqa: E402
from yuki.crypto.hybrid import HybridKeyPair  # noqa: E402
from yuki.node_store import SUPPORTED_NETWORKS  # noqa: E402
from yuki.replica_beacon import SpotBeacon  # noqa: E402


def parse_chain_id(text: str) -> int:
    """Parse a decimal or 0x-prefixed chain id for argparse."""
    try:
        value = int(text, 0)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            f"expected a decimal or 0x-prefixed integer, got {text!r}") from exc
    if value < 0:
        raise argparse.ArgumentTypeError("chain id must not be negative")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Submit one signed spot-check beacon to the replica operator API.",
        epilog=(
            "The node only accepts a beacon whose chain id and network match its "
            f"own defaults ({CHAIN_ID:#010x}, {NETWORK_NAME}), so a mismatch is "
            "rejected here before anything is sent."
        ),
    )
    parser.add_argument("--url", required=True, help="https://host:port")
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--seed-ed", required=True, help="32-byte hex")
    parser.add_argument("--seed-ml", required=True, help="32-byte hex")
    parser.add_argument("--value-hex", default="")
    parser.add_argument("--cert", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--ca", required=True)
    parser.add_argument(
        "--network",
        choices=SUPPORTED_NETWORKS,
        default=NETWORK_NAME,
        help=f"node network bound into the beacon (default: {NETWORK_NAME})",
    )
    parser.add_argument(
        "--chain-id",
        type=parse_chain_id,
        default=CHAIN_ID,
        metavar="ID",
        help=(
            "chain id bound into the beacon, decimal or 0x-prefixed "
            f"(default: {CHAIN_ID:#010x}, which is the node default)"
        ),
    )
    return parser


def validate_node_binding(network: str, chain_id: int) -> list[str]:
    """Report values that the node's beacon endpoint would reject."""
    errors = []
    if network not in SUPPORTED_NETWORKS:
        errors.append(
            "network must be one of " + ", ".join(SUPPORTED_NETWORKS)
            + f"; got {network!r}"
        )
    if chain_id != CHAIN_ID:
        errors.append(
            f"chain id {chain_id:#010x} does not match the node default "
            f"{CHAIN_ID:#010x}"
        )
    return errors


def build_beacon(args: argparse.Namespace, value: bytes) -> SpotBeacon:
    """Bind the parsed node identity into the object that gets signed."""
    return SpotBeacon(
        height=args.height,
        value=value,
        chain_id=args.chain_id,
        network=args.network,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    problems = validate_node_binding(args.network, args.chain_id)
    if problems:
        parser.error("; ".join(problems))
    value = bytes.fromhex(args.value_hex) if args.value_hex else os.urandom(32)
    key = HybridKeyPair.from_seeds(
        bytes.fromhex(args.seed_ed), bytes.fromhex(args.seed_ml))
    beacon = build_beacon(args, value)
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
