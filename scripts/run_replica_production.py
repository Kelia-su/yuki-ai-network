#!/usr/bin/env python3
"""Single production entry point for the Yuki replica mTLS server."""
from __future__ import annotations

import os
from decimal import Decimal
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_production_config import check_production_config  # noqa: E402
from yuki.crypto.hybrid import HybridKeyPair  # noqa: E402
from yuki.native_node import NativeNode  # noqa: E402
from yuki.replica_server import make_replica_server  # noqa: E402

SEED_ENV = ("YUKI_PRODUCER_SEED_ED", "YUKI_PRODUCER_SEED_ML")


def _required_hex(environ, name: str, size: int) -> bytes:
    value = environ.get(name, "")
    try:
        raw = bytes.fromhex(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be hex") from exc
    if len(raw) != size:
        raise ValueError(f"{name} must be {size} bytes")
    return raw


def build_server(environ):
    errors = check_production_config(environ)
    db_path = environ.get("YUKI_NODE_DB", "")
    if not db_path or not Path(db_path).is_file():
        errors.append("YUKI_NODE_DB must point to an existing node database")
    network = environ.get("YUKI_NETWORK", "")
    if not network:
        errors.append("YUKI_NETWORK is required")
    def allowlist(name, *, lower=False):
        raw = environ.get(name, "")
        values = {item.strip() for item in raw.split(",") if item.strip()}
        if lower:
            values = {item.lower() for item in values}
        return values or None

    issuer_allowlist = allowlist("YUKI_REPLICA_ISSUER_ALLOWLIST", lower=True)
    referee_allowlist = allowlist("YUKI_REPLICA_REFEREE_ALLOWLIST", lower=True)
    operator_allowlist = allowlist("YUKI_REPLICA_OPERATOR_ALLOWLIST")
    if issuer_allowlist is None:
        errors.append("YUKI_REPLICA_ISSUER_ALLOWLIST must be non-empty")
    if referee_allowlist is None:
        errors.append("YUKI_REPLICA_REFEREE_ALLOWLIST must be non-empty")
    if operator_allowlist is None:
        errors.append("YUKI_REPLICA_OPERATOR_ALLOWLIST must be non-empty")
    if not environ.get("YUKI_SPOT_BEACON_PUBLIC_KEY"):
        errors.append("YUKI_SPOT_BEACON_PUBLIC_KEY is required")
    seeds = []
    for name in SEED_ENV:
        try:
            seeds.append(_required_hex(environ, name, 32))
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        raise ValueError("; ".join(errors))
    producer = HybridKeyPair.from_seeds(seeds[0], seeds[1])
    referee_key = None
    if (environ.get("YUKI_REFEREE_SEED_ED")
            or environ.get("YUKI_REFEREE_SEED_ML")):
        try:
            referee_key = HybridKeyPair.from_seeds(
                _required_hex(environ, "YUKI_REFEREE_SEED_ED", 32),
                _required_hex(environ, "YUKI_REFEREE_SEED_ML", 32))
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
    treasury = None
    if environ.get("YUKI_TREASURY_ACCOUNT_HEX"):
        treasury = _required_hex(environ, "YUKI_TREASURY_ACCOUNT_HEX", 32)
    node = NativeNode(
        db_path, network=network, producer_key=producer, treasury_account=treasury,
        referee_key=referee_key,
        operator_allowlist=operator_allowlist,
        assignment_issuer_allowlist=issuer_allowlist,
        referee_allowlist=referee_allowlist,
        replica_spot_check_rate=float(environ["YUKI_REPLICA_SPOT_CHECK_RATE"]),
        operator_bond_amount=(
            Decimal(environ["YUKI_REPLICA_OPERATOR_BOND"])
            if environ.get("YUKI_REPLICA_OPERATOR_BOND") else None),
        spot_beacon_public_key=(
            bytes.fromhex(environ["YUKI_SPOT_BEACON_PUBLIC_KEY"])
            if environ.get("YUKI_SPOT_BEACON_PUBLIC_KEY") else None),
    )
    host = environ.get("YUKI_REPLICA_BIND", "127.0.0.1")
    port = int(environ.get("YUKI_REPLICA_PORT", "9443"))
    return make_replica_server(
        node, host, port,
        server_cert=environ["YUKI_REPLICA_TLS_CERT"],
        server_key=environ["YUKI_REPLICA_TLS_KEY"],
        client_ca=environ["YUKI_REPLICA_TLS_CLIENT_CA"],
        crl_path=environ["YUKI_REPLICA_TLS_CRL"],
        require_crl=True,
        operator_ou=environ.get("YUKI_REPLICA_OPERATOR_OU", "yuki-replica-operator"),
        worker_ou=environ.get("YUKI_REPLICA_WORKER_OU", "yuki-replica-worker"),
        audit_log_path=environ.get("YUKI_REPLICA_AUDIT_LOG"),
    )


def main() -> int:
    try:
        server = build_server(os.environ)
    except (ValueError, OSError) as exc:
        print(f"production replica refused: {exc}", file=sys.stderr)
        return 2
    print(f"replica production server on {server.server_address}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
