#!/usr/bin/env python3
"""Check replica production deployment settings before starting an adapter."""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
from typing import Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from yuki.replica_protocol import MIN_REPLICA_SPOT_CHECK_RATE  # noqa: E402


def check_production_config(environ: Mapping[str, str]) -> list[str]:
    errors = []
    if environ.get("YUKI_ALLOW_INSECURE_REPLICA_TEST_MODE") == "1":
        errors.append("YUKI_ALLOW_INSECURE_REPLICA_TEST_MODE must not be 1")
    if environ.get("YUKI_REPLICA_MTLS") != "1":
        errors.append("YUKI_REPLICA_MTLS must be 1")
    try:
        rate = float(environ.get("YUKI_REPLICA_SPOT_CHECK_RATE", ""))
    except (TypeError, ValueError):
        rate = float("nan")
    if not math.isfinite(rate) or not MIN_REPLICA_SPOT_CHECK_RATE <= rate <= 1:
        errors.append(
            "YUKI_REPLICA_SPOT_CHECK_RATE must be a finite number in "
            f"[{MIN_REPLICA_SPOT_CHECK_RATE}, 1]")
    for name in ("YUKI_REPLICA_TLS_CERT", "YUKI_REPLICA_TLS_KEY",
                 "YUKI_REPLICA_TLS_CLIENT_CA", "YUKI_REPLICA_TLS_CRL"):
        value = environ.get(name)
        try:
            exists = bool(value) and Path(value).is_file()
        except (OSError, ValueError):
            exists = False
        if not exists:
            errors.append(f"{name} must point to an existing file")
    return errors


def main() -> int:
    errors = check_production_config(os.environ)
    if errors:
        for error in errors:
            print(error)
        return 1
    print("production config OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
