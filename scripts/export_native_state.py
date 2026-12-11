#!/usr/bin/env python3
"""Export NativeNode state as deterministic canonical JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yuki.native_export import write_export  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = write_export(args.db, args.out)
    print(json.dumps({"out": args.out,
                      "state_digest": result["state_digest"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
