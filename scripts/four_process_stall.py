#!/usr/bin/env python3
"""Two-of-four validators must not commit without a 2/3 quorum."""
from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from four_process_consensus import worker  # noqa: E402


def main() -> int:
    context = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="yuki-four-stall-") as store_dir:
        manager = context.Manager()
        endpoints = manager.dict()
        ready = context.Queue()
        results = context.Queue()
        start = context.Event()
        hold = context.Event()
        processes = []
        for index in (2, 3):
            process = context.Process(target=worker, args=(
                index, 2, None, False, 0.5, store_dir, endpoints, ready,
                start, results, hold, 0))
            process.start()
            processes.append(process)
        try:
            for _ in range(2):
                ready.get(timeout=15)
            start.set()
            rows = [results.get(timeout=20) for _ in range(2)]
        finally:
            hold.set()
            for process in processes:
                process.join(timeout=5)
                if process.is_alive():
                    process.terminate()
            manager.shutdown()
        errors = [row for row in rows if "error" in row]
        if errors:
            print(json.dumps(errors, indent=2))
            return 1
        if any(row["height"] != 0 for row in rows):
            print(json.dumps(rows, indent=2))
            return 1
        print(json.dumps({"heights": [row["height"] for row in rows],
                          "online": 2, "quorum": 3,
                          "committed": False}, indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
