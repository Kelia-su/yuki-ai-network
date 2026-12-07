"""Summarise the audit error recorded by the coordinator.

``audit-stats.jsonl`` holds one line per accepted submission with the element-wise
error the replay measured. Reading a raw JSONL file to answer "how close were we to
the tolerance" is tedious, so this prints the distribution instead.

    python scripts/audit_summary.py D:/YukiRuntime/node/text-dispatch/audit-stats.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def summarise(rows: list[dict]) -> dict:
    passed = [row for row in rows if row.get("passed")]
    errors = []
    elements = []
    for row in passed:
        stats = row.get("stats") or {}
        raw = stats.get("max_abs")
        if raw is None:
            continue
        errors.append(float(raw))
        elements.append(int(stats.get("elements") or 0))
    return {
        "records": len(rows),
        "passed": len(passed),
        "failed": len(rows) - len(passed),
        "errors": errors,
        "max": max(errors) if errors else 0.0,
        "median": percentile(errors, 0.5),
        "p99": percentile(errors, 0.99),
        "elements": max(elements) if elements else 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", default="audit-stats.jsonl")
    args = parser.parse_args()
    path = Path(args.path)
    if not path.is_file():
        print(f"no such file: {path}")
        return 1
    rows = load(path)
    if not rows:
        print(f"{path}: no records")
        return 1
    s = summarise(rows)
    print(f"records      {s['records']}")
    print(f"passed       {s['passed']}")
    print(f"failed       {s['failed']}")
    if s["errors"]:
        print(f"max_abs      worst {s['max']:.3e}  median {s['median']:.3e}  p99 {s['p99']:.3e}")
        print(f"elements     up to {s['elements']}")
        print(f"headroom     {1e-9 / s['max']:.0f}x below atol 1e-9" if s["max"] else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
