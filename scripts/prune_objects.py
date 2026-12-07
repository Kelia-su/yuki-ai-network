"""Report or remove artefact files that no longer serve an audit or appeal.

The accepted store and the object store only grow: every task adds a checkpoint
and its evidence, and nothing ever removes them.  At roughly 2 MB per task that
is fine for a testnet and fatal for a long run.

Retention has to respect the audit window, not just age: an artefact may still be
needed to answer a dispute inside the seven-day appeal period, so the default
threshold is comfortably longer than that.  Dry-run is the default; deletion
requires ``--apply`` and prints exactly what it removed.

    python scripts/prune_objects.py --root D:/YukiRuntime/node/text-dispatch \
        --older-than-days 30 --apply
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

DEFAULT_SUBDIRS = ("accepted", "objects")
APPEAL_DAYS = 7


def candidates(root: Path, older_than_days: int, *, now: float | None = None,
               subdirs: tuple[str, ...] = DEFAULT_SUBDIRS) -> list[tuple[Path, int, float]]:
    """Files older than the threshold, as (path, bytes, age_days)."""
    if older_than_days < 0:
        raise ValueError("older_than_days must not be negative")
    now = time.time() if now is None else now
    cutoff = now - older_than_days * 86400
    found = []
    for name in subdirs:
        base = root / name
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            stat = path.stat()
            if stat.st_mtime < cutoff:
                found.append((path, stat.st_size, (now - stat.st_mtime) / 86400))
    return sorted(found, key=lambda item: item[2], reverse=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="the text-dispatch runtime directory")
    parser.add_argument("--older-than-days", type=int, default=APPEAL_DAYS + 23,
                        help="default 30 days, comfortably past the 7-day appeal window")
    parser.add_argument("--apply", action="store_true", help="actually delete; default is a report")
    parser.add_argument("--limit", type=int, default=0, help="stop after this many files, 0 = all")
    args = parser.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        print(f"not a directory: {root}")
        return 1
    if args.older_than_days <= APPEAL_DAYS:
        print(f"refusing a threshold of {args.older_than_days} days: an appeal can be opened "
              f"for {APPEAL_DAYS} days after settlement")
        return 1

    found = candidates(root, args.older_than_days)
    if args.limit:
        found = found[: args.limit]
    total = sum(size for _, size, _ in found)
    print(f"{len(found)} files older than {args.older_than_days} days, {total / 1e6:.1f} MB")
    for path, size, age in found[:10]:
        print(f"  {age:6.1f}d {size / 1e6:8.2f} MB {path.relative_to(root)}")
    if len(found) > 10:
        print(f"  ... and {len(found) - 10} more")

    if not args.apply:
        print("dry run: nothing deleted (pass --apply to remove)")
        return 0
    removed = 0
    for path, size, _ in found:
        try:
            os.remove(path)
            removed += size
        except OSError as exc:
            print(f"  could not remove {path}: {exc}")
    print(f"removed {removed / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
