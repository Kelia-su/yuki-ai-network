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
import sqlite3
import time
from pathlib import Path

DEFAULT_SUBDIRS = ("accepted", "objects")
APPEAL_DAYS = 7


def referenced_digests(db_path: Path) -> set[str]:
    """Digests the database still needs, whatever their age.

    Age alone is not evidence of disuse: a corpus or baseline is written once and
    then referenced by every task that uses it, and evidence is referenced by the
    work row.  Deleting those breaks replay for work that is still live.
    """
    needed: set[str] = set()
    uri = f"file:{db_path}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        # Core references: these queries exist on every schema version the
        # dispatcher can open, so a failure here still aborts the prune.
        for sql, column in (
            ("SELECT baseline_sha FROM text_dispatch_tasks", 0),
            ("SELECT corpus_sha FROM text_dispatch_tasks", 0),
            ("SELECT result_digest FROM works", 0),
            ("SELECT audit_digest FROM works", 0),
        ):
            try:
                needed.update(row[column] for row in conn.execute(sql) if row[column])
            except sqlite3.DatabaseError as exc:
                raise SystemExit(f"cannot read {db_path}: {exc}") from exc
        # Live-work references: evidence and checkpoints that still belong to
        # unsettled work must survive pruning even when they are older than
        # the threshold.  Pruning them would make a pending_review work
        # un-replayable — exactly the artefact the promote sweep and a later
        # challenge need.  These tables/columns appeared in later migrations,
        # so an older database simply contributes nothing instead of aborting.
        for sql, column in (
            ("SELECT step_leaf_digest FROM works WHERE status = 'pending_review'", 0),
            ("SELECT share_digest FROM work_shares", 0),
            ("SELECT checkpoint_sha256 FROM text_commitments", 0),
            ("SELECT evidence_sha256 FROM text_commitments", 0),
            ("SELECT evidence_digest FROM replica_evidence", 0),
            ("SELECT checkpoint_sha256 FROM replica_slots", 0),
            ("SELECT evidence_digest FROM replica_slots", 0),
            ("SELECT share_digest FROM challenges", 0),
        ):
            try:
                needed.update(row[column] for row in conn.execute(sql) if row[column])
            except sqlite3.DatabaseError:
                # Missing table/column on a pre-migration database: nothing to
                # protect from that source; other sources above still apply.
                continue
    return needed


def candidates(root: Path, older_than_days: int, *, now: float | None = None,
               subdirs: tuple[str, ...] = DEFAULT_SUBDIRS,
               protected: frozenset[str] = frozenset(),
               keep_newest: int = 2) -> list[tuple[Path, int, float]]:
    """Files older than the threshold, unreferenced, and not among the newest few.

    Age and references are not quite enough: the freshest accepted checkpoint may
    not appear in any work row yet because the miner is about to submit it, so the
    newest ``keep_newest`` files in each directory are always kept.
    """
    if older_than_days < 0:
        raise ValueError("older_than_days must not be negative")
    now = time.time() if now is None else now
    cutoff = now - older_than_days * 86400
    found = []
    for name in subdirs:
        base = root / name
        if not base.is_dir():
            continue
        files = [path for path in base.rglob("*") if path.is_file()]
        files.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        for index, path in enumerate(files):
            if index < max(0, keep_newest):
                continue
            if path.name in protected:
                continue
            stat = path.stat()
            if stat.st_mtime < cutoff:
                found.append((path, stat.st_size, (now - stat.st_mtime) / 86400))
    return sorted(found, key=lambda item: item[2], reverse=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="the text-dispatch runtime directory")
    parser.add_argument("--db", required=True,
                        help="the node database; referenced artefacts are never candidates")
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

    db = Path(args.db)
    if not db.is_file():
        print(f"not a database: {db}")
        return 1
    protected = frozenset(referenced_digests(db))
    found = candidates(root, args.older_than_days, protected=protected)
    if args.limit:
        found = found[: args.limit]
    total = sum(size for _, size, _ in found)
    print(f"{len(protected)} digests are still referenced by the database and are never candidates")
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
