"""Take a consistent, verified snapshot of a node database.

``cp testnet.db`` while the node is serving is not a backup: the journal and any
in-flight transaction can leave a torn file. SQLite's online backup API reads a
consistent snapshot instead, which is what this uses.

    python scripts/backup_node.py --data-dir /srv/yuki --out /backup/yuki-$(date +%F).db

The output is gzipped beside the database file, its SHA-256 is printed, and the
snapshot is opened read-only for ``PRAGMA integrity_check`` and a height read
before the script reports success. Exit code is non-zero if anything fails.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

# Matches a trailing ISO-date suffix in either YYYY-MM-DD or YYYYMMDD form.
# Stripping it before the family-prefix logic lets the glob correctly cover
# all archives regardless of which month they were written in.
_DATE_SUFFIX = re.compile(r"-(?:\d{4}-\d{2}-\d{2}|\d{8})$")


def _family_key(bare_stem: str) -> str:
    """Return the rotation-family identifier for a bare stem (no extension).

    Applies the same two-step normalization used to derive ``family_prefix``
    from ``out.stem``:

    1. If the stem ends with an ISO date (YYYY-MM-DD or YYYYMMDD), strip it;
       the remainder is the full network/family identifier.
    2. Otherwise drop the last hyphen-separated segment (assumed to be a plain
       sequence counter).

    Examples::

        "nightly-0"               → "nightly"
        "yuki-testnet-3"          → "yuki-testnet"
        "yuki-testnet-2026-12-21" → "yuki-testnet"
        "yuki-20261221"           → "yuki"
    """
    stripped = _DATE_SUFFIX.sub("", bare_stem)
    if stripped != bare_stem:
        # A date was removed; the remainder is the unique network identifier.
        return stripped
    parts = bare_stem.split("-")
    return "-".join(parts[:-1]) if len(parts) > 1 else bare_stem


def snapshot(source: Path, target: Path) -> None:
    """Consistent copy through the online backup API, not a file copy."""
    # sqlite3's context manager commits but does not close, and a left-open handle
    # keeps the snapshot locked on Windows, so both are closed explicitly.
    src = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
    try:
        dst = sqlite3.connect(target)
        try:
            src.backup(dst)
            dst.commit()
        finally:
            dst.close()
    finally:
        src.close()


def verify(path: Path) -> tuple[str, int]:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        try:
            # Only the canonical chain counts: counting every block row
            # overstates the snapshot when stale/non-canonical rows exist.
            height = conn.execute(
                "SELECT COALESCE(MAX(height), 0) FROM blocks "
                "WHERE canonical = 1").fetchone()[0]
        except sqlite3.OperationalError as exc:
            # A pre-genesis snapshot legitimately has no blocks table; map
            # exactly that case to height 0.  Any other error — a blocks
            # table without the canonical column (older schema), or a
            # foreign-but-valid SQLite file passed to --verify — must fail
            # the run instead of verifying as a height-0 Yuki chain.
            if "no such table" not in str(exc) or "blocks" not in str(exc):
                raise
            height = 0
        return integrity, int(height)
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", help="directory holding testnet.db or devnet.db")
    parser.add_argument("--out", help="output path; .gz is appended")
    parser.add_argument("--network", default="yuki-testnet")
    parser.add_argument("--keep", type=int, default=0,
                        help="keep only the newest N archives matching the output stem, 0 = keep all")
    parser.add_argument("--verify", default=None,
                        help="verify an existing .gz snapshot instead of taking a new one")
    args = parser.parse_args()

    if args.verify:
        existing = Path(args.verify)
        if not existing.is_file():
            print(f"no snapshot at {existing}")
            return 1
        with tempfile.TemporaryDirectory(dir=existing.parent) as tmp:
            restored = Path(tmp) / "restore.db"
            with gzip.open(existing, "rb") as src, restored.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            integrity, height = verify(restored)
        print(f"snapshot    {existing}")
        print(f"integrity   {integrity}")
        print(f"height      {height}")
        return 0 if integrity == "ok" else 1

    if not args.data_dir or not args.out:
        print("--data-dir and --out are required unless --verify is used")
        return 2
    data_dir = Path(args.data_dir)
    source = data_dir / f"{args.network.split('-', 1)[1]}.db"
    if not source.is_file():
        print(f"no database at {source}")
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        raw = Path(tmp) / "snapshot.db"
        snapshot(source, raw)
        integrity, height = verify(raw)
        if integrity != "ok":
            print(f"integrity_check failed on the snapshot: {integrity}")
            return 1
        # Stream: compute the SHA-256 hash in one pass while compressing,
        # so the whole snapshot is never held in memory at once.  Write to
        # a temp file first, then rename atomically so a killed process
        # never leaves a partial .gz in the archive directory.
        archive = out.with_name(out.name + ".gz")
        tmp_archive = Path(tmp) / "snapshot.db.gz"
        h = hashlib.sha256()
        with raw.open("rb") as src, gzip.open(tmp_archive, "wb", compresslevel=9) as gz:
            for block in iter(lambda: src.read(1 << 20), b""):
                h.update(block)
                gz.write(block)
        digest = h.hexdigest()
        os.replace(str(tmp_archive), str(archive))

    print(f"source      {source} ({source.stat().st_size} bytes)")
    print(f"snapshot    {archive} ({archive.stat().st_size} bytes)")
    print(f"integrity   {integrity}")
    print(f"height      {height}")
    print(f"sha256      {digest}")

    if args.keep > 0:
        # Rotation must only ever touch archives of this snapshot family.
        # Grouping by the part before the first dash ("yuki*.gz") matched any
        # gzipped file that happened to share the prefix — including other
        # projects' archives stored in the same directory — and deleted them.
        # The family is therefore anchored on both ends: same prefix segment
        # AND the same ".db.gz" suffix this script itself produces.
        family_suffix = out.suffix + ".gz"
        # Strip a trailing ISO-date suffix (YYYY-MM-DD or YYYYMMDD) before
        # computing the family prefix.  Without this, "yuki-2026-12-21.db"
        # splits into ["yuki","2026","12","21"] and dropping the last element
        # gives "yuki-2026-12-*" — a glob that misses archives from other
        # months in the same rotation family.
        net_stem = _DATE_SUFFIX.sub("", out.stem)
        if net_stem != out.stem:
            # A date suffix was stripped; the remaining string is the full
            # network/family identifier — use it directly without further
            # splitting so "yuki-testnet-2026-12-21" → prefix "yuki-testnet".
            family_prefix = net_stem
        else:
            # No recognisable date suffix: drop the last hyphen-segment
            # (presumed to be a plain sequence counter) as before.
            out_stem_parts = net_stem.split("-")
            family_prefix = (
                "-".join(out_stem_parts[:-1]) if len(out_stem_parts) > 1
                else net_stem
            )
        family_glob = family_prefix + "-*" + family_suffix
        # Filter candidates: only rotate archives whose own date-stripped stem
        # equals family_prefix.  Without this filter, a generic prefix such as
        # "yuki" (from "yuki-2026-12-21.db") would match both
        # "yuki-testnet-20261221.db.gz" and "yuki-mainnet-20261221.db.gz",
        # deleting a different network's archives.  The equality check on the
        # stripped stem keeps only archives that belong to the same family.
        family = sorted(
            [p for p in out.parent.glob(family_glob)
             if _family_key(p.with_suffix("").stem) == family_prefix],
            key=lambda p: p.stat().st_mtime, reverse=True)
        for stale in family[args.keep:]:
            stale.unlink()
            print(f"pruned      {stale}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
