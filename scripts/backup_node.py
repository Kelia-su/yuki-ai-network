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
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path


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
        height = conn.execute("SELECT COALESCE(MAX(height), 0) FROM blocks").fetchone()[0]
        return integrity, int(height)
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="directory holding testnet.db or devnet.db")
    parser.add_argument("--out", required=True, help="output path; .gz is appended")
    parser.add_argument("--network", default="yuki-testnet")
    args = parser.parse_args()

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
        digest = hashlib.sha256(raw.read_bytes()).hexdigest()
        archive = out.with_name(out.name + ".gz")
        with raw.open("rb") as src, gzip.open(archive, "wb", compresslevel=9) as dst:
            shutil.copyfileobj(src, dst)

    print(f"source      {source} ({source.stat().st_size} bytes)")
    print(f"snapshot    {archive} ({archive.stat().st_size} bytes)")
    print(f"integrity   {integrity}")
    print(f"height      {height}")
    print(f"sha256      {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
