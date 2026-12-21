"""Backups: a consistent snapshot, a verified one, and nothing torn."""

from __future__ import annotations

import gzip
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

from yuki.crypto.hybrid import HybridKeyPair
from yuki.crypto.wallet import Wallet
from yuki.native_node import NativeNode

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "backup_node.py"
PYTHON = Path(sys.executable)


def make_node(tmp_path: Path) -> NativeNode:
    treasury = Wallet.generate(account="backup-treasury", network="yuki-testnet")
    return NativeNode(tmp_path / "testnet.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate(),
                      treasury_account=treasury.address())


def test_backup_produces_a_verified_gzip_snapshot(tmp_path):
    node = make_node(tmp_path)
    node.store.close()
    out = tmp_path / "backup" / "node.db"
    run = subprocess.run([str(PYTHON), "-B", str(SCRIPT), "--data-dir", str(tmp_path),
                          "--out", str(out)], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    archive = tmp_path / "backup" / "node.db.gz"
    assert archive.is_file()
    restored = tmp_path / "restored.db"
    with gzip.open(archive, "rb") as src, restored.open("wb") as dst:
        dst.write(src.read())
    conn = sqlite3.connect(restored)
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert conn.execute("SELECT COUNT(*) FROM blocks").fetchone()[0] >= 1
    finally:
        conn.close()


def test_backup_refuses_a_missing_database(tmp_path):
    run = subprocess.run([str(PYTHON), "-B", str(SCRIPT), "--data-dir", str(tmp_path),
                          "--out", str(tmp_path / "x")], capture_output=True, text=True, timeout=60)
    assert run.returncode == 1
    assert "no database" in run.stdout


def test_snapshot_is_consistent_while_a_writer_runs(tmp_path):
    """The online backup API must not see a half-written transaction."""
    node = make_node(tmp_path)
    stop = threading.Event()

    def writer():
        while not stop.is_set():
            try:
                node.produce_block()
            except Exception:  # noqa: BLE001 - the point is load, not outcome
                pass

    thread = threading.Thread(target=writer, daemon=True)
    thread.start()
    try:
        time.sleep(0.2)
        out = tmp_path / "hot" / "node.db"
        run = subprocess.run([str(PYTHON), "-B", str(SCRIPT), "--data-dir", str(tmp_path),
                              "--out", str(out)], capture_output=True, text=True, timeout=120)
        assert run.returncode == 0, run.stdout + run.stderr
        assert "integrity   ok" in run.stdout
    finally:
        stop.set()
        thread.join(5)
        node.store.close()


def test_rotation_keeps_only_the_newest_archives(tmp_path):
    node = make_node(tmp_path)
    node.store.close()
    out = tmp_path / "keep" / "nightly.db"
    # Distinct stems are what a scheduler produces; emulate four of them.
    for index in range(4):
        run = subprocess.run([str(PYTHON), "-B", str(SCRIPT), "--data-dir", str(tmp_path),
                              "--out", str(out.parent / f"nightly-{index}.db")],
                             capture_output=True, text=True, timeout=120)
        assert run.returncode == 0, run.stdout + run.stderr
    run = subprocess.run([str(PYTHON), "-B", str(SCRIPT), "--data-dir", str(tmp_path),
                          "--out", str(out.parent / "nightly-9.db"), "--keep", "2"],
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "pruned" in run.stdout
    remaining = sorted((tmp_path / "keep").glob("nightly-*.db*.gz"))
    assert len(remaining) == 2, remaining


def test_verify_accepts_a_good_snapshot_and_rejects_a_broken_one(tmp_path):
    node = make_node(tmp_path)
    node.store.close()
    out = tmp_path / "v" / "node.db"
    run = subprocess.run([str(PYTHON), "-B", str(SCRIPT), "--data-dir", str(tmp_path),
                          "--out", str(out)], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    archive = tmp_path / "v" / "node.db.gz"
    good = subprocess.run([str(PYTHON), "-B", str(SCRIPT), "--verify", str(archive)],
                          capture_output=True, text=True, timeout=120)
    assert good.returncode == 0 and "integrity   ok" in good.stdout

    broken = tmp_path / "v" / "broken.db.gz"
    broken.write_bytes(b"not a gzip")
    bad = subprocess.run([str(PYTHON), "-B", str(SCRIPT), "--verify", str(broken)],
                         capture_output=True, text=True, timeout=120)
    assert bad.returncode != 0


def test_rotation_never_prunes_archives_of_another_network(tmp_path):
    """A testnet rotation must not delete mainnet archives in the same dir.

    Both families share the generic prefix "yuki": "yuki-testnet-<n>.db.gz"
    and "yuki-mainnet-<n>.db.gz".  Anchoring the family glob on every stem
    segment except the trailing sequence keeps the two families disjoint;
    anchoring on the first segment alone ("yuki-*") would not.
    """
    node = make_node(tmp_path)
    node.store.close()
    keep_dir = tmp_path / "cross"
    keep_dir.mkdir(parents=True)
    # Fake mainnet archives: rotation only globs filenames and unlinks, so
    # plain placeholder bytes are enough to prove survival.
    mainnet_archives = []
    for index in range(2):
        path = keep_dir / f"yuki-mainnet-{index}.db.gz"
        path.write_bytes(b"mainnet-archive-placeholder")
        mainnet_archives.append(path)
    for index in range(3):
        run = subprocess.run(
            [str(PYTHON), "-B", str(SCRIPT), "--data-dir", str(tmp_path),
             "--out", str(keep_dir / f"yuki-testnet-{index}.db")],
            capture_output=True, text=True, timeout=120)
        assert run.returncode == 0, run.stdout + run.stderr
    run = subprocess.run(
        [str(PYTHON), "-B", str(SCRIPT), "--data-dir", str(tmp_path),
         "--out", str(keep_dir / "yuki-testnet-9.db"), "--keep", "1"],
        capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "pruned" in run.stdout
    remaining_testnet = sorted(keep_dir.glob("yuki-testnet-*.db.gz"))
    assert len(remaining_testnet) == 1, remaining_testnet
    for path in mainnet_archives:
        assert path.is_file(), f"rotation deleted a foreign-network archive: {path}"


def test_rotation_date_suffix_does_not_cross_families(tmp_path):
    """A date-suffixed archive (yuki-YYYY-MM-DD.db) must not rotate archives
    from other families (yuki-testnet-*.db.gz, yuki-mainnet-*.db.gz).

    Without the _family_key equality filter, stripping the date suffix from
    "yuki-2026-12-21.db" leaves just "yuki", which makes the rotation glob
    "yuki-*" match every archive in the directory — including those belonging
    to entirely different network families.
    """
    node = make_node(tmp_path)
    node.store.close()
    keep_dir = tmp_path / "date-cross"
    keep_dir.mkdir(parents=True)

    # Place fake foreign-family archives that must survive any rotation.
    foreign = []
    for name in ("yuki-testnet-0.db.gz", "yuki-mainnet-0.db.gz",
                 "yuki-testnet-20261221.db.gz"):
        path = keep_dir / name
        path.write_bytes(b"foreign-family-placeholder")
        foreign.append(path)

    # Create three "bare" (no network segment) date-named archives by writing
    # placeholder files directly — the script cannot produce them without a
    # matching node database, so we emulate the output format.
    import time as _time
    for i in range(3):
        p = keep_dir / f"yuki-2026-12-{10 + i:02d}.db.gz"
        p.write_bytes(b"bare-date-placeholder")
        # Touch with incrementally older mtime so rotation order is deterministic.
        mtime = _time.time() - (3 - i) * 100
        import os as _os
        _os.utime(p, (mtime, mtime))

    # Run one more backup with the date-named output and --keep 2.
    run = subprocess.run(
        [str(PYTHON), "-B", str(SCRIPT), "--data-dir", str(tmp_path),
         "--out", str(keep_dir / "yuki-2026-12-21.db"), "--keep", "2"],
        capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr

    # Foreign-family archives must all survive.
    for path in foreign:
        assert path.is_file(), (
            f"rotation incorrectly deleted foreign-family archive: {path}")
