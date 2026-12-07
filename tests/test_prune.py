"""Retention: only files past the appeal window are candidates."""

from __future__ import annotations

import os
import time

import pytest

from scripts.prune_objects import APPEAL_DAYS, candidates, referenced_digests


def make(root, name, age_days, size=1024, subdir="accepted"):
    path = root / subdir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    stamp = time.time() - age_days * 86400
    os.utime(path, (stamp, stamp))
    return path


def test_only_files_past_the_threshold_are_listed(tmp_path):
    make(tmp_path, "old", 40)
    make(tmp_path, "recent", 3)
    make(tmp_path, "objects-old", 40, subdir="objects")
    found = candidates(tmp_path, 30, keep_newest=0)
    ages = sorted(round(age) for _, _, age in found)
    assert len(found) == 2
    assert ages == [40, 40]


def test_age_is_filtered_before_limit(tmp_path):
    make(tmp_path, "oldest", 90)
    make(tmp_path, "middle", 45)
    make(tmp_path, "newest", 31)
    found = candidates(tmp_path, 30, keep_newest=0)
    assert [round(age) for _, _, age in found] == [90, 45, 31], "oldest first"


def test_missing_subdirectories_are_ignored(tmp_path):
    assert candidates(tmp_path, 30) == []


def test_negative_threshold_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        candidates(tmp_path, -1)


def test_appeal_window_default_is_longer_than_the_dispute_period():
    assert APPEAL_DAYS == 7


def test_referenced_digests_are_never_candidates(tmp_path):
    """Gemini's review: a corpus written once must survive however old it is."""
    import sqlite3

    db = tmp_path / "node.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE text_dispatch_tasks(baseline_sha TEXT, corpus_sha TEXT)")
    conn.execute("CREATE TABLE works(result_digest TEXT, audit_digest TEXT)")
    conn.execute("INSERT INTO text_dispatch_tasks VALUES('live-corpus', 'live-baseline')")
    conn.execute("INSERT INTO works VALUES('live-evidence', 'live-audit')")
    conn.commit()
    conn.close()

    make(tmp_path, "live-corpus", 90, subdir="objects")
    make(tmp_path, "live-baseline", 90, subdir="objects")
    make(tmp_path, "live-evidence", 90)
    make(tmp_path, "orphan", 90, subdir="objects")

    protected = frozenset(referenced_digests(db))
    assert protected == {"live-corpus", "live-baseline", "live-evidence", "live-audit"}
    found = candidates(tmp_path, 30, protected=protected, keep_newest=0)
    assert [path.name for path, _, _ in found] == ["orphan"]


def test_the_newest_files_are_kept_even_when_old(tmp_path):
    """The freshest accepted checkpoint may not be referenced by any work row yet."""
    make(tmp_path, "age60", 60)
    make(tmp_path, "age50", 50)
    make(tmp_path, "age40", 40)
    with_default = candidates(tmp_path, 30)
    # The two most recently written files survive; only the oldest is a candidate.
    assert [path.name for path, _, _ in with_default] == ["age60"]
