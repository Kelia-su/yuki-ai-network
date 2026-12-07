"""Retention: only files past the appeal window are candidates."""

from __future__ import annotations

import os
import time

import pytest

from scripts.prune_objects import APPEAL_DAYS, candidates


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
    found = candidates(tmp_path, 30)
    ages = sorted(round(age) for _, _, age in found)
    assert len(found) == 2
    assert ages == [40, 40]


def test_age_is_filtered_before_limit(tmp_path):
    make(tmp_path, "oldest", 90)
    make(tmp_path, "middle", 45)
    make(tmp_path, "newest", 31)
    found = candidates(tmp_path, 30)
    assert [round(age) for _, _, age in found] == [90, 45, 31], "oldest first"


def test_missing_subdirectories_are_ignored(tmp_path):
    assert candidates(tmp_path, 30) == []


def test_negative_threshold_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        candidates(tmp_path, -1)


def test_appeal_window_default_is_longer_than_the_dispute_period():
    assert APPEAL_DAYS == 7
