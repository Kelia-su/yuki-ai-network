"""The audit summary reads what the coordinator wrote."""

from __future__ import annotations

import json

from scripts.audit_summary import load, percentile, summarise


def write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_summary_counts_passes_and_reports_the_worst_error(tmp_path):
    rows = [
        {"passed": True, "stats": {"max_abs": "1e-12", "elements": 100}},
        {"passed": True, "stats": {"max_abs": "5e-12", "elements": 100}},
        {"passed": False, "stats": {"max_abs": "1e-3", "elements": 100}},
    ]
    path = write(tmp_path / "a.jsonl", rows)
    s = summarise(load(path))
    assert s["records"] == 3
    assert s["passed"] == 2
    assert s["failed"] == 1
    assert s["max"] == 5e-12, "a failed record must not set the passing worst case"
    assert s["elements"] == 100


def test_percentiles_are_sane():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert percentile(values, 0.5) == 3.0
    assert percentile(values, 0.99) == 5.0
    assert percentile([], 0.5) == 0.0


def test_malformed_lines_are_skipped(tmp_path):
    path = tmp_path / "b.jsonl"
    path.write_text('{"passed": true, "stats": {"max_abs": "1e-12"}}\nnot json\n\n', encoding="utf-8")
    rows = load(path)
    assert len(rows) == 1
