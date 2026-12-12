from __future__ import annotations

import pytest

from scripts import replicate_check
from yuki.replication import ReplicationError


def test_default_tolerance_comes_from_evidence_steps(monkeypatch):
    monkeypatch.setattr(replicate_check.text_work, "parse_evidence",
                        lambda raw: ({"steps": 128}, {}))
    tolerance = replicate_check.resolve_tolerance([b"a", b"b"])
    assert tolerance["steps"] == 128
    assert tolerance["atol"] == 1e-3
    assert tolerance["rtol"] == 1e-9


def test_explicit_tolerance_overrides_policy(monkeypatch):
    monkeypatch.setattr(replicate_check.text_work, "parse_evidence",
                        lambda raw: ({"steps": 128}, {}))
    tolerance = replicate_check.resolve_tolerance([b"a"], atol=2e-5, rtol=1e-7)
    assert tolerance["atol"] == 2e-5
    assert tolerance["rtol"] == 1e-7


def test_inconsistent_steps_are_rejected(monkeypatch):
    def parse(raw):
        return ({"steps": 64 if raw == b"a" else 128}, {})
    monkeypatch.setattr(replicate_check.text_work, "parse_evidence", parse)
    with pytest.raises(ReplicationError, match="steps"):
        replicate_check.resolve_tolerance([b"a", b"b"])


def test_cli_does_not_default_to_a_fixed_tolerance():
    parser = replicate_check.build_parser()
    args = parser.parse_args(["a", "b"])
    assert args.atol is None
    assert args.rtol is None
