"""CLI smoke tests (the commands a reviewer will actually run)."""

from __future__ import annotations

from yuki.cli import main


def test_verify_self_checks_pass(capsys):
    assert main(["verify"]) == 0
    output = capsys.readouterr().out
    assert "0 failure(s)" in output
    assert "1474077.52" in output


def test_schedule_prints_published_rows(capsys):
    assert main(["schedule", "--months", "2"]) == 0
    output = capsys.readouterr().out
    assert "1000.00" in output
    assert "960.40" in output


def test_demo_runs_end_to_end(capsys):
    assert main(["demo"]) == 0
    output = capsys.readouterr().out
    assert "supply check            OK" in output
    assert "990.00000000" in output
    assert "inclusion proofs        all valid" in output
