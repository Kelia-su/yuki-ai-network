"""Unit tests for scripts/soak_test.py helper functions.

These tests cover only the pure-Python helpers (_read_pid, _is_alive,
cmd_status) so they run without spawning real processes or requiring
any network access.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

# Add scripts/ to path so the module can be imported directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import soak_test as st


# ---------------------------------------------------------------------------
# _read_pid
# ---------------------------------------------------------------------------

def test_read_pid_returns_none_when_file_missing(tmp_path):
    """No pid file → _read_pid returns None."""
    assert st._read_pid(tmp_path) is None


def test_read_pid_returns_int_when_file_valid(tmp_path):
    """A file containing '12345' → _read_pid returns 12345."""
    st._pid_file(tmp_path).write_text("12345\n")
    assert st._read_pid(tmp_path) == 12345


def test_read_pid_returns_none_for_non_integer_content(tmp_path):
    """Garbage content in the pid file → _read_pid returns None."""
    st._pid_file(tmp_path).write_text("not-a-number\n")
    assert st._read_pid(tmp_path) is None


# ---------------------------------------------------------------------------
# cmd_status
# ---------------------------------------------------------------------------

def test_cmd_status_returns_1_when_no_pid_file(tmp_path, capsys):
    """cmd_status returns 1 when there is no pid file."""
    result = st.cmd_status(tmp_path)
    assert result == 1
    out = capsys.readouterr().out
    assert "not running" in out or "soak.pid" in out


def test_cmd_status_returns_0_when_process_is_alive(tmp_path, capsys):
    """cmd_status returns 0 when the recorded PID is alive."""
    # Use the current process's PID — guaranteed to be alive
    st._pid_file(tmp_path).write_text(str(os.getpid()))
    result = st.cmd_status(tmp_path)
    assert result == 0
    out = capsys.readouterr().out
    assert "running" in out
