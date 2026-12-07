"""Small, dependency-free helpers for durable atomic file replacement.

Windows readers and scanners can hold a destination file open without delete
sharing for a moment.  ``os.replace`` then fails with ``PermissionError``
(``WinError 5``/``32``).  A short bounded retry is appropriate for that
transient race, but the destination must never be deleted, truncated, or
written in place: every attempt remains a whole-file ``os.replace``.
"""
from __future__ import annotations

import os
import time

# Total wall-clock budget for transient retries and the 10ms -> 100ms backoff.
RETRY_TOTAL_SECONDS = 2.0
RETRY_INITIAL_SECONDS = 0.01
RETRY_MAX_SECONDS = 0.1


def atomic_replace(temp, dest) -> None:
    """Atomically replace *dest* with *temp*, retrying transient sharing errors.

    ``PermissionError`` is retried with exponential backoff for at most
    ``RETRY_TOTAL_SECONDS``.  Once the budget is exhausted the original
    exception is re-raised unchanged.  Other ``OSError`` types (disk full, bad
    path, missing temporary file, ...) propagate immediately.  The caller keeps
    ownership of cleaning up *temp*.
    """
    temp = os.fspath(temp)
    dest = os.fspath(dest)
    deadline = time.monotonic() + RETRY_TOTAL_SECONDS
    delay = RETRY_INITIAL_SECONDS
    while True:
        try:
            os.replace(temp, dest)
            return
        except PermissionError as exc:
            if os.name == "nt" and getattr(exc, "winerror", None) not in (None, 5, 32):
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, RETRY_MAX_SECONDS)


def _read_with_retry(path, mode, encoding=None):
    path = os.fspath(path)
    deadline = time.monotonic() + RETRY_TOTAL_SECONDS
    delay = RETRY_INITIAL_SECONDS
    kwargs = {} if encoding is None else {"encoding": encoding}
    while True:
        try:
            with open(path, mode, **kwargs) as handle:
                return handle.read()
        except PermissionError as exc:
            if os.name == "nt" and getattr(exc, "winerror", None) not in (None, 5, 32):
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, RETRY_MAX_SECONDS)


def read_bytes(path):
    """Read a whole file, retrying transient Windows sharing errors.

    Uses the same bounded 2s/10ms-100ms policy as ``atomic_replace``.  Handles
    are closed by ``with`` on both successful and failed reads; non-sharing
    errors propagate immediately.
    """
    return _read_with_retry(path, "rb")


def read_text(path, encoding="utf-8"):
    """Read UTF-8 text (or *encoding*), retrying transient sharing errors."""
    return _read_with_retry(path, "r", encoding)
