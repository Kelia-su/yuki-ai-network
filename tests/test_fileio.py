"""Bounded atomic-replace behavior for transient Windows sharing errors."""
import errno
import json
import os
import threading
import time

import pytest

from yuki import fileio


def _sharing_error(winerror=5):
    exc = PermissionError(errno.EACCES, "transient sharing violation")
    exc.winerror = winerror
    return exc


def test_transient_permission_errors_retry_and_keep_old_until_success(tmp_path, monkeypatch):
    target = tmp_path / "progress.json"
    target.write_bytes(b"old")
    temporary = tmp_path / "progress.json.tmp"
    temporary.write_bytes(b"new")

    real_replace = os.replace
    failures = [_sharing_error(5), _sharing_error(32)]
    observed = []

    def flaky_replace(source, destination):
        observed.append((source, destination, target.read_bytes()))
        if failures:
            raise failures.pop(0)
        real_replace(source, destination)

    monkeypatch.setattr(fileio.os, "replace", flaky_replace)
    monkeypatch.setattr(fileio.time, "sleep", lambda _seconds: None)

    fileio.atomic_replace(temporary, target)

    assert [entry[2] for entry in observed] == [b"old", b"old", b"old"]
    assert target.read_bytes() == b"new"
    assert not temporary.exists()


def test_retry_budget_clips_sleep_and_preserves_error(monkeypatch):
    now = [0.0]
    slept = []
    failure = _sharing_error(5)
    def fail(*_):
        raise failure
    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds
    monkeypatch.setattr(fileio.os, "replace", fail)
    monkeypatch.setattr(fileio.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(fileio.time, "sleep", sleep)
    with pytest.raises(PermissionError) as caught:
        fileio.atomic_replace("temporary", "target")
    assert caught.value is failure
    assert sum(slept) == pytest.approx(2.0)
    assert max(slept) <= .1


@pytest.mark.parametrize("failure", [OSError(errno.ENOSPC, "disk full"), IsADirectoryError("directory")])
def test_other_errors_are_not_retried(failure, monkeypatch):
    def fail(*_):
        raise failure
    def unexpected_sleep(_):
        pytest.fail("non-transient error retried")
    monkeypatch.setattr(fileio.os, "replace", fail)
    monkeypatch.setattr(fileio.time, "sleep", unexpected_sleep)
    with pytest.raises(type(failure)) as caught:
        fileio.atomic_replace("temporary", "target")
    assert caught.value is failure


def test_concurrent_json_reader_and_writer_remain_complete(tmp_path):
    from yuki.text_dispatch import atomic_blob
    target = tmp_path / "progress.json"
    atomic_blob(target, json.dumps({"sequence": 0, "data": "x" * 2048}).encode())
    done = threading.Event()
    errors = []
    def read():
        try:
            while not done.is_set():
                result = json.loads(fileio.read_text(target))
                assert result["data"] == "x" * 2048
        except BaseException as exc:
            errors.append(exc)
    reader = threading.Thread(target=read)
    reader.start()
    try:
        for sequence in range(100):
            atomic_blob(target, json.dumps({"sequence": sequence, "data": "x" * 2048}).encode())
    finally:
        done.set()
        reader.join(5)
    assert not errors
    assert not reader.is_alive()
    assert len(list(tmp_path.iterdir())) == 1


def test_exhausted_retries_keep_old_and_raise_original(tmp_path, monkeypatch):
    target = tmp_path / "progress.json"
    target.write_bytes(b"old")
    temporary = tmp_path / "progress.json.tmp"
    temporary.write_bytes(b"new")

    failure = _sharing_error(5)
    calls = []

    def denied_replace(_source, _destination):
        calls.append(1)
        raise failure

    monkeypatch.setattr(fileio.os, "replace", denied_replace)
    monkeypatch.setattr(fileio.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(fileio, "RETRY_TOTAL_SECONDS", 0.0)

    with pytest.raises(PermissionError) as caught:
        fileio.atomic_replace(temporary, target)

    assert caught.value is failure
    assert calls == [1]
    assert target.read_bytes() == b"old"
    assert temporary.exists()


def test_non_sharing_oserror_propagates_without_retry(tmp_path, monkeypatch):
    target = tmp_path / "progress.json"
    target.write_bytes(b"old")
    temporary = tmp_path / "missing.tmp"

    failure = FileNotFoundError(errno.ENOENT, "temporary file disappeared")
    calls = []

    def missing_replace(_source, _destination):
        calls.append(1)
        raise failure

    monkeypatch.setattr(fileio.os, "replace", missing_replace)

    with pytest.raises(FileNotFoundError) as caught:
        fileio.atomic_replace(temporary, target)

    assert caught.value is failure
    assert calls == [1]
    assert target.read_bytes() == b"old"


@pytest.mark.skipif(os.name != "nt", reason="Windows delete-share semantics")
def test_windows_open_reader_then_release(tmp_path):
    target = tmp_path / "progress.json"
    target.write_bytes(b"old")
    temporary = tmp_path / "progress.json.tmp"
    temporary.write_bytes(b"new")

    reader = open(target, "rb")
    timer = threading.Timer(0.05, reader.close)
    timer.start()
    try:
        fileio.atomic_replace(temporary, target)
    finally:
        timer.cancel()
        reader.close()

    assert target.read_bytes() == b"new"
    assert not temporary.exists()


def test_read_retries_two_sharing_errors_then_succeeds(tmp_path, monkeypatch):
    target = tmp_path / "progress.json"
    target.write_bytes(b"complete")
    real_open = open
    failures = [_sharing_error(5), _sharing_error(32)]
    calls = []

    def flaky_open(path, *args, **kwargs):
        calls.append(path)
        if failures:
            raise failures.pop(0)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(fileio, "open", flaky_open, raising=False)
    monkeypatch.setattr(fileio.time, "sleep", lambda _seconds: None)

    assert fileio.read_text(target) == "complete"
    assert fileio.read_bytes(target) == b"complete"
    assert len(calls) == 4


def test_read_exhausted_retries_raise_original(tmp_path, monkeypatch):
    target = tmp_path / "progress.json"
    target.write_bytes(b"complete")
    failure = _sharing_error(5)
    calls = []

    def denied_open(_path, *_args, **_kwargs):
        calls.append(1)
        raise failure

    monkeypatch.setattr(fileio, "open", denied_open, raising=False)
    monkeypatch.setattr(fileio.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(fileio, "RETRY_TOTAL_SECONDS", 0.0)

    with pytest.raises(PermissionError) as caught:
        fileio.read_text(target)

    assert caught.value is failure
    assert calls == [1]


def test_read_missing_file_propagates_without_retry(tmp_path, monkeypatch):
    def unexpected_sleep(_seconds):
        pytest.fail("missing file retried")

    monkeypatch.setattr(fileio.time, "sleep", unexpected_sleep)

    with pytest.raises(FileNotFoundError):
        fileio.read_bytes(tmp_path / "missing.json")
