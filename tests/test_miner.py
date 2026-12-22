"""Unit tests for the local training-miner front-end.

Nothing here contacts a real controller or reads a user credential.  The wallet
fixtures are generated in the temporary test directory with the existing
encrypted-backup helpers.
"""
from __future__ import annotations

from decimal import Decimal
import html
import json
import os
from pathlib import Path
import re
import shlex
import signal
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit

import pytest

from yuki import miner
from yuki.crypto.address import format_address
from yuki.crypto.backup import Argon2Params, encrypt_backup
from yuki.crypto.wallet import Wallet
from yuki.text_dispatch import DispatchError


def test_workdir_and_user_short_option_are_available_on_cli(tmp_path):
    config, _ = miner.parse_config(["-o", "http://127.0.0.1:8000", "--wallet", str(tmp_path / "worker.yukibak"),
        "--workdir", str(tmp_path / "miner"), "-u", "11" * 32])
    assert config.workdir == tmp_path / "miner"
    assert config.user == "11" * 32


def test_documented_miner_commands(tmp_path):
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    dashboard = (root / "site/dashboard.html").read_text(encoding="utf-8")
    commands = re.findall(r"^yuki-miner \\\n.*?lan_token.txt", readme, re.M | re.S)
    commands += re.findall(r'data-copy="(yuki-miner [^"]+)"', dashboard)
    assert len(commands) == 3
    for command in commands:
        command = html.unescape(command).replace("\\\n", " ").replace("$PWD", tmp_path.as_posix())
        args = shlex.split(command.replace("COORDINATOR_IP:PORT", "127.0.0.1:8000"))
        cfg, _ = miner.parse_config(args[1:])
        assert cfg.workdir == tmp_path / "work"


def test_wallet_display_address_in_config_and_cli(tmp_path):
    address = format_address(bytes.fromhex("ab" * 32))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(dict(url="http://127.0.0.1:8000", wallet="worker.yukibak",
                                   workdir=str(tmp_path), user=address)), encoding="utf-8")
    for extra in ([], ["--user", address], ["--user", "AB" * 32]):
        cfg, _ = miner.parse_config(["--config", str(path), *extra])
        assert cfg.user == "ab" * 32
    for invalid in (address[:-1], "yki1" + "gg" * 32, "ab" * 31 + "  "):
        with pytest.raises(miner.MinerError, match="user"):
            miner.parse_config(["--config", str(path), "--user", invalid])


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class FakeSignature:
    def to_bytes(self):
        return b"\xab" * 64


class FakeKey:
    def __init__(self, wallet):
        self.wallet = wallet

    def sign(self, message, ctx=None):
        self.wallet.sign_calls.append((message, ctx))
        return FakeSignature()


class FakeWallet:
    def __init__(self, address=b"\x11" * 32):
        self._address = address
        self.address_calls: list[int] = []
        self.key_versions: list[int] = []
        self.sign_calls = []

    def address(self, key_version=1):
        self.address_calls.append(key_version)
        return self._address

    def key_pair(self, key_version=1):
        self.key_versions.append(key_version)
        return FakeKey(self)


class FakeDispatcher:
    MINING_CONTEXT = b"YUKI/test/mining"

    def __init__(self, worker=None, device=None):
        self.device = device
        self.worker = worker
        self.worker_calls = []
        self.mining_calls = []
        self.endpoint_calls = []

    def validate_endpoint(self, url, allow_lan=False):
        self.endpoint_calls.append((url, allow_lan))
        parsed = urlsplit(url)
        if parsed.scheme != "http" or parsed.username or parsed.password or parsed.path not in ("", "/"):
            raise ValueError("loopback HTTP base URL required")
        host = parsed.hostname or ""
        if host == "127.0.0.1":
            return url.rstrip("/")
        if allow_lan and host in {"10.1.2.3", "192.168.1.5", "172.16.0.9"}:
            return url.rstrip("/")
        raise ValueError("public or unspecified endpoint rejected")

    def mining_message(self, path, account, timestamp):
        self.mining_calls.append((path, account, timestamp))
        return b"job-message"

    def worker_once(self, url, digest, wallet, output_dir, *, timeout=300,
                    key_version=1, allow_lan=False, on_trained=None):
        if self.device:
            on_trained(self.device)
        call = {"url": url, "digest": digest, "wallet": wallet, "output_dir": output_dir,
                "timeout": timeout, "key_version": key_version, "allow_lan": allow_lan}
        self.worker_calls.append(call)
        if self.worker is None:
            return receipt(digest)
        return self.worker(**call)


def receipt(digest, weight="16"):
    return {
        "status": "audited_pass",
        "work_id": "wu-" + digest,
        "weight": weight,
        "assignment_digest": digest,
        "evidence_digest": "a" * 64,
        "checkpoint_sha256": "b" * 64,
    }


def job_payload(digest="c" * 64, units=7):
    return {"job": {"assignment_digest": digest, "work_units": units}}


class SequenceJobs:
    """Returns queued responses; the last one repeats for a bounded loop."""

    def __init__(self, items):
        self.items = list(items)
        self.calls = 0
        self.timeouts = []

    def fetch(self, base, timeout=None):
        self.calls += 1
        self.timeouts.append(timeout)
        if not self.items:
            return {"job": None}
        if len(self.items) == 1:
            item = self.items[0]
        else:
            item = self.items.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def write_receipt(workdir, digest, weight="16"):
    folder = workdir / digest
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "receipt.json").write_text(json.dumps(receipt(digest, weight)), encoding="utf-8")


def write_pending(workdir, digest, assignment_digest=None):
    folder = workdir / digest
    folder.mkdir(parents=True, exist_ok=True)
    payload = {
        "assignment_digest": assignment_digest or digest,
        "evidence": "AA==", "checkpoint": "AA==", "signature": "00",
    }
    (folder / "result-request.json").write_text(json.dumps(payload), encoding="utf-8")


def config(tmp_path, **overrides):
    values = dict(
        url="http://127.0.0.1:18333", wallet=tmp_path / "wallet.yukibak", intensity=2,
        password_env="YUKI_MINER_TEST_PASSWORD", user=None, threads=1,
        key_version=1, allow_lan=False, cafile=None, lan_token_file=None,
        max_seconds=10.0, max_jobs=None,
        status_interval=1000.0, retry_pause=1.0, workdir=tmp_path / "work",
        audit_async=False,
    )
    values.update(overrides)
    return miner.MinerConfig(**values)


def make_session(cfg, dispatcher, jobs, clock=None, lines=None):
    clock = clock or FakeClock()
    lines = lines if lines is not None else []
    session = miner.MinerSession(
        cfg, FakeWallet(), "http://127.0.0.1:18333", dispatcher,
        job_client=jobs, backend=miner.BackendInfo("cpu", "test", cfg.threads, cfg.threads),
        clock=clock.monotonic, sleep=clock.sleep, console=lines.append)
    return session, clock, lines


def make_backup(tmp_path):
    wallet = Wallet.generate(account="miner-test", network="yuki-testnet")
    password = "fixture-only-password"
    blob = encrypt_backup(wallet.export_master_seed(), password, account=wallet.account,
                          network=wallet.network, params=Argon2Params.test_profile())
    path = tmp_path / "miner.yukibak"
    path.write_bytes(blob)
    return wallet, path, password


# --- bounded job loop -------------------------------------------------------


@pytest.mark.parametrize("device", ["cuda:0", "cpu", None])
def test_status_uses_training_result_not_thread_backend(tmp_path, device):
    session, _, lines = make_session(config(tmp_path, max_jobs=1), FakeDispatcher(device=device),
                                     SequenceJobs([job_payload()]))
    session.run()
    assert any("device=assignment-dependent" in line for line in lines)
    assert f"last_training_device={device or 'unknown'}" in session._status_text()


def test_no_job_uses_bounded_exponential_backoff(tmp_path):
    cfg = config(tmp_path, max_seconds=5.0, retry_pause=1.0)
    dispatcher = FakeDispatcher()
    session, clock, lines = make_session(cfg, dispatcher, SequenceJobs([{"job": None}]))

    assert session.run() == 0
    assert dispatcher.worker_calls == []
    assert clock.sleeps == [1.0, 2.0, 2.0]
    assert sum(clock.sleeps) == pytest.approx(5.0)
    assert any("accepted=0" in line and "rejected=0" in line for line in lines)
    assert session.idle_polls == 3
    assert session.total_idle_polls == 3
    state = json.loads((cfg.workdir / miner.STATE_FILE).read_text("utf-8"))
    assert state["idle_polls"] == 3



def test_disconnect_retries_same_job_without_counting_a_rejection(tmp_path):
    digest = "c" * 64
    calls = {"count": 0}

    def worker(**call):
        calls["count"] += 1
        if calls["count"] == 1:
            raise URLError("controller offline")
        return receipt(call["digest"])

    cfg = config(tmp_path, max_seconds=20.0, retry_pause=1.0, max_jobs=1)
    dispatcher = FakeDispatcher(worker=worker)
    jobs = SequenceJobs([job_payload(digest)])
    session, clock, lines = make_session(cfg, dispatcher, jobs)

    assert session.run() == 0
    assert [call["digest"] for call in dispatcher.worker_calls] == [digest, digest]
    assert calls["count"] == 2
    assert session.accepted == 1
    assert session.rejected == 0
    assert session.retries == 1
    assert session.network_errors == 1
    assert session.total_network_errors == 1
    assert session.total_rejected == 0
    assert session.idempotent_retries == 1
    assert jobs.calls == 1  # the retry did not re-discover a different job
    assert any("accepted=1" in line and "retries=1" in line for line in lines)
    assert any("targets/s (end-to-end)" in line for line in lines)
    assert any(line.startswith("[stats] session accepted=1") for line in lines)
    assert any(line.startswith("[stats] total accepted=1") for line in lines)


def test_completed_job_is_not_executed_again_when_resent(tmp_path):
    digest = "d" * 64
    cfg = config(tmp_path, max_seconds=3.0, retry_pause=1.0)
    dispatcher = FakeDispatcher()
    session, clock, lines = make_session(cfg, dispatcher, SequenceJobs([job_payload(digest)]))

    assert session.run() == 0
    assert len(dispatcher.worker_calls) == 1
    assert session.accepted == 1
    assert any("already completed" in line for line in lines)


def test_max_jobs_stops_before_fetching_another_assignment(tmp_path):
    first, second = "e" * 64, "f" * 64
    jobs = SequenceJobs([job_payload(first), job_payload(second)])
    cfg = config(tmp_path, max_seconds=100.0, max_jobs=1)
    dispatcher = FakeDispatcher()
    session, clock, lines = make_session(cfg, dispatcher, jobs)

    assert session.run() == 0
    assert len(dispatcher.worker_calls) == 1
    assert dispatcher.worker_calls[0]["digest"] == first
    assert jobs.calls == 1


def test_explicit_rejection_is_counted_and_not_retried(tmp_path):
    digest = "1" * 64

    def worker(**call):
        raise HTTPError(call["url"] + "/text-result", 400, "audit rejected", None, None)

    cfg = config(tmp_path, max_seconds=2.0, retry_pause=1.0)
    dispatcher = FakeDispatcher(worker=worker)
    session, clock, lines = make_session(cfg, dispatcher, SequenceJobs([job_payload(digest)]))

    assert session.run() == 0
    assert session.accepted == 0
    assert session.rejected == 1
    assert session.retries == 0
    assert session.network_errors == 0
    assert session.total_rejected == 1
    assert len(dispatcher.worker_calls) == 1
    assert any("already rejected" in line for line in lines)
    state = json.loads((cfg.workdir / miner.STATE_FILE).read_text("utf-8"))
    assert state["network_errors"] == 0
    assert state["rejected_digests"] == [digest]


def test_receipt_with_wrong_digest_is_not_counted(tmp_path):
    digest = "2" * 64
    cfg = config(tmp_path, max_seconds=5.0, max_jobs=1)
    dispatcher = FakeDispatcher(worker=lambda **call: receipt("3" * 64))
    session, clock, lines = make_session(cfg, dispatcher, SequenceJobs([job_payload(digest)]))

    with pytest.raises(miner.MinerError, match="different assignment"):
        session.run()
    assert session.accepted == 0
    assert session.rejected == 0
    assert len(dispatcher.worker_calls) == miner.MAX_LIMITED_RETRIES


def test_max_seconds_clamps_job_and_worker_network_timeouts(tmp_path):
    digest = "6" * 64
    clock = FakeClock()

    class AdvancingJobs(SequenceJobs):
        def fetch(self, base, timeout=None):
            self.calls += 1
            self.timeouts.append(timeout)
            clock.now += 3.0
            return job_payload(digest)

    jobs = AdvancingJobs([])
    cfg = config(tmp_path, max_seconds=5.0, max_jobs=1)
    dispatcher = FakeDispatcher()
    session, _, _ = make_session(cfg, dispatcher, jobs, clock=clock)

    assert session.run() == 0
    assert jobs.timeouts[0] == pytest.approx(5.0)
    assert dispatcher.worker_calls[0]["timeout"] == pytest.approx(2.0)


def test_download_integrity_error_retries_then_succeeds(tmp_path):
    digest = "7" * 64
    calls = {"count": 0}

    def worker(**call):
        calls["count"] += 1
        if calls["count"] == 1:
            raise DispatchError("downloaded input digest mismatch")
        return receipt(call["digest"])

    cfg = config(tmp_path, max_seconds=20.0, retry_pause=1.0, max_jobs=1)
    dispatcher = FakeDispatcher(worker=worker)
    session, clock, lines = make_session(cfg, dispatcher, SequenceJobs([job_payload(digest)]))

    assert session.run() == 0
    assert calls["count"] == 2
    assert session.accepted == 1
    assert session.rejected == 0
    assert session.network_errors == 0
    assert session.retries == 1
    assert session.idempotent_retries == 1
    state = json.loads((cfg.workdir / miner.STATE_FILE).read_text("utf-8"))
    assert state["accepted_unique"] == 1
    assert state["rejected_unique"] == 0


def test_deterministic_integrity_error_is_not_a_permanent_reject(tmp_path):
    digest = "8" * 64
    calls = {"count": 0}

    def worker(**call):
        calls["count"] += 1
        raise DispatchError("downloaded input digest mismatch")

    cfg = config(tmp_path, max_seconds=20.0, retry_pause=1.0)
    dispatcher = FakeDispatcher(worker=worker)
    session, clock, lines = make_session(cfg, dispatcher, SequenceJobs([job_payload(digest)]))

    with pytest.raises(miner.MinerError, match="not counted as an audit rejection"):
        session.run()
    assert calls["count"] == miner.MAX_LIMITED_RETRIES
    assert session.rejected == 0
    assert session.total_rejected == 0
    assert digest not in session._rejected_jobs


def test_restart_uses_receipts_and_reject_cache_not_larger_state(tmp_path):
    workdir = tmp_path / "work"
    accepted = "4" * 64
    rejected = "5" * 64
    write_receipt(workdir, accepted, "9.5")
    (workdir / miner.STATE_FILE).write_text(json.dumps({
        "version": miner.STATE_VERSION,
        "accepted_unique": 99, "targets": "999",
        "network_errors": 4, "rejected_unique": 1,
        "rejected_digests": [rejected],
        "idempotent_retries": 2, "idle_polls": 7,
    }), encoding="utf-8")

    cfg = config(tmp_path, workdir=workdir)
    session, clock, lines = make_session(cfg, FakeDispatcher(), SequenceJobs([]))

    assert session.total_accepted == 1  # receipt, not state's 99
    assert session.total_targets == Decimal("9.5")
    assert accepted in session.completed
    assert rejected in session._rejected_jobs
    assert session.total_rejected == 1
    assert session.total_network_errors == 4
    assert session.total_idempotent_retries == 2
    assert session.total_idle_polls == 7
    rewritten = json.loads((workdir / miner.STATE_FILE).read_text("utf-8"))
    assert rewritten["accepted_unique"] == 1
    assert rewritten["targets"] == "9.5"


def test_signal_handlers_raise_minestop_and_restore(monkeypatch):
    installed = {}

    monkeypatch.setattr(miner.signal, "getsignal", lambda signum: f"old-{signum}")

    def fake_signal(signum, handler):
        installed[signum] = handler

    monkeypatch.setattr(miner.signal, "signal", fake_signal)
    previous = miner._install_signal_handlers()
    assert signal.SIGINT in previous
    with pytest.raises(miner.MinerStop) as failure:
        installed[signal.SIGINT](signal.SIGINT, None)
    assert "SIGINT" in str(failure.value)
    miner._restore_signal_handlers(previous)
    assert installed[signal.SIGINT] == f"old-{signal.SIGINT}"


def test_lost_response_restart_resends_pending_result_without_retraining(tmp_path):
    digest = "9" * 64
    workdir = tmp_path / "work"

    def lost_worker(**call):
        # The server committed, but the response never reached the miner.
        write_pending(workdir, digest)
        raise URLError("response lost after commit")

    first_cfg = config(tmp_path, workdir=workdir, max_seconds=0.5, retry_pause=0.1)
    first, _, _ = make_session(
        first_cfg, FakeDispatcher(worker=lost_worker), SequenceJobs([job_payload(digest)]))
    assert first.run() == 0
    assert digest not in first.completed
    assert not (workdir / digest / "receipt.json").exists()
    assert (workdir / digest / "result-request.json").exists()

    resumed = []

    def resumed_worker(**call):
        assert call["digest"] == digest
        assert (workdir / digest / "result-request.json").exists()
        resumed.append(call["digest"])
        write_receipt(workdir, digest, "21")
        return receipt(digest, "21")

    second_cfg = config(tmp_path, workdir=workdir, max_seconds=5.0, max_jobs=1)
    second = FakeDispatcher(worker=resumed_worker)
    new_jobs = SequenceJobs([job_payload("a" * 64)])
    session, _, lines = make_session(second_cfg, second, new_jobs)
    assert session._pending_jobs == [digest]
    assert session.run() == 0
    assert resumed == [digest]  # exactly one resend, never a retrain
    assert new_jobs.calls == 0  # pending work is handled before new jobs
    assert session.accepted == 1
    assert session.total_accepted == 1
    assert (workdir / digest / "receipt.json").exists()
    assert any("resending saved result" in line for line in lines)

    third, _, _ = make_session(
        second_cfg, FakeDispatcher(), SequenceJobs([job_payload(digest)]))
    assert third._pending_jobs == []
    assert third.total_accepted == 1
    assert third.total_targets == Decimal("21")


def test_pending_result_digest_must_match_directory(tmp_path):
    workdir = tmp_path / "work"
    digest = "b" * 64
    write_pending(workdir, digest, assignment_digest="c" * 64)
    session, _, _ = make_session(
        config(tmp_path, workdir=workdir), FakeDispatcher(), SequenceJobs([]))
    assert session._pending_jobs == []


def test_workdir_must_be_absolute_local_path(tmp_path):
    backup = tmp_path / "wallet.yukibak"
    for index, bad in enumerate(("relative-work", r"\\server\share", "//server/share",
                                 "file:///tmp/work")):
        path = tmp_path / f"bad-workdir-{index}.json"
        path.write_text(json.dumps({
            "url": "http://127.0.0.1:18333", "wallet": str(backup), "workdir": bad,
        }), encoding="utf-8")
        with pytest.raises(miner.MinerError, match="workdir"):
            miner.parse_config(["--config", str(path)])


# --- configuration and wallet metadata -------------------------------------


def test_cli_overrides_config_and_rejects_secret_fields(tmp_path):
    backup = tmp_path / "wallet.yukibak"
    path = tmp_path / "miner.json"
    path.write_text(json.dumps({
        "url": "http://127.0.0.1:1111", "wallet": str(backup), "threads": 1,
        "retry_pause": 2, "allow_lan": False,
    }), encoding="utf-8")

    cfg, args = miner.parse_config([
        "--config", str(path), "-o", "http://127.0.0.1:2222", "--threads", "3",
        "--allow-lan",
    ])
    assert cfg.url == "http://127.0.0.1:2222"
    assert cfg.wallet == backup
    assert cfg.threads == 3
    assert cfg.retry_pause == 2.0
    assert cfg.allow_lan is True

    secret_path = tmp_path / "secret.json"
    secret_path.write_text(json.dumps({
        "url": "http://127.0.0.1:1111", "wallet": str(backup), "password": "hunter2",
    }), encoding="utf-8")
    before = secret_path.read_bytes()
    with pytest.raises(miner.MinerError) as failure:
        miner.parse_config(["--config", str(secret_path)])
    assert "hunter2" not in str(failure.value)
    assert secret_path.read_bytes() == before  # config is never rewritten

    wrong_type = tmp_path / "wrong-type.json"
    wrong_type.write_text(json.dumps({
        "url": "http://127.0.0.1:1111", "wallet": str(backup), "threads": "4",
    }), encoding="utf-8")
    with pytest.raises(miner.MinerError, match="threads must be an integer"):
        miner.parse_config(["--config", str(wrong_type)])


def test_endpoint_validator_rejects_public_and_credentials_but_allows_lan(tmp_path):
    dispatcher = FakeDispatcher()
    with pytest.raises(miner.MinerError, match="endpoint rejected"):
        miner.resolve_endpoint(config(tmp_path, url="http://8.8.8.8:18333"), dispatcher)
    with pytest.raises(miner.MinerError, match="endpoint rejected"):
        miner.resolve_endpoint(
            config(tmp_path, url="http://user:pass@127.0.0.1:18333"), dispatcher)
    assert miner.resolve_endpoint(
        config(tmp_path, url="http://10.1.2.3:18333", allow_lan=True), dispatcher
    ) == "http://10.1.2.3:18333"
    assert dispatcher.endpoint_calls[-1] == ("http://10.1.2.3:18333", True)


def test_wallet_backup_decrypts_with_existing_api_and_never_echoes_password(tmp_path):
    wallet, path, password = make_backup(tmp_path)
    loaded = miner.load_wallet(path, password, 1)
    assert loaded.address() == wallet.address()
    with pytest.raises(miner.MinerError) as failure:
        miner.load_wallet(path, "definitely-wrong-password", 1)
    assert "definitely-wrong-password" not in str(failure.value)


def test_dry_run_does_not_decrypt_prompt_or_use_network(tmp_path, monkeypatch, capsys):
    wallet, path, password = make_backup(tmp_path)
    config_path = tmp_path / "dry.json"
    config_path.write_text(json.dumps({
        "url": "http://127.0.0.1:18333", "wallet": str(path),
        "password_env": "YUKI_MINER_TEST_PASSWORD", "max_seconds": 5, "threads": 2,
    }), encoding="utf-8")
    monkeypatch.setenv("YUKI_MINER_TEST_PASSWORD", password)
    seen = {}

    def fake_dispatch():
        seen["omp"] = os.environ.get("OMP_NUM_THREADS")
        seen["mkl"] = os.environ.get("MKL_NUM_THREADS")
        return FakeDispatcher()

    monkeypatch.setattr(miner, "load_dispatch", fake_dispatch)
    monkeypatch.setattr(
        miner, "decrypt_backup",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("dry run decrypted")))
    monkeypatch.setattr(
        "getpass.getpass",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("dry run prompted")))
    monkeypatch.setattr(
        miner, "urlopen",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("dry run used network")))

    assert miner.main(["--config", str(config_path), "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "dry run" in output
    assert wallet.account in output
    assert password not in output
    assert "not read in dry run" in output
    assert "no decryption or network I/O performed" in output
    assert seen == {"omp": "2", "mkl": "2"}


def test_signed_job_request_uses_raw_account_and_key_version(tmp_path):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size):
            return b'{"job": null}'

    class Opener:
        def __init__(self):
            self.request = None
            self.timeout = None

        def __call__(self, request, timeout):
            self.request = request
            self.timeout = timeout
            return Response()

    wallet = FakeWallet(b"\x22" * 32)
    dispatcher = FakeDispatcher()
    opener = Opener()
    client = miner.JobClient(dispatcher, wallet, 2, now=lambda: 1234, opener=opener)

    assert client.fetch("http://127.0.0.1:18333", timeout=0.5) == {"job": None}
    assert opener.timeout == pytest.approx(0.5)
    headers = {key.lower(): value for key, value in opener.request.header_items()}
    assert opener.request.full_url == "http://127.0.0.1:18333/mining/job"
    assert headers["x-yuki-account"] == ("22" * 32)
    assert headers["x-yuki-time"] == "1234"
    assert headers["x-yuki-signature"] == ("ab" * 64)
    assert dispatcher.mining_calls == [("/mining/job", b"\x22" * 32, 1234)]
    assert wallet.address_calls[-1] == 1  # raw account, not the rotated address
    assert wallet.key_versions == [2]
    assert wallet.sign_calls[-1][1] == FakeDispatcher.MINING_CONTEXT


def test_workdir_lock_refuses_a_second_miner(tmp_path):
    first = miner.WorkdirLock(tmp_path / "shared")
    first.acquire()
    try:
        with pytest.raises(miner.MinerError, match="already in use"):
            miner.WorkdirLock(tmp_path / "shared").acquire()
    finally:
        first.release()
    with miner.WorkdirLock(tmp_path / "shared"):
        pass


def test_configure_cpu_backend_applies_real_thread_calls(tmp_path, monkeypatch):
    class FakeTorch:
        __version__ = "9.9-test"
        def __init__(self):
            self.intra = 1
            self.interop = 1
            self.calls = []
        def set_num_threads(self, value):
            self.intra = value
            self.calls.append(("intra", value))
        def get_num_threads(self):
            return self.intra
        def set_num_interop_threads(self, value):
            self.interop = value
            self.calls.append(("interop", value))
        def get_num_interop_threads(self):
            return self.interop

    fake = FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", fake)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    info = miner.configure_cpu_backend(3)
    assert miner.DEFAULT_THREADS == 1
    assert info == miner.BackendInfo("cpu", "9.9-test", 3, 3)
    assert ("intra", 3) in fake.calls and ("interop", 3) in fake.calls
    assert os.environ["OMP_NUM_THREADS"] == "3"


def _self_signed(path):
    """A throwaway certificate, only to prove the opener is configured."""
    import datetime
    import ipaddress
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=1))
            .not_valid_after(now + datetime.timedelta(hours=1))
            .add_extension(x509.SubjectAlternativeName(
                [x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
            .sign(key, hashes.SHA256()))
    path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return path


def test_cafile_configures_tls_for_the_job_request(tmp_path):
    """The job request is its own HTTP call, separate from worker_once."""
    cert = _self_signed(tmp_path / "cert.pem")
    cfg = config(tmp_path, cafile=cert)
    session = miner.MinerSession(cfg, object(), "https://127.0.0.1:1", object())
    assert session.job_client.opener is not None


def test_without_cafile_the_job_request_keeps_the_default_opener(tmp_path):
    cfg = config(tmp_path)
    session = miner.MinerSession(cfg, object(), "http://127.0.0.1:1", object())
    assert session.job_client.opener is None


# ---------------------------------------------------------------------------
# audit_async tests
# ---------------------------------------------------------------------------

def test_audit_async_default_is_true():
    cfg = miner.MinerConfig(
        url="http://127.0.0.1:1", wallet="/tmp/w.yukibak", intensity=1,
        password_env="X", user=None, threads=1, key_version=1,
        allow_lan=False, cafile=None, lan_token_file=None,
        max_seconds=None, max_jobs=None, status_interval=10.0,
        retry_pause=1.0, workdir="/tmp/wd",
    )
    assert cfg.audit_async is True


def test_audit_async_false_runs_synchronously(tmp_path):
    """When audit_async=False the audit blocks before the next job starts."""
    audit_calls: list[str] = []

    class AuditDispatcher(FakeDispatcher):
        def audit_once(self, *a, **kw):
            audit_calls.append("audit")
            return None

    # Three jobs; audit fires after job 3 (audit_interval=3)
    jobs_seq = [job_payload("a" * 64), job_payload("b" * 64), job_payload("c" * 64)]
    cfg = config(tmp_path, max_jobs=3, audit_interval=3, audit_async=False)
    dispatcher = AuditDispatcher()
    session, _, _ = make_session(cfg, dispatcher, SequenceJobs(jobs_seq))
    # Patch _run_audit_once to record call without network
    recorded: list[str] = []
    session._run_audit_once = lambda: recorded.append("audit")  # type: ignore[method-assign]
    session.run()
    assert len(recorded) == 1


def test_audit_async_true_does_not_block_training(tmp_path):
    """When audit_async=True the audit thread is started and training continues."""
    import time as _time

    barrier = {"done": False}

    cfg = config(tmp_path, max_jobs=3, audit_interval=3, audit_async=True)
    dispatcher = FakeDispatcher()
    jobs_seq = [job_payload("a" * 64), job_payload("b" * 64), job_payload("c" * 64)]
    session, _, lines = make_session(cfg, dispatcher, SequenceJobs(jobs_seq))

    def slow_audit():
        _time.sleep(0.05)
        barrier["done"] = True

    session._run_audit_once = slow_audit  # type: ignore[method-assign]
    session.run()
    # run() joins the thread for up to 5 s, so by now it must have finished
    assert barrier["done"]


def test_audit_async_skips_when_previous_still_running(tmp_path):
    """A second audit slot is skipped when the first thread is still live."""
    import threading as _threading

    started = []
    block = _threading.Event()

    cfg = config(tmp_path, max_jobs=6, audit_interval=3, audit_async=True)
    dispatcher = FakeDispatcher()
    jobs_seq = [job_payload(d * 64) for d in "abcdef"]
    session, _, lines = make_session(cfg, dispatcher, SequenceJobs(jobs_seq))

    def blocking_audit():
        started.append(1)
        block.wait(timeout=2.0)

    session._run_audit_once = blocking_audit  # type: ignore[method-assign]
    session.run()
    block.set()
    # Only the first trigger (accepted==3) should have launched a thread;
    # the second trigger (accepted==6) should have been skipped.
    assert len(started) == 1
    assert any("still running" in ln for ln in lines)
