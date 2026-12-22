"""Local soak launcher tests with no real processes or training."""
from __future__ import annotations

import importlib.util
from contextlib import closing, nullcontext
from decimal import Decimal
import os
from pathlib import Path
import sqlite3
import sys
from unittest.mock import Mock

import pytest


def _script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


launcher = _script("soak_test")
driver = _script("local_soak_2h")


@pytest.fixture
def drain(tmp_path, monkeypatch):
    database = tmp_path / "soak.db"
    (tmp_path / "miner").mkdir()
    now = 0.0

    def tick(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr(driver.time, "monotonic", lambda: now)
    monkeypatch.setattr(driver.time, "sleep", tick)
    with closing(sqlite3.connect(database, isolation_level=None)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("CREATE TABLE works(task_id TEXT, work_id TEXT)")
        connection.execute("CREATE TABLE text_dispatch_tasks(task_id TEXT)")
        processes = [Mock(poll=Mock(return_value=None)) for _ in range(2)]
        yield (database, tmp_path, "current", *processes, 5.0), connection


def test_drain_waits_for_current_feeder_then_database_then_miner(drain, tmp_path, monkeypatch):
    args, connection = drain
    coordinator = Mock()
    coordinator.node.store.read.return_value = nullcontext(connection)
    config = dict(run_dir=tmp_path, worker_account="worker", window_id=driver.WINDOW_ID,
                  steps=64, corpus="corpus", baseline="baseline", instance_id="current")
    feeder = driver.SoakFeeder(coordinator, config, driver.threading.Event())
    driver._write_json(feeder.progress_path, {"instance_id": "old", "stopped": True, "error": "old"})
    state = tmp_path / "miner" / "miner-state.json"
    driver._write_json(state, {"accepted_unique": 0})

    def changes():
        assert feeder.stop_file.is_file()
        feeder._progress()
        yield
        connection.execute("INSERT INTO text_dispatch_tasks VALUES ('last')")
        feeder._loop()
        yield
        connection.execute("INSERT INTO works VALUES ('last', 'accepted')")
        yield
        state.write_text("{", encoding="utf-8")
        yield
        driver._write_json(state, {"accepted_unique": True})
        yield
        driver._write_json(state, {"accepted_unique": 1})
        yield

    updates = changes()
    tick = driver.time.sleep

    def advance(seconds):
        tick(seconds)
        next(updates)

    monkeypatch.setattr(driver.time, "sleep", advance)
    driver._stop_feeding_and_drain(*args)
    assert driver._read_json(state) == {"accepted_unique": 1}
    assert next(updates, None) is None


@pytest.mark.parametrize("fault, message", [
    ("stale", "waiting for feeder stop.*old"), ("lag", "works=1.*accepted_unique=0"),
    ("feeder", "feeder failed.*broken"), ("miner", "miner exited with 7"),
    ("coordinator", "coordinator exited with 7"),
])
def test_drain_failures(drain, tmp_path, fault, message):
    args, connection = drain
    progress = {"instance_id": "current", "stopped": True}
    if fault == "stale":
        progress["instance_id"] = "old"
    elif fault == "feeder":
        progress["error"] = "broken"
    elif fault == "lag":
        connection.execute("INSERT INTO works VALUES ('last', 'accepted')")
        driver._write_json(tmp_path / "miner" / "miner-state.json", {"accepted_unique": 0})
    else:
        args[3 if fault == "coordinator" else 4].poll.return_value = 7
    driver._write_json(tmp_path / "progress.json", progress)
    with pytest.raises(driver.SoakError, match=message):
        driver._stop_feeding_and_drain(*args)
    assert driver.time.monotonic() == (5.0 if fault in ("stale", "lag") else 0.0)


@pytest.mark.parametrize("stopped", [False, True])
def test_cancel_during_drain(drain, tmp_path, monkeypatch, stopped):
    args, connection = drain
    driver._write_json(tmp_path / "progress.json", {"instance_id": "current", "stopped": stopped})
    connection.execute("INSERT INTO text_dispatch_tasks VALUES ('last')")
    tick = driver.time.sleep

    def cancel(seconds):
        tick(seconds)
        (tmp_path / "cancel-request").touch()

    monkeypatch.setattr(driver.time, "sleep", cancel)
    with pytest.raises(driver.SoakCancelled, match="cancel-request"):
        driver._stop_feeding_and_drain(*args)


@pytest.mark.parametrize("duplicate", [False, True])
def test_miner_restart_snapshot_and_cleanup(tmp_path, monkeypatch, duplicate):
    database = tmp_path / "soak.db"
    connection = sqlite3.connect(database)
    connection.execute("CREATE TABLE works(work_id TEXT)")
    replacement, handle = Mock(), Mock()
    cleanup = Mock()
    monkeypatch.setattr(driver, "_stop_child", Mock(return_value=0))
    monkeypatch.setattr(driver, "_start_miner", Mock(return_value=(replacement, handle, tmp_path)))
    monkeypatch.setattr(driver, "_cleanup_child", cleanup)

    def accept(*args):
        connection.executemany("INSERT INTO works VALUES (?)", [("first",), ("first" if duplicate else "second",)])
        connection.commit()
        return 1

    monkeypatch.setattr(driver, "_wait_for_accepts", accept)
    args = (tmp_path, {}, tmp_path, Mock(), Mock(), database, 10.0, 12.5)
    try:
        if duplicate:
            with pytest.raises(driver.SoakError, match="total=2, distinct=1"):
                driver._fault_miner(*args)
            cleanup.assert_called_once_with(replacement, handle, "miner")
        else:
            record, process, log = driver._fault_miner(*args)
            assert (process, log) == (replacement, handle)
            assert record["scheduled_elapsed"] == 10.0
            assert record["triggered_elapsed"] == 12.5
            assert record["accepted_after"] == record["distinct_work_ids_after"] == record["new_accepts"] == 2
            cleanup.assert_not_called()
    finally:
        connection.close()


def test_outage_waits_for_new_error(drain, tmp_path, monkeypatch):
    state = tmp_path / "miner" / "miner-state.json"
    assert driver._miner_network_errors(tmp_path) == 0
    driver._write_json(state, {"network_errors": 2})
    with pytest.raises(driver.SoakError, match="new network error"):
        driver._wait_for_outage(tmp_path, 2, timeout=1)
    monkeypatch.setattr(driver, "_sleep_checked", lambda *_: driver._write_json(state, {"network_errors": 3}))
    assert driver._wait_for_outage(tmp_path, 2) == 3


def test_fault_schedule_refreshes_actual_elapsed_after_blocking_fault(monkeypatch):
    now = 26.0
    monkeypatch.setattr(driver.time, "monotonic", lambda: now)
    due = driver._due_faults(
        started=0.0,
        seconds=100.0,
        fault_specs=((0.25, "first"), (0.50, "second"), (0.75, "third")),
    )
    assert next(due) == ("first", 25.0, 26.0)
    now = 57.0
    assert list(due) == [("second", 50.0, 57.0)]


def test_timing_summary_separates_run_window_from_drain_and_acceptance():
    timing = driver._timing_summary(
        started=100.0,
        stop_feeding_requested=7310.0,
        drain_finished=7340.0,
        acceptance_finished=7395.0,
    )

    assert timing == {
        "elapsed_seconds": 7295.0,
        "run_window_seconds": 7210.0,
        "drain_seconds": 30.0,
        "final_acceptance_seconds": 55.0,
    }


@pytest.mark.parametrize("status, mode", [
    ("pending_review", "pending"), ("audited", "trusted"),
    ("audited", "replayed"), ("audited", "replicated"),
])
def test_feeder_requires_verified_work(drain, tmp_path, status, mode):
    _, connection = drain
    connection.execute("ALTER TABLE works ADD COLUMN status TEXT")
    connection.execute("ALTER TABLE works ADD COLUMN audit_mode TEXT")
    coordinator = Mock()
    coordinator.node.store.read.return_value = nullcontext(connection)
    config = dict(run_dir=tmp_path, worker_account="worker", window_id=driver.WINDOW_ID,
                  steps=64, corpus="corpus", baseline="baseline")
    feeder = driver.SoakFeeder(coordinator, config, Mock())
    assert feeder._work("task") is None
    connection.execute("INSERT INTO works VALUES ('task', 'result', ?, ?)", (status, mode))
    if mode in ("pending", "trusted"):
        with pytest.raises(driver.SoakError, match=f"status={status}, audit_mode={mode}"):
            feeder._work("task")
    else:
        assert feeder._work("task")["work_id"] == "result"


@pytest.mark.parametrize("completed, expected", [
    (0, "soak-window-1"), (1, "soak-window-2"), (19, "soak-window-20"),
    (20, "soak-window"), (21, "soak-window"),
])
def test_new_account_windows(tmp_path, completed, expected):
    coordinator = Mock()
    config = dict(run_dir=tmp_path, worker_account="worker", window_id=driver.WINDOW_ID,
                  steps=64, corpus="corpus", baseline="baseline", window_cap=driver.WINDOW_CAP)
    feeder = driver.SoakFeeder(coordinator, config, Mock())
    feeder.completed = completed
    assert feeder._next_window() == expected
    seal = coordinator.node.seal_training_window
    if 0 < completed <= 20:
        assert seal.call_args.args == (0, f"soak-window-{completed}")
    else:
        seal.assert_not_called()


@pytest.mark.parametrize("introductory", [True, False])
def test_window_accounting(tmp_path, monkeypatch, introductory):
    rewards = [{"weight": 1, "amount": "9.4", "status": "confirmed"}] if introductory else [
        {"weight": 1, "amount": "2.45", "status": "confirmed"},
        {"weight": 3, "amount": "7.35", "status": "confirmed"},
    ]
    pool = [{"source": "base", "amount": "0.1"}]
    if introductory:
        pool.append({"source": "surcharge", "amount": "0.4"})
    payouts = [{"amount": "0.1", "status": "confirmed"}]
    query = Mock(side_effect=[rewards, payouts, pool] * 3 + [rewards])
    monkeypatch.setattr(driver, "_db_query", query)
    args = (tmp_path / "db", "window", Decimal(10), introductory)
    summary = driver._verify_window(*args)
    assert summary["reward_rows"] == len(rewards)
    assert summary["unissued"] == 0
    missing = pool.pop()
    with pytest.raises(driver.SoakError, match="audit pool"):
        driver._verify_window(*args)
    pool.append(missing)
    pool[0]["amount"] = "0.2"
    with pytest.raises(driver.SoakError, match="audit pool"):
        driver._verify_window(*args)
    rewards[0]["status"] = "frozen"
    with pytest.raises(driver.SoakError, match="unconfirmed reward"):
        driver._verify_window(*args)


@pytest.fixture
def launch(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("local corpus", encoding="utf-8")
    process = Mock(pid=12345)
    process.poll.return_value = None

    def finish():
        process.poll.return_value = 0
        return 0

    process.wait.side_effect = finish
    popen = Mock(return_value=process)
    monkeypatch.setattr(launcher.subprocess, "Popen", popen)
    monkeypatch.setattr(launcher, "_is_alive", Mock(return_value=True))
    monkeypatch.setattr(os, "kill", Mock(side_effect=AssertionError("unexpected signal")))
    monkeypatch.setenv("YUKI_ALLOW_CPU_TRAINING", "0")
    data = tmp_path / "data"
    args = ["--data-dir", str(data), "--corpus", str(corpus)]
    return args, data, popen


def test_one_hour_foreground(launch):
    args, data, popen = launch
    assert launcher.main([*args, "--duration-hours", "1"]) == 0
    command = popen.call_args.args[0]
    assert "--smoke" in command
    assert command[command.index("--seconds") + 1] == "3600"
    assert Path(command[command.index("--run-dir") + 1]).is_relative_to(data)
    assert command[command.index("--corpus") + 1] == args[-1]
    assert "--baseline" not in command
    assert popen.call_args.kwargs["env"]["YUKI_ALLOW_CPU_TRAINING"] == "1"
    assert os.environ["YUKI_ALLOW_CPU_TRAINING"] == "0"
    popen.return_value.wait.assert_called_once()
    assert not (data / "soak.pid").exists()


def test_optional_baseline_and_local_env(tmp_path, monkeypatch):
    monkeypatch.delenv("YUKI_ALLOW_CPU_TRAINING", raising=False)
    env = driver._env()
    assert env["YUKI_ALLOW_CPU_TRAINING"] == "1"
    assert "YUKI_ALLOW_CPU_TRAINING" not in os.environ
    train = Mock(return_value={"metrics": {"validation": {"loss": 2.5}}})
    checkpoint = Mock(step=1)
    checkpoint.config.precision = "float64"
    monkeypatch.setattr(driver.text_lm, "load_corpus", Mock())
    monkeypatch.setattr(driver.text_lm, "train", train)
    monkeypatch.setattr(driver.text_lm, "load_checkpoint", Mock(return_value=checkpoint))
    result = driver._prepare_baseline(tmp_path, tmp_path / "corpus.txt", None, None, env)
    assert result[1:] == (1, 2.5, "trained_one_step", "float64")
    assert train.call_args.kwargs["steps"] == 1
    driver._terminal_event(tmp_path, {})
    assert (tmp_path / "progress.jsonl").is_file()


@pytest.mark.parametrize("cached, loss", [
    ("same_path", 2.25), ("loss_only", 2.25), ("malformed", 2.25), ("absent", 2.25),
    ("same_path", float("nan")), ("same_path", float("inf")), ("same_path", True),
    ("same_path", -1.0),
])
def test_external_baseline_rechecks_current_checkpoint(tmp_path, monkeypatch, cached, loss):
    baseline = tmp_path / "source.pt"
    baseline.write_bytes(b"replacement checkpoint")
    corpus = Mock(sha256="a" * 64)
    checkpoint = Mock(step=7, corpus={"sha256": corpus.sha256})
    checkpoint.config.precision = "float64"
    config = {"precision": "float64"}
    evaluation = tmp_path / "saved.json"
    if cached == "same_path":
        driver._write_json(evaluation, {
            "checkpoint": str(baseline), "config": config, "corpus": checkpoint.corpus,
            "splits": {"val": {"loss": 99.0}}, "environment": {"device": "cpu"},
        })
    elif cached == "loss_only":
        driver._write_json(evaluation, {"val_loss": 99.0})
    elif cached == "malformed":
        evaluation.write_text("{", encoding="utf-8")
    else:
        evaluation = None
    driver._write_json(tmp_path / "baseline.report.json", {"metrics": {"validation": {"loss": 98.0}}})
    fresh = {"splits": {"val": {"loss": loss}}}
    evaluate = Mock(return_value=fresh)
    monkeypatch.setattr(driver.text_lm, "load_corpus", Mock(return_value=corpus))
    monkeypatch.setattr(driver.text_lm, "load_checkpoint", Mock(return_value=checkpoint))
    monkeypatch.setattr(driver.text_lm, "evaluate_checkpoint", evaluate)
    monkeypatch.setattr(driver.text_lm, "train", Mock(side_effect=AssertionError("unexpected training")))
    args = (tmp_path, tmp_path / "corpus", baseline, evaluation, {})
    if loss != 2.25:
        with pytest.raises(driver.SoakError, match="baseline validation loss"):
            driver._prepare_baseline(*args)
        evaluate.assert_called_once()
        return
    result = driver._prepare_baseline(*args)
    copied = tmp_path / "baseline.pt"
    assert result == (copied, 7, 2.25, "cache", "float64")
    assert copied.read_bytes() == baseline.read_bytes()
    driver.text_lm.load_checkpoint.assert_called_once_with(copied, expected_corpus_sha256=corpus.sha256)
    evaluate.assert_called_once_with(corpus, copied, splits=("val",), device="cpu")
    assert driver._read_json(tmp_path / "baseline.evaluation.json") == fresh


@pytest.mark.parametrize("options", [["--seconds", "nan"], ["--seconds", "inf"],
                                     ["--stall-seconds", "nan"], ["--baseline", "missing.pt"]])
def test_driver_preflight(launch, options):
    args, data, popen = launch
    with pytest.raises(SystemExit) as error:
        driver.main(["--run-dir", str(data), "--corpus", args[-1], *options])
    assert error.value.code == 2
    assert not data.exists()
    popen.assert_not_called()


def test_two_hours_waits_for_first_accept(launch, tmp_path, monkeypatch):
    args, data, popen = launch
    run = tmp_path / "custom run"
    baseline = tmp_path / "baseline.pt"
    baseline.write_bytes(b"checkpoint")
    evaluation = tmp_path / "evaluation.json"
    evaluation.write_text('{"val_loss": 3.1}', encoding="utf-8")
    progress = run / "progress.json"
    updates = iter(['{"accepted_works": 0}', '{"accepted_works": 1}'])

    def tick(seconds):
        assert seconds > 0
        progress.write_text(next(updates), encoding="utf-8")

    monkeypatch.setattr(launcher.time, "sleep", tick)
    extra = ["--run-dir", str(run), "--baseline", str(baseline), "--baseline-eval", str(evaluation)]
    assert launcher.main([*args, "--duration-hours", "2", *extra]) == 0
    command = popen.call_args.args[0]
    assert "--smoke" not in command
    assert command[command.index("--seconds") + 1] == "7200"
    for option, value in zip(extra[::2], extra[1::2]):
        assert command[command.index(option) + 1] == value
    assert launcher._phase(run) == "ready"
    assert launcher._read_pid(data) == 12345
    assert launcher._run_path(data, 12345) == run
    assert popen.call_args.kwargs["env"]["YUKI_ALLOW_CPU_TRAINING"] == "1"
    assert os.environ["YUKI_ALLOW_CPU_TRAINING"] == "0"
    assert launcher.main([*args, "--smoke"]) == 1
    (data / "soak.pid").write_text("bad", encoding="ascii")
    assert launcher.main([*args, "--smoke"]) == 1
    popen.assert_called_once()


@pytest.mark.parametrize("hours", ["0", "-1", "nan", "inf", "1e-9", "1e308", "8761"])
def test_invalid_duration(launch, hours):
    args, data, popen = launch
    assert launcher.main([*args, "--duration-hours", hours]) == 2
    assert not data.exists()
    popen.assert_not_called()


def test_invalid_inputs(launch, tmp_path):
    args, data, popen = launch
    missing = str(tmp_path / "missing")
    assert launcher.main(args[:2]) == 2
    for options in (["--corpus", missing], ["--baseline", missing], ["--baseline-eval", args[-1]],
                    ["--baseline", args[-1], "--baseline-eval", missing], ["--run-dir", str(tmp_path)],
                    ["--startup-timeout", "nan"], ["--startup-timeout", "0"]):
        assert launcher.main([*args, *options]) == 2
    assert not data.exists()
    popen.assert_not_called()


def test_smoke_runs_are_fresh(launch):
    args, data, popen = launch
    for _ in range(2):
        assert launcher.main([*args, "--smoke"]) == 0
    commands = [call.args[0] for call in popen.call_args_list]
    assert all(command[command.index("--seconds") + 1] == "600" for command in commands)
    assert len(list(data.glob("run-*"))) == 2


@pytest.mark.parametrize("value", ["0", "-1", "12345678912345", "invalid", "1_2"])
def test_bad_pid_ignored(launch, value):
    args, data, popen = launch
    data.mkdir()
    launcher._pid_file(data).write_text(value, encoding="ascii")
    assert launcher._read_pid(data) is None
    assert launcher.main([*args, "--smoke"]) == 0
    launcher._is_alive.assert_not_called()
    popen.assert_called_once()


def test_windows_liveness_without_signals(monkeypatch):
    api = Mock(SYNCHRONIZE=1, WAIT_TIMEOUT=258)
    api.OpenProcess.return_value = 42
    api.WaitForSingleObject.side_effect = [258, 0]
    monkeypatch.setitem(sys.modules, "_winapi", api)
    monkeypatch.setattr(launcher, "WINDOWS", True)
    monkeypatch.setattr(os, "kill", Mock(side_effect=AssertionError("unexpected signal")))
    for pid in (0, -1, 2**50, True):
        assert not launcher._is_alive(pid)
    api.OpenProcess.assert_not_called()
    assert launcher._is_alive(123)
    assert not launcher._is_alive(123)
    api.WaitForSingleObject.assert_called_with(42, 0)
    assert api.CloseHandle.call_count == 2
    error = OSError("no such process")
    error.winerror = 87
    api.OpenProcess.side_effect = error
    assert not launcher._is_alive(123)
    api.OpenProcess.side_effect = PermissionError("access denied")
    assert launcher._is_alive(123)


def test_launch_failure_and_stale_pid(launch):
    args, data, popen = launch
    data.mkdir()
    launcher._pid_file(data).write_text("1234", encoding="ascii")
    launcher._is_alive.return_value = False
    popen.side_effect = OSError("launch failed")
    assert launcher.main(args) != 0
    assert not launcher._pid_file(data).exists()
    assert not (data / "soak.run.json").exists()


@pytest.mark.parametrize("code", [0, 1])
def test_early_exit_not_ready(launch, code):
    args, data, popen = launch
    popen.return_value.poll.return_value = code
    assert launcher.main(args) == 1
    assert not launcher._pid_file(data).exists()
    assert not (data / "soak.run.json").exists()


def test_startup_timeout_retains_state(launch, monkeypatch, capsys):
    args, data, popen = launch
    monkeypatch.setattr(launcher.time, "monotonic", Mock(side_effect=[0, 2]))
    assert launcher.main([*args, "--startup-timeout", "1"]) == 3
    assert "still starting" in capsys.readouterr().err
    run = launcher._run_path(data, popen.return_value.pid)
    assert launcher._phase(run) == "starting"
    assert launcher._read_pid(data) == popen.return_value.pid
    assert launcher._run_path(data, 4444) is None
    launcher._request_cancel(run)
    with pytest.raises(driver.SoakCancelled):
        driver._check_cancel(run)
    popen.return_value.terminate.assert_not_called()
    popen.return_value.kill.assert_not_called()


def test_failure_precedes_readiness(tmp_path):
    progress = tmp_path / "progress.json"
    for value in ("{", "[]", '{"accepted_works":true}', '{"accepted_works":0}'):
        progress.write_text(value, encoding="utf-8")
        assert launcher._phase(tmp_path) == "starting"
    (tmp_path / "status.json").write_text('{"accepted_works":1}', encoding="utf-8")
    assert launcher._phase(tmp_path) == "ready"
    progress.write_text('{"accepted_works":1,"error":"failed"}', encoding="utf-8")
    assert launcher._phase(tmp_path) == "failed"
    progress.unlink()
    (tmp_path / "failure.json").touch()
    assert launcher._phase(tmp_path) == "failed"