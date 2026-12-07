"""End-to-end tests for the local node launcher.

Every test starts real ``python -m yuki.node_cli`` subprocesses.  No node is
created in-process, so the test exercises the same CLI/lock/backup/serve path an
operator uses.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
CLI = [sys.executable, "-m", "yuki.node_cli"]
PASSWORD_ENV = "YUKI_TEST_NODE_PASSPHRASE"
PASSWORD = "correct horse battery staple"


def _env(password: str = PASSWORD) -> dict[str, str]:
    env = os.environ.copy()
    src = str(ROOT / "src")
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = src + (os.pathsep + existing if existing else "")
    env[PASSWORD_ENV] = password
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _run(data_dir, *args, password=PASSWORD, check=True, timeout=180):
    proc = subprocess.run(
        [*CLI, "--data-dir", str(data_dir), *args],
        env=_env(password),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if check and proc.returncode != 0:
        raise AssertionError(
            f"node_cli {' '.join(args)} failed ({proc.returncode})\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc


def _init(data_dir):
    return _run(
        data_dir,
        "init",
        "--network",
        "yuki-testnet",
        "--wallet-account",
        "native-producer",
        "--password-env",
        PASSWORD_ENV,
    )


def _status(data_dir, *, env=None):
    proc = subprocess.run(
        [*CLI, "--data-dir", str(data_dir), "status"],
        env=_env() if env is None else env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"status failed ({proc.returncode})\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return json.loads(proc.stdout)


def _start(data_dir, log_path, *serve_args):
    log = log_path.open("w", encoding="utf-8")
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    proc = subprocess.Popen(
        [
            *CLI,
            "--data-dir",
            str(data_dir),
            "serve",
            *serve_args,
            "--password-env",
            PASSWORD_ENV,
        ],
        env=_env(),
        stdout=log,
        stderr=subprocess.STDOUT,
        **kwargs,
    )
    return proc, log


def _wait_running(data_dir, proc, log_path):
    deadline = time.time() + 90
    while time.time() < deadline:
        if proc.poll() is not None:
            raise AssertionError(
                f"serve exited early ({proc.returncode})\n"
                f"{log_path.read_text(encoding='utf-8', errors='replace')}"
            )
        try:
            payload = _status(data_dir)
        except AssertionError:
            time.sleep(0.25)
            continue
        if payload.get("running") and payload.get("source") == "http":
            runtime = payload["runtime"]
            base = f"http://{runtime['host']}:{runtime['port']}"
            with urlopen(base + "/health", timeout=5) as response:
                health = json.load(response)
            with urlopen(base + "/head", timeout=5) as response:
                head = json.load(response)
            return payload, health, head, base
        time.sleep(0.25)
    raise AssertionError(
        "node did not become healthy\n"
        f"{log_path.read_text(encoding='utf-8', errors='replace')}"
    )


def _stop(proc):
    if proc.poll() is not None:
        return proc.returncode
    if os.name == "nt":
        proc.send_signal(signal.CTRL_BREAK_EVENT)
    else:
        proc.send_signal(signal.SIGTERM)
    try:
        return proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)
        raise AssertionError("serve did not stop after the stop signal")


def test_init_serve_restart_same_producer_and_local_management(tmp_path):
    data_dir = tmp_path / "node"
    init = _init(data_dir)
    summary = json.loads(init.stdout)
    assert summary["created"] is True
    assert summary["network"] == "yuki-testnet"
    assert PASSWORD not in init.stdout + init.stderr

    config_path = data_dir / "node-config.json"
    backup_path = data_dir / "producer.yukibak"
    database_path = data_dir / "testnet.db"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["network"] == "yuki-testnet"
    assert config["wallet_account"] == "native-producer"
    assert config["window_cap"] == "auto"
    assert config["auto_block_interval"] == 0
    assert config["rpc"]["host"] == "127.0.0.1"
    assert Path(config["database"]).is_absolute()
    assert Path(config["backup"]).is_absolute()
    assert config["producer_public"] == summary["producer_public"]
    assert backup_path.read_bytes().startswith(b"YUKIBAK1")
    assert database_path.is_file()
    config_text = config_path.read_text(encoding="utf-8")
    assert PASSWORD not in config_text
    assert "master_seed" not in config_text

    # status is read-only and works without any password/TTY.
    bare_env = _env()
    bare_env.pop(PASSWORD_ENV, None)
    before = _status(data_dir, env=bare_env)
    assert before["running"] is False
    assert before["source"] == "database"
    assert before["node"]["producer"] == config["producer_public"]
    assert before["node"]["height"] == 0
    assert before["node"]["clock_mode"] == "manual-test-clock"
    assert before["node"]["manual_clock"] is True

    proc, log = _start(data_dir, tmp_path / "serve-1.log")
    try:
        _payload, health, head, base = _wait_running(
            data_dir, proc, tmp_path / "serve-1.log"
        )
        assert health["producer"] == config["producer_public"]
        assert health["height"] == 0
        assert head["height"] == 0
        first_head = head["hash"]
        assert f":{_payload['runtime']['port']}" in base

        # serve holds the OS lock: a management command must refuse to run.
        blocked = _run(
            data_dir,
            "produce-block",
            "--password-env",
            PASSWORD_ENV,
            check=False,
        )
        assert blocked.returncode != 0
        assert "lock" in (blocked.stderr + blocked.stdout).lower()
        assert _status(data_dir)["node"]["height"] == 0

        assert _stop(proc) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        log.close()
    assert not (data_dir / "node-runtime.json").exists()

    # Restart must recover the same producer from the same encrypted backup.
    proc, log = _start(data_dir, tmp_path / "serve-2.log")
    try:
        _payload, health, head, _base = _wait_running(
            data_dir, proc, tmp_path / "serve-2.log"
        )
        assert health["producer"] == config["producer_public"]
        assert health["height"] == 0
        assert head["hash"] == first_head
        assert _stop(proc) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        log.close()

    # Management commands append work while serve is stopped.
    produced = json.loads(
        _run(data_dir, "produce-block", "--password-env", PASSWORD_ENV).stdout
    )
    assert produced["height"] == 1
    produced_hash = produced["hash"]

    clock = json.loads(
        _run(
            data_dir,
            "advance-test-clock",
            "--day",
            "8",
            "--password-env",
            PASSWORD_ENV,
        ).stdout
    )
    assert clock["manual"] is True
    assert clock["clock_mode"] == "manual-test-clock"
    assert clock["day"] == 8
    resolved = json.loads(
        _run(
            data_dir,
            "resolve-disputes",
            "--day",
            "1",
            "--password-env",
            PASSWORD_ENV,
        ).stdout
    )
    assert resolved["resolved"] is True

    # seal-window exists and fails cleanly when the window has no weight state.
    seal = _run(
        data_dir,
        "seal-window",
        "--day",
        "0",
        "--window-id",
        "window-0",
        "--window-cap",
        "1",
        "--password-env",
        PASSWORD_ENV,
        check=False,
    )
    assert seal.returncode != 0

    after = _status(data_dir, env=bare_env)
    assert after["running"] is False
    assert after["node"]["producer"] == config["producer_public"]
    assert after["node"]["height"] == 1
    assert after["node"]["day"] == 8
    assert after["node"]["clock_mode"] == "manual-test-clock"
    assert after["node"]["head"]["hash"] == produced_hash

    # A third start sees the produced block and the manual test day.
    proc, log = _start(data_dir, tmp_path / "serve-3.log")
    try:
        _payload, health, head, _base = _wait_running(
            data_dir, proc, tmp_path / "serve-3.log"
        )
        assert health["producer"] == config["producer_public"]
        assert health["height"] == 1
        assert health["day"] == 8
        assert head["hash"] == produced_hash
        assert _stop(proc) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        log.close()


def test_text_dispatch_health_registration_and_restart_persistence(tmp_path):
    # Import the text stack only in this test: the native launcher must not need
    # torch merely to start a node.
    import pytest
    from urllib.request import Request

    pytest.importorskip("torch")
    from yuki import SIGNATURE_SUITE, canonical, text_lm, text_work
    from yuki.accounts import registration_message
    from yuki.crypto.backup import decrypt_backup, read_backup
    from yuki.crypto.wallet import Wallet
    from yuki.native_node import NativeNode
    from yuki.text_dispatch import READ_CONTEXT, read_message

    data_dir = tmp_path / "node"
    _init(data_dir)
    config = json.loads(
        (data_dir / "node-config.json").read_text(encoding="utf-8")
    )
    producer_wallet = Wallet(
        decrypt_backup(
            read_backup(data_dir / "producer.yukibak"), PASSWORD
        ),
        account=config["wallet_account"],
        network=config["network"],
    )
    worker = Wallet.generate(account="text-worker", network="yuki-testnet")

    # Fixture setup only: register the test worker account on the same database.
    # The task registration below still goes through the real CLI subprocess.
    node = NativeNode(
        data_dir / "testnet.db",
        network=config["network"],
        producer_key=producer_wallet.key_pair(1),
    )
    try:
        key = worker.key_pair(1)
        message = registration_message(
            key.public_key,
            network=node.network,
            suite=SIGNATURE_SUITE,
            activation_height=node.status()["height"],
        )
        node.register(
            key.public_key, key.sign(message, ctx=canonical.MLDSA_CTX_POP)
        )
    finally:
        node.store.close()

    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "Alice followed the rabbit into the long tunnel. " * 12,
        encoding="utf-8",
    )
    training = text_lm.TrainingConfig(
        context=8,
        n_layer=1,
        n_head=1,
        d_model=8,
        d_ff=16,
        batch=2,
        eval_batch=2,
        seed=13,
        precision="float64",
    )
    data = text_lm.load_corpus(corpus)
    baseline = tmp_path / "baseline.pt"
    text_lm.train(
        data,
        training,
        steps=1,
        checkpoint_path=baseline,
        device="cpu",
    )
    assignment = text_work.TextWorkAssignment(
        task_id="node-cli-text-1",
        account=worker.address(),
        config=training,
        corpus_sha256=data.sha256,
        baseline_file_sha256=text_lm.checkpoint_sha256(baseline),
        baseline_weights_digest=text_lm.load_checkpoint(baseline).payload[
            "weights_digest"
        ],
        start_step=1,
        end_step=2,
    )
    assignment_path = tmp_path / "assignment.json"
    assignment_path.write_text(
        json.dumps(assignment.to_dict(), indent=2), encoding="utf-8"
    )

    registered = json.loads(
        _run(
            data_dir,
            "register-text-task",
            "--assignment",
            str(assignment_path),
            "--baseline",
            str(baseline),
            "--corpus",
            str(corpus),
            "--day",
            "0",
            "--window-id",
            "window-0",
            "--password-env",
            PASSWORD_ENV,
        ).stdout
    )
    assert registered["assignment_digest"] == assignment.digest
    assert registered["settlement_day"] == 0
    assert registered["window_id"] == "window-0"
    stored = data_dir / "text-dispatch" / "objects" / assignment.corpus_sha256
    assert stored.read_bytes() == corpus.read_bytes()

    def signed(base, path):
        stamp = int(time.time())
        signature = worker.key_pair(1).sign(
            read_message(path, assignment.digest, stamp), ctx=READ_CONTEXT
        )
        return Request(
            base + path,
            headers={
                "X-Yuki-Assignment": assignment.digest,
                "X-Yuki-Time": str(stamp),
                "X-Yuki-Signature": signature.to_bytes().hex(),
            },
        )

    for attempt in ("first", "restart"):
        log_path = tmp_path / f"text-serve-{attempt}.log"
        proc, log = _start(data_dir, log_path, "--text-dispatch")
        try:
            runtime, health, _head, base = _wait_running(
                data_dir, proc, log_path
            )
            assert runtime["runtime"]["text_dispatch"] is True
            assert health["height"] == 0
            task_path = f"/text-task/{assignment.digest}"
            with urlopen(signed(base, task_path), timeout=30) as response:
                task = json.load(response)
            assert task["assignment_digest"] == assignment.digest
            assert task["assignment"]["task_id"] == "node-cli-text-1"
            assert task["baseline_sha256"] == assignment.baseline_file_sha256
            with urlopen(
                signed(base, f"/text-input/{assignment.corpus_sha256}"),
                timeout=30,
            ) as response:
                assert response.read() == corpus.read_bytes()
            assert _stop(proc) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
            log.close()


def test_bad_password_network_and_config_conflict_leave_state_unchanged(tmp_path):
    data_dir = tmp_path / "node"

    bad_network = _run(
        data_dir,
        "init",
        "--network",
        "yuki-mainnet",
        "--password-env",
        PASSWORD_ENV,
        check=False,
    )
    assert bad_network.returncode != 0
    assert not (data_dir / "node-config.json").exists()
    assert not (data_dir / "testnet.db").exists()

    _init(data_dir)
    config_path = data_dir / "node-config.json"
    database_path = data_dir / "testnet.db"
    config_before = config_path.read_bytes()
    database_before = database_path.read_bytes()

    wrong = _run(
        data_dir,
        "produce-block",
        "--password-env",
        PASSWORD_ENV,
        password="definitely-not-the-password",
        check=False,
    )
    assert wrong.returncode != 0
    assert "password" in (wrong.stderr + wrong.stdout).lower()
    assert database_path.read_bytes() == database_before
    assert config_path.read_bytes() == config_before

    overwrite = _run(
        data_dir,
        "init",
        "--network",
        "yuki-testnet",
        "--password-env",
        PASSWORD_ENV,
        check=False,
    )
    assert overwrite.returncode != 0
    assert "overwrite" in (overwrite.stderr + overwrite.stdout).lower()
    assert config_path.read_bytes() == config_before
    assert database_path.read_bytes() == database_before

    # serve also refuses a wrong password before touching the database.
    serve = subprocess.run(
        [
            *CLI,
            "--data-dir",
            str(data_dir),
            "serve",
            "--password-env",
            PASSWORD_ENV,
        ],
        env=_env("definitely-not-the-password"),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert serve.returncode != 0
    assert "password" in (serve.stderr + serve.stdout).lower()
    assert not (data_dir / "node-runtime.json").exists()
    assert database_path.read_bytes() == database_before

    # A network mismatch between the config and the existing database fails.
    config = json.loads(config_before)
    config["network"] = "yuki-devnet"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    conflict = _run(data_dir, "status", check=False)
    assert conflict.returncode != 0
    assert "network" in (conflict.stderr + conflict.stdout).lower()
    assert database_path.read_bytes() == database_before


def test_lan_serve_requires_token_file_and_status_uses_it(tmp_path):
    import pytest
    from urllib.error import HTTPError
    from urllib.request import Request

    pytest.importorskip("torch")  # --allow-lan implies --text-dispatch
    data_dir = tmp_path / "node"
    _init(data_dir)
    token = "lan-" + "0123456789abcdef" * 2
    token_file = tmp_path / "lan.token"
    token_file.write_text(token + "\n", encoding="ascii")

    refusals = [
        ("--allow-lan", "--text-dispatch", "--host", "192.168.1.154"),
        ("--lan-token-file", str(token_file), "--text-dispatch"),
        ("--allow-lan", "--text-dispatch", "--host", "0.0.0.0", "--lan-token-file", str(token_file)),
    ]
    for extra in refusals:
        proc = _run(data_dir, "serve", *extra, "--password-env", PASSWORD_ENV, check=False, timeout=60)
        assert proc.returncode != 0, extra
        assert not (data_dir / "node-runtime.json").exists()
    short = tmp_path / "short.token"
    short.write_text("too-short", encoding="ascii")
    proc = _run(data_dir, "serve", "--allow-lan", "--text-dispatch", "--host", "127.0.0.1",
                "--lan-token-file", str(short), "--password-env", PASSWORD_ENV, check=False, timeout=60)
    assert proc.returncode != 0
    assert "too-short" not in proc.stdout + proc.stderr

    # Loopback stands in for the LAN address: same code path, same token gate.
    log_path = tmp_path / "lan-serve.log"
    proc, log = _start(data_dir, log_path, "--allow-lan", "--text-dispatch", "--host", "127.0.0.1",
                       "--lan-token-file", str(token_file))
    try:
        deadline = time.time() + 90
        payload = None
        while time.time() < deadline:
            assert proc.poll() is None, log_path.read_text(encoding="utf-8", errors="replace")
            payload = _status(data_dir)
            if payload.get("running") and payload.get("source") == "http":
                break
            time.sleep(0.25)
        assert payload and payload["running"], payload
        runtime = json.loads((data_dir / "node-runtime.json").read_text(encoding="utf-8"))
        assert runtime["allow_lan"] is True and token not in json.dumps(runtime)
        base = f"http://{runtime['host']}:{runtime['port']}"
        with pytest.raises(HTTPError) as denied:
            urlopen(base + "/health", timeout=5)
        assert denied.value.code == 401
        with urlopen(Request(base + "/health", headers={"X-Yuki-Lan-Token": token}), timeout=5) as response:
            assert response.status == 200
    finally:
        assert _stop(proc) == 0
        log.close()
    output = log_path.read_text(encoding="utf-8", errors="replace")
    assert "plaintext HTTP" in output and token not in output
