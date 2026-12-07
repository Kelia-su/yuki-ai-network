"""Real worker subprocess -> HTTP -> independent replay -> durable settlement."""
import base64
import concurrent.futures
from dataclasses import replace
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

torch = pytest.importorskip("torch")
from yuki import SIGNATURE_SUITE, canonical, text_lm, text_work
from yuki.accounts import registration_message, RotationEnvelope, rotation_possession_message
from yuki.crypto.backup import encrypt_backup, Argon2Params
from yuki.crypto.wallet import Wallet
from yuki.crypto.hybrid import HybridKeyPair
from yuki.native_node import NativeNode
from yuki.text_dispatch import TextCoordinator, make_server, DispatchConflict, read_message, READ_CONTEXT
from yuki.text_dispatch import validate_endpoint, mining_message, MINING_CONTEXT


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("dispatch-inputs")
    corpus = root / "corpus.txt"
    corpus.write_text("Alice followed the rabbit into the long tunnel. " * 12, encoding="utf-8")
    cfg = text_lm.TrainingConfig(context=8, n_layer=1, n_head=1, d_model=8, d_ff=16,
                                  batch=2, eval_batch=2, seed=13, precision="float64")
    data = text_lm.load_corpus(corpus)
    baseline = root / "baseline.pt"
    text_lm.train(data, cfg, steps=1, checkpoint_path=baseline, device="cpu")
    wallet = Wallet.generate(account="dispatch-worker", network="yuki-testnet")
    treasury = Wallet.generate(account="treasury", network="yuki-testnet")
    assignment = text_work.TextWorkAssignment(task_id="text-process-1", account=wallet.address(), config=cfg,
        corpus_sha256=data.sha256, baseline_file_sha256=text_lm.checkpoint_sha256(baseline),
        baseline_weights_digest=text_lm.load_checkpoint(baseline).payload["weights_digest"], start_step=1, end_step=2)
    produced = text_work.run_worker_segment(assignment, baseline_path=baseline, corpus_path=corpus, work_dir=root / "template")
    evidence = Path(produced.evidence_path).read_bytes()
    signed = text_work.build_signed_share(assignment, evidence_digest=hashlib.sha256(evidence).hexdigest(), key_pair=wallet.key_pair())
    payload = {"assignment_digest": assignment.digest, "evidence": base64.b64encode(evidence).decode(),
               "checkpoint": base64.b64encode(Path(produced.checkpoint_path).read_bytes()).decode(),
               "signature": signed.signature.to_bytes().hex()}
    return SimpleNamespace(root=root, baseline=baseline, corpus=corpus, wallet=wallet, treasury=treasury,
                           assignment=assignment, produced=produced, payload=payload)


def register(node, wallet):
    key = wallet.key_pair()
    message = registration_message(key.public_key, network=node.network, suite=SIGNATURE_SUITE,
                                   activation_height=node.status()["height"])
    assert node.register(key.public_key, key.sign(message, ctx=canonical.MLDSA_CTX_POP)) == wallet.address()


def setup(root, fixture, producer=None, fresh=True):
    producer = producer or HybridKeyPair.generate()
    node = NativeNode(root / "node.db", network="yuki-testnet", producer_key=producer,
                      treasury_account=fixture.treasury.address())
    if fresh:
        register(node, fixture.wallet)
        register(node, fixture.treasury)
    coordinator = TextCoordinator(node, root / "coordinator")
    coordinator.register_task(fixture.assignment, baseline_path=fixture.baseline,
        corpus_path=fixture.corpus, settlement_day=0, window_id="window-0") if fresh else None
    server = make_server(coordinator)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return SimpleNamespace(node=node, producer=producer, coordinator=coordinator, server=server, thread=thread,
                           url="http://127.0.0.1:" + str(server.server_port))


def stop(context):
    context.server.shutdown()
    context.server.server_close()
    context.thread.join(10)
    context.node.store.close()


def post(url, payload):
    with urlopen(Request(url + "/text-result", data=json.dumps(payload).encode(),
                 headers={"Content-Type": "application/json"}), timeout=60) as response:
        return json.load(response)


def test_subprocess_worker_restart_retry_and_settlement(tmp_path, fixture):
    context = setup(tmp_path, fixture)
    backup = tmp_path / "worker.backup"
    # This is a newly generated test-only wallet, not an existing user secret.
    backup.write_bytes(encrypt_backup(fixture.wallet.export_master_seed(), "fixture-password",
        account=fixture.wallet.account, network=fixture.wallet.network, params=Argon2Params.test_profile()))
    environment = os.environ.copy()
    environment["YUKI_TEST_WORKER_PASSWORD"] = "fixture-password"
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    environment["OMP_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    output = tmp_path / "worker-out"

    def worker(url):
        run = subprocess.run([sys.executable, "-B", "-m", "yuki.text_dispatch", "--url", url,
            "--assignment", fixture.assignment.digest, "--wallet", str(backup), "--out", str(output),
            "--password-env", "YUKI_TEST_WORKER_PASSWORD"], env=environment,
            capture_output=True, text=True, encoding="utf-8", timeout=120)
        assert run.returncode == 0, run.stdout + run.stderr
        return json.loads(run.stdout)
    try:
        first = worker(context.url)
        assert first["status"] == "audited_pass" and Decimal(first["weight"]) == 16
        assert context.node.status()["works"] == 1
        assert worker(context.url) == first
        producer = context.producer
    finally:
        stop(context)
    context = setup(tmp_path, fixture, producer=producer, fresh=False)
    try:
        assert worker(context.url) == first
        context.node.advance_test_clock(8)
        context.node.resolve_disputes(0)
        context.node.seal_training_window(0, "window-0", window_cap=Decimal("10"))
        for _ in range(4):
            context.node.produce_block()
        assert context.node.account(fixture.wallet.address()).balance == Decimal("9.9")
        assert context.node.account(fixture.treasury.address()).balance == Decimal("0.1")
        assert worker(context.url) == first  # retry after sealing must still return receipt
        assert context.node.status()["works"] == 1
        assert context.node.reconcile()["total_supply"] == "10.000000000000"
    finally:
        stop(context)


def test_forged_optimizer_rejected_then_honest_result_succeeds(tmp_path, fixture):
    context = setup(tmp_path, fixture)
    try:
        checkpoint = torch.load(fixture.produced.checkpoint_path, weights_only=True)
        slot = next(iter(checkpoint["optimizer_state"]["state"].values()))
        slot["exp_avg"].view(-1)[0] += 0.1
        forged_path = tmp_path / "forged.pt"
        torch.save(checkpoint, forged_path)
        header, delta = text_work.parse_evidence(base64.b64decode(fixture.payload["evidence"]))
        forged_evidence = text_work.encode_evidence(fixture.assignment, delta=delta,
            result_checkpoint_sha256=text_lm.checkpoint_sha256(forged_path), losses=[float(x) for x in header["losses"]])
        signed = text_work.build_signed_share(fixture.assignment, evidence_digest=hashlib.sha256(forged_evidence).hexdigest(),
                                              key_pair=fixture.wallet.key_pair())
        forged = {**fixture.payload, "evidence": base64.b64encode(forged_evidence).decode(),
                  "checkpoint": base64.b64encode(forged_path.read_bytes()).decode(), "signature": signed.signature.to_bytes().hex()}
        with pytest.raises(HTTPError) as failed:
            post(context.url, forged)
        assert failed.value.code == 400
        assert context.node.status()["works"] == 0
        assert not list((context.coordinator.runtime / "submissions").iterdir())
        with pytest.raises(HTTPError):
            post(context.url, {**fixture.payload, "passed": True, "rtol": 1})
        assert post(context.url, fixture.payload)["status"] == "audited_pass"
        assert context.node.status()["works"] == 1
        assert not list((context.coordinator.runtime / "submissions").iterdir())
        assert len(list((context.coordinator.runtime / "accepted").iterdir())) == 2
    finally:
        stop(context)


def test_assignment_identity_and_signed_input_authorization(tmp_path, fixture):
    context = setup(tmp_path, fixture)
    try:
        other = Wallet.generate(account="other", network="yuki-testnet")
        register(context.node, other)
        with pytest.raises(DispatchConflict):
            context.coordinator.register_task(replace(fixture.assignment, task_id="renamed", account=other.address()),
                baseline_path=fixture.baseline, corpus_path=fixture.corpus, settlement_day=0, window_id="window-0")
        with pytest.raises(DispatchConflict, match="overlapping"):
            context.coordinator.register_task(replace(fixture.assignment, task_id="longer", end_step=3),
                baseline_path=fixture.baseline, corpus_path=fixture.corpus, settlement_day=0, window_id="window-0")
        path = "/text-task/" + fixture.assignment.digest
        stamp = int(time.time())
        headers = {"X-Yuki-Assignment": fixture.assignment.digest, "X-Yuki-Time": str(stamp),
                   "X-Yuki-Signature": other.key_pair().sign(read_message(path, fixture.assignment.digest, stamp), ctx=READ_CONTEXT).to_bytes().hex()}
        with pytest.raises(HTTPError):
            urlopen(Request(context.url + path, headers=headers), timeout=10)
        with pytest.raises(HTTPError):
            urlopen(context.url + "/text-input/" + fixture.assignment.corpus_sha256, timeout=10)
        with pytest.raises(ValueError):
            make_server(context.coordinator, host="0.0.0.0")
    finally:
        stop(context)


def test_concurrent_duplicate_submission_has_one_durable_work(tmp_path, fixture):
    context = setup(tmp_path, fixture)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(lambda _: post(context.url, fixture.payload), range(2)))
        assert results[0] == results[1]
        assert context.node.status()["works"] == 1
        assert context.node.status()["rewards"] == 0  # work does not directly mint a reward
    finally:
        stop(context)


def test_wallet_and_task_commands_use_public_identity_and_encrypted_backup(tmp_path, fixture):
    context = setup(tmp_path, fixture)
    env = os.environ.copy()
    env["YUKI_DISPATCH_TEST_PASSWORD"] = "test-only-password"
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    wallet_path = tmp_path / "new-worker.yukibak"

    def run(*args):
        return subprocess.run([sys.executable, "-B", "-m", "yuki.text_dispatch", *args],
            env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
    try:
        first = run("init-wallet", "--wallet", str(wallet_path), "--account", "new-worker",
                    "--password-env", "YUKI_DISPATCH_TEST_PASSWORD")
        assert first.returncode == 0, first.stdout + first.stderr
        identity = json.loads(first.stdout)
        previous = wallet_path.read_bytes()
        assert previous.startswith(b"YUKIBAK1")
        assert "test-only-password" not in first.stdout
        duplicate = run("init-wallet", "--wallet", str(wallet_path), "--password-env", "YUKI_DISPATCH_TEST_PASSWORD")
        assert duplicate.returncode != 0 and wallet_path.read_bytes() == previous
        registered = run("register-wallet", "--wallet", str(wallet_path), "--url", context.url,
                         "--password-env", "YUKI_DISPATCH_TEST_PASSWORD")
        assert registered.returncode == 0, registered.stdout + registered.stderr
        assert json.loads(registered.stdout)["address"] == identity["address"]
        target = tmp_path / "descriptor.json"
        prepared = run("make-task", "--baseline", str(fixture.baseline), "--corpus", str(fixture.corpus),
                       "--account", identity["address"], "--steps", "2", "--task-id", "new-task", "--out", str(target))
        assert prepared.returncode == 0, prepared.stdout + prepared.stderr
        from yuki.text_dispatch import assignment_from_dict
        assignment = assignment_from_dict(json.loads(target.read_text("utf-8")))
        assert assignment.account.hex() == identity["address"]
        assert assignment.work_units == 32
    finally:
        stop(context)


def test_rotation_uses_current_worker_key_for_reads_and_results(tmp_path, fixture):
    context = setup(tmp_path, fixture)
    try:
        original = fixture.wallet.key_pair(1)
        current = fixture.wallet.key_pair(2)
        address = fixture.wallet.address()
        rotation = RotationEnvelope(sender=address, new_public_key=current.public_key, old_key_version=1,
            new_key_version=2, activation_height=0, nonce=0, expiry_height=100)
        proof = current.sign(rotation_possession_message(address, current.public_key, network="yuki-testnet",
            new_key_version=2, activation_height=0), ctx=canonical.MLDSA_CTX_ROTATION)
        context.node.rotate(rotation, original.sign(rotation.signing_message(), ctx=rotation.signing_ctx()), proof)
        path = "/text-task/" + fixture.assignment.digest
        stamp = int(time.time())
        def authorized(key):
            return Request(context.url + path, headers={"X-Yuki-Assignment": fixture.assignment.digest,
                "X-Yuki-Time": str(stamp), "X-Yuki-Signature": key.sign(
                    read_message(path, fixture.assignment.digest, stamp), ctx=READ_CONTEXT).to_bytes().hex()})
        with pytest.raises(HTTPError):
            urlopen(authorized(original), timeout=10)
        with urlopen(authorized(current), timeout=10) as response:
            assert json.load(response)["assignment_digest"] == fixture.assignment.digest
        with pytest.raises(HTTPError):
            post(context.url, fixture.payload)
        signed = text_work.build_signed_share(fixture.assignment,
            evidence_digest=hashlib.sha256(base64.b64decode(fixture.payload["evidence"])).hexdigest(), key_pair=current)
        payload = {**fixture.payload, "signature": signed.signature.to_bytes().hex()}
        assert post(context.url, payload)["status"] == "audited_pass"
    finally:
        stop(context)


def test_native_task_conflict_is_rejected_before_dispatch(tmp_path, fixture):
    context = setup(tmp_path, fixture)
    try:
        # Model a ledger that predates the dispatch table, rather than hitting
        # the dispatch table's separate overlapping-range check first.
        with context.node.store.transaction() as conn:
            conn.execute("DELETE FROM text_dispatch_tasks")
        context.node.register_task("already-native", account=fixture.wallet.address(), round_no=7, shard=0,
            step_start=1, step_end=2, base_digest=b"\x11" * 32, units_per_step=16)
        with pytest.raises(DispatchConflict, match="native ledger"):
            context.coordinator.register_task(replace(fixture.assignment, task_id="already-native", end_step=4),
                baseline_path=fixture.baseline, corpus_path=fixture.corpus, settlement_day=0, window_id="window-0")
        with context.node.store.read() as conn:
            assert conn.execute("SELECT COUNT(*) FROM text_dispatch_tasks").fetchone()[0] == 0
    finally:
        stop(context)


def test_shared_inputs_are_not_replaced(tmp_path, fixture):
    context = setup(tmp_path, fixture)
    try:
        corpus_object = context.coordinator.objects / fixture.assignment.corpus_sha256
        before = corpus_object.stat().st_mtime_ns
        config = replace(fixture.assignment.config, seed=14)
        baseline = tmp_path / "second-base.pt"
        text_lm.train(text_lm.load_corpus(fixture.corpus), config, steps=1, checkpoint_path=baseline, device="cpu")
        assignment = replace(fixture.assignment, task_id="different-baseline", config=config,
            baseline_file_sha256=text_lm.checkpoint_sha256(baseline),
            baseline_weights_digest=text_lm.load_checkpoint(baseline).payload["weights_digest"])
        context.coordinator.register_task(assignment, baseline_path=baseline, corpus_path=fixture.corpus,
                                         settlement_day=0, window_id="window-0")
        assert corpus_object.stat().st_mtime_ns == before
    finally:
        stop(context)


def test_mining_discovery_auth_and_accepted_job_exclusion(tmp_path, fixture):
    context = setup(tmp_path, fixture)
    try:
        stamp = int(time.time())
        def discover(key, address=None):
            account = address or fixture.wallet.address()
            headers = {"X-Yuki-Account": account.hex(), "X-Yuki-Time": str(stamp),
                "X-Yuki-Signature": key.sign(mining_message("/mining/job", account, stamp), ctx=MINING_CONTEXT).to_bytes().hex()}
            with urlopen(Request(context.url + "/mining/job", headers=headers), timeout=10) as response:
                return json.load(response)
        assert discover(fixture.wallet.key_pair())["job"]["assignment_digest"] == fixture.assignment.digest
        with pytest.raises(HTTPError):
            discover(HybridKeyPair.generate())
        post(context.url, fixture.payload)
        assert discover(fixture.wallet.key_pair()) == {"job": None}
    finally:
        stop(context)


def test_lan_requires_opt_in_and_never_accepts_public_or_wildcard():
    for url in ("http://0.0.0.0:8000", "http://8.8.8.8:8000", "http://user:pass@192.168.1.101:8000", "http://192.168.1.101:8000/else", "http://169.254.1.1:8000"):
        with pytest.raises(ValueError):
            validate_endpoint(url, allow_lan=True)
    with pytest.raises(ValueError):
        validate_endpoint("http://192.168.1.101:8000")
    assert validate_endpoint("http://192.168.1.101:8000/", allow_lan=True) == "http://192.168.1.101:8000"


def test_result_slots_refuse_excess_submitters_with_retryable_429(tmp_path, fixture):
    context = setup(tmp_path, fixture)
    slots = context.coordinator.result_slots
    held = 0
    try:
        while slots.acquire(blocking=False):
            held += 1
        assert held >= 1
        with pytest.raises(HTTPError) as busy:
            post(context.url, fixture.payload)
        assert busy.value.code == 429
        assert busy.value.headers.get("Retry-After") == "5"
        assert json.load(busy.value) == {"error": "too many concurrent result submissions"}
        assert context.node.status()["works"] == 0
        for _ in range(held):
            slots.release()
        held = 0
        assert post(context.url, fixture.payload)["status"] == "audited_pass"
        # Every slot is returned after a completed submission.
        for _ in range(2):
            assert slots.acquire(blocking=False)
        slots.release()
        slots.release()
    finally:
        for _ in range(held):
            slots.release()
        stop(context)


def test_stale_key_result_is_403_not_a_permanent_miner_rejection(tmp_path, fixture):
    from yuki.miner import _classify_error
    context = setup(tmp_path, fixture)
    try:
        original = fixture.wallet.key_pair(1)
        current = fixture.wallet.key_pair(2)
        address = fixture.wallet.address()
        rotation = RotationEnvelope(sender=address, new_public_key=current.public_key, old_key_version=1,
            new_key_version=2, activation_height=0, nonce=0, expiry_height=100)
        proof = current.sign(rotation_possession_message(address, current.public_key, network="yuki-testnet",
            new_key_version=2, activation_height=0), ctx=canonical.MLDSA_CTX_ROTATION)
        context.node.rotate(rotation, original.sign(rotation.signing_message(), ctx=rotation.signing_ctx()), proof)
        with pytest.raises(HTTPError) as stale:
            post(context.url, fixture.payload)  # signed with key version 1
        assert stale.value.code == 403
        assert _classify_error(stale.value) == "limited"  # retried, never cached as rejected
        assert context.node.status()["works"] == 0
        submissions = context.coordinator.runtime / "submissions"
        assert not submissions.exists() or not list(submissions.iterdir())  # refused before any replay
        signed = text_work.build_signed_share(fixture.assignment,
            evidence_digest=hashlib.sha256(base64.b64decode(fixture.payload["evidence"])).hexdigest(), key_pair=current)
        assert post(context.url, {**fixture.payload, "signature": signed.signature.to_bytes().hex()})["status"] == "audited_pass"
    finally:
        stop(context)


def test_stale_training_dirs_are_removed_only_by_exact_generated_name(tmp_path):
    from yuki.text_dispatch import _remove_stale_training_dirs
    output = tmp_path / "out"
    output.mkdir()
    stale = output / ("training-" + "ab" * 16)
    (stale / "nested").mkdir(parents=True)
    (stale / "nested" / "partial.pt").write_bytes(b"partial")
    kept = [output / "training-notes", output / ("training-" + "zz" * 16), output / "baseline-dir"]
    for path in kept:
        path.mkdir()
    file_like = output / ("training-" + "cd" * 16)
    file_like.write_bytes(b"not a directory")
    (output / "result-request.json.tmp").write_bytes(b"{}")
    _remove_stale_training_dirs(output)
    assert not stale.exists()
    assert all(path.is_dir() for path in kept)
    assert file_like.is_file()


def test_worker_once_removes_crash_and_completed_training_dirs_only(tmp_path, fixture):
    from yuki.text_dispatch import worker_once
    context = setup(tmp_path, fixture)
    output = tmp_path / "worker-out"
    output.mkdir()
    crashed = output / ("training-" + "0f" * 16)
    (crashed / "partial").mkdir(parents=True)
    unrelated = output / "training-keep-me"
    unrelated.mkdir()
    try:
        receipt = worker_once(context.url, fixture.assignment.digest, fixture.wallet, output, timeout=60)
        assert receipt["status"] == "audited_pass"
        assert not list(output.glob("training-" + "?" * 32))  # crash leftover and completed run removed
        assert unrelated.is_dir()
        for name in ("result-request.json", "receipt.json", "baseline.pt", "corpus.txt"):
            assert (output / name).is_file(), name
        # A resend reuses the saved request: no retraining, no new scratch dir.
        assert worker_once(context.url, fixture.assignment.digest, fixture.wallet, output, timeout=60) == receipt
        assert not list(output.glob("training-" + "?" * 32))
        assert context.node.status()["works"] == 1
    finally:
        stop(context)


def _dispatch_db():
    import sqlite3

    from yuki.text_dispatch import CLAIMABLE_TASK_SQL

    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute("CREATE TABLE text_dispatch_tasks("
               "assignment_digest TEXT PRIMARY KEY, coordinate TEXT UNIQUE NOT NULL,"
               "task_id TEXT UNIQUE NOT NULL, descriptor TEXT NOT NULL,"
               "public_key TEXT NOT NULL, baseline_sha TEXT NOT NULL, corpus_sha TEXT NOT NULL,"
               "settlement_day INTEGER NOT NULL, window_id TEXT NOT NULL)")
    db.execute("CREATE TABLE works(work_id TEXT, task_id TEXT)")
    db.execute("CREATE TABLE sealed_windows(day INTEGER, window_id TEXT)")
    db.execute("CREATE INDEX text_dispatch_tasks_account "
               "ON text_dispatch_tasks(json_extract(descriptor, '$.account'))")
    return db, CLAIMABLE_TASK_SQL


def _insert(db, digest_value, task_id, account, day=0, window="w"):
    db.execute("INSERT INTO text_dispatch_tasks VALUES(?,?,?,?,?,?,?,?,?)",
               (digest_value, "c-" + digest_value, task_id,
                json.dumps({"account": account.hex(), "task_id": task_id}),
                "pk", "b", "c", day, window))


def test_claimable_task_returns_oldest_task_for_that_account(tmp_path):
    """The scan moved into SQL: only the oldest matching row comes back."""
    from yuki.text_dispatch import claimable_task

    db, _sql = _dispatch_db()
    mine, theirs = bytes([0x11]) * 32, bytes([0x22]) * 32
    _insert(db, "d1", "mine-1", mine)
    _insert(db, "d2", "theirs-1", theirs, day=1, window="w2")
    _insert(db, "d3", "mine-2", mine)

    row = claimable_task(db, mine)
    assert row["task_id"] == "mine-1", "must return the earliest task of this account"

    db.execute("INSERT INTO works VALUES('w1', 'mine-1')")
    assert claimable_task(db, mine)["task_id"] == "mine-2"

    db.execute("INSERT INTO sealed_windows VALUES(0, 'w')")
    assert claimable_task(db, mine) is None, "sealed windows are not claimable"
    assert claimable_task(db, theirs)["task_id"] == "theirs-1", "other accounts unaffected"


def test_claimable_task_query_uses_the_account_index(tmp_path):
    db, sql = _dispatch_db()
    param = ((bytes([0x11]) * 32).hex(),)
    plan = " ".join(row[3] for row in db.execute("EXPLAIN QUERY PLAN " + sql, param))
    assert "text_dispatch_tasks_account" in plan, plan


# -- LAN bind opt-in and shared token -------------------------------------

LAN_TOKEN = "t" * 16 + "0123456789abcdef"  # 32 printable characters


def _bare_coordinator(root):
    node = NativeNode(root / "node.db", network="yuki-testnet", producer_key=HybridKeyPair.generate())
    return node, TextCoordinator(node, root / "coordinator")


def _status_of(url, headers=None, data=None):
    request = Request(url, data=data, headers=headers or {})
    try:
        with urlopen(request, timeout=10) as response:
            return response.status
    except HTTPError as exc:
        return exc.code


def test_default_server_stays_loopback_only_and_takes_no_token(tmp_path):
    node, coordinator = _bare_coordinator(tmp_path)
    try:
        for host in ("192.168.1.154", "10.0.0.5", "0.0.0.0"):
            with pytest.raises(ValueError):
                make_server(coordinator, host=host)
        with pytest.raises(ValueError):
            make_server(coordinator, lan_token=LAN_TOKEN)
        server = make_server(coordinator)
        try:
            assert server.server_address[0] == "127.0.0.1"
            assert server.lan_token is None
        finally:
            server.server_close()
    finally:
        node.store.close()


def test_lan_mode_refuses_to_start_without_a_valid_token(tmp_path):
    node, coordinator = _bare_coordinator(tmp_path)
    try:
        for bad in (None, "", "short", " " * 40, "x" * 31, "x" * 31 + " ", "x" * 31 + "\u00e9"):
            with pytest.raises(ValueError):
                make_server(coordinator, host="127.0.0.1", allow_lan=True, lan_token=bad)
        with pytest.raises(ValueError):
            make_server(coordinator, host="0.0.0.0", allow_lan=True, lan_token=LAN_TOKEN)
        with pytest.raises(ValueError):
            make_server(coordinator, host="8.8.8.8", allow_lan=True, lan_token=LAN_TOKEN)
    finally:
        node.store.close()


def test_explicit_lan_mode_binds_an_rfc1918_address_and_warns(tmp_path, monkeypatch, capsys):
    # The test host does not own 192.168.1.154; record the bind instead of opening it.
    import yuki.text_dispatch as module

    class RecordingServer:
        def __init__(self, address, handler):
            self.server_address = address
            self.server_port = address[1]
            self.handler = handler

    monkeypatch.setattr(module, "ThreadingHTTPServer", RecordingServer)
    node, coordinator = _bare_coordinator(tmp_path)
    try:
        server = make_server(coordinator, host="192.168.1.154", port=18333,
                             allow_lan=True, lan_token=LAN_TOKEN)
        assert server.server_address == ("192.168.1.154", 18333)
        assert server.lan_token == LAN_TOKEN
        warning = capsys.readouterr().err
        assert "plaintext HTTP" in warning and "trusted" in warning
        assert LAN_TOKEN not in warning
    finally:
        node.store.close()


def test_lan_token_gates_native_routes_but_not_signed_text_routes(tmp_path):
    node, coordinator = _bare_coordinator(tmp_path)
    server = make_server(coordinator, host="127.0.0.1", allow_lan=True, lan_token=LAN_TOKEN)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = "http://127.0.0.1:" + str(server.server_port)
    good = {"X-Yuki-Lan-Token": LAN_TOKEN}
    wrong = {"X-Yuki-Lan-Token": LAN_TOKEN[:-1] + "X"}
    key = HybridKeyPair.generate()
    proof = key.sign(registration_message(key.public_key, network=node.network, suite=SIGNATURE_SUITE,
                                          activation_height=node.status()["height"]),
                     ctx=canonical.MLDSA_CTX_POP)
    body = json.dumps({"public_key": key.public_key.to_bytes().hex(),
                       "proof": proof.to_bytes().hex()}).encode()
    json_headers = {"Content-Type": "application/json"}
    account = "/account/" + "00" * 32
    try:
        for path in ("/health", "/network", "/head", account, "/transaction/" + "00" * 32):
            assert _status_of(base + path) == 401
            assert _status_of(base + path, wrong) == 401
        for path in ("/register", "/transfer"):
            assert _status_of(base + path, json_headers, body) == 401
            assert _status_of(base + path, {**json_headers, **wrong}, body) == 401
        with node.store.read() as conn:
            registry_before = conn.execute("SELECT registry_json FROM node_state").fetchone()[0]

        assert _status_of(base + "/health", good) == 200
        assert _status_of(base + "/register", {**json_headers, **good}, body) == 200
        with node.store.read() as conn:
            assert conn.execute("SELECT registry_json FROM node_state").fetchone()[0] != registry_before
        # Signed text routes keep their own authentication: no token needed to
        # reach them, and an unsigned request is still refused (not 401).
        assert _status_of(base + "/mining/job") == 400
        assert _status_of(base + "/text-task/" + "0" * 64) not in (200, 401)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(10)
        node.store.close()
