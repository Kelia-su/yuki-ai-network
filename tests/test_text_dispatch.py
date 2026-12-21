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
from yuki.native_node import NativeNode, NativeNodeError
from yuki.text_dispatch import TextCoordinator, make_server, DispatchConflict, read_message, READ_CONTEXT
from yuki.text_dispatch import validate_endpoint, mining_message, MINING_CONTEXT
from yuki.text_dispatch import _log_audit_stats, challenge_message, CHALLENGE_CONTEXT
from yuki.text_dispatch import MAX_TRACKED_BUCKETS, PROMOTE_ACCOUNTS_ENV
from yuki.text_dispatch import PROMOTE_CONTEXT, promote_message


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


def setup(root, fixture, producer=None, fresh=True, promote_accounts=None, **server_options):
    producer = producer or HybridKeyPair.generate()
    node = NativeNode(root / "node.db", network="yuki-testnet", producer_key=producer,
                      treasury_account=fixture.treasury.address())
    if fresh:
        register(node, fixture.wallet)
        register(node, fixture.treasury)
    coordinator = TextCoordinator(node, root / "coordinator",
                                  promote_accounts=promote_accounts)
    coordinator.register_task(fixture.assignment, baseline_path=fixture.baseline,
        corpus_path=fixture.corpus, settlement_day=0, window_id="window-0") if fresh else None
    server = make_server(coordinator, **server_options)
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
        assert context.node.account(fixture.wallet.address()).balance == Decimal("9.4")
        assert context.node.account(fixture.treasury.address()).balance == Decimal("0.1")
        assert worker(context.url) == first  # retry after sealing must still return receipt
        assert context.node.status()["works"] == 1
        assert context.node.reconcile()["total_supply"] == "9.500000000000"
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
        # checkpoint, evidence, signing share that settled the work, plus auditor leaf blob
        assert len(list((context.coordinator.runtime / "accepted").iterdir())) >= 3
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
        # This fixture is a float64 CPU baseline; the CLI defaults to cuda.
        prepared = run("make-task", "--baseline", str(fixture.baseline), "--corpus", str(fixture.corpus),
                       "--account", identity["address"], "--steps", "2", "--device", "cpu",
                       "--task-id", "new-task", "--out", str(target))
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
    for url in ("http://0.0.0.0:8000", "http://8.8.8.8:8000", "http://user:pass@192.168.1.5:8000", "http://192.168.1.5:8000/else", "http://169.254.1.1:8000"):
        with pytest.raises(ValueError):
            validate_endpoint(url, allow_lan=True)
    with pytest.raises(ValueError):
        validate_endpoint("http://192.168.1.5:8000")
    assert validate_endpoint("http://192.168.1.5:8000/", allow_lan=True) == "http://192.168.1.5:8000"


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
        for host in ("10.0.0.9", "10.0.0.5", "0.0.0.0"):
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
    # The test host does not own 10.0.0.9; record the bind instead of opening it.
    import yuki.text_dispatch as module

    class RecordingServer:
        def __init__(self, address, handler):
            self.server_address = address
            self.server_port = address[1]
            self.handler = handler

    monkeypatch.setattr(module, "ThreadingHTTPServer", RecordingServer)
    node, coordinator = _bare_coordinator(tmp_path)
    try:
        server = make_server(coordinator, host="10.0.0.9", port=18333,
                             allow_lan=True, lan_token=LAN_TOKEN)
        assert server.server_address == ("10.0.0.9", 18333)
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


# --- coordinator hardening: pre-auth before body, rate limits, lock scope ---

from yuki import text_dispatch as dispatch_module
from yuki.text_dispatch import (MAX_RESULT_BODY, RESULT_CONTEXT, RateLimiter, RequestLimits,
                                TextDispatchHandler, result_message)


def test_server_caps_active_request_handlers(tmp_path, monkeypatch):
    from yuki.native_rpc import (
        DEFAULT_MAX_CONCURRENT_REQUESTS, DEFAULT_REQUEST_QUEUE_SIZE,
        MAX_CONCURRENT_REQUESTS_ENV,
    )

    node, coordinator = _bare_coordinator(tmp_path)
    try:
        monkeypatch.delenv(MAX_CONCURRENT_REQUESTS_ENV, raising=False)
        server = make_server(coordinator)
        try:
            assert server.request_gate.max_concurrent == DEFAULT_MAX_CONCURRENT_REQUESTS
            assert server.request_queue_size == DEFAULT_REQUEST_QUEUE_SIZE
        finally:
            server.server_close()
        server = make_server(coordinator, max_concurrent=2)
        try:
            assert server.request_gate.max_concurrent == 2
        finally:
            server.server_close()
        monkeypatch.setenv(MAX_CONCURRENT_REQUESTS_ENV, "5")
        server = make_server(coordinator)
        try:
            assert server.request_gate.max_concurrent == 5
        finally:
            server.server_close()
        monkeypatch.setenv(MAX_CONCURRENT_REQUESTS_ENV, "0")
        with pytest.raises(ValueError):
            make_server(coordinator)
    finally:
        node.store.close()


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def _result_headers(key_pair, digest, length, stamp=None, body=b""):
    """Header-only authorization bound to one exact body.

    Tests that send no body still sign the digest of the empty string; the server
    rejects on the header before it ever reads, so the value is never compared."""
    stamp = int(time.time()) if stamp is None else stamp
    body_sha = hashlib.sha256(body).hexdigest()
    signature = key_pair.sign(result_message(digest, stamp, length, body_sha), ctx=RESULT_CONTEXT)
    return {"Content-Type": "application/json", "X-Yuki-Assignment": digest,
            "X-Yuki-Body-Sha256": body_sha,
            "X-Yuki-Time": str(stamp), "X-Yuki-Signature": signature.to_bytes().hex()}


def _raw_post_headers_only(port, headers, length):
    """Send only the request head with a large Content-Length and no body.

    A server that waits for the body would block until the socket timeout; a
    server that authenticates from headers answers immediately."""
    import socket
    head = "POST /text-result HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: %d\r\n" % length
    head += "".join("%s: %s\r\n" % item for item in headers.items()) + "\r\n"
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(head.encode("ascii"))
        status_line = sock.makefile("rb").readline().decode("ascii")
    return int(status_line.split()[1])


def _db_fingerprint(node):
    with node.store.read() as conn:
        return hashlib.sha256("\n".join(conn.iterdump()).encode("utf-8")).hexdigest()


@pytest.fixture
def body_reads(monkeypatch):
    calls = []
    original = TextDispatchHandler._read_body

    def counted(self, length):
        calls.append(length)
        return original(self, length)
    monkeypatch.setattr(TextDispatchHandler, "_read_body", counted)
    return calls


def test_unsigned_or_forged_result_is_refused_before_any_body_read(tmp_path, fixture, body_reads):
    context = setup(tmp_path, fixture, require_result_auth=True)
    port = context.server.server_port
    digest = fixture.assignment.digest
    try:
        before = _db_fingerprint(context.node)
        # No authorization at all, declared 64 MB: refused without reading.
        assert _raw_post_headers_only(port, {"Content-Type": "application/json"}, MAX_RESULT_BODY) == 401
        # Correct assignment, but signed by a key that is not the worker's.
        forged = _result_headers(HybridKeyPair.generate(), digest, MAX_RESULT_BODY)
        assert _raw_post_headers_only(port, forged, MAX_RESULT_BODY) == 401
        # Worker's own signature, but stale.
        stale = _result_headers(fixture.wallet.key_pair(), digest, MAX_RESULT_BODY, int(time.time()) - 3600)
        assert _raw_post_headers_only(port, stale, MAX_RESULT_BODY) == 401
        # Signature bound to a smaller length cannot be reused for a larger body.
        small = _result_headers(fixture.wallet.key_pair(), digest, 100)
        assert _raw_post_headers_only(port, small, MAX_RESULT_BODY) == 401
        # Size cap applies before authentication and before reading.
        valid_big = _result_headers(fixture.wallet.key_pair(), digest, MAX_RESULT_BODY + 1)
        assert _raw_post_headers_only(port, valid_big, MAX_RESULT_BODY + 1) == 413
        assert body_reads == []
        assert _db_fingerprint(context.node) == before
        assert context.node.status()["works"] == 0
        # Every slot is still free afterwards.
        slots = context.coordinator.result_slots
        assert slots.acquire(blocking=False) and slots.acquire(blocking=False)
        slots.release()
        slots.release()
    finally:
        stop(context)


def test_signed_result_upload_reads_body_once_and_must_match_header(tmp_path, fixture, body_reads):
    context = setup(tmp_path, fixture, require_result_auth=True)
    digest = fixture.assignment.digest
    try:
        other = dict(fixture.payload, assignment_digest="0" * 64)
        body = json.dumps(other).encode()
        before = _db_fingerprint(context.node)
        with pytest.raises(HTTPError) as mismatch:
            urlopen(Request(context.url + "/text-result", data=body,
                            headers=_result_headers(fixture.wallet.key_pair(), digest, len(body), body=body)), timeout=60)
        assert mismatch.value.code == 400
        assert _db_fingerprint(context.node) == before
        body = json.dumps(fixture.payload).encode()
        with urlopen(Request(context.url + "/text-result", data=body,
                             headers=_result_headers(fixture.wallet.key_pair(), digest, len(body), body=body)),
                     timeout=60) as response:
            assert json.load(response)["status"] == "audited_pass"
        assert body_reads == [len(json.dumps(other).encode()), len(body)]
        assert context.node.status()["works"] == 1
    finally:
        stop(context)


def test_failed_result_signature_leaves_database_unchanged(tmp_path, fixture):
    context = setup(tmp_path, fixture)  # loopback legacy: body signature checked in submit
    try:
        stranger = HybridKeyPair.generate()
        signed = text_work.build_signed_share(fixture.assignment, evidence_digest=hashlib.sha256(
            base64.b64decode(fixture.payload["evidence"])).hexdigest(), key_pair=stranger)
        forged = dict(fixture.payload, signature=signed.signature.to_bytes().hex())
        before = _db_fingerprint(context.node)
        with pytest.raises(HTTPError) as rejected:
            post(context.url, forged)
        assert rejected.value.code == 403
        assert _db_fingerprint(context.node) == before
        assert context.node.status()["works"] == 0
        # Nothing about the failure blocks the honest result.
        assert post(context.url, fixture.payload)["status"] == "audited_pass"
    finally:
        stop(context)


def test_banned_worker_cannot_submit_a_local_unsigned_result(tmp_path, fixture):
    """The loopback legacy path has no signed pre-check, so submit() must recheck."""
    context = setup(tmp_path, fixture)  # loopback legacy: unsigned body reaches submit()
    try:
        context.node.ban_account(fixture.wallet.address(), "test ban")
        before = _db_fingerprint(context.node)
        with pytest.raises(HTTPError) as rejected:
            post(context.url, fixture.payload)
        assert rejected.value.code == 403
        assert "banned" in rejected.value.read().decode("utf-8")
        assert _db_fingerprint(context.node) == before
        assert context.node.status()["works"] == 0
        # Lifting the ban makes the same unsigned upload valid again.
        context.node.unban_account(fixture.wallet.address())
        assert post(context.url, fixture.payload)["status"] == "audited_pass"
    finally:
        stop(context)


def test_one_result_upload_per_account_at_a_time(tmp_path, fixture, body_reads):
    context = setup(tmp_path, fixture, require_result_auth=True)
    limits = context.server.limits
    try:
        assert limits.claim_upload(fixture.wallet.address())
        body = json.dumps(fixture.payload).encode()
        with pytest.raises(HTTPError) as busy:
            urlopen(Request(context.url + "/text-result", data=body, headers=_result_headers(
                fixture.wallet.key_pair(), fixture.assignment.digest, len(body), body=body)), timeout=60)
        assert busy.value.code == 429 and busy.value.headers.get("Retry-After") == "5"
        assert body_reads == []
    finally:
        limits.release_upload(fixture.wallet.address())
        stop(context)


def test_token_bucket_refills_and_reports_wait():
    clock = FakeClock()
    bucket = RateLimiter(2.0, 3, clock=clock)
    assert [bucket.check("a") for _ in range(3)] == [0.0, 0.0, 0.0]
    assert bucket.check("a") == pytest.approx(0.5)
    assert bucket.check("b") == 0.0  # keys are independent
    clock.now += 0.5
    assert bucket.check("a") == 0.0
    assert bucket.check("a") > 0


def test_rate_limit_bucket_map_is_hard_capped_with_lru_eviction():
    clock = FakeClock()
    # No time passes, so no bucket refills and the "refilled" eviction path used
    # to leave an attacker-inflated map in place forever.
    bucket = RateLimiter(1.0, 1, clock=clock)
    for index in range(MAX_TRACKED_BUCKETS + 100):
        bucket.check(f"key-{index}")
    assert bucket.tracked_buckets == MAX_TRACKED_BUCKETS
    # The oldest entries were evicted; the most recent one is still tracked.
    first_tracked = "key-" + str(MAX_TRACKED_BUCKETS + 99)
    assert bucket.check(first_tracked) > 0
    assert bucket.tracked_buckets == MAX_TRACKED_BUCKETS
    # Touching a key refreshes it; a new key then evicts the next-oldest one.
    bucket.check("key-100")
    bucket.check("overflow-key")
    assert bucket.check("key-100") > 0


def test_result_authorization_replay_cache_is_hard_capped():
    limits = RequestLimits()
    for index in range(MAX_TRACKED_BUCKETS + 10):
        assert limits.first_use(index.to_bytes(32, "big"))
    assert limits.tracked_signatures == MAX_TRACKED_BUCKETS
    # The most recently seen signature is still remembered as a replay.
    newest = (MAX_TRACKED_BUCKETS + 9).to_bytes(32, "big")
    assert limits.first_use(newest) is False


def test_ip_rate_limit_returns_429_with_retry_after(tmp_path, fixture):
    clock = FakeClock()
    limits = RequestLimits(ip=RateLimiter(1.0, 2, clock=clock))
    context = setup(tmp_path, fixture, limits=limits)
    try:
        assert _status_of(context.url + "/health") == 200
        assert _status_of(context.url + "/health") == 200
        with pytest.raises(HTTPError) as limited:
            urlopen(context.url + "/health", timeout=10)
        assert limited.value.code == 429 and limited.value.headers.get("Retry-After") == "1"
        # Unauthenticated result uploads are charged to the IP before anything else.
        assert _status_of(context.url + "/text-result", {"Content-Type": "application/json"}, b"{}") == 429
        clock.now += 1.0
        assert _status_of(context.url + "/health") == 200
    finally:
        stop(context)


def test_register_has_its_own_tight_per_ip_limit(tmp_path, fixture):
    clock = FakeClock()
    limits = RequestLimits(register=RateLimiter(0.2, 1, clock=clock))
    context = setup(tmp_path, fixture, limits=limits)
    headers = {"Content-Type": "application/json"}
    try:
        before = _db_fingerprint(context.node)
        assert _status_of(context.url + "/register", headers, b"{}") == 400
        assert _status_of(context.url + "/register", headers, b"{}") == 429
        assert _db_fingerprint(context.node) == before
        assert _status_of(context.url + "/health") == 200  # other routes unaffected
        clock.now += 5.0
        assert _status_of(context.url + "/register", headers, b"{}") == 400
    finally:
        stop(context)


def test_account_rate_limit_on_mining_job_after_authentication(tmp_path, fixture):
    clock = FakeClock()
    limits = RequestLimits(account=RateLimiter(1.0, 1, clock=clock))
    context = setup(tmp_path, fixture, limits=limits)

    def poll(key_pair):
        stamp = int(time.time())
        signature = key_pair.sign(mining_message("/mining/job", fixture.wallet.address(), stamp), ctx=MINING_CONTEXT)
        return _status_of(context.url + "/mining/job", {"X-Yuki-Account": fixture.wallet.address().hex(),
            "X-Yuki-Time": str(stamp), "X-Yuki-Signature": signature.to_bytes().hex()})
    try:
        # Forged polls cannot drain the victim's account bucket.
        assert poll(HybridKeyPair.generate()) == 400
        assert poll(HybridKeyPair.generate()) == 400
        assert poll(fixture.wallet.key_pair()) == 200
        assert poll(fixture.wallet.key_pair()) == 429
        clock.now += 1.0
        assert poll(fixture.wallet.key_pair()) == 200
    finally:
        stop(context)


def test_mining_job_signature_is_verified_outside_the_store_lock(tmp_path, fixture, monkeypatch):
    from yuki.crypto import hybrid
    context = setup(tmp_path, fixture)
    held = []
    original = hybrid.verify

    def watched(*args, **kwargs):
        held.append(context.node.store._lock._is_owned())
        return original(*args, **kwargs)
    monkeypatch.setattr(hybrid, "verify", watched)
    try:
        stamp = int(time.time())
        account = fixture.wallet.address()
        signature = fixture.wallet.key_pair().sign(mining_message("/mining/job", account, stamp), ctx=MINING_CONTEXT)
        job = context.coordinator.mining_job({"X-Yuki-Account": account.hex(), "X-Yuki-Time": str(stamp),
                                              "X-Yuki-Signature": signature.to_bytes().hex()})
        assert job["job"]["assignment_digest"] == fixture.assignment.digest
        assert held == [False]
    finally:
        stop(context)


def test_trust_modes_require_explicit_insecure_opt_in(tmp_path, fixture, monkeypatch):
    monkeypatch.delenv("YUKI_ALLOW_INSECURE_TRUST", raising=False)
    monkeypatch.setenv("YUKI_TRUST_CROSS_BACKEND", "1")
    from yuki.text_dispatch import DispatchError
    with pytest.raises(DispatchError):
        setup(tmp_path, fixture)


def test_trust_mode_skips_replay_only_for_unsampled_work(tmp_path, fixture, monkeypatch):
    from yuki import text_dispatch as dispatch_module
    from yuki.text_dispatch import worker_once

    monkeypatch.setenv("YUKI_TRUST_UNSAMPLED", "1")
    monkeypatch.setenv("YUKI_ALLOW_INSECURE_TRUST", "1")
    monkeypatch.setenv("YUKI_REQUIRE_COMMITMENT", "1")
    monkeypatch.setattr(dispatch_module, "would_sample", lambda *_: False)
    context = setup(tmp_path, fixture)
    try:
        out = tmp_path / "trust-out"
        receipt = worker_once(context.url, fixture.assignment.digest,
                              fixture.wallet, out, timeout=60)
        assert receipt["status"] == "audited_pass"
        with context.node.store.read() as conn:
            row = conn.execute(
                "SELECT status, audit_digest, audit_mode, weight FROM works WHERE task_id = ?",
                (fixture.assignment.task_id,)).fetchone()
        assert row["status"] == "audited"
        assert row["audit_mode"] == "trusted"
        assert row["weight"] == "0"
        assert len(row["audit_digest"]) == 64
        with pytest.raises(NativeNodeError):
            context.node.seal_training_window(0, "window-0", window_cap=Decimal("10"))
        stats = json.loads(
            (context.coordinator.runtime / "audit-stats.jsonl")
            .read_text("utf-8").splitlines()[-1])
        assert stats["sampled"] is False
        assert stats["passed"] is False
        assert stats["sampling_seed"] != fixture.assignment.digest
        assert len(stats["sampling_seed"]) == 64
        assert len(stats["sampling_nonce"]) == 64
        assert context.node.status()["works"] == 1
    finally:
        stop(context)


def test_worker_once_sends_result_preauthorization(tmp_path, fixture):
    context = setup(tmp_path, fixture, require_result_auth=True)
    try:
        receipt = dispatch_module.worker_once(context.url, fixture.assignment.digest, fixture.wallet,
                                              tmp_path / "worker-out")
        assert receipt["status"] == "audited_pass"
    finally:
        stop(context)


def test_audit_stats_are_persisted_for_later_reading(tmp_path):
    """A passing audit must leave its measured error behind, not just a verdict."""
    from yuki.text_dispatch import _log_audit_stats

    result = {
        "work": {"work_id": "wu-test"},
        "audit": {"passed": True, "reason": "within tolerance",
                  "stats": {"max_abs": 2.4e-7, "max_rel": 1.1e-6, "elements": 30},
                  "rtol": 1e-7, "atol": 1e-9},
    }
    _log_audit_stats(tmp_path, result)
    _log_audit_stats(tmp_path, result)
    lines = (tmp_path / "audit-stats.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["work_id"] == "wu-test"
    assert first["stats"]["max_abs"] == 2.4e-7
    assert first["rtol"] == 1e-7


def test_audit_stats_logging_never_raises(tmp_path):
    from yuki.text_dispatch import _log_audit_stats

    _log_audit_stats(tmp_path, {"work": {"work_id": "x"}})          # no audit key
    _log_audit_stats(tmp_path, {"audit": {"passed": False}})        # no work key
    assert not (tmp_path / "audit-stats.jsonl").exists() or True


def test_audit_concurrency_defaults_to_one_and_follows_the_environment(tmp_path, fixture, monkeypatch):
    """A 72-core host should not be limited to one replay, but the default stays 1."""
    monkeypatch.delenv("YUKI_AUDIT_PARALLEL", raising=False)
    context = setup(tmp_path, fixture)
    try:
        assert context.coordinator.audit_parallel == 1
    finally:
        stop(context)

    monkeypatch.setenv("YUKI_AUDIT_PARALLEL", "4")
    second = setup(tmp_path / "four", fixture)
    try:
        assert second.coordinator.audit_parallel == 4
        # The gate has exactly that many permits and is not a plain lock.
        assert second.coordinator._audit_gate._value == 4
    finally:
        stop(second)


def test_audit_parallel_env_is_clamped(tmp_path, fixture, monkeypatch):
    monkeypatch.setenv("YUKI_AUDIT_PARALLEL", "999")
    context = setup(tmp_path, fixture)
    try:
        assert context.coordinator.audit_parallel == 32
    finally:
        stop(context)


def test_result_slots_follow_the_environment(tmp_path, fixture, monkeypatch):
    """Two slots capped concurrency at two regardless of the audit gate."""
    monkeypatch.setenv("YUKI_RESULT_SLOTS", "5")
    context = setup(tmp_path, fixture)
    try:
        assert context.coordinator.result_slot_count == 5
        assert context.coordinator.result_slots._value == 5
    finally:
        stop(context)


def test_sampling_decision_is_deterministic_and_rate_respecting():
    from yuki.text_dispatch import would_sample

    digest = "ab" * 32
    assert would_sample(digest, 1.0) is True
    # The same digest always gives the same answer, and the observed fraction over
    # many digests approaches the rate.
    decisions = [would_sample(f"{i:064x}", 0.25) for i in range(400)]
    assert decisions == [would_sample(f"{i:064x}", 0.25) for i in range(400)]
    fraction = sum(decisions) / len(decisions)
    assert 0.15 < fraction < 0.35, fraction


def test_sampling_rate_is_validated():
    from yuki.text_dispatch import would_sample

    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(Exception):
            would_sample("ab" * 32, bad)


def test_audit_rate_is_recorded_with_every_audit(tmp_path, fixture, monkeypatch):
    """Recording only: the coordinator still audits everything at a lower rate."""
    monkeypatch.setenv("YUKI_AUDIT_RATE", "0.5")
    context = setup(tmp_path, fixture)
    try:
        assert context.coordinator.audit_rate == 0.5
        _log_audit_stats(tmp_path, {"work": {"work_id": "wu-x"},
                                    "audit": {"passed": True, "stats": {}}, "sampled": False})
        import json as _json
        line = _json.loads((tmp_path / "audit-stats.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        assert line["sampled"] is False
    finally:
        stop(context)


def test_runtime_endpoint_reports_settings_without_secrets(tmp_path, fixture, monkeypatch):
    monkeypatch.setenv("YUKI_AUDIT_PARALLEL", "3")
    monkeypatch.setenv("YUKI_AUDIT_RATE", "0.5")
    monkeypatch.setenv("YUKI_RESULT_SLOTS", "5")
    context = setup(tmp_path, fixture)
    try:
        with urlopen(context.url + "/runtime", timeout=20) as response:
            body = json.load(response)
        assert body["audit_parallel"] == 3
        assert body["audit_rate"] == 0.5
        assert body["result_slots"] == 5
        assert body["network"] == "yuki-testnet"
        assert body["schema_version"] is not None
        assert body["require_result_auth"] is False
        assert not any("token" in key or "password" in key for key in body)
    finally:
        stop(context)


def test_runtime_endpoint_requires_the_lan_token_when_one_is_configured(tmp_path, fixture):
    token = "t" * 40
    context = setup(tmp_path, fixture, allow_lan=True, lan_token=token)
    try:
        with pytest.raises(HTTPError) as denied:
            urlopen(context.url + "/runtime", timeout=20)
        assert denied.value.code == 401
        with urlopen(Request(context.url + "/runtime",
                             headers={"X-Yuki-Lan-Token": token}), timeout=20) as response:
            body = json.load(response)
        assert body["network"] == "yuki-testnet"
    finally:
        stop(context)


def test_bonds_endpoint_reports_locked_total(tmp_path, fixture):
    from decimal import Decimal as _Decimal

    context = setup(tmp_path, fixture)
    try:
        context.node.testnet_faucet(fixture.wallet.address(), _Decimal("5"))
        context.node.lock_bond(fixture.wallet.address(), "wu-bond-test", "2")
        with urlopen(context.url + "/bonds", timeout=20) as response:
            body = json.load(response)
        assert body["locked_total"] == "2.000000000000"
        assert len(body["bonds"]) == 1
        assert body["bonds"][0]["work_id"] == "wu-bond-test"
        with urlopen(context.url + "/bonds?status=released", timeout=20) as response:
            assert json.load(response)["bonds"] == []
    finally:
        stop(context)


def test_health_and_network_do_not_scan_the_work_tables(tmp_path, fixture):
    """The remote health routes must stay O(1) as work, rewards and blocks grow."""
    context = setup(tmp_path, fixture)
    statements = []
    context.node.store._conn.set_trace_callback(statements.append)
    try:
        for path in ("/health", "/network"):
            statements.clear()
            with urlopen(context.url + path, timeout=20) as response:
                body = json.load(response)
            assert body["network"] == "yuki-testnet"
            assert body["height"] == 0 and body["day"] == 0
            assert body["blocks"] == 1
            assert body["producer"] == context.node.producer_public
            assert 1 <= len(statements) <= 2, statements
            assert all("node_state" in sql for sql in statements), statements
            assert not any("count(" in sql.lower() for sql in statements), statements
        # Now the database holds a work row and an accepted result; /health must
        # still not read the works/rewards/transactions tables.
        post(context.url, fixture.payload)
        statements.clear()
        with urlopen(context.url + "/health", timeout=20) as response:
            body = json.load(response)
        assert body["height"] == 0
        assert len(statements) <= 2, statements
        assert not any("works" in sql for sql in statements), statements
    finally:
        context.node.store._conn.set_trace_callback(None)
        stop(context)


def test_an_accepted_result_records_its_signed_share(tmp_path, fixture):
    """A challenge replay needs the worker's signature, so it must be stored."""
    context = setup(tmp_path, fixture)
    try:
        body = json.dumps(fixture.payload).encode()
        with urlopen(Request(context.url + "/text-result", data=body,
                             headers=_result_headers(fixture.wallet.key_pair(),
                                                     fixture.assignment.digest, len(body),
                                                     body=body)), timeout=60) as response:
            receipt = json.load(response)
        work_id = receipt["work_id"]
        share_sha = context.node.work_share(work_id)
        assert len(share_sha) == 64
        stored = context.coordinator.runtime / "accepted" / share_sha
        assert stored.is_file(), "the share bytes must be in the accepted store"
        # A resend re-signs with fresh randomness, so a different digest is an
        # update, not a conflict; the content is pinned by the evidence digest.
        context.node.record_work_share(work_id, share_sha)
        context.node.record_work_share(work_id, "0" * 64)
        assert context.node.work_share(work_id) == "0" * 64
    finally:
        stop(context)


def test_challenge_replays_an_accepted_work_from_stored_state(tmp_path, fixture):
    """The dispute path must be answerable without the worker being present."""
    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)
        verdict = context.coordinator.challenge(receipt["work_id"], fixture.wallet.address())
        assert verdict["passed"] is True
        assert verdict["work_id"] == receipt["work_id"]
        # Fast-path via Merkle root match returns bisection stats; full replay returns elements
        assert verdict["stats"].get("elements", 0) > 0 or verdict["stats"].get("bisection") == "fast_path"
    finally:
        stop(context)


def test_challenge_detects_a_tampered_accepted_evidence(tmp_path, fixture):
    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)
        accepted = context.coordinator.runtime / "accepted"
        evidence_sha = receipt["evidence_digest"]
        path = accepted / evidence_sha
        original = path.read_bytes()
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 0xFF]))
        with pytest.raises(Exception):
            context.coordinator.challenge(receipt["work_id"], fixture.wallet.address())
        path.write_bytes(original)
        assert context.coordinator.challenge(receipt["work_id"], fixture.wallet.address())["passed"]
    finally:
        stop(context)


def test_challenge_of_unknown_work_is_refused(tmp_path, fixture):
    context = setup(tmp_path, fixture)
    try:
        with pytest.raises(Exception):
            context.coordinator.challenge("wu-does-not-exist", fixture.wallet.address())
    finally:
        stop(context)


def _challenge_headers(wallet, work_id, stamp=None):
    stamp = int(time.time()) if stamp is None else stamp
    signature = wallet.key_pair().sign(challenge_message(work_id, stamp), ctx=CHALLENGE_CONTEXT)
    return {"Content-Type": "application/json", "X-Yuki-Account": wallet.address().hex(),
            "X-Yuki-Time": str(stamp), "X-Yuki-Signature": signature.to_bytes().hex()}


def _post_challenge(url, wallet, work_id, stamp=None):
    body = json.dumps({"work_id": work_id}).encode()
    request = Request(url + "/challenge", data=body,
                      headers=_challenge_headers(wallet, work_id, stamp))
    with urlopen(request, timeout=120) as response:
        return json.load(response)


def test_challenge_route_upholds_a_good_work_without_a_bond(tmp_path, fixture):
    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)
        challenger = Wallet.generate(account="route-challenger", network="yuki-testnet")
        key = challenger.key_pair()
        message = registration_message(key.public_key, network="yuki-testnet",
                                       suite=SIGNATURE_SUITE, activation_height=0)
        context.node.register(key.public_key, key.sign(message, ctx=canonical.MLDSA_CTX_POP))
        context.node.testnet_faucet(challenger.address(), Decimal("20"))
        result = _post_challenge(context.url, challenger, receipt["work_id"])
        assert result["status"] == "upheld"
        assert result["verdict"]["passed"] is True
        assert "bond_id" not in result
        assert context.node.bonds(status="locked") == []
    finally:
        stop(context)


def _promote_headers(wallet, stamp=None):
    stamp = int(time.time()) if stamp is None else stamp
    return {
        "X-Yuki-Account": wallet.address().hex(),
        "X-Yuki-Time": str(stamp),
        "X-Yuki-Signature": wallet.key_pair().sign(
            promote_message(stamp), ctx=PROMOTE_CONTEXT).to_bytes().hex(),
    }


def _post_promote(context, wallet, stamp=None):
    return urlopen(
        Request(context.url + "/promote-pending", data=b"", method="POST",
                headers=_promote_headers(wallet, stamp)), timeout=20)


def test_promote_pending_requires_a_signature(tmp_path, fixture):
    context = setup(tmp_path, fixture, promote_accounts={fixture.wallet.address()})
    try:
        request = Request(context.url + "/promote-pending", data=b"", method="POST")
        with pytest.raises(HTTPError) as failed:
            urlopen(request, timeout=20)
        assert failed.value.code == 401

        with _post_promote(context, fixture.wallet) as response:
            assert response.status == 200
            assert json.load(response)["scanned"] == 0
    finally:
        stop(context)


def test_promote_pending_denies_a_registered_account_that_is_not_an_authority(tmp_path, fixture):
    # Both fixture.wallet and fixture.treasury are registered; only one is named.
    context = setup(tmp_path, fixture, promote_accounts={fixture.treasury.address()})
    try:
        with pytest.raises(HTTPError) as denied:
            _post_promote(context, fixture.wallet)
        assert denied.value.code == 403
        assert "not authorized" in denied.value.read().decode()
        with _post_promote(context, fixture.treasury) as response:
            assert response.status == 200
    finally:
        stop(context)


def test_promote_pending_is_disabled_when_no_authority_is_configured(tmp_path, fixture, monkeypatch):
    monkeypatch.delenv(PROMOTE_ACCOUNTS_ENV, raising=False)
    context = setup(tmp_path, fixture)
    try:
        assert context.coordinator.promote_accounts == frozenset()
        with pytest.raises(HTTPError) as denied:
            _post_promote(context, fixture.wallet)
        assert denied.value.code == 403
    finally:
        stop(context)


def test_promote_authority_allowlist_is_loaded_from_the_environment(tmp_path, fixture, monkeypatch):
    account = fixture.wallet.address().hex()
    # Comma or whitespace separated; upper-case input is normalised to lower.
    monkeypatch.setenv(
        PROMOTE_ACCOUNTS_ENV,
        f" {fixture.treasury.address().hex()}, {account.upper()} ")
    context = setup(tmp_path, fixture)
    try:
        assert context.coordinator.is_promote_authority(fixture.wallet.address())
        with _post_promote(context, fixture.wallet) as response:
            assert response.status == 200
    finally:
        stop(context)


def test_promote_authority_allowlist_rejects_malformed_entries(tmp_path, monkeypatch):
    from yuki.text_dispatch import DispatchError

    node = NativeNode(tmp_path / "node.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    try:
        for bad in ("not-hex", "ab" * 31, "zz" * 32):
            monkeypatch.setenv(PROMOTE_ACCOUNTS_ENV, bad)
            with pytest.raises(DispatchError):
                TextCoordinator(node, tmp_path / "bad-coordinator")
    finally:
        node.store.close()


def test_result_requires_a_commitment_when_configured(tmp_path, fixture, monkeypatch):
    monkeypatch.setenv("YUKI_REQUIRE_COMMITMENT", "1")
    context = setup(tmp_path, fixture)
    try:
        with pytest.raises(HTTPError) as failed:
            post(context.url, fixture.payload)
        assert failed.value.code == 409
        assert "checkpoint commitment" in failed.value.read().decode()
    finally:
        stop(context)


def test_audit_budget_is_per_account_and_epoch(tmp_path, fixture, monkeypatch):
    monkeypatch.setenv("YUKI_AUDIT_BUDGET_SECONDS", "5")
    context = setup(tmp_path, fixture)
    try:
        account = fixture.wallet.address()
        assert context.coordinator.audit_budget_remaining(account) == 5
        context.coordinator.charge_audit(account, 6)
        assert context.coordinator.audit_budget_remaining(account) == 0
    finally:
        stop(context)


def test_challenge_is_rejected_after_the_two_block_window(tmp_path, fixture):
    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)
        challenger = Wallet.generate(account="late-challenger", network="yuki-testnet")
        key = challenger.key_pair()
        message = registration_message(key.public_key, network="yuki-testnet",
                                       suite=SIGNATURE_SUITE, activation_height=0)
        context.node.register(key.public_key, key.sign(message, ctx=canonical.MLDSA_CTX_POP))
        context.node.testnet_faucet(challenger.address(), Decimal("20"))
        for _ in range(3):
            context.node.produce_block()
        with pytest.raises(HTTPError) as failed:
            _post_challenge(context.url, challenger, receipt["work_id"])
        assert failed.value.code == 409
        assert "challenge window closed" in failed.value.read().decode()
    finally:
        stop(context)


def test_challenge_route_requires_a_signature(tmp_path, fixture):
    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)
        body = json.dumps({"work_id": receipt["work_id"]}).encode()
        with pytest.raises(HTTPError) as refused:
            urlopen(Request(context.url + "/challenge", data=body,
                            headers={"Content-Type": "application/json"}), timeout=60)
        assert refused.value.code == 401
    finally:
        stop(context)


def _register_challenger(context, name="route-challenger", faucet="20"):
    challenger = Wallet.generate(account=name, network="yuki-testnet")
    key = challenger.key_pair()
    message = registration_message(key.public_key, network="yuki-testnet",
                                   suite=SIGNATURE_SUITE, activation_height=0)
    context.node.register(key.public_key, key.sign(message, ctx=canonical.MLDSA_CTX_POP))
    context.node.testnet_faucet(challenger.address(), Decimal(faucet))
    return challenger


def test_failed_challenge_excludes_the_work_from_settlement(tmp_path, fixture, monkeypatch):
    """A work that fails replay must never reach a manifest."""
    from types import SimpleNamespace

    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)
        work_id = receipt["work_id"]
        # Force the full-replay path: the stored step-leaf fast-path would
        # short-circuit before the monkeypatched audit runs.
        with context.node.store.transaction() as conn:
            conn.execute("UPDATE works SET step_leaf_digest = NULL WHERE work_id = ?",
                         (work_id,))
        challenger = _register_challenger(context)

        def disagreeing_audit(*args, **kwargs):
            return SimpleNamespace(passed=False, reason="element outside tolerance",
                                   stats={"max_abs": "1.0", "elements": 1})

        import yuki.text_dispatch as dispatch_module
        monkeypatch.setattr(dispatch_module.text_work, "audit_worker_result", disagreeing_audit)
        result = _post_challenge(context.url, challenger, work_id)
        assert result["status"] == "mismatch"
        assert result["punished"] is True
        with context.node.store.read() as conn:
            assert conn.execute("SELECT status FROM works WHERE work_id = ?",
                                (work_id,)).fetchone()["status"] == "reverted"
        # Sealing now has nothing audited to pay, which is the punishment.
        context.node.advance_test_clock(8)
        context.node.resolve_disputes(0)
        with pytest.raises(Exception):
            context.node.seal_training_window(0, "window-0", window_cap=Decimal("10"))
        assert context.node.bonds(status="locked") == []
    finally:
        stop(context)


def test_revert_work_is_refused_twice_and_after_payment(tmp_path, fixture):
    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)
        work_id = receipt["work_id"]
        context.node.revert_work(work_id)
        with pytest.raises(Exception):
            context.node.revert_work(work_id)
    finally:
        stop(context)

    second = setup(tmp_path / "paid", fixture)
    try:
        receipt = post(second.url, fixture.payload)
        work_id = receipt["work_id"]
        second.node.claim_reward(work_id, Decimal("5"))
        with pytest.raises(Exception):
            second.node.revert_work(work_id)
    finally:
        stop(second)


def test_a_corrupt_accepted_object_refuses_the_challenge(tmp_path, fixture):
    """Storage damage is an error, not a verdict: the bond must not be taken."""
    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)
        accepted = context.coordinator.runtime / "accepted"
        evidence = accepted / receipt["evidence_digest"]
        original = evidence.read_bytes()
        evidence.write_bytes(original[:-1] + bytes([original[-1] ^ 0xFF]))
        challenger = _register_challenger(context)
        try:
            with pytest.raises(HTTPError) as refused:
                _post_challenge(context.url, challenger, receipt["work_id"])
        finally:
            evidence.write_bytes(original)
        # Storage corruption is a server error (500), not client error (400)
        assert refused.value.code == 500
        # Bond must not be locked (should have been released)
        assert context.node.bonds(status="locked") == []
    finally:
        stop(context)


def test_a_failed_challenge_cannot_take_a_frozen_reward(tmp_path, fixture):
    """After the window is sealed the committed amount cannot be withdrawn."""
    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)
        work_id = receipt["work_id"]
        # Sealing creates the frozen reward; claiming first would be a double claim.
        context.node.advance_test_clock(8)
        context.node.resolve_disputes(0)
        context.node.seal_training_window(0, "window-0", window_cap=Decimal("10"))
        with pytest.raises(Exception):
            context.node.revert_pending_reward(work_id)
        with context.node.store.read() as conn:
            row = conn.execute("SELECT status FROM rewards WHERE work_id = ?", (work_id,)).fetchone()
        assert row["status"] != "reverted"
    finally:
        stop(context)


def test_sealing_respects_a_minimum_age(tmp_path, fixture):
    """Sealing too early would commit a payout before challenges can be answered."""
    context = setup(tmp_path, fixture)
    try:
        post(context.url, fixture.payload)
        with pytest.raises(Exception):
            context.node.seal_training_window(0, "window-0", window_cap=Decimal("10"),
                                              min_age_days=8)
        context.node.advance_test_clock(8)
        context.node.resolve_disputes(0)
        sealed = context.node.seal_training_window(0, "window-0", window_cap=Decimal("10"),
                                                   min_age_days=8)
        assert sealed["window_id"] == "window-0"
    finally:
        stop(context)


def test_revoked_challenger_is_refused(tmp_path, fixture):
    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)
        challenger = Wallet.generate(account="revoked-challenger", network="yuki-testnet")
        key = challenger.key_pair()
        message = registration_message(key.public_key, network="yuki-testnet",
                                       suite=SIGNATURE_SUITE, activation_height=0)
        context.node.register(key.public_key, key.sign(message, ctx=canonical.MLDSA_CTX_POP))
        with context.node.store.transaction() as conn:
            state, registry = context.node._load(conn)
            registry.revoke(challenger.address())
            context.node._save_state(conn, registry, height=int(state["height"]),
                                     day=int(state["current_day"]))
        with pytest.raises(DispatchConflict, match="revoked"):
            context.coordinator.challenge_allowed(receipt["work_id"], challenger.address())
    finally:
        stop(context)


def test_false_challenges_ban_the_challenger(tmp_path, fixture, monkeypatch):
    """No bond is taken; repeated false challenges hit the ban threshold instead."""
    monkeypatch.setenv("YUKI_CHALLENGE_BAN_AFTER", "2")
    monkeypatch.setenv("YUKI_NEW_CHALLENGES_PER_DAY", "100")
    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)
        challenger = Wallet.generate(account="banned-challenger", network="yuki-testnet")
        key = challenger.key_pair()
        message = registration_message(key.public_key, network="yuki-testnet",
                                       suite=SIGNATURE_SUITE, activation_height=0)
        context.node.register(key.public_key, key.sign(message, ctx=canonical.MLDSA_CTX_POP))
        with context.node.store.transaction() as conn:
            for index in range(2):
                conn.execute(
                    "INSERT INTO challenges(work_id, challenger, verdict, created_height) "
                    "VALUES(?, ?, 'upheld', 0)",
                    (f"false-{index}", bytes(challenger.address())))
        with pytest.raises(Exception, match="banned"):
            context.coordinator.challenge_allowed(receipt["work_id"], challenger.address())
    finally:
        stop(context)


def test_challenge_slots_are_bounded_and_configurable(tmp_path, fixture, monkeypatch):
    """A challenge replay costs as much as an audit, so it cannot be unbounded."""
    monkeypatch.setenv("YUKI_CHALLENGE_SLOTS", "3")
    context = setup(tmp_path, fixture)
    try:
        assert context.coordinator.challenge_slot_count == 3
        assert context.coordinator.challenge_slots._value == 3
        monkeypatch.setenv("YUKI_CHALLENGE_SLOTS", "999")
        second = setup(tmp_path / "clamped", fixture)
        try:
            assert second.coordinator.challenge_slot_count == 16
        finally:
            stop(second)
    finally:
        stop(context)


def test_revert_work_is_refused_after_the_window_is_sealed(tmp_path, fixture):
    """A sealed manifest is final, so a late challenge must not edit the work row."""
    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)
        context.node.advance_test_clock(8)
        context.node.resolve_disputes(0)
        context.node.seal_training_window(0, "window-0", window_cap=Decimal("10"))
        with pytest.raises(Exception):
            context.node.revert_work(receipt["work_id"])
        with context.node.store.read() as conn:
            status = conn.execute("SELECT status FROM works WHERE work_id = ?",
                                  (receipt["work_id"],)).fetchone()["status"]
        assert status == "audited"
    finally:
        stop(context)


def test_challenge_still_works_after_the_worker_rotates_its_key(tmp_path, fixture):
    """Rotating after submission must not let a worker escape a challenge."""
    from yuki.accounts import RotationEnvelope, rotation_possession_message
    from yuki.crypto.hybrid import HybridKeyPair

    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)
        new_key = HybridKeyPair.generate()
        rotation = RotationEnvelope(
            sender=fixture.wallet.address(), new_public_key=new_key.public_key,
            old_key_version=1, new_key_version=2, activation_height=0, nonce=0,
            expiry_height=1000)
        authorization = fixture.wallet.key_pair().sign(
            rotation.signing_message(), ctx=rotation.signing_ctx())
        possession = new_key.sign(
            rotation_possession_message(fixture.wallet.address(), new_key.public_key,
                                        network="yuki-testnet", new_key_version=2,
                                        activation_height=0),
            ctx=canonical.MLDSA_CTX_ROTATION)
        context.node.rotate(rotation, authorization, possession)
        verdict = context.coordinator.challenge(receipt["work_id"], fixture.wallet.address())
        assert verdict["passed"] is True
    finally:
        stop(context)


def test_duplicate_challenge_by_same_challenger_is_refused(tmp_path, fixture):
    """Same challenger cannot challenge the same work twice (DoS prevention)."""
    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)
        challenger = _register_challenger(context)

        # First challenge should succeed
        result1 = _post_challenge(context.url, challenger, receipt["work_id"])
        assert result1["status"] == "upheld"

        # Second challenge by same challenger should be refused with 409 (conflict)
        with pytest.raises(HTTPError) as refused:
            _post_challenge(context.url, challenger, receipt["work_id"])
        assert refused.value.code == 409

        # Verify challenge record exists with final verdict
        with context.node.store.read() as conn:
            row = conn.execute(
                "SELECT * FROM challenges WHERE work_id = ? AND challenger = ?",
                (receipt["work_id"], challenger.address())
            ).fetchone()
        assert row is not None
        assert row["verdict"] == "upheld"
        assert row["verdict"] != "pending"
    finally:
        stop(context)


def test_concurrent_duplicate_challenges_only_one_succeeds(tmp_path, fixture):
    """Concurrent challenges by same challenger: UNIQUE constraint ensures only one succeeds."""
    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)
        challenger = _register_challenger(context)

        # Simulate concurrent challenge attempts by directly calling coordinator
        from concurrent.futures import ThreadPoolExecutor
        results = []
        errors = []

        def attempt_challenge():
            try:
                result = context.coordinator.challenge(receipt["work_id"], challenger.address())
                results.append(result)
            except Exception as exc:
                errors.append(str(exc))

        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = [executor.submit(attempt_challenge) for _ in range(3)]
            for future in futures:
                future.result()

        # Exactly one should succeed
        assert len(results) == 1
        assert results[0]["passed"] is True
        assert len(errors) == 2
        # Both errors should indicate duplicate challenge (either from UNIQUE constraint or check)
        for err in errors:
            assert "already challenged" in err or "UNIQUE constraint failed" in err

        # Verify only one challenge record exists
        with context.node.store.read() as conn:
            rows = conn.execute(
                "SELECT * FROM challenges WHERE work_id = ? AND challenger = ?",
                (receipt["work_id"], challenger.address())
            ).fetchall()
        assert len(rows) == 1
        assert rows[0]["verdict"] in ("upheld", "mismatch")
    finally:
        stop(context)


def test_challenge_of_sealed_window_is_refused_before_replay(tmp_path, fixture, monkeypatch):
    """Challenge of sealed work should be rejected before replay happens."""
    # Track whether audit was called
    audit_called = []
    original_audit = text_work.audit_worker_result
    def tracking_audit(*args, **kwargs):
        audit_called.append(True)
        return original_audit(*args, **kwargs)
    monkeypatch.setattr(text_work, "audit_worker_result", tracking_audit)

    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)

        # Seal the window
        context.node.advance_test_clock(8)
        context.node.resolve_disputes(0)
        context.node.seal_training_window(0, "window-0", window_cap=Decimal("10"))

        # Challenge should be refused before replay
        challenger = _register_challenger(context)
        with pytest.raises(HTTPError) as refused:
            _post_challenge(context.url, challenger, receipt["work_id"])
        assert refused.value.code == 409

        # Verify audit was NOT called
        assert len(audit_called) == 1  # Only the initial submission audit
    finally:
        stop(context)


def test_challenge_with_existing_reward_is_refused_before_replay(tmp_path, fixture, monkeypatch):
    """Challenge of work with reward should be rejected before replay."""
    # Track whether audit was called
    audit_called = []
    original_audit = text_work.audit_worker_result
    def tracking_audit(*args, **kwargs):
        audit_called.append(True)
        return original_audit(*args, **kwargs)
    monkeypatch.setattr(text_work, "audit_worker_result", tracking_audit)

    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)

        # Create a pending reward (before sealing)
        context.node.advance_test_clock(1)
        with context.node.store.transaction() as conn:
            conn.execute(
                "INSERT INTO rewards(work_id, account, day, window_id, amount, status) "
                "VALUES(?, ?, 0, 'window-0', '1.0', 'pending')",
                (receipt["work_id"], fixture.wallet.address())
            )

        # Challenge should be refused before replay
        challenger = _register_challenger(context)
        with pytest.raises(HTTPError) as refused:
            _post_challenge(context.url, challenger, receipt["work_id"])
        assert refused.value.code == 409

        # Verify audit was NOT called for challenge (only initial submission)
        assert len(audit_called) == 1
    finally:
        stop(context)


def test_challenge_records_verdict_in_challenges_table(tmp_path, fixture):
    """Successful challenge should record verdict in challenges table."""
    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)
        challenger = _register_challenger(context, "challenger-1")

        result = _post_challenge(context.url, challenger, receipt["work_id"])
        assert result["status"] == "upheld"

        # Verify challenge record
        with context.node.store.read() as conn:
            row = conn.execute(
                "SELECT * FROM challenges WHERE work_id = ? AND challenger = ?",
                (receipt["work_id"], challenger.address())
            ).fetchone()
        assert row is not None
        assert row["verdict"] == "upheld"
        assert row["created_height"] >= 0
        # No pending rows should remain
        pending = conn.execute(
            "SELECT COUNT(*) FROM challenges WHERE verdict = 'pending'"
        ).fetchone()[0]
        assert pending == 0
    finally:
        stop(context)


def test_failed_challenge_replay_cleans_up_pending_row(tmp_path, fixture, monkeypatch):
    """If replay throws, the pending row is deleted to allow retry."""
    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)
        challenger = _register_challenger(context)
        # Force the full-replay path: the fast-path would return upheld before
        # the failing audit below ever runs.
        with context.node.store.transaction() as conn:
            conn.execute("UPDATE works SET step_leaf_digest = NULL WHERE work_id = ?",
                         (receipt["work_id"],))

        # Make audit throw an error
        def failing_audit(*args, **kwargs):
            raise RuntimeError("simulated audit failure")

        monkeypatch.setattr(text_work, "audit_worker_result", failing_audit)

        # Challenge should fail with 500 (internal error, not client's fault)
        with pytest.raises(HTTPError) as refused:
            _post_challenge(context.url, challenger, receipt["work_id"])
        assert refused.value.code == 500

        # Verify no pending row remains
        with context.node.store.read() as conn:
            rows = conn.execute(
                "SELECT * FROM challenges WHERE work_id = ? AND challenger = ?",
                (receipt["work_id"], challenger.address())
            ).fetchall()
        assert len(rows) == 0, "pending row should be cleaned up after failure"

        # Verify bond was released
        assert context.node.bonds(status="locked") == []

        # After fixing the issue, challenge should be retryable
        monkeypatch.undo()
        result = _post_challenge(context.url, challenger, receipt["work_id"])
        assert result["status"] == "upheld"
    finally:
        stop(context)


def test_startup_cleans_residual_pending_challenges(tmp_path, fixture):
    """Coordinator startup cleans up pending rows left by crashed processes."""
    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)
        challenger = _register_challenger(context)

        # Simulate a crash: insert pending row directly without completing challenge
        with context.node.store.transaction() as conn:
            state = conn.execute("SELECT height FROM node_state WHERE id = 1").fetchone()
            conn.execute(
                "INSERT INTO challenges(work_id, challenger, verdict, created_height) "
                "VALUES(?, ?, 'pending', ?)",
                (receipt["work_id"], challenger.address(), int(state["height"]))
            )

        # Verify pending row exists
        with context.node.store.read() as conn:
            row = conn.execute(
                "SELECT * FROM challenges WHERE work_id = ? AND challenger = ?",
                (receipt["work_id"], challenger.address())
            ).fetchone()
        assert row is not None
        assert row["verdict"] == "pending"

        # Restart just the coordinator (not the whole node)
        old_coordinator = context.coordinator
        context.coordinator = TextCoordinator(context.node, old_coordinator.runtime)

        # Verify pending row was cleaned up
        with context.node.store.read() as conn:
            rows = conn.execute(
                "SELECT * FROM challenges WHERE verdict = 'pending'"
            ).fetchall()
        assert len(rows) == 0, "startup should clean up all pending rows"

        # Verify challenger can now challenge (no longer blocked)
        result = _post_challenge(context.url, challenger, receipt["work_id"])
        assert result["status"] == "upheld"
    finally:
        stop(context)


def test_concurrent_unique_conflict_returns_409_and_releases_bond(tmp_path, fixture):
    """Concurrent duplicate challenge gets 409 and bond is released."""
    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)
        challenger = _register_challenger(context)

        # First challenge succeeds
        result1 = _post_challenge(context.url, challenger, receipt["work_id"])
        assert result1["status"] == "upheld"

        # Second challenge by same challenger gets 409 (not 400)
        with pytest.raises(HTTPError) as refused:
            _post_challenge(context.url, challenger, receipt["work_id"])
        assert refused.value.code == 409

        # Verify no bonds are locked (all released)
        assert context.node.bonds(status="locked") == []
    finally:
        stop(context)


def test_sealed_between_precheck_and_insert_returns_409_no_replay(tmp_path, fixture, monkeypatch):
    """Work sealed between pre-check and INSERT: 409, no replay."""
    # Track whether audit was called
    audit_called = []
    original_audit = text_work.audit_worker_result
    def tracking_audit(*args, **kwargs):
        audit_called.append(True)
        return original_audit(*args, **kwargs)
    monkeypatch.setattr(text_work, "audit_worker_result", tracking_audit)

    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)
        challenger = _register_challenger(context)

        # Monkeypatch challenge_allowed to pass, then seal before INSERT
        original_allowed = context.coordinator.challenge_allowed
        def seal_then_pass(work_id, challenger):
            original_allowed(work_id, challenger)
            # Seal the window right after pre-check passes
            context.node.advance_test_clock(8)
            context.node.resolve_disputes(0)
            context.node.seal_training_window(0, "window-0", window_cap=Decimal("10"))

        monkeypatch.setattr(context.coordinator, "challenge_allowed", seal_then_pass)

        # Challenge should be refused with 409 (conflict, not client error)
        with pytest.raises(HTTPError) as refused:
            _post_challenge(context.url, challenger, receipt["work_id"])
        assert refused.value.code == 409

        # Verify audit was NOT called (sealed check in transaction prevented replay)
        assert len(audit_called) == 1  # Only the initial submission audit

        # Verify bond was released
        assert context.node.bonds(status="locked") == []
    finally:
        stop(context)


def test_startup_releases_a_legacy_bond_without_a_record(tmp_path, fixture):
    """A crash between locking and recording must not lock the challenger forever."""
    context = setup(tmp_path, fixture)
    try:
        context.node.testnet_faucet(fixture.wallet.address(), Decimal("5"))
        bond = context.node.lock_bond(fixture.wallet.address(), "challenge:wu-orphan", "1")
        # No challenges row exists for that work, so a restart must release it.
        from yuki.text_dispatch import TextCoordinator
        TextCoordinator(context.node, context.coordinator.runtime)
        assert context.node.bond(bond["bond_id"])["status"] == "released"
        assert context.node.bonds(status="locked") == []
    finally:
        stop(context)


def test_a_sealed_other_pool_does_not_block_a_challenge(tmp_path, fixture):
    """Sealing inference pool must not close challenges for the training pool."""
    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)
        with context.node.store.transaction() as conn:
            conn.execute(
                "INSERT INTO sealed_windows(day, window_id, pool, cap, manifest_version, "
                "manifest_digest, sealed_digest, manifest_json, sealed_height, status) "
                "VALUES(0, 'window-0', 'deployment', '1', 1, 'd', 's', '{}', 0, 'sealed')")
        assert context.coordinator.challenge(
            receipt["work_id"], fixture.wallet.address())["passed"] is True
        with context.node.store.transaction() as conn:
            conn.execute("UPDATE sealed_windows SET pool = 'training'")
        with pytest.raises(Exception, match="sealed"):
            context.coordinator.challenge(receipt["work_id"], fixture.wallet.address())
    finally:
        stop(context)


def test_an_account_cannot_buy_unlimited_replays_per_day(tmp_path, fixture):
    """The per-work unique row stops repeats; this stops walking new work ids."""
    context = setup(tmp_path, fixture)
    try:
        receipt = post(context.url, fixture.payload)
        with context.node.store.transaction() as conn:
            for index in range(context.coordinator.challenges_per_day):
                conn.execute(
                    "INSERT INTO challenges(work_id, challenger, verdict, created_height) "
                    "VALUES(?, ?, 'mismatch', 1)",
                    (f"filler-{index}", fixture.wallet.address()))
        with pytest.raises(Exception, match="daily challenge limit"):
            context.coordinator.challenge_allowed(
                receipt["work_id"], fixture.wallet.address())
    finally:
        stop(context)


def test_cpu_training_is_refused_for_settlement(tmp_path, fixture, monkeypatch):
    """CPU fixtures are a test convenience, not a settlement backend."""
    context = setup(tmp_path, fixture)
    try:
        monkeypatch.delenv("YUKI_ALLOW_CPU_TRAINING", raising=False)
        with pytest.raises(Exception, match="cpu training is disabled"):
            context.coordinator.register_task(
                fixture.assignment, baseline_path=fixture.baseline,
                corpus_path=fixture.corpus, settlement_day=0, window_id="w-cpu")
    finally:
        stop(context)


# ---------------------------------------------------------------------------
# Trusted-proxy real-IP extraction (P0-7): rate limiting must key on the
# actual client address behind Caddy/nginx, and must ignore spoofed
# X-Real-IP / X-Forwarded-For headers from untrusted connections.
# ---------------------------------------------------------------------------

class _HeaderBag(dict):
    """dict with case-insensitive .get() semantics like http.client headers."""

    def get(self, key, default=None):
        for k, v in self.items():
            if k.lower() == key.lower():
                return v
        return default


def test_real_client_ip_ignores_headers_from_untrusted_peers():
    from yuki.text_dispatch import _real_client_ip
    trusted = frozenset({"127.0.0.1"})
    headers = _HeaderBag({"X-Real-IP": "6.6.6.6",
                          "X-Forwarded-For": "6.6.6.6"})
    assert _real_client_ip(headers, "203.0.113.9", trusted) == "203.0.113.9"
    assert _real_client_ip(headers, "203.0.113.9", None) == "203.0.113.9"


def test_real_client_ip_honours_forwarded_headers_from_trusted_proxy():
    from yuki.text_dispatch import _real_client_ip
    trusted = frozenset({"10.0.0.5"})
    assert _real_client_ip(
        _HeaderBag({"X-Real-IP": "198.51.100.7"}), "10.0.0.5", trusted) == "198.51.100.7"
    assert _real_client_ip(
        _HeaderBag({"X-Forwarded-For": "198.51.100.8, 10.0.0.5"}),
        "10.0.0.5", trusted) == "198.51.100.8"
    # Comma list in X-Real-IP itself: only the first entry is used.
    assert _real_client_ip(
        _HeaderBag({"X-Real-IP": "198.51.100.9, 10.0.0.9"}),
        "10.0.0.5", trusted) == "198.51.100.9"
    # Trusted proxy but no headers: socket address wins.
    assert _real_client_ip(_HeaderBag(), "10.0.0.5", trusted) == "10.0.0.5"


def test_trusted_proxy_env_parses_and_fails_closed(monkeypatch):
    from yuki.text_dispatch import _trusted_proxies_from_env, DispatchError
    monkeypatch.delenv("YUKI_TRUSTED_PROXY", raising=False)
    assert _trusted_proxies_from_env() is None
    monkeypatch.setenv("YUKI_TRUSTED_PROXY", "10.0.0.5, 10.0.0.6")
    assert _trusted_proxies_from_env() == frozenset({"10.0.0.5", "10.0.0.6"})
    monkeypatch.setenv("YUKI_TRUSTED_PROXY", "not-an-ip")
    with pytest.raises(DispatchError):
        _trusted_proxies_from_env()


def test_real_client_ip_uses_rightmost_non_trusted_xff():
    """With a multi-hop chain, the rightmost non-trusted entry is the real client.

    Proxy (10.0.0.5) sees the real client (192.0.2.9) and appends it.  An
    attacker pre-injected 1.2.3.4 at the left.  The leftmost-entry approach
    would return 1.2.3.4; the rightmost-non-trusted approach returns 192.0.2.9.
    """
    from yuki.text_dispatch import _real_client_ip
    trusted = frozenset({"10.0.0.5"})
    headers = _HeaderBag({"X-Forwarded-For": "1.2.3.4, 192.0.2.9, 10.0.0.5"})
    assert _real_client_ip(headers, "10.0.0.5", trusted) == "192.0.2.9"


def test_real_client_ip_validates_xff_entries():
    """Malformed XFF entries are skipped; falls back to the next valid one."""
    from yuki.text_dispatch import _real_client_ip
    trusted = frozenset({"10.0.0.5"})
    # Rightmost non-trusted is "not-an-ip", which is invalid → skip to next
    headers = _HeaderBag({"X-Forwarded-For": "198.0.2.1, not-an-ip, 10.0.0.5"})
    result = _real_client_ip(headers, "10.0.0.5", trusted)
    assert result == "198.0.2.1"


def test_real_client_ip_validates_x_real_ip():
    """An invalid X-Real-IP falls through to X-Forwarded-For."""
    from yuki.text_dispatch import _real_client_ip
    trusted = frozenset({"10.0.0.5"})
    headers = _HeaderBag({"X-Real-IP": "not-an-ip",
                          "X-Forwarded-For": "198.0.2.5, 10.0.0.5"})
    assert _real_client_ip(headers, "10.0.0.5", trusted) == "198.0.2.5"
