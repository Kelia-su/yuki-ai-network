"""Run the single-host, loopback-only real training acceptance.

This harness deliberately drives the same command-line entry points an operator
uses:

* ``python -m yuki.text_lm train`` for a tiny bundled public-domain corpus;
* ``python -m yuki.node_cli`` for init/serve/register/status;
* ``python -m yuki.text_dispatch`` for the encrypted worker wallet and task;
* ``python -m yuki.miner`` for real CPU training, independent audit and receipt.

It creates fresh data under ``D:\\YukiRuntime\\local-training-acceptance`` (or
``--run-dir``), never contacts the Internet, never binds a LAN address, generates
ephemeral test-only wallets/passwords in memory, and writes ``acceptance.json``
only after every check passes.  Besides training and audit, it advances the
manual test clock, seals one fixed window, produces four confirmation blocks and
replays the saved result after sealing to check idempotence.  It is a local
acceptance harness, not a production deployment or a substitute for a two-hour
soak.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time
import traceback
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from yuki import fileio, text_lm  # noqa: E402  (local source tree)

DEFAULT_RUN_ROOT = Path(r"D:\YukiRuntime\local-training-acceptance")
CORPUS = ROOT / "tests" / "fixtures" / "alice_local_acceptance.txt"
NODE_PASSWORD_ENV = "YUKI_LOCAL_ACCEPT_NODE_PASSWORD"
WORKER_PASSWORD_ENV = "YUKI_LOCAL_ACCEPT_WORKER_PASSWORD"

MODEL_ARGS = [
    "--context", "16",
    "--n-layer", "1",
    "--n-head", "2",
    "--d-model", "16",
    "--d-ff", "32",
    "--batch", "8",
    "--eval-batch", "8",
    "--lr", "0.003",
    "--seed", "20261207",
]


class AcceptanceError(RuntimeError):
    """A local acceptance check failed; the message never contains a secret."""


def _environment(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(SRC) + (os.pathsep + existing if existing else "")
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    if extra:
        env.update(extra)
    return env


def _run(
    label: str,
    module_args: list[str],
    env: dict[str, str],
    logs: Path,
    *,
    timeout: float = 600.0,
) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-B", *module_args]
    proc = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    (logs / f"{label}.log").write_text(
        f"$ {' '.join(command)}\n\n[stdout]\n{proc.stdout}\n[stderr]\n{proc.stderr}\n",
        encoding="utf-8",
    )
    if proc.returncode != 0:
        raise AcceptanceError(
            f"{label} failed with exit {proc.returncode}; see logs/{label}.log: "
            f"{(proc.stderr or proc.stdout).strip()[-800:]}"
        )
    return proc


def _json_stdout(label: str, proc: subprocess.CompletedProcess[str]) -> dict:
    try:
        value = json.loads(proc.stdout)
    except ValueError as exc:
        raise AcceptanceError(f"{label} did not print a JSON object") from exc
    if not isinstance(value, dict):
        raise AcceptanceError(f"{label} did not print a JSON object")
    return value


def _start_server(
    data_dir: Path, logs: Path, tag: str, env: dict[str, str], *extra: str
) -> tuple[subprocess.Popen, object]:
    log_path = logs / f"serve-{tag}.log"
    handle = log_path.open("w", encoding="utf-8")
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    command = [
        sys.executable, "-B", "-m", "yuki.node_cli",
        "--data-dir", str(data_dir), "serve",
        "--password-env", NODE_PASSWORD_ENV, *extra,
    ]
    proc = subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdout=handle,
        stderr=subprocess.STDOUT,
        creationflags=flags,
    )
    return proc, handle


def _wait_server(
    proc: subprocess.Popen,
    handle,
    data_dir: Path,
    logs: Path,
    tag: str,
    *,
    timeout: float = 90.0,
) -> tuple[str, dict]:
    runtime_path = data_dir / "node-runtime.json"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            handle.flush()
            log = (logs / f"serve-{tag}.log").read_text(encoding="utf-8", errors="replace")
            raise AcceptanceError(
                f"serve-{tag} exited early with {proc.returncode}:\n{log[-1200:]}"
            )
        try:
            runtime = json.loads(fileio.read_text(runtime_path))
            base = f"http://{runtime['host']}:{runtime['port']}"
            with urlopen(base + "/health", timeout=3) as response:
                health = json.load(response)
            if isinstance(health, dict) and health.get("network") == "yuki-testnet":
                return base, runtime
        except (OSError, ValueError, KeyError, TypeError, URLError):
            pass
        time.sleep(0.25)
    raise AcceptanceError(f"serve-{tag} did not become healthy within {timeout:g}s")


def _stop_server(proc: subprocess.Popen, handle) -> None:
    try:
        if proc.poll() is None:
            if os.name == "nt":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
                raise AcceptanceError("serve did not stop after the stop signal")
    finally:
        handle.close()


def _status(data_dir: Path, env: dict[str, str], logs: Path, label: str) -> dict:
    proc = _run(
        label,
        ["-m", "yuki.node_cli", "--data-dir", str(data_dir), "status"],
        env,
        logs,
        timeout=60,
    )
    value = _json_stdout(label, proc)
    if not isinstance(value.get("node"), dict):
        raise AcceptanceError(f"{label} has no node status")
    return value


def _http_json(base: str, path: str) -> dict:
    with urlopen(base + path, timeout=10) as response:
        value = json.load(response)
    if not isinstance(value, dict):
        raise AcceptanceError(f"GET {path} did not return a JSON object")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    fileio.atomic_replace(temporary, path)


def run_acceptance(args) -> dict:
    run_dir = Path(args.run_dir).resolve() if args.run_dir else (
        DEFAULT_RUN_ROOT
        / ("local-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(3))
    )
    if run_dir.exists() and any(run_dir.iterdir()):
        raise AcceptanceError(f"run directory is not fresh: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    logs = run_dir / "logs"
    logs.mkdir()
    started = time.monotonic()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    corpus = run_dir / "corpus.txt"
    corpus.write_bytes(CORPUS.read_bytes())
    corpus_sha = _sha256(corpus)

    node_dir = run_dir / "node"
    miner_dir = run_dir / "miner"
    baseline = run_dir / "baseline.pt"
    baseline_report_path = run_dir / "baseline.report.json"
    wallet = run_dir / "worker.yukibak"
    assignment_path = run_dir / "assignment.json"

    env = _environment({
        NODE_PASSWORD_ENV: secrets.token_urlsafe(24),
        WORKER_PASSWORD_ENV: secrets.token_urlsafe(24),
    })

    baseline_train = _run(
        "01-text-lm-train",
        [
            "-m", "yuki.text_lm", "train",
            "--corpus", str(corpus),
            "--checkpoint", str(baseline),
            "--report", str(baseline_report_path),
            "--steps", str(args.baseline_steps),
            "--device", "cpu",
            *MODEL_ARGS,
        ],
        env,
        logs,
        timeout=args.train_timeout,
    )
    baseline_report = json.loads(baseline_report_path.read_text(encoding="utf-8"))
    baseline_metrics = baseline_report["metrics"]
    for split in ("train", "validation", "test"):
        loss = baseline_metrics[split]["loss"]
        if not isinstance(loss, (int, float)) or not (loss == loss and abs(loss) != float("inf")):
            raise AcceptanceError(f"baseline {split} loss is not finite")
    baseline_sha = text_lm.checkpoint_sha256(baseline)

    init_wallet = _json_stdout(
        "02-worker-init-wallet",
        _run(
            "02-worker-init-wallet",
            [
                "-m", "yuki.text_dispatch", "init-wallet",
                "--wallet", str(wallet),
                "--account", "local-text-worker",
                "--network", "yuki-testnet",
                "--password-env", WORKER_PASSWORD_ENV,
            ],
            env,
            logs,
            timeout=120,
        ),
    )
    worker_address = init_wallet["address"]
    if not isinstance(worker_address, str) or len(worker_address) != 64:
        raise AcceptanceError("worker init did not print a 32-byte public address")

    treasury_wallet = run_dir / "treasury.yukibak"
    init_treasury = _json_stdout(
        "03-treasury-init-wallet",
        _run(
            "03-treasury-init-wallet",
            [
                "-m", "yuki.text_dispatch", "init-wallet",
                "--wallet", str(treasury_wallet),
                "--account", "local-treasury",
                "--network", "yuki-testnet",
                "--password-env", WORKER_PASSWORD_ENV,
            ],
            env,
            logs,
            timeout=120,
        ),
    )
    treasury_address = init_treasury["address"]
    if not isinstance(treasury_address, str) or len(treasury_address) != 64:
        raise AcceptanceError("treasury init did not print a 32-byte public address")

    _run(
        "04-node-init",
        [
            "-m", "yuki.node_cli", "--data-dir", str(node_dir),
            "init", "--network", "yuki-testnet",
            "--wallet-account", "local-producer",
            "--treasury", treasury_address,
            "--window-cap", "10",
            "--password-env", NODE_PASSWORD_ENV,
        ],
        env,
        logs,
        timeout=120,
    )

    serve, handle = _start_server(node_dir, logs, "register", env)
    try:
        base, _runtime = _wait_server(serve, handle, node_dir, logs, "register")
        registered = _json_stdout(
            "05-worker-register",
            _run(
                "05-worker-register",
                [
                    "-m", "yuki.text_dispatch", "register-wallet",
                    "--wallet", str(wallet),
                    "--url", base,
                    "--password-env", WORKER_PASSWORD_ENV,
                ],
                env,
                logs,
                timeout=60,
            ),
        )
        if registered.get("address") != worker_address:
            raise AcceptanceError("registered worker address differs from the wallet")
        registered_treasury = _json_stdout(
            "06-treasury-register",
            _run(
                "06-treasury-register",
                [
                    "-m", "yuki.text_dispatch", "register-wallet",
                    "--wallet", str(treasury_wallet),
                    "--url", base,
                    "--password-env", WORKER_PASSWORD_ENV,
                ],
                env,
                logs,
                timeout=60,
            ),
        )
        if registered_treasury.get("address") != treasury_address:
            raise AcceptanceError("registered treasury address differs from the wallet")
    finally:
        _stop_server(serve, handle)

    make_task = _json_stdout(
        "07-make-task",
        _run(
            "07-make-task",
            [
                "-m", "yuki.text_dispatch", "make-task",
                "--baseline", str(baseline),
                "--corpus", str(corpus),
                "--account", worker_address,
                "--steps", str(args.assignment_steps),
                "--task-id", f"local-acceptance-{stamp}",
                "--out", str(assignment_path),
            ],
            env,
            logs,
            timeout=120,
        ),
    )
    assignment = json.loads(assignment_path.read_text(encoding="utf-8"))
    assignment_digest = make_task["assignment_digest"]
    if assignment.get("assignment_digest") is not None:
        raise AcceptanceError("assignment descriptor unexpectedly contains a digest field")
    work_units = int(make_task["work_units"])
    if int(assignment["work_units"]) != work_units:
        raise AcceptanceError("make-task stdout and descriptor disagree on targets")
    if int(assignment["start_step"]) != int(baseline_report["run"]["total_steps"]):
        raise AcceptanceError("assignment does not start at the baseline checkpoint step")

    registered_task = _json_stdout(
        "08-register-task",
        _run(
            "08-register-task",
            [
                "-m", "yuki.node_cli", "--data-dir", str(node_dir),
                "register-text-task",
                "--assignment", str(assignment_path),
                "--baseline", str(baseline),
                "--corpus", str(corpus),
                "--day", "0",
                "--window-id", "local-window",
                "--password-env", NODE_PASSWORD_ENV,
            ],
            env,
            logs,
            timeout=120,
        ),
    )
    if registered_task.get("assignment_digest") != assignment_digest:
        raise AcceptanceError("node registration returned a different assignment digest")

    def miner_args(base: str, max_seconds: float) -> list[str]:
        return [
            "-m", "yuki.miner",
            "-o", base,
            "--wallet", str(wallet),
            "--password-env", WORKER_PASSWORD_ENV,
            "-u", worker_address,
            "--workdir", str(miner_dir),
            "-t", "1",
            "--max-jobs", "1",
            "--max-seconds", str(max_seconds),
            "--status-interval", "2",
            "--retry-pause", "0.5",
        ]

    serve, handle = _start_server(node_dir, logs, "text-first", env, "--text-dispatch")
    first_miner = None
    try:
        base, runtime = _wait_server(serve, handle, node_dir, logs, "text-first")
        if runtime.get("text_dispatch") is not True:
            raise AcceptanceError("serve did not report the text-dispatch mode")
        first_miner = _run(
            "09-miner-first",
            miner_args(base, args.miner_timeout),
            env,
            logs,
            timeout=args.miner_timeout + 60,
        )
        status_before = _status(node_dir, env, logs, "10-status-first")
        if int(status_before["node"].get("works", -1)) != 1:
            raise AcceptanceError("the node did not commit exactly one audited work item")
    finally:
        _stop_server(serve, handle)

    receipt_path = miner_dir / assignment_digest / "receipt.json"
    if not receipt_path.is_file():
        raise AcceptanceError("the miner did not retain a receipt")
    receipt = json.loads(fileio.read_text(receipt_path))
    if receipt.get("status") != "audited_pass":
        raise AcceptanceError("the miner receipt is not an audited pass")
    if int(receipt.get("weight", -1)) != work_units:
        raise AcceptanceError("the miner receipt weight differs from assignment targets")
    checkpoint_sha = receipt.get("checkpoint_sha256", "")
    accepted_checkpoint = node_dir / "text-dispatch" / "accepted" / checkpoint_sha
    if not accepted_checkpoint.is_file():
        raise AcceptanceError("the coordinator did not archive the accepted checkpoint")
    if text_lm.checkpoint_sha256(accepted_checkpoint) != checkpoint_sha:
        raise AcceptanceError("the archived checkpoint digest does not match the receipt")
    loaded = text_lm.load_checkpoint(accepted_checkpoint, expected_corpus_sha256=corpus_sha)
    if loaded.step != int(assignment["end_step"]):
        raise AcceptanceError("the accepted checkpoint did not advance to the assignment end step")

    eval_proc = _run(
        "11-text-lm-eval",
        [
            "-m", "yuki.text_lm", "eval",
            "--corpus", str(corpus),
            "--checkpoint", str(accepted_checkpoint),
            "--split", "all",
            "--device", "cpu",
        ],
        env,
        logs,
        timeout=args.train_timeout,
    )
    held_out = _json_stdout("11-text-lm-eval", eval_proc)
    for split in ("train", "val", "test"):
        loss = held_out[split]["loss"]
        if not isinstance(loss, (int, float)) or not (loss == loss and abs(loss) != float("inf")):
            raise AcceptanceError(f"held-out {split} loss is not finite")

    # Settlement is deliberately performed through the same local management
    # CLI while the server is stopped: advance the manual test clock past the
    # appeal window, resolve the day, seal the fixed window, then confirm with
    # four blocks.
    advance = _json_stdout(
        "12-advance-test-clock",
        _run(
            "12-advance-test-clock",
            ["-m", "yuki.node_cli", "--data-dir", str(node_dir),
             "advance-test-clock", "--day", "8", "--password-env", NODE_PASSWORD_ENV],
            env, logs, timeout=120,
        ),
    )
    resolved = _json_stdout(
        "13-resolve-disputes",
        _run(
            "13-resolve-disputes",
            ["-m", "yuki.node_cli", "--data-dir", str(node_dir),
             "resolve-disputes", "--day", "0", "--password-env", NODE_PASSWORD_ENV],
            env, logs, timeout=120,
        ),
    )
    sealed = _json_stdout(
        "14-seal-window",
        _run(
            "14-seal-window",
            ["-m", "yuki.node_cli", "--data-dir", str(node_dir),
             "seal-window", "--day", "0", "--window-id", "local-window",
             "--window-cap", "10", "--password-env", NODE_PASSWORD_ENV],
            env, logs, timeout=120,
        ),
    )
    blocks = []
    for index in range(1, 5):
        blocks.append(_json_stdout(
            f"15-produce-block-{index}",
            _run(
                f"15-produce-block-{index}",
                ["-m", "yuki.node_cli", "--data-dir", str(node_dir),
                 "produce-block", "--password-env", NODE_PASSWORD_ENV],
                env, logs, timeout=120,
            ),
        ))

    serve, handle = _start_server(node_dir, logs, "text-settlement", env, "--text-dispatch")
    try:
        base, _runtime = _wait_server(serve, handle, node_dir, logs, "text-settlement")
        status_settlement = _status(node_dir, env, logs, "16-status-settlement")
        if int(status_settlement["node"].get("height", -1)) != 4:
            raise AcceptanceError("four produced blocks were not reflected in node height")
        worker_account = _http_json(base, "/account/" + worker_address)
        treasury_account = _http_json(base, "/account/" + treasury_address)
        if Decimal(worker_account["balance"]) != Decimal("9.9"):
            raise AcceptanceError(
                f"worker balance is {worker_account['balance']}, expected 9.9"
            )
        if Decimal(treasury_account["balance"]) != Decimal("0.1"):
            raise AcceptanceError(
                f"treasury balance is {treasury_account['balance']}, expected 0.1"
            )
        worker_output = miner_dir / assignment_digest
        training_before = sorted(path.name for path in worker_output.glob("training-*"))
        retry_proc = _run(
            "17-worker-retry-after-settlement",
            [
                "-m", "yuki.text_dispatch",
                "--url", base,
                "--assignment", assignment_digest,
                "--wallet", str(wallet),
                "--out", str(worker_output),
                "--password-env", WORKER_PASSWORD_ENV,
            ],
            env, logs, timeout=args.miner_timeout,
        )
        retry_receipt = _json_stdout("17-worker-retry-after-settlement", retry_proc)
        if retry_receipt != receipt:
            raise AcceptanceError("replayed result after sealing returned a different receipt")
        training_after = sorted(path.name for path in worker_output.glob("training-*"))
        if training_after != training_before:
            raise AcceptanceError("replayed result retrained instead of reusing the saved result")
        status_retry = _status(node_dir, env, logs, "18-status-after-retry")
        if int(status_retry["node"].get("works", -1)) != 1:
            raise AcceptanceError("replayed result after sealing duplicated work")
    finally:
        _stop_server(serve, handle)

    serve, handle = _start_server(node_dir, logs, "text-restart", env, "--text-dispatch")
    second_miner = None
    try:
        base, runtime = _wait_server(serve, handle, node_dir, logs, "text-restart")
        status_after = _status(node_dir, env, logs, "19-status-after-restart")
        if int(status_after["node"].get("works", -1)) != 1:
            raise AcceptanceError("restart changed the committed work count")
        second_miner = _run(
            "20-miner-after-restart",
            miner_args(base, 8),
            env,
            logs,
            timeout=90,
        )
        status_final = _status(node_dir, env, logs, "21-status-final")
        if int(status_final["node"].get("works", -1)) != 1:
            raise AcceptanceError("a restarted miner committed duplicate work")
    finally:
        _stop_server(serve, handle)

    receipts = sorted(miner_dir.glob("*/receipt.json"))
    if len(receipts) != 1:
        raise AcceptanceError(f"expected one miner receipt, found {len(receipts)}")
    state_path = miner_dir / "miner-state.json"
    miner_state = json.loads(fileio.read_text(state_path)) if state_path.is_file() else {}

    elapsed = time.monotonic() - started
    return {
        "status": "passed",
        "scope": "local-loopback-single-host",
        "production": False,
        "run_dir": str(run_dir),
        "started_at": stamp,
        "elapsed_seconds": round(elapsed, 3),
        "environment": {
            "python": sys.version.split()[0],
            "torch": __import__("torch").__version__,
            "numpy": __import__("numpy").__version__,
            "device": "cpu",
            "threads": 1,
        },
        "corpus": {
            "source": str(CORPUS.relative_to(ROOT)),
            "bytes": len(corpus.read_bytes()),
            "sha256": corpus_sha,
            "license": "public domain (Alice in Wonderland, 1865)",
        },
        "baseline": {
            "checkpoint_sha256": baseline_sha,
            "steps": int(baseline_report["run"]["total_steps"]),
            "effective_tokens": int(baseline_report["run"]["effective_tokens_total"]),
            "metrics": {
                "train": baseline_metrics["train"]["loss"],
                "validation": baseline_metrics["validation"]["loss"],
                "test": baseline_metrics["test"]["loss"],
            },
        },
        "assignment": {
            "digest": assignment_digest,
            "start_step": int(assignment["start_step"]),
            "end_step": int(assignment["end_step"]),
            "work_units": work_units,
        },
        "settlement": {
            "clock": advance,
            "disputes": resolved,
            "window": {
                "window_id": sealed.get("window_id"),
                "cap": sealed.get("cap"),
                "manifest_digest": sealed.get("manifest_digest"),
                "sealed_digest": sealed.get("sealed_digest"),
                "treasury": sealed.get("treasury"),
            },
            "blocks": [
                {
                    "height": block.get("height"),
                    "hash": block.get("hash"),
                    "reward_ids": block.get("reward_ids"),
                }
                for block in blocks
            ],
            "height": int(status_settlement["node"].get("height", 0)),
            "worker_account": worker_account,
            "treasury_account": treasury_account,
            "expected_worker_balance": "9.9",
            "expected_treasury_balance": "0.1",
            "balances_match": True,
            "repeated_result": {
                "receipt_equal": retry_receipt == receipt,
                "receipt": retry_receipt,
                "works_after": int(status_retry["node"].get("works", 0)),
                "reused_saved_result": True,
                "training_directories": training_after,
            },
        },
        "node": {
            "registered_worker": worker_address,
            "registered_treasury": treasury_address,
            "works_before_restart": int(status_before["node"]["works"]),
            "works_after_restart": int(status_after["node"]["works"]),
            "works_after_second_miner": int(status_final["node"]["works"]),
            "height": int(status_final["node"].get("height", 0)),
            "height_after_settlement": int(status_settlement["node"].get("height", 0)),
            "restarted": True,
        },
        "miner": {
            "first_exit": first_miner.returncode,
            "second_exit": second_miner.returncode,
            "receipt_path": str(receipt_path.relative_to(run_dir)),
            "receipt": receipt,
            "receipt_count": len(receipts),
            "state": miner_state,
            "duplicate_work": False,
        },
        "checkpoint": {
            "accepted_path": str(accepted_checkpoint.relative_to(run_dir)),
            "sha256": checkpoint_sha,
            "step": loaded.step,
            "recent_losses": list(loaded.payload.get("recent_losses", [])),
        },
        "held_out": {
            "train": held_out["train"],
            "val": held_out["val"],
            "test": held_out["test"],
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default=None, help="fresh absolute local run directory")
    parser.add_argument("--baseline-steps", type=int, default=6)
    parser.add_argument("--assignment-steps", type=int, default=4)
    parser.add_argument("--miner-timeout", type=float, default=600.0)
    parser.add_argument("--train-timeout", type=float, default=600.0)
    args = parser.parse_args(argv)
    if args.baseline_steps < 1 or args.assignment_steps < 1:
        parser.error("step counts must be positive")
    if args.run_dir is None:
        args.run_dir = str(
            DEFAULT_RUN_ROOT
            / ("local-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(3))
        )
    run_dir = Path(args.run_dir).resolve()
    try:
        report = run_acceptance(args)
    except BaseException as exc:
        failure_dir = run_dir
        try:
            failure_dir.mkdir(parents=True, exist_ok=True)
            _write_json(
                failure_dir / "failure.json",
                {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                },
            )
        except OSError:
            pass
        print(f"local training acceptance failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(f"failure evidence: {failure_dir}", file=sys.stderr)
        return 1
    output = Path(report["run_dir"]) / "acceptance.json"
    _write_json(output, report)
    print(json.dumps({
        "status": report["status"],
        "scope": report["scope"],
        "run_dir": report["run_dir"],
        "acceptance": str(output),
        "assignment_digest": report["assignment"]["digest"],
        "work_units": report["assignment"]["work_units"],
        "worker_balance": report["settlement"]["worker_account"]["balance"],
        "treasury_balance": report["settlement"]["treasury_account"]["balance"],
        "height": report["settlement"]["height"],
        "repeated_receipt_equal": report["settlement"]["repeated_result"]["receipt_equal"],
        "works_after_restart": report["node"]["works_after_restart"],
        "val_loss": report["held_out"]["val"]["loss"],
        "test_loss": report["held_out"]["test"]["loss"],
        "elapsed_seconds": report["elapsed_seconds"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
