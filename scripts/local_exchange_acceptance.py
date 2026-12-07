"""Single-host, loopback-only local exchange integration acceptance script.

Exercises the public native testnet RPC and durable ``ExchangeSandbox`` APIs
available today using temporary local test wallets and valueless test YUKI:

* external hybrid signing (Ed25519 + ML-DSA-44) for registration and transfers;
* deposit confirmation progression (pending -> 4 confirmations -> credited);
* withdrawal outbox durability, restart idempotency and confirmation tracking;
* controlled local block rollback (``rollback_to``) revoking confirmations,
  plus safe exact-bytes replay and re-confirmation;
* chain-identity pinning refusal if a different node binds the same port;
* final balance and supply reconciliation across restart.

No real exchange, mainnet, LAN/SSH listener or external network is touched.
All runtime artifacts are written to a fresh directory under
``D:\\YukiRuntime\\local-exchange-acceptance`` (or ``--run-dir``).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import platform
import socket
import sys
import threading
import time
import traceback
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from yuki import CHAIN_ID, SIGNATURE_SUITE, canonical, units  # noqa: E402
from yuki.accounts import TransferEnvelope, registration_message  # noqa: E402
from yuki.crypto.hybrid import HybridKeyPair  # noqa: E402
from yuki.exchange_sandbox import ExchangeSandbox  # noqa: E402
from yuki.fileio import atomic_replace  # noqa: E402
from yuki.native_node import NativeNode  # noqa: E402
from yuki.native_rpc import make_server  # noqa: E402
from yuki.node_store import validate_database_path  # noqa: E402

DEFAULT_RUN_ROOT = Path(r"D:\YukiRuntime\local-exchange-acceptance")
CONFIRMATION_THRESHOLD = 4


class ExchangeAcceptanceError(RuntimeError):
    """Raised when a local exchange acceptance assertion fails."""


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    try:
        atomic_replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _http_call(base: str, path: str, payload: dict | None = None) -> dict:
    request = Request(
        base + path,
        data=None if payload is None else json.dumps(payload, sort_keys=True).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=10) as response:
        return json.load(response)


def _register_over_rpc(base: str, key: HybridKeyPair, *, network: str, height: int) -> bytes:
    message = registration_message(
        key.public_key,
        network=network,
        suite=SIGNATURE_SUITE,
        activation_height=height,
    )
    proof = key.sign(message, ctx=canonical.MLDSA_CTX_POP)
    reply = _http_call(
        base,
        "/register",
        {
            "public_key": key.public_key.to_bytes().hex(),
            "proof": proof.to_bytes().hex(),
        },
    )
    return bytes.fromhex(reply["address"])


def _sign_transfer(
    key: HybridKeyPair,
    *,
    sender: bytes,
    recipient: bytes,
    amount: Decimal,
    fee: Decimal,
    nonce: int,
    expiry_height: int = 1000,
) -> tuple[TransferEnvelope, dict[str, str]]:
    envelope = TransferEnvelope(
        sender=sender,
        recipient=recipient,
        amount=amount,
        fee=fee,
        nonce=nonce,
        expiry_height=expiry_height,
        key_version=1,
        chain_id=CHAIN_ID,
    )
    signature = key.sign(envelope.signing_message(), ctx=envelope.signing_ctx())
    payload = {
        "envelope": envelope.to_bytes().hex(),
        "signature": signature.to_bytes().hex(),
    }
    return envelope, payload


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ExchangeAcceptanceError(message)


def _withdrawal_summary(row: dict) -> dict:
    payload_text = str(row.get("payload", ""))
    return {
        "request_id": row["request_id"],
        "txid": row["txid"],
        "state": row["state"],
        "block_hash": row["block_hash"],
        "confirmations": row["confirmations"],
        "payload_sha256": hashlib.sha256(payload_text.encode("utf-8")).hexdigest(),
    }


def run_acceptance(run_dir: Path) -> dict:
    validated = validate_database_path(run_dir / "node.db").parent
    if validated.exists() and any(validated.iterdir()):
        raise ExchangeAcceptanceError(f"run directory must be empty: {validated}")
    validated.mkdir(parents=True, exist_ok=True)

    started_utc = _utc()
    started_mono = time.monotonic()

    producer_key = HybridKeyPair.generate()
    other_producer_key = HybridKeyPair.generate()
    hot_key = HybridKeyPair.generate()
    deposit_customer_key = HybridKeyPair.generate()
    withdraw_customer_key = HybridKeyPair.generate()

    node_db = validated / "node.db"
    other_db = validated / "other-node.db"
    sandbox_db = validated / "exchange-sandbox.db"

    node = NativeNode(node_db, network="yuki-testnet", producer_key=producer_key)
    other_node = NativeNode(other_db, network="yuki-testnet", producer_key=other_producer_key)
    server = make_server(node, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"

    sandbox: ExchangeSandbox | None = None
    try:
        # 1. Verify RPC health and register disposable accounts over loopback HTTP.
        health = _http_call(base, "/health")
        _check(health["network"] == "yuki-testnet" and health["production"] is False, "unexpected /health")

        hot = _register_over_rpc(base, hot_key, network=node.network, height=health["height"])
        customer_in = _register_over_rpc(base, deposit_customer_key, network=node.network, height=health["height"])
        customer_out = _register_over_rpc(base, withdraw_customer_key, network=node.network, height=health["height"])

        # Test-only local funding (not exposed over RPC).
        try:
            _http_call(base, "/faucet", {"amount": "1"})
        except HTTPError as exc:
            _check(exc.code == 404, f"expected 404 on /faucet, got {exc.code}")
        else:
            raise ExchangeAcceptanceError("RPC unexpectedly exposed /faucet")

        faucet_in = Decimal("20")
        faucet_hot = Decimal("50")
        node.testnet_faucet(customer_in, faucet_in)
        node.testnet_faucet(hot, faucet_hot)
        anchor_block = node.produce_block()  # height 1 snapshot containing accounts + funding
        _check(anchor_block["height"] == 1, "expected anchor height 1")

        sandbox = ExchangeSandbox(sandbox_db, base, confirmations=CONFIRMATION_THRESHOLD)

        # 2. Deposit flow: customer_in -> exchange hot wallet (4-block confirmation).
        deposit_amount = Decimal("12.5")
        deposit_fee = Decimal("0.01")
        _, deposit_signed = _sign_transfer(
            deposit_customer_key,
            sender=customer_in,
            recipient=hot,
            amount=deposit_amount,
            fee=deposit_fee,
            nonce=0,
        )
        deposit_receipt = _http_call(base, "/transfer", deposit_signed)
        deposit_txid = deposit_receipt["txid"]

        dep_unmined = sandbox.observe_deposit(deposit_txid, hot.hex())
        _check(dep_unmined["state"] == "pending" and dep_unmined["confirmations"] == 0,
               f"unmined deposit must stay pending: {dep_unmined}")

        deposit_progression = [
            {"stage": "unmined", "state": dep_unmined["state"], "confirmations": dep_unmined["confirmations"]}
        ]
        for step in range(1, CONFIRMATION_THRESHOLD + 1):
            node.produce_block()
            obs = sandbox.observe_deposit(deposit_txid, hot.hex())
            expected_state = "credited" if step >= CONFIRMATION_THRESHOLD else "pending"
            _check(
                obs["state"] == expected_state and obs["confirmations"] == step,
                f"deposit step {step} mismatch: {obs}",
            )
            deposit_progression.append(
                {
                    "stage": f"block+{step}",
                    "state": obs["state"],
                    "confirmations": obs["confirmations"],
                    "block_hash": obs["block_hash"],
                }
            )
        dep_idempotent = sandbox.observe_deposit(deposit_txid, hot.hex())
        _check(dep_idempotent["state"] == "credited", "re-observing credited deposit regressed")
        _check(
            sandbox.db.execute("SELECT COUNT(*) FROM deposits").fetchone()[0] == 1,
            "duplicate deposit rows created",
        )
        deposit_confirmed_height = node.status()["height"]  # height 5

        # 3. Withdrawal flow: exchange hot -> customer_out (outbox, restart retry, 4-block confirm).
        withdraw_amount = Decimal("7.25")
        withdraw_fee = Decimal("0.01")
        _, withdraw_signed = _sign_transfer(
            hot_key,
            sender=hot,
            recipient=customer_out,
            amount=withdraw_amount,
            fee=withdraw_fee,
            nonce=0,
        )
        _, conflicting_signed = _sign_transfer(
            hot_key,
            sender=hot,
            recipient=customer_out,
            amount=Decimal("1"),
            fee=Decimal("0"),
            nonce=0,
        )
        request_id = "wd-local-accept-1"
        withdraw_txid = sandbox.enqueue_withdrawal(
            request_id, withdraw_signed["envelope"], withdraw_signed["signature"]
        )
        _check(
            sandbox.observe_withdrawal(request_id)["state"] == "queued",
            "newly enqueued withdrawal must be queued",
        )
        try:
            sandbox.enqueue_withdrawal(
                request_id, conflicting_signed["envelope"], conflicting_signed["signature"]
            )
        except ValueError:
            conflicting_request_rejected = True
        else:
            raise ExchangeAcceptanceError("conflicting bytes under same request_id were accepted")

        wd_receipt_1 = sandbox.broadcast(request_id)
        _check(wd_receipt_1["txid"] == withdraw_txid, "broadcast txid mismatch")
        _check(
            sandbox.observe_withdrawal(request_id)["state"] == "accepted",
            "broadcast withdrawal should be accepted before mining",
        )

        # Simulate sandbox process restart + idempotent exact-bytes retry.
        sandbox.close()
        sandbox = ExchangeSandbox(sandbox_db, base, confirmations=CONFIRMATION_THRESHOLD)
        wd_receipt_retry = sandbox.broadcast(request_id)
        _check(wd_receipt_retry == wd_receipt_1, "withdrawal retry returned different receipt")

        withdrawal_progression = [{"stage": "accepted", "state": "accepted", "confirmations": 0}]
        for step in range(1, CONFIRMATION_THRESHOLD + 1):
            node.produce_block()
            obs = sandbox.observe_withdrawal(request_id)
            expected_state = "confirmed" if step >= CONFIRMATION_THRESHOLD else "included"
            _check(
                obs["state"] == expected_state and obs["confirmations"] == step,
                f"withdrawal step {step} mismatch: {obs}",
            )
            withdrawal_progression.append(
                {
                    "stage": f"block+{step}",
                    "state": obs["state"],
                    "confirmations": obs["confirmations"],
                    "block_hash": obs["block_hash"],
                }
            )
        # Re-broadcasting an already-confirmed withdrawal must not regress its state.
        sandbox.broadcast(request_id)
        _check(
            sandbox.observe_withdrawal(request_id)["state"] == "confirmed",
            "post-confirmation retry regressed withdrawal state",
        )
        pre_rollback_block_hash = sandbox.observe_withdrawal(request_id)["block_hash"]

        # 4a. Partial rollback to height 5 (reverts withdrawal, preserves confirmed deposit).
        rb_partial = node.rollback_to(deposit_confirmed_height)
        dep_after_partial = sandbox.observe_deposit(deposit_txid, hot.hex())
        wd_after_partial = sandbox.observe_withdrawal(request_id)
        _check(
            dep_after_partial["state"] == "credited" and dep_after_partial["confirmations"] == CONFIRMATION_THRESHOLD,
            f"deposit should remain credited after partial rollback: {dep_after_partial}",
        )
        _check(
            wd_after_partial["state"] == "reverted" and wd_after_partial["confirmations"] == 0,
            f"withdrawal should revert after partial rollback: {wd_after_partial}",
        )
        _check(node.account(customer_out).balance == units.ZERO, "reverted withdrawal recipient still had balance")

        # Exact-bytes replay after partial rollback.
        replay_partial = sandbox.broadcast(request_id)
        _check(replay_partial["txid"] == withdraw_txid, "replay txid changed")
        for _ in range(CONFIRMATION_THRESHOLD):
            node.produce_block()
        wd_reconfirmed_partial = sandbox.observe_withdrawal(request_id)
        _check(
            wd_reconfirmed_partial["state"] == "confirmed"
            and wd_reconfirmed_partial["confirmations"] == CONFIRMATION_THRESHOLD,
            f"withdrawal failed to re-confirm after partial rollback: {wd_reconfirmed_partial}",
        )

        # 4b. Full rollback to height 1 (reverts BOTH deposit and withdrawal).
        rb_deep = node.rollback_to(1)
        dep_after_deep = sandbox.observe_deposit(deposit_txid, hot.hex())
        wd_after_deep = sandbox.observe_withdrawal(request_id)
        _check(
            dep_after_deep["state"] == "reverted" and dep_after_deep["confirmations"] == 0,
            f"deposit should revert after deep rollback: {dep_after_deep}",
        )
        _check(
            wd_after_deep["state"] == "reverted" and wd_after_deep["confirmations"] == 0,
            f"withdrawal should revert after deep rollback: {wd_after_deep}",
        )
        _check(
            node.account(customer_in).balance == faucet_in
            and node.account(hot).balance == faucet_hot
            and node.account(customer_out).balance == units.ZERO,
            "deep rollback did not restore pre-transfer balances",
        )

        # Replay both original signed transfers and confirm over 4 new blocks.
        _check(
            _http_call(base, "/transfer", deposit_signed)["txid"] == deposit_txid,
            "deposit replay txid mismatch",
        )
        _check(
            sandbox.broadcast(request_id)["txid"] == withdraw_txid,
            "withdrawal deep replay txid mismatch",
        )
        for _ in range(CONFIRMATION_THRESHOLD):
            node.produce_block()
        dep_final = sandbox.observe_deposit(deposit_txid, hot.hex())
        wd_final = sandbox.observe_withdrawal(request_id)
        _check(dep_final["state"] == "credited" and dep_final["confirmations"] == CONFIRMATION_THRESHOLD,
               f"deposit did not re-confirm after deep rollback: {dep_final}")
        _check(wd_final["state"] == "confirmed" and wd_final["confirmations"] == CONFIRMATION_THRESHOLD,
               f"withdrawal did not re-confirm after deep rollback: {wd_final}")

        # 5. Chain-identity pin check: a different chain on the same loopback port must be rejected.
        before_withdrawals = [dict(r) for r in sandbox.db.execute("SELECT * FROM withdrawals").fetchall()]
        before_deposits = [dict(r) for r in sandbox.db.execute("SELECT * FROM deposits").fetchall()]
        server.node = other_node
        identity_checks = {}
        for name, fn in (
            ("observe_deposit", lambda: sandbox.observe_deposit(deposit_txid, hot.hex())),
            ("observe_withdrawal", lambda: sandbox.observe_withdrawal(request_id)),
            ("broadcast", lambda: sandbox.broadcast(request_id)),
        ):
            try:
                fn()
            except ValueError as exc:
                _check("identity changed" in str(exc), f"unexpected error for {name}: {exc}")
                identity_checks[name] = "rejected_identity_mismatch"
            else:
                raise ExchangeAcceptanceError(f"{name} did not reject swapped chain identity")
        after_withdrawals = [dict(r) for r in sandbox.db.execute("SELECT * FROM withdrawals").fetchall()]
        after_deposits = [dict(r) for r in sandbox.db.execute("SELECT * FROM deposits").fetchall()]
        _check(
            before_withdrawals == after_withdrawals and before_deposits == after_deposits,
            "sandbox DB mutated on rejected chain-identity mismatch",
        )
        server.node = node

        # 6. Verify RPC views, final balances and supply reconciliation.
        expected_in = faucet_in - deposit_amount - deposit_fee  # 7.49
        expected_hot = faucet_hot + deposit_amount - withdraw_amount - withdraw_fee  # 55.24
        expected_out = withdraw_amount  # 7.25
        expected_fees = deposit_fee + withdraw_fee  # 0.02

        rpc_balances = {
            "customer_deposit": _http_call(base, "/account/" + customer_in.hex()),
            "exchange_hot": _http_call(base, "/account/" + hot.hex()),
            "customer_withdraw": _http_call(base, "/account/" + customer_out.hex()),
        }
        _check(Decimal(rpc_balances["customer_deposit"]["balance"]) == expected_in, "customer_in RPC balance mismatch")
        _check(Decimal(rpc_balances["exchange_hot"]["balance"]) == expected_hot, "hot RPC balance mismatch")
        _check(Decimal(rpc_balances["customer_withdraw"]["balance"]) == expected_out, "customer_out RPC balance mismatch")
        reconcile_live = node.reconcile()
        _check(reconcile_live["reconciled"] is True, f"live reconcile failed: {reconcile_live}")
        if "mint_sources_reconciled" in reconcile_live:
            _check(
                reconcile_live["mint_sources_reconciled"] is True,
                f"mint_sources_reconciled failed: {reconcile_live}",
            )
        _check(Decimal(reconcile_live["fees_collected"]) == expected_fees, "fees_collected mismatch")
        _check(Decimal(reconcile_live["total_supply"]) == faucet_in + faucet_hot, "total_supply mismatch")

    finally:
        if sandbox is not None:
            sandbox.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        node.store.close()
        other_node.store.close()

    # 7. Restart NativeNode from disk and re-verify persisted balances and reconciliation.
    reopened = NativeNode(node_db, network="yuki-testnet", producer_key=producer_key)
    try:
        reconcile_reopened = reopened.reconcile()
        _check(reconcile_reopened["reconciled"] is True, "reopened reconcile failed")
        if "mint_sources_reconciled" in reconcile_reopened:
            _check(reconcile_reopened["mint_sources_reconciled"] is True, "reopened mint_sources_reconciled failed")
        final_balances = {
            "customer_deposit": units.format_amount(reopened.account(customer_in).balance),
            "exchange_hot": units.format_amount(reopened.account(hot).balance),
            "customer_withdraw": units.format_amount(reopened.account(customer_out).balance),
        }
        _check(Decimal(final_balances["customer_deposit"]) == expected_in, "reopened customer_in mismatch")
        _check(Decimal(final_balances["exchange_hot"]) == expected_hot, "reopened hot mismatch")
        _check(Decimal(final_balances["customer_withdraw"]) == expected_out, "reopened customer_out mismatch")
        final_height = reopened.status()["height"]
    finally:
        reopened.store.close()

    elapsed_s = round(time.monotonic() - started_mono, 3)
    report = {
        "schema_version": 1,
        "status": "passed",
        "scope": "single-host loopback exchange sandbox acceptance (valueless yuki-testnet; no real exchange)",
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "run_dir": str(validated),
        "started_utc": started_utc,
        "finished_utc": _utc(),
        "elapsed_monotonic_s": elapsed_s,
        "confirmation_threshold": CONFIRMATION_THRESHOLD,
        "rpc_faucet_blocked": True,
        "deposit": {
            "txid": deposit_txid,
            "amount": units.format_amount(deposit_amount),
            "fee": units.format_amount(deposit_fee),
            "progression": deposit_progression,
            "after_partial_rollback": dep_after_partial,
            "after_deep_rollback": dep_after_deep,
            "final": dep_final,
        },
        "withdrawal": {
            "request_id": request_id,
            "txid": withdraw_txid,
            "amount": units.format_amount(withdraw_amount),
            "fee": units.format_amount(withdraw_fee),
            "conflicting_request_rejected": conflicting_request_rejected,
            "restart_retry_idempotent": True,
            "progression": withdrawal_progression,
            "pre_rollback_block_hash": pre_rollback_block_hash,
            "after_partial_rollback": _withdrawal_summary(wd_after_partial),
            "after_partial_replay": _withdrawal_summary(wd_reconfirmed_partial),
            "after_deep_rollback": _withdrawal_summary(wd_after_deep),
            "final": _withdrawal_summary(wd_final),
        },
        "rollbacks": {
            "partial_to_height_5": rb_partial,
            "deep_to_height_1": rb_deep,
        },
        "identity_pin_checks": identity_checks,
        "final_height": final_height,
        "final_balances": final_balances,
        "reconciliation_after_restart": reconcile_reopened,
        "pending_capabilities": [
            "standalone exchange_sandbox CLI wrapper (library interface only today)",
            "multi-producer consensus and independent full-state replay from block commitments",
            "production HSM / institutional custody signer integration",
            "public block explorer, mempool fee market, and 24/7 node monitoring/alerting",
            "external security audit and legal/issuer/jurisdiction determination",
        ],
    }
    _write_json(validated / "acceptance.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help=f"Fresh local output directory (default: under {DEFAULT_RUN_ROOT})",
    )
    args = parser.parse_args(argv)
    run_dir = args.run_dir or (DEFAULT_RUN_ROOT / ("run-" + datetime.now().strftime("%Y%m%d-%H%M%S")))
    try:
        report = run_acceptance(run_dir)
        print(json.dumps(report, indent=2, sort_keys=True), flush=True)
        return 0
    except BaseException as exc:
        failure = {
            "status": "failed",
            "finished_utc": _utc(),
            "run_dir": str(run_dir),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        try:
            _write_json(Path(run_dir) / "failure.json", failure)
        except OSError:
            pass
        print(json.dumps(failure, indent=2, sort_keys=True), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
