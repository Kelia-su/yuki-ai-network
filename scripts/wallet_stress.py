"""Stress the wallet and ledger with many virtual miners that churn.

Each virtual miner owns a registered account, funds it from the testnet faucet,
then sends signed, fee-paying transfers to random peers.  Miners go offline and
come back at random, and their transfer amounts vary, so the ledger sees an
uneven arrival pattern rather than a clean loop.

What it checks:

1. **conservation** - miner balances + collected fees equal the faucet total,
   and ``reconcile()`` stays true;
2. **no double spend** - every transfer reported as applied is exactly one
   active row in the transactions table, and every nonce conflict resyncs from
   the node instead of guessing;
3. **fees** - ``fees_collected`` equals applied transfers x the fixed fee;
4. **offline miners** - a miner taken offline consumes no nonce until it is
   back online;
5. **restart safety** - the node is closed and reopened from the same database
   and every balance and nonce must be unchanged;
6. **throughput** - applied transfers per second, measured not guessed.

All files live under ``D:\\YukiRuntime\\stress`` (never the C: temp folder)
and are removed at the end.

    python scripts/wallet_stress.py --accounts 400 --threads 8 --seconds 20
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
import tempfile
import threading
import time
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yuki import SIGNATURE_SUITE, canonical  # noqa: E402
from yuki.accounts import (  # noqa: E402
    InsufficientBalance,
    TransferEnvelope,
    registration_message,
)
from yuki.crypto.address import address_commitment  # noqa: E402
from yuki.crypto.hybrid import HybridKeyPair  # noqa: E402
from yuki.native_node import NativeNode, NonceConflict  # noqa: E402

STRESS_ROOT = Path(r"D:\YukiRuntime\stress")
FEE = Decimal("0.0001")


class Miner:
    __slots__ = ("label", "key", "address", "nonce", "sent", "errors", "online",
                 "hashrate", "lock", "offline_nonce")

    def __init__(self, label: str, key: HybridKeyPair, address: bytes) -> None:
        self.label = label
        self.key = key
        self.address = address
        self.nonce = 0
        self.sent = 0
        self.errors = 0
        self.online = True
        # Few fast miners and many slow ones: log-uniform spread over two orders
        # of magnitude, so the arrival pattern is as uneven as a real pool.
        self.hashrate = 10.0 ** random.uniform(-1.0, 1.0)
        # Guards nonce, online and the sign-and-submit step, so two threads
        # never sign the same nonce for one miner.
        self.lock = threading.Lock()
        self.offline_nonce: int | None = None


def register(node: NativeNode, label: str) -> Miner:
    key = HybridKeyPair.generate()
    message = registration_message(
        key.public_key, network=node.network, suite=SIGNATURE_SUITE,
        activation_height=node.status()["height"],
    )
    proof = key.sign(message, ctx=canonical.MLDSA_CTX_POP)
    address = node.register(key.public_key, proof)
    expected = address_commitment(key.public_key, network=node.network, suite=SIGNATURE_SUITE)
    if address != expected:
        raise SystemExit("registered address does not match the commitment")
    return Miner(label, key, address)


def transfer(miner: Miner, recipient: bytes, amount: Decimal, height: int):
    envelope = TransferEnvelope(
        sender=miner.address, recipient=recipient, amount=amount,
        fee=FEE, nonce=miner.nonce, expiry_height=height + 500,
        key_version=1,
    )
    signature = miner.key.sign(envelope.signing_message(), ctx=envelope.signing_ctx())
    return envelope, signature


def active_transaction_count(node: NativeNode) -> int:
    with node.store.read() as conn:
        return int(conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE status = 'active'"
        ).fetchone()[0])


def snapshot(node: NativeNode, miners: list[Miner]) -> dict[bytes, tuple[Decimal, int]]:
    result = {}
    for miner in miners:
        account = node.account(miner.address)
        result[miner.address] = (account.balance, account.next_nonce)
    return result


def run(args, root: Path) -> bool:
    db = root / "stress.db"
    producer = HybridKeyPair.generate()
    node = NativeNode(db, network="yuki-testnet", producer_key=producer)
    try:
        started = time.monotonic()
        miners = [register(node, f"miner-{index}") for index in range(args.accounts)]
        faucet_each = Decimal(args.faucet)
        for miner in miners:
            node.testnet_faucet(miner.address, faucet_each)
        registration_seconds = time.monotonic() - started
        print(f"accounts {len(miners)} registered in {registration_seconds:.1f}s "
              f"({len(miners) / registration_seconds:.1f}/s)  db={db}")

        weights = [m.hashrate for m in miners]
        print(f"hashrate spread: min {min(weights):.3f} max {max(weights):.3f} "
              f"ratio {max(weights) / min(weights):.1f}x")
        minted = faucet_each * len(miners)
        baseline = sum(node.account(m.address).balance for m in miners)
        counters = {"applied": 0, "conflicts": 0, "resyncs": 0, "insufficient": 0,
                    "other": 0, "offline_skips": 0, "offline_periods": 0,
                    "offline_nonce_violations": 0}
        other_samples: list[str] = []
        lock = threading.Lock()
        stop = threading.Event()

        def bump(name: str, value: int = 1) -> None:
            with lock:
                counters[name] += value

        def worker(seed: int) -> None:
            rng = random.Random(seed)
            while not stop.is_set():
                miner = rng.choices(miners, weights=weights, k=1)[0]
                peer = miners[rng.randrange(len(miners))]
                if peer.address == miner.address:
                    continue
                # Amounts span four orders of magnitude, not a narrow band.
                amount = Decimal(f"{10 ** rng.uniform(-4.0, -1.3):.6f}")
                with miner.lock:
                    if not miner.online:
                        bump("offline_skips")
                        skipped = True
                    else:
                        skipped = False
                        height = node.status()["height"]
                        try:
                            envelope, signature = transfer(miner, peer.address, amount, height)
                            node.transfer(envelope, signature)
                            miner.nonce += 1
                            miner.sent += 1
                            bump("applied")
                        except NonceConflict:
                            # Never guess: take the node's authoritative nonce.
                            miner.nonce = node.account(miner.address).next_nonce
                            bump("conflicts")
                            bump("resyncs")
                        except InsufficientBalance:
                            bump("insufficient")
                        except Exception as exc:
                            miner.errors += 1
                            bump("other")
                            with lock:
                                if len(other_samples) < 5:
                                    other_samples.append(f"{type(exc).__name__}: {exc}")
                if skipped:
                    time.sleep(0.002)

        def churn(seed: int) -> None:
            rng = random.Random(seed)
            while not stop.is_set():
                time.sleep(rng.uniform(0.05, 0.25))
                miner = miners[rng.randrange(len(miners))]
                with miner.lock:  # waits for any in-flight transfer to finish
                    current = node.account(miner.address).next_nonce
                    if miner.online:
                        miner.online = False
                        miner.offline_nonce = current
                        bump("offline_periods")
                    else:
                        if current != miner.offline_nonce:
                            bump("offline_nonce_violations")
                        miner.online = True
                        miner.offline_nonce = None

        threads = [threading.Thread(target=worker, args=(index,), daemon=True)
                   for index in range(args.threads)]
        threads.append(threading.Thread(target=churn, args=(9999,), daemon=True))
        started = time.monotonic()
        for thread in threads:
            thread.start()
        time.sleep(args.seconds)
        stop.set()
        for thread in threads:
            thread.join(timeout=30)
        if any(thread.is_alive() for thread in threads):
            print("threads did not stop within 30s")
            return False
        elapsed = time.monotonic() - started

        # Miners still offline at the end: their nonce must still be untouched.
        still_offline = 0
        for miner in miners:
            if not miner.online:
                still_offline += 1
                if node.account(miner.address).next_nonce != miner.offline_nonce:
                    counters["offline_nonce_violations"] += 1

        applied = counters["applied"]
        final = sum(node.account(m.address).balance for m in miners)
        report = node.reconcile()
        fees = Decimal(report["fees_collected"])
        expected_fees = FEE * applied
        tx_rows = active_transaction_count(node)
        local_nonces_ok = all(
            node.account(m.address).next_nonce == m.nonce == m.sent for m in miners
        )
        before_restart = snapshot(node, miners)
    finally:
        node.store.close()

    reopened = NativeNode(db, network="yuki-testnet", producer_key=producer)
    try:
        after_restart = snapshot(reopened, miners)
        reopened_rows = active_transaction_count(reopened)
        reopened_report = reopened.reconcile()
    finally:
        reopened.store.close()

    changed = sum(1 for address in before_restart
                  if before_restart[address] != after_restart[address])

    print(f"transfers applied {applied} in {elapsed:.1f}s ({applied / elapsed:.0f}/s)")
    print(f"rejected: nonce conflicts {counters['conflicts']} (resynced {counters['resyncs']}) | "
          f"insufficient {counters['insufficient']} | other {counters['other']}")
    for sample in other_samples:
        print(f"  other: {sample}")

    conservation_ok = baseline == minted and final + fees == minted
    print(f"conservation: minted {minted} = balances {final} + fees {fees} "
          f"({'ok' if conservation_ok else 'BROKEN'})")
    rows_ok = tx_rows == applied
    print(f"transaction rows: applied {applied} vs active rows {tx_rows} "
          f"({'ok' if rows_ok else 'MISMATCH'})")
    fees_ok = fees == expected_fees
    print(f"fees: collected {fees} vs {applied} x {FEE} = {expected_fees} "
          f"({'ok' if fees_ok else 'MISMATCH'})")
    print(f"nonces: local == node == applied per miner "
          f"({'ok' if local_nonces_ok else 'MISMATCH'})")
    offline_ok = counters["offline_nonce_violations"] == 0 and counters["offline_periods"] > 0
    print(f"offline: periods {counters['offline_periods']} | skipped picks "
          f"{counters['offline_skips']} | still offline {still_offline} | "
          f"nonce consumed while offline {counters['offline_nonce_violations']} "
          f"({'ok' if offline_ok else 'BROKEN'})")
    restart_ok = (changed == 0 and reopened_rows == tx_rows
                  and reopened_report.get("reconciled") is True
                  and reopened_report.get("fees_collected") == report.get("fees_collected"))
    print(f"restart: {len(after_restart)} accounts reopened, {changed} changed, "
          f"rows {tx_rows} -> {reopened_rows} ({'ok' if restart_ok else 'BROKEN'})")
    print(f"reconcile: reconciled={report.get('reconciled')} "
          f"mint_sources={report.get('mint_sources_reconciled')}")
    balances = [after_restart[m.address][0] for m in miners]
    print(f"balances: min {min(balances)} max {max(balances)}")

    return (conservation_ok and rows_ok and fees_ok and local_nonces_ok and offline_ok
            and restart_ok and report.get("reconciled") is True
            and counters["other"] == 0 and applied > 0)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--accounts", type=int, default=200)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--faucet", default="10")
    args = parser.parse_args()
    if args.accounts < 2 or args.threads < 1 or args.seconds <= 0:
        parser.error("need --accounts >= 2, --threads >= 1 and positive --seconds")

    STRESS_ROOT.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="run-", dir=STRESS_ROOT))
    try:
        ok = run(args, root)
    finally:
        shutil.rmtree(root, ignore_errors=True)
        print(f"cleanup: {root} removed={not root.exists()}")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
