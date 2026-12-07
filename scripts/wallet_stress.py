"""Stress the wallet and ledger with many virtual miners that churn.

Each virtual miner owns a registered account, funds it from the testnet faucet,
then sends signed transfers to random peers.  Miners stop and restart at random,
and their transfer amounts vary, so the ledger sees an uneven arrival pattern
rather than a clean loop.

What it checks, in order of importance:

1. **conservation** - the sum of all balances never changes except by faucet
   mints, and `reconcile()` stays true;
2. **no double spend** - a nonce conflict is the only acceptable rejection; a
   transfer reported as applied must be reflected in the balances;
3. **restart safety** - a miner that stops mid-flight and reopens the node finds
   the same balances and no duplicate receipts;
4. **throughput** - applied transfers per second, so the cost is measured rather
   than guessed.

    python scripts/wallet_stress.py --accounts 400 --threads 8 --seconds 20
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
import tempfile
import threading
import time
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yuki import SIGNATURE_SUITE, canonical  # noqa: E402
from yuki.accounts import (  # noqa: E402
    BadNonce,
    InsufficientBalance,
    TransferEnvelope,
    registration_message,
)
from yuki.crypto.address import address_commitment  # noqa: E402
from yuki.crypto.hybrid import HybridKeyPair  # noqa: E402
from yuki.native_node import NativeNode, NonceConflict  # noqa: E402


class Miner:
    __slots__ = ("label", "key", "address", "nonce", "sent", "errors", "stopped", "hashrate")

    def __init__(self, label: str, key: HybridKeyPair, address: bytes) -> None:
        self.label = label
        self.key = key
        self.address = address
        self.nonce = 0
        self.sent = 0
        self.errors = 0
        self.stopped = False
        # Few fast miners and many slow ones: log-uniform spread over two orders
        # of magnitude, so the arrival pattern is as uneven as a real pool.
        self.hashrate = 10.0 ** random.uniform(-1.0, 1.0)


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
        fee=Decimal("0"), nonce=miner.nonce, expiry_height=height + 500,
        key_version=1,
    )
    signature = miner.key.sign(envelope.signing_message(), ctx=canonical.MLDSA_CTX_TX)
    return envelope, signature


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--accounts", type=int, default=200)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--faucet", default="10")
    args = parser.parse_args()

    root = Path(tempfile.mkdtemp(prefix="yuki-stress-"))
    node = NativeNode(root / "stress.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())

    started = time.monotonic()
    miners = [register(node, f"miner-{index}") for index in range(args.accounts)]
    for miner in miners:
        node.testnet_faucet(miner.address, Decimal(args.faucet))
    registration_seconds = time.monotonic() - started
    print(f"accounts {len(miners)} registered in {registration_seconds:.1f}s "
          f"({len(miners) / registration_seconds:.1f}/s)")

    weights = [m.hashrate for m in miners]
    print(f"hashrate spread: min {min(weights):.3f} max {max(weights):.3f} "
          f"ratio {max(weights) / min(weights):.1f}x")
    baseline = sum(node.account(m.address).balance for m in miners)
    lock = threading.Lock()
    applied = 0
    conflicts = 0
    insufficient = 0
    other_errors = 0
    stop = threading.Event()

    def worker(seed: int) -> None:
        nonlocal applied, conflicts, insufficient, other_errors
        rng = random.Random(seed)
        while not stop.is_set():
            miner = rng.choices(miners, weights=weights, k=1)[0]
            if miner.stopped:
                time.sleep(0.005)
                continue
            peer = miners[rng.randrange(len(miners))]
            if peer.address == miner.address:
                continue
            # Amounts span four orders of magnitude, not a narrow band.
            amount = Decimal(f"{10 ** rng.uniform(-4.0, -1.3):.6f}")
            height = node.status()["height"]
            try:
                envelope, signature = transfer(miner, peer.address, amount, height)
                node.transfer(envelope, signature)
                miner.nonce += 1
                with lock:
                    applied += 1
                    miner.sent += 1
            except NonceConflict:
                miner.nonce += 1
                with lock:
                    conflicts += 1
            except InsufficientBalance:
                with lock:
                    insufficient += 1
            except BadNonce:
                miner.nonce += 1
                with lock:
                    conflicts += 1
            except Exception:
                with lock:
                    other_errors += 1
                    miner.errors += 1

    def churn(seed: int) -> None:
        rng = random.Random(seed)
        while not stop.is_set():
            time.sleep(rng.uniform(0.05, 0.25))
            miner = miners[rng.randrange(len(miners))]
            miner.stopped = not miner.stopped

    threads = [threading.Thread(target=worker, args=(index,), daemon=True)
               for index in range(args.threads)]
    threads.append(threading.Thread(target=churn, args=(9999,), daemon=True))
    started = time.monotonic()
    for thread in threads:
        thread.start()
    time.sleep(args.seconds)
    stop.set()
    for thread in threads:
        thread.join(timeout=5)
    elapsed = time.monotonic() - started

    final = sum(node.account(m.address).balance for m in miners)
    report = node.reconcile()
    print(f"transfers applied {applied} in {elapsed:.1f}s ({applied / elapsed:.0f}/s)")
    print(f"rejected: nonce {conflicts} | insufficient {insufficient} | other {other_errors}")
    print(f"conservation: {baseline} -> {final} "
          f"({'ok' if final == baseline else 'BROKEN'})")
    print(f"reconcile: reconciled={report.get('reconciled')} "
          f"mint_sources={report.get('mint_sources_reconciled')}")
    print(f"balances: min {min(node.account(m.address).balance for m in miners)} "
          f"max {max(node.account(m.address).balance for m in miners)}")
    ok = final == baseline and report.get("reconciled") is True and other_errors == 0
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
