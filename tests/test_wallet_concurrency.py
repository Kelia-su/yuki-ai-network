"""Concurrent key derivation must not corrupt ML-DSA state.

The reference ML-DSA implementation is not thread safe: before the module-level
lock, eight threads deriving and signing produced ``malformed secret key`` in
roughly one call in five, which the concurrent benchmark surfaced as a flaky
failed submission.
"""

from __future__ import annotations

import threading

from yuki.crypto.wallet import Wallet


def test_parallel_derivation_and_signing_never_fails():
    wallets = [Wallet.generate(account=f"parallel-{i}", network="yuki-testnet") for i in range(8)]
    errors: list[str] = []
    ok = [0]
    lock = threading.Lock()

    def work(wallet: Wallet) -> None:
        for _ in range(10):
            try:
                pair = wallet.key_pair()
                signature = pair.sign(b"concurrency probe", ctx=b"YUKI-probe")
                assert signature.to_bytes()
                with lock:
                    ok[0] += 1
            except Exception as exc:  # noqa: BLE001 - the point is to record it
                with lock:
                    errors.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=work, args=(wallet,)) for wallet in wallets]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors, errors[:3]
    assert ok[0] == 8 * 10
