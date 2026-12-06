"""Block persistence, restart-resume and finality marking, end to end."""

from __future__ import annotations

import sys
import tempfile
import types
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(r"X:\Yuki\yuki-ai-network") / "src"))

from yuki.blockstore import APPEAL_SLOTS, BlockStore  # noqa: E402
from yuki.chain import build_block, sign_block, verify_block  # noqa: E402
from yuki.crypto import HybridKeyPair  # noqa: E402


def fake_manifest(day: int):
    return types.SimpleNamespace(
        day=day, cap=Decimal("10"), denominator=Decimal("3840"),
        user_total=Decimal("9.9"), treasury=Decimal("0.1"), unissued=Decimal("0"),
        digest=bytes([day % 256]) * 32, leaf_root=bytes([(day + 3) % 256]) * 32,
    )


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    workdir = Path(tempfile.mkdtemp(prefix="yuki-store-"))
    path = workdir / "blocks.jsonl"
    producer = HybridKeyPair.generate()
    print(f"store {path}\nproducer {producer.public_key.fingerprint().hex()[:16]}…")

    store = BlockStore(path)
    previous = None
    for index in range(4):
        header = sign_block(build_block(previous, fake_manifest(index), slot=index, signer=producer), producer)
        store.append(header)
        previous = header
    print(f"appended 4 blocks | height {store.height()}")

    # Restart: a new store object must reload and continue.
    reopened = BlockStore(path)
    headers = reopened.load()
    for header in headers:
        verify_block(header, producer.public_key)
    print(f"reloaded {len(headers)} blocks, chain and signatures verified")

    resumed = sign_block(
        build_block(headers[-1], fake_manifest(4), slot=4, signer=producer), producer
    )
    reopened.append(resumed)
    print(f"resumed at height {reopened.height()} after reload")

    # Finality: nothing is final before the appeal window, everything after.
    print(f"\nappeal window {APPEAL_SLOTS} blocks (7 days at {864}s/block)")
    print(f"  final at slot 10:      {reopened.final_height(10)}")
    print(f"  final at slot 700:     {reopened.final_height(700)}")
    print(f"  final at slot {APPEAL_SLOTS + 10}:    {reopened.final_height(APPEAL_SLOTS + 10)}")
    marked = reopened.mark_final(APPEAL_SLOTS + 10)
    print(f"  marked final height:   {marked} | marker {reopened.read_marker()}")
    reopened.audit_finality(APPEAL_SLOTS + 10)
    print("  audit: marker is consistent with the chain and the clock")

    try:
        reopened.audit_finality(5)
        print("  audit at an earlier slot: NOT DETECTED")
    except Exception as exc:  # noqa: BLE001
        print(f"  audit at an earlier slot: rejected ({type(exc).__name__})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
