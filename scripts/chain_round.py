"""Settle several blocks, link them into a hash chain, and prove tamper detection."""

from __future__ import annotations

import dataclasses
import glob
import sys
from decimal import Decimal
from pathlib import Path

import torch

ROOT = Path(r"X:\Yuki\yuki-ai-network")
sys.path.insert(0, str(ROOT / "src"))

from yuki import canonical, issuance, units  # noqa: E402
from yuki.accounts import AccountRegistry, registration_message  # noqa: E402
from yuki.chain import (BLOCKS_PER_DAY, SECONDS_PER_BLOCK, build_block, sign_block, verify_block, verify_chain)  # noqa: E402
from yuki.crypto import Wallet  # noqa: E402
from yuki.issuance import PoolShares  # noqa: E402
from yuki.settlement import (  # noqa: E402
    ContributionEvent,
    ExecutionLedger,
    POOL_TRAINING,
    SettlementEngine,
)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    runs = sorted(glob.glob(str(ROOT / "runs" / "*")))
    units_files = sorted(Path(runs[-1]).glob("unit_*.pt")) if runs else []
    if not units_files:
        print("no unit results")
        return 1

    daily_cap = issuance.cap_for_day(0)
    per_block = units.floor8(daily_cap / Decimal(BLOCKS_PER_DAY))
    print(f"day cap {units.format_amount(daily_cap, places=2)} | {BLOCKS_PER_DAY} blocks | "
          f"per block {units.format_amount(per_block, places=4)} | slot {SECONDS_PER_BLOCK}s\n")

    wallets = {label: Wallet.generate(account=f"rig-{label}") for label in ("3070", "5060")}
    registry = AccountRegistry()
    addresses = {}
    for label, wallet in wallets.items():
        pair = wallet.key_pair(1)
        msg = registration_message(pair.public_key, network=registry.network,
                                   suite=registry.suite, activation_height=registry.height)
        addresses[label] = registry.register(pair.public_key, pair.sign(msg, ctx=canonical.MLDSA_CTX_POP))
    tw = Wallet.generate(account="treasury")
    tp = tw.key_pair(1)
    tmsg = registration_message(tp.public_key, network=registry.network, suite=registry.suite,
                                activation_height=registry.height)
    treasury = registry.register(tp.public_key, tp.sign(tmsg, ctx=canonical.MLDSA_CTX_POP))
    ledger = ExecutionLedger(registry, treasury_account=treasury)
    ledger.set_genesis(units.ZERO)

    from yuki.crypto import HybridKeyPair

    producer = HybridKeyPair.generate()

    headers = []
    previous = None
    for block in range(5):
        engine = SettlementEngine()
        for index, path in enumerate(units_files):
            if index % 5 != block:
                continue
            payload = torch.load(path, map_location="cpu", weights_only=False)
            label = "3070" if "3070" in payload["device"] else "5060"
            engine.add_event(ContributionEvent(
                event_id=f"u{payload['unit']}", work_unit_id=f"u{payload['unit']}",
                account=addresses[label], pool=POOL_TRAINING,
                weight=units.as_decimal(int(payload["tokens"])), evidence_digest=bytes(32),
                settlement_day=block, accepted_height=1,
            ))
        engine.resolve_disputes(block)
        manifest = engine.freeze(day=block, pool=POOL_TRAINING, shares=PoolShares.l0(),
                                 current_day=block + 8, height=100,
                                 eligible=list(addresses.values()), cap_override=per_block)
        ledger.execute(manifest)
        for instruction in ledger.instructions():
            instruction.status = "confirmed"
        header = sign_block(build_block(previous, manifest, slot=block, signer=producer), producer)
        headers.append(header)
        print(f"block {header.index}: hash {header.hash[:16]}… prev {header.previous_hash[:12]}… "
              f"user {header.user_total} treasury {header.treasury}")
        previous = header

    verify_chain(headers)
    for header in headers:
        verify_block(header, producer.public_key)
    print("\nchain verified: 5 blocks linked, hashes recomputed")

    tampered = list(headers)
    tampered[2] = dataclasses.replace(headers[2], user_total="9.99999999")
    try:
        verify_chain(tampered)
        print("TAMPER NOT DETECTED")
    except Exception as exc:  # noqa: BLE001
        print(f"tamper detected: {type(exc).__name__}: {exc}")

    print("\nbalances")
    for label, wallet in wallets.items():
        print(f"  {label:<5} {units.format_amount(registry.account(wallet.address(1)).balance):>12} YUKI")
    print(f"  treasury {units.format_amount(registry.account(treasury).balance):>9} YUKI")
    registry.check_supply()
    print("  supply check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
