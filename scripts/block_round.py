"""Split a day's emission across 100 blocks and pay each block by share.

The whitepaper fixes a *daily* cap.  This script keeps that cap and slices it
into ``BLOCKS_PER_DAY`` equal windows: each block has its own gross budget, its
own frozen manifest and its own rounding, so a block with no work issues nothing
and the leftover is not carried into the next block.

    python scripts/block_round.py [blocks] [per_block_units]
"""

from __future__ import annotations

import glob
import sys
from decimal import Decimal
from pathlib import Path

import torch

ROOT = Path(r"X:\Yuki\yuki-ai-network")
sys.path.insert(0, str(ROOT / "src"))

from yuki import canonical, issuance, units  # noqa: E402
from yuki.accounts import AccountRegistry, registration_message  # noqa: E402
from yuki.crypto import Wallet  # noqa: E402
from yuki.issuance import PoolShares  # noqa: E402
from yuki.settlement import (  # noqa: E402
    ContributionEvent,
    ExecutionLedger,
    POOL_TRAINING,
    SettlementEngine,
)

BLOCKS_PER_DAY = 100


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    blocks = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    runs = sorted(glob.glob(str(ROOT / "runs" / "*")))
    units_files = sorted(Path(runs[-1]).glob("unit_*.pt")) if runs else []
    if not units_files:
        print("no unit results found")
        return 1

    daily_cap = issuance.cap_for_day(0)
    per_block_cap = units.floor8(daily_cap / Decimal(BLOCKS_PER_DAY))
    print(f"day cap {units.format_amount(daily_cap, places=2)} | "
          f"{BLOCKS_PER_DAY} blocks | per-block cap {units.format_amount(per_block_cap, places=4)}\n")

    wallets = {label: Wallet.generate(account=f"rig-{label}") for label in ("3070", "5060")}
    registry = AccountRegistry()
    addresses = {}
    for label, wallet in wallets.items():
        pair = wallet.key_pair(1)
        message = registration_message(pair.public_key, network=registry.network,
                                       suite=registry.suite, activation_height=registry.height)
        addresses[label] = registry.register(pair.public_key, pair.sign(message, ctx=canonical.MLDSA_CTX_POP))
    treasury_wallet = Wallet.generate(account="treasury")
    tp = treasury_wallet.key_pair(1)
    tmsg = registration_message(tp.public_key, network=registry.network, suite=registry.suite,
                                activation_height=registry.height)
    treasury = registry.register(tp.public_key, tp.sign(tmsg, ctx=canonical.MLDSA_CTX_POP))

    ledger = ExecutionLedger(registry, treasury_account=treasury)
    ledger.set_genesis(units.ZERO)

    per_block: list[dict] = []
    for block in range(blocks):
        engine = SettlementEngine()
        tokens_by_label: dict[str, int] = {}
        for index, path in enumerate(units_files):
            if index % blocks != block:
                continue
            payload = torch.load(path, map_location="cpu", weights_only=False)
            label = "3070" if "3070" in payload["device"] else "5060"
            tokens = int(payload["tokens"])
            tokens_by_label[label] = tokens_by_label.get(label, 0) + tokens
            engine.add_event(ContributionEvent(
                event_id=f"u{payload['unit']}", work_unit_id=f"u{payload['unit']}",
                account=addresses[label], pool=POOL_TRAINING,
                weight=units.as_decimal(tokens), evidence_digest=bytes(32),
                settlement_day=block, accepted_height=1,
            ))
        engine.resolve_disputes(block)
        manifest = engine.freeze(
            day=block, pool=POOL_TRAINING, shares=PoolShares.l0(),
            current_day=block + 8, height=100, eligible=list(addresses.values()),
            cap_override=per_block_cap,
        )
        ledger.execute(manifest)
        for instruction in ledger.instructions():
            instruction.status = "confirmed"
        paid = units.ZERO
        for label in wallets:
            paid += units.floor8(manifest.user_total * Decimal(tokens_by_label.get(label, 0)) / Decimal(max(manifest.denominator, Decimal(1)))) if manifest.denominator else units.ZERO
        per_block.append({
            "block": block,
            "tokens": tokens_by_label,
            "denominator": manifest.denominator,
            "user_total": manifest.user_total,
            "treasury": manifest.treasury,
            "unissued": manifest.unissued,
        })
        print(f"block {block:>3}: tokens {sum(tokens_by_label.values()):>6} | "
              f"user {units.format_amount(manifest.user_total):>14} | "
              f"treasury {units.format_amount(manifest.treasury):>10} | "
              f"unissued {units.format_amount(manifest.unissued):>14}")

    total_user = sum(item["user_total"] for item in per_block)
    total_treasury = sum(item["treasury"] for item in per_block)
    total_unissued = sum(item["unissued"] for item in per_block)
    print(f"\n{blocks} blocks: user {units.format_amount(total_user)} | "
          f"treasury {units.format_amount(total_treasury)} | unissued {units.format_amount(total_unissued)}")
    print(f"block budgets total {units.format_amount(per_block_cap * blocks, places=4)} | "
          f"daily cap {units.format_amount(daily_cap, places=2)}")
    print("\nbalances")
    for label, wallet in wallets.items():
        account = registry.account(wallet.address(1))
        print(f"  {label:<5} {units.format_amount(account.balance):>14} YUKI")
    print(f"  treasury {units.format_amount(registry.account(treasury).balance):>9} YUKI")
    registry.check_supply()
    print("  supply check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
