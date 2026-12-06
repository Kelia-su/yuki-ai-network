"""Map a finished round to wallet addresses, settle, and print balances.

Takes the newest run directory, groups units by device, attributes each unit to
that device's account, freezes a settlement day at the whitepaper's day-0 cap,
executes it, and prints who earned what.  This is the end-to-end path from
"measured tokens" to "YUKI credited to an address".
"""

from __future__ import annotations

import glob
import json
import sys
from decimal import Decimal
from pathlib import Path

import torch

ROOT = Path(r"X:\Yuki\yuki-ai-network")
sys.path.insert(0, str(ROOT / "src"))

from yuki import canonical, units  # noqa: E402
from yuki.accounts import AccountRegistry, registration_message  # noqa: E402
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
    if not runs:
        print("no runs found")
        return 1
    run_dir = Path(runs[-1])
    units_files = sorted(run_dir.glob("unit_*.pt"))
    if not units_files:
        print(f"no unit results in {run_dir.name}")
        return 1
    print(f"run: {run_dir.name} | {len(units_files)} unit results")

    # Two accounts: one per GPU.
    workers = {
        "3070": Wallet.generate(account="rig-3070"),
        "5060": Wallet.generate(account="rig-5060"),
    }
    registry = AccountRegistry()
    addresses = {}
    for label, wallet in workers.items():
        key_pair = wallet.key_pair(1)
        message = registration_message(
            key_pair.public_key, network=registry.network, suite=registry.suite,
            activation_height=registry.height,
        )
        addresses[label] = registry.register(key_pair.public_key, key_pair.sign(message, ctx=canonical.MLDSA_CTX_POP))
        print(f"  {label:<5} {registry.account(addresses[label]).formatted}")

    treasury_wallet = Wallet.generate(account="treasury")
    treasury_pair = treasury_wallet.key_pair(1)
    treasury_message = registration_message(
        treasury_pair.public_key, network=registry.network, suite=registry.suite, activation_height=registry.height,
    )
    treasury = registry.register(treasury_pair.public_key, treasury_pair.sign(treasury_message, ctx=canonical.MLDSA_CTX_POP))

    # Build contribution events from the measured units.
    engine = SettlementEngine()
    totals = {}
    for path in units_files:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        device = payload["device"]
        label = "3070" if "3070" in device else "5060"
        tokens = int(payload["tokens"])
        totals[label] = totals.get(label, 0) + tokens
        engine.add_event(
            ContributionEvent(
                event_id=f"u{payload['unit']}",
                work_unit_id=f"u{payload['unit']}",
                account=addresses[label],
                pool=POOL_TRAINING,
                weight=units.as_decimal(tokens),
                evidence_digest=torch.zeros(32, dtype=torch.uint8).numpy().tobytes(),
                settlement_day=0,
                accepted_height=1,
            )
        )
    print(f"  measured tokens: {totals}")

    engine.resolve_disputes(0)
    manifest = engine.freeze(
        day=0, pool=POOL_TRAINING, shares=PoolShares.l0(),
        current_day=8, height=100, eligible=list(addresses.values()),
    )
    ledger = ExecutionLedger(registry, treasury_account=treasury)
    ledger.set_genesis(units.ZERO)
    ledger.execute(manifest)
    for instruction in ledger.instructions():
        instruction.status = "confirmed"

    print(f"\nday-0 settlement: cap {units.format_amount(manifest.cap, places=2)} | "
          f"denominator {units.format_amount(manifest.denominator, places=0)} | "
          f"treasury {units.format_amount(manifest.treasury)}")
    for label in workers:
        account = registry.account(addresses[label])
        print(f"  {label:<5} {units.format_amount(account.balance):>16} YUKI   "
              f"(weight {totals.get(label, 0)})")
    registry.check_supply()
    print(f"  treasury {units.format_amount(registry.account(treasury).balance):>10} YUKI")
    print("  supply check OK")

    (run_dir / "settlement.json").write_text(
        json.dumps({"totals": totals, "manifest": manifest.summary(),
                    "balances": {label: units.format_amount(registry.account(addresses[label]).balance)
                                 for label in workers}},
                   indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
