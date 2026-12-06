"""Command line entry point for the local prototype.

Everything here operates on an in-memory simulation with throwaway keys.  There
is no network, no persistence and no real asset.  The ``demo`` command exists so
a reviewer can reproduce the whitepaper's settlement arithmetic in one command
instead of reading the test suite.
"""

from __future__ import annotations

import argparse
import sys
from decimal import Decimal

from . import CHAIN_ID, NETWORK_NAME, __version__, __whitepaper_version__, canonical, issuance, units
from .accounts import AccountRegistry, TransferEnvelope, registration_message
from .crypto import Argon2Params, Wallet, encrypt_backup, decrypt_backup
from .execution import SettlementRunner, SimulatedChain
from .issuance import PoolShares
from .settlement import (
    ContributionEvent,
    ExecutionLedger,
    POOL_TRAINING,
    SettlementEngine,
)

GENESIS_DEMO = Decimal("1000")


def _rule(title: str = "") -> None:
    line = "=" * 78
    print(line)
    if title:
        print(title)
        print(line)


def cmd_schedule(args: argparse.Namespace) -> int:
    _rule("YUKI issuance schedule (simulation, valueless)")
    print(f"{'month':>6} {'daily cap':>14} {'monthly cap':>16} {'cumulative':>16}")
    months = sorted(set([1, 3, 6, 12, 24, 36, 60, 120, 150, issuance.SCHEDULE_MONTHS] + list(args.months or [])))
    for month in months:
        if not 1 <= month <= issuance.SCHEDULE_MONTHS:
            print(f"  month {month} is outside the published 181-month schedule")
            continue
        milestone = issuance.milestone(month)
        daily, monthly, cumulative = milestone.as_row()
        print(f"{month:>6} {daily:>14} {monthly:>16} {cumulative:>16}")
    print()
    print(f"Total contribution upper bound: {units.format_yuki(issuance.total_scheduled_cap(), places=2)} YUKI")
    print(f"Genesis allocation:             {units.format_yuki(issuance.GENESIS_ALLOCATION, places=2)} YUKI")
    print(f"Reference supply upper bound:   {units.format_yuki(issuance.TOTAL_SUPPLY_UPPER_BOUND, places=2)} YUKI")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    _rule("YUKI local prototype: settlement lifecycle")
    print(f"Whitepaper v{__whitepaper_version__} | network {NETWORK_NAME} | chain id {CHAIN_ID:#010x}")
    print("All keys are generated in memory; all YUKI here is simulated and has no value.\n")

    wallets = [Wallet.generate(account=f"worker-{index}") for index in range(3)]
    registry = AccountRegistry()
    addresses = []
    for wallet in wallets:
        key_pair = wallet.key_pair(1)
        message = registration_message(
            key_pair.public_key,
            network=registry.network,
            suite=registry.suite,
            activation_height=registry.height,
        )
        addresses.append(registry.register(key_pair.public_key, key_pair.sign(message, ctx=canonical.MLDSA_CTX_POP)))

    treasury = addresses[2]
    registry.mint(treasury, GENESIS_DEMO)
    # A small float so the demo transfer below has somewhere to come from.  In a
    # real system this would be a prior settlement, not a mint.
    registry.mint(addresses[0], Decimal("100"))

    print("Registered accounts")
    for wallet, address in zip(wallets, addresses):
        print(f"  {wallet.account:<10} {registry.account(address).formatted}")

    # Demonstrate a signed transfer before settlement.
    envelope = TransferEnvelope(
        sender=addresses[0],
        recipient=addresses[1],
        amount=Decimal("10"),
        fee=Decimal("0.25"),
        nonce=0,
        expiry_height=10_000,
        key_version=1,
    )
    signature = wallets[0].key_pair(1).sign(envelope.signing_message(), ctx=envelope.signing_ctx())
    receipt = registry.transfer(envelope, signature)
    print(
        f"\nHybrid-signed transfer: {units.format_yuki(receipt.amount)} YUKI "
        f"(fee {units.format_yuki(receipt.fee)}) in a {len(envelope.to_bytes())}-byte envelope"
    )

    # Contributions for settlement day 0: weights 500 / 300 / 200.
    engine = SettlementEngine()
    weights = {"training": [Decimal(500), Decimal(300), Decimal(200)]}
    for index, weight in enumerate(weights["training"]):
        engine.add_event(
            ContributionEvent(
                event_id=f"day0-w{index}",
                work_unit_id=f"unit-{index}",
                account=addresses[index],
                pool=POOL_TRAINING,
                weight=weight,
                evidence_digest=bytes([index + 1]) * 32,
                settlement_day=0,
                accepted_height=1,
            )
        )
    engine.resolve_disputes(0)

    manifest = engine.freeze(
        day=0,
        pool=POOL_TRAINING,
        shares=PoolShares.l0(),
        current_day=8,
        height=100,
        eligible=addresses,
    )
    print("\nFrozen manifest for settlement day 0")
    for key, value in manifest.summary().items():
        print(f"  {key:<22} {value}")
    print("  inclusion proofs        " + ("all valid" if all(manifest.verify_entry(i) for i in range(len(manifest.entries))) else "INVALID"))
    print(f"  manifest digest         {manifest.digest.hex()[:32]}...")

    ledger = ExecutionLedger(registry, treasury_account=treasury)
    # Genesis covers every mint that happened before settlement: the treasury
    # allocation plus the demo float.
    ledger.set_genesis(GENESIS_DEMO + Decimal("100"))
    chain = SimulatedChain(finality_depth=3)
    runner = SettlementRunner(chain, ledger)
    mapping = runner.submit_manifest(manifest)
    print(f"\nSubmitted {len(mapping)} execution instructions (pending finality)")
    runner.mine_until_final()
    print(f"Mined to height {chain.height} (finality depth {chain.finality_depth})\n")

    print("Reconciliation")
    for key, value in ledger.reconcile().items():
        print(f"  {key:<22} {value}")
    registry.check_supply()
    print("  supply check            OK (sum of balances + fees == minted - burned)")

    print("\nFinal balances")
    for wallet, address in zip(wallets, addresses):
        account = registry.account(address)
        print(f"  {wallet.account:<10} {units.format_amount(account.balance):>18}  key v{account.key_version}, nonce {account.next_nonce}")

    if args.backup:
        blob = encrypt_backup(wallets[0].export_master_seed(), "demo-passphrase", params=Argon2Params.test_profile())
        restored = decrypt_backup(blob, "demo-passphrase")
        print(f"\nEncrypted backup round-trip: {len(blob)} bytes, restored seed matches: {restored == wallets[0].export_master_seed()}")
        print("  (test-profile Argon2id parameters; the whitepaper profile is m=65,536 KiB, t=3, p=4)")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    """Offline consistency checks that do not need pytest."""
    _rule("Self-checks")
    failures = 0

    rows = [
        (1, "1000.00", "30000.00", "30000.00"),
        (6, "903.92", "27117.62", "171236.43"),
        (12, "800.73", "24021.94", "322924.91"),
        (150, "50.00", "1500.00", "1427577.52"),
        (181, "50.00", "1500.00", "1474077.52"),
    ]
    for month, daily, monthly, cumulative in rows:
        got = issuance.milestone(month).as_row()
        ok = got == (daily, monthly, cumulative)
        failures += 0 if ok else 1
        print(f"  table 7 month {month:>3}: {'OK' if ok else 'MISMATCH ' + str(got)}")

    total = units.format_yuki(issuance.total_scheduled_cap(), places=2)
    ok = total == "1474077.52"
    failures += 0 if ok else 1
    print(f"  181-month cumulative cap: {total} ({'OK' if ok else 'MISMATCH'})")

    try:
        from .crypto import HybridKeyPair, verify

        pair = HybridKeyPair.generate()
        signature = pair.sign(b"check", ctx=b"check")
        ok = verify(pair.public_key, b"check", signature, ctx=b"check")
        bad = verify(pair.public_key, b"check-other", signature, ctx=b"check", strict=False)
        good = ok and not bad
        failures += 0 if good else 1
        print(f"  hybrid Ed25519+ML-DSA-44 sign/verify: {'OK' if good else 'FAILED'}")
    except Exception as exc:  # noqa: BLE001
        failures += 1
        print(f"  hybrid signature check failed: {exc}")

    print(f"\n{failures} failure(s)")
    return 0 if failures == 0 else 1


def cmd_train(args: argparse.Namespace) -> int:
    """Run real (small) training, then settle the measured tokens."""
    try:
        from .training import (
            TrainConfig,
            average_params,
            build_corpus,
            evaluate,
            train_worker,
            verify_result,
        )
        from .work import TrainingWorkLedger
    except ImportError as exc:
        print(
            f"training needs numpy: {exc}\ninstall it with 'pip install numpy'",
            file=sys.stderr,
        )
        return 2

    _rule("Local training run - weights measured, not declared")
    cfg = TrainConfig(lr=args.lr, batch=args.batch)
    print(f"model: vocab {cfg.vocab}, context {cfg.context}, embed {cfg.embed}, hidden {cfg.hidden}")
    print(f"config digest: {cfg.digest().hex()[:32]}...\n")

    results = []
    for worker in range(args.workers):
        result = train_worker(
            cfg, run_id=args.run_id, worker=worker, shard=worker, steps=args.steps
        )
        results.append(result)
        verified = verify_result(result)
        print(
            f"  worker {worker}: {result.steps:>3} steps | {result.tokens:>6} tokens | "
            f"loss {result.losses[0]:.3f} -> {result.losses[-1]:.3f} | "
            f"val {result.val_loss:.3f} | verified={verified}"
        )
        print(f"            weights {result.weights_digest.hex()[:24]}...")

    averaged = average_params(results)
    eval_tokens = build_corpus(cfg, seed_offset=1000, size=4096)
    print(f"\n  federated average validation loss: {evaluate(averaged, cfg, eval_tokens):.3f}")

    ledger = TrainingWorkLedger()
    accounts = [bytes([index + 1]) * 32 for index in range(args.workers)]
    works = [ledger.submit(result, accounts[index]) for index, result in enumerate(results)]
    print(f"  accepted work units: {len(works)}, total tokens: {ledger.total_tokens()}")

    engine = SettlementEngine()
    for work in works:
        engine.add_event(work.to_event(settlement_day=0, accepted_height=1))
    engine.resolve_disputes(0)
    manifest = engine.freeze(
        day=0,
        pool=POOL_TRAINING,
        shares=PoolShares.l0(),
        current_day=8,
        height=100,
        eligible=accounts,
    )
    print("\nSettlement day 0 (weights are measured tokens)")
    for entry in manifest.entries:
        print(
            f"  {entry.account.hex()[:16]}.. weight {units.format_amount(entry.weight, places=0):>6} "
            f"-> {units.format_amount(entry.allocation)}"
        )
    print(
        f"  user total {units.format_amount(manifest.user_total)} | "
        f"treasury {units.format_amount(manifest.treasury)} | "
        f"unissued {units.format_amount(manifest.unissued)}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="yuki", description="Yuki AI Network local prototype (simulation only)")
    parser.add_argument("--version", action="version", version=f"yuki-prototype {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    schedule = sub.add_parser("schedule", help="print the issuance schedule")
    schedule.add_argument("--months", type=int, nargs="*", help="extra protocol months to print")
    schedule.set_defaults(func=cmd_schedule)

    demo = sub.add_parser("demo", help="run the full settlement lifecycle")
    demo.add_argument("--backup", action="store_true", help="also exercise an encrypted wallet backup")
    demo.set_defaults(func=cmd_demo)

    from . import wallet_cli
    wallet_cli.register(sub)

    verify = sub.add_parser("verify", help="run offline consistency self-checks")
    verify.set_defaults(func=cmd_verify)

    train = sub.add_parser("train", help="run measured local training and settle the tokens")
    train.add_argument("--steps", type=int, default=60, help="optimizer steps per worker")
    train.add_argument("--workers", type=int, default=2, help="number of shards/workers")
    train.add_argument("--batch", type=int, default=16, help="tokens per step")
    train.add_argument("--lr", type=float, default=0.5, help="learning rate")
    train.add_argument("--run-id", default="run-cli-1", help="run identifier used in work unit ids")
    train.set_defaults(func=cmd_train)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"error: {exc}", file=sys.stderr)
        return 1
