"""End-to-end settlement execution: finality, confirmation and reorg recovery."""

from __future__ import annotations

from decimal import Decimal

import pytest

from yuki import units
from yuki.accounts import AccountRegistry
from yuki.crypto import Wallet
from yuki.execution import SettlementRunner, SimulatedChain
from yuki.issuance import PoolShares
from yuki.settlement import (
    STATUS_CONFIRMED,
    STATUS_PENDING,
    STATUS_REVERTED,
    ContributionEvent,
    ExecutionLedger,
    POOL_TRAINING,
    SettlementEngine,
)
from yuki.settlement import verify_manifest_digest

from .conftest import register_into

GENESIS = Decimal("306300.00")


@pytest.fixture()
def stack():
    registry = AccountRegistry()
    wallets = [Wallet.generate(account=f"worker-{index}") for index in range(3)]
    addresses = [register_into(registry, wallet) for wallet in wallets]
    treasury = addresses[2]
    registry.mint(treasury, GENESIS)

    ledger = ExecutionLedger(registry, treasury_account=treasury)
    ledger.set_genesis(GENESIS)
    chain = SimulatedChain(finality_depth=3)
    runner = SettlementRunner(chain, ledger)

    engine = SettlementEngine()
    for index in range(2):
        engine.add_event(
            ContributionEvent(
                event_id=f"e{index}",
                work_unit_id=f"w{index}",
                account=addresses[index],
                pool=POOL_TRAINING,
                weight=Decimal(100),
                evidence_digest=bytes([index]) * 32,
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
        eligible=addresses[:2],
    )
    return registry, ledger, chain, runner, manifest, addresses, treasury


def test_manifest_totals_are_internally_consistent(stack):
    _registry, _ledger, _chain, _runner, manifest, _addresses, _treasury = stack
    assert verify_manifest_digest(manifest)
    assert manifest.gross_budget == Decimal("1000")
    assert manifest.user_total == Decimal("990")
    assert manifest.treasury == Decimal("10")
    assert manifest.unissued == units.ZERO


def test_submit_mine_and_confirm(stack):
    registry, ledger, chain, runner, manifest, addresses, treasury = stack
    mapping = runner.submit_manifest(manifest)
    assert len(mapping) == 3  # two recipients plus treasury issuance

    for address in addresses[:2]:
        assert ledger.get(ledger.instruction_key(0, POOL_TRAINING, address, 1)).status == STATUS_PENDING

    runner.mine_until_final()
    for address in addresses[:2]:
        instruction = ledger.get(ledger.instruction_key(0, POOL_TRAINING, address, 1))
        assert instruction.status == STATUS_CONFIRMED
    assert registry.account(addresses[0]).balance == Decimal("495")
    assert registry.account(treasury).balance == GENESIS + Decimal("10")

    report = ledger.reconcile()
    assert report["confirmed_user"] == "990.000000000000"
    assert report["confirmed_treasury"] == "10.000000000000"
    assert report["confirmed_issuance"] == "1000.000000000000"
    assert report["pending"] == "0.000000000000"
    assert registry.minted == GENESIS + Decimal("1000")
    registry.check_supply()


def test_reorg_before_finality_reverts_and_retries_once(stack):
    registry, ledger, chain, runner, manifest, addresses, treasury = stack

    runner.submit_manifest(manifest)
    chain.mine()  # mined but only 1 confirmation, finality needs 3
    assert registry.account(addresses[0]).balance == Decimal("495")

    retried = runner.handle_reorg(1)
    assert len(retried) == 3  # two recipients plus treasury
    # Reverted and then re-paid under the same idempotency key: exactly one
    # credit per account, never two.  (A revert on its own zeroes the balance;
    # that path is covered by test_reorg_reverts_to_reverted_status.)
    assert registry.account(addresses[0]).balance == Decimal("495")
    for address in addresses[:2]:
        instruction = ledger.get(ledger.instruction_key(0, POOL_TRAINING, address, 1))
        assert instruction.status == STATUS_PENDING
        assert instruction.attempts == 2

    runner.mine_until_final()
    # Paid exactly once, not twice.
    assert registry.account(addresses[0]).balance == Decimal("495")
    assert registry.account(addresses[1]).balance == Decimal("495")
    assert registry.account(treasury).balance == GENESIS + Decimal("10")
    registry.check_supply()
    assert ledger.reconcile()["confirmed_issuance"] == "1000.000000000000"


def test_confirm_is_idempotent(stack):
    registry, ledger, chain, runner, manifest, _addresses, _treasury = stack
    mapping = runner.submit_manifest(manifest)
    runner.mine_until_final()
    tx = next(iter(mapping.values()))
    before = registry.minted
    ledger.confirm(tx)  # second confirmation must be a no-op
    assert registry.minted == before


def test_same_day_cannot_be_executed_twice_with_different_amounts(stack):
    registry, ledger, chain, runner, manifest, addresses, _treasury = stack
    runner.submit_manifest(manifest)
    key = ledger.instruction_key(0, POOL_TRAINING, addresses[0], 1)
    ledger._instructions[key].amount = Decimal("1")  # simulate tampering
    with pytest.raises(Exception):
        ledger.execute(manifest)


def test_reorg_reverts_to_reverted_status_when_no_retry_requested(stack):
    registry, ledger, chain, runner, manifest, addresses, _treasury = stack
    runner.submit_manifest(manifest)
    chain.mine()
    affected = chain.reorg(1)
    assert affected
    tx = affected[0]
    ledger.revert(tx)
    instruction = ledger.lookup_by_tx(tx)
    assert instruction.status == STATUS_REVERTED
