"""Simulated execution layer: finality, delays and reorganization recovery.

Section 16.4(5): execute, mark pending, confirm only after preannounced
finality, and retry idempotently on timeout.  Section 14.3: a reorganization or
uncertain minting pauses the affected instructions while the historical
statistics remain available.

The chain here is deliberately trivial — blocks, a mempool and a confirmation
depth.  What is *not* trivial is the recovery rule, and that is the part worth
testing: after a reorg the instruction is reverted and then retried **with the
same idempotency key and the same frozen amount**.  Recomputing the payout at
recovery time would be a consensus bug in a real system; here it is just a
normal test failure.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from . import canonical
from .settlement import (
    STATUS_PENDING,
    ExecutionLedger,
    SettlementManifest,
)


class ChainError(ValueError):
    pass


@dataclass(frozen=True)
class Block:
    height: int
    tx_ids: tuple[str, ...]


class SimulatedChain:
    """Toy chain with confirmation depth and reorg support."""

    def __init__(self, *, finality_depth: int = 3) -> None:
        if finality_depth < 1:
            raise ChainError("finality_depth must be at least 1")
        self.finality_depth = finality_depth
        self._height = 0
        self._blocks: list[Block] = []
        self._mempool: list[str] = []
        self._mempool_set: set[str] = set()
        self._mined_at: dict[str, int] = {}
        self._reported_final: set[str] = set()

    @property
    def height(self) -> int:
        return self._height

    @property
    def blocks(self) -> tuple[Block, ...]:
        return tuple(self._blocks)

    @property
    def mempool(self) -> tuple[str, ...]:
        return tuple(self._mempool)

    def submit(self, tx_id: str) -> str:
        if not tx_id:
            raise ChainError("tx id must not be empty")
        if tx_id in self._mined_at:
            raise ChainError(f"transaction {tx_id} is already mined")
        if tx_id in self._mempool_set:
            return tx_id
        self._mempool.append(tx_id)
        self._mempool_set.add(tx_id)
        return tx_id

    def mine(self, tx_ids: list[str] | None = None) -> Block:
        """Mine a block; with no argument, drain the mempool."""
        if tx_ids is None:
            batch = list(self._mempool)
        else:
            batch = []
            for tx_id in tx_ids:
                if tx_id not in self._mempool_set:
                    raise ChainError(f"transaction {tx_id} is not in the mempool")
                batch.append(tx_id)
        for tx_id in batch:
            self._mempool.remove(tx_id)
            self._mempool_set.discard(tx_id)
        self._height += 1
        block = Block(height=self._height, tx_ids=tuple(batch))
        self._blocks.append(block)
        for tx_id in batch:
            self._mined_at[tx_id] = self._height
        return block

    def confirmations(self, tx_id: str) -> int:
        mined_at = self._mined_at.get(tx_id)
        if mined_at is None:
            return 0
        return self._height - mined_at + 1

    def is_final(self, tx_id: str) -> bool:
        return self.confirmations(tx_id) >= self.finality_depth

    def finalize(self) -> list[str]:
        """Return newly final transactions (each reported once)."""
        ready = [
            tx_id
            for tx_id in self._mined_at
            if self.is_final(tx_id) and tx_id not in self._reported_final
        ]
        self._reported_final.update(ready)
        return ready

    def reorg(self, depth: int) -> list[str]:
        """Drop the last ``depth`` blocks; their transactions return to the mempool."""
        if depth < 1:
            raise ChainError("reorg depth must be at least 1")
        if depth > len(self._blocks):
            raise ChainError(
                f"cannot reorg {depth} blocks, chain only has {len(self._blocks)}"
            )
        removed = self._blocks[-depth:]
        self._blocks = self._blocks[:-depth]
        self._height = self._blocks[-1].height if self._blocks else 0
        reverted: list[str] = []
        for block in reversed(removed):
            for tx_id in block.tx_ids:
                self._mined_at.pop(tx_id, None)
                self._reported_final.discard(tx_id)
                self._mempool.insert(0, tx_id)
                self._mempool_set.add(tx_id)
                reverted.append(tx_id)
        return reverted


class SettlementRunner:
    """Wires frozen manifests to the execution ledger and the toy chain."""

    def __init__(self, chain: SimulatedChain, ledger: ExecutionLedger) -> None:
        self.chain = chain
        self.ledger = ledger

    def _tx_id(self, key: str, attempt: int) -> str:
        digest = hashlib.sha256(
            canonical.tagged(
                b"YUKI/v0.7/execution-tx",
                canonical.blob(key.encode()) + canonical.u32(attempt),
            )
        ).hexdigest()
        return "0x" + digest[:40]

    def submit_manifest(self, manifest: SettlementManifest) -> dict[str, str]:
        instructions = self.ledger.execute(manifest)
        mapping: dict[str, str] = {}
        for instruction in instructions:
            if instruction.status != STATUS_PENDING:
                continue
            tx_id = self._tx_id(instruction.key, instruction.attempts)
            self.chain.submit(tx_id)
            self.ledger.bind_transaction(instruction.key, tx_id)
            mapping[instruction.key] = tx_id
        return mapping

    def mine(self) -> int:
        """Mine one block and confirm anything that reached finality."""
        block = self.chain.mine()
        for tx_id in self.chain.finalize():
            instruction = self.ledger.lookup_by_tx(tx_id)
            if instruction is not None and instruction.status == STATUS_PENDING:
                self.ledger.confirm(tx_id)
        return block.height

    def mine_until_final(self, *, max_blocks: int = 64) -> int:
        """Mine until the mempool is empty *and* early transactions are final."""
        mined = 0
        while self.chain.mempool and mined < max_blocks:
            self.mine()
            mined += 1
        for _ in range(self.chain.finality_depth):
            self.mine()
            mined += 1
        return mined

    def handle_reorg(self, depth: int) -> list[str]:
        """Revert affected instructions and retry them with the same key."""
        affected = self.chain.reorg(depth)
        retried: list[str] = []
        for tx_id in affected:
            instruction = self.ledger.lookup_by_tx(tx_id)
            if instruction is None:
                continue
            self.ledger.revert(tx_id)
            retried_instruction = self.ledger.retry(instruction.key)
            new_tx = self._tx_id(retried_instruction.key, retried_instruction.attempts)
            self.chain.submit(new_tx)
            self.ledger.bind_transaction(retried_instruction.key, new_tx)
            retried.append(new_tx)
        return retried
