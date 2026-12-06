"""Persistent block storage and finality marking.

Two things the in-memory demo lacked:

* **Persistence** - headers are appended to a JSONL file and reloaded on start,
  so a restart resumes from the last height instead of rebuilding from genesis.
* **Finality** - a block becomes final only after its seven-day appeal window
  closes, matching the settlement freeze rule already used for payouts.  The
  marker is a separate file so finality can be re-derived and audited rather
  than trusted.

Both are deliberately plain files: the prototype must survive a reboot on a
1.2 GiB VPS, not run a database.
"""

from __future__ import annotations

import json
from pathlib import Path

from .chain import BLOCKS_PER_DAY, SECONDS_PER_BLOCK, BlockHeader, verify_chain

APPEAL_DAYS = 7
APPEAL_SLOTS = APPEAL_DAYS * 24 * 60 * 60 // SECONDS_PER_BLOCK  # 700 blocks


class BlockStoreError(ValueError):
    pass


class BlockStore:
    """Append-only JSONL of block headers."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.marker_path = self.path.with_suffix(self.path.suffix + ".final")
        self.path.parent.mkdir(parents=True, exist_ok=True)

    # -- writing -----------------------------------------------------------

    def append(self, header: BlockHeader) -> None:
        existing = self.load()
        if existing:
            if header.index != existing[-1].index + 1:
                raise BlockStoreError(
                    f"cannot append block {header.index}, store head is {existing[-1].index}"
                )
            if header.previous_hash != existing[-1].hash:
                raise BlockStoreError(
                    f"block {header.index} does not link to {existing[-1].index}"
                )
        elif header.index != 0:
            raise BlockStoreError("the first stored block must be index 0")
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(header.to_dict()) + "\n")

    # -- reading -----------------------------------------------------------

    def load(self) -> list[BlockHeader]:
        if not self.path.exists():
            return []
        headers = []
        for number, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                headers.append(BlockHeader.from_dict(json.loads(line)))
            except Exception as exc:  # noqa: BLE001
                raise BlockStoreError(f"corrupt block at line {number}: {exc}") from exc
        verify_chain(headers)
        return headers

    def head(self) -> BlockHeader | None:
        headers = self.load()
        return headers[-1] if headers else None

    def height(self) -> int:
        head = self.head()
        return -1 if head is None else head.index

    # -- finality ----------------------------------------------------------

    def final_height(self, current_slot: int) -> int:
        """Highest block index whose appeal window has closed, or -1."""
        headers = self.load()
        final = -1
        for header in headers:
            if current_slot - header.slot >= APPEAL_SLOTS:
                final = header.index
            else:
                break
        return final

    def mark_final(self, current_slot: int) -> int:
        """Persist the final height derived from the chain and the clock."""
        final = self.final_height(current_slot)
        if final < 0:
            return -1
        self.marker_path.write_text(
            json.dumps({"final_height": final, "current_slot": current_slot,
                        "appeal_slots": APPEAL_SLOTS}),
            encoding="utf-8",
        )
        return final

    def read_marker(self) -> dict | None:
        if not self.marker_path.exists():
            return None
        return json.loads(self.marker_path.read_text(encoding="utf-8"))

    def audit_finality(self, current_slot: int) -> None:
        """Fail if the marker claims more final blocks than the clock allows."""
        marker = self.read_marker()
        if marker is None:
            return
        allowed = self.final_height(current_slot)
        if marker["final_height"] > allowed:
            raise BlockStoreError(
                f"marker claims final height {marker['final_height']} but only {allowed} is allowed"
            )


def slots_for_days(days: float) -> int:
    return int(days * 24 * 60 * 60 // SECONDS_PER_BLOCK)


def blocks_per_day() -> int:
    return BLOCKS_PER_DAY
