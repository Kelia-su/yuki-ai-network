"""Persistent BFT vote journal for double-sign protection."""

from __future__ import annotations

import sqlite3
from pathlib import Path


class VoteJournalError(RuntimeError):
    pass


class SqliteVoteJournal:
    """Durable unique vote record keyed by (height, round, phase, validator).

    The journal is expected to share the operator's chosen SQLite file with
    :class:`yuki.consensus.store.ConsensusStore`, so a single crash cannot
    diverge votes from committed blocks across two database files.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._conn = sqlite3.connect(self.path, isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS bft_votes("
            "height INTEGER NOT NULL, round INTEGER NOT NULL, "
            "phase TEXT NOT NULL, validator TEXT NOT NULL, "
            "block_hash TEXT NOT NULL, "
            "PRIMARY KEY(height, round, phase, validator))")
        self._conn.commit()

    def get(self, height: int, round: int, phase: str, validator: str) -> str | None:
        row = self._conn.execute(
            "SELECT block_hash FROM bft_votes WHERE height=? AND round=? "
            "AND phase=? AND validator=?",
            (int(height), int(round), phase, validator)).fetchone()
        return None if row is None else str(row[0])

    def record(self, height: int, round: int, phase: str, validator: str,
               block_hash: str) -> None:
        prior = self.get(height, round, phase, validator)
        if prior is not None:
            if prior != block_hash:
                raise VoteJournalError(
                    "validator already voted a different block at this height/round/phase")
            return
        self._conn.execute(
            "INSERT INTO bft_votes(height, round, phase, validator, block_hash) "
            "VALUES(?, ?, ?, ?, ?)",
            (int(height), int(round), phase, validator, block_hash))
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
