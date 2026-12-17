"""SQLite persistence for the consensus prototype.

Stores committed blocks/certificates, the current BFT height/round/step and
individual votes. Vote + engine state and block + certificate + engine state multi-row
updates are grouped in single SQLite transactions.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager, nullcontext
from pathlib import Path


class ConsensusStoreError(RuntimeError):
    pass


class ConsensusStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        for stmt in [
            """CREATE TABLE IF NOT EXISTS consensus_blocks(
                height INTEGER PRIMARY KEY,
                hash TEXT NOT NULL,
                block_json TEXT NOT NULL
            )""",
            """CREATE TABLE IF NOT EXISTS consensus_certificates(
                height INTEGER PRIMARY KEY,
                certificate_json TEXT NOT NULL
            )""",
            """CREATE TABLE IF NOT EXISTS consensus_state(
                id INTEGER PRIMARY KEY CHECK (id = 1),
                height INTEGER NOT NULL,
                round INTEGER NOT NULL,
                committed INTEGER NOT NULL,
                proposal_hash TEXT,
                engine_json TEXT
            )""",
            """CREATE TABLE IF NOT EXISTS consensus_votes(
                height INTEGER NOT NULL,
                round INTEGER NOT NULL,
                phase TEXT NOT NULL,
                validator TEXT NOT NULL,
                block_hash TEXT NOT NULL,
                signature TEXT NOT NULL,
                PRIMARY KEY (height, round, phase, validator)
            )""",
        ]:
            self._conn.execute(stmt)
        columns = {row[1] for row in self._conn.execute(
            "PRAGMA table_info(consensus_state)").fetchall()}
        if "engine_json" not in columns:
            self._conn.execute(
                "ALTER TABLE consensus_state ADD COLUMN engine_json TEXT")
        self._conn.commit()

    @contextmanager
    def transaction(self):
        """Yield one SQLite transaction for atomic multi-row updates."""
        with self._conn:
            yield self._conn

    def save_block(self, height: int, block_hash: str, block_json: str,
                   certificate_json: str, *, conn=None) -> None:
        with (self._conn if conn is None else nullcontext()):
            target = self._conn if conn is None else conn
            target.execute(
                "INSERT OR REPLACE INTO consensus_blocks(height, hash, block_json) "
                "VALUES(?, ?, ?)", (height, block_hash, block_json))
            target.execute(
                "INSERT OR REPLACE INTO consensus_certificates(height, certificate_json) "
                "VALUES(?, ?)", (height, certificate_json))

    def save_state(self, *, height: int, round_no: int, committed: bool,
                   proposal_hash: str | None,
                   engine_json: str | None = None, conn=None) -> None:
        with (self._conn if conn is None else nullcontext()):
            target = self._conn if conn is None else conn
            target.execute(
                "INSERT INTO consensus_state(id, height, round, committed, "
                "proposal_hash, engine_json) VALUES(1, ?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET height=excluded.height, "
                "round=excluded.round, committed=excluded.committed, "
                "proposal_hash=excluded.proposal_hash, "
                "engine_json=excluded.engine_json",
                (height, round_no, 1 if committed else 0, proposal_hash,
                 engine_json))

    def save_vote(self, *, height: int, round_no: int, phase: str,
                  validator: str, block_hash: str, signature: str,
                  conn=None) -> None:
        with (self._conn if conn is None else nullcontext()):
            target = self._conn if conn is None else conn
            row = target.execute(
                "SELECT block_hash, signature FROM consensus_votes "
                "WHERE height=? AND round=? AND phase=? AND validator=?",
                (height, round_no, phase, validator)).fetchone()
            if row is not None:
                if (str(row["block_hash"]) != block_hash
                        or str(row["signature"]) != signature):
                    raise ConsensusStoreError(
                        "validator already signed a different value for this round")
                return
            target.execute(
                "INSERT INTO consensus_votes"
                "(height, round, phase, validator, block_hash, signature) "
                "VALUES(?, ?, ?, ?, ?, ?)",
                (height, round_no, phase, validator, block_hash, signature))

    def load_blocks(self) -> list[tuple[int, str, str]]:
        rows = self._conn.execute(
            "SELECT b.height, b.block_json, c.certificate_json "
            "FROM consensus_blocks b JOIN consensus_certificates c USING(height) "
            "ORDER BY b.height").fetchall()
        return [(int(row[0]), str(row[1]), str(row[2])) for row in rows]

    def load_state(self) -> dict:
        row = self._conn.execute(
            "SELECT height, round, committed, proposal_hash, engine_json "
            "FROM consensus_state WHERE id = 1").fetchone()
        if row is None:
            return {"height": 0, "round": 0, "committed": False,
                    "proposal_hash": None, "engine_json": None}
        return {"height": int(row["height"]), "round": int(row["round"]),
                "committed": bool(row["committed"]),
                "proposal_hash": row["proposal_hash"],
                "engine_json": row["engine_json"]}

    def load_votes(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT height, round, phase, validator, block_hash, signature "
            "FROM consensus_votes ORDER BY height, round, phase, validator"
        ).fetchall()
        return [dict(row) for row in rows]

    def close(self) -> None:
        self._conn.close()
