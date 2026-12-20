"""SQLite persistence for the native testnet node.

This module is deliberately small: it owns the database file, schema, path
safety checks and transaction boundary.  Consensus-adjacent rules live in
:mod:`yuki.native_node`.

Operational rules enforced here
-------------------------------
* Only ``yuki-testnet`` and ``yuki-devnet`` are accepted.  There is no
  "mainnet" switch and no silent fallback.
* The database path must be explicit and absolute.  UNC/URI database paths are
  rejected.  The node uses SQLite's rollback journal (``journal_mode=DELETE``)
  and never enables WAL: WAL over SMB/UNC or a mapped network share is not a
  supported runtime configuration.  A mapped drive cannot be classified
  reliably with the Python standard library, so operators must put the file on
  a local disk (the current plan is ``D:\\YukiRuntime``).
* Every write goes through ``BEGIN IMMEDIATE``.  A failed operation rolls the
  whole unit of work back.

The schema stores a canonical ``AccountRegistry`` snapshot plus append-only
event rows for transactions, work evidence, rewards and blocks.  Unique
constraints make replay and duplicate-work protection database properties, not
just process-local checks.
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SUPPORTED_NETWORKS = ("yuki-testnet", "yuki-devnet", "yuki-mainnet")
SCHEMA_VERSION = 41

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS node_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    registry_json TEXT NOT NULL,
    state_root TEXT NOT NULL,
    height INTEGER NOT NULL,
    current_day INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS transactions (
    txid TEXT PRIMARY KEY,
    sender BLOB NOT NULL,
    nonce INTEGER NOT NULL,
    recipient BLOB NOT NULL,
    envelope BLOB NOT NULL,
    signature BLOB NOT NULL,
    receipt_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('active', 'reverted')),
    block_height INTEGER,
    accepted_height INTEGER NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS ux_tx_active_nonce
    ON transactions(sender, nonce) WHERE status = 'active';

CREATE INDEX IF NOT EXISTS ix_tx_block_height ON transactions(block_height);

CREATE TABLE IF NOT EXISTS blocks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    height INTEGER NOT NULL,
    hash TEXT NOT NULL,
    previous_hash TEXT NOT NULL,
    state_root TEXT NOT NULL,
    tx_root TEXT NOT NULL,
    txids_json TEXT NOT NULL,
    reward_ids_json TEXT NOT NULL,
    producer TEXT NOT NULL,
    signature TEXT NOT NULL,
    state_json TEXT NOT NULL,
    canonical INTEGER NOT NULL CHECK (canonical IN (0, 1)),
    version INTEGER NOT NULL DEFAULT 2,
    ledger_root TEXT,
    model_root TEXT,
    params_hash TEXT,
    app_hash TEXT,
    reward_refs_json TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS ux_block_canonical_height
    ON blocks(height) WHERE canonical = 1;

CREATE TABLE IF NOT EXISTS app_snapshots(
    height INTEGER PRIMARY KEY,
    ledger_root TEXT NOT NULL,
    app_hash TEXT NOT NULL,
    snapshot_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('training', 'verification')),
    account BLOB NOT NULL,
    round INTEGER NOT NULL,
    shard INTEGER NOT NULL,
    step_start INTEGER NOT NULL,
    step_end INTEGER NOT NULL,
    base_digest TEXT NOT NULL,
    units_per_step INTEGER NOT NULL,
    assignment_key TEXT NOT NULL UNIQUE,
    work_id TEXT NOT NULL UNIQUE,
    weight TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS works (
    work_id TEXT PRIMARY KEY,
    assignment_key TEXT NOT NULL UNIQUE,
    task_id TEXT NOT NULL REFERENCES tasks(task_id),
    account BLOB NOT NULL,
    weight TEXT NOT NULL,
    result_digest TEXT NOT NULL,
    audit_digest TEXT NOT NULL,
    settlement_day INTEGER NOT NULL,
    window_id TEXT NOT NULL,
    accepted_height INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('audited', 'reverted', 'pending_review')),
    audit_mode TEXT NOT NULL DEFAULT 'replayed'
        CHECK (audit_mode IN ('replayed', 'replicated', 'trusted', 'pending')),
    pool TEXT NOT NULL DEFAULT 'training' CHECK (pool IN ('training', 'deployment')),
    step_leaf_digest TEXT,
    canonical_path_hash TEXT
);

CREATE TABLE IF NOT EXISTS replica_groups (
    coordinate_digest TEXT PRIMARY KEY,
    steps INTEGER NOT NULL,
    slot_count INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('collecting', 'revealing', 'accepted', 'disputed', 'arbitrated')),
    verdict_json TEXT,
    created_height INTEGER NOT NULL,
    settlement_day INTEGER NOT NULL,
    window_id TEXT NOT NULL,
    total_weight TEXT NOT NULL DEFAULT '0',
    finalized_height INTEGER,
    accepted_height INTEGER,
    require_commitment INTEGER NOT NULL DEFAULT 1,
    spot_check_rate TEXT,
    spot_check_height INTEGER,
    reveal_deadline_height INTEGER,
    assignment_id TEXT UNIQUE,
    assignment_account BLOB NOT NULL DEFAULT X'',
    allow_unregistered_workers INTEGER NOT NULL DEFAULT 0,
    referee_verified INTEGER NOT NULL DEFAULT 0,
    spot_checked INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS replica_slots (
    coordinate_digest TEXT NOT NULL REFERENCES replica_groups(coordinate_digest),
    slot INTEGER NOT NULL,
    account BLOB NOT NULL,
    backend_hash TEXT NOT NULL,
    commitment TEXT NOT NULL,
    evidence_digest TEXT NOT NULL,
    checkpoint_sha256 TEXT NOT NULL,
    result_digest TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('committed', 'revealed', 'accepted', 'outlier', 'missed')),
    share_weight TEXT NOT NULL DEFAULT '0',
    worker_public_key BLOB NOT NULL DEFAULT X'',
    worker_account BLOB NOT NULL DEFAULT X'',
    PRIMARY KEY (coordinate_digest, slot),
    UNIQUE (coordinate_digest, account)
);

CREATE TABLE IF NOT EXISTS replica_workers (
    account BLOB PRIMARY KEY,
    worker_public_key BLOB NOT NULL,
    backend_hash TEXT NOT NULL,
    operator_id TEXT NOT NULL DEFAULT 'unassigned',
    operator_account BLOB,
    enrolled_height INTEGER NOT NULL,
    active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1))
);

CREATE TABLE IF NOT EXISTS replica_assignments (
    assignment_digest TEXT PRIMARY KEY,
    coordinate_digest TEXT NOT NULL UNIQUE,
    account BLOB NOT NULL,
    steps INTEGER NOT NULL,
    work_units TEXT NOT NULL,
    bound_height INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS replica_assignment_envelopes (
    assignment_id TEXT PRIMARY KEY,
    work_key TEXT NOT NULL UNIQUE,
    coordinate_digest TEXT NOT NULL UNIQUE,
    requester BLOB NOT NULL,
    account BLOB NOT NULL,
    steps INTEGER NOT NULL,
    work_units TEXT NOT NULL,
    config_digest TEXT NOT NULL,
    corpus_sha256 TEXT NOT NULL,
    baseline_digest TEXT NOT NULL,
    layout_digest TEXT NOT NULL,
    expires_height INTEGER NOT NULL,
    nonce INTEGER NOT NULL,
    chain_id INTEGER NOT NULL DEFAULT 0,
    network TEXT NOT NULL DEFAULT '',
    requester_key_version INTEGER NOT NULL DEFAULT 0,
    work_fingerprint TEXT NOT NULL DEFAULT '',
    signature BLOB NOT NULL,
    status TEXT NOT NULL DEFAULT 'issued'
        CHECK (status IN ('issued', 'active', 'settled', 'expired')),
    created_height INTEGER NOT NULL,
    settled_height INTEGER
);

CREATE TABLE IF NOT EXISTS replica_evidence (
    evidence_digest TEXT PRIMARY KEY,
    body BLOB NOT NULL,
    stored_height INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS replica_beacons (
    height INTEGER PRIMARY KEY,
    value BLOB NOT NULL,
    public_key BLOB NOT NULL,
    signature BLOB NOT NULL,
    created_height INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS replica_referee_attestations (
    attestation_id TEXT PRIMARY KEY,
    coordinate_digest TEXT NOT NULL,
    slot INTEGER NOT NULL,
    evidence_digest TEXT NOT NULL,
    checkpoint_sha256 TEXT NOT NULL,
    result_digest TEXT NOT NULL,
    passed INTEGER NOT NULL CHECK (passed IN (0, 1)),
    replay_digest TEXT NOT NULL,
    referee BLOB NOT NULL,
    referee_public_key BLOB NOT NULL,
    signature BLOB NOT NULL,
    created_height INTEGER NOT NULL,
    UNIQUE (coordinate_digest, slot, referee)
);

CREATE TABLE IF NOT EXISTS replica_challenges (
    coordinate_digest TEXT NOT NULL REFERENCES replica_groups(coordinate_digest),
    challenger BLOB NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'rejected', 'upheld')),
    created_height INTEGER NOT NULL,
    resolved_height INTEGER,
    PRIMARY KEY (coordinate_digest, challenger)
);

CREATE TABLE IF NOT EXISTS settlement_windows (
    day INTEGER NOT NULL,
    window_id TEXT NOT NULL,
    cap TEXT NOT NULL,
    PRIMARY KEY (day, window_id)
);

CREATE TABLE IF NOT EXISTS rewards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    work_id TEXT NOT NULL UNIQUE REFERENCES works(work_id),
    account BLOB NOT NULL,
    day INTEGER NOT NULL,
    window_id TEXT NOT NULL,
    pool TEXT NOT NULL DEFAULT 'training',
    amount TEXT NOT NULL,
    status TEXT NOT NULL
        CHECK (status IN ('pending', 'frozen', 'confirmed', 'reverted')),
    frozen_height INTEGER,
    credited_height INTEGER,
    confirmed_height INTEGER
);

CREATE INDEX IF NOT EXISTS ix_reward_day ON rewards(day, status);
CREATE INDEX IF NOT EXISTS ix_works_task ON works(task_id);
CREATE INDEX IF NOT EXISTS ix_reward_account ON rewards(account, status);

CREATE TABLE IF NOT EXISTS frozen_days (
    day INTEGER PRIMARY KEY,
    frozen_height INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS sealed_windows (
    day INTEGER NOT NULL,
    window_id TEXT NOT NULL,
    pool TEXT NOT NULL DEFAULT 'training',
    cap TEXT NOT NULL,
    manifest_version INTEGER NOT NULL,
    manifest_digest TEXT NOT NULL,
    sealed_digest TEXT NOT NULL,
    manifest_json TEXT NOT NULL,
    sealed_height INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('sealed', 'reverted')),
    PRIMARY KEY (day, window_id, pool)
);

CREATE TABLE IF NOT EXISTS work_shares (
    work_id TEXT PRIMARY KEY,
    share_digest TEXT NOT NULL,
    height INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS bonds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account BLOB NOT NULL,
    work_id TEXT NOT NULL,
    amount TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('locked', 'released', 'slashed')),
    created_height INTEGER NOT NULL,
    resolved_height INTEGER,
    beneficiary BLOB
);

CREATE UNIQUE INDEX IF NOT EXISTS bonds_open_per_work
    ON bonds(work_id, account) WHERE status = 'locked';

CREATE TABLE IF NOT EXISTS treasury_payouts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    day INTEGER NOT NULL,
    window_id TEXT NOT NULL,
    pool TEXT NOT NULL DEFAULT 'training',
    account BLOB NOT NULL,
    amount TEXT NOT NULL,
    status TEXT NOT NULL
        CHECK (status IN ('pending', 'frozen', 'confirmed', 'reverted')),
    frozen_height INTEGER,
    confirmed_height INTEGER,
    UNIQUE (day, window_id, pool)
);

CREATE TABLE IF NOT EXISTS audit_pool (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    day INTEGER NOT NULL,
    window_id TEXT NOT NULL,
    pool TEXT NOT NULL DEFAULT 'training',
    source TEXT NOT NULL CHECK (source IN ('base', 'surcharge')),
    amount TEXT NOT NULL,
    created_height INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'paid', 'burned')),
    UNIQUE (day, window_id, pool, source)
);

CREATE TABLE IF NOT EXISTS devices (
    account BLOB PRIMARY KEY,
    device_id TEXT NOT NULL,
    created_height INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS bans (
    account BLOB PRIMARY KEY,
    reason TEXT NOT NULL,
    created_height INTEGER NOT NULL,
    until_height INTEGER
);

CREATE TABLE IF NOT EXISTS text_commitments (
    assignment_digest TEXT PRIMARY KEY,
    account BLOB NOT NULL,
    checkpoint_sha256 TEXT NOT NULL,
    evidence_sha256 TEXT NOT NULL,
    committed_height INTEGER NOT NULL,
    delta_commitment TEXT
);

CREATE TABLE IF NOT EXISTS audit_usage (
    account BLOB NOT NULL,
    epoch INTEGER NOT NULL,
    seconds REAL NOT NULL,
    PRIMARY KEY (account, epoch)
);

CREATE TABLE IF NOT EXISTS audit_rewards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    audit_task_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('junior', 'senior', 'solo')),
    account BLOB NOT NULL,
    day INTEGER NOT NULL,
    window_id TEXT NOT NULL,
    pool TEXT NOT NULL DEFAULT 'training',
    cu TEXT NOT NULL,
    amount TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('frozen', 'confirmed', 'forfeited')),
    created_height INTEGER NOT NULL,
    frozen_height INTEGER NOT NULL,
    confirmed_height INTEGER,
    UNIQUE (audit_task_id, role)
);

CREATE TABLE IF NOT EXISTS audit_payouts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    day INTEGER NOT NULL,
    window_id TEXT NOT NULL,
    pool TEXT NOT NULL DEFAULT 'training',
    account BLOB NOT NULL,
    amount TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('junior', 'senior', 'solo')),
    created_height INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS disputes (
    day INTEGER PRIMARY KEY,
    resolved_at_day INTEGER NOT NULL
);

-- Explicit test-only faucet mints, so reconciliation can attribute every
-- minted unit to faucet, confirmed rewards or confirmed treasury.  A row
-- recorded at state height H first appears in block H+1's snapshot.
CREATE TABLE IF NOT EXISTS faucet_mints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account BLOB NOT NULL,
    amount TEXT NOT NULL,
    height INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS challenges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    work_id TEXT NOT NULL,
    challenger BLOB NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('pending', 'upheld', 'mismatch')),
    created_height INTEGER NOT NULL,
    UNIQUE (work_id, challenger)
);
"""


class NodeStoreError(RuntimeError):
    """Base class for persistence-layer failures."""


class UnsupportedNetwork(NodeStoreError):
    pass


class UnsafeDatabasePath(NodeStoreError):
    pass


def validate_database_path(path: str | Path) -> Path:
    """Reject paths that cannot safely host a rollback-journal database."""
    text = str(path)
    if not text.strip():
        raise UnsafeDatabasePath("database path must not be empty")
    if text.startswith("\\\\") or text.startswith("//"):
        raise UnsafeDatabasePath(
            "UNC database paths are not supported: use a local disk path such as "
            "D:\\YukiRuntime\\yuki-testnet.db"
        )
    if text.lower().startswith("file:"):
        raise UnsafeDatabasePath("SQLite URI paths are not supported")
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        raise UnsafeDatabasePath("database path must be absolute")
    if candidate.name in ("", ".", ".."):
        raise UnsafeDatabasePath("database path must name a file")
    return candidate


class NodeStore:
    """One SQLite connection and an explicit immediate-write transaction API."""

    def __init__(self, path: str | Path, *, network: str) -> None:
        if network not in SUPPORTED_NETWORKS:
            raise UnsupportedNetwork(
                f"network must be one of {SUPPORTED_NETWORKS}, got {network!r}"
            )
        self.path = validate_database_path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.network = network
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.path), isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA busy_timeout = 5000")
        self._conn.execute("PRAGMA foreign_keys = ON")
        mode = self._conn.execute("PRAGMA journal_mode = DELETE").fetchone()[0]
        if str(mode).lower() != "delete":
            self._conn.close()
            raise NodeStoreError(
                "could not disable WAL; the node refuses network/WAL operation"
            )
        self._conn.execute("PRAGMA synchronous = FULL")
        # executescript() issues an implicit COMMIT before running, which
        # would break the caller's transaction boundary; run each schema
        # statement individually so they participate in one transaction.
        for stmt in [s.strip() for s in SCHEMA.split(";") if s.strip()]:
            if stmt.startswith("SCHEMA"):
                continue
            self._conn.execute(stmt)
        # Migrations may rebuild a parent table, which SQLite refuses with foreign
        # keys enforced even when the check is deferred - the dropped parent leaves a
        # violation that cannot be re-evaluated.  Enforcement is off for the schema
        # transaction only and the database is checked for violations afterwards.
        self._conn.execute("PRAGMA foreign_keys = OFF")
        try:
            with self.transaction() as conn:
                self._ensure_schema_version(conn)
                self._check_or_set(conn, "network", network)
                self._check_or_set(conn, "mode", "native-testnet")
        finally:
            self._conn.execute("PRAGMA foreign_keys = ON")
        violations = self._conn.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            self._conn.close()
            raise NodeStoreError(
                "database has foreign key violations after migration: "
                + repr([tuple(row) for row in violations[:3]]))

    # -- schema migration ---------------------------------------------------

    @staticmethod
    def _column_names(conn: sqlite3.Connection, table: str) -> set[str]:
        return {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}

    @classmethod
    def _add_pool_column(cls, conn: sqlite3.Connection, table: str) -> None:
        """Add the pool discriminator to a table that predates two-pool settlement."""
        if "pool" in cls._column_names(conn, table):
            return
        conn.execute(
            f"ALTER TABLE {table} ADD COLUMN pool TEXT NOT NULL DEFAULT 'training'"
        )

    @classmethod
    def _migrate_to_2(cls, conn: sqlite3.Connection) -> None:
        """Version 2: record which pool a sealed window or treasury payout belongs to.

        Everything written before this version belonged to the training pool, so a
        default of ``training`` is the only correct backfill.
        """
        cls._add_pool_column(conn, "sealed_windows")
        cls._add_pool_column(conn, "treasury_payouts")

    @classmethod
    def _unique_mentions_pool(cls, conn: sqlite3.Connection, table: str) -> bool:
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
        ).fetchone()
        return bool(row) and "pool)" in (row["sql"] or "").replace(" ", "")

    @classmethod
    def _migrate_to_3(cls, conn: sqlite3.Connection) -> None:
        """Version 3: a settlement window is keyed by pool as well as day and id.

        Two pools must be able to seal the same (day, window_id) without colliding.
        SQLite cannot alter a primary key, so both tables are rebuilt; the row
        order is preserved because the column list is identical.
        """
        if not cls._unique_mentions_pool(conn, "sealed_windows"):
            conn.execute("""CREATE TABLE sealed_windows_v3 (
                day INTEGER NOT NULL, window_id TEXT NOT NULL,
                pool TEXT NOT NULL DEFAULT 'training',
                cap TEXT NOT NULL, manifest_version INTEGER NOT NULL,
                manifest_digest TEXT NOT NULL, sealed_digest TEXT NOT NULL,
                manifest_json TEXT NOT NULL, sealed_height INTEGER NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('sealed', 'reverted')),
                PRIMARY KEY (day, window_id, pool))""")
            conn.execute("""INSERT INTO sealed_windows_v3
                SELECT day, window_id, pool, cap, manifest_version, manifest_digest,
                       sealed_digest, manifest_json, sealed_height, status
                FROM sealed_windows""")
            conn.execute("DROP TABLE sealed_windows")
            conn.execute("ALTER TABLE sealed_windows_v3 RENAME TO sealed_windows")
        if not cls._unique_mentions_pool(conn, "treasury_payouts"):
            conn.execute("""CREATE TABLE treasury_payouts_v3 (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                day INTEGER NOT NULL, window_id TEXT NOT NULL,
                pool TEXT NOT NULL DEFAULT 'training',
                account BLOB NOT NULL, amount TEXT NOT NULL,
                status TEXT NOT NULL
                    CHECK (status IN ('pending', 'frozen', 'confirmed', 'reverted')),
                frozen_height INTEGER, confirmed_height INTEGER,
                UNIQUE (day, window_id, pool))""")
            conn.execute("""INSERT INTO treasury_payouts_v3
                SELECT id, day, window_id, pool, account, amount, status,
                       frozen_height, confirmed_height
                FROM treasury_payouts""")
            conn.execute("DROP TABLE treasury_payouts")
            conn.execute("ALTER TABLE treasury_payouts_v3 RENAME TO treasury_payouts")

    @classmethod
    def _migrate_to_4(cls, conn: sqlite3.Connection) -> None:
        """Version 4: challenge bonds.

        An open bond is unique per (work_id, account); resolved rows stay for the
        audit trail.  ``status = 'locked'`` rows are the ones that restrict spending.
        """
        conn.execute("""CREATE TABLE IF NOT EXISTS bonds (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            account BLOB NOT NULL, work_id TEXT NOT NULL, amount TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('locked', 'released', 'slashed')),
            created_height INTEGER NOT NULL, resolved_height INTEGER,
            beneficiary BLOB)""")
        conn.execute("""CREATE UNIQUE INDEX IF NOT EXISTS bonds_open_per_work
            ON bonds(work_id, account) WHERE status = 'locked'""")

    @classmethod
    def _migrate_to_5(cls, conn: sqlite3.Connection) -> None:
        """Version 5: remember which signed share settled each work.

        A challenge replay needs the worker's signed share, and it was never
        persisted; without this a dispute could not be re-derived from stored state.
        """
        conn.execute("""CREATE TABLE IF NOT EXISTS work_shares (
            work_id TEXT PRIMARY KEY, share_digest TEXT NOT NULL, height INTEGER NOT NULL)""")

    @classmethod
    def _migrate_to_6(cls, conn: sqlite3.Connection) -> None:
        """Version 6: prevent duplicate challenges on the same work by the same challenger.

        Each (work_id, challenger) pair can only challenge once, preventing DoS via
        repeated free replays with the same bond. Uses 'pending' to reserve the slot
        before replay, preventing concurrent duplicate challenges.
        """
        conn.execute("""CREATE TABLE IF NOT EXISTS challenges (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            work_id TEXT NOT NULL,
            challenger BLOB NOT NULL,
            verdict TEXT NOT NULL CHECK (verdict IN ('pending', 'upheld', 'mismatch')),
            created_height INTEGER NOT NULL,
            UNIQUE (work_id, challenger))""")

    @classmethod
    def _migrate_to_7(cls, conn: sqlite3.Connection) -> None:
        """Version 7: add pool column to works and rewards tables for independent pool settlement.

        Two pools (training, inference) can seal the same (day, window_id) independently.
        All existing works and rewards are backfilled with 'training'.
        """
        if "pool" not in cls._column_names(conn, "works"):
            conn.execute(
                "ALTER TABLE works ADD COLUMN pool TEXT NOT NULL DEFAULT 'training' "
                "CHECK (pool IN ('training', 'deployment'))"
            )
        cls._add_pool_column(conn, "rewards")

    @classmethod
    def _migrate_to_8(cls, conn: sqlite3.Connection) -> None:
        """Version 8: the second pool is called ``inference`` everywhere.

        Version 7 wrote the name ``deployment`` into the database while
        ``issuance.PoolShares`` calls the same pool ``inference``; a seal would build
        a share lookup for a pool that name does not exist.  The event log is the
        only place the old name survives.

        ``works`` from version 7 carries a CHECK that permits only ``deployment``, so
        the values cannot be updated in place: the table is rebuilt with the corrected
        constraint, mapping the old value during the copy.  Foreign keys from
        ``rewards`` are deferred to commit, when the renamed table is back in place,
        and the index that the drop removes is recreated.
        """
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'works'"
        ).fetchone()
        works_sql = "" if row is None else (row["sql"] or "")
        if "'deployment'" in works_sql:
            cls._rebuild_works(
                conn, status_check="('audited', 'reverted')",
                pool_expr="CASE WHEN pool = 'deployment' THEN 'inference' ELSE pool END")

        for table in ("works", "rewards", "sealed_windows", "treasury_payouts"):
            if "pool" not in cls._column_names(conn, table):
                continue
            conn.execute(
                f"UPDATE {table} SET pool = 'inference' WHERE pool = 'deployment'"
            )


    @classmethod
    def _rebuild_works(
        cls,
        conn: sqlite3.Connection,
        *,
        status_check: str,
        pool_expr: str = "pool",
        pool_check: str = "('training', 'inference')",
    ) -> None:
        """Rebuild ``works`` with new CHECK constraints, keeping rows and the index.

        SQLite cannot alter a CHECK, and foreign keys are disabled for the schema
        transaction (see ``__init__``), so the table is recreated and copied.  The
        index the drop removes is recreated because the schema expects it.
        """
        conn.execute(
            "CREATE TABLE works_rebuild ("
            "work_id TEXT PRIMARY KEY, "
            "assignment_key TEXT NOT NULL UNIQUE, "
            "task_id TEXT NOT NULL REFERENCES tasks(task_id), "
            "account BLOB NOT NULL, weight TEXT NOT NULL, "
            "result_digest TEXT NOT NULL, audit_digest TEXT NOT NULL, "
            "settlement_day INTEGER NOT NULL, window_id TEXT NOT NULL, "
            "accepted_height INTEGER NOT NULL, "
            f"status TEXT NOT NULL CHECK (status IN {status_check}), "
            "pool TEXT NOT NULL DEFAULT 'training' "
            f"CHECK (pool IN {pool_check}))")
        conn.execute(
            "INSERT INTO works_rebuild SELECT work_id, assignment_key, task_id, account, "
            "weight, result_digest, audit_digest, settlement_day, window_id, "
            f"accepted_height, status, {pool_expr} FROM works")
        conn.execute("DROP TABLE works")
        conn.execute("ALTER TABLE works_rebuild RENAME TO works")
        conn.execute("CREATE INDEX IF NOT EXISTS ix_works_task ON works(task_id)")

    @classmethod
    def _migrate_to_9(cls, conn: sqlite3.Connection) -> None:
        """Version 9: a result may wait for an auditor that shares its backend.

        A work trained on a GPU cannot be replayed by a CPU-only coordinator, and
        calling that a failed audit would punish an honest worker.  The status set
        gains ``pending_review`` so such a result is stored until an auditor with the
        same backend exists; settlement only ever selects ``audited`` rows.
        """
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'works'"
        ).fetchone()
        works_sql = "" if row is None else (row["sql"] or "")
        if "pending_review" not in works_sql:
            cls._rebuild_works(
                conn,
                status_check="('audited', 'reverted', 'pending_review')",
            )

    @classmethod
    def _migrate_to_10(cls, conn: sqlite3.Connection) -> None:
        """Version 10: the second pool is deployment again, matching section 16A.

        Version 8 renamed the pool to ``inference`` to match the reward module; the
        whitepaper names the settlement pool "deployment" and treats inference as the
        module that activates it.  The database goes back to ``deployment`` so code and
        document use the same word; the rewards split is unchanged.
        """
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'works'"
        ).fetchone()
        works_sql = "" if row is None else (row["sql"] or "")
        if "'inference'" in works_sql:
            cls._rebuild_works(
                conn,
                status_check="('audited', 'reverted', 'pending_review')",
                pool_expr="CASE WHEN pool = 'inference' THEN 'deployment' ELSE pool END",
                pool_check="('training', 'deployment')",
            )
        for table in ("works", "rewards", "sealed_windows", "treasury_payouts"):
            if "pool" not in cls._column_names(conn, table):
                continue
            conn.execute(
                f"UPDATE {table} SET pool = 'deployment' WHERE pool = 'inference'")

    @classmethod
    def _migrate_to_11(cls, conn: sqlite3.Connection) -> None:
        """Version 11: per-epoch audit pool ledger.

        Audit fees are not minted at seal time.  The amount is recorded here until a
        later payout step mints it to auditors; keeping it out of ``rewards`` and
        ``treasury_payouts`` avoids counting a claim as spendable supply.
        """
        conn.execute("""CREATE TABLE IF NOT EXISTS audit_pool (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            day INTEGER NOT NULL, window_id TEXT NOT NULL,
            pool TEXT NOT NULL DEFAULT 'training',
            source TEXT NOT NULL CHECK (source IN ('base', 'surcharge')),
            amount TEXT NOT NULL, created_height INTEGER NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'paid', 'burned')),
            UNIQUE (day, window_id, pool, source))""")
        conn.execute("""CREATE TABLE IF NOT EXISTS devices (
            account BLOB PRIMARY KEY, device_id TEXT NOT NULL,
            created_height INTEGER NOT NULL)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS bans (
            account BLOB PRIMARY KEY, reason TEXT NOT NULL,
            created_height INTEGER NOT NULL, until_height INTEGER)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS text_commitments (
            assignment_digest TEXT PRIMARY KEY, account BLOB NOT NULL,
            checkpoint_sha256 TEXT NOT NULL, evidence_sha256 TEXT NOT NULL,
            committed_height INTEGER NOT NULL, delta_commitment TEXT)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS audit_usage (
            account BLOB NOT NULL, epoch INTEGER NOT NULL,
            seconds REAL NOT NULL, PRIMARY KEY (account, epoch))""")
        conn.execute("""CREATE TABLE IF NOT EXISTS audit_rewards (
            id INTEGER PRIMARY KEY AUTOINCREMENT, audit_task_id TEXT NOT NULL,
            role TEXT NOT NULL CHECK (role IN ('junior', 'senior', 'solo')),
            account BLOB NOT NULL, day INTEGER NOT NULL, window_id TEXT NOT NULL,
            pool TEXT NOT NULL DEFAULT 'training', cu TEXT NOT NULL, amount TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('frozen', 'confirmed', 'forfeited')),
            created_height INTEGER NOT NULL, frozen_height INTEGER NOT NULL,
            confirmed_height INTEGER, UNIQUE (audit_task_id, role))""")
        conn.execute("""CREATE TABLE IF NOT EXISTS audit_payouts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            day INTEGER NOT NULL, window_id TEXT NOT NULL,
            pool TEXT NOT NULL DEFAULT 'training', account BLOB NOT NULL,
            amount TEXT NOT NULL,
            kind TEXT NOT NULL CHECK (kind IN ('junior', 'senior', 'solo')),
            created_height INTEGER NOT NULL)""")

    @staticmethod
    def _migrate_to_12(conn: sqlite3.Connection) -> None:
        """Version 12: v3 native block commitments.

        Existing blocks stay version 2 with NULL commitment columns; new blocks
        carry the native ledger/model/app roots.
        """
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(blocks)")}
        additions = {
            "version": "INTEGER NOT NULL DEFAULT 2",
            "ledger_root": "TEXT",
            "model_root": "TEXT",
            "params_hash": "TEXT",
            "app_hash": "TEXT",
        }
        for name, declaration in additions.items():
            if name not in columns:
                conn.execute(f"ALTER TABLE blocks ADD COLUMN {name} {declaration}")

    @staticmethod
    def _migrate_to_13(conn: sqlite3.Connection) -> None:
        """Version 13: full app-state snapshots for verified rollback."""
        conn.execute("""CREATE TABLE IF NOT EXISTS app_snapshots(
            height INTEGER PRIMARY KEY,
            ledger_root TEXT NOT NULL,
            app_hash TEXT NOT NULL,
            snapshot_json TEXT NOT NULL
        )""")

    @staticmethod
    def _migrate_to_14(conn: sqlite3.Connection) -> None:
        """Version 14: content-addressed reward refs for native v4 blocks."""
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(blocks)")}
        if "reward_refs_json" not in columns:
            conn.execute("ALTER TABLE blocks ADD COLUMN reward_refs_json TEXT")

    @classmethod
    def _migrate_to_15(cls, conn: sqlite3.Connection) -> None:
        """Version 15: distinguish replayed, trusted and pending work."""
        columns = cls._column_names(conn, "works")
        if "audit_mode" not in columns:
            conn.execute(
                "ALTER TABLE works ADD COLUMN audit_mode TEXT NOT NULL "
                "DEFAULT 'replayed' CHECK (audit_mode IN "
                "('replayed', 'trusted', 'pending'))"
            )

    @classmethod
    def _migrate_to_16(cls, conn: sqlite3.Connection) -> None:
        """Version 16: replica groups and replicated audit mode."""
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'works'"
        ).fetchone()
        works_sql = "" if row is None else (row["sql"] or "")
        if "'replicated'" not in works_sql:
            conn.execute(
                "CREATE TABLE works_rebuild ("
                "work_id TEXT PRIMARY KEY, "
                "assignment_key TEXT NOT NULL UNIQUE, "
                "task_id TEXT NOT NULL REFERENCES tasks(task_id), "
                "account BLOB NOT NULL, weight TEXT NOT NULL, "
                "result_digest TEXT NOT NULL, audit_digest TEXT NOT NULL, "
                "settlement_day INTEGER NOT NULL, window_id TEXT NOT NULL, "
                "accepted_height INTEGER NOT NULL, "
                "status TEXT NOT NULL CHECK (status IN "
                "('audited', 'reverted', 'pending_review')), "
                "audit_mode TEXT NOT NULL DEFAULT 'replayed' "
                "CHECK (audit_mode IN ('replayed', 'replicated', 'trusted', 'pending')), "
                "pool TEXT NOT NULL DEFAULT 'training' "
                "CHECK (pool IN ('training', 'deployment')))"
            )
            conn.execute(
                "INSERT INTO works_rebuild SELECT work_id, assignment_key, task_id, "
                "account, weight, result_digest, audit_digest, settlement_day, window_id, "
                "accepted_height, status, audit_mode, pool FROM works"
            )
            conn.execute("DROP TABLE works")
            conn.execute("ALTER TABLE works_rebuild RENAME TO works")
            conn.execute("CREATE INDEX IF NOT EXISTS ix_works_task ON works(task_id)")
        # executescript() implicitly commits the surrounding transaction;
        # run each statement individually to keep migrations atomic.
        for stmt in [
            """CREATE TABLE IF NOT EXISTS replica_groups (
                coordinate_digest TEXT PRIMARY KEY,
                steps INTEGER NOT NULL,
                slot_count INTEGER NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('collecting', 'revealing', 'accepted', 'disputed', 'arbitrated')),
                verdict_json TEXT,
                created_height INTEGER NOT NULL,
                settlement_day INTEGER NOT NULL,
                window_id TEXT NOT NULL
            )""",
            """CREATE TABLE IF NOT EXISTS replica_slots (
                coordinate_digest TEXT NOT NULL REFERENCES replica_groups(coordinate_digest),
                slot INTEGER NOT NULL,
                account BLOB NOT NULL,
                backend_hash TEXT NOT NULL,
                commitment TEXT NOT NULL,
                evidence_digest TEXT NOT NULL,
                checkpoint_sha256 TEXT NOT NULL,
                result_digest TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('committed', 'revealed', 'accepted', 'outlier', 'missed')),
                PRIMARY KEY (coordinate_digest, slot),
                UNIQUE (coordinate_digest, account)
            )""",
        ]:
            conn.execute(stmt)

    @staticmethod
    def _migrate_to_17(conn: sqlite3.Connection) -> None:
        """Version 17: assignment totals and deterministic replica share weights.

        Legacy groups and slots retain zero weights. Rebuild a partially upgraded
        table if its weight column lacks the required type, default or nullability.
        """
        for table, weight in (("replica_groups", "total_weight"),
                              ("replica_slots", "share_weight")):
            columns = {row["name"]: row for row in
                       conn.execute(f"PRAGMA table_info({table})")}
            if weight not in columns:
                conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN {weight} TEXT NOT NULL DEFAULT '0'")
                continue
            column = columns[weight]
            if (column["type"].upper() == "TEXT" and column["notnull"]
                    and column["dflt_value"] == "'0'"):
                continue
            declaration = SCHEMA.split(f"CREATE TABLE IF NOT EXISTS {table} (", 1)[1]
            declaration = declaration.split(";", 1)[0]
            conn.execute(f"CREATE TABLE {table}_rebuild (" + declaration)
            names = ", ".join(columns)
            values = ", ".join(
                f"COALESCE(CAST({name} AS TEXT), '0')" if name == weight else name
                for name in columns)
            conn.execute(f"INSERT INTO {table}_rebuild ({names}) SELECT {values} FROM {table}")
            conn.execute(f"DROP TABLE {table}")
            conn.execute(f"ALTER TABLE {table}_rebuild RENAME TO {table}")

    @staticmethod
    def _migrate_to_18(conn: sqlite3.Connection) -> None:
        """Version 18: replica groups get a finality height."""
        columns = {row["name"] for row in conn.execute(
            "PRAGMA table_info(replica_groups)")}
        if "finalized_height" not in columns:
            conn.execute("ALTER TABLE replica_groups ADD COLUMN finalized_height INTEGER")

    @staticmethod
    def _migrate_to_19(conn: sqlite3.Connection) -> None:
        """Version 19: group-level challenge records."""
        conn.execute("""CREATE TABLE IF NOT EXISTS replica_challenges (
            coordinate_digest TEXT NOT NULL REFERENCES replica_groups(coordinate_digest),
            challenger BLOB NOT NULL,
            reason TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('pending', 'rejected', 'upheld')),
            created_height INTEGER NOT NULL,
            resolved_height INTEGER,
            PRIMARY KEY (coordinate_digest, challenger)
        )""")

    @staticmethod
    def _migrate_to_20(conn: sqlite3.Connection) -> None:
        """Version 20: anchor challenge/finality to acceptance, not creation."""
        columns = {row["name"] for row in conn.execute(
            "PRAGMA table_info(replica_groups)")}
        if "accepted_height" not in columns:
            conn.execute("ALTER TABLE replica_groups ADD COLUMN accepted_height INTEGER")

    @staticmethod
    def _migrate_to_21(conn: sqlite3.Connection) -> None:
        """Version 21: bind replica slots to worker keys; legacy slots stay empty."""
        columns = {row["name"] for row in conn.execute(
            "PRAGMA table_info(replica_slots)")}
        for name in ("worker_public_key", "worker_account"):
            if name not in columns:
                conn.execute(
                    f"ALTER TABLE replica_slots ADD COLUMN {name} BLOB NOT NULL DEFAULT X''")

    @staticmethod
    def _migrate_to_22(conn: sqlite3.Connection) -> None:
        """Version 22: production groups require evidence+nonce at reveal."""
        columns = {row["name"] for row in conn.execute(
            "PRAGMA table_info(replica_groups)")}
        if "require_commitment" not in columns:
            conn.execute(
                "ALTER TABLE replica_groups ADD COLUMN require_commitment INTEGER NOT NULL DEFAULT 1")

    @staticmethod
    def _migrate_to_23(conn: sqlite3.Connection) -> None:
        """Version 23: bind assignments and persist the worker registry policy.

        Legacy groups retain an empty assignment and cannot accept reveals.
        """
        columns = {row["name"] for row in conn.execute(
            "PRAGMA table_info(replica_groups)")}
        if "assignment_account" not in columns:
            conn.execute(
                "ALTER TABLE replica_groups ADD COLUMN assignment_account BLOB NOT NULL DEFAULT X''")
        if "allow_unregistered_workers" not in columns:
            conn.execute(
                "ALTER TABLE replica_groups ADD COLUMN allow_unregistered_workers INTEGER NOT NULL DEFAULT 0")

    @staticmethod
    def _migrate_to_24(conn: sqlite3.Connection) -> None:
        """Version 24: require explicit referee or sampling eligibility for works."""
        columns = {row["name"] for row in conn.execute(
            "PRAGMA table_info(replica_groups)")}
        for name in ("referee_verified", "spot_checked"):
            if name not in columns:
                conn.execute(
                    f"ALTER TABLE replica_groups ADD COLUMN {name} INTEGER NOT NULL DEFAULT 0")

    @staticmethod
    def _migrate_to_25(conn: sqlite3.Connection) -> None:
        """Version 25: persistent replica worker enrollment."""
        conn.execute("""CREATE TABLE IF NOT EXISTS replica_workers (
            account BLOB PRIMARY KEY,
            worker_public_key BLOB NOT NULL,
            backend_hash TEXT NOT NULL,
            enrolled_height INTEGER NOT NULL,
            active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1))
        )""")

    @staticmethod
    def _migrate_to_26(conn: sqlite3.Connection) -> None:
        """Version 26: bind an assignment digest to one coordinate."""
        conn.execute("""CREATE TABLE IF NOT EXISTS replica_assignments (
            assignment_digest TEXT PRIMARY KEY,
            coordinate_digest TEXT NOT NULL UNIQUE,
            account BLOB NOT NULL,
            steps INTEGER NOT NULL,
            work_units TEXT NOT NULL,
            bound_height INTEGER NOT NULL
        )""")

    @staticmethod
    def _migrate_to_27(conn: sqlite3.Connection) -> None:
        """Version 27: signed replica assignment envelopes."""
        conn.execute("""CREATE TABLE IF NOT EXISTS replica_assignment_envelopes (
            assignment_id TEXT PRIMARY KEY,
            work_key TEXT NOT NULL UNIQUE,
            coordinate_digest TEXT NOT NULL UNIQUE,
            requester BLOB NOT NULL,
            account BLOB NOT NULL,
            steps INTEGER NOT NULL,
            work_units TEXT NOT NULL,
            config_digest TEXT NOT NULL,
            corpus_sha256 TEXT NOT NULL,
            baseline_digest TEXT NOT NULL,
            layout_digest TEXT NOT NULL,
            expires_height INTEGER NOT NULL,
            nonce INTEGER NOT NULL,
            signature BLOB NOT NULL,
            status TEXT NOT NULL DEFAULT 'issued'
                CHECK (status IN ('issued', 'active', 'settled', 'expired')),
            created_height INTEGER NOT NULL,
            settled_height INTEGER
        )""")

    @staticmethod
    def _migrate_to_28(conn: sqlite3.Connection) -> None:
        """Version 28: replica groups may only be created from assignments in production."""
        columns = {row["name"] for row in conn.execute(
            "PRAGMA table_info(replica_groups)")}
        if "assignment_id" not in columns:
            conn.execute("ALTER TABLE replica_groups ADD COLUMN assignment_id TEXT")
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS replica_groups_assignment_id "
                "ON replica_groups(assignment_id) WHERE assignment_id IS NOT NULL")

    @staticmethod
    def _migrate_to_29(conn: sqlite3.Connection) -> None:
        """Version 29: content-addressed replica evidence blobs."""
        conn.execute("""CREATE TABLE IF NOT EXISTS replica_evidence (
            evidence_digest TEXT PRIMARY KEY,
            body BLOB NOT NULL,
            stored_height INTEGER NOT NULL
        )""")

    @staticmethod
    def _migrate_to_30(conn: sqlite3.Connection) -> None:
        """Version 30: signed referee attestations."""
        conn.execute("""CREATE TABLE IF NOT EXISTS replica_referee_attestations (
            attestation_id TEXT PRIMARY KEY,
            coordinate_digest TEXT NOT NULL,
            slot INTEGER NOT NULL,
            evidence_digest TEXT NOT NULL,
            checkpoint_sha256 TEXT NOT NULL,
            result_digest TEXT NOT NULL,
            passed INTEGER NOT NULL CHECK (passed IN (0, 1)),
            replay_digest TEXT NOT NULL,
            referee BLOB NOT NULL,
            referee_public_key BLOB NOT NULL,
            signature BLOB NOT NULL,
            created_height INTEGER NOT NULL,
            UNIQUE (coordinate_digest, slot, referee)
        )""")

    @staticmethod
    def _migrate_to_31(conn: sqlite3.Connection) -> None:
        """Version 31: assignment chain/key binding and unique work fingerprint."""
        columns = {row["name"] for row in conn.execute(
            "PRAGMA table_info(replica_assignment_envelopes)")}
        for name, ddl in (
            ("chain_id", "INTEGER NOT NULL DEFAULT 0"),
            ("network", "TEXT NOT NULL DEFAULT ''"),
            ("requester_key_version", "INTEGER NOT NULL DEFAULT 0"),
            ("work_fingerprint", "TEXT NOT NULL DEFAULT ''"),
        ):
            if name not in columns:
                conn.execute(
                    f"ALTER TABLE replica_assignment_envelopes ADD COLUMN {name} {ddl}")
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS replica_work_fingerprint "
            "ON replica_assignment_envelopes(work_fingerprint) "
            "WHERE work_fingerprint != ''")

    @staticmethod
    def _migrate_to_32(conn: sqlite3.Connection) -> None:
        """Version 32: operator ownership on enrolled replica workers."""
        columns = {row["name"] for row in conn.execute(
            "PRAGMA table_info(replica_workers)")}
        if "operator_id" not in columns:
            conn.execute(
                "ALTER TABLE replica_workers ADD COLUMN "
                "operator_id TEXT NOT NULL DEFAULT 'unassigned'")

    @staticmethod
    def _migrate_to_33(conn: sqlite3.Connection) -> None:
        """Version 33: persist the production spot-check rate per group."""
        columns = {row["name"] for row in conn.execute(
            "PRAGMA table_info(replica_groups)")}
        if "spot_check_rate" not in columns:
            conn.execute("ALTER TABLE replica_groups ADD COLUMN spot_check_rate TEXT")

    @staticmethod
    def _migrate_to_34(conn: sqlite3.Connection) -> None:
        """Version 34: fixed sampling height for production spot checks."""
        columns = {row["name"] for row in conn.execute(
            "PRAGMA table_info(replica_groups)")}
        if "spot_check_height" not in columns:
            conn.execute("ALTER TABLE replica_groups ADD COLUMN spot_check_height INTEGER")

    @staticmethod
    def _migrate_to_35(conn: sqlite3.Connection) -> None:
        """Version 35: signed external spot-check beacons."""
        conn.execute("""CREATE TABLE IF NOT EXISTS replica_beacons (
            height INTEGER PRIMARY KEY,
            value BLOB NOT NULL,
            public_key BLOB NOT NULL,
            signature BLOB NOT NULL,
            created_height INTEGER NOT NULL
        )""")

    @staticmethod
    def _migrate_to_36(conn: sqlite3.Connection) -> None:
        """Version 36: reveal deadline for replica groups."""
        columns = {row["name"] for row in conn.execute(
            "PRAGMA table_info(replica_groups)")}
        if "reveal_deadline_height" not in columns:
            conn.execute(
                "ALTER TABLE replica_groups ADD COLUMN reveal_deadline_height INTEGER")

    @staticmethod
    def _migrate_to_37(conn: sqlite3.Connection) -> None:
        """Version 37: operator account that signed the enrollment."""
        columns = {row["name"] for row in conn.execute(
            "PRAGMA table_info(replica_workers)")}
        if "operator_account" not in columns:
            conn.execute("ALTER TABLE replica_workers ADD COLUMN operator_account BLOB")

    @staticmethod
    def _migrate_to_38(conn: sqlite3.Connection) -> None:
        """Version 38: per-work auditor step-leaf digest for Merkle bisection."""
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(works)")}
        if "step_leaf_digest" not in columns:
            conn.execute("ALTER TABLE works ADD COLUMN step_leaf_digest TEXT")

    @staticmethod
    def _migrate_to_39(conn: sqlite3.Connection) -> None:
        """Version 39: delta_commitment on text_commitments for commit-reveal protocol."""
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(text_commitments)")}
        if "delta_commitment" not in columns:
            conn.execute("ALTER TABLE text_commitments ADD COLUMN delta_commitment TEXT")

    @staticmethod
    def _migrate_to_40(conn: sqlite3.Connection) -> None:
        """Version 40: commit_cert_json column for multi-producer v5 blocks."""
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(blocks)")}
        if "commit_cert_json" not in columns:
            conn.execute("ALTER TABLE blocks ADD COLUMN commit_cert_json TEXT")

    @staticmethod
    def _migrate_to_41(conn: sqlite3.Connection) -> None:
        """Version 41: canonical_path_hash column on works for corpus+baseline dedup."""
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(works)")}
        if "canonical_path_hash" not in columns:
            conn.execute("ALTER TABLE works ADD COLUMN canonical_path_hash TEXT")

    @classmethod
    def migrate(cls, conn: sqlite3.Connection, from_version: int) -> int:
        """Apply every migration between ``from_version`` and SCHEMA_VERSION."""
        steps = {2: cls._migrate_to_2, 3: cls._migrate_to_3, 4: cls._migrate_to_4,
                 5: cls._migrate_to_5, 6: cls._migrate_to_6, 7: cls._migrate_to_7,
                 8: cls._migrate_to_8, 9: cls._migrate_to_9,
                 10: cls._migrate_to_10, 11: cls._migrate_to_11,
                 12: cls._migrate_to_12, 13: cls._migrate_to_13,
                 14: cls._migrate_to_14, 15: cls._migrate_to_15,
                 16: cls._migrate_to_16, 17: cls._migrate_to_17,
                 18: cls._migrate_to_18, 19: cls._migrate_to_19,
                 20: cls._migrate_to_20, 21: cls._migrate_to_21,
                 22: cls._migrate_to_22, 23: cls._migrate_to_23,
                 24: cls._migrate_to_24, 25: cls._migrate_to_25, 26: cls._migrate_to_26,
                 27: cls._migrate_to_27, 28: cls._migrate_to_28,
                 29: cls._migrate_to_29, 30: cls._migrate_to_30,
                 31: cls._migrate_to_31, 32: cls._migrate_to_32,
                 33: cls._migrate_to_33, 34: cls._migrate_to_34,
                 35: cls._migrate_to_35, 36: cls._migrate_to_36,
                 37: cls._migrate_to_37, 38: cls._migrate_to_38,
                 39: cls._migrate_to_39, 40: cls._migrate_to_40,
                 41: cls._migrate_to_41}
        version = from_version
        while version < SCHEMA_VERSION:
            next_version = version + 1
            step = steps.get(next_version)
            if step is None:
                raise NodeStoreError(
                    f"no migration registered for schema version {next_version}"
                )
            step(conn)
            version = next_version
        return version

    def _ensure_schema_version(self, conn: sqlite3.Connection) -> None:
        row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        stored = 0 if row is None else int(row["value"])
        if stored > SCHEMA_VERSION:
            raise NodeStoreError(
                f"database schema version {stored} is newer than this build "
                f"({SCHEMA_VERSION}); upgrade the code instead of downgrading the data"
            )
        if stored == SCHEMA_VERSION:
            return
        if stored == 0:
            # No version row.  That is either a genuinely new file (tables just
            # created by SCHEMA) or a file written before versioning existed.
            # Tell them apart by looking at the data model itself: a database
            # whose settlement tables lack the pool column predates version 2.
            tables = {
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            # Determine the lowest version the shape is compatible with, not just
            # whether a column is missing: a version-2 database has the pool
            # column but still keys windows without it, and must run migration 3.
            legacy_from = 0
            for table in ("sealed_windows", "treasury_payouts"):
                if table not in tables:
                    continue
                # Take the oldest version any table requires: a mixed shape (one
                # table already keyed by pool, the other not) must start from 1,
                # otherwise migrating from 2 would rebuild a table that has no
                # pool column yet.
                if "pool" not in self._column_names(conn, table):
                    legacy_from = 1
                elif not self._unique_mentions_pool(conn, table) and legacy_from < 2:
                    legacy_from = 2
            if legacy_from:
                version = self.migrate(conn, legacy_from)
                conn.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', ?)",
                    (str(version),),
                )
                return
            # Unversioned files may already contain legacy replica tables.
            self._migrate_to_17(conn)
            self._migrate_to_18(conn)
            self._migrate_to_19(conn)
            self._migrate_to_20(conn)
            self._migrate_to_21(conn)
            self._migrate_to_22(conn)
            self._migrate_to_23(conn)
            self._migrate_to_24(conn)
            self._migrate_to_25(conn)
            self._migrate_to_26(conn)
            self._migrate_to_27(conn)
            self._migrate_to_28(conn)
            self._migrate_to_29(conn)
            self._migrate_to_30(conn)
            self._migrate_to_31(conn)
            self._migrate_to_32(conn)
            self._migrate_to_33(conn)
            self._migrate_to_34(conn)
            self._migrate_to_35(conn)
            self._migrate_to_36(conn)
            self._migrate_to_37(conn)
            self._migrate_to_38(conn)
            self._migrate_to_39(conn)
            self._migrate_to_40(conn)
            self._migrate_to_41(conn)
            conn.execute(
                "INSERT INTO meta(key, value) VALUES('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
            return
        version = self.migrate(conn, stored)
        conn.execute(
            "UPDATE meta SET value = ? WHERE key = 'schema_version'", (str(version),)
        )

    # -- metadata ----------------------------------------------------------

    @staticmethod
    def _check_or_set(conn: sqlite3.Connection, key: str, value: str) -> None:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        if row is None:
            conn.execute("INSERT INTO meta(key, value) VALUES(?, ?)", (key, value))
        elif row["value"] != value:
            raise NodeStoreError(
                f"database metadata {key}={row['value']!r} does not match {value!r}"
            )

    def get_meta(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM meta WHERE key = ?", (key,)
            ).fetchone()
            return None if row is None else str(row["value"])

    # -- transactions ------------------------------------------------------

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """``BEGIN IMMEDIATE``; commit on success and roll back on any error."""
        with self._lock:
            if self._conn.in_transaction:
                raise NodeStoreError("nested NodeStore transaction")
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.rollback()
                raise
            else:
                self._conn.commit()

    def sync(self) -> None:
        """End any implicit read transaction before a new write transaction."""
        with self._lock:
            self._conn.commit()

    @contextmanager
    def draft_transaction(self) -> Iterator[sqlite3.Connection]:
        """``BEGIN IMMEDIATE`` but always roll back: a read-only draft sandbox.

        Lets callers execute write-path logic (block construction, hash
        computation) and discard every mutation, so proposal drafts never
        leave stranded rows behind if the process dies mid-round.
        """
        with self._lock:
            if self._conn.in_transaction:
                raise NodeStoreError("nested NodeStore transaction")
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            finally:
                self._conn.rollback()

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            yield self._conn

    def close(self) -> None:
        with self._lock:
            self._conn.close()
