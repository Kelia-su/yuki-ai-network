"""Durable integration sandbox, with externally signed withdrawal outbox.

No exchange account, orders, real deposits or real withdrawals are connected.
Credit decisions here are reversible observations, not external ledger entries.
"""
from __future__ import annotations

import json
import sqlite3
from urllib.request import Request, urlopen
from urllib.parse import urlsplit

from .accounts import TransferEnvelope
from .crypto.hybrid import HybridSignature
from .native_node import NativeNode
from .node_store import validate_database_path


class ExchangeSandbox:
    def __init__(self, path, rpc_url, *, confirmations=4):
        if isinstance(confirmations, bool) or not isinstance(confirmations, int) or confirmations < 1:
            raise ValueError("positive confirmation threshold required")
        url = urlsplit(rpc_url)
        if url.scheme != "http" or url.hostname != "127.0.0.1" or url.username or url.password:
            raise ValueError("sandbox uses loopback RPC only")
        self.url = rpc_url.rstrip("/")
        self.confirmations = confirmations
        self.db = sqlite3.connect(str(validate_database_path(path)))
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=DELETE")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript('''
          CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS deposits(txid TEXT PRIMARY KEY, recipient TEXT NOT NULL,
            amount TEXT NOT NULL, state TEXT NOT NULL, block_hash TEXT, confirmations INTEGER NOT NULL);
          CREATE TABLE IF NOT EXISTS withdrawals(request_id TEXT PRIMARY KEY, txid TEXT UNIQUE NOT NULL,
            payload TEXT NOT NULL, state TEXT NOT NULL);
        ''')
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(withdrawals)")}
        with self.db:
            if "block_hash" not in columns:
                self.db.execute("ALTER TABLE withdrawals ADD COLUMN block_hash TEXT")
            if "confirmations" not in columns:
                self.db.execute("ALTER TABLE withdrawals ADD COLUMN confirmations INTEGER NOT NULL DEFAULT 0")
        identity = self._remote_identity()
        with self.db:
            existing = self.db.execute("SELECT value FROM settings WHERE key='identity'").fetchone()
            if existing and existing[0] != identity:
                raise ValueError("RPC network identity changed")
            self.db.execute("INSERT OR IGNORE INTO settings VALUES('identity', ?)", (identity,))

    def _remote_identity(self):
        network = self.call("/network")
        if network.get("production") is not False or network.get("network") not in ("yuki-testnet", "yuki-devnet", "yuki-mainnet"):
            raise ValueError("only native testnet/devnet supported")
        return json.dumps({k: network[k] for k in ("network", "chain_id", "producer")}, sort_keys=True)

    def _check_identity(self):
        """Re-verify the node before every observation or send.

        A different chain restarted on the same loopback port must never
        credit a deposit or mark a withdrawal from this book's chain.
        """
        stored = self.db.execute("SELECT value FROM settings WHERE key='identity'").fetchone()
        if stored is None or stored[0] != self._remote_identity():
            raise ValueError("RPC network identity changed")

    def _transaction_state(self, view, txid):
        """Map a node transaction view to accepted/included/confirmed/reverted."""
        if view.get("txid") != txid:
            raise ValueError("node returned a different transaction")
        status, confirmations = view.get("status"), view.get("confirmations")
        if status not in ("accepted", "included", "reverted"):
            raise ValueError("unknown transaction status")
        if isinstance(confirmations, bool) or not isinstance(confirmations, int) or confirmations < 0:
            raise ValueError("invalid confirmation count")
        if status == "reverted":
            return "reverted"
        if status == "included":
            return "confirmed" if confirmations >= self.confirmations else "included"
        return "accepted"

    def call(self, path, payload=None):
        request = Request(self.url + path, data=None if payload is None else json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=10) as response:
            return json.load(response)

    def observe_deposit(self, txid, recipient):
        """Recheck tracked txids after every head change, including credited ones.

        A reorg can change credited->pending/reverted. A real exchange must
        atomically apply corresponding reversals/holds in its own customer book.
        Transport failures propagate and leave the last observation unchanged.
        """
        if len(bytes.fromhex(txid)) != 32 or len(bytes.fromhex(recipient)) != 32:
            raise ValueError("32-byte txid and recipient required")
        self._check_identity()
        view = self.call("/transaction/" + txid)
        if view["recipient"] != recipient:
            raise ValueError("recipient mismatch")
        observed = self._transaction_state(view, txid)
        state = {"confirmed": "credited", "reverted": "reverted"}.get(observed, "pending")
        with self.db:
            row = self.db.execute("SELECT recipient, amount FROM deposits WHERE txid=?", (txid,)).fetchone()
            if row and (row["recipient"] != recipient or row["amount"] != view["amount"]):
                raise ValueError("deposit observation conflicts with the recorded transaction")
            self.db.execute("INSERT INTO deposits VALUES(?,?,?,?,?,?) ON CONFLICT(txid) DO UPDATE SET "
                "state=excluded.state,block_hash=excluded.block_hash,confirmations=excluded.confirmations",
                (txid, recipient, view["amount"], state, view["block_hash"], view["confirmations"]))
        return dict(self.db.execute("SELECT * FROM deposits WHERE txid=?", (txid,)).fetchone())

    def enqueue_withdrawal(self, request_id, envelope_hex, signature_hex):
        """Persist exact signed bytes before sending; never generates user keys."""
        if not isinstance(request_id, str) or not request_id or len(request_id) > 128:
            raise ValueError("request id required")
        envelope = TransferEnvelope.from_bytes(bytes.fromhex(envelope_hex))
        signature = HybridSignature.from_bytes(bytes.fromhex(signature_hex))
        txid = NativeNode.transaction_id(envelope, signature)
        payload = json.dumps({"envelope": envelope.to_bytes().hex(),
                              "signature": signature.to_bytes().hex()}, sort_keys=True)
        with self.db:
            row = self.db.execute("SELECT * FROM withdrawals WHERE request_id=?", (request_id,)).fetchone()
            if row and row["payload"] != payload:
                raise ValueError("request id already bound to different signed bytes")
            if not row:
                self.db.execute("INSERT INTO withdrawals(request_id, txid, payload, state) VALUES(?,?,?,'queued')", (request_id, txid, payload))
        return txid

    def broadcast(self, request_id):
        row = self.db.execute("SELECT * FROM withdrawals WHERE request_id=?", (request_id,)).fetchone()
        if row is None:
            raise LookupError("unknown withdrawal request")
        self._check_identity()
        # Retry exact bytes even if a prior HTTP response was lost. Node txid
        # idempotence prevents a timeout from causing a second payment; after a
        # reorg the same signed bytes (same nonce) are the only resend allowed.
        receipt = self.call("/transfer", json.loads(row["payload"]))
        if receipt["txid"] != row["txid"]:
            raise ValueError("unexpected transaction receipt")
        with self.db:
            # Never regress an observed included/confirmed withdrawal.
            self.db.execute("UPDATE withdrawals SET state='accepted', block_hash=NULL, confirmations=0 "
                            "WHERE request_id=? AND state IN ('queued', 'reverted')", (request_id,))
        return receipt

    def observe_withdrawal(self, request_id):
        """Track a broadcast withdrawal through inclusion, confirmation and reorg.

        Only ``confirmed`` is final for the exchange's customer book; a later
        reorg can move it back to included/accepted/reverted, and a reverted
        withdrawal may only be re-broadcast with its original signed bytes.
        """
        row = self.db.execute("SELECT * FROM withdrawals WHERE request_id=?", (request_id,)).fetchone()
        if row is None:
            raise LookupError("unknown withdrawal request")
        if row["state"] == "queued":
            return dict(row)  # never sent; nothing to observe
        self._check_identity()
        view = self.call("/transaction/" + row["txid"])
        state = self._transaction_state(view, row["txid"])
        with self.db:
            self.db.execute("UPDATE withdrawals SET state=?, block_hash=?, confirmations=? WHERE request_id=?",
                            (state, view.get("block_hash"), view["confirmations"], request_id))
        return dict(self.db.execute("SELECT * FROM withdrawals WHERE request_id=?", (request_id,)).fetchone())

    def close(self):
        self.db.close()
