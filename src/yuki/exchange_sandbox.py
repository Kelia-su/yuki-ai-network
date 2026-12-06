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
        network = self.call("/network")
        if network.get("production") is not False or network.get("network") not in ("yuki-testnet", "yuki-devnet"):
            raise ValueError("only native testnet/devnet supported")
        identity = json.dumps({k: network[k] for k in ("network", "chain_id", "producer")}, sort_keys=True)
        with self.db:
            existing = self.db.execute("SELECT value FROM settings WHERE key='identity'").fetchone()
            if existing and existing[0] != identity:
                raise ValueError("RPC network identity changed")
            self.db.execute("INSERT OR IGNORE INTO settings VALUES('identity', ?)", (identity,))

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
        view = self.call("/transaction/" + txid)
        if view["recipient"] != recipient:
            raise ValueError("recipient mismatch")
        state = "reverted" if view["status"] == "reverted" else (
            "credited" if view["status"] == "included" and
            view["confirmations"] >= self.confirmations else "pending")
        with self.db:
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
                self.db.execute("INSERT INTO withdrawals VALUES(?,?,?,'queued')", (request_id, txid, payload))
        return txid

    def broadcast(self, request_id):
        row = self.db.execute("SELECT * FROM withdrawals WHERE request_id=?", (request_id,)).fetchone()
        if row is None:
            raise LookupError("unknown withdrawal request")
        # Retry exact bytes even if a prior HTTP response was lost. Node txid
        # idempotence prevents a timeout from causing a second payment.
        receipt = self.call("/transfer", json.loads(row["payload"]))
        if receipt["txid"] != row["txid"]:
            raise ValueError("unexpected transaction receipt")
        with self.db:
            self.db.execute("UPDATE withdrawals SET state='accepted' WHERE request_id=?", (request_id,))
        return receipt

    def close(self):
        self.db.close()
