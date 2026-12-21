"""Loopback testnet RPC; no mining, funding, reward or signing endpoints.

Balances include accepted unmined transactions. Consumers must use canonical
block inclusion, not an accepted receipt, when crediting a deposit. This API is
an integration sandbox, not a production exchange integration or consensus.

The HTTP transport is bounded.  The stdlib :class:`ThreadingHTTPServer` spawns
one unbounded thread per accepted connection, so a client that floods or stalls
connections could exhaust the process.  :func:`limit_http_server` caps the
number of simultaneously executing handlers and answers excess connections with
a retryable 503 before a thread or a request body is allocated.  The bounding
implementation lives in :mod:`yuki.http_limits` so the operator and dashboard
servers share it; the names below are re-exported for existing callers.

Authentication
--------------
When the server is bound to a non-loopback address (opt-in via
``allow_non_loopback=True``), write endpoints (/register, /transfer) require
the caller to present a shared token in the ``X-Yuki-Lan-Token`` header.  The
token is compared with :func:`hmac.compare_digest` to prevent timing attacks.
Loopback binds carry no token requirement so existing test/relay paths on
127.0.0.1 are unaffected.
"""
from __future__ import annotations

import hmac
import ipaddress
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from .accounts import TransferEnvelope
from .crypto.hybrid import HybridPublicKey, HybridSignature
from .http_limits import (
    DEFAULT_MAX_CONCURRENT_REQUESTS,
    DEFAULT_REQUEST_QUEUE_SIZE,
    MAX_CONCURRENT_REQUESTS_CEILING,
    MAX_CONCURRENT_REQUESTS_ENV,
    OVERLOAD_RETRY_AFTER,
    REQUEST_QUEUE_SIZE_CEILING,
    TLS_HANDSHAKE_TIMEOUT,
    RequestGate,
    configured_max_concurrent_requests,
    limit_http_server,
)
from . import units

MAX_BODY = 128 * 1024
LAN_TOKEN_HEADER = "X-Yuki-Lan-Token"


class V5State:
    """In-memory state shared between the v5 proposer thread and the HTTP server."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.pending_height: int | None = None
        self.pending_hash: str | None = None
        self.chain_id: int | None = None
        self.pending_snapshot: dict | None = None  # full draft content for /v5/proposal/content
        self.votes: dict = {}  # validator_id -> vote dict


__all__ = [
    "DEFAULT_MAX_CONCURRENT_REQUESTS",
    "DEFAULT_REQUEST_QUEUE_SIZE",
    "LAN_TOKEN_HEADER",
    "MAX_BODY",
    "MAX_CONCURRENT_REQUESTS_CEILING",
    "MAX_CONCURRENT_REQUESTS_ENV",
    "NativeRequestHandler",
    "OVERLOAD_RETRY_AFTER",
    "REQUEST_QUEUE_SIZE_CEILING",
    "RequestGate",
    "TLS_HANDSHAKE_TIMEOUT",
    "V5State",
    "block_view",
    "configured_max_concurrent_requests",
    "limit_http_server",
    "make_server",
    "transaction_view",
]


def block_view(node, height=None):
    with node.store.read() as conn:
        if height is None:
            row = conn.execute("SELECT * FROM blocks WHERE canonical = 1 ORDER BY height DESC LIMIT 1").fetchone()
        else:
            row = conn.execute("SELECT * FROM blocks WHERE canonical = 1 AND height = ?", (height,)).fetchone()
        if row is None:
            raise LookupError("unknown block")
        return node._block_row_to_object(row).to_dict()


def transaction_view(node, txid: str) -> dict:
    with node.store.read() as conn:
        row = conn.execute("SELECT * FROM transactions WHERE txid = ?", (txid,)).fetchone()
        if row is None:
            raise LookupError("unknown transaction")
        height = row["block_height"]
        block = None if height is None else conn.execute(
            "SELECT hash FROM blocks WHERE height = ? AND canonical = 1", (height,)
        ).fetchone()
        tip = int(conn.execute("SELECT height FROM node_state WHERE id = 1").fetchone()[0])
        included = row["status"] == "active" and block is not None
        result = json.loads(row["receipt_json"])
        result.update(status="included" if included else
                      ("accepted" if row["status"] == "active" else "reverted"),
                      block_height=int(height) if included else None,
                      block_hash=str(block["hash"]) if included else None,
                      confirmations=tip - int(height) + 1 if included else 0)
        return result


class NativeRequestHandler(BaseHTTPRequestHandler):
    server_version = "YukiTestRPC/0.1"
    # Bound every socket read/write (request line and headers included) so an
    # idle or stalled client cannot pin a handler thread indefinitely.
    timeout = 30

    def log_message(self, *args):
        pass

    @property
    def node(self):
        return self.server.node

    def reply(self, value, code=200):
        data = json.dumps(value, sort_keys=True).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parts = urlsplit(self.path).path.strip("/").split("/")
        try:
            if parts == ["health"] or parts == ["network"]:
                # O(1) view: /health is reachable over the network, so it must
                # not count whole tables or rebuild the state commitment.
                self.reply(self.node.status_light())
            elif parts == ["head"]:
                self.reply(block_view(self.node))
            elif len(parts) == 2 and parts[0] == "block":
                height = int(parts[1])
                self.reply(block_view(self.node, height))
            elif len(parts) == 2 and parts[0] == "account":
                account = self.node.account(bytes.fromhex(parts[1]))
                self.reply({"address": parts[1], "balance": units.format_amount(account.balance),
                            "next_nonce": account.next_nonce, "key_version": account.key_version,
                            "balance_scope": "accepted-state"})
            elif len(parts) == 2 and parts[0] == "transaction":
                self.reply(transaction_view(self.node, parts[1]))
            elif parts == ["v5", "proposal"]:
                state = getattr(self.server, "v5_state", None)
                if state is None:
                    self.reply({"error": "v5 not active"}, 404)
                    return
                with state.lock:
                    height = state.pending_height
                    block_hash = state.pending_hash
                    chain_id = state.chain_id
                if height is None or block_hash is None:
                    self.reply({"error": "no pending proposal"}, 404)
                    return
                validators = getattr(self.node, "validators", [])
                if not validators:
                    self.reply({"error": "no validator set"}, 404)
                    return
                proposer_hex = validators[height % len(validators)]
                from .consensus.signing import validator_id
                proposer_vid = validator_id(
                    HybridPublicKey.from_bytes(bytes.fromhex(proposer_hex)))
                self.reply({
                    "height": height,
                    "block_hash": block_hash,
                    "chain_id": chain_id,
                    "proposer_vid": proposer_vid,
                })
            elif parts == ["v5", "proposal", "content"]:
                state = getattr(self.server, "v5_state", None)
                if state is None:
                    self.reply({"error": "v5 not active"}, 404)
                    return
                with state.lock:
                    height = state.pending_height
                    block_hash = state.pending_hash
                    snapshot = state.pending_snapshot
                if height is None or block_hash is None or snapshot is None:
                    self.reply({"error": "no pending proposal"}, 404)
                    return
                self.reply({
                    "height": height,
                    "block_hash": block_hash,
                    "txids": snapshot.get("txids", []),
                    "reward_ids": snapshot.get("reward_ids", []),
                    "previous_hash": snapshot.get("previous_hash", ""),
                    "state_root": snapshot.get("state_root", ""),
                })
            else:
                self.reply({"error": "not found"}, 404)
        except (LookupError, KeyError):
            self.reply({"error": "not found"}, 404)
        except ValueError as exc:
            self.reply({"error": str(exc)}, 400)

    def _write_token_ok(self) -> bool:
        """Require the LAN token on write endpoints when bound beyond loopback.

        Returns True if the request may proceed, False if a 401 was already
        sent (caller must return immediately).  Loopback binds always pass so
        existing test/relay paths on 127.0.0.1 are unaffected.
        """
        lan_token = getattr(self.server, "lan_token", None)
        if lan_token is None:
            return True
        supplied = self.headers.get(LAN_TOKEN_HEADER, "")
        if hmac.compare_digest(
            supplied.encode("utf-8", "replace"),
            lan_token.encode("ascii"),
        ):
            return True
        self.close_connection = True
        self.reply({"error": "missing or invalid LAN token"}, 401)
        return False

    def do_POST(self):
        if self.path == "/v5/vote":
            state = getattr(self.server, "v5_state", None)
            if state is None:
                self.reply({"error": "v5 not active"}, 404)
                return
            try:
                if self.headers.get("Transfer-Encoding"):
                    raise ValueError("transfer encoding not supported")
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > MAX_BODY:
                    self.reply({"error": "invalid body size"}, 413)
                    return
                self.connection.settimeout(10)
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("JSON object required")
                raw_vote = data.get("vote")
                if not isinstance(raw_vote, dict):
                    raise ValueError("vote field must be an object")
                from .consensus.types import Vote
                from .consensus.signing import VOTE_CTX
                vote = Vote.from_dict(raw_vote)
                # Only precommit votes are accepted on the RPC surface; a
                # prevote that slipped through would be written into the
                # pool under the wrong phase.
                if vote.phase != "precommit":
                    self.reply({"error": "vote phase must be precommit"}, 400)
                    return
                # Cheap state pre-check BEFORE the ML-DSA verify: a vote whose
                # (height, block_hash, chain_id) does not match the pending
                # proposal is dropped without touching the hybrid crypto lock.
                # Vote verification serialises on a global post-quantum lock, so
                # flooding /v5/vote with off-round votes would otherwise starve
                # every other signature operation on the node.
                with state.lock:
                    if (state.pending_height is None
                            or vote.height != state.pending_height
                            or vote.block_hash != state.pending_hash
                            or vote.chain_id != state.chain_id):
                        self.reply({"error": "vote does not match pending proposal"}, 409)
                        return
                # Verify the vote signature against the configured validator set
                _validator_pubkeys = getattr(self.node, "_validator_pubkeys", {})
                v = _validator_pubkeys.get(vote.validator)
                if v is None:
                    self.reply({"error": "unknown validator"}, 400)
                    return
                if not v.verify(vote.signing_digest(), vote.signature, ctx=VOTE_CTX):
                    self.reply({"error": "invalid vote signature"}, 400)
                    return
                with state.lock:
                    # Re-check inside the second lock: the pending proposal
                    # may have advanced between the verify call and this
                    # write (TOCTOU window opened by verifying outside the
                    # lock).  Reject stale votes rather than writing them
                    # into the wrong round's pool.
                    if (state.pending_height is None
                            or vote.height != state.pending_height
                            or vote.block_hash != state.pending_hash
                            or vote.chain_id != state.chain_id):
                        self.reply({"error": "vote does not match pending proposal"}, 409)
                        return
                    state.votes[vote.validator] = vote.to_dict()
                self.reply({"ok": True})
            except (ValueError, KeyError, TypeError) as exc:
                self.reply({"error": str(exc)}, 400)
            return
        if self.path not in ("/register", "/transfer"):
            self.reply({"error": "not found"}, 404)
            return
        # Write endpoints require the shared token when the server is bound
        # beyond loopback.  Reject before reading the request body.
        if not self._write_token_ok():
            return
        try:
            if self.headers.get("Transfer-Encoding"):
                raise ValueError("transfer encoding not supported")
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY:
                self.reply({"error": "invalid body size"}, 413)
                return
            self.connection.settimeout(10)
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("JSON object required")
            if self.path == "/register":
                address = self.node.register(
                    HybridPublicKey.from_bytes(bytes.fromhex(data["public_key"])),
                    HybridSignature.from_bytes(bytes.fromhex(data["proof"])))
                self.reply({"address": address.hex()})
            else:
                envelope = TransferEnvelope.from_bytes(bytes.fromhex(data["envelope"]))
                signature = HybridSignature.from_bytes(bytes.fromhex(data["signature"]))
                self.reply(self.node.transfer(envelope, signature))
        except (ValueError, KeyError, TypeError) as exc:
            self.reply({"error": str(exc)}, 400)


def make_server(node, host="127.0.0.1", port=0, *, max_concurrent=None,
                allow_non_loopback=False, lan_token=None):
    """Create a bound HTTP server for the native node RPC.

    By default only an IPv4 loopback address is accepted (existing behavior).
    Pass ``allow_non_loopback=True`` to bind a non-loopback interface; in that
    case ``lan_token`` (printable ASCII, >= 32 chars) is required and write
    endpoints (/register, /transfer) enforce it via the X-Yuki-Lan-Token
    header.  Read endpoints stay open so dashboards can poll them.
    """
    addr = ipaddress.ip_address(host)
    if ":" in host:
        raise ValueError("IPv6 is not supported")
    if not allow_non_loopback and not addr.is_loopback:
        raise ValueError("test RPC requires an IPv4 loopback address")
    if allow_non_loopback and not addr.is_loopback:
        if lan_token is None:
            raise ValueError(
                "lan_token is required when binding beyond loopback; pass a "
                "shared secret of >= 32 printable ASCII characters")
        if not isinstance(lan_token, str):
            raise TypeError("lan_token must be a str")
        if len(lan_token) < 32:
            raise ValueError(
                "lan_token must be at least 32 characters long")
        if any(not (0x20 <= ord(c) <= 0x7e) for c in lan_token):
            raise ValueError(
                "lan_token must contain only printable ASCII characters (0x20-0x7e)")
        server = ThreadingHTTPServer((host, port), NativeRequestHandler)
        try:
            server.daemon_threads = True
            server.node = node
            server.lan_token = lan_token
            return limit_http_server(server, max_concurrent=max_concurrent)
        except BaseException:
            server.server_close()
            raise
    server = ThreadingHTTPServer((host, port), NativeRequestHandler)
    try:
        server.daemon_threads = True
        server.node = node
        server.lan_token = None
        return limit_http_server(server, max_concurrent=max_concurrent)
    except BaseException:
        server.server_close()
        raise
