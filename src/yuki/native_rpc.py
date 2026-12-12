"""Loopback testnet RPC; no mining, funding, reward or signing endpoints.

Balances include accepted unmined transactions. Consumers must use canonical
block inclusion, not an accepted receipt, when crediting a deposit. This API is
an integration sandbox, not a production exchange integration or consensus.

The HTTP transport is bounded.  The stdlib :class:`ThreadingHTTPServer` spawns
one unbounded thread per accepted connection, so a client that floods or stalls
connections could exhaust the process.  :func:`limit_http_server` caps the
number of simultaneously executing handlers and answers excess connections with
a retryable 503 before a thread or a request body is allocated.
"""
from __future__ import annotations

import ipaddress
import json
import os
import ssl
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from .accounts import TransferEnvelope
from .crypto.hybrid import HybridPublicKey, HybridSignature
from . import units

MAX_BODY = 128 * 1024
#: Environment override for the handler cap; out-of-range values abort startup.
MAX_CONCURRENT_REQUESTS_ENV = "YUKI_HTTP_MAX_CONCURRENCY"
DEFAULT_MAX_CONCURRENT_REQUESTS = 16
MAX_CONCURRENT_REQUESTS_CEILING = 256
#: Kernel accept backlog (the stdlib default of 5 overflows into RST/503 bursts).
DEFAULT_REQUEST_QUEUE_SIZE = 64
REQUEST_QUEUE_SIZE_CEILING = 512
#: Bound for one TLS handshake, which runs in the handler thread, not the accept
#: loop: a client that connects to a TLS port and never sends a hello must not
#: be able to stall the listener.
TLS_HANDSHAKE_TIMEOUT = 10.0
OVERLOAD_RETRY_AFTER = 2
_REJECT_WRITE_TIMEOUT = 5.0


def configured_max_concurrent_requests() -> int:
    """Return the configured handler cap, failing fast on a malformed value."""
    raw = os.environ.get(MAX_CONCURRENT_REQUESTS_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_MAX_CONCURRENT_REQUESTS
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{MAX_CONCURRENT_REQUESTS_ENV} must be an integer") from exc
    if not 1 <= value <= MAX_CONCURRENT_REQUESTS_CEILING:
        raise ValueError(
            f"{MAX_CONCURRENT_REQUESTS_ENV} must be in "
            f"[1, {MAX_CONCURRENT_REQUESTS_CEILING}]")
    return value


class RequestGate:
    """Bound the number of request handlers that may execute at once.

    ``try_acquire`` is non-blocking: the accept loop either starts a handler or
    rejects the connection, so a slow client can never grow the thread count.
    """

    def __init__(self, max_concurrent):
        if (isinstance(max_concurrent, bool) or not isinstance(max_concurrent, int)
                or max_concurrent < 1):
            raise ValueError("max_concurrent must be a positive integer")
        self.max_concurrent = int(max_concurrent)
        self._slots = threading.BoundedSemaphore(self.max_concurrent)
        self._lock = threading.Lock()
        self._in_flight = 0

    @property
    def in_flight(self) -> int:
        with self._lock:
            return self._in_flight

    @property
    def available(self) -> int:
        with self._lock:
            return self.max_concurrent - self._in_flight

    def try_acquire(self) -> bool:
        if not self._slots.acquire(blocking=False):
            return False
        with self._lock:
            self._in_flight += 1
        return True

    def release(self) -> None:
        with self._lock:
            if self._in_flight <= 0:
                raise RuntimeError("request slot released without an acquisition")
            self._in_flight -= 1
        self._slots.release()


def _reject_overloaded(server, request) -> None:
    """Answer a request that found no handler slot, without spawning a thread."""
    body = json.dumps({
        "error": "server is at its concurrent request limit",
        "retry_after": OVERLOAD_RETRY_AFTER,
    }).encode("utf-8")
    head = (
        b"HTTP/1.1 503 Service Unavailable\r\n"
        b"Content-Type: application/json\r\n"
        b"Retry-After: " + str(OVERLOAD_RETRY_AFTER).encode("ascii") + b"\r\n"
        b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n"
        b"Connection: close\r\n\r\n"
    )
    try:
        request.settimeout(_REJECT_WRITE_TIMEOUT)
        # A TLS socket that has not handshaked yet cannot carry this plaintext
        # reply; the write fails fast and the connection is closed instead.
        request.sendall(head + body)
    except OSError:
        pass
    finally:
        try:
            server.shutdown_request(request)
        except OSError:
            pass


def limit_http_server(server, *, max_concurrent=None,
                      queue_size=DEFAULT_REQUEST_QUEUE_SIZE):
    """Bound an already bound HTTP server instance and return it.

    ``max_concurrent`` defaults to ``YUKI_HTTP_MAX_CONCURRENCY`` (or 16).  The
    accept backlog is raised from the stdlib default and excess requests are
    answered with 503 ``Retry-After``.  Servers without the socketserver hook
    methods (test doubles) still receive the advertised limits.
    """
    if max_concurrent is None:
        max_concurrent = configured_max_concurrent_requests()
    if (isinstance(queue_size, bool) or not isinstance(queue_size, int)
            or not 1 <= queue_size <= REQUEST_QUEUE_SIZE_CEILING):
        raise ValueError(
            f"queue_size must be in [1, {REQUEST_QUEUE_SIZE_CEILING}]")
    gate = RequestGate(max_concurrent)
    server.request_gate = gate
    server.request_queue_size = queue_size
    # The listener was already activated with the stdlib backlog; listen again
    # with the configured bound so a burst queues in the kernel instead of in
    # unbounded Python threads.
    try:
        server.socket.listen(queue_size)
    except (AttributeError, OSError):
        pass
    hooks = ("process_request", "process_request_thread", "finish_request")
    if not all(hasattr(server, name) for name in hooks):
        return server
    base_process_request = server.process_request
    base_process_request_thread = server.process_request_thread
    base_finish_request = server.finish_request

    def process_request(request, client_address):
        if not gate.try_acquire():
            _reject_overloaded(server, request)
            return
        try:
            base_process_request(request, client_address)
        except BaseException:
            gate.release()
            raise

    def process_request_thread(request, client_address):
        try:
            base_process_request_thread(request, client_address)
        finally:
            gate.release()

    def finish_request(request, client_address):
        handshake_timeout = getattr(server, "tls_handshake_timeout", None)
        if handshake_timeout is not None and isinstance(request, ssl.SSLSocket):
            try:
                request.settimeout(handshake_timeout)
                request.do_handshake()
            except (ssl.SSLError, OSError):
                return
        base_finish_request(request, client_address)

    server.process_request = process_request
    server.process_request_thread = process_request_thread
    server.finish_request = finish_request
    return server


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
            else:
                self.reply({"error": "not found"}, 404)
        except (LookupError, KeyError):
            self.reply({"error": "not found"}, 404)
        except ValueError as exc:
            self.reply({"error": str(exc)}, 400)

    def do_POST(self):
        if self.path not in ("/register", "/transfer"):
            self.reply({"error": "not found"}, 404)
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


def make_server(node, host="127.0.0.1", port=0, *, max_concurrent=None):
    """Bind only a literal loopback address; callers own server/node lifetime."""
    if not ipaddress.ip_address(host).is_loopback or ":" in host:
        raise ValueError("test RPC requires an IPv4 loopback address")
    server = ThreadingHTTPServer((host, port), NativeRequestHandler)
    try:
        server.daemon_threads = True
        server.node = node
        return limit_http_server(server, max_concurrent=max_concurrent)
    except BaseException:
        server.server_close()
        raise
