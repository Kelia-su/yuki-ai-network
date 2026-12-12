"""Bounded HTTP transport shared by the operator, RPC and dashboard servers.

The stdlib :class:`http.server.ThreadingHTTPServer` spawns one unbounded thread
per accepted connection, so a client that floods or stalls connections could
exhaust the process.  :func:`limit_http_server` caps the number of
simultaneously executing handlers, raises the kernel accept backlog and
answers excess connections with a retryable 503 before a thread or a request
body is allocated.

The rejection write runs on the accept loop, not in a handler thread, so it is
deliberately tiny: plaintext sockets get a bounded write and TLS sockets are
closed without any write at all (a TLS write before the handshake would force
the handshake itself to run on the accept loop).

This module imports only the standard library.  The deployment dashboards load
it without the prototype package's ML-DSA dependency, and
:mod:`yuki.native_rpc` re-exports the same names for the testnet RPC.
"""
from __future__ import annotations

import json
import os
import socket
import ssl
import threading
import time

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
#: Upper bound for writing the 503 from the accept loop.  A client that is not
#: reading its socket can only delay the next accept by this much; a longer
#: value (the old 5 s) let one stalled peer freeze the listener.
REJECT_WRITE_TIMEOUT = 0.2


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


def _shutdown_request(server, request) -> None:
    """Close one rejected connection, never letting transport errors escape."""
    try:
        server.shutdown_request(request)
    except (AttributeError, OSError, ValueError):
        try:
            request.close()
        except (AttributeError, OSError, ValueError):
            pass


def _drain_rejected_plaintext(request) -> None:
    """Half-close and drain a plaintext peer so it can read the 503 first.

    Closing a socket that still has unread request bytes makes the OS reset the
    connection, which can discard the 503 before the peer reads it (observed as
    ``ConnectionAbortedError`` on Windows).  Half-closing the write side and
    draining the peer's bytes under the same short timeout lets the reply land
    while a peer that never finishes sending is still bounded by
    :data:`REJECT_WRITE_TIMEOUT`.
    """
    try:
        request.shutdown(socket.SHUT_WR)
    except OSError:
        return
    # Bound the *whole* drain, not just each recv: a peer that keeps sending
    # must not be able to hold the accept loop hostage past the short budget.
    deadline = time.monotonic() + REJECT_WRITE_TIMEOUT
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        try:
            request.settimeout(remaining)
            if not request.recv(4096):
                return
        except OSError:
            return


def _reject_overloaded(server, request) -> None:
    """Answer a request that found no handler slot, without spawning a thread.

    This runs on the accept loop.  A plaintext socket receives the retryable
    503 under :data:`REJECT_WRITE_TIMEOUT`, so a peer that never reads can delay
    the next accept by at most that short bound.  An ``ssl.SSLSocket`` may not
    have handshaken yet (``do_handshake_on_connect=False``): writing through it
    would drive the TLS handshake *in place on the accept thread*, letting one
    slow client block every later connection for the whole handshake timeout.
    Such connections are therefore closed immediately, without any write.
    """
    try:
        if not isinstance(request, ssl.SSLSocket):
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
            request.settimeout(REJECT_WRITE_TIMEOUT)
            request.sendall(head + body)
            if isinstance(request, socket.socket):
                _drain_rejected_plaintext(request)
    except OSError:
        pass
    finally:
        _shutdown_request(server, request)


def limit_http_server(server, *, max_concurrent=None,
                      queue_size=DEFAULT_REQUEST_QUEUE_SIZE):
    """Bound an already bound HTTP server instance and return it.

    ``max_concurrent`` defaults to ``YUKI_HTTP_MAX_CONCURRENCY`` (or 16).  The
    accept backlog is raised from the stdlib default and excess requests are
    answered with 503 ``Retry-After``.  Servers without the socketserver hook
    methods (test doubles) still receive the advertised limits.

    Gate accounting: a slot is acquired before the handler thread is started
    and released by that thread's ``process_request_thread`` wrapper, so a
    rejected connection never consumes a slot and a finished or crashed
    handler always returns its slot.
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
