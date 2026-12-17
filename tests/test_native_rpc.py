"""Exercise the real socket boundary and canonical inclusion after rollback."""
import json
import socket
import ssl
import threading
import time
from decimal import Decimal
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from yuki import SIGNATURE_SUITE, canonical, units
from yuki.accounts import TransferEnvelope, registration_message
from yuki.crypto.hybrid import HybridKeyPair
from yuki.http_limits import (
    REJECT_WRITE_TIMEOUT,
    RequestGate as TransportRequestGate,
    _reject_overloaded,
)
from yuki.native_node import NativeNode
from yuki.native_rpc import (
    DEFAULT_MAX_CONCURRENT_REQUESTS,
    DEFAULT_REQUEST_QUEUE_SIZE,
    MAX_CONCURRENT_REQUESTS_ENV,
    RequestGate,
    limit_http_server,
    make_server,
)
from yuki.exchange_sandbox import ExchangeSandbox


def test_rpc_signed_transfer_inclusion_restart_and_reorg(tmp_path):
    producer = HybridKeyPair.generate()
    node = NativeNode(tmp_path / "rpc.db", network="yuki-testnet", producer_key=producer)
    server = make_server(node)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = "http://127.0.0.1:" + str(server.server_port)

    def call(path, payload=None):
        request = Request(base + path, data=None if payload is None else json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=10) as response:
            return json.load(response)

    def register(key):
        proof = key.sign(registration_message(key.public_key, network=node.network,
                         suite=SIGNATURE_SUITE, activation_height=node.status()["height"]),
                         ctx=canonical.MLDSA_CTX_POP)
        return bytes.fromhex(call("/register", {"public_key": key.public_key.to_bytes().hex(),
                                               "proof": proof.to_bytes().hex()})["address"])

    try:
        alice_key, bob_key = HybridKeyPair.generate(), HybridKeyPair.generate()
        alice, bob = register(alice_key), register(bob_key)
        node.testnet_faucet(alice, Decimal("10"))
        node.produce_block()  # target rollback snapshot contains accounts/funding
        envelope = TransferEnvelope(sender=alice, recipient=bob, amount=Decimal("2"),
                                    fee=Decimal("0.000001"), nonce=0, expiry_height=100, key_version=1)
        signed = {"envelope": envelope.to_bytes().hex(), "signature": alice_key.sign(
                  envelope.signing_message(), ctx=envelope.signing_ctx()).to_bytes().hex()}
        sandbox = ExchangeSandbox(tmp_path / "exchange.db", base, confirmations=2)
        sandbox.enqueue_withdrawal("withdrawal-1", signed["envelope"], signed["signature"])
        receipt = sandbox.broadcast("withdrawal-1")
        sandbox.close()
        sandbox = ExchangeSandbox(tmp_path / "exchange.db", base, confirmations=2)
        assert sandbox.broadcast("withdrawal-1") == receipt
        assert call("/transfer", signed) == receipt
        txid = receipt["txid"]
        assert call("/transaction/" + txid)["confirmations"] == 0
        assert sandbox.observe_deposit(txid, bob.hex())["state"] == "pending"
        node.produce_block()
        view = call("/transaction/" + txid)
        assert view["status"] == "included" and view["confirmations"] == 1
        assert call("/account/" + alice.hex())["next_nonce"] == 1
        assert call("/block/2")["hash"] == view["block_hash"]
        node.produce_block()
        assert call("/transaction/" + txid)["confirmations"] == 2
        assert sandbox.observe_deposit(txid, bob.hex())["state"] == "credited"
        assert sandbox.observe_deposit(txid, bob.hex())["state"] == "credited"
        assert sandbox.db.execute("SELECT COUNT(*) FROM deposits").fetchone()[0] == 1
        node.rollback_to(1)
        assert sandbox.observe_deposit(txid, bob.hex())["state"] == "reverted"
        assert call("/transaction/" + txid)["status"] == "reverted"
        assert call("/transaction/" + txid)["confirmations"] == 0
        call("/transfer", signed)
        node.produce_block()
        assert call("/transaction/" + txid)["confirmations"] == 1
        with pytest.raises(HTTPError) as error:
            call("/faucet", {"amount": "999"})
        assert error.value.code == 404
        with pytest.raises(HTTPError):
            call("/transfer", {**signed, "signature": "00"})
        sandbox.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        node.store.close()
    restored = NativeNode(tmp_path / "rpc.db", network="yuki-testnet", producer_key=producer)
    assert restored.account(bob).balance == Decimal("2")
    restored.store.close()


def test_rpc_loopback_only(tmp_path):
    with pytest.raises(ValueError):
        make_server(None, "0.0.0.0")


def test_sandbox_withdrawal_lifecycle_reorg_resend_and_identity_pin(tmp_path):
    producer = HybridKeyPair.generate()
    node = NativeNode(tmp_path / "rpc.db", network="yuki-testnet", producer_key=producer)
    other = NativeNode(tmp_path / "other.db", network="yuki-testnet",
                       producer_key=HybridKeyPair.generate())
    server = make_server(node)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = "http://127.0.0.1:" + str(server.server_port)

    def register(key):
        proof = key.sign(registration_message(key.public_key, network=node.network,
                         suite=SIGNATURE_SUITE, activation_height=node.status()["height"]),
                         ctx=canonical.MLDSA_CTX_POP)
        return node.register(key.public_key, proof)

    sandbox = None
    try:
        hot_key, user_key = HybridKeyPair.generate(), HybridKeyPair.generate()
        hot, user = register(hot_key), register(user_key)
        node.testnet_faucet(hot, Decimal("10"))
        node.produce_block()  # height 1 snapshot: accounts and hot-wallet funding
        envelope = TransferEnvelope(sender=hot, recipient=user, amount=Decimal("4"),
                                    fee=Decimal("0.000001"), nonce=0, expiry_height=100, key_version=1)
        signature = hot_key.sign(envelope.signing_message(), ctx=envelope.signing_ctx())
        sandbox = ExchangeSandbox(tmp_path / "exchange.db", base, confirmations=2)
        txid = sandbox.enqueue_withdrawal("w-1", envelope.to_bytes().hex(), signature.to_bytes().hex())
        assert sandbox.observe_withdrawal("w-1")["state"] == "queued"
        assert sandbox.broadcast("w-1")["txid"] == txid
        assert sandbox.observe_withdrawal("w-1")["state"] == "accepted"
        node.produce_block()  # height 2 includes it
        seen = sandbox.observe_withdrawal("w-1")
        assert seen["state"] == "included" and seen["confirmations"] == 1
        node.produce_block()
        confirmed = sandbox.observe_withdrawal("w-1")
        assert confirmed["state"] == "confirmed" and confirmed["block_hash"] == seen["block_hash"]
        # A lost-response retry must not regress an observed confirmation.
        sandbox.broadcast("w-1")
        assert sandbox.db.execute("SELECT state FROM withdrawals WHERE request_id='w-1'").fetchone()[0] == "confirmed"

        node.rollback_to(1)
        reverted = sandbox.observe_withdrawal("w-1")
        assert reverted["state"] == "reverted" and reverted["confirmations"] == 0
        assert node.account(user).balance == units.ZERO
        assert sandbox.broadcast("w-1")["txid"] == txid  # original bytes only
        assert sandbox.observe_withdrawal("w-1")["state"] == "accepted"
        node.produce_block()
        node.produce_block()
        assert sandbox.observe_withdrawal("w-1")["state"] == "confirmed"
        assert node.account(user).balance == Decimal("4")
        state = node.reconcile()
        assert state["reconciled"] is True and state["mint_sources_reconciled"] is True
        assert sandbox.observe_deposit(txid, user.hex())["state"] == "credited"

        # A different chain behind the same loopback port must not be observed.
        before = sandbox.db.execute("SELECT * FROM withdrawals").fetchall()
        server.node = other
        with pytest.raises(ValueError, match="identity changed"):
            sandbox.observe_withdrawal("w-1")
        with pytest.raises(ValueError, match="identity changed"):
            sandbox.observe_deposit(txid, user.hex())
        with pytest.raises(ValueError, match="identity changed"):
            sandbox.broadcast("w-1")
        assert sandbox.db.execute("SELECT * FROM withdrawals").fetchall() == before
        server.node = node
        assert sandbox.observe_withdrawal("w-1")["state"] == "confirmed"
    finally:
        if sandbox is not None:
            sandbox.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        node.store.close()
        other.store.close()


# -- bounded HTTP transport -------------------------------------------------


def _start_server(node, **kwargs):
    server = make_server(node, **kwargs)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, "http://127.0.0.1:" + str(server.server_port)


def _stop_server(node, server, thread):
    server.shutdown()
    server.server_close()
    thread.join(timeout=10)
    node.store.close()


def test_health_and_network_are_bounded_work(tmp_path):
    """/health and /network must not count tables or rebuild the state root."""
    producer = HybridKeyPair.generate()
    node = NativeNode(tmp_path / "health.db", network="yuki-testnet", producer_key=producer)
    server, thread, base = _start_server(node)
    statements = []
    node.store._conn.set_trace_callback(statements.append)
    try:
        for path in ("/health", "/network"):
            statements.clear()
            with urlopen(base + path, timeout=10) as response:
                body = json.load(response)
            assert body["network"] == "yuki-testnet"
            assert body["mode"] == "native-testnet"
            assert body["production"] is False
            assert body["chain_id"] == node.chain_id
            assert body["height"] == 0 and body["day"] == 0
            assert body["blocks"] == 1
            assert body["producer"] == producer.public_key.to_bytes().hex()
            assert body["clock_mode"] == "manual-test-clock"
            assert body["manual_clock"] is True
            # One node_state row read; no COUNT or state-table query.
            assert 1 <= len(statements) <= 2, statements
            assert all("node_state" in sql for sql in statements), statements
            assert not any("count(" in sql.lower() for sql in statements), statements
        node.produce_block()
        statements.clear()
        with urlopen(base + "/health", timeout=10) as response:
            body = json.load(response)
        assert body["height"] == 1 and body["blocks"] == 2
        assert len(statements) <= 2, statements
    finally:
        node.store._conn.set_trace_callback(None)
        _stop_server(node, server, thread)


def test_concurrent_handler_cap_rejects_excess_with_503(tmp_path):
    node = NativeNode(tmp_path / "cap.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    server, thread, base = _start_server(node, max_concurrent=1)
    assert server.request_gate.max_concurrent == 1
    assert server.request_queue_size == DEFAULT_REQUEST_QUEUE_SIZE
    stalled = None
    try:
        stalled = socket.create_connection(
            ("127.0.0.1", server.server_port), timeout=10)
        # A complete request line plus an unfinished header: the handler is
        # admitted and blocks waiting for the rest of the headers.
        stalled.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Stall: ")
        deadline = time.monotonic() + 10
        while server.request_gate.in_flight < 1:
            assert time.monotonic() < deadline, "the stalled handler was never admitted"
            time.sleep(0.01)
        with socket.create_connection(
                ("127.0.0.1", server.server_port), timeout=10) as excess:
            excess.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            status_line = excess.makefile("rb").readline().decode("ascii")
        assert " 503 " in status_line, status_line
        # The rejected connection never acquired a slot: only the stalled one.
        assert server.request_gate.in_flight == 1
        stalled.close()
        stalled = None
        deadline = time.monotonic() + 10
        while server.request_gate.in_flight:
            assert time.monotonic() < deadline, "the stalled slot was not released"
            time.sleep(0.01)
        with urlopen(base + "/health", timeout=10) as response:
            assert response.status == 200
    finally:
        if stalled is not None:
            stalled.close()
        _stop_server(node, server, thread)


def test_handler_cap_comes_from_the_environment_and_fails_closed(tmp_path, monkeypatch):
    node = NativeNode(tmp_path / "env-cap.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    try:
        monkeypatch.delenv(MAX_CONCURRENT_REQUESTS_ENV, raising=False)
        server = make_server(node)
        try:
            assert server.request_gate.max_concurrent == DEFAULT_MAX_CONCURRENT_REQUESTS
        finally:
            server.server_close()
        monkeypatch.setenv(MAX_CONCURRENT_REQUESTS_ENV, "3")
        server = make_server(node)
        try:
            assert server.request_gate.max_concurrent == 3
        finally:
            server.server_close()
        for bad in ("0", "-1", "not-a-number", str(10_000)):
            monkeypatch.setenv(MAX_CONCURRENT_REQUESTS_ENV, bad)
            with pytest.raises(ValueError):
                make_server(node)
    finally:
        node.store.close()


def test_request_gate_bounds_concurrent_handlers_without_threads():
    gate = RequestGate(2)
    assert gate.try_acquire() is True
    assert gate.try_acquire() is True
    # The third claim is refused immediately instead of blocking or spawning.
    assert gate.try_acquire() is False
    assert gate.in_flight == 2 and gate.available == 0
    gate.release()
    assert gate.try_acquire() is True
    gate.release()
    gate.release()
    assert gate.in_flight == 0 and gate.available == 2
    with pytest.raises(RuntimeError):
        gate.release()
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            RequestGate(bad)


def test_limit_http_server_handles_a_non_socketserver_double():
    class FakeServer:
        pass

    server = limit_http_server(FakeServer(), max_concurrent=3, queue_size=8)
    assert isinstance(server.request_gate, TransportRequestGate)
    assert server.request_gate.max_concurrent == 3
    assert server.request_gate.in_flight == 0
    assert server.request_queue_size == 8
    with pytest.raises(ValueError):
        limit_http_server(FakeServer(), max_concurrent=1, queue_size=0)


# -- overload rejection must never stall the accept loop -------------------


def test_reject_write_timeout_is_short_enough_for_the_accept_loop():
    assert 0 < REJECT_WRITE_TIMEOUT <= 0.2


def test_overload_rejection_writes_a_retryable_503_with_a_bounded_timeout():
    class RecordingRequest:
        def __init__(self):
            self.timeout = None
            self.written = b""

        def settimeout(self, value):
            self.timeout = value

        def sendall(self, data):
            self.written = data

    class RecordingServer:
        def __init__(self):
            self.shutdown = []

        def shutdown_request(self, request):
            self.shutdown.append(request)

    request, server = RecordingRequest(), RecordingServer()
    started = time.monotonic()
    _reject_overloaded(server, request)
    assert time.monotonic() - started < 1.0
    assert request.timeout is not None
    assert 0 < request.timeout <= 0.2
    assert request.written.startswith(b"HTTP/1.1 503 Service Unavailable\r\n")
    assert b"Retry-After: 2\r\n" in request.written
    assert b"Connection: close\r\n" in request.written
    assert b'"retry_after": 2' in request.written
    assert server.shutdown == [request]


def test_overload_rejection_swallows_a_stalled_or_broken_plaintext_write():
    class StalledRequest:
        def settimeout(self, value):
            self.timeout = value

        def sendall(self, data):
            raise TimeoutError("peer is not reading")

    class BrokenRequest:
        def settimeout(self, value):
            pass

        def sendall(self, data):
            raise ConnectionResetError("peer is gone")

    class RecordingServer:
        def __init__(self):
            self.shutdown = []

        def shutdown_request(self, request):
            self.shutdown.append(request)

    for request in (StalledRequest(), BrokenRequest()):
        server = RecordingServer()
        started = time.monotonic()
        _reject_overloaded(server, request)  # must not raise or block
        assert time.monotonic() - started < 1.0
        assert server.shutdown == [request]


def test_overload_rejection_closes_a_tls_socket_without_write_or_handshake(monkeypatch):
    """Regression: writing here used to drive the TLS handshake on the accept loop."""
    server_socket, client_socket = socket.socketpair()
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls_request = context.wrap_socket(
        server_socket, server_side=True, do_handshake_on_connect=False)
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(args)
        raise AssertionError(
            "an overloaded TLS connection must not be written to or handshaken")

    monkeypatch.setattr(ssl.SSLSocket, "sendall", forbidden)
    monkeypatch.setattr(ssl.SSLSocket, "do_handshake", forbidden)

    class RecordingServer:
        def __init__(self):
            self.shutdown = []

        def shutdown_request(self, request):
            self.shutdown.append(request)
            request.shutdown(socket.SHUT_WR)
            request.close()

    server = RecordingServer()
    try:
        started = time.monotonic()
        _reject_overloaded(server, tls_request)
        assert time.monotonic() - started < 1.0
        assert calls == []
        assert server.shutdown == [tls_request]
        # The peer sees an immediate EOF, not a 503 and not a TLS record.
        assert client_socket.recv(1024) == b""
    finally:
        client_socket.close()


def test_overload_rejection_closes_a_dead_plaintext_socket_without_raising():
    request_socket, peer = socket.socketpair()
    peer.close()

    class ClosingServer:
        def shutdown_request(self, request):
            try:
                request.shutdown(socket.SHUT_WR)
            finally:
                request.close()

    try:
        started = time.monotonic()
        _reject_overloaded(ClosingServer(), request_socket)  # must not raise
        assert time.monotonic() - started < 1.0
    finally:
        try:
            request_socket.close()
        except OSError:
            pass


def test_overload_rejection_drain_is_bounded_against_a_continuous_sender():
    """A peer that keeps sending must not extend the accept-loop budget."""
    request_socket, peer = socket.socketpair()
    stop = threading.Event()

    def flood():
        try:
            while not stop.is_set():
                peer.send(b"x" * 4096)
        except OSError:
            pass

    thread = threading.Thread(target=flood, daemon=True)
    thread.start()

    class ClosingServer:
        def shutdown_request(self, request):
            request.close()

    try:
        started = time.monotonic()
        _reject_overloaded(ClosingServer(), request_socket)
        elapsed = time.monotonic() - started
        assert elapsed < 1.0, f"the drain blocked for {elapsed:.3f}s"
    finally:
        stop.set()
        try:
            request_socket.close()
        except OSError:
            pass
        try:
            peer.close()
        except OSError:
            pass
        thread.join(5)
