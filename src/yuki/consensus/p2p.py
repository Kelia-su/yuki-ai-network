"""Minimal asynchronous P2P transport for the consensus prototype.

Frames are a 4-byte big-endian length followed by canonical JSON. This is a
testnet transport, not a production anonymity/TLS layer: peers are identified by
a caller-supplied node id and messages are not encrypted or authenticated here.
Consensus signatures are validated above this layer.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import ssl
import uuid
from typing import Any, Awaitable, Callable

MAX_FRAME = 4 * 1024 * 1024
READ_TIMEOUT = 30.0

Message = dict[str, Any]
Handler = Callable[[str, Message], Awaitable[Message | None]]
IdentityExtractor = Callable[[dict], str | None]


def certificate_fingerprint(der: bytes | None) -> str | None:
    if not isinstance(der, (bytes, bytearray)):
        return None
    return hashlib.sha256(bytes(der)).hexdigest()


def validator_identity_from_cert(peercert: dict | None) -> str | None:
    """Extract the validator id from the certificate OU field.

    Certificates are issued with ``OU=<validator id>``; the TLS handshake has
    already verified the chain when the server uses CERT_REQUIRED.
    """
    if not isinstance(peercert, dict):
        return None
    organizational_units = [
        value
        for rdn in peercert.get("subject", ())  # type: ignore[union-attr]
        for key, value in rdn
        if key == "organizationalUnitName"
    ]
    if len(organizational_units) != 1:
        return None
    value = organizational_units[0]
    return value if isinstance(value, str) and value else None


class P2PError(RuntimeError):
    pass


def encode_frame(message: Message) -> bytes:
    if not isinstance(message, dict):
        raise P2PError("message must be a dict")
    try:
        payload = json.dumps(message, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise P2PError(f"message is not JSON serializable: {exc}") from exc
    if not payload or len(payload) > MAX_FRAME:
        raise P2PError(f"frame size must be in [1, {MAX_FRAME}]")
    return len(payload).to_bytes(4, "big") + payload


async def read_frame(reader: asyncio.StreamReader) -> Message:
    header = await reader.readexactly(4)
    length = int.from_bytes(header, "big")
    if length <= 0 or length > MAX_FRAME:
        raise P2PError(f"invalid frame length: {length}")
    payload = await reader.readexactly(length)
    try:
        value = json.loads(
            payload.decode("utf-8"),
            parse_constant=lambda value: (_ for _ in ()).throw(
                P2PError(f"non-finite JSON constant: {value}")),
            parse_float=lambda value: (_ for _ in ()).throw(
                P2PError(f"floating-point JSON value: {value}")),
        )
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise P2PError("frame is not valid JSON") from exc
    if not isinstance(value, dict):
        raise P2PError("frame must be a JSON object")
    return value


class P2PServer:
    """Request/response server with optional broadcast to connected peers."""

    def __init__(self, host: str, port: int, *, node_id: str,
                 handler: Handler, allowed_node_ids: set[str] | None = None,
                 max_connections: int = 64,
                 read_timeout: float = READ_TIMEOUT,
                 ssl_context: ssl.SSLContext | None = None,
                 require_tls_identity: bool = False,
                 identity_extractor: IdentityExtractor = validator_identity_from_cert,
                 allowed_cert_fingerprints: dict[str, str] | None = None) -> None:
        self.host = host
        self.port = port
        self.node_id = node_id
        self.handler = handler
        self.allowed_node_ids = (set(allowed_node_ids)
                                 if allowed_node_ids is not None else None)
        self.max_connections = max(1, int(max_connections))
        self.read_timeout = float(read_timeout)
        self.ssl_context = ssl_context
        self.require_tls_identity = bool(require_tls_identity)
        self.identity_extractor = identity_extractor
        self.allowed_cert_fingerprints = (
            {str(k): str(v).lower() for k, v in allowed_cert_fingerprints.items()}
            if allowed_cert_fingerprints is not None else None)
        self._active = 0
        self._server: asyncio.AbstractServer | None = None
        self._writers: dict[str, dict[asyncio.StreamWriter, str | None]] = {}
        self._handlers: set[asyncio.Task] = set()
        self._lock = asyncio.Lock()

    def _remove_writer_locked(
            self, peer_id: str | None, writer: asyncio.StreamWriter) -> None:
        if not peer_id:
            return
        peer_writers = self._writers.get(peer_id)
        if peer_writers is None:
            return
        peer_writers.pop(writer, None)
        if not peer_writers:
            self._writers.pop(peer_id, None)

    async def start(self) -> None:
        if self._server is not None:
            raise P2PError("server already started")
        self._server = await asyncio.start_server(
            self._handle, self.host, self.port, ssl=self.ssl_context,
            ssl_handshake_timeout=10.0 if self.ssl_context else None)
        sockets = self._server.sockets or []
        if sockets:
            self.port = int(sockets[0].getsockname()[1])

    @property
    def bound_port(self) -> int:
        return self.port

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            self._server = None
        async with self._lock:
            writers = [
                writer
                for peer_writers in self._writers.values()
                for writer in peer_writers
            ]
            self._writers.clear()
            handlers = list(self._handlers)
            self._handlers.clear()
        for writer in writers:
            writer.close()
        for handler in handlers:
            handler.cancel()
        if handlers:
            await asyncio.gather(*handlers, return_exceptions=True)
        for writer in writers:
            try:
                await asyncio.wait_for(writer.wait_closed(), timeout=1.0)
            except (ConnectionError, OSError, asyncio.TimeoutError):
                pass

    async def _handle(self, reader: asyncio.StreamReader,
                      writer: asyncio.StreamWriter) -> None:
        peer_id = "unknown"
        registered_id = None
        ssl_object = writer.get_extra_info("ssl_object")
        peercert = writer.get_extra_info("peercert")
        if peercert is None and ssl_object is not None:
            peercert = ssl_object.getpeercert()
        cert_identity = (
            self.identity_extractor(peercert)
            if (self.ssl_context is not None or ssl_object is not None)
            else None
        )
        cert_der = (
            ssl_object.getpeercert(binary_form=True)
            if ssl_object is not None else None
        )
        cert_fingerprint = certificate_fingerprint(cert_der)
        if self.require_tls_identity and cert_identity is None:
            writer.close()
            return
        if (cert_identity is not None
                and self.allowed_node_ids is not None
                and cert_identity not in self.allowed_node_ids):
            writer.close()
            return
        allowed_fingerprints = self.allowed_cert_fingerprints
        if allowed_fingerprints is not None:
            if cert_fingerprint is None or cert_identity is None:
                writer.close()
                return
            expected = allowed_fingerprints.get(cert_identity)
            if (expected is None
                    or not hmac.compare_digest(cert_fingerprint, expected)):
                writer.close()
                return
        if self._active >= self.max_connections:
            writer.close()
            return
        self._active += 1
        task = asyncio.current_task()
        if task is not None:
            self._handlers.add(task)
        try:
            while True:
                message = await asyncio.wait_for(
                    read_frame(reader), timeout=self.read_timeout)
                peer = message.get("node_id")
                if self.allowed_node_ids is not None and (
                        not isinstance(peer, str)
                        or peer not in self.allowed_node_ids):
                    return
                if cert_identity is not None and peer != cert_identity:
                    return
                if self.allowed_cert_fingerprints is not None:
                    expected = self.allowed_cert_fingerprints.get(peer)
                    if (expected is None or cert_fingerprint is None
                            or not hmac.compare_digest(cert_fingerprint, expected)):
                        return
                if isinstance(peer, str) and peer:
                    if (self.allowed_node_ids is not None
                            and peer not in self.allowed_node_ids):
                        return
                    peer_id = peer
                    async with self._lock:
                        if self.allowed_cert_fingerprints is not None:
                            expected = self.allowed_cert_fingerprints.get(peer_id)
                            if (expected is None or cert_fingerprint is None
                                    or not hmac.compare_digest(
                                        cert_fingerprint, expected)):
                                return
                        if registered_id is not None and registered_id != peer_id:
                            self._remove_writer_locked(registered_id, writer)
                        self._writers.setdefault(peer_id, {})[writer] = cert_fingerprint
                    registered_id = peer_id
                response = await asyncio.wait_for(
                    self.handler(peer_id, message), timeout=READ_TIMEOUT)
                if response is not None:
                    if isinstance(response, dict) and "request_id" in message:
                        request_id = message["request_id"]
                        if (not isinstance(request_id, str)
                                or len(request_id) > 128):
                            return {"type": "ERROR", "error": "invalid request_id"}
                        response = dict(response)
                        response["request_id"] = request_id
                    writer.write(encode_frame(response))
                    await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError, P2PError,
                asyncio.TimeoutError):
            pass
        finally:
            if task is not None:
                self._handlers.discard(task)
            self._active = max(0, self._active - 1)
            async with self._lock:
                self._remove_writer_locked(peer_id, writer)
                if registered_id is not None and registered_id != peer_id:
                    self._remove_writer_locked(registered_id, writer)
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, OSError):
                pass

    async def update_cert_fingerprints(
            self, fingerprints: dict[str, str] | None) -> int:
        """Hot-update pins and close connections that are no longer trusted."""
        normalized = ({str(k): str(v).lower() for k, v in fingerprints.items()}
                      if fingerprints is not None else None)
        closed = 0
        async with self._lock:
            self.allowed_cert_fingerprints = normalized
            if normalized is None:
                return 0
            for peer_id, peer_writers in list(self._writers.items()):
                expected = normalized.get(peer_id)
                for writer, actual in list(peer_writers.items()):
                    if (expected is None or actual is None
                            or not hmac.compare_digest(actual, expected)):
                        peer_writers.pop(writer, None)
                        writer.close()
                        closed += 1
                if not peer_writers:
                    self._writers.pop(peer_id, None)
        return closed

    async def broadcast(self, message: Message) -> int:
        data = encode_frame(message)
        async with self._lock:
            writers = [
                (peer, writer)
                for peer, peer_writers in self._writers.items()
                for writer in peer_writers
            ]
        sent = 0
        for peer, writer in writers:
            is_closing = getattr(writer, "is_closing", None)
            if callable(is_closing) and is_closing():
                async with self._lock:
                    self._remove_writer_locked(peer, writer)
                continue
            try:
                writer.write(data)
                await writer.drain()
                sent += 1
            except (ConnectionError, OSError):
                async with self._lock:
                    self._remove_writer_locked(peer, writer)
        return sent


class P2PClient:
    """Small persistent client for one peer."""

    def __init__(self, host: str, port: int, *, node_id: str,
                 timeout: float = 5.0,
                 ssl_context: ssl.SSLContext | None = None,
                 expected_peer_id: str | None = None,
                 expected_cert_fingerprint: str | None = None) -> None:
        self.host = host
        self.port = port
        self.node_id = node_id
        self.timeout = timeout
        self.ssl_context = ssl_context
        self.expected_peer_id = expected_peer_id
        self.expected_cert_fingerprint = (
            expected_cert_fingerprint.lower() if expected_cert_fingerprint else None)
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        if self._writer is not None:
            return
        self._reader, self._writer = await asyncio.wait_for(
            asyncio.open_connection(
                self.host, self.port, ssl=self.ssl_context), timeout=self.timeout)
        if self.ssl_context is not None and (
                self.expected_peer_id is not None
                or self.expected_cert_fingerprint is not None):
            ssl_object = self._writer.get_extra_info("ssl_object")
            cert = ssl_object.getpeercert() if ssl_object is not None else None
            der = ssl_object.getpeercert(binary_form=True) if ssl_object is not None else None
            identity = validator_identity_from_cert(cert)
            fingerprint = certificate_fingerprint(der)
            if (self.expected_peer_id is not None
                    and identity != self.expected_peer_id):
                await self._reset_locked()
                raise P2PError("server certificate identity mismatch")
            if (self.expected_cert_fingerprint is not None
                    and (fingerprint is None or not hmac.compare_digest(
                        fingerprint, self.expected_cert_fingerprint))):
                await self._reset_locked()
                raise P2PError("server certificate fingerprint mismatch")

    async def request(self, message: Message) -> Message:
        async with self._lock:
            if self._writer is None or self._reader is None:
                await self.connect()
            assert self._writer is not None and self._reader is not None
            request_id = uuid.uuid4().hex
            payload = dict(message)
            payload.setdefault("node_id", self.node_id)
            payload["request_id"] = request_id
            try:
                self._writer.write(encode_frame(payload))
                await self._writer.drain()
                loop = asyncio.get_running_loop()
                deadline = loop.time() + self.timeout
                while True:
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        raise asyncio.TimeoutError
                    response = await asyncio.wait_for(
                        read_frame(self._reader), timeout=remaining)
                    if response.get("request_id") == request_id:
                        return response
            except (asyncio.IncompleteReadError, ConnectionError, OSError,
                    asyncio.TimeoutError, P2PError) as exc:
                await self._reset_locked()
                raise P2PError(f"peer request failed: {type(exc).__name__}") from exc

    async def _reset_locked(self) -> None:
        writer, self._writer = self._writer, None
        self._reader = None
        if writer is not None:
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, OSError):
                pass

    async def receive(self) -> Message:
        async with self._lock:
            if self._writer is None or self._reader is None:
                await self.connect()
            assert self._reader is not None
            return await asyncio.wait_for(
                read_frame(self._reader), timeout=self.timeout)

    async def update_expected_fingerprint(self, fingerprint: str | None) -> None:
        normalized = fingerprint.lower() if fingerprint else None
        changed = normalized != self.expected_cert_fingerprint
        self.expected_cert_fingerprint = normalized
        if changed:
            async with self._lock:
                await self._reset_locked()

    async def close(self) -> None:
        async with self._lock:
            writer, self._writer = self._writer, None
            self._reader = None
        if writer is not None:
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, OSError):
                pass
