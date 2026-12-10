"""Mutual-TLS HTTP server for :class:`yuki.replica_http.ReplicaOperatorAPI`.

This transport never exposes plaintext HTTP. Every client must present a
certificate signed by the configured ``client_ca`` during the TLS >= 1.2
handshake, and every route enforces exact peer Organizational Unit (OU)
authorization before delegating to :class:`ReplicaOperatorAPI`.
"""

from __future__ import annotations

import hmac
import json
import os
import ssl
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from .native_node import NativeNode
from .replica_http import MAX_BODY, ReplicaOperatorAPI

DEFAULT_OPERATOR_OU = "yuki-replica-operator"
DEFAULT_WORKER_OU = "yuki-replica-worker"
DEFAULT_REQUEST_TIMEOUT = 30.0
DEFAULT_HANDSHAKE_TIMEOUT = 10.0


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def _require_path(value: str | os.PathLike[str], label: str) -> str:
    if value is None:
        raise ValueError(f"{label} is required")
    path = os.fspath(value)
    if not isinstance(path, str) or not path:
        raise ValueError(f"{label} must be a non-empty path")
    return path


def _require_ou(value: str, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    return value


def peer_ou_from_cert(peercert: dict | None) -> str | None:
    """Return the sole Organizational Unit from a verified peer certificate."""
    if not isinstance(peercert, dict):
        return None
    ous = [
        value
        for rdn in peercert.get("subject", ())
        for key, value in rdn
        if key == "organizationalUnitName"
    ]
    if len(ous) != 1:
        return None
    value = ous[0]
    return value if isinstance(value, str) and value else None


def _build_ssl_context(
    *,
    server_cert: str | os.PathLike[str],
    server_key: str | os.PathLike[str],
    client_ca: str | os.PathLike[str],
) -> ssl.SSLContext:
    cert_path = _require_path(server_cert, "server_cert")
    key_path = _require_path(server_key, "server_key")
    ca_path = _require_path(client_ca, "client_ca")

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(certfile=cert_path, keyfile=key_path)
    context.verify_mode = ssl.CERT_REQUIRED
    context.load_verify_locations(cafile=ca_path)
    return context


class ReplicaRequestHandler(BaseHTTPRequestHandler):
    server_version = "YukiReplicaMTLS/0.1"
    timeout = DEFAULT_REQUEST_TIMEOUT

    server: ReplicaMTLSServer  # type: ignore[assignment]

    def log_message(self, *args) -> None:
        pass

    def _send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _peer_ou(self) -> str | None:
        if not isinstance(self.connection, ssl.SSLSocket):
            return None
        return peer_ou_from_cert(self.connection.getpeercert())

    def _authenticate_role(self) -> str | None:
        ou = self._peer_ou()
        if ou is None:
            return None
        if hmac.compare_digest(ou, self.server.operator_ou):
            return "operator"
        if hmac.compare_digest(ou, self.server.worker_ou):
            return "worker"
        return None

    def _parse_path(self) -> str | None:
        parsed = urlsplit(self.path)
        if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment:
            self._send_json(400, {"error": "invalid request path"})
            return None
        path = parsed.path
        if not path.startswith("/") or len(path) > 2048 or any(ord(c) <= 32 for c in path):
            self._send_json(400, {"error": "invalid request path"})
            return None
        return path

    def _parse_content_length(self, *, required: bool) -> int | None:
        if self.headers.get("Transfer-Encoding") is not None:
            self.close_connection = True
            self._send_json(400, {"error": "transfer encoding not supported"})
            return None
        raw_lengths = self.headers.get_all("Content-Length")
        if not raw_lengths:
            if required:
                self._send_json(400, {"error": "Content-Length header is required"})
                return None
            return 0
        if len(raw_lengths) != 1:
            self.close_connection = True
            self._send_json(400, {"error": "invalid Content-Length"})
            return None
        raw_value = raw_lengths[0].strip()
        if not raw_value.isascii() or not raw_value.isdigit():
            self.close_connection = True
            self._send_json(400, {"error": "invalid Content-Length"})
            return None
        length = int(raw_value)
        if length > MAX_BODY:
            self.close_connection = True
            self._send_json(413, {"error": "request body too large"})
            return None
        return length

    def _read_json_body(self) -> dict | None:
        length = self._parse_content_length(required=True)
        if length is None:
            return None
        if length == 0:
            self._send_json(400, {"error": "body is required"})
            return None
        try:
            raw = self.rfile.read(length)
        except TimeoutError:
            self.close_connection = True
            self._send_json(408, {"error": "request body read timed out"})
            return None
        if len(raw) != length:
            self.close_connection = True
            self._send_json(400, {"error": "incomplete request body"})
            return None
        try:
            data = json.loads(
                raw.decode("utf-8"),
                parse_constant=_reject_json_constant,
            )
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            self._send_json(400, {"error": str(exc)})
            return None
        if not isinstance(data, dict):
            self._send_json(400, {"error": "body must be a JSON object"})
            return None
        return data

    def do_GET(self) -> None:  # noqa: N802
        role = self._authenticate_role()
        if role is None:
            self.close_connection = True
            self._send_json(403, {"error": "forbidden"})
            return
        path = self._parse_path()
        if path is None:
            return
        if not path.startswith("/replica/group/"):
            self._send_json(404, {"error": "unknown route"})
            return
        length = self._parse_content_length(required=False)
        if length is None:
            return
        if length > 0:
            self.close_connection = True
            self._send_json(400, {"error": "GET does not accept a body"})
            return
        status, payload = self.server.api.dispatch("GET", path, None)
        self._send_json(status, payload)

    def do_POST(self) -> None:  # noqa: N802
        role = self._authenticate_role()
        if role is None:
            self.close_connection = True
            self._send_json(403, {"error": "forbidden"})
            return
        path = self._parse_path()
        if path is None:
            return
        if path == "/replica/group":
            if role != "operator":
                self.close_connection = True
                self._send_json(403, {"error": "forbidden: operator OU required"})
                return
        elif path == "/replica/reveal":
            if role != "worker":
                self.close_connection = True
                self._send_json(403, {"error": "forbidden: worker OU required"})
                return
        else:
            self.close_connection = True
            self._send_json(404, {"error": "unknown route"})
            return

        body = self._read_json_body()
        if body is None:
            return
        status, payload = self.server.api.dispatch("POST", path, body)
        self._send_json(status, payload)

    def _method_not_allowed(self) -> None:
        role = self._authenticate_role()
        if role is None:
            self.close_connection = True
            self._send_json(403, {"error": "forbidden"})
            return
        self.close_connection = True
        self._send_json(405, {"error": "method not allowed"})

    do_PUT = _method_not_allowed
    do_DELETE = _method_not_allowed
    do_PATCH = _method_not_allowed
    do_HEAD = _method_not_allowed
    do_OPTIONS = _method_not_allowed


class ReplicaMTLSServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    handshake_timeout = DEFAULT_HANDSHAKE_TIMEOUT

    def __init__(
        self,
        server_address: tuple[str, int],
        node: NativeNode,
        *,
        ssl_context: ssl.SSLContext,
        operator_ou: str,
        worker_ou: str,
    ) -> None:
        if not isinstance(ssl_context, ssl.SSLContext):
            raise ValueError("ssl_context must be an ssl.SSLContext")
        if ssl_context.verify_mode != ssl.CERT_REQUIRED:
            raise ValueError("mTLS requires ssl.CERT_REQUIRED")
        if ssl_context.minimum_version < ssl.TLSVersion.TLSv1_2:
            raise ValueError("mTLS requires minimum TLS 1.2")

        self.node = node
        self.api = ReplicaOperatorAPI(node)
        self.ssl_context = ssl_context
        self.operator_ou = operator_ou
        self.worker_ou = worker_ou

        super().__init__(server_address, ReplicaRequestHandler)
        try:
            self.socket = self.ssl_context.wrap_socket(
                self.socket,
                server_side=True,
                do_handshake_on_connect=False,
            )
        except BaseException:
            self.server_close()
            raise

    def finish_request(self, request, client_address) -> None:
        if not isinstance(request, ssl.SSLSocket):
            return
        request.settimeout(self.handshake_timeout)
        try:
            request.do_handshake()
        except (ssl.SSLError, OSError):
            return
        if not request.getpeercert():
            return
        super().finish_request(request, client_address)

    def handle_error(self, request, client_address) -> None:
        exc = sys.exc_info()[1]
        if isinstance(
            exc,
            (
                ssl.SSLError,
                BrokenPipeError,
                ConnectionResetError,
                ConnectionAbortedError,
                TimeoutError,
            ),
        ):
            return
        super().handle_error(request, client_address)


def make_replica_server(
    node: NativeNode,
    host: str = "127.0.0.1",
    port: int = 0,
    *,
    server_cert: str | os.PathLike[str],
    server_key: str | os.PathLike[str],
    client_ca: str | os.PathLike[str],
    operator_ou: str = DEFAULT_OPERATOR_OU,
    worker_ou: str = DEFAULT_WORKER_OU,
) -> ReplicaMTLSServer:
    """Create (but do not start) an mTLS-only HTTP server for ReplicaOperatorAPI."""
    checked_operator_ou = _require_ou(operator_ou, "operator_ou")
    checked_worker_ou = _require_ou(worker_ou, "worker_ou")
    if checked_operator_ou == checked_worker_ou:
        raise ValueError("operator_ou and worker_ou must be distinct")

    ssl_context = _build_ssl_context(
        server_cert=server_cert,
        server_key=server_key,
        client_ca=client_ca,
    )
    return ReplicaMTLSServer(
        (host, port),
        node,
        ssl_context=ssl_context,
        operator_ou=checked_operator_ou,
        worker_ou=checked_worker_ou,
    )
