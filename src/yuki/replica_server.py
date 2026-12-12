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
import re
import ssl
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from cryptography import x509
from cryptography.exceptions import UnsupportedAlgorithm

from .http_limits import limit_http_server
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


def _load_revoked_serials(
    crl_path: str | os.PathLike[str],
    client_ca: str | os.PathLike[str],
) -> tuple[set[int], datetime, dict[str, int | None], dict[str, set[int]]]:
    try:
        raw = Path(_require_path(crl_path, "crl_path")).read_bytes()
        blocks = re.findall(
            rb"-----BEGIN X509 CRL-----.*?-----END X509 CRL-----", raw, re.S)
        if not blocks:
            raise ValueError("CRL file contains no PEM CRL")
        crls = [x509.load_pem_x509_crl(block) for block in blocks]
        ca_bytes = Path(_require_path(client_ca, "client_ca")).read_bytes()
        if hasattr(x509, "load_pem_x509_certificates"):
            authorities = x509.load_pem_x509_certificates(ca_bytes)
        else:
            authorities = [x509.load_pem_x509_certificate(ca_bytes)]
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot load CRL or client CA: {exc}") from exc
    if not authorities:
        raise ValueError("client CA bundle is empty")
    now = datetime.now(timezone.utc)
    by_issuer: dict[str, set[int]] = {}
    numbers: dict[str, int | None] = {}
    next_updates: list[datetime] = []
    union: set[int] = set()
    for ca in authorities:
        issuer_key = ca.subject.rfc4514_string()
        if issuer_key in by_issuer:
            raise ValueError("duplicate client CA subject in bundle")
        matching = [crl for crl in crls if crl.issuer == ca.subject]
        if not matching:
            raise ValueError(f"no CRL for client CA issuer {issuer_key}")
        # Use the highest-numbered CRL if several are present for one issuer.
        crl = matching[0]
        best_number = -1
        for candidate in matching:
            try:
                candidate_number = candidate.extensions.get_extension_for_class(
                    x509.CRLNumber).value.crl_number
            except x509.ExtensionNotFound:
                candidate_number = -1
            if candidate_number >= best_number:
                best_number = candidate_number
                crl = candidate
        valid_signature = False
        last_error = None
        try:
            valid_signature = crl.is_signature_valid(ca.public_key())
        except (TypeError, ValueError, UnsupportedAlgorithm) as exc:
            last_error = exc
        if not valid_signature:
            raise ValueError(
                f"CRL signature is invalid for {issuer_key}: "
                f"{last_error or 'no matching key'}")
        try:
            crl.extensions.get_extension_for_class(x509.DeltaCRLIndicator)
        except x509.ExtensionNotFound:
            pass
        else:
            raise ValueError("delta CRLs are not supported")
        if hasattr(crl, "last_update_utc"):
            last_update = crl.last_update_utc
            next_update = crl.next_update_utc
        else:
            last_update = crl.last_update.replace(tzinfo=timezone.utc)
            next_update = crl.next_update
            if next_update is not None:
                next_update = next_update.replace(tzinfo=timezone.utc)
        if now < last_update:
            raise ValueError(f"CRL for {issuer_key} is not yet valid")
        if next_update is None:
            raise ValueError(f"CRL for {issuer_key} has no next_update")
        if now > next_update:
            raise ValueError(f"CRL for {issuer_key} has expired")
        try:
            number = crl.extensions.get_extension_for_class(
                x509.CRLNumber).value.crl_number
        except x509.ExtensionNotFound:
            number = None
        serials = {entry.serial_number for entry in crl}
        by_issuer[issuer_key] = serials
        numbers[issuer_key] = number
        next_updates.append(next_update)
        union |= serials
    return union, min(next_updates), numbers, by_issuer


OPERATOR_POST_PATHS = frozenset({
    "/replica/group",
    "/replica/group/from-assignment",
    "/replica/beacon",
    "/replica/referee",
    "/replica/referee/apply",
})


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

    def _audit(self, method: str, path: str, status: int, role: str | None) -> None:
        self.server._write_audit(method, path, status, role)

    def do_GET(self) -> None:  # noqa: N802
        role = self._authenticate_role()
        if role is None:
            self.close_connection = True
            self._send_json(403, {"error": "forbidden"})
            self._audit("GET", "", 403, None)
            return
        path = self._parse_path()
        if path is None:
            return
        if path == "/replica/status":
            status, payload = self.server.api.dispatch("GET", path, None)
            self._audit("GET", path, status, role)
            self._send_json(status, payload)
            return
        if not path.startswith("/replica/group/"):
            self._send_json(404, {"error": "unknown route"})
            self._audit("GET", path, 404, role)
            return
        length = self._parse_content_length(required=False)
        if length is None:
            return
        if length > 0:
            self.close_connection = True
            self._send_json(400, {"error": "GET does not accept a body"})
            return
        status, payload = self.server.api.dispatch("GET", path, None)
        self._audit("GET", path, status, role)
        self._send_json(status, payload)

    def do_POST(self) -> None:  # noqa: N802
        role = self._authenticate_role()
        if role is None:
            self.close_connection = True
            self._send_json(403, {"error": "forbidden"})
            self._audit("POST", "", 403, None)
            return
        path = self._parse_path()
        if path is None:
            return
        if path in OPERATOR_POST_PATHS:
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
        self._audit("POST", path, status, role)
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
        revoked_serials: set[int] | None = None,
        crl_path: str | os.PathLike[str] | None = None,
        client_ca: str | os.PathLike[str] | None = None,
        crl_next_update: datetime | None = None,
        crl_number: int | None = None,
        revoked_by_issuer: dict[str, set[int]] | None = None,
        crl_numbers: dict[str, int | None] | None = None,
        audit_log_path: str | os.PathLike[str] | None = None,
        max_concurrent: int | None = None,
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
        self.revoked_serials = set(revoked_serials or ())
        self.crl_path = str(crl_path) if crl_path is not None else None
        self.client_ca = str(client_ca) if client_ca is not None else None
        self.crl_next_update = crl_next_update
        self.crl_number = crl_number
        self.revoked_by_issuer = {
            str(issuer): set(serials)
            for issuer, serials in (revoked_by_issuer or {}).items()}
        self.crl_numbers = dict(crl_numbers or {})
        self.audit_log_path = (
            None if audit_log_path is None else str(audit_log_path))
        self._audit_lock = threading.Lock()
        self._crl_mtime = None
        self._crl_lock = threading.Lock()

        super().__init__(server_address, ReplicaRequestHandler)
        try:
            self.socket = self.ssl_context.wrap_socket(
                self.socket,
                server_side=True,
                do_handshake_on_connect=False,
            )
            # Bound the accept path before any connection is served.  The TLS
            # listener defers its handshake to the handler thread (see
            # finish_request), and an overloaded accept loop closes excess
            # connections without ever driving a handshake in place.
            limit_http_server(self, max_concurrent=max_concurrent)
        except BaseException:
            self.server_close()
            raise

    def _write_audit(self, method: str, path: str, status: int,
                     role: str | None) -> None:
        target = self.audit_log_path
        if target is None:
            return
        record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "method": method,
            "path": path,
            "status": int(status),
            "role": role,
        }
        line = json.dumps(record, sort_keys=True) + "\n"
        with self._audit_lock:
            with open(target, "a", encoding="utf-8") as handle:
                handle.write(line)

    def _refresh_crl(self) -> bool:
        """Reload on mtime change; fail closed on errors/expiry."""
        if self.crl_path is None or self.client_ca is None:
            return True
        try:
            mtime = os.stat(self.crl_path).st_mtime_ns
            with self._crl_lock:
                if mtime != self._crl_mtime:
                    serials, next_update, numbers, by_issuer = _load_revoked_serials(
                        self.crl_path, self.client_ca)
                    for issuer, number in numbers.items():
                        previous = self.crl_numbers.get(issuer)
                        if previous is not None and (
                                number is None or number < previous):
                            raise ValueError(
                                f"CRL number went backwards for {issuer}")
                    self.revoked_serials = serials
                    self.crl_next_update = next_update
                    self.crl_numbers = numbers
                    self.crl_number = max(
                        (n for n in numbers.values() if n is not None), default=None)
                    self.revoked_by_issuer = by_issuer
                    self._crl_mtime = mtime
                if self.crl_next_update is None or datetime.now(timezone.utc) > self.crl_next_update:
                    return False
            return True
        except (OSError, ValueError):
            return False

    def peer_allowed(self, request) -> bool:
        if not self._refresh_crl():
            return False
        der = request.getpeercert(binary_form=True) if isinstance(request, ssl.SSLSocket) else None
        if not der:
            return False
        try:
            cert = x509.load_der_x509_certificate(der)
        except ValueError:
            return False
        if self.revoked_by_issuer:
            issuer = cert.issuer.rfc4514_string()
            revoked = self.revoked_by_issuer.get(issuer)
            if revoked is None or cert.serial_number in revoked:
                self._write_audit("TLS", "", 403, None)
                return False
            return True
        if cert.serial_number in self.revoked_serials:
            self._write_audit("TLS", "", 403, None)
            return False
        return True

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
        if not self.peer_allowed(request):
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
    crl_path: str | os.PathLike[str] | None = None,
    require_crl: bool = False,
    operator_ou: str = DEFAULT_OPERATOR_OU,
    worker_ou: str = DEFAULT_WORKER_OU,
    audit_log_path: str | os.PathLike[str] | None = None,
    max_concurrent: int | None = None,
) -> ReplicaMTLSServer:
    """Create (but do not start) an mTLS-only HTTP server for ReplicaOperatorAPI."""
    if require_crl and crl_path is None:
        raise ValueError("crl_path is required when require_crl is True")
    revoked_serials, crl_next_update, crl_numbers, revoked_by_issuer = (
        _load_revoked_serials(crl_path, client_ca)
        if crl_path is not None else (set(), None, {}, {})
    )
    crl_number = max(
        (n for n in crl_numbers.values() if n is not None), default=None)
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
        revoked_serials=revoked_serials,
        crl_path=crl_path,
        client_ca=client_ca,
        crl_next_update=crl_next_update,
        crl_number=crl_number,
        revoked_by_issuer=revoked_by_issuer,
        crl_numbers=crl_numbers,
        audit_log_path=audit_log_path,
        max_concurrent=max_concurrent,
    )
