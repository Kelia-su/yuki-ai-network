"""Thin HTTP entry point for :class:`yuki.pool.PoolService`.

The handler does transport only: decode JSON, build the signed share, call the
pool and return the pool's record.  It never fetches an artefact, runs an audit
or writes a settlement event itself; those steps live in ``pool.py`` so any
client that can POST here gets the same behaviour.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from .crypto import HybridSignature
from .http_limits import limit_http_server
from .pool import (
    DuplicateWork,
    PoolError,
    PoolService,
    UnknownAccount,
    UnknownTask,
)
from .shares import SHARE_VERSION, Share, ShareError, SignedShare
from . import units

MAX_BODY = 256 * 1024


def _share_from_payload(data: dict) -> tuple[SignedShare, str]:
    share = Share(
        account=bytes.fromhex(data["account"]),
        work_unit_id=str(data["work_unit_id"]),
        tokens=int(data["tokens"]),
        evidence_digest=bytes.fromhex(data["evidence_digest"]),
        device=str(data.get("device", "")),
        task_id=str(data["task_id"]),
        spec_digest=str(data["spec_digest"]),
    )
    if share.version != SHARE_VERSION:
        raise ShareError("share must carry task_id and spec_digest")
    signature = HybridSignature.from_bytes(bytes.fromhex(data["signature"]))
    return SignedShare(share=share, signature=signature), str(data["artefact_id"])


class PoolRequestHandler(BaseHTTPRequestHandler):
    server_version = "YukiPool/0.1"

    @property
    def service(self) -> PoolService:
        return self.server.service  # type: ignore[attr-defined]

    def _json(self, payload: dict, code: int = 200) -> None:
        body = json.dumps(payload, sort_keys=True).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, code: int, message: str) -> None:
        self._json({"accepted": False, "error": message}, code)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self._json({"ok": True})
            return
        if not parsed.path.startswith("/task/"):
            self._error(404, "not found")
            return
        task_id = unquote(parsed.path[len("/task/") :])
        account_hex = parse_qs(parsed.query).get("account", [""])[0]
        try:
            if not account_hex:
                raise PoolError("account query parameter is required")
            account = bytes.fromhex(account_hex)
            assignment = self.service.assignment(task_id, account)
            task = self.service.task(task_id)
            self._json(
                {
                    "task_id": task.spec.task_id,
                    "spec": task.spec.to_dict(),
                    "spec_digest": task.spec.digest,
                    "weight": units.format_amount(assignment.weight),
                    "assignment": assignment.to_dict(),
                }
            )
        except UnknownTask as exc:
            self._error(404, str(exc))
        except UnknownAccount as exc:
            self._error(403, str(exc))
        except (PoolError, ValueError) as exc:
            self._error(400, str(exc))

    def setup(self) -> None:
        super().setup()
        # A slow or stalled client must not pin a worker forever.
        self.connection.settimeout(10)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/share":
            self._error(404, "not found")
            return
        raw_length = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_length)
        except (TypeError, ValueError):
            self._error(400, "invalid Content-Length")
            return
        if length <= 0:
            self._error(400, "invalid Content-Length")
            return
        if length > MAX_BODY:
            self._error(413, "request body too large")
            return
        try:
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise PoolError("request body must be a JSON object")
            signed, artefact_id = _share_from_payload(data)
        except (KeyError, TypeError, ValueError, PoolError) as exc:
            self._error(400, f"malformed share payload: {exc}")
            return
        except TimeoutError:
            self._error(408, "request body read timed out")
            return

        try:
            work = self.service.submit(signed, artefact_id=artefact_id)
        except UnknownAccount as exc:
            self._error(403, str(exc))
        except UnknownTask as exc:
            self._error(404, str(exc))
        except DuplicateWork as exc:
            self._error(409, str(exc))
        except (ShareError, PoolError, ValueError) as exc:
            self._error(400, str(exc))
        else:
            self._json({"accepted": True, **work.to_dict()})

    def log_message(self, *args) -> None:
        pass


class PoolHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], service: PoolService, *,
                 max_concurrent: int | None = None) -> None:
        super().__init__(address, PoolRequestHandler)
        self.service = service
        # Same bounded accept path as the node RPC: excess connections get a
        # retryable 503 instead of an unbounded handler thread.
        limit_http_server(self, max_concurrent=max_concurrent)


def make_server(
    service: PoolService,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    max_concurrent: int | None = None,
) -> PoolHTTPServer:
    """Create (but do not start) a server; ``port=0`` asks the OS for one."""
    return PoolHTTPServer((host, port), service, max_concurrent=max_concurrent)
