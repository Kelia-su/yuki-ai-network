"""Loopback text-work dispatch to a separate, locally signing worker process.

Trusted operators register assignments in-process. HTTP clients cannot create
tasks, select paths, declare audit success, or choose settlement budgets. Every
new result is replayed on CPU before NativeNode persists it. This is not P2P
training, heterogeneous-device auditing or a permissionless pool protocol.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import ipaddress
import json
import os
import shutil
import sys
from pathlib import Path
import tempfile
import threading
import time
import uuid
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer

from . import canonical, text_lm, text_work
from .fileio import atomic_replace
from .crypto.hybrid import HybridSignature
from .native_node import _assignment_key
from .native_rpc import NativeRequestHandler, make_server as make_native_server
from .node_store import validate_database_path
from .shares import Share, SignedShare

MAX_RESULT_BODY = 64 * 1024 * 1024
MAX_INPUT_BYTES = 64 * 1024 * 1024
# Result bodies are buffered before the single CPU replay lock. Bound how many
# may be held in memory at once; excess submitters get a retryable 429.
MAX_CONCURRENT_RESULTS = 2
READ_CONTEXT = b"YUKI/v1/text-dispatch-read"
MINING_CONTEXT = b"YUKI/v1/mining-job"
LAN_NETWORKS = tuple(ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))
# LAN mode puts the unsigned native RPC routes (/health, /network, /head,
# /block, /account, /transaction, /register, /transfer) behind this shared
# token.  The text routes keep their own per-request hybrid signatures.
LAN_TOKEN_HEADER = "X-Yuki-Lan-Token"
MIN_LAN_TOKEN_LENGTH = 32
LAN_WARNING = ("WARNING: LAN mode serves plaintext HTTP on {host}:{port}. Traffic and the "
               "shared LAN token are not encrypted; use only on a trusted private network.")


class DispatchError(ValueError):
    pass


class DispatchConflict(DispatchError):
    pass


class DispatchAuthError(DispatchError):
    """Signature/key/revocation failure: not an audit verdict on the work.

    Served as HTTP 403 so a miner does not permanently cache a rejection that
    a correct key version (for example after a rotation) would resolve.
    """


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked_digest(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise DispatchError("lowercase SHA256 required")
    return value


def read_message(path, assignment_digest, timestamp):
    return canonical.tagged(READ_CONTEXT, canonical.canonical_json({
        "path": path, "assignment_digest": assignment_digest, "timestamp": timestamp}))


def mining_message(path, account, timestamp):
    return canonical.tagged(MINING_CONTEXT, canonical.canonical_json({
        "path": path, "account": bytes(account).hex(), "timestamp": timestamp}))


def validate_endpoint(url, allow_lan=False):
    parsed = urlsplit(url)
    try:
        ip = ipaddress.ip_address(parsed.hostname or "")
        port = parsed.port
    except ValueError as exc:
        raise DispatchError("literal IPv4 endpoint required") from exc
    if (parsed.scheme != "http" or ip.version != 4 or parsed.username or parsed.password or
        parsed.path not in ("", "/") or parsed.query or parsed.fragment or
        (not ip.is_loopback and not (allow_lan and any(ip in n for n in LAN_NETWORKS)))):
        raise DispatchError("use loopback HTTP; explicit --allow-lan permits RFC1918 IPv4 only")
    if port is not None and not 1 <= port <= 65535:
        raise DispatchError("invalid endpoint port")
    return url.rstrip("/")


def check_lan_token(token):
    """Return a usable shared LAN token or raise: printable ASCII, no spaces."""
    if (not isinstance(token, str) or len(token) < MIN_LAN_TOKEN_LENGTH or
            any(not ("!" <= c <= "~") for c in token)):
        raise DispatchError(f"LAN token must be at least {MIN_LAN_TOKEN_LENGTH} printable "
                            "ASCII characters without whitespace")
    return token


def read_lan_token(path):
    """Read a token file (surrounding whitespace ignored); never echo the value."""
    try:
        text = Path(path).read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise DispatchError(f"cannot read LAN token file: {exc.__class__.__name__}") from exc
    return check_lan_token(text)


CLAIMABLE_TASK_SQL = (
    "SELECT d.* FROM text_dispatch_tasks d "
    "LEFT JOIN works w ON w.task_id = d.task_id "
    "LEFT JOIN sealed_windows s ON s.day = d.settlement_day AND s.window_id = d.window_id "
    "WHERE w.work_id IS NULL AND s.day IS NULL "
    "AND json_extract(d.descriptor, '$.account') = ? "
    "ORDER BY d.rowid LIMIT 1"
)


def claimable_task(conn, account: bytes):
    """Oldest unclaimed, unsealed task for one account.

    The account lives inside the canonical descriptor, so the filter is pushed
    into SQL with json_extract instead of loading every pending row and decoding
    it in Python.  The matching expression index makes this a lookup rather than
    a scan once a backlog exists.
    """
    return conn.execute(CLAIMABLE_TASK_SQL, (account.hex(),)).fetchone()


def assignment_from_dict(data):
    """Reject altered derived counts and ambiguous noncanonical descriptors."""
    if not isinstance(data, dict):
        raise DispatchError("assignment object required")
    config = text_lm.TrainingConfig.from_dict(data["config"])
    assignment = text_work.TextWorkAssignment(
        task_id=data["task_id"], account=bytes.fromhex(data["account"]), config=config,
        corpus_sha256=data["corpus_sha256"], baseline_file_sha256=data["baseline_file_sha256"],
        baseline_weights_digest=data["baseline_weights_digest"],
        start_step=data["start_step"], end_step=data["end_step"],
        device=data["device"], optimizer=data["optimizer"], code_version=data["code_version"])
    if canonical.canonical_json(assignment.to_dict()) != canonical.canonical_json(data):
        raise DispatchError("assignment descriptor differs from derived fields")
    return assignment


def atomic_blob(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        atomic_replace(temporary, path)
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass  # preserve the primary write/replace error


class TextCoordinator:
    def __init__(self, node, runtime_dir):
        self.node = node
        self.runtime = validate_database_path(Path(runtime_dir) / "location").parent.resolve()
        self.objects = self.runtime / "objects"
        self.objects.mkdir(parents=True, exist_ok=True)
        self._audit_lock = threading.Lock()
        self.result_slots = threading.BoundedSemaphore(MAX_CONCURRENT_RESULTS)
        with node.store.transaction() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS text_dispatch_tasks(
                assignment_digest TEXT PRIMARY KEY, coordinate TEXT UNIQUE NOT NULL,
                task_id TEXT UNIQUE NOT NULL, descriptor TEXT NOT NULL,
                public_key TEXT NOT NULL, baseline_sha TEXT NOT NULL, corpus_sha TEXT NOT NULL,
                settlement_day INTEGER NOT NULL, window_id TEXT NOT NULL)""")
            conn.execute("CREATE INDEX IF NOT EXISTS text_dispatch_tasks_account "
                         "ON text_dispatch_tasks(json_extract(descriptor, '$.account'))")
            node._check_or_set(conn, "text_dispatch_runtime", str(self.runtime))

    def register_task(self, assignment, *, baseline_path, corpus_path, settlement_day, window_id):
        """Trusted administrative action. Persist one beneficiary per coordinate."""
        baseline = Path(baseline_path).read_bytes()
        corpus = Path(corpus_path).read_bytes()
        if len(baseline) > MAX_INPUT_BYTES or len(corpus) > MAX_INPUT_BYTES:
            raise DispatchError("input exceeds local prototype size limit")
        if digest(baseline) != assignment.baseline_file_sha256 or digest(corpus) != assignment.corpus_sha256:
            raise DispatchError("fixed input digest mismatch")
        loaded = text_lm.load_checkpoint(baseline_path, expected_config=assignment.config,
                                         expected_corpus_sha256=assignment.corpus_sha256)
        if loaded.step != assignment.start_step or loaded.payload["weights_digest"] != assignment.baseline_weights_digest:
            raise DispatchError("baseline step or model commitment mismatch")
        if isinstance(settlement_day, bool) or not isinstance(settlement_day, int) or settlement_day < 0:
            raise DispatchError("nonnegative settlement day required")
        if not isinstance(window_id, str) or not window_id.strip() or len(window_id) > 128:
            raise DispatchError("window id required")
        descriptor = canonical.canonical_json(assignment.to_dict()).decode()
        with self.node.store.transaction() as conn:
            state, registry = self.node._load(conn)
            if settlement_day > int(state["current_day"]):
                raise DispatchError("cannot assign a future settlement day")
            if conn.execute("SELECT 1 FROM sealed_windows WHERE day=? AND window_id=?",
                            (settlement_day, window_id)).fetchone():
                raise DispatchConflict("settlement window is sealed")
            public = registry.account(assignment.account).public_key.to_bytes().hex()
            row = conn.execute("SELECT * FROM text_dispatch_tasks WHERE coordinate=? OR task_id=?",
                               (assignment.coordinate_digest, assignment.task_id)).fetchone()
            if row:
                if (row["descriptor"] != descriptor or row["settlement_day"] != settlement_day or
                        row["window_id"] != window_id):
                    raise DispatchConflict("work coordinate is already assigned")
                return self._task_dict(row)
            for previous in conn.execute("SELECT descriptor FROM text_dispatch_tasks").fetchall():
                old = assignment_from_dict(json.loads(previous["descriptor"]))
                if (old.baseline_file_sha256 == assignment.baseline_file_sha256 and
                    old.corpus_sha256 == assignment.corpus_sha256 and old.config.digest() == assignment.config.digest() and
                    max(old.start_step, assignment.start_step) < min(old.end_step, assignment.end_step)):
                    raise DispatchConflict("overlapping step range is already assigned from this baseline")
            native_key = self._native_key(assignment)
            if conn.execute("SELECT 1 FROM tasks WHERE task_id=? OR assignment_key=?",
                            (assignment.task_id, native_key)).fetchone():
                raise DispatchConflict("native ledger already contains this task or coordinate")
            for data, sha in ((baseline, assignment.baseline_file_sha256), (corpus, assignment.corpus_sha256)):
                self._put_object(self.objects, sha, data)
            conn.execute("INSERT INTO text_dispatch_tasks VALUES(?,?,?,?,?,?,?,?,?)", (
                assignment.digest, assignment.coordinate_digest, assignment.task_id, descriptor,
                public, assignment.baseline_file_sha256, assignment.corpus_sha256,
                settlement_day, window_id))
            row = conn.execute("SELECT * FROM text_dispatch_tasks WHERE assignment_digest=?", (assignment.digest,)).fetchone()
            return self._task_dict(row)

    @staticmethod
    def _native_key(assignment):
        return _assignment_key(kind="training", round_no=0, shard=0,
            step_start=assignment.start_step, step_end=assignment.end_step - 1,
            base_digest=bytes.fromhex(assignment.coordinate_digest))

    @staticmethod
    def _put_object(folder, sha, data):
        path = folder / sha
        if path.exists():
            if digest(path.read_bytes()) != sha:
                raise DispatchError("existing content object is corrupt; operator repair required")
            return  # immutable: never replace an object that another thread may read
        atomic_blob(path, data)

    @staticmethod
    def _task_dict(row):
        return {"assignment": json.loads(row["descriptor"]), "assignment_digest": row["assignment_digest"],
                "baseline_sha256": row["baseline_sha"], "corpus_sha256": row["corpus_sha"],
                "settlement_day": row["settlement_day"], "window_id": row["window_id"],
                "mode": "loopback-audit-all-cpu"}

    def task(self, assignment_digest):
        checked_digest(assignment_digest)
        with self.node.store.read() as conn:
            row = conn.execute("SELECT * FROM text_dispatch_tasks WHERE assignment_digest=?", (assignment_digest,)).fetchone()
            if row is None:
                raise LookupError("unknown fixed assignment")
            return self._task_dict(row)

    def input_blob(self, sha):
        checked_digest(sha)
        with self.node.store.read() as conn:
            row = conn.execute("SELECT 1 FROM text_dispatch_tasks WHERE baseline_sha=? OR corpus_sha=?", (sha, sha)).fetchone()
            if row is None:
                raise LookupError("unknown input object")
        data = (self.objects / sha).read_bytes()
        if digest(data) != sha:
            raise DispatchError("stored input failed integrity check")
        return data

    def authorize_read(self, path, headers):
        key = checked_digest(headers.get("X-Yuki-Assignment"))
        stamp = int(headers.get("X-Yuki-Time", "0"))
        if abs(int(time.time()) - stamp) > 120:
            raise DispatchError("expired read authorization")
        with self.node.store.read() as conn:
            row = conn.execute("SELECT * FROM text_dispatch_tasks WHERE assignment_digest=?", (key,)).fetchone()
            if row is None:
                raise DispatchError("unknown read authorization")
            allowed = {"/text-task/" + key, "/text-input/" + row["baseline_sha"], "/text-input/" + row["corpus_sha"]}
            if path not in allowed:
                raise DispatchError("input is not assigned to this worker")
            _, registry = self.node._load(conn)
            account = registry.account(bytes.fromhex(json.loads(row["descriptor"])["account"]))
            if account.revoked:
                raise DispatchError("worker account is revoked")
            public = account.public_key
        from .crypto.hybrid import verify
        verify(public, read_message(path, key, stamp),
               HybridSignature.from_bytes(bytes.fromhex(headers.get("X-Yuki-Signature", ""))), ctx=READ_CONTEXT)

    def mining_job(self, headers):
        try:
            account = bytes.fromhex(headers.get("X-Yuki-Account", ""))
            stamp = int(headers.get("X-Yuki-Time", "0"))
        except (ValueError, TypeError) as exc:
            raise DispatchError("invalid mining authorization") from exc
        if len(account) != 32 or abs(int(time.time()) - stamp) > 120:
            raise DispatchError("invalid or expired mining authorization")
        from .crypto.hybrid import verify
        with self.node.store.read() as conn:
            _, registry = self.node._load(conn)
            current = registry.account(account)
            if current.revoked:
                raise DispatchError("worker account is revoked")
            verify(current.public_key, mining_message("/mining/job", account, stamp),
                HybridSignature.from_bytes(bytes.fromhex(headers.get("X-Yuki-Signature", ""))), ctx=MINING_CONTEXT)
            row = claimable_task(conn, account)
            if row is not None:
                assignment = assignment_from_dict(json.loads(row["descriptor"]))
                return {"job": {"assignment_digest": row["assignment_digest"],
                                "work_units": assignment.work_units, "task_id": assignment.task_id}}
        return {"job": None}

    def submit(self, payload):
        if not isinstance(payload, dict) or set(payload) != {"assignment_digest", "evidence", "checkpoint", "signature"}:
            raise DispatchError("result fields must be assignment_digest, evidence, checkpoint, signature")
        key = checked_digest(payload["assignment_digest"])
        with self._audit_lock:  # bounded single CPU replay at a time
            with self.node.store.read() as conn:
                row = conn.execute("SELECT * FROM text_dispatch_tasks WHERE assignment_digest=?", (key,)).fetchone()
                if row is None:
                    raise LookupError("unknown fixed assignment")
                row = dict(row)
            assignment = assignment_from_dict(json.loads(row["descriptor"]))
            with self.node.store.read() as conn:
                _, registry = self.node._load(conn)
                account = registry.account(assignment.account)
                if account.revoked:
                    raise DispatchAuthError("worker account is revoked")
                public = account.public_key
            try:
                evidence = base64.b64decode(payload["evidence"], validate=True)
                checkpoint = base64.b64decode(payload["checkpoint"], validate=True)
            except (ValueError, TypeError) as exc:
                raise DispatchError("invalid base64 result bytes") from exc
            if not evidence or not checkpoint or len(evidence) + len(checkpoint) > MAX_RESULT_BODY:
                raise DispatchError("invalid result size")
            header, _ = text_work.parse_evidence(evidence)
            checkpoint_sha = digest(checkpoint)
            if header["result_checkpoint_sha256"] != checkpoint_sha:
                raise DispatchError("checkpoint does not match signed evidence")
            share = Share(account=assignment.account, task_id=assignment.task_id,
                spec_digest=assignment.digest, work_unit_id=assignment.work_unit_id,
                tokens=assignment.work_units, evidence_digest=bytes.fromhex(digest(evidence)), device=assignment.device)
            signed = SignedShare(share, HybridSignature.from_bytes(bytes.fromhex(payload["signature"])))
            try:
                signed.verify(public)
            except ValueError as exc:
                raise DispatchAuthError("result signature does not match the registered worker key") from exc
            # A response can be lost after NativeNode commits. Derive the same
            # receipt from that durable work row, even after a window is sealed.
            with self.node.store.read() as conn:
                existing = conn.execute("SELECT * FROM works WHERE task_id=?", (assignment.task_id,)).fetchone()
                if existing:
                    if (bytes(existing["account"]) != assignment.account or
                        existing["work_id"] != "wu-" + self._native_key(assignment) or
                        existing["result_digest"] != digest(evidence) or
                        existing["settlement_day"] != row["settlement_day"] or
                        existing["window_id"] != row["window_id"]):
                        raise DispatchConflict("a different result already occupies this work coordinate")
                    self._put_object(self.runtime / "accepted", checkpoint_sha, checkpoint)
                    self._put_object(self.runtime / "accepted", digest(evidence), evidence)
                    return self._receipt(existing, key, checkpoint_sha)
                _, registry = self.node._load(conn)
                if registry.account(assignment.account).public_key.to_bytes() != public.to_bytes():
                    raise DispatchAuthError("assignment key is no longer the registered account key")
                if conn.execute("SELECT 1 FROM sealed_windows WHERE day=? AND window_id=?",
                                (row["settlement_day"], row["window_id"])).fetchone():
                    raise DispatchConflict("settlement window is sealed")
            run = self.runtime / "submissions" / uuid.uuid4().hex
            run.mkdir(parents=True)
            try:
                checkpoint_path = run / "worker.pt"
                atomic_blob(checkpoint_path, checkpoint)
                atomic_blob(run / "evidence.bin", evidence)
                # Cached inputs are rehashed after any filesystem changes.
                self.input_blob(row["baseline_sha"])
                self.input_blob(row["corpus_sha"])
                result = self.node.submit_text_work_result(assignment,
                    baseline_path=self.objects / row["baseline_sha"], corpus_path=self.objects / row["corpus_sha"],
                    evidence_bytes=evidence, signed_share=signed, public_key=public,
                    auditor_dir=run / "auditor", settlement_day=row["settlement_day"], window_id=row["window_id"],
                    result_checkpoint_path=checkpoint_path)
                archive = self.runtime / "accepted"
                self._put_object(archive, checkpoint_sha, checkpoint)
                self._put_object(archive, digest(evidence), evidence)
                return self._receipt(result["work"], key, checkpoint_sha)
            finally:
                target = run.resolve()
                if target.parent != (self.runtime / "submissions").resolve() or len(target.name) != 32:
                    raise DispatchError("unexpected cleanup path")
                shutil.rmtree(target)

    @staticmethod
    def _receipt(work, assignment_digest, checkpoint_sha):
        return {"status": "audited_pass", "work_id": work["work_id"], "weight": str(work["weight"]),
                "assignment_digest": assignment_digest, "evidence_digest": work["result_digest"],
                "checkpoint_sha256": checkpoint_sha, "settlement_day": int(work["settlement_day"]),
                "window_id": work["window_id"]}


class TextDispatchHandler(NativeRequestHandler):
    def _lan_token_ok(self):
        """Fail closed on native routes when the server carries a LAN token."""
        expected = getattr(self.server, "lan_token", None)
        if expected is None:
            return True
        supplied = self.headers.get(LAN_TOKEN_HEADER, "")
        if hmac.compare_digest(supplied.encode("utf-8", "replace"), expected.encode("ascii")):
            return True
        # Reject before reading any request body.
        self.close_connection = True
        self.reply({"error": "missing or invalid LAN token"}, 401)
        return False

    def do_GET(self):
        if self.path == "/mining/job":
            try:
                return self.reply(self.server.coordinator.mining_job(self.headers))
            except (ValueError, LookupError, TypeError) as exc:
                return self.reply({"error": str(exc)}, 400)
        parts = urlsplit(self.path).path.strip("/").split("/")
        if len(parts) != 2 or parts[0] not in ("text-task", "text-input"):
            if self._lan_token_ok():
                super().do_GET()
            return
        try:
            coordinator = self.server.coordinator
            coordinator.authorize_read(urlsplit(self.path).path, self.headers)
            if parts[0] == "text-task":
                return self.reply(coordinator.task(parts[1]))
            data = coordinator.input_blob(parts[1])
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (LookupError, FileNotFoundError):
            self.reply({"error": "not found"}, 404)
        except ValueError as exc:
            self.reply({"error": str(exc)}, 400)

    def do_POST(self):
        if self.path != "/text-result":
            if self._lan_token_ok():
                super().do_POST()
            return
        slots = self.server.coordinator.result_slots
        if not slots.acquire(blocking=False):
            # Refuse before reading the body; the client may retry later.
            self.close_connection = True
            self.send_response(429)
            self.send_header("Retry-After", "5")
            data = json.dumps({"error": "too many concurrent result submissions"}).encode()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        try:
            self._handle_result()
        finally:
            slots.release()

    def _handle_result(self):
        try:
            if self.headers.get("Transfer-Encoding"):
                raise DispatchError("transfer encoding not supported")
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_RESULT_BODY:
                return self.reply({"error": "invalid result size"}, 413)
            self.connection.settimeout(60)
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise DispatchError("incomplete request body")
            self.reply(self.server.coordinator.submit(json.loads(raw)))
        except DispatchAuthError as exc:
            self.reply({"error": str(exc)}, 403)
        except DispatchConflict as exc:
            self.reply({"error": str(exc)}, 409)
        except LookupError as exc:
            self.reply({"error": str(exc)}, 404)
        except (ValueError, KeyError, TypeError) as exc:
            self.reply({"error": str(exc)}, 400)


def make_server(coordinator, host="127.0.0.1", port=0, *, allow_lan=False, lan_token=None):
    """Loopback by default.  ``allow_lan`` permits one RFC1918 IPv4 bind (never
    0.0.0.0) and then requires ``lan_token``; startup is refused without it."""
    validate_endpoint("http://" + host + ":" + str(port or 1), allow_lan=allow_lan)
    if allow_lan:
        token = check_lan_token(lan_token)
        server = ThreadingHTTPServer((host, port), TextDispatchHandler)
        server.daemon_threads = True
        server.node = coordinator.node
        server.lan_token = token
        print(LAN_WARNING.format(host=host, port=server.server_port), file=sys.stderr, flush=True)
    else:
        if lan_token is not None:
            raise DispatchError("a LAN token is only accepted together with allow_lan")
        server = make_native_server(coordinator.node, host, port)
        server.lan_token = None
    server.RequestHandlerClass = TextDispatchHandler
    server.coordinator = coordinator
    return server


def _remove_stale_training_dirs(output):
    """Delete ``training-<uuid>`` scratch dirs: crash leftovers or completed runs.

    Called before a fresh segment, after ``result-request.json`` is durably
    saved, and when resending a saved result. Never touches the request,
    receipt, baseline or corpus files. Only direct, non-symlink children with the exact generated
    name are removed; callers must not share one output dir between workers.
    """
    root = output.resolve()
    for child in output.iterdir():
        name = child.name
        suffix = name[len("training-"):]
        if (not name.startswith("training-") or len(suffix) != 32 or
                any(c not in "0123456789abcdef" for c in suffix)):
            continue
        if child.is_symlink() or not child.is_dir() or child.resolve().parent != root:
            continue
        shutil.rmtree(child)


def worker_once(url, assignment_digest, wallet, output_dir, *, timeout=300, key_version=1, allow_lan=False):
    url = validate_endpoint(url, allow_lan=allow_lan)
    checked_digest(assignment_digest)
    if isinstance(key_version, bool) or not isinstance(key_version, int) or key_version < 1:
        raise DispatchError("positive worker key version required")
    output = validate_database_path(Path(output_dir) / "location").parent
    output.mkdir(parents=True, exist_ok=True)
    base = url.rstrip("/")

    def call(path, payload=None):
        headers = {"Content-Type": "application/json"}
        if payload is None:
            stamp = int(time.time())
            signature = wallet.key_pair(key_version).sign(read_message(path, assignment_digest, stamp), ctx=READ_CONTEXT)
            headers.update({"X-Yuki-Assignment": assignment_digest, "X-Yuki-Time": str(stamp),
                            "X-Yuki-Signature": signature.to_bytes().hex()})
        request = Request(base + path, data=None if payload is None else json.dumps(payload).encode(),
                          headers=headers)
        with urlopen(request, timeout=timeout) as response:
            data = response.read(MAX_RESULT_BODY + 1)
        if len(data) > MAX_RESULT_BODY:
            raise DispatchError("response exceeds limit")
        return data

    descriptor = json.loads(call("/text-task/" + assignment_digest))
    assignment = assignment_from_dict(descriptor["assignment"])
    if assignment.digest != assignment_digest or wallet.address() != assignment.account:
        raise DispatchError("worker wallet or task digest does not match fixed assignment")
    baseline, corpus = output / "baseline.pt", output / "corpus.txt"
    for sha, path in ((assignment.baseline_file_sha256, baseline), (assignment.corpus_sha256, corpus)):
        data = call("/text-input/" + sha)
        if digest(data) != sha:
            raise DispatchError("downloaded input digest mismatch")
        atomic_blob(path, data)
    result_path = output / "result-request.json"
    if result_path.exists():
        # Retry the exact saved signed result after HTTP failure/restart.
        payload = json.loads(result_path.read_text("utf-8"))
        if payload["assignment_digest"] != assignment_digest:
            raise DispatchConflict("output directory already contains a different assigned result")
        _remove_stale_training_dirs(output)  # crash after save, before cleanup
    else:
        _remove_stale_training_dirs(output)
        result = text_work.run_worker_segment(assignment, baseline_path=baseline,
                                             corpus_path=corpus, work_dir=output / ("training-" + uuid.uuid4().hex))
        signed = text_work.build_signed_share(assignment, evidence_digest=result.evidence_digest, key_pair=wallet.key_pair(key_version))
        payload = {"assignment_digest": assignment_digest,
                   "evidence": base64.b64encode(Path(result.evidence_path).read_bytes()).decode(),
                   "checkpoint": base64.b64encode(Path(result.checkpoint_path).read_bytes()).decode(),
                   "signature": signed.signature.to_bytes().hex()}
        atomic_blob(result_path, json.dumps(payload, sort_keys=True).encode())
        # Evidence and checkpoint bytes are now durable inside the signed
        # request; the multi-MB training directory is no longer needed.
        _remove_stale_training_dirs(output)
    # A key rotation can occur between attempts. Reauthorize the same result
    # bytes with the requested current derivation version; no retraining.
    signature = text_work.build_signed_share(assignment, evidence_digest=digest(base64.b64decode(payload["evidence"], validate=True)),
                                             key_pair=wallet.key_pair(key_version)).signature
    payload["signature"] = signature.to_bytes().hex()
    atomic_blob(result_path, json.dumps(payload, sort_keys=True).encode())
    receipt = json.loads(call("/text-result", payload))
    if receipt.get("assignment_digest") != assignment_digest or receipt.get("status") != "audited_pass":
        raise DispatchError("unexpected coordinator receipt")
    atomic_blob(output / "receipt.json", json.dumps(receipt, sort_keys=True).encode())
    return receipt


def main(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "make-task":
        return task_command(argv[1:])
    if argv and argv[0] in ("init-wallet", "register-wallet"):
        return wallet_command(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--assignment", required=True)
    parser.add_argument("--wallet", type=Path, required=True, help="encrypted worker wallet backup")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--password-env", help="name of environment variable, never the password itself")
    parser.add_argument("--key-version", type=int, default=1)
    parser.add_argument("--allow-lan", action="store_true")
    args = parser.parse_args(argv)
    from getpass import getpass
    from .crypto.backup import decrypt_backup, inspect_backup
    from .crypto.wallet import Wallet
    try:
        password = os.environ.get(args.password_env) if args.password_env else getpass("Worker wallet password: ")
        if not password:
            raise DispatchError("worker wallet password is required")
        blob = args.wallet.read_bytes()
        seed = decrypt_backup(blob, password)
        metadata = inspect_backup(blob)  # authenticated by the successful decrypt
        wallet = Wallet(seed, account=metadata["account"], network=metadata["network"])
        print(json.dumps(worker_once(args.url, args.assignment, wallet, args.out, key_version=args.key_version, allow_lan=args.allow_lan), sort_keys=True))
        return 0
    except (ValueError, OSError, KeyError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 1


def wallet_command(argv):
    """Create an encrypted worker identity or register it over native RPC."""
    from getpass import getpass
    from . import SIGNATURE_SUITE
    from .accounts import registration_message
    from .crypto.backup import decrypt_backup, encrypt_backup, inspect_backup
    from .crypto.wallet import Wallet
    parser = argparse.ArgumentParser(description="Local encrypted text-worker identity")
    parser.add_argument("action", choices=("init-wallet", "register-wallet"))
    parser.add_argument("--wallet", type=Path, required=True)
    parser.add_argument("--password-env")
    parser.add_argument("--account", default="text-worker")
    parser.add_argument("--network", choices=("yuki-testnet", "yuki-devnet"), default="yuki-testnet")
    parser.add_argument("--url")
    parser.add_argument("--allow-lan", action="store_true")
    parser.add_argument("--lan-token-file", type=Path,
                        help="shared token file for a coordinator started in LAN mode")
    args = parser.parse_args(argv)
    try:
        path = validate_database_path(args.wallet)
        password = os.environ.get(args.password_env) if args.password_env else getpass("Worker wallet password: ")
        if not password:
            raise DispatchError("worker wallet password is required")
        if args.action == "init-wallet":
            if path.exists():
                raise DispatchConflict("worker wallet already exists; refusing overwrite")
            if not args.password_env and password != getpass("Repeat password: "):
                raise DispatchError("passwords do not match")
            wallet = Wallet.generate(account=args.account, network=args.network)
            blob = encrypt_backup(wallet.export_master_seed(), password, network=wallet.network, account=wallet.account)
            path.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive creation protects an existing wallet during concurrent init.
            with path.open("xb") as file:
                file.write(blob)
                file.flush()
                os.fsync(file.fileno())
        else:
            blob = path.read_bytes()
            seed = decrypt_backup(blob, password)
            metadata = inspect_backup(blob)
            wallet = Wallet(seed, account=metadata["account"], network=metadata["network"])
            base = validate_endpoint(args.url or "", allow_lan=args.allow_lan)
            auth = {LAN_TOKEN_HEADER: read_lan_token(args.lan_token_file)} if args.lan_token_file else {}
            with urlopen(Request(base + "/network", headers=auth), timeout=10) as response:
                network = json.load(response)
            if network.get("network") != wallet.network or network.get("production") is not False:
                raise DispatchError("wallet and testnode network mismatch")
            key = wallet.key_pair()
            proof = key.sign(registration_message(key.public_key, network=wallet.network,
                suite=SIGNATURE_SUITE, activation_height=network["height"]), ctx=canonical.MLDSA_CTX_POP)
            request = Request(base + "/register", data=json.dumps({"public_key": key.public_key.to_bytes().hex(),
                "proof": proof.to_bytes().hex()}).encode(), headers={"Content-Type": "application/json", **auth})
            with urlopen(request, timeout=10) as response:
                result = json.load(response)
            if result.get("address") != wallet.address().hex():
                raise DispatchError("unexpected registration address")
        print(json.dumps({"address": wallet.address().hex(), "public_key": wallet.public_key().to_bytes().hex(),
                          "network": wallet.network, "account": wallet.account, "wallet": str(path)}))
        return 0
    except (ValueError, OSError, KeyError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 1


def task_command(argv):
    """Build a fixed descriptor from trusted model/data without editing JSON."""
    parser = argparse.ArgumentParser(description="Prepare one fixed CPU text segment")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--account", required=True, help="registered worker address (hex)")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.steps < 1:
            raise DispatchError("steps must be positive")
        path = validate_database_path(args.out)
        if path.exists():
            raise DispatchConflict("task descriptor already exists; refusing overwrite")
        corpus = text_lm.load_corpus(args.corpus)
        baseline = text_lm.load_checkpoint(args.baseline, expected_corpus_sha256=corpus.sha256)
        assignment = text_work.TextWorkAssignment(task_id=args.task_id, account=bytes.fromhex(args.account),
            config=baseline.config, corpus_sha256=corpus.sha256,
            baseline_file_sha256=text_lm.checkpoint_sha256(args.baseline),
            baseline_weights_digest=baseline.payload["weights_digest"],
            start_step=baseline.step, end_step=baseline.step + args.steps)
        atomic_blob(path, canonical.canonical_json(assignment.to_dict()))
        print(json.dumps({"assignment_digest": assignment.digest, "work_units": assignment.work_units, "descriptor": str(path)}))
        return 0
    except (ValueError, OSError, KeyError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
