"""Loopback text-work dispatch to a separate, locally signing worker process.

Trusted operators register assignments in-process. HTTP clients cannot create
tasks, select paths, declare audit success, or choose settlement budgets. Every
new result is replayed on CPU before NativeNode persists it. This is not P2P
training, heterogeneous-device auditing or a permissionless pool protocol.
"""
from __future__ import annotations

import argparse
import base64
from collections import OrderedDict
import hashlib
from decimal import Decimal
import hmac
import json
import math
import os
import shutil
import sqlite3
import ssl
import sys
from pathlib import Path
import tempfile
import threading
import secrets
import time
import uuid
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer

from . import canonical, text_lm, text_work, units
from .fileio import atomic_replace
from .crypto.hybrid import HybridPublicKey, HybridSignature
from .native_node import _assignment_key
from .native_rpc import (
    NativeRequestHandler,
    TLS_HANDSHAKE_TIMEOUT,
    limit_http_server,
    make_server as make_native_server,
)
from .node_store import validate_database_path
from .shares import Share, SignedShare
from .text_protocol import (
    CHALLENGE_CONTEXT, CHALLENGE_WINDOW_BLOCKS, COMMIT_CONTEXT, DispatchError,
    MINING_CONTEXT, PROMOTE_CONTEXT, READ_CONTEXT, RESULT_CONTEXT,
    AUDIT_VERDICT_CONTEXT, AUDIT_READ_CONTEXT,
    check_lan_token, checked_digest,
    challenge_message, commitment_message, digest, mining_message,
    promote_message, read_lan_token, read_message, result_message,
    audit_verdict_message, audit_read_message,
    validate_endpoint, would_sample,
)

MAX_RESULT_BODY = 64 * 1024 * 1024
MAX_INPUT_BYTES = 64 * 1024 * 1024
# Result bodies are buffered before the single CPU replay lock. Bound how many
# may be held in memory at once; excess submitters get a retryable 429.
MAX_CONCURRENT_RESULTS = 2
# Whole-body read budget for one /text-result upload. 64 MB at 20 Mbit/s is
# about 27 s; a sender that drips slower than this loses its slot.
RESULT_READ_DEADLINE = 180.0
# Signed request timestamps must be within this many seconds of server time.
MAX_CLOCK_SKEW = 120

# Intensity gears: how many training steps to assign per task.
# Miners declare their preferred gear via X-Yuki-Intensity header on job polls.
# 1=eco, 2=normal (default), 3=heavy, 4=max.
INTENSITY_STEPS: dict[int, int] = {1: 16, 2: 32, 3: 64, 4: 128}
INTENSITY_LABELS: dict[int, str] = {1: "eco", 2: "normal", 3: "heavy", 4: "max"}
DEFAULT_INTENSITY = 2
# Header-only pre-authorization of a result upload, checked before any body
# byte is read.  It binds the declared Content-Length, so a captured header
# cannot be replayed with a larger body.
BODY_SHA256_HEADER = "X-Yuki-Body-Sha256"
# Token buckets (requests per second, burst).  A miner needs well under 1 req/s
# in steady state (job poll, task, two inputs, one result per segment); the
# account limit is ~100x that so a restart burst or several miners sharing one
# wallet never trip it.  One IP may host several miner processes, so the IP
# limit is twice the account limit.  The 2026-12-07 LAN attack load (32
# threads, ~53 req/s from one host) stays under the IP limit; /register writes
# a permanent row, so it gets its own much tighter per-IP bucket.
IP_RATE, IP_BURST = 60.0, 60
ACCOUNT_RATE, ACCOUNT_BURST = 30.0, 30
REGISTER_RATE, REGISTER_BURST = 0.2, 5
# Hard cap for every request-keyed map (rate-limit buckets and the result
# signature cache).  Insertion evicts the least recently used entry once the cap
# is reached; eviction only by "has refilled" let a flood of fresh keys grow the
# map without bound.
MAX_TRACKED_BUCKETS = 4096


def _trusted_proxies_from_env():
    """Parse YUKI_TRUSTED_PROXY (comma-separated IP literals) at startup.

    When the dispatch server sits behind a reverse proxy (Caddy, nginx), the
    direct TCP peer of every request is the proxy itself.  Listing the proxy
    address(es) here tells the handler that ``X-Real-IP`` may be trusted on
    connections from those addresses only, so per-IP rate limiting keys on the
    real client address instead of collapsing every client into one bucket.
    """
    raw = os.environ.get("YUKI_TRUSTED_PROXY", "").strip()
    if not raw:
        return None
    entries = frozenset(
        part.strip() for part in raw.replace(";", ",").split(",") if part.strip())
    if not entries:
        return None
    import ipaddress
    for entry in entries:
        try:
            ipaddress.ip_address(entry)
        except ValueError as exc:
            raise DispatchError(
                f"YUKI_TRUSTED_PROXY entries must be IP literals: {entry!r}") from exc
    return entries


def _real_client_ip(headers, direct_peer: str, trusted_proxies) -> str:
    """Return the client IP to use for rate limiting.

    On connections from a trusted proxy, ``X-Real-IP`` (set by the proxy to
    the socket address it saw) or the **rightmost non-trusted** entry of
    ``X-Forwarded-For`` identifies the actual client.  Proxies append the
    address they saw to the right of the forwarded chain, so a client cannot
    influence that entry by pre-injecting its own ``X-Forwarded-For`` value:
    its injection lands to the left and is ignored.  Anything else — untrusted
    peers, spoofed headers from outside the proxy, missing or malformed
    headers — falls back to the socket address, so a client can
    never pick its own rate-limit key.
    """
    if trusted_proxies and direct_peer in trusted_proxies:
        import ipaddress as _ipa

        # Preferred header: the proxy writes the socket address it saw.  Only
        # the first comma-separated entry is meaningful, and it must parse as
        # a literal IP before it is trusted as a rate-limit key.
        real_ip = headers.get("X-Real-IP", "").strip().split(",")[0].strip()
        if real_ip:
            try:
                _ipa.ip_address(real_ip)
                return real_ip[:64]
            except ValueError:
                pass  # malformed: fall through to X-Forwarded-For / peer
        # Fallback: walk the forwarded chain from the right, skipping trusted
        # proxy addresses, and accept the first valid non-trusted literal.
        # Leftmost entries are client-controlled and must never be used.
        xff = headers.get("X-Forwarded-For", "")
        if xff:
            for entry in reversed(xff.split(",")):
                entry = entry.strip()
                if not entry:
                    continue
                try:
                    _ipa.ip_address(entry)
                except ValueError:
                    continue
                if entry not in trusted_proxies:
                    return entry[:64]
    return direct_peer
# /promote-pending replays every pending work, which is operator maintenance,
# not a worker action.  Only the registered accounts named here may trigger it.
# The value is a comma or whitespace separated list of 32-byte hex account
# addresses; empty or unset disables the route (403).  A malformed value aborts
# coordinator startup instead of silently enabling a broader surface.
PROMOTE_ACCOUNTS_ENV = "YUKI_PROMOTE_ACCOUNTS"
# LAN mode puts the unsigned native RPC routes (/health, /network, /head,
# /block, /account, /transaction, /register, /transfer) behind this shared
# token.  The text routes keep their own per-request hybrid signatures.
LAN_TOKEN_HEADER = "X-Yuki-Lan-Token"
LAN_WARNING = ("WARNING: LAN mode serves plaintext HTTP on {host}:{port}. Traffic and the "
               "shared LAN token are not encrypted; use only on a trusted private network.")


class DispatchConflict(DispatchError):
    pass


class DispatchAuthError(DispatchError):
    """Signature/key/revocation failure: not an audit verdict on the work.

    Served as HTTP 403 so a miner does not permanently cache a rejection that
    a correct key version (for example after a rotation) would resolve.
    """


class RateLimited(DispatchError):
    """Served as HTTP 429 with ``Retry-After``; the miner treats it as transient."""

    def __init__(self, retry_after, message="rate limit exceeded"):
        super().__init__(message)
        self.retry_after = retry_after


def _account_hex(value):
    """Normalise one 32-byte account address to lowercase hex or fail closed."""
    if isinstance(value, str):
        text = value.strip().lower()
    elif isinstance(value, (bytes, bytearray)):
        if len(value) != 32:
            raise DispatchError(f"{PROMOTE_ACCOUNTS_ENV} account must be 32 bytes")
        return bytes(value).hex()
    else:
        raise DispatchError(
            f"{PROMOTE_ACCOUNTS_ENV} must contain 32-byte hex account addresses")
    if len(text) != 64:
        raise DispatchError(f"{PROMOTE_ACCOUNTS_ENV} account must be 32 bytes of hex")
    try:
        bytes.fromhex(text)
    except ValueError as exc:
        raise DispatchError(
            f"{PROMOTE_ACCOUNTS_ENV} account must be 32 bytes of hex") from exc
    return text


def parse_promote_accounts(value):
    """Parse the operator allowlist; empty or missing means the route is off."""
    if value is None:
        return frozenset()
    if not isinstance(value, str):
        raise DispatchError(f"{PROMOTE_ACCOUNTS_ENV} must be a hex account list")
    return frozenset(_account_hex(entry) for entry in value.replace(",", " ").split())


class RateLimiter:
    """Thread-safe token bucket per key (IP string or account hex).

    Buckets live in an LRU-ordered map with a hard cap.  When the cap is
    reached the least recently used bucket is evicted, so the map cannot grow
    without bound.  An evicted bucket starts full again, which is why the token
    bucket alone is never the only defence; the hard memory cap is what keeps a
    flood of distinct keys from exhausting the process.
    """

    def __init__(self, rate, burst, *, clock=time.monotonic, max_tracked=MAX_TRACKED_BUCKETS):
        if rate <= 0 or burst < 1:
            raise ValueError("rate must be positive and burst at least 1")
        if isinstance(max_tracked, bool) or not isinstance(max_tracked, int) or max_tracked < 1:
            raise ValueError("max_tracked must be a positive integer")
        self.rate, self.burst, self.clock = float(rate), float(burst), clock
        self.max_tracked = max_tracked
        self._buckets = OrderedDict()
        self._lock = threading.Lock()

    @property
    def tracked_buckets(self):
        with self._lock:
            return len(self._buckets)

    def check(self, key):
        """Take one token; return 0.0 if admitted, else seconds until one is free."""
        with self._lock:
            now = self.clock()
            tokens, last = self._buckets.get(key, (self.burst, now))
            tokens = min(self.burst, tokens + (now - last) * self.rate)
            if tokens >= 1.0:
                self._buckets[key] = (tokens - 1.0, now)
                wait = 0.0
            else:
                self._buckets[key] = (tokens, now)
                wait = (1.0 - tokens) / self.rate
            self._buckets.move_to_end(key)
            while len(self._buckets) > self.max_tracked:
                self._buckets.popitem(last=False)
            return wait


class RequestLimits:
    def __init__(self, *, ip=None, account=None, register=None):
        self.ip = ip or RateLimiter(IP_RATE, IP_BURST)
        self.account = account or RateLimiter(ACCOUNT_RATE, ACCOUNT_BURST)
        self.register = register or RateLimiter(REGISTER_RATE, REGISTER_BURST)
        self._inflight = set()
        self._inflight_lock = threading.Lock()
        self._seen = OrderedDict()  # sha256(signature) -> expiry (wall clock)
        self._seen_lock = threading.Lock()

    @property
    def tracked_signatures(self):
        with self._seen_lock:
            return len(self._seen)

    def first_use(self, signature_bytes, *, now=None):
        """Accept each result pre-authorization signature once.

        A timestamp is valid for +/-MAX_CLOCK_SKEW, so a signature cannot be
        accepted again later than 2*MAX_CLOCK_SKEW after it was first seen.
        Only signatures that already verified reach this point, so an
        attacker without the key cannot fill the cache.  The map is capped
        oldest-first: entries are inserted in expiry order, so eviction drops
        the replay window closest to closing.
        """
        now = time.time() if now is None else now
        tag = hashlib.sha256(bytes(signature_bytes)).digest()
        with self._seen_lock:
            expiry = self._seen.get(tag)
            if expiry is not None and expiry > now:
                self._seen.move_to_end(tag)
                return False
            self._seen[tag] = now + 2 * MAX_CLOCK_SKEW + 1
            self._seen.move_to_end(tag)
            while len(self._seen) > MAX_TRACKED_BUCKETS:
                self._seen.popitem(last=False)
            return True

    def admit_account(self, account):
        wait = self.account.check(bytes(account).hex())
        if wait > 0:
            raise RateLimited(wait)

    def claim_upload(self, account):
        """At most one result upload per account at a time."""
        with self._inflight_lock:
            if account in self._inflight:
                return False
            self._inflight.add(account)
            return True

    def release_upload(self, account):
        with self._inflight_lock:
            self._inflight.discard(account)


#: A challenge must be filed by accepted_height + this many blocks.  With the audit
#: deadline at +3 and unlock at +4, B+2 is the last safe filing block.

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




def _log_audit_stats(runtime: Path, result: dict) -> None:
    """Append the audit's measured error to a sidecar, so the live path can be read.

    The replay compares float64 deltas within ``rtol``/``atol`` and the verdict
    carries ``stats`` (max_abs, mean_abs, max_rel, elements).  Without persisting
    it there is no way to tell how much headroom a passing audit actually had, or
    which tolerance a heterogeneous pairing would need.  Failures here must never
    fail the submission.
    """
    audit = result.get("audit") if isinstance(result, dict) else None
    if not isinstance(audit, dict):
        return
    line = {
        "work_id": (result.get("work") or {}).get("work_id"),
        "sampled": result.get("sampled"),
        "passed": bool(audit.get("passed")),
        "reason": audit.get("reason"),
        "stats": audit.get("stats"),
        "rtol": audit.get("rtol"),
        "atol": audit.get("atol"),
        "account": (result.get("work") or {}).get("account"),
        "sampling_seed": result.get("sampling_seed"),
        "sampling_nonce": result.get("sampling_nonce"),
    }
    try:
        with (Path(runtime) / "audit-stats.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line, sort_keys=True) + "\n")
    except OSError:
        pass


class TextCoordinator:
    def __init__(self, node, runtime_dir, *, promote_accounts=None,
                 object_store_url: str | None = None):
        self.node = node
        # A coordinator bound to a mainnet node must refuse the testnet
        # escape hatches even if a stale environment leaks the flags in:
        # unsampled trust skips replay audits, cross-backend trust skips
        # referee attestation and CPU registration is drill-only.
        if getattr(node, "network", None) == "yuki-mainnet":
            _flagged = {
                "YUKI_TRUST_UNSAMPLED": "trust-unsampled skips replay audits",
                "YUKI_TRUST_CROSS_BACKEND": "cross-backend trust skips referee attestation",
                "YUKI_ALLOW_CPU_TRAINING": "CPU task registration is testnet/drill only",
                "YUKI_ALLOW_INSECURE_TRUST": "insecure-trust guard may not be lifted",
                "YUKI_AUDIT_RATE": None,
            }
            for _flag, _why in _flagged.items():
                _raw = os.environ.get(_flag)
                if _raw is None:
                    continue
                if _flag == "YUKI_AUDIT_RATE":
                    # Mainnet enforces the protocol minimum sampling rate.
                    try:
                        _rate = float(_raw)
                    except (TypeError, ValueError) as exc:
                        raise DispatchError(
                            "YUKI_AUDIT_RATE must be a float") from exc
                    if _rate < 0.001:
                        raise DispatchError(
                            "yuki-mainnet requires YUKI_AUDIT_RATE >= 0.001 "
                            "(protocol minimum sampling rate)")
                    continue
                if _raw == "1":
                    raise DispatchError(
                        f"refusing yuki-mainnet coordinator with {_flag}"
                        + (f" ({_why})" if _why else ""))
        self.runtime = validate_database_path(Path(runtime_dir) / "location").parent.resolve()
        self.objects = self.runtime / "objects"
        self.objects.mkdir(parents=True, exist_ok=True)
        # Optional external object store (e.g. an S3/R2 bucket or a plain HTTP
        # file server).  When set, task payloads (baseline checkpoints and
        # corpora) are additionally uploaded there by content hash, and
        # /text-input/{sha} answers with a 302 redirect to the object URL so
        # bulk download traffic bypasses this coordinator entirely.  The
        # coordinator keeps its local content-addressed copy and still
        # verifies every SHA-256; the store is a bandwidth offload, not a
        # trust anchor.
        if object_store_url is not None and not isinstance(object_store_url, str):
            raise DispatchError("object_store_url must be a string or None")
        self.object_store_url = (
            object_store_url.rstrip("/") if object_store_url else None)
        # Content hashes that have been confirmed uploaded to the object
        # store.  /text-input redirects only for these: an upload failure
        # must fall back to local serving, never bounce miners to a 404.
        self._uploaded_objects: set[str] = set()
        # /promote-pending is an operator maintenance action, not a worker
        # right: a sweep replays every pending work on the CPU.  An empty
        # allowlist disables the route; callers must name the coordinator
        # accounts explicitly, either in-process or via YUKI_PROMOTE_ACCOUNTS.
        self.promote_accounts = self._load_promote_accounts(promote_accounts)
        # Auditor concurrency.  The replay is CPU bound and was deliberately
        # serialised, which meant a 72-core host audited on one core.  The gate
        # stays bounded so a burst of submissions cannot oversubscribe the host;
        # default 1 keeps the old behaviour for existing callers.
        default_parallel = int(os.environ.get("YUKI_AUDIT_PARALLEL", "1") or 1)
        self.audit_parallel = max(1, min(32, default_parallel))
        # With trust_unsampled off (default) this is record-only and every
        # submission is replayed.  With YUKI_TRUST_UNSAMPLED=1 an unsampled
        # submission skips the replay after the commitment/shape checks, and a
        # challenge can still force the full replay later.
        # A challenge replay is as expensive as an audit, so it needs its own bound;
        # otherwise anyone can post challenges until the host runs out of cores.
        # No bond is taken: abuse is bounded by a daily cap plus a ban after repeated
        # false challenges, not by a deposit.
        per_day = int(os.environ.get("YUKI_CHALLENGES_PER_DAY", "8") or 8)
        self.challenges_per_day = max(1, min(1000, per_day))
        ban_after = int(os.environ.get("YUKI_CHALLENGE_BAN_AFTER", "5") or 5)
        self.challenge_ban_after = max(0, min(1000, ban_after))
        new_limit = int(os.environ.get("YUKI_NEW_CHALLENGES_PER_DAY", "1") or 1)
        self.new_challenges_per_day = max(0, min(1000, new_limit))
        self.require_commitment = os.environ.get("YUKI_REQUIRE_COMMITMENT", "0") == "1"
        # Commit-reveal: when enabled, /text-commit must also carry the delta
        # digest, and the reveal (/text-result) is only accepted after the
        # reveal delay has elapsed since the commitment height.
        self.commit_reveal_required = os.environ.get("YUKI_COMMIT_REVEAL", "0") == "1"
        # Mainnet requires commit-reveal unconditionally to prevent result
        # substitution without an on-chain delta commitment.
        if getattr(node, "network", None) == "yuki-mainnet":
            self.commit_reveal_required = True
        try:
            reveal_delay = int(os.environ.get("YUKI_REVEAL_DELAY_BLOCKS", "2"))
        except (TypeError, ValueError) as exc:
            raise DispatchError(
                "YUKI_REVEAL_DELAY_BLOCKS must be an integer") from exc
        if reveal_delay < 0:
            raise DispatchError("YUKI_REVEAL_DELAY_BLOCKS must not be negative")
        self.reveal_delay_blocks = reveal_delay
        budget = float(os.environ.get("YUKI_AUDIT_BUDGET_SECONDS", "3600") or 0)
        if budget < 0:
            raise DispatchError("YUKI_AUDIT_BUDGET_SECONDS must not be negative")
        self.audit_budget_seconds = budget
        challenge_slots = int(os.environ.get("YUKI_CHALLENGE_SLOTS", "2") or 2)
        self.challenge_slot_count = max(1, min(16, challenge_slots))
        self.challenge_slots = threading.BoundedSemaphore(self.challenge_slot_count)
        self.audit_rate = float(os.environ.get("YUKI_AUDIT_RATE", "1.0") or 1.0)
        self.trust_unsampled = os.environ.get("YUKI_TRUST_UNSAMPLED", "0") == "1"
        self.trust_cross_backend = os.environ.get("YUKI_TRUST_CROSS_BACKEND", "0") == "1"
        if (self.trust_unsampled or self.trust_cross_backend) and (
                os.environ.get("YUKI_ALLOW_INSECURE_TRUST", "0") != "1"):
            raise DispatchError(
                "trusted sample/cross-backend mode requires explicit "
                "YUKI_ALLOW_INSECURE_TRUST=1; it skips replay and is not a production mode")
        if not 0.0 < self.audit_rate <= 1.0:
            raise DispatchError("YUKI_AUDIT_RATE must be in (0, 1]")
        self._audit_gate = threading.BoundedSemaphore(self.audit_parallel)
        # Duty-audit quota: ratio=0 disables.  Set YUKI_AUDIT_QUOTA_RATIO=0.3
        # to require 1 peer-audit verdict for every 3 training submissions
        # (after a grace period of YUKI_AUDIT_QUOTA_GRACE=2 free submissions).
        from . import audit_quota as _audit_quota_mod
        self._audit_quota_mod = _audit_quota_mod
        self.audit_quota_ratio = _audit_quota_mod.parse_ratio()
        self.audit_quota_grace = _audit_quota_mod.parse_grace()
        # /promote-pending triggers full pending replays.  It must not be
        # callable concurrently by many operators; one sweep at a time (on top
        # of the coordinator-account allowlist checked by the HTTP handler).
        self._promote_lock = threading.Lock()
        # Per-account serialization for challenge pre-check -> replay -> charge.
        # Quota counters are rechecked in a write transaction, but the audit
        # budget is charged only after replay; without this lock two concurrent
        # challenges from one account could both pass the budget check.
        # A fixed pool avoids unbounded per-account lock allocation.  Hash
        # collisions only serialise two unrelated accounts; they do not leak.
        self._challenge_locks = tuple(threading.Lock() for _ in range(256))
        # Result uploads serialise the expensive replay, so the slot count and the
        # audit gate should be raised together; a hard-coded two kept concurrency
        # at two no matter what YUKI_AUDIT_PARALLEL said.
        slots = int(os.environ.get("YUKI_RESULT_SLOTS", str(MAX_CONCURRENT_RESULTS)) or MAX_CONCURRENT_RESULTS)
        self.result_slot_count = max(1, min(64, slots))
        self.result_slots = threading.BoundedSemaphore(self.result_slot_count)
        with node.store.transaction() as conn:
            _audit_quota_mod.ensure_table(conn)
            # audit_quota_verdicts must exist before any /text-audit-job or
            # /text-audit-verdict handler runs. Create it here alongside the
            # other tables rather than lazily inside credit_audit_verdict().
            conn.execute("""CREATE TABLE IF NOT EXISTS audit_quota_verdicts(
                work_id TEXT NOT NULL, auditor BLOB NOT NULL,
                claimed_pass INTEGER NOT NULL, matches INTEGER NOT NULL,
                PRIMARY KEY (work_id, auditor))""")
            # Peer-audit read grants: audit_job() issues one row per
            # (work_id, auditor) inside its own transaction; the verdict
            # path consumes it.  /text-task and /text-input accept a
            # peer-auditor authorization only while a live grant exists,
            # and only for that work's own descriptor and input blobs.
            conn.execute("""CREATE TABLE IF NOT EXISTS audit_grants(
                work_id TEXT NOT NULL,
                auditor BLOB NOT NULL,
                issued_at INTEGER NOT NULL,
                PRIMARY KEY (work_id, auditor))""")
            conn.execute("""CREATE TABLE IF NOT EXISTS text_dispatch_tasks(
                assignment_digest TEXT PRIMARY KEY, coordinate TEXT UNIQUE NOT NULL,
                task_id TEXT UNIQUE NOT NULL, descriptor TEXT NOT NULL,
                public_key TEXT NOT NULL, baseline_sha TEXT NOT NULL, corpus_sha TEXT NOT NULL,
                settlement_day INTEGER NOT NULL, window_id TEXT NOT NULL)""")
            conn.execute("CREATE INDEX IF NOT EXISTS text_dispatch_tasks_account "
                         "ON text_dispatch_tasks(json_extract(descriptor, '$.account'))")
            node._check_or_set(conn, "text_dispatch_runtime", str(self.runtime))
            # Clean up any pending challenges left by crashed processes.
            # At startup there cannot be any in-flight challenges, so all pending rows
            # are stale and would permanently block those challengers.
            state = conn.execute("SELECT height FROM node_state WHERE id = 1").fetchone()
            height = None if state is None else int(state["height"])
            conn.execute("DELETE FROM challenges WHERE verdict = 'pending'")
            # A crash between locking the bond and recording the challenge leaves the
            # challenger's coins locked with nothing to resolve them, so any challenge
            # bond without a challenge row is released in the same transaction.
            conn.execute(
                "UPDATE bonds SET status = 'released', resolved_height = ? "
                "WHERE status = 'locked' AND work_id LIKE 'challenge:%' AND NOT EXISTS ("
                "SELECT 1 FROM challenges c WHERE c.work_id = substr(bonds.work_id, 11))",
                (height,))
            # Track each miner's declared intensity gear (updated on every job poll).
            conn.execute("""CREATE TABLE IF NOT EXISTS miner_preferences(
                account BLOB PRIMARY KEY,
                intensity INTEGER NOT NULL DEFAULT 2,
                updated_at INTEGER NOT NULL DEFAULT 0)""")

    @staticmethod
    def _load_promote_accounts(configured):
        """Resolve the operator allowlist from the constructor or the environment."""
        if configured is None:
            return parse_promote_accounts(os.environ.get(PROMOTE_ACCOUNTS_ENV))
        if isinstance(configured, str):
            return parse_promote_accounts(configured)
        accounts = set()
        try:
            for entry in configured:
                accounts.add(_account_hex(entry))
        except TypeError as exc:
            raise DispatchError(
                "promote_accounts must be an iterable of 32-byte account addresses") from exc
        return frozenset(accounts)

    def is_promote_authority(self, account):
        """Whether one account may request a full pending-work replay sweep."""
        return bytes(account).hex() in self.promote_accounts

    def register_task(self, assignment, *, baseline_path, corpus_path, settlement_day, window_id):
        """Trusted administrative action. Persist one beneficiary per coordinate."""
        baseline = Path(baseline_path).read_bytes()
        corpus = Path(corpus_path).read_bytes()
        if len(baseline) > MAX_INPUT_BYTES or len(corpus) > MAX_INPUT_BYTES:
            raise DispatchError("input exceeds local prototype size limit")
        if digest(baseline) != assignment.baseline_file_sha256 or digest(corpus) != assignment.corpus_sha256:
            raise DispatchError("fixed input digest mismatch")
        if assignment.device == "cpu" and os.environ.get("YUKI_ALLOW_CPU_TRAINING") != "1":
            raise DispatchError(
                "cpu training is disabled for settlement; register a cuda assignment "
                "instead. Set YUKI_ALLOW_CPU_TRAINING=1 only to run tests or a drill.")
        loaded = text_lm.load_checkpoint(baseline_path, expected_config=assignment.config,
                                         expected_corpus_sha256=assignment.corpus_sha256)
        if loaded.step != assignment.start_step or loaded.payload["weights_digest"] != assignment.baseline_weights_digest:
            raise DispatchError("baseline step or model commitment mismatch")
        if isinstance(settlement_day, bool) or not isinstance(settlement_day, int) or settlement_day < 0:
            raise DispatchError("nonnegative settlement day required")
        if not isinstance(window_id, str) or not window_id.strip() or len(window_id) > 128:
            raise DispatchError("window id required")
        if self.node.is_banned(assignment.account):
            raise DispatchError("account is banned from new work")
        descriptor = canonical.canonical_json(assignment.to_dict()).decode()
        with self.node.store.transaction() as conn:
            state, registry = self.node._load(conn)
            if settlement_day > int(state["current_day"]):
                raise DispatchError("cannot assign a future settlement day")
            accepted = conn.execute(
                "SELECT COUNT(*) FROM works WHERE account = ? "
                "AND status IN ('audited', 'confirmed')", (bytes(assignment.account),)
            ).fetchone()[0]
            active = conn.execute(
                "SELECT COUNT(*) FROM works w LEFT JOIN rewards r ON r.work_id = w.work_id "
                "WHERE w.account = ? AND r.id IS NULL "
                "AND w.status IN ('audited', 'pending_review')", (bytes(assignment.account),)
            ).fetchone()[0]
            if int(accepted) < 20 and int(active) >= 1:
                raise DispatchConflict(
                    "new accounts may have one work in flight until 20 works are accepted")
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
            shas_to_upload = [assignment.baseline_file_sha256, assignment.corpus_sha256]
            task_result = self._task_dict(row)
        # Upload to external object store AFTER the transaction commits so the
        # HTTP call never holds the SQLite write lock.  Only objects that
        # succeed are added to _uploaded_objects; /text-input returns a 302
        # redirect only for those, falling back to local serving for others.
        if self.object_store_url:
            import urllib.request as _ureq
            import sys as _sys
            for sha, data in zip(shas_to_upload,
                                  (baseline, corpus)):
                if sha in self._uploaded_objects:
                    continue
                try:
                    _req = _ureq.Request(
                        f"{self.object_store_url}/{sha}",
                        data=data,
                        method="PUT",
                        headers={"Content-Type": "application/octet-stream"},
                    )
                    with _ureq.urlopen(_req, timeout=120) as _resp:
                        _resp.read()
                    self._uploaded_objects.add(sha)
                except Exception as _exc:  # noqa: BLE001
                    print(
                        f"[object-store] warning: upload of {sha[:12]}... failed: {_exc}",
                        file=_sys.stderr, flush=True,
                    )
        return task_result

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
                "mode": "loopback-audit-all-" + text_lm.backend_fingerprint(None)["device"]}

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
        if abs(int(time.time()) - stamp) > MAX_CLOCK_SKEW:
            raise DispatchError("expired read authorization")
        with self.node.store.read() as conn:
            row = conn.execute("SELECT * FROM text_dispatch_tasks WHERE assignment_digest=?", (key,)).fetchone()
            if row is None:
                raise DispatchError("unknown read authorization")
            allowed = {"/text-task/" + key, "/text-input/" + row["baseline_sha"], "/text-input/" + row["corpus_sha"]}
            if path not in allowed:
                raise DispatchError("input is not assigned to this worker")
            _, registry = self.node._load(conn)
            address = bytes.fromhex(json.loads(row["descriptor"])["account"])
            if registry.is_revoked(address):
                raise DispatchError("worker account is revoked")
            public = registry.account(address).public_key
        from .crypto.hybrid import verify
        verify(public, read_message(path, key, stamp),
               HybridSignature.from_bytes(bytes.fromhex(headers.get("X-Yuki-Signature", ""))), ctx=READ_CONTEXT)
        return address

    def mining_job(self, headers, admit=None):
        """Signed job poll.  The store lock covers only the key lookup and the
        task query; signature verification runs outside it.  A rotation or
        revocation committed between the two reads is ordered after this
        request, exactly as if the request had arrived a moment earlier."""
        try:
            account = bytes.fromhex(headers.get("X-Yuki-Account", ""))
            stamp = int(headers.get("X-Yuki-Time", "0"))
            signature = HybridSignature.from_bytes(bytes.fromhex(headers.get("X-Yuki-Signature", "")))
        except (ValueError, TypeError) as exc:
            raise DispatchError("invalid mining authorization") from exc
        if len(account) != 32 or abs(int(time.time()) - stamp) > MAX_CLOCK_SKEW:
            raise DispatchError("invalid or expired mining authorization")
        from .crypto.hybrid import verify
        with self.node.store.read() as conn:
            _, registry = self.node._load(conn)
            if registry.is_revoked(account):
                raise DispatchError("worker account is revoked")
            public = registry.account(account).public_key
        verify(public, mining_message("/mining/job", account, stamp), signature, ctx=MINING_CONTEXT)
        if admit is not None:
            admit(account)
        # Persist the miner's declared intensity gear (advisory; used at task-registration time).
        raw_intensity = headers.get("X-Yuki-Intensity", "")
        try:
            declared_intensity = int(raw_intensity)
            if declared_intensity not in INTENSITY_STEPS:
                declared_intensity = DEFAULT_INTENSITY
        except (ValueError, TypeError):
            declared_intensity = DEFAULT_INTENSITY
        with self.node.store.transaction() as conn:
            conn.execute(
                "INSERT INTO miner_preferences(account, intensity, updated_at) VALUES(?,?,?) "
                "ON CONFLICT(account) DO UPDATE SET intensity=excluded.intensity, "
                "updated_at=excluded.updated_at",
                (account, declared_intensity, int(time.time())))
        with self.node.store.read() as conn:
            row = claimable_task(conn, account)
        if row is not None:
            assignment = assignment_from_dict(json.loads(row["descriptor"]))
            return {"job": {"assignment_digest": row["assignment_digest"],
                            "work_units": assignment.work_units, "task_id": assignment.task_id,
                            "intensity": declared_intensity,
                            "intensity_label": INTENSITY_LABELS.get(declared_intensity, "normal")}}
        return {"job": None}

    def miner_intensity(self, account: bytes) -> int:
        """Return the most recently declared intensity gear for *account* (default 2)."""
        with self.node.store.read() as conn:
            row = conn.execute(
                "SELECT intensity FROM miner_preferences WHERE account=?", (account,)
            ).fetchone()
        if row is None:
            return DEFAULT_INTENSITY
        v = int(row["intensity"])
        return v if v in INTENSITY_STEPS else DEFAULT_INTENSITY

    def all_miner_intensities(self) -> dict[str, int]:
        """Return {account_hex: intensity} for every miner that has polled at least once."""
        with self.node.store.read() as conn:
            rows = conn.execute(
                "SELECT account, intensity FROM miner_preferences ORDER BY updated_at DESC"
            ).fetchall()
        return {row["account"].hex(): (int(row["intensity"]) if int(row["intensity"]) in INTENSITY_STEPS
                                       else DEFAULT_INTENSITY)
                for row in rows}

    def authorize_result(self, headers, content_length):
        """Header-only authentication of a result upload, before its body.

        Returns ``(assignment_digest, account, body_sha256, signature)``.
        Raises DispatchAuthError on any failure; the caller must not read the
        body in that case.  The body itself is checked against ``body_sha256``
        after it is read (see ``TextDispatchHandler._handle_result``).
        """
        try:
            key = checked_digest(headers.get("X-Yuki-Assignment"))
            body_sha = checked_digest(headers.get(BODY_SHA256_HEADER))
            stamp = int(headers.get("X-Yuki-Time", ""))
            signature = HybridSignature.from_bytes(bytes.fromhex(headers.get("X-Yuki-Signature", "")))
        except (ValueError, TypeError) as exc:
            raise DispatchAuthError("missing or invalid result authorization headers") from exc
        if abs(int(time.time()) - stamp) > MAX_CLOCK_SKEW:
            raise DispatchAuthError("expired result authorization")
        with self.node.store.read() as conn:
            row = conn.execute("SELECT descriptor FROM text_dispatch_tasks WHERE assignment_digest=?",
                               (key,)).fetchone()
            if row is None:
                raise DispatchAuthError("unknown result authorization")
            address = bytes.fromhex(json.loads(row["descriptor"])["account"])
            _, registry = self.node._load(conn)
            if registry.is_revoked(address):
                raise DispatchAuthError("worker account is revoked")
            public = registry.account(address).public_key
        from .crypto.hybrid import verify
        try:
            verify(public, result_message(key, stamp, content_length, body_sha), signature, ctx=RESULT_CONTEXT)
        except ValueError as exc:
            raise DispatchAuthError("result authorization does not match the registered worker key") from exc
        return key, address, body_sha, signature

    def record_commitment(self, assignment_digest: str, account: bytes,
                          checkpoint_sha256: str, evidence_sha256: str,
                          delta_commitment: str | None = None) -> dict:
        """Record a checkpoint commitment, optionally including a delta_commitment.

        ``delta_commitment`` is the hex SHA-256 of the serialised delta arrays
        (``audit.delta_digest(parsed_delta)``).  When provided, ``submit()``
        will verify that the revealed delta matches it and that the reveal delay
        has elapsed (see ``YUKI_REVEAL_DELAY_BLOCKS``).  Legacy commitments
        without a delta_commitment are accepted as before.
        """
        with self.node.store.read() as conn:
            row = conn.execute(
                "SELECT height FROM node_state WHERE id = 1").fetchone()
            height = 0 if row is None else int(row["height"])
        if delta_commitment is not None:
            delta_commitment = checked_digest(delta_commitment)
        values = (bytes(account), checked_digest(checkpoint_sha256),
                  checked_digest(evidence_sha256))
        with self.node.store.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM text_commitments WHERE assignment_digest = ?",
                (assignment_digest,)).fetchone()
            if existing is not None:
                if (bytes(existing["account"]), str(existing["checkpoint_sha256"]),
                        str(existing["evidence_sha256"])) != values:
                    raise DispatchConflict("a different commitment already exists")
                return {"assignment_digest": assignment_digest, "idempotent": True}
            conn.execute(
                "INSERT INTO text_commitments(assignment_digest, account, checkpoint_sha256, "
                "evidence_sha256, committed_height, delta_commitment) VALUES(?, ?, ?, ?, ?, ?)",
                (assignment_digest, *values, height, delta_commitment))
            return {"assignment_digest": assignment_digest, "idempotent": False,
                    "checkpoint_sha256": values[1], "evidence_sha256": values[2]}

    def commitment_for(self, assignment_digest: str):
        with self.node.store.read() as conn:
            return conn.execute(
                "SELECT * FROM text_commitments WHERE assignment_digest = ?",
                (assignment_digest,)).fetchone()

    def challenge_lock(self, account: bytes) -> threading.Lock:
        index = int.from_bytes(
            hashlib.sha256(bytes(account)).digest()[:2], "big"
        ) % len(self._challenge_locks)
        return self._challenge_locks[index]

    def _audit_epoch(self) -> int:
        from .chain import epoch_for_height
        with self.node.store.read() as conn:
            row = conn.execute("SELECT height FROM node_state WHERE id = 1").fetchone()
        height = 0 if row is None else int(row["height"])
        return epoch_for_height(height)

    def audit_seconds_used(self, account: bytes, epoch: int | None = None) -> float:
        current = self._audit_epoch() if epoch is None else int(epoch)
        with self.node.store.read() as conn:
            row = conn.execute(
                "SELECT seconds FROM audit_usage WHERE account = ? AND epoch = ?",
                (bytes(account), current)).fetchone()
        return 0.0 if row is None else float(row["seconds"])

    def audit_budget_remaining(self, account: bytes) -> float | None:
        if not self.audit_budget_seconds:
            return None
        return max(0.0, self.audit_budget_seconds - self.audit_seconds_used(account))

    def charge_audit(self, account: bytes, seconds: float) -> None:
        if seconds <= 0:
            return
        epoch = self._audit_epoch()
        with self.node.store.transaction() as conn:
            conn.execute(
                "INSERT INTO audit_usage(account, epoch, seconds) VALUES(?, ?, ?) "
                "ON CONFLICT(account, epoch) DO UPDATE SET seconds = seconds + excluded.seconds",
                (bytes(account), epoch, float(seconds)))

    def audit_job(self, headers):
        """Return a work_id the caller should peer-audit.

        A worker signs the same mining-job message so no new message type is
        needed.  The coordinator picks a recently audited work from a *different*
        account; a worker never receives their own work.
        """
        try:
            account = bytes.fromhex(headers.get("X-Yuki-Account", ""))
            stamp = int(headers.get("X-Yuki-Time", "0"))
            signature = HybridSignature.from_bytes(bytes.fromhex(
                headers.get("X-Yuki-Signature", "")))
        except (ValueError, TypeError) as exc:
            raise DispatchError("invalid audit-job authorization") from exc
        if len(account) != 32 or abs(int(time.time()) - stamp) > MAX_CLOCK_SKEW:
            raise DispatchError("invalid or expired audit-job authorization")
        from .crypto.hybrid import verify
        with self.node.store.read() as conn:
            _, registry = self.node._load(conn)
            if registry.is_revoked(account):
                raise DispatchError("worker account is revoked")
            public = registry.account(account).public_key
        verify(public, mining_message("/text-audit-job", account, stamp),
               signature, ctx=MINING_CONTEXT)
        with self.node.store.read() as conn:
            row = conn.execute(
                "SELECT w.work_id, w.task_id, w.result_digest "
                "FROM works w "
                # Only fully audited work carries a settleable stored outcome.
                # A pending_review row has no audit verdict yet; handing it to
                # a peer auditor would make credit_audit_verdict score the
                # honest auditor as matches=False and permanently burn their
                # (work, auditor) verdict slot and read grant.
                "WHERE w.status = 'audited' "
                "  AND w.account != ? "
                "  AND NOT EXISTS ( "
                "      SELECT 1 FROM audit_quota_verdicts v "
                "      WHERE v.work_id = w.work_id AND v.auditor = ?) "
                "ORDER BY w.accepted_height DESC LIMIT 1",
                (bytes(account), bytes(account))).fetchone()
        if row is None:
            return {"job": None, "reason": "no eligible work to audit"}
        # Issue a read grant so the peer auditor can fetch the task descriptor
        # and input blobs for this specific work via the signed audit-read path.
        # INSERT OR IGNORE is idempotent: re-polling the same work does not
        # duplicate the grant.
        with self.node.store.transaction() as txconn:
            txconn.execute(
                "INSERT OR IGNORE INTO audit_grants(work_id, auditor, issued_at) "
                "VALUES (?, ?, ?)",
                (str(row["work_id"]), bytes(account), int(time.time())))
        return {
            "job": {
                "work_id": str(row["work_id"]),
                "task_id": str(row["task_id"]),
                "result_digest": str(row["result_digest"]),
            }
        }

    def audit_payload(self, headers, work_id: str) -> dict:
        """Return evidence bytes and assignment_digest for a peer auditor.

        GET /text-audit-payload/{work_id}
        Auth: X-Yuki-Account / X-Yuki-Time / X-Yuki-Signature
        (mining_message("/text-audit-payload/{work_id}", account, stamp), ctx=MINING_CONTEXT)
        """
        try:
            account = bytes.fromhex(headers.get("X-Yuki-Account", ""))
            stamp = int(headers.get("X-Yuki-Time", "0"))
            signature = HybridSignature.from_bytes(
                bytes.fromhex(headers.get("X-Yuki-Signature", "")))
        except (ValueError, TypeError) as exc:
            raise DispatchError("invalid audit-payload authorization") from exc
        if len(account) != 32 or abs(int(time.time()) - stamp) > MAX_CLOCK_SKEW:
            raise DispatchError("invalid or expired audit-payload authorization")
        from .crypto.hybrid import verify
        with self.node.store.read() as conn:
            _, registry = self.node._load(conn)
            if registry.is_revoked(account):
                raise DispatchError("worker account is revoked")
            public = registry.account(account).public_key
        verify(public, mining_message("/text-audit-payload/" + work_id, account, stamp),
               signature, ctx=MINING_CONTEXT)
        with self.node.store.read() as conn:
            row = conn.execute(
                "SELECT w.result_digest, w.account, t.assignment_digest "
                "FROM works w "
                "JOIN text_dispatch_tasks t ON t.task_id = w.task_id "
                "WHERE w.work_id = ?",
                (work_id,)).fetchone()
        if row is None:
            raise LookupError("unknown work_id")
        if bytes(row["account"]) == bytes(account):
            raise DispatchError("cannot self-audit: auditor is the original worker")
        result_digest = str(row["result_digest"])
        assignment_digest = str(row["assignment_digest"])
        evidence_path = self.runtime / "accepted" / result_digest
        if not evidence_path.exists():
            raise LookupError("evidence not available")
        evidence_bytes = evidence_path.read_bytes()
        if len(evidence_bytes) > 4 * 1024 * 1024:
            raise DispatchError("evidence exceeds peer-audit size limit")
        import base64
        # Peer-audit replay requires the worker checkpoint: audit_worker_result
        # refuses any audit without a result_checkpoint_path whose digest matches
        # the evidence header.  Serve it alongside the evidence so a peer
        # auditor can run the real replay.  Missing or oversized checkpoints
        # are reported explicitly so the client can distinguish the failure
        # from a generic audit error.
        checkpoint_b64 = None
        checkpoint_sha = None
        checkpoint_error = None
        try:
            header, _ = text_work.parse_evidence(evidence_bytes)
            header_checkpoint_sha = str(header.get("result_checkpoint_sha256", ""))
        except Exception as exc:  # noqa: BLE001 - malformed evidence is an explicit error
            raise DispatchError(f"stored evidence cannot be parsed: {exc}") from exc
        if header_checkpoint_sha:
            try:
                checkpoint_blob = self._accepted_blob(header_checkpoint_sha)
                if len(checkpoint_blob) > 4 * 1024 * 1024:
                    checkpoint_error = "checkpoint exceeds peer-audit size limit"
                else:
                    checkpoint_b64 = base64.b64encode(checkpoint_blob).decode()
                    checkpoint_sha = header_checkpoint_sha
            except (DispatchError, OSError) as exc:
                checkpoint_error = f"worker checkpoint is unavailable: {exc}"
        response = {
            "assignment_digest": assignment_digest,
            "evidence_b64": base64.b64encode(evidence_bytes).decode(),
        }
        if checkpoint_b64 is not None:
            response["checkpoint_b64"] = checkpoint_b64
            response["checkpoint_sha256"] = checkpoint_sha
        if checkpoint_error is not None:
            response["checkpoint_error"] = checkpoint_error[:200]
        return response

    def authorize_audit_read(self, path, headers):
        """Verify a peer-auditor's signed read request and return the account.

        Requires the standard mining-style header trio plus an
        ``X-Yuki-Audit-Work`` header naming the work under audit.  The
        signature is verified under AUDIT_READ_CONTEXT against the message
        built by :func:`audit_read_message`, so it is bound to the exact path,
        account, timestamp and work_id.  A live grant row in ``audit_grants``
        must exist for (work_id, auditor); the requested path must be the
        work's own task descriptor or one of that assignment's input blobs.
        """
        try:
            account = bytes.fromhex(headers.get("X-Yuki-Account", ""))
            stamp = int(headers.get("X-Yuki-Time", "0"))
            signature = HybridSignature.from_bytes(
                bytes.fromhex(headers.get("X-Yuki-Signature", "")))
            work_id = str(headers.get("X-Yuki-Audit-Work", ""))
        except (ValueError, TypeError) as exc:
            raise DispatchError("invalid audit-read authorization") from exc
        if len(account) != 32 or abs(int(time.time()) - stamp) > MAX_CLOCK_SKEW:
            raise DispatchError("invalid or expired audit-read authorization")
        if not work_id or len(work_id) > 128:
            raise DispatchError("X-Yuki-Audit-Work header is required for peer-audit reads")
        from .crypto.hybrid import verify
        with self.node.store.read() as conn:
            _, registry = self.node._load(conn)
            if registry.is_revoked(account):
                raise DispatchError("auditor account is revoked")
            public = registry.account(account).public_key
            grant = conn.execute(
                "SELECT 1 FROM audit_grants WHERE work_id=? AND auditor=?",
                (work_id, bytes(account))).fetchone()
            task_row = conn.execute(
                "SELECT t.assignment_digest, t.baseline_sha, t.corpus_sha "
                "FROM works w "
                "JOIN text_dispatch_tasks t ON t.task_id = w.task_id "
                "WHERE w.work_id = ?",
                (work_id,)).fetchone()
        verify(public, audit_read_message(path, account, stamp, work_id),
               signature, ctx=AUDIT_READ_CONTEXT)
        if grant is None:
            raise DispatchError("no active audit grant for this work")
        if task_row is None:
            raise LookupError("unknown work for audit grant")
        allowed = {
            "/text-task/" + str(task_row["assignment_digest"]),
            "/text-input/" + str(task_row["baseline_sha"]),
            "/text-input/" + str(task_row["corpus_sha"]),
        }
        if path not in allowed:
            raise DispatchError("path is not part of this audit grant")
        return account

    def credit_audit_verdict(self, auditor: bytes, work_id: str,
                             claimed_pass: bool) -> dict:
        """Record a peer-audit verdict and credit quota if it matches stored outcome.

        The credit is only granted when:
        1. The work exists and the auditor is not the original worker.
        2. The auditor has not already submitted a verdict for this work.
        3. The claimed verdict matches the stored audit outcome (passed/failed).
        """
        with self.node.store.transaction() as conn:
            work_row = conn.execute(
                "SELECT w.account, w.status, w.audit_mode "
                "FROM works w WHERE w.work_id = ?",
                (work_id,)).fetchone()
            if work_row is None:
                raise LookupError("unknown work")
            if bytes(work_row["account"]) == bytes(auditor):
                raise DispatchError("cannot self-audit: auditor is the original worker")
            existing = conn.execute(
                "SELECT 1 FROM audit_quota_verdicts WHERE work_id=? AND auditor=?",
                (work_id, bytes(auditor))).fetchone()
            if existing:
                raise DispatchError("audit verdict already submitted for this work")
            status = str(work_row["status"])
            if status == "pending_review":
                # The work has no stored audit outcome yet (its backend could
                # not be replayed here).  Scoring a verdict now would record
                # matches=False for an honest auditor and permanently burn
                # their verdict slot and read grant.  Refuse without consuming
                # anything so the auditor can retry after promotion.
                raise DispatchError(
                    "work is pending review; its audit outcome is not "
                    "settleable yet — retry after the work is promoted")

            # Map stored status to expected audit outcome
            stored_pass = status in ("audited",)
            matches = (claimed_pass == stored_pass)

            conn.execute(
                "INSERT INTO audit_quota_verdicts VALUES(?,?,?,?)",
                (work_id, bytes(auditor), int(claimed_pass), int(matches)))
            # Consume the peer-audit read grant: once a verdict is recorded,
            # the auditor must no longer be able to read the work's task
            # descriptor or input blobs through the audit-read path.
            conn.execute(
                "DELETE FROM audit_grants WHERE work_id=? AND auditor=?",
                (work_id, bytes(auditor)))
            if matches and self.audit_quota_ratio > 0:
                self._audit_quota_mod.record_audit(conn, auditor)
        return {
            "credited": matches,
            "matches": matches,
            "work_id": work_id,
        }

    def submit(self, payload):
        if not isinstance(payload, dict) or set(payload) != {"assignment_digest", "evidence", "checkpoint", "signature"}:
            raise DispatchError("result fields must be assignment_digest, evidence, checkpoint, signature")
        key = checked_digest(payload["assignment_digest"])
        with self._audit_gate:  # bounded concurrent CPU replays
            with self.node.store.read() as conn:
                row = conn.execute("SELECT * FROM text_dispatch_tasks WHERE assignment_digest=?", (key,)).fetchone()
                if row is None:
                    raise LookupError("unknown fixed assignment")
                row = dict(row)
            assignment = assignment_from_dict(json.loads(row["descriptor"]))
            # The authenticated HTTP path checks the ban before the body is
            # read; the loopback legacy path reaches submit() without that
            # pre-check, so a banned account must not get its result replayed
            # and recorded here either.
            if self.node.is_banned(assignment.account):
                raise DispatchAuthError("worker account is banned from submitting work")
            with self.node.store.read() as conn:
                _, registry = self.node._load(conn)
                if registry.is_revoked(assignment.account):
                    raise DispatchAuthError("worker account is revoked")
                public = registry.account(assignment.account).public_key
            try:
                evidence = base64.b64decode(payload["evidence"], validate=True)
                checkpoint = base64.b64decode(payload["checkpoint"], validate=True)
            except (ValueError, TypeError) as exc:
                raise DispatchError("invalid base64 result bytes") from exc
            if not evidence or not checkpoint or len(evidence) + len(checkpoint) > MAX_RESULT_BODY:
                raise DispatchError("invalid result size")
            # Verify the worker's signature BEFORE parsing the evidence payload.
            # parse_evidence decompresses the delta; authenticating first bounds
            # the work an unauthenticated caller can cause before they prove
            # they hold the registered signing key.
            checkpoint_sha = digest(checkpoint)
            evidence_sha = digest(evidence)
            share = Share(account=assignment.account, task_id=assignment.task_id,
                spec_digest=assignment.digest, work_unit_id=assignment.work_unit_id,
                tokens=assignment.work_units,
                evidence_digest=bytes.fromhex(evidence_sha),
                device=assignment.device)
            signed = SignedShare(
                share,
                HybridSignature.from_bytes(bytes.fromhex(payload["signature"])))
            try:
                signed.verify(public)
            except ValueError as exc:
                raise DispatchAuthError(
                    "result signature does not match the registered worker key"
                ) from exc
            # The submitter is authenticated: safe to decompress and parse now.
            # Keep the parsed delta: the commit-reveal branch below reuses it
            # instead of paying a second decompress/parse of the same bytes.
            header, cached_delta = text_work.parse_evidence(evidence)
            # Optional canonical path hash from the evidence header: lets
            # settlement dedup works that share one corpus+baseline path.
            # Legacy evidence omits the field entirely; malformed values are
            # rejected rather than silently stored.
            canonical_path_hash = ""
            if header.get("canonical_path_hash") is not None:
                canonical_path_hash = checked_digest(header["canonical_path_hash"])
            if header["result_checkpoint_sha256"] != checkpoint_sha:
                raise DispatchError("checkpoint does not match signed evidence")
            commitment = self.commitment_for(assignment.digest)
            if commitment is not None:
                if (bytes(commitment["account"]) != assignment.account
                        or str(commitment["checkpoint_sha256"]) != checkpoint_sha
                        or str(commitment["evidence_sha256"]) != evidence_sha):
                    raise DispatchConflict(
                        "result does not match the checkpoint commitment")
                # Commit-reveal: when delta_commitment was stored, verify the
                # reveal delay has elapsed and that the evidence delta matches.
                stored_dc = commitment["delta_commitment"] if commitment["delta_commitment"] else None
                if stored_dc is not None:
                    with self.node.store.read() as _hconn:
                        _hrow = _hconn.execute(
                            "SELECT height FROM node_state WHERE id = 1").fetchone()
                        current_height = 0 if _hrow is None else int(_hrow["height"])
                    committed_height = int(commitment["committed_height"])
                    if current_height - committed_height < self.reveal_delay_blocks:
                        # Not a permanent rejection: the reveal window simply
                        # has not opened yet.  Serve 429 + Retry-After so the
                        # worker retries after further blocks instead of
                        # treating the submission as rejected for good.
                        remaining = max(
                            1, self.reveal_delay_blocks
                            - (current_height - committed_height))
                        raise RateLimited(remaining, (
                            f"reveal window has not opened yet "
                            f"(committed at height {committed_height}, "
                            f"current height {current_height}, "
                            f"delay {self.reveal_delay_blocks} blocks); "
                            f"retry after ~{remaining} more blocks"))
                    submitted_delta = cached_delta
                    from . import audit as _audit
                    actual_dc = _audit.delta_digest(submitted_delta)
                    if actual_dc != stored_dc:
                        raise DispatchConflict(
                            "evidence delta does not match the committed delta digest")
            elif self.require_commitment:
                raise DispatchConflict("this coordinator requires a checkpoint commitment")
            elif self.trust_unsampled or self.trust_cross_backend:
                raise DispatchConflict(
                    "trusted operation requires a checkpoint commitment")
            # share/signed were constructed and verified before parse_evidence
            # above; nothing to redo here.
            # Duty-audit quota applies to NEW submissions only.  It runs after
            # the idempotent-resend branch below: a worker re-sending an
            # already-accepted result (its response was lost, or it is
            # recovering state) has already been counted, and blocking the
            # resend here would strand the receipt forever.
            # A response can be lost after NativeNode commits. Derive the same
            # receipt from that durable work row, even after a window is sealed.
            deferred_share = None
            deferred_receipt = None
            with self.node.store.read() as conn:
                existing = conn.execute("SELECT * FROM works WHERE task_id=?", (assignment.task_id,)).fetchone()
                if existing:
                    if (bytes(existing["account"]) != assignment.account or
                        existing["work_id"] != "wu-" + self._native_key(assignment) or
                        existing["result_digest"] != digest(evidence) or
                        existing["settlement_day"] != row["settlement_day"] or
                        existing["window_id"] != row["window_id"]):
                        raise DispatchConflict("a different result already occupies this work coordinate")
                    _existing_status = str(existing["status"])
                    if _existing_status == "reverted":
                        # The work at this coordinate was revoked (challenge
                        # loss / dispute revert).  Re-serving an accepted
                        # receipt here would tell the miner the work counted
                        # while the ledger reverted it — stats and settlement
                        # would disagree.  Refuse the resend instead.
                        raise DispatchConflict(
                            "work at this coordinate was reverted; "
                            "resubmission is not accepted")
                    self._put_object(self.runtime / "accepted", checkpoint_sha, checkpoint)
                    self._put_object(self.runtime / "accepted", digest(evidence), evidence)
                    # Recording opens its own transaction, so it cannot run inside
                    # the read block; defer it until the read is closed.
                    deferred_share = (signed.to_bytes(), existing["work_id"])
                    status = ("pending_review"
                              if str(existing["status"]) == "pending_review"
                              else "audited_pass")
                    deferred_receipt = self._receipt(existing, key, checkpoint_sha, status=status)
                _, registry = self.node._load(conn)
                if registry.account(assignment.account).public_key.to_bytes() != public.to_bytes():
                    raise DispatchAuthError("assignment key is no longer the registered account key")
                # A resend of an already-accepted result is allowed even after the
                # window is sealed; the receipt must still be derivable.
                if deferred_share is None and conn.execute(
                        "SELECT 1 FROM sealed_windows WHERE day=? AND window_id=?",
                        (row["settlement_day"], row["window_id"])).fetchone():
                    raise DispatchConflict("settlement window is sealed")
            if deferred_share is not None:
                share_bytes, work_id = deferred_share
                share_sha = digest(share_bytes)
                self._put_object(self.runtime / "accepted", share_sha, share_bytes)
                self.node.record_work_share(work_id, share_sha)
                return deferred_receipt
            # Duty-audit quota: check only for truly new submissions; the
            # resend branch above already returned.
            if self.audit_quota_ratio > 0:
                with self.node.store.read() as _qconn:
                    self._audit_quota_mod.require_quota(
                        _qconn, assignment.account,
                        ratio=self.audit_quota_ratio,
                        grace=self.audit_quota_grace)
            try:
                text_work.precheck_evidence(assignment, evidence)
            except text_work.TextWorkError as exc:
                raise DispatchError(f"result failed cheap pre-check: {exc}") from exc
            sample_nonce = secrets.token_bytes(32)
            sampling_seed = hashlib.sha256(
                b"YUKI/audit-sample/v1|"
                + bytes.fromhex(assignment.digest)
                + bytes.fromhex(digest(evidence))
                + bytes.fromhex(checkpoint_sha)
                + sample_nonce
            ).hexdigest()
            sampled = would_sample(sampling_seed, self.audit_rate)
            if self.trust_unsampled and not sampled:
                # Trust mode: the commitment, signature, shape and digest checks above
                # are the whole audit.  Store the work as audited so it can settle, but
                # keep evidence/checkpoint/share so a challenge can replay it later.
                result = self.node.record_pending_review_work(
                    assignment, evidence_bytes=evidence, signed_share=signed,
                    public_key=public, settlement_day=row["settlement_day"],
                    window_id=row["window_id"], reason="trusted sample skip",
                    trusted=True)
                result = dict(result)
                result["sampled"] = False
                result["sampling_seed"] = sampling_seed
                result["sampling_nonce"] = sample_nonce.hex()
                result["audit"] = {
                    "passed": False,
                    "reason": "trusted sample skip: replay not run",
                    "stats": {},
                }
                _log_audit_stats(self.runtime, result)
                archive = self.runtime / "accepted"
                self._put_object(archive, checkpoint_sha, checkpoint)
                self._put_object(archive, digest(evidence), evidence)
                share_bytes = signed.to_bytes()
                share_sha = digest(share_bytes)
                self._put_object(archive, share_sha, share_bytes)
                self.node.record_work_share(result["work"]["work_id"], share_sha)
                if canonical_path_hash:
                    with self.node.store.transaction() as _cph_conn:
                        _cph_conn.execute(
                            "UPDATE works SET canonical_path_hash = ? "
                            "WHERE work_id = ? AND canonical_path_hash IS NULL",
                            (canonical_path_hash, result["work"]["work_id"]))
                # A trusted unsampled skip is still an accepted training
                # submission for duty-audit quota purposes; without this the
                # account's train_count silently stops advancing whenever the
                # trust mode is enabled.
                if self.audit_quota_ratio > 0:
                    with self.node.store.transaction() as _qconn:
                        self._audit_quota_mod.record_train(_qconn, assignment.account)
                return self._receipt(result["work"], key, checkpoint_sha,
                                     status="audited_pass")
            if self.audit_budget_seconds and not self.audit_budget_remaining(assignment.account):
                raise DispatchConflict(
                    "audit budget exhausted for this account in this epoch")
            run = self.runtime / "submissions" / uuid.uuid4().hex
            run.mkdir(parents=True)
            try:
                checkpoint_path = run / "worker.pt"
                atomic_blob(checkpoint_path, checkpoint)
                atomic_blob(run / "evidence.bin", evidence)
                # Cached inputs are rehashed after any filesystem changes.
                self.input_blob(row["baseline_sha"])
                self.input_blob(row["corpus_sha"])
                replay_started = time.monotonic()
                try:
                    result = self.node.submit_text_work_result(assignment,
                        baseline_path=self.objects / row["baseline_sha"], corpus_path=self.objects / row["corpus_sha"],
                        evidence_bytes=evidence, signed_share=signed, public_key=public,
                        auditor_dir=run / "auditor", settlement_day=row["settlement_day"],
                        window_id=row["window_id"], result_checkpoint_path=checkpoint_path)
                    # Persist auditor leaf data for Merkle bisection fast-path.
                    _auditor_leaves = result.get("auditor_leaf_data") or []
                    if _auditor_leaves:
                        from .text_work import serialise_leaf_data as _serialise_leaves
                        _leaf_bytes = _serialise_leaves(_auditor_leaves)
                        _leaf_sha = digest(_leaf_bytes)
                        self._put_object(self.runtime / "accepted", _leaf_sha, _leaf_bytes)
                except text_work.BackendMismatch as exc:
                    # Honest work, wrong auditor.  By default store it for a later
                    # replay.  In an explicit cross-backend trust experiment, accept
                    # it as trusted (never as a replay verdict).
                    result = self.node.record_pending_review_work(
                        assignment, evidence_bytes=evidence, signed_share=signed,
                        public_key=public, settlement_day=row["settlement_day"],
                        window_id=row["window_id"], reason=str(exc),
                        trusted=self.trust_cross_backend)
                    if self.trust_cross_backend:
                        result["trusted"] = True
                result = dict(result)
                result["sampled"] = sampled
                result["sampling_seed"] = sampling_seed
                result["sampling_nonce"] = sample_nonce.hex()
                _log_audit_stats(self.runtime, result)
                archive = self.runtime / "accepted"
                self._put_object(archive, checkpoint_sha, checkpoint)
                self._put_object(archive, digest(evidence), evidence)
                # A challenge must be able to replay this later; the signed share is
                # the piece that cannot be reconstructed from anything else.
                share_bytes = signed.to_bytes()
                share_sha = digest(share_bytes)
                self._put_object(archive, share_sha, share_bytes)
                self.node.record_work_share(result["work"]["work_id"], share_sha)
                if canonical_path_hash:
                    with self.node.store.transaction() as _cph_conn:
                        _cph_conn.execute(
                            "UPDATE works SET canonical_path_hash = ? "
                            "WHERE work_id = ? AND canonical_path_hash IS NULL",
                            (canonical_path_hash, result["work"]["work_id"]))
                status = ("pending_review"
                          if str(result["work"].get("status")) == "pending_review"
                          else "audited_pass")
                # Count training submission for quota tracking
                if self.audit_quota_ratio > 0:
                    with self.node.store.transaction() as _qconn:
                        self._audit_quota_mod.record_train(_qconn, assignment.account)
                return self._receipt(result["work"], key, checkpoint_sha, status=status)
            finally:
                if 'replay_started' in locals():
                    self.charge_audit(assignment.account, time.monotonic() - replay_started)
                target = run.resolve()
                if target.parent != (self.runtime / "submissions").resolve() or len(target.name) != 32:
                    raise DispatchError("unexpected cleanup path")
                shutil.rmtree(target)


    def _accepted_blob(self, sha):
        """Read one accepted object and verify it, independent of the input cache."""
        checked_digest(sha)
        path = self.runtime / "accepted" / sha
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise DispatchError(f"accepted object {sha[:12]}... is unavailable") from exc
        if digest(data) != sha:
            raise DispatchError("accepted object failed integrity check")
        return data

    def challenge_allowed(self, work_id, challenger):
        """Check if a challenge is allowed before replay. Read-only checks.

        Raises DispatchError if challenge should be refused.
        """
        if not isinstance(work_id, str) or not work_id.strip():
            raise DispatchError("challenge requires a work id")
        if self.node.is_banned(bytes(challenger)):
            raise DispatchConflict("account is banned from challenging")
        with self.node.store.read() as conn:
            # Check if this challenger already challenged this work
            existing = conn.execute(
                "SELECT 1 FROM challenges WHERE work_id = ? AND challenger = ?",
                (work_id, bytes(challenger))
            ).fetchone()
            if existing is not None:
                raise DispatchConflict("this challenger already challenged this work")

            work = conn.execute("SELECT * FROM works WHERE work_id = ?", (work_id,)).fetchone()
            if work is None:
                raise DispatchError("unknown work")
            _, registry = self.node._load(conn)
            if not registry.exists(bytes(challenger)):
                raise DispatchConflict("challenger is not registered")
            if registry.is_revoked(bytes(challenger)):
                raise DispatchConflict("challenger account is revoked")
            # Each challenge buys a full replay.  The per-(work, challenger) unique
            # row stops repeats on one work, but an account could walk through new
            # work ids; cap how many it may buy per day.
            from .chain import epoch_for_height, epoch_start_height

            height_row = conn.execute(
                "SELECT height FROM node_state WHERE id = 1").fetchone()
            height = 0 if height_row is None else int(height_row["height"])
            epoch_start = epoch_start_height(epoch_for_height(height))
            used = conn.execute(
                "SELECT COUNT(*) FROM challenges WHERE challenger = ? AND created_height >= ?",
                (bytes(challenger), epoch_start)).fetchone()[0]
            if used >= self.challenges_per_day:
                raise DispatchConflict(
                    f"daily challenge limit reached ({self.challenges_per_day} per day)")
            accepted = conn.execute(
                "SELECT COUNT(*) FROM works WHERE account = ? "
                "AND status IN ('audited', 'confirmed')", (bytes(challenger),)
            ).fetchone()[0]
            if int(accepted) < 20 and used >= self.new_challenges_per_day:
                raise DispatchConflict(
                    f"new accounts may file {self.new_challenges_per_day} challenge(s) per epoch")
            if self.challenge_ban_after:
                false_challenges = conn.execute(
                    "SELECT COUNT(*) FROM challenges WHERE challenger = ? "
                    "AND verdict = 'upheld'", (bytes(challenger),)).fetchone()[0]
                if false_challenges >= self.challenge_ban_after:
                    raise DispatchConflict(
                        f"challenger banned after {false_challenges} false challenges")
            if self.audit_budget_seconds and not self.audit_budget_remaining(challenger):
                raise DispatchConflict("audit budget exhausted for this account in this epoch")
            accepted_height = int(work["accepted_height"])
            deadline = accepted_height + CHALLENGE_WINDOW_BLOCKS
            if height > deadline:
                raise DispatchConflict(
                    f"challenge window closed: work accepted at height "
                    f"{accepted_height}, deadline {deadline}, current {height}")
            if str(work["status"]) == "pending_review":
                raise DispatchConflict(
                    "work is pending review: this coordinator cannot replay its backend, "
                    "so a challenge cannot settle it either")

            # Check if work already has a reward (sealed or confirmed)
            reward = conn.execute("SELECT 1 FROM rewards WHERE work_id = ?", (work_id,)).fetchone()
            if reward is not None:
                raise DispatchConflict("work already has a reward; too late to challenge")

            # Check if work's settlement window is already sealed
            sealed = conn.execute(
                "SELECT 1 FROM sealed_windows WHERE day = ? AND window_id = ? AND pool = ? "
                "AND status = 'sealed'",
                (int(work["settlement_day"]), str(work["window_id"]), str(work["pool"]))
            ).fetchone()
            if sealed is not None:
                raise DispatchConflict("work's settlement window is already sealed; too late to challenge")

    def challenge(self, work_id, challenger, *, rtol=1e-7, atol=1e-9):
        """Replay an accepted work from stored state and report whether it holds.

        This is the read side of a dispute: it needs the signed share that settled
        the work, the evidence and the checkpoint, all of which are now persisted.
        It deliberately does not move money: no bond is taken, and a false challenge is
        handled by the daily cap and the ban threshold.

        Uses a 'pending' row to reserve the challenge slot before replay, preventing
        concurrent duplicate challenges. The pending row is updated to the final
        verdict, or deleted if replay fails.
        """
        if not isinstance(work_id, str) or not work_id.strip():
            raise DispatchError("challenge requires a work id")

        # Reserve the challenge slot with a pending row, and re-check sealed/reward
        # status in the same transaction to close the TOCTOU window
        try:
            with self.node.store.transaction() as conn:
                state = conn.execute("SELECT height FROM node_state WHERE id = 1").fetchone()

                # Re-check in transaction: work may have been sealed or rewarded
                # between challenge_allowed() pre-check and this INSERT
                work = conn.execute("SELECT * FROM works WHERE work_id = ?", (work_id,)).fetchone()
                if work is None:
                    raise DispatchError("unknown work")

                reward = conn.execute("SELECT 1 FROM rewards WHERE work_id = ?", (work_id,)).fetchone()
                if reward is not None:
                    raise DispatchConflict("work already has a reward; too late to challenge")

                sealed = conn.execute(
                    "SELECT 1 FROM sealed_windows WHERE day = ? AND window_id = ? "
                    "AND pool = ? AND status = 'sealed'",
                    (int(work["settlement_day"]), str(work["window_id"]), str(work["pool"]))
                ).fetchone()
                if sealed is not None:
                    raise DispatchConflict("work's settlement window is already sealed; too late to challenge")

                # Re-check the quotas inside the write transaction.  The read-only
                # pre-check is only a fast path; two concurrent challenges could
                # otherwise both pass it and then both insert.
                from .chain import epoch_for_height, epoch_start_height
                height = int(state["height"])
                epoch_start = epoch_start_height(epoch_for_height(height))
                used = conn.execute(
                    "SELECT COUNT(*) FROM challenges WHERE challenger = ? "
                    "AND created_height >= ?", (bytes(challenger), epoch_start)
                ).fetchone()[0]
                if used >= self.challenges_per_day:
                    raise DispatchConflict(
                        f"daily challenge limit reached ({self.challenges_per_day} per day)")
                accepted = conn.execute(
                    "SELECT COUNT(*) FROM works WHERE account = ? "
                    "AND status IN ('audited', 'confirmed')", (bytes(challenger),)
                ).fetchone()[0]
                if int(accepted) < 20 and used >= self.new_challenges_per_day:
                    raise DispatchConflict(
                        f"new accounts may file {self.new_challenges_per_day} challenge(s) per epoch")
                if self.challenge_ban_after:
                    false_challenges = conn.execute(
                        "SELECT COUNT(*) FROM challenges WHERE challenger = ? "
                        "AND verdict = 'upheld'", (bytes(challenger),)
                    ).fetchone()[0]
                    if false_challenges >= self.challenge_ban_after:
                        raise DispatchConflict(
                            f"challenger banned after {false_challenges} false challenges")
                if self.audit_budget_seconds:
                    used_seconds = conn.execute(
                        "SELECT seconds FROM audit_usage WHERE account = ? AND epoch = ?",
                        (bytes(challenger), epoch_for_height(height))).fetchone()
                    if used_seconds is not None and float(used_seconds["seconds"]) >= self.audit_budget_seconds:
                        raise DispatchConflict("audit budget exhausted for this account in this epoch")
                if str(work["status"]) == "pending_review":
                    raise DispatchConflict(
                        "work is pending review: this coordinator cannot replay its backend")
                deadline = int(work["accepted_height"]) + CHALLENGE_WINDOW_BLOCKS
                if height > deadline:
                    raise DispatchConflict(
                        f"challenge window closed: work accepted at height "
                        f"{work['accepted_height']}, deadline {deadline}, current {height}")

                # Now insert pending - UNIQUE constraint enforces no concurrent duplicates
                conn.execute(
                    "INSERT INTO challenges(work_id, challenger, verdict, created_height) "
                    "VALUES(?, ?, 'pending', ?)",
                    (work_id, bytes(challenger), int(state["height"]))
                )
        except sqlite3.IntegrityError as exc:
            raise DispatchConflict("this challenger already challenged this work") from exc

        try:
            # Load work metadata and replay inputs
            with self.node.store.read() as conn:
                work = conn.execute("SELECT * FROM works WHERE work_id = ?", (work_id,)).fetchone()
                if work is None:
                    raise DispatchError("unknown work")

                task = conn.execute(
                    "SELECT * FROM text_dispatch_tasks WHERE task_id = ?", (str(work["task_id"]),)
                ).fetchone()
                if task is None:
                    raise DispatchError("work has no registered assignment")
                assignment = assignment_from_dict(json.loads(task["descriptor"]))
                # Verify with the key the task was registered under, not the account's
                # current key: rotating after submission must not make a challenge
                # impossible (and thereby let a worker escape one).
                public = HybridPublicKey.from_bytes(bytes.fromhex(str(task["public_key"])))
                share_row = conn.execute(
                    "SELECT share_digest FROM work_shares WHERE work_id = ?", (work_id,)
                ).fetchone()
            if share_row is None:
                raise DispatchError("this work has no recorded share and cannot be replayed")
            signed = SignedShare.from_bytes(self._accepted_blob(str(share_row["share_digest"])))
            evidence = self._accepted_blob(str(work["result_digest"]))
            header, _ = text_work.parse_evidence(evidence)
            checkpoint_sha = str(header.get("result_checkpoint_sha256", ""))
            checkpoint = self._accepted_blob(checkpoint_sha)
            baseline = self.input_blob(str(task["baseline_sha"]))
            corpus = self.input_blob(str(task["corpus_sha"]))

            run = self.runtime / "submissions" / uuid.uuid4().hex
            run.mkdir(parents=True)
            try:
                checkpoint_path = run / "worker.pt"
                atomic_blob(checkpoint_path, checkpoint)
                baseline_path = run / "baseline.pt"
                atomic_blob(baseline_path, baseline)
                corpus_path = run / "corpus.txt"
                atomic_blob(corpus_path, corpus)
                # --- Merkle root fast-path ----------------------------------
                # If the evidence declares a step_merkle_root, check whether the
                # stored auditor root (from the initial submit replay) already
                # matches.  If it does, the work is correct without a re-replay.
                worker_root_hex = str(header.get("step_merkle_root", ""))
                _leaf_digest = None
                with self.node.store.read() as _rc:
                    _lrow = _rc.execute(
                        "SELECT step_leaf_digest FROM works WHERE work_id = ?",
                        (work_id,)
                    ).fetchone()
                    if _lrow:
                        _leaf_digest = (_lrow["step_leaf_digest"]
                                        if _lrow["step_leaf_digest"] else None)
                if worker_root_hex and _leaf_digest:
                    from .text_work import deserialise_leaf_data
                    from . import merkle as _merkle
                    try:
                        _raw = self._accepted_blob(_leaf_digest)
                        _leaves = deserialise_leaf_data(_raw)
                        _hashes = [_merkle.leaf_hash(ld) for ld in _leaves]
                        _auditor_root = _merkle.root(_hashes).hex()
                        if _auditor_root == worker_root_hex:
                            # Roots match: the initial audit already proved every
                            # step was deterministically correct.  Return upheld
                            # without re-running the expensive replay.
                            with self.node.store.transaction() as conn:
                                conn.execute(
                                    "UPDATE challenges SET verdict = 'upheld' "
                                    "WHERE work_id = ? AND challenger = ?",
                                    (work_id, bytes(challenger))
                                )
                            return {
                                "work_id": work_id,
                                "challenger": bytes(challenger).hex(),
                                "weight": str(work["weight"]),
                                "passed": True,
                                "reason": "step_root_match: auditor root verified at submit time",
                                "stats": {"bisection": "fast_path"},
                            }
                    except Exception:  # noqa: BLE001
                        pass  # fall through to full replay on any error
                # --- end fast-path ------------------------------------------
                verdict = text_work.audit_worker_result(
                    assignment, evidence_bytes=evidence, signed_share=signed, public_key=public,
                    baseline_path=baseline_path, corpus_path=corpus_path,
                    auditor_dir=run / "auditor", result_checkpoint_path=checkpoint_path,
                    rtol=rtol, atol=atol)

                # Update pending to final verdict
                verdict_status = "upheld" if verdict.passed else "mismatch"
                with self.node.store.transaction() as conn:
                    conn.execute(
                        "UPDATE challenges SET verdict = ? WHERE work_id = ? AND challenger = ?",
                        (verdict_status, work_id, bytes(challenger))
                    )

                return {"work_id": work_id, "challenger": bytes(challenger).hex(),
                        "weight": str(work["weight"]),
                        "passed": bool(verdict.passed), "reason": verdict.reason,
                        "stats": verdict.stats}
            finally:
                target = run.resolve()
                if target.parent == (self.runtime / "submissions").resolve() and len(target.name) == 32:
                    shutil.rmtree(target)
        except Exception:
            # Replay failed: delete the pending row to allow retry
            try:
                with self.node.store.transaction() as conn:
                    conn.execute(
                        "DELETE FROM challenges WHERE work_id = ? AND challenger = ? AND verdict = 'pending'",
                        (work_id, bytes(challenger))
                    )
            except Exception as cleanup_exc:
                # Deletion failed: log to stderr but don't mask the original error
                import sys
                print(f"CRITICAL: failed to clean up pending challenge row for {work_id}: {cleanup_exc}",
                      file=sys.stderr, flush=True)
            raise

    @staticmethod
    def _receipt(work, assignment_digest, checkpoint_sha, status="audited_pass"):
        return {"status": status, "work_id": work["work_id"], "weight": str(work["weight"]),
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

    def _too_many(self, retry_after, message):
        """429 without reading any request body; the connection is closed."""
        self.close_connection = True
        data = json.dumps({"error": message}).encode()
        self.send_response(429)
        self.send_header("Retry-After", str(max(1, math.ceil(retry_after))))
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _admit(self, limiter, key):
        wait = limiter.check(key)
        if wait <= 0:
            return True
        self._too_many(wait, "rate limit exceeded")
        return False

    def _reject_unread(self, code, message):
        """Reply while the request body is still unread: never keep-alive."""
        self.close_connection = True
        self.reply({"error": message}, code)

    def do_GET(self):
        limits = self.server.limits
        if not self._admit(limits.ip, _real_client_ip(
                self.headers, self.client_address[0],
                getattr(self.server, "trusted_proxies", None))):
            return
        coordinator = self.server.coordinator
        if self.path == "/runtime":
            if not self._lan_token_ok():
                return
            # Operability: what this coordinator is actually doing, without
            # exposing anything secret.  Kept on the dispatch server because these
            # are its settings, not the chain's.
            meta = {}
            with coordinator.node.store.read() as conn:
                for key in ("schema_version", "network", "mode"):
                    row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
                    meta[key] = None if row is None else str(row["value"])
            return self.reply({
                "schema_version": meta["schema_version"],
                "network": meta["network"],
                "mode": meta["mode"],
                "audit_rate": coordinator.audit_rate,
                "audit_parallel": coordinator.audit_parallel,
                "result_slots": coordinator.result_slot_count,
                "require_result_auth": bool(self.server.require_result_auth),
                # The backend this coordinator can replay on.  A worker checks it
                # before training so a GPU result is never produced for an auditor
                # that could not judge it.
                "backend": text_lm.backend_fingerprint(None),
            })
        if self.path.split("?")[0] == "/bonds":
            if not self._lan_token_ok():
                return
            # Read-only view of the bond ledger; a status filter is enough for an
            # operator and keeps the surface small.
            query = urlsplit(self.path).query
            status = None
            for pair in query.split("&") if query else []:
                key, _, value = pair.partition("=")
                if key == "status" and value in ("locked", "released", "slashed"):
                    status = value
            rows = coordinator.node.bonds(status=status)
            total = sum((Decimal(row["amount"]) for row in rows if row["status"] == "locked"),
                        Decimal(0))
            return self.reply({"bonds": rows, "locked_total": units.format_amount(total)})
        if self.path == "/mining/job":
            try:
                return self.reply(coordinator.mining_job(self.headers, admit=limits.admit_account))
            except RateLimited as exc:
                return self._too_many(exc.retry_after, str(exc))
            except (ValueError, LookupError, TypeError) as exc:
                return self.reply({"error": str(exc)}, 400)
        if self.path == "/text-audit-job":
            try:
                return self.reply(coordinator.audit_job(self.headers))
            except RateLimited as exc:
                return self._too_many(exc.retry_after, str(exc))
            except (ValueError, LookupError, TypeError) as exc:
                return self.reply({"error": str(exc)}, 400)
        if self.path.startswith("/text-audit-payload/"):
            try:
                work_id = urlsplit(self.path).path.rstrip("/").rsplit("/", 1)[-1]
                if not work_id or len(work_id) > 128:
                    return self.reply({"error": "invalid work id"}, 400)
                return self.reply(coordinator.audit_payload(self.headers, work_id))
            except RateLimited as exc:
                return self._too_many(exc.retry_after, str(exc))
            except (LookupError, FileNotFoundError):
                return self.reply({"error": "not found"}, 404)
            except ValueError as exc:
                return self.reply({"error": str(exc)}, 400)
        if self.path.startswith("/text-bisect-step"):
            # Require a signed account header trio before serving step data.
            # Unauthenticated access to the bisect endpoint would let anyone
            # enumerate auditor leaf hashes without registering.
            try:
                _bsacct = bytes.fromhex(self.headers.get("X-Yuki-Account", ""))
                _bsstamp = int(self.headers.get("X-Yuki-Time", "0"))
                _bssig = HybridSignature.from_bytes(
                    bytes.fromhex(self.headers.get("X-Yuki-Signature", "")))
            except (TypeError, ValueError):
                return self.reply(
                    {"error": "missing or invalid bisect-step authorization"}, 401)
            if abs(int(time.time()) - _bsstamp) > MAX_CLOCK_SKEW:
                return self.reply({"error": "expired bisect-step authorization"}, 401)
            try:
                with coordinator.node.store.read() as _bsconn:
                    _, _bsreg = coordinator.node._load(_bsconn)
                    if _bsreg.is_revoked(_bsacct):
                        return self.reply({"error": "account is revoked"}, 403)
                    _bspub = _bsreg.account(_bsacct).public_key
                from .crypto.hybrid import verify as _bsverify
                _bsverify(_bspub,
                          mining_message(urlsplit(self.path).path, _bsacct, _bsstamp),
                          _bssig, ctx=MINING_CONTEXT)
            except (ValueError, LookupError) as exc:
                return self.reply(
                    {"error": f"bisect-step authorization failed: {exc}"}, 401)
            # Per-account rate limit: prevents unauthenticated enumeration
            # of step leaf hashes via repeated authenticated requests.
            if not self._admit(self.server.limits.account, _bsacct.hex()):
                return
            try:
                return self._get_bisect_step()
            except RateLimited as exc:
                return self._too_many(exc.retry_after, str(exc))
            except (LookupError, FileNotFoundError):
                return self.reply({"error": "not found"}, 404)
            except ValueError as exc:
                return self.reply({"error": str(exc)}, 400)
        parts = urlsplit(self.path).path.strip("/").split("/")
        if len(parts) != 2 or parts[0] not in ("text-task", "text-input"):
            if self._lan_token_ok():
                super().do_GET()
            return
        try:
            if self.headers.get("X-Yuki-Audit-Work"):
                # Peer-auditor read path: signature under AUDIT_READ_CONTEXT
                # bound to this work_id, valid only for the granted work's own
                # task descriptor and input blobs (authorize_audit_read checks
                # the path against the assignment before returning).
                account = coordinator.authorize_audit_read(
                    urlsplit(self.path).path, self.headers)
            else:
                account = coordinator.authorize_read(urlsplit(self.path).path, self.headers)
            limits.admit_account(account)
            if parts[0] == "text-task":
                return self.reply(coordinator.task(parts[1]))
            # External object store offload: redirect authorized miners to the
            # object URL so bulk payload traffic bypasses this coordinator.
            # Only redirect when the object has been confirmed uploaded; fall
            # back to local serving if the upload failed or hasn't happened yet.
            sha = parts[1]
            if coordinator.object_store_url and sha in coordinator._uploaded_objects:
                target = f"{coordinator.object_store_url}/{sha}"
                self.send_response(302)
                self.send_header("Location", target)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            data = coordinator.input_blob(parts[1])
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except RateLimited as exc:
            self._too_many(exc.retry_after, str(exc))
        except (LookupError, FileNotFoundError):
            self.reply({"error": "not found"}, 404)
        except ValueError as exc:
            self.reply({"error": str(exc)}, 400)

    def do_POST(self):
        limits = self.server.limits
        client = _real_client_ip(
            self.headers, self.client_address[0],
            getattr(self.server, "trusted_proxies", None))
        if not self._admit(limits.ip, client):
            return
        if self.path == "/challenge":
            return self._post_challenge()
        if self.path == "/text-commit":
            return self._post_commit()
        if self.path == "/promote-pending":
            if not self._lan_token_ok():
                return
            return self._post_promote()
        if self.path == "/text-audit-verdict":
            return self._post_audit_verdict()
        if self.path != "/text-result":
            if self._lan_token_ok():
                if self.path == "/register" and not self._admit(limits.register, client):
                    return
                super().do_POST()
            return
        self._post_result()


    def _promote_pending(self):
        """Replay stored pending work and promote whatever this backend can audit.

        A work waits here because the coordinator that accepted it could not run its
        backend.  This sweep is the other half of that contract: run it on a node that
        shares the worker's fingerprint and the work becomes settleable.  A mismatch
        is reported as skipped, never as a failure - the worker did nothing wrong.
        """
        coordinator = self.server.coordinator
        runtime = coordinator.runtime
        # On mainnet the CPU referee is disabled: GPU evidence cannot be
        # attested by a CPU-only replay and must wait for a matching-backend
        # auditor.  Passing cpu_referee=False prevents the promote sweep
        # from silently promoting work via the cross-backend tolerance path.
        _is_mainnet = getattr(coordinator.node, "network", None) == "yuki-mainnet"
        with coordinator.node.store.read() as conn:
            rows = conn.execute(
                "SELECT work_id, task_id, result_digest FROM works "
                "WHERE status = 'pending_review' ORDER BY work_id").fetchall()
        promoted, skipped, failed = [], [], []
        for row in rows:
            work_id = str(row["work_id"])
            run = runtime / "submissions" / uuid.uuid4().hex
            run.mkdir(parents=True, exist_ok=True)
            try:
                with coordinator.node.store.read() as conn:
                    task = conn.execute(
                        "SELECT * FROM text_dispatch_tasks WHERE task_id = ?",
                        (str(row["task_id"]),)).fetchone()
                    share_row = conn.execute(
                        "SELECT share_digest FROM work_shares WHERE work_id = ?",
                        (work_id,)).fetchone()
                if task is None or share_row is None:
                    raise DispatchError("pending work has no stored descriptor or share")
                assignment = assignment_from_dict(json.loads(task["descriptor"]))
                public = HybridPublicKey.from_bytes(bytes.fromhex(str(task["public_key"])))
                signed = SignedShare.from_bytes(
                    coordinator._accepted_blob(str(share_row["share_digest"])))
                evidence = coordinator._accepted_blob(str(row["result_digest"]))
                header, _ = text_work.parse_evidence(evidence)
                checkpoint_sha = str(header.get("result_checkpoint_sha256", ""))
                checkpoint = coordinator._accepted_blob(checkpoint_sha)
                baseline = coordinator.input_blob(str(task["baseline_sha"]))
                corpus = coordinator.input_blob(str(task["corpus_sha"]))
                checkpoint_path = run / "worker.pt"
                atomic_blob(checkpoint_path, checkpoint)
                baseline_path = run / "baseline.pt"
                atomic_blob(baseline_path, baseline)
                corpus_path = run / "corpus.txt"
                atomic_blob(corpus_path, corpus)
                outcome = coordinator.node.promote_pending_review_work(
                    work_id, assignment=assignment, evidence_bytes=evidence,
                    signed_share=signed, public_key=public,
                    baseline_path=baseline_path, corpus_path=corpus_path,
                    auditor_dir=run / "auditor",
                    result_checkpoint_path=checkpoint_path,
                    cpu_referee=(not _is_mainnet))
                if outcome.get("promoted"):
                    promoted.append({
                        "work_id": work_id,
                        "referee": bool(outcome.get("referee", False)),
                        "audit": outcome.get("audit"),
                    })
                else:
                    skipped.append({"work_id": work_id,
                                    "reason": str(outcome.get("reason", "not promoted"))})
            except text_work.BackendMismatch as exc:
                # cpu_referee=True is the default for testnet; on mainnet
                # cpu_referee=False is passed so BackendMismatch propagates
                # here instead of being retried — the work stays pending.
                skipped.append({"work_id": work_id,
                                 "reason": f"cpu_referee unavailable: {exc}"[:200]})
            except Exception as exc:  # noqa: BLE001 - one bad work must not stop the sweep
                failed.append({"work_id": work_id, "reason": str(exc)[:200]})
            finally:
                shutil.rmtree(run, ignore_errors=True)
        return self.reply({"scanned": len(rows), "promoted": promoted,
                           "skipped": skipped, "failed": failed})

    def _get_bisect_step(self):
        """GET /text-bisect-step?work_id=X&lo=L&hi=H

        Returns the Merkle sub-root of the auditor's stored leaf range [lo, hi]
        (inclusive, 0-based).  Challengers use this to bisect the first diverging
        step in O(log K) round trips instead of re-running the full replay.

        Response: {"work_id": str, "lo": int, "hi": int,
                   "sub_root": "<hex>", "total_steps": int}
        """
        from urllib.parse import parse_qs
        from . import merkle as _merkle
        from .text_work import deserialise_leaf_data

        coordinator = self.server.coordinator
        qs = parse_qs(urlsplit(self.path).query)

        def _one(key):
            vals = qs.get(key)
            if not vals:
                raise ValueError(f"missing query parameter: {key}")
            return vals[0]

        work_id = _one("work_id")
        lo = int(_one("lo"))
        hi = int(_one("hi"))
        if lo < 0 or hi < lo:
            raise ValueError("lo and hi must satisfy 0 <= lo <= hi")

        with coordinator.node.store.read() as conn:
            row = conn.execute(
                "SELECT step_leaf_digest FROM works WHERE work_id = ?",
                (work_id,)
            ).fetchone()
        if row is None:
            raise LookupError(f"unknown work: {work_id}")
        leaf_digest = row["step_leaf_digest"] if row["step_leaf_digest"] else None
        if not leaf_digest:
            raise LookupError("no step leaf data stored for this work")

        raw = coordinator._accepted_blob(leaf_digest)
        leaves = deserialise_leaf_data(raw)
        total = len(leaves)
        if hi >= total:
            raise ValueError(
                f"hi={hi} is out of range for {total} steps (0-based)")

        hashes = [_merkle.leaf_hash(ld) for ld in leaves[lo: hi + 1]]
        sub_root = _merkle.root(hashes).hex()

        self.reply({
            "work_id": work_id,
            "lo": lo,
            "hi": hi,
            "sub_root": sub_root,
            "total_steps": total,
        })

    def _post_challenge(self):
        """A registered account disputes one accepted work.

        No bond is taken.  The replay decides the verdict; a false challenge counts
        toward the per-account ban threshold, and the daily cap bounds how many
        replays one account can request.
        """
        if self.headers.get("Transfer-Encoding"):
            return self._reject_unread(400, "transfer encoding not supported")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except (TypeError, ValueError):
            length = -1
        if length <= 0 or length > 64 * 1024:
            return self._reject_unread(400, "challenge body size is out of range")
        try:
            account = bytes.fromhex(self.headers.get("X-Yuki-Account", ""))
            stamp = int(self.headers.get("X-Yuki-Time", ""))
            signature = HybridSignature.from_bytes(bytes.fromhex(self.headers.get("X-Yuki-Signature", "")))
        except (TypeError, ValueError):
            return self._reject_unread(401, "missing or invalid challenge authorization")
        if abs(int(time.time()) - stamp) > MAX_CLOCK_SKEW:
            return self._reject_unread(401, "expired challenge authorization")
        try:
            raw = self._read_body(length)
            work_id = str(json.loads(raw)["work_id"])
        except (ValueError, KeyError, TypeError):
            return self.reply({"error": "challenge body must carry a work id"}, 400)

        coordinator = self.server.coordinator
        with coordinator.node.store.read() as conn:
            row = conn.execute("SELECT * FROM works WHERE work_id = ?", (work_id,)).fetchone()
            if row is None:
                return self.reply({"error": "unknown work"}, 404)
            _, registry = coordinator.node._load(conn)
            if not registry.exists(account):
                return self.reply({"error": "challenger is not registered"}, 401)
            if registry.is_revoked(account):
                return self.reply({"error": "challenger account is revoked"}, 403)
            public = registry.account(account).public_key
        from .crypto.hybrid import verify
        try:
            verify(public, challenge_message(work_id, stamp), signature, ctx=CHALLENGE_CONTEXT)
        except ValueError:
            return self.reply({"error": "challenge signature does not match the account key"}, 401)
        if not self._admit(self.server.limits.account, account.hex()):
            return
        slots = self.server.coordinator.challenge_slots
        if not slots.acquire(blocking=False):
            return self._too_many(5, "too many concurrent challenges")
        try:
            return self._challenge_authenticated(coordinator, account, work_id)
        finally:
            slots.release()

    def _record_false_challenge(self, coordinator, account):
        with coordinator.node.store.read() as conn:
            count = conn.execute(
                "SELECT COUNT(*) FROM challenges WHERE challenger = ? "
                "AND verdict = 'upheld'", (bytes(account),)).fetchone()[0]
        if coordinator.challenge_ban_after and count >= coordinator.challenge_ban_after:
            try:
                coordinator.node.ban_account(account, "repeated false challenges")
            except Exception:
                pass

    def _challenge_authenticated(self, coordinator, account, work_id):
        # One in-flight challenge per account makes the budget check and its
        # later charge atomic with respect to another challenge from that account.
        with coordinator.challenge_lock(account):
            return self._challenge_authenticated_locked(coordinator, account, work_id)

    def _challenge_authenticated_locked(self, coordinator, account, work_id):
        # Pre-check before replay: cheap read-only validations.
        try:
            coordinator.challenge_allowed(work_id, account)
        except DispatchConflict as exc:
            return self.reply({"error": str(exc)}, 409)
        except Exception as exc:  # noqa: BLE001 - other pre-check failures are client errors
            return self.reply({"error": str(exc)}, 400)

        challenge_started = time.monotonic()
        try:
            verdict = coordinator.challenge(work_id, account)
        except DispatchConflict as exc:
            return self.reply({"error": str(exc)}, 409)
        except Exception as exc:  # noqa: BLE001 - replay failure is not the caller's fault
            return self.reply({"error": str(exc)}, 500)
        finally:
            coordinator.charge_audit(account, time.monotonic() - challenge_started)

        if verdict["passed"]:
            self._record_false_challenge(coordinator, account)
            return self.reply({"status": "upheld", "verdict": verdict})

        # The work failed replay: withdraw the reward while it is still pending.
        punished, detail = False, None
        for attempt in (coordinator.node.revert_work, coordinator.node.revert_pending_reward):
            try:
                detail = attempt(work_id)
                punished = True
                break
            except Exception as exc:  # noqa: BLE001 - report why no penalty was applied
                detail = str(exc)
        return self.reply({"status": "mismatch", "punished": punished,
                           "penalty": detail, "verdict": verdict})

    def _post_commit(self):
        """Record the checkpoint and evidence digests before the result upload.

        The commitment is signed by the worker key and binds the assignment to one
        checkpoint/evidence pair.  It does not prove the training, but it stops a worker
        from committing after seeing the audit result or swapping in a different
        checkpoint, and it lets the coordinator reject a mismatched result cheaply.
        """
        if self.headers.get("Transfer-Encoding"):
            return self._reject_unread(400, "transfer encoding not supported")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except (TypeError, ValueError):
            length = -1
        if length <= 0 or length > 64 * 1024:
            return self._reject_unread(400, "commitment body size is out of range")
        try:
            account = bytes.fromhex(self.headers.get("X-Yuki-Account", ""))
            stamp = int(self.headers.get("X-Yuki-Time", ""))
            signature = HybridSignature.from_bytes(
                bytes.fromhex(self.headers.get("X-Yuki-Signature", "")))
        except (TypeError, ValueError):
            return self._reject_unread(401, "missing or invalid commitment authorization")
        if abs(int(time.time()) - stamp) > MAX_CLOCK_SKEW:
            return self._reject_unread(401, "expired commitment authorization")
        try:
            raw = self._read_body(length)
            data = json.loads(raw)
            assignment_digest = checked_digest(data["assignment_digest"])
            checkpoint_sha = checked_digest(data["checkpoint_sha256"])
            evidence_sha = checked_digest(data["evidence_sha256"])
        except (ValueError, KeyError, TypeError):
            return self.reply({"error": "commitment body must carry assignment and digests"}, 400)
        # Commit-reveal: parse optional delta_commitment field.
        # When YUKI_COMMIT_REVEAL=1, it is required.
        coordinator = self.server.coordinator
        try:
            delta_commitment = data.get("delta_commitment") or None
            if delta_commitment is not None:
                delta_commitment = checked_digest(delta_commitment)
        except (ValueError, TypeError):
            return self.reply({"error": "delta_commitment must be a valid hex digest"}, 400)
        if coordinator.commit_reveal_required and delta_commitment is None:
            return self.reply({"error": "delta_commitment is required (YUKI_COMMIT_REVEAL=1)"}, 400)
        with coordinator.node.store.read() as conn:
            row = conn.execute(
                "SELECT descriptor FROM text_dispatch_tasks WHERE assignment_digest = ?",
                (assignment_digest,)).fetchone()
            if row is None:
                return self.reply({"error": "unknown fixed assignment"}, 404)
            assignment = assignment_from_dict(json.loads(row["descriptor"]))
            _, registry = coordinator.node._load(conn)
            if not registry.exists(account):
                return self.reply({"error": "account is not registered"}, 401)
            if registry.is_revoked(account):
                return self.reply({"error": "account is revoked"}, 403)
            public = registry.account(account).public_key
        if bytes(assignment.account) != account:
            return self.reply({"error": "commitment account does not own the assignment"}, 403)
        from .crypto.hybrid import verify
        try:
            verify(public, commitment_message(assignment_digest, checkpoint_sha,
                                               evidence_sha, stamp,
                                               delta_commitment=delta_commitment or ""),
                   signature, ctx=COMMIT_CONTEXT)
        except ValueError:
            return self.reply({"error": "commitment signature does not match the account key"}, 401)
        try:
            receipt = coordinator.record_commitment(
                assignment_digest, account, checkpoint_sha, evidence_sha,
                delta_commitment=delta_commitment)
        except DispatchConflict as exc:
            return self.reply({"error": str(exc)}, 409)
        return self.reply(receipt)

    def _post_promote(self):
        """Promote pending work only with a signed, registered operator account.

        The sweep replays every pending work, so it is locked to the coordinator
        accounts named by ``YUKI_PROMOTE_ACCOUNTS``; an unset allowlist disables
        the route (403) instead of letting any registered worker pay the cost.
        """
        if self.headers.get("Transfer-Encoding"):
            return self._reject_unread(400, "transfer encoding not supported")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except (TypeError, ValueError):
            length = -1
        if length < 0 or length > 64 * 1024:
            return self._reject_unread(400, "promotion body size is out of range")
        try:
            account = bytes.fromhex(self.headers.get("X-Yuki-Account", ""))
            stamp = int(self.headers.get("X-Yuki-Time", ""))
            signature = HybridSignature.from_bytes(
                bytes.fromhex(self.headers.get("X-Yuki-Signature", "")))
        except (TypeError, ValueError):
            return self._reject_unread(401, "missing or invalid promotion authorization")
        if abs(int(time.time()) - stamp) > MAX_CLOCK_SKEW:
            return self._reject_unread(401, "expired promotion authorization")
        coordinator = self.server.coordinator
        if not coordinator.is_promote_authority(account):
            # Fail closed before the registry read, signature verification or
            # body read: the sweep is expensive and is not a worker right.
            return self._reject_unread(
                403, "account is not authorized to promote pending work")
        if coordinator.node.is_banned(account):
            return self._reject_unread(403, "account is banned")
        with coordinator.node.store.read() as conn:
            _, registry = coordinator.node._load(conn)
            if not registry.exists(account):
                return self._reject_unread(401, "account is not registered")
            if registry.is_revoked(account):
                return self._reject_unread(403, "account is revoked")
            public = registry.account(account).public_key
        from .crypto.hybrid import verify
        try:
            verify(public, promote_message(stamp), signature, ctx=PROMOTE_CONTEXT)
        except ValueError:
            return self._reject_unread(401, "promotion signature does not match the account key")
        if length:
            self._read_body(length)
        limits = self.server.limits
        if not self._admit(limits.account, account.hex()):
            return
        if not limits.first_use(signature.to_bytes()):
            return self._reject_unread(409, "promotion authorization was already used")
        if not coordinator._promote_lock.acquire(blocking=False):
            return self._too_many(5, "a promotion sweep is already running")
        try:
            return self._promote_pending()
        finally:
            coordinator._promote_lock.release()

    def _post_audit_verdict(self):
        """POST /text-audit-verdict — submit a peer-audit verdict.

        Body JSON: {"work_id": "wu-...", "pass": true/false}
        Auth headers: X-Yuki-Account, X-Yuki-Time, X-Yuki-Signature
        (mining_message("/text-audit-verdict", account, stamp))
        """
        if self.headers.get("Transfer-Encoding"):
            return self._reject_unread(400, "transfer encoding not supported")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if length <= 0 or length > 4096:
            return self._reject_unread(400, "verdict body size is out of range")
        try:
            account = bytes.fromhex(self.headers.get("X-Yuki-Account", ""))
            stamp = int(self.headers.get("X-Yuki-Time", ""))
            signature = HybridSignature.from_bytes(
                bytes.fromhex(self.headers.get("X-Yuki-Signature", "")))
        except (TypeError, ValueError):
            return self._reject_unread(401, "missing or invalid audit-verdict authorization")
        if abs(int(time.time()) - stamp) > MAX_CLOCK_SKEW:
            return self._reject_unread(401, "expired audit-verdict authorization")
        coordinator = self.server.coordinator
        limits = self.server.limits
        with coordinator.node.store.read() as conn:
            _, registry = coordinator.node._load(conn)
            if registry.is_revoked(account):
                return self._reject_unread(403, "account is revoked")
            if coordinator.node.is_banned(account):
                return self._reject_unread(403, "account is banned from submitting verdicts")
            public = registry.account(account).public_key
        from .crypto.hybrid import verify
        try:
            raw = self._read_body(length)
            body = json.loads(raw)
            work_id = str(body["work_id"])
            if not isinstance(body.get("pass"), bool):
                raise ValueError("pass must be a JSON boolean (true/false), not a string")
            claimed_pass = body["pass"]
            # assignment_digest is optional for backward compat; new clients
            # must include it so the signature proves payload receipt.
            claimed_assignment_digest = str(body.get("assignment_digest", ""))
        except (ValueError, KeyError, TypeError) as exc:
            return self.reply({"error": f"invalid verdict body: {exc}"}, 400)
        try:
            verify(public, audit_verdict_message(work_id, claimed_pass, stamp,
                                                  assignment_digest=claimed_assignment_digest),
                   signature, ctx=AUDIT_VERDICT_CONTEXT)
        except ValueError:
            return self._reject_unread(401, "audit-verdict signature does not match account key")
        # Replay-attack guard: each authorization signature must be used at
        # most once.  Prevents a captured verdict from being replayed later.
        if not limits.first_use(signature.to_bytes()):
            return self._reject_unread(409, "audit-verdict authorization was already used")
        # Per-account rate limit mirrors the result-submission guard.
        if not self._admit(limits.account, account.hex()):
            return
        try:
            result = coordinator.credit_audit_verdict(account, work_id, claimed_pass)
            return self.reply(result)
        except DispatchError as exc:
            return self.reply({"error": str(exc)}, 400)
        except LookupError as exc:
            return self.reply({"error": str(exc)}, 404)

    def _post_result(self):
        """Authenticate from headers, then bound, then (only then) read the body.

        Order: size/encoding sanity -> signed header pre-authorization ->
        per-account rate and one-upload-per-account -> global result slots ->
        deadline-bounded body read -> full audit in ``submit``.
        """
        if self.headers.get("Transfer-Encoding"):
            return self._reject_unread(400, "transfer encoding not supported")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if length <= 0 or length > MAX_RESULT_BODY:
            return self._reject_unread(413, "invalid result size")
        limits, coordinator = self.server.limits, self.server.coordinator
        key = account = body_sha = None
        if self.headers.get("X-Yuki-Signature") is not None or self.server.require_result_auth:
            try:
                key, account, body_sha, signature = coordinator.authorize_result(self.headers, length)
                if not limits.first_use(signature.to_bytes()):
                    raise DispatchAuthError("result authorization was already used; sign a new request")
                if coordinator.node.is_banned(account):
                    return self._reject_unread(403, "account is banned from submitting work")
                limits.admit_account(account)
            except RateLimited as exc:
                return self._too_many(exc.retry_after, str(exc))
            except DispatchAuthError as exc:
                return self._reject_unread(401, str(exc))
            except (ValueError, LookupError, TypeError) as exc:
                return self._reject_unread(401, "invalid result authorization: " + str(exc))
            if not limits.claim_upload(account):
                return self._too_many(5, "a result upload for this account is already in progress")
        try:
            slots = coordinator.result_slots
            if not slots.acquire(blocking=False):
                return self._too_many(5, "too many concurrent result submissions")
            try:
                self._handle_result(length, key, body_sha)
            finally:
                slots.release()
        finally:
            if account is not None:
                limits.release_upload(account)

    def _read_body(self, length):
        """Read exactly ``length`` bytes or fail by RESULT_READ_DEADLINE."""
        deadline = time.monotonic() + RESULT_READ_DEADLINE
        chunks, remaining = [], length
        while remaining:
            left = deadline - time.monotonic()
            if left <= 0:
                raise DispatchError("request body deadline exceeded")
            self.connection.settimeout(min(60.0, left))
            chunk = self.rfile.read1(min(remaining, 1 << 20))
            if not chunk:
                raise DispatchError("incomplete request body")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _handle_result(self, length, key, body_sha=None):
        try:
            try:
                raw = self._read_body(length)
            except (DispatchError, OSError) as exc:
                self.close_connection = True
                raise DispatchError(str(exc) or "request body read failed") from exc
            if body_sha is not None:
                # 401, not 400: an honest client hashes exactly the bytes it
                # sends, so a mismatch means transit corruption or a replayed /
                # spliced header -- never a verdict on the work.  The miner
                # caches a /text-result 400 as a permanent rejection.
                if not hmac.compare_digest(digest(raw), body_sha):
                    self.close_connection = True
                    return self.reply({"error": "request body does not match the signed body hash"}, 401)
                if len(raw) != length:
                    self.close_connection = True
                    return self.reply({"error": "request body length does not match the signed length"}, 401)
            payload = json.loads(raw)
            if key is not None and (not isinstance(payload, dict) or payload.get("assignment_digest") != key):
                raise DispatchError("result body does not match the authorized assignment")
            self.reply(self.server.coordinator.submit(payload))
        except RateLimited as exc:
            # Retryable submission state (e.g. the commit-reveal delay has not
            # elapsed yet): the worker must retry, not treat this as rejection.
            self._too_many(exc.retry_after, str(exc))
        except DispatchAuthError as exc:
            self.reply({"error": str(exc)}, 403)
        except DispatchConflict as exc:
            self.reply({"error": str(exc)}, 409)
        except LookupError as exc:
            self.reply({"error": str(exc)}, 404)
        except (ValueError, KeyError, TypeError) as exc:
            self.reply({"error": str(exc)}, 400)


def make_server(coordinator, host="127.0.0.1", port=0, *, allow_lan=False, lan_token=None,
                limits=None, require_result_auth=None, tls_cert=None, tls_key=None,
                max_concurrent=None):
    """Loopback by default.  ``allow_lan`` permits one RFC1918 IPv4 bind (never
    0.0.0.0) and then requires ``lan_token``; startup is refused without it.

    ``require_result_auth`` (default: same as ``allow_lan``) refuses any
    /text-result upload without signed pre-authorization headers.  On loopback
    the default still accepts header-less legacy uploads, which are then only
    bounded by size, slots and rate; uploads that do carry headers are always
    authenticated before their body is read.

    ``max_concurrent`` caps simultaneously executing request handlers for both
    the LAN and loopback paths (default: ``YUKI_HTTP_MAX_CONCURRENCY`` or 16);
    excess connections receive a retryable 503 without spawning a thread."""
    if (tls_cert is None) != (tls_key is None):
        raise DispatchError("TLS requires both a certificate and a private key")
    validate_endpoint("http://" + host + ":" + str(port or 1), allow_lan=allow_lan)
    server = None
    try:
        if allow_lan:
            token = check_lan_token(lan_token)
            server = ThreadingHTTPServer((host, port), TextDispatchHandler)
            server.daemon_threads = True
            server.node = coordinator.node
            server.lan_token = token
            limit_http_server(server, max_concurrent=max_concurrent)
            print(LAN_WARNING.format(host=host, port=server.server_port), file=sys.stderr, flush=True)
        else:
            if lan_token is not None:
                raise DispatchError("a LAN token is only accepted together with allow_lan")
            server = make_native_server(coordinator.node, host, port,
                                        max_concurrent=max_concurrent)
            server.lan_token = None
        server.RequestHandlerClass = TextDispatchHandler
        server.coordinator = coordinator
        server.limits = limits or RequestLimits()
        server.require_result_auth = (
            allow_lan if require_result_auth is None else bool(require_result_auth))
        # Trusted proxy support: when behind Caddy/nginx the real client IP is
        # carried in X-Real-IP; a spoofed header from an untrusted connection is
        # ignored, so the proxy address itself must be listed here.
        server.trusted_proxies = _trusted_proxies_from_env()
        if tls_cert is not None:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.minimum_version = ssl.TLSVersion.TLSv1_2
            context.load_cert_chain(str(tls_cert), str(tls_key))
            # Do not handshake in the accept loop: a client that connects and
            # stalls would otherwise block every later connection.  The bounded
            # handler thread performs the handshake under TLS_HANDSHAKE_TIMEOUT
            # instead, and a client that speaks plaintext still simply fails to
            # connect.
            server.tls_handshake_timeout = TLS_HANDSHAKE_TIMEOUT
            server.socket = context.wrap_socket(
                server.socket, server_side=True, do_handshake_on_connect=False)
        return server
    except BaseException:
        if server is not None:
            server.server_close()
        raise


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


def worker_once(url, assignment_digest, wallet, output_dir, *, timeout=300, key_version=1,
                allow_lan=False, cafile=None, lan_token=None, on_trained=None):
    url = validate_endpoint(url, allow_lan=allow_lan)
    tls_context = None
    if cafile is not None:
        # The coordinator's certificate is self-signed in this deployment, so the
        # miner is given the certificate itself rather than a system CA bundle.
        tls_context = ssl.create_default_context(cafile=str(cafile))
    checked_digest(assignment_digest)
    if isinstance(key_version, bool) or not isinstance(key_version, int) or key_version < 1:
        raise DispatchError("positive worker key version required")
    output = validate_database_path(Path(output_dir) / "location").parent
    output.mkdir(parents=True, exist_ok=True)
    base = url.rstrip("/")

    def call(path, payload=None):
        headers = {"Content-Type": "application/json"}
        if lan_token is not None:
            headers[LAN_TOKEN_HEADER] = lan_token
        data = None if payload is None else json.dumps(payload).encode()
        stamp = int(time.time())
        if payload is None:
            signature = wallet.key_pair(key_version).sign(read_message(path, assignment_digest, stamp), ctx=READ_CONTEXT)
        else:
            # Header-only pre-authorization so the coordinator can refuse
            # before reading the multi-megabyte body; it binds these exact bytes.
            body_sha = digest(data)
            signature = wallet.key_pair(key_version).sign(
                result_message(assignment_digest, stamp, len(data), body_sha), ctx=RESULT_CONTEXT)
            headers[BODY_SHA256_HEADER] = body_sha
        headers.update({"X-Yuki-Assignment": assignment_digest, "X-Yuki-Time": str(stamp),
                        "X-Yuki-Signature": signature.to_bytes().hex()})
        request = Request(base + path, data=data, headers=headers)
        with urlopen(request, timeout=timeout, context=tls_context) as response:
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
        if on_trained is not None:
            on_trained(result.device)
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
    evidence_bytes = base64.b64decode(payload["evidence"], validate=True)
    checkpoint_bytes = base64.b64decode(payload["checkpoint"], validate=True)
    # Commit-reveal: compute delta_commitment when YUKI_COMMIT_REVEAL=1 so the
    # commitment signature covers the exact delta the worker will reveal.
    _cr_dc = None
    if os.environ.get("YUKI_COMMIT_REVEAL") == "1":
        _, _cr_delta = text_work.parse_evidence(evidence_bytes)
        from . import audit as _audit_mod
        _cr_dc = _audit_mod.delta_digest(_cr_delta)
    commit_stamp = int(time.time())
    commit_signature = wallet.key_pair(key_version).sign(
        commitment_message(assignment_digest, digest(checkpoint_bytes),
                           digest(evidence_bytes), commit_stamp,
                           delta_commitment=_cr_dc or ""), ctx=COMMIT_CONTEXT)
    commit_headers = {
        "Content-Type": "application/json",
        "X-Yuki-Account": wallet.address().hex(),
        "X-Yuki-Time": str(commit_stamp),
        "X-Yuki-Signature": commit_signature.to_bytes().hex(),
    }
    if lan_token is not None:
        commit_headers[LAN_TOKEN_HEADER] = lan_token
    _commit_body: dict = {"assignment_digest": assignment_digest,
                          "checkpoint_sha256": digest(checkpoint_bytes),
                          "evidence_sha256": digest(evidence_bytes)}
    if _cr_dc is not None:
        _commit_body["delta_commitment"] = _cr_dc
    commit_request = Request(
        base + "/text-commit",
        data=json.dumps(_commit_body).encode(),
        headers=commit_headers)
    with urlopen(commit_request, timeout=timeout, context=tls_context) as response:
        json.loads(response.read())
    receipt = json.loads(call("/text-result", payload))
    accepted_statuses = ("audited_pass", "pending_review")
    if (receipt.get("assignment_digest") != assignment_digest
            or receipt.get("status") not in accepted_statuses):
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
    parser.add_argument("--lan-token-file", type=Path,
                        help="shared token for a coordinator started in LAN mode")
    parser.add_argument("--cafile", type=Path,
                        help="trust this certificate for an https controller")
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
        lan_token = read_lan_token(args.lan_token_file) if args.lan_token_file else None
        print(json.dumps(worker_once(args.url, args.assignment, wallet, args.out,
                             key_version=args.key_version, allow_lan=args.allow_lan,
                             cafile=args.cafile, lan_token=lan_token), sort_keys=True))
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
    parser.add_argument("--network", choices=("yuki-testnet", "yuki-devnet", "yuki-mainnet"), default="yuki-testnet")
    parser.add_argument("--url")
    parser.add_argument("--allow-lan", action="store_true")
    parser.add_argument("--lan-token-file", type=Path,
                        help="shared token file for a coordinator started in LAN mode")
    parser.add_argument("--cafile", type=Path,
                        help="trust this certificate for an https controller")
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
            tls_context = ssl.create_default_context(cafile=str(args.cafile)) if args.cafile else None
            with urlopen(Request(base + "/network", headers=auth), timeout=10,
                         context=tls_context) as response:
                network = json.load(response)
            if network.get("network") != wallet.network or network.get("production") is not False:
                raise DispatchError("wallet and testnode network mismatch")
            key = wallet.key_pair()
            proof = key.sign(registration_message(key.public_key, network=wallet.network,
                suite=SIGNATURE_SUITE, activation_height=network["height"]), ctx=canonical.MLDSA_CTX_POP)
            request = Request(base + "/register", data=json.dumps({"public_key": key.public_key.to_bytes().hex(),
                "proof": proof.to_bytes().hex()}).encode(), headers={"Content-Type": "application/json", **auth})
            with urlopen(request, timeout=10, context=tls_context) as response:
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
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"),
                        help="execution backend; default cuda, cpu is disabled for settlement")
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
            start_step=baseline.step, end_step=baseline.step + args.steps,
            device=args.device)
        atomic_blob(path, canonical.canonical_json(assignment.to_dict()))
        print(json.dumps({"assignment_digest": assignment.digest, "work_units": assignment.work_units, "descriptor": str(path)}))
        return 0
    except (ValueError, OSError, KeyError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
