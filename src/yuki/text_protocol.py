"""Pure text-dispatch signing messages, endpoint checks and sampling rules."""
from __future__ import annotations

import hashlib
import ipaddress
from pathlib import Path
from urllib.parse import urlsplit

from . import canonical

READ_CONTEXT = b"YUKI/v1/text-dispatch-read"
MINING_CONTEXT = b"YUKI/v1/mining-job"
RESULT_CONTEXT = b"YUKI/v1/text-result"
COMMIT_CONTEXT = b"YUKI/v1/text-commit"
PROMOTE_CONTEXT = b"YUKI/v1/promote-pending"
CHALLENGE_CONTEXT = b"yuki-challenge-v1"
AUDIT_VERDICT_CONTEXT = b"YUKI/v1/text-audit-verdict"
AUDIT_READ_CONTEXT = b"YUKI/v1/text-audit-read"
CHALLENGE_WINDOW_BLOCKS = 2
LAN_NETWORKS = tuple(ipaddress.ip_network(n) for n in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))
MIN_LAN_TOKEN_LENGTH = 32


class DispatchError(ValueError):
    pass


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked_digest(value):
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise DispatchError("lowercase SHA256 required")
    return value


def read_message(path, assignment_digest, timestamp):
    return canonical.tagged(READ_CONTEXT, canonical.canonical_json({
        "path": path, "assignment_digest": assignment_digest,
        "timestamp": timestamp}))


def mining_message(path, account, timestamp):
    return canonical.tagged(MINING_CONTEXT, canonical.canonical_json({
        "path": path, "account": bytes(account).hex(), "timestamp": timestamp}))


def commitment_message(assignment_digest: str, checkpoint_sha256: str,
                       evidence_sha256: str, timestamp: int,
                       delta_commitment: str = "") -> bytes:
    """Bind the commit signature to the delta commitment when commit-reveal is on.

    ``delta_commitment`` defaults to the empty string so legacy commits (no
    delta commitment) keep signing a deterministic message; the server and the
    worker both pass the same value, so signatures still verify.
    """
    return canonical.tagged(COMMIT_CONTEXT, canonical.canonical_json({
        "path": "/text-commit", "assignment_digest": assignment_digest,
        "checkpoint_sha256": checkpoint_sha256,
        "evidence_sha256": evidence_sha256, "timestamp": int(timestamp),
        "delta_commitment": str(delta_commitment)}))


def promote_message(timestamp: int) -> bytes:
    return canonical.tagged(PROMOTE_CONTEXT, canonical.canonical_json({
        "path": "/promote-pending", "timestamp": int(timestamp)}))


def challenge_message(work_id, timestamp):
    return canonical.tagged(CHALLENGE_CONTEXT, canonical.canonical_json({
        "path": "/challenge", "work_id": work_id, "timestamp": int(timestamp)}))


def result_message(assignment_digest, timestamp, content_length, body_sha256):
    return canonical.tagged(RESULT_CONTEXT, canonical.canonical_json({
        "path": "/text-result", "assignment_digest": assignment_digest,
        "timestamp": timestamp, "content_length": content_length,
        "body_sha256": body_sha256}))


def audit_verdict_message(work_id, passed, timestamp, assignment_digest=""):
    """Bind the verdict signature to the exact work_id, outcome, and assignment.

    Replaying a captured authorization header against a different work_id,
    an opposite verdict, or a different assignment must fail: all three fields
    are part of the signed message.  assignment_digest defaults to "" for
    backward compatibility with callers that do not have it; new callers
    should always supply it so the auditor proves they received the payload.
    """
    return canonical.tagged(AUDIT_VERDICT_CONTEXT, canonical.canonical_json({
        "path": "/text-audit-verdict", "work_id": str(work_id),
        "passed": bool(passed), "timestamp": int(timestamp),
        "assignment_digest": str(assignment_digest)}))


def audit_read_message(path, account, timestamp, work_id):
    """Bind a peer-auditor's read request to the exact work being audited.

    The signed message covers the request path, the auditor's account, the
    timestamp and the work_id, so a captured authorization header cannot be
    replayed against a different path or a different work.
    """
    return canonical.tagged(AUDIT_READ_CONTEXT, canonical.canonical_json({
        "path": path, "account": bytes(account).hex(),
        "timestamp": int(timestamp), "work_id": str(work_id)}))


def validate_endpoint(url, allow_lan=False):
    parsed = urlsplit(url)
    try:
        ip = ipaddress.ip_address(parsed.hostname or "")
        port = parsed.port
    except ValueError as exc:
        raise DispatchError("literal IPv4 endpoint required") from exc
    if (parsed.scheme not in ("http", "https") or ip.version != 4
            or parsed.username or parsed.password
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment
            or (not ip.is_loopback
                and not (allow_lan and any(ip in n for n in LAN_NETWORKS)))):
        raise DispatchError(
            "use loopback HTTP(S); explicit --allow-lan permits RFC1918 IPv4 only")
    if port is not None and not 1 <= port <= 65535:
        raise DispatchError("invalid endpoint port")
    return url.rstrip("/")


def check_lan_token(token):
    if (not isinstance(token, str) or len(token) < MIN_LAN_TOKEN_LENGTH
            or any(not ("!" <= c <= "~") for c in token)):
        raise DispatchError(
            f"LAN token must be at least {MIN_LAN_TOKEN_LENGTH} printable "
            "ASCII characters without whitespace")
    return token


def read_lan_token(path):
    try:
        text = Path(path).read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise DispatchError(
            f"cannot read LAN token file: {exc.__class__.__name__}") from exc
    return check_lan_token(text)


def would_sample(assignment_digest: str, rate: float) -> bool:
    if not 0.0 < rate <= 1.0:
        raise DispatchError("audit rate must be in (0, 1]")
    if rate >= 1.0:
        return True
    bucket = int(hashlib.sha256(
        bytes.fromhex(assignment_digest)).hexdigest()[:8], 16)
    return bucket / 0xFFFFFFFF < rate
