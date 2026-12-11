"""Operator/test-only replica request dispatcher; not network-exposed.

This module starts no HTTP server and provides no public network authentication.
Bodies are JSON objects limited to 16 MiB when encoded as compact UTF-8 JSON.
"""

from __future__ import annotations

import base64
import json
import re

from .crypto.hybrid import COMBINED_PUBLIC_KEY_BYTES, COMBINED_SIGNATURE_BYTES
from .native_node import NativeNode, NativeNodeError

MAX_BODY = 16 * 1024 * 1024
_DIGEST = re.compile(r"[0-9a-f]{64}")
_CONFLICTS = {
    "replica group already exists",
    "settlement window is sealed",
    "settlement day is in the future of the test clock",
    "replica group is not collecting reveals",
    "replica slot already revealed different bytes",
    "replica reveal does not match its commitment",
}


def _digest(value: object, label: str) -> str:
    if not isinstance(value, str) or not _DIGEST.fullmatch(value):
        raise ValueError(f"{label} must be 64 lowercase hex")
    return value


def _hex_bytes(value: object, length: int, label: str) -> bytes:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{%d}" % (2 * length), value):
        raise ValueError(f"{label} must encode {length} bytes as hex")
    return bytes.fromhex(value)


class ReplicaOperatorAPI:
    """Dispatch local operator requests without running a transport or settlement."""

    def __init__(self, node: NativeNode):
        self.node = node

    def dispatch(self, method: str, path: str, body: dict | None) -> tuple[int, dict]:
        try:
            if not isinstance(method, str) or not re.fullmatch(r"[A-Z]+", method):
                raise ValueError("method must be an uppercase HTTP method")
            if (not isinstance(path, str) or not path.startswith("/")
                    or len(path) > 2048 or any(ord(c) <= 32 for c in path)):
                raise ValueError("invalid request path")
            if body is not None:
                if not isinstance(body, dict):
                    raise ValueError("body must be a JSON object")
                encoded = json.dumps(body, ensure_ascii=False, allow_nan=False,
                                     separators=(",", ":")).encode("utf-8")
                if len(encoded) > MAX_BODY:
                    raise ValueError("request body too large")

            if method == "GET" and path == "/replica/status":
                return 200, self.node.status()

            if method == "POST" and path == "/replica/referee":
                if body is None:
                    raise ValueError("body is required")
                attestation = body["attestation"]
                if not isinstance(attestation, dict):
                    raise ValueError("attestation must be an object")
                signature = bytes.fromhex(body["signature_hex"])
                public_key = bytes.fromhex(body["referee_public_key_hex"])
                return 200, self.node.record_referee_attestation(
                    attestation, signature, public_key)

            if method == "POST" and path == "/replica/referee/apply":
                if body is None:
                    raise ValueError("body is required")
                coordinate = _digest(body["coordinate_digest"], "coordinate_digest")
                threshold = body.get("threshold", 2)
                return 200, self.node.apply_referee_attestations(
                    coordinate, threshold=threshold)

            if method == "POST" and path == "/replica/beacon":
                if body is None:
                    raise ValueError("body is required")
                height = body["height"]
                if type(height) is not int or height < 0:
                    raise ValueError("height must be a non-negative integer")
                value = bytes.fromhex(_digest(body["value_hex"], "value_hex"))
                signature = bytes.fromhex(body["signature_hex"])
                if not signature:
                    raise ValueError("signature_hex must be nonempty")
                beacon_body = {
                    "domain": "yuki-spot-beacon/v1",
                    "height": height,
                    "value": value.hex(),
                    "chain_id": self.node.chain_id,
                    "network": self.node.network,
                }
                return 200, self.node.submit_spot_beacon(beacon_body, signature)

            if method == "POST" and (
                    path == "/replica/group/from-assignment"
                    or (path == "/replica/group" and "assignment_id" in body
                        and "slots" not in body)):
                if body is None:
                    raise ValueError("body is required")
                assignment_id = _digest(body["assignment_id"], "assignment_id")
                metadata = body["worker_metadata"]
                if not isinstance(metadata, dict) or not metadata:
                    raise ValueError("worker_metadata must be a non-empty object")
                normalized_meta = {}
                for account_hex, value in metadata.items():
                    _digest(account_hex, "worker_metadata account")
                    if not isinstance(value, dict):
                        raise ValueError("worker metadata value must be an object")
                    payout = bytes.fromhex(_digest(
                        value["payout_account_hex"], "payout_account_hex"))
                    commitment = _digest(value["commitment"], "commitment")
                    normalized_meta[account_hex] = {
                        "payout_account": payout, "commitment": commitment}
                count = body["replica_count"]
                if type(count) is not int or not 2 <= count <= 8:
                    raise ValueError("replica_count must be an integer in [2, 8]")
                seed = body["selection_seed_hex"]
                if (not isinstance(seed, str) or not seed
                        or len(seed) % 2 or not re.fullmatch(r"[0-9a-f]+", seed)):
                    raise ValueError("selection_seed_hex must be lowercase hex")
                allow_unregistered = body.get("allow_unregistered_workers", False)
                if type(allow_unregistered) is not bool:
                    raise ValueError("allow_unregistered_workers must be a boolean")
                require_commitment = body.get("require_commitment", True)
                if type(require_commitment) is not bool:
                    raise ValueError("require_commitment must be a boolean")
                return 200, self.node.create_replica_group_from_assignment(
                    assignment_id, worker_metadata=normalized_meta,
                    replica_count=count, selection_seed=bytes.fromhex(seed),
                    allow_unregistered_workers=allow_unregistered,
                    require_commitment=require_commitment)

            if method == "POST" and path in ("/replica/group", "/replica/reveal"):
                if body is None:
                    raise ValueError("body is required")
                coordinate = _digest(body["coordinate_digest"], "coordinate_digest")
                if path == "/replica/group":
                    allow_unregistered = body.get("allow_unregistered_workers", False)
                    if type(allow_unregistered) is not bool:
                        raise ValueError("allow_unregistered_workers must be a boolean")
                    require_commitment = body.get("require_commitment", True)
                    if type(require_commitment) is not bool:
                        raise ValueError("require_commitment must be a boolean")
                    slots = body["slots"]
                    if not isinstance(slots, list) or not 2 <= len(slots) <= 8:
                        raise ValueError("slots must be a list of 2..8 objects")
                    normalized = []
                    for slot in slots:
                        if not isinstance(slot, dict):
                            raise ValueError("slot must be an object")
                        account = _digest(slot.get("payout_account_hex", slot.get("account_hex")),
                                          "payout_account_hex")
                        if "account_hex" in slot and _digest(slot["account_hex"], "account_hex") != account:
                            raise ValueError("account_hex and payout_account_hex must match")
                        normalized.append({
                            "account": bytes.fromhex(account),
                            "worker_public_key": _hex_bytes(
                                slot["worker_public_key_hex"], COMBINED_PUBLIC_KEY_BYTES,
                                "worker_public_key_hex"),
                            "backend_hash": slot["backend_hash"],
                            "commitment": slot["commitment"],
                        })
                        if "worker_account_hex" in slot:
                            normalized[-1]["worker_account"] = bytes.fromhex(
                                _digest(slot["worker_account_hex"], "worker_account_hex"))
                    return 200, self.node.create_replica_group(
                        coordinate, steps=body["steps"],
                        settlement_day=body["settlement_day"], window_id=body["window_id"],
                        total_weight=body["total_weight"], slots=normalized,
                        assignment_work_units=body.get("assignment_work_units"),
                        assignment_account=bytes.fromhex(_digest(
                            body["assignment_account_hex"], "assignment_account_hex")),
                        allow_unregistered_workers=allow_unregistered,
                        require_commitment=require_commitment)

                slot = body["slot"]
                if type(slot) is not int or not 0 <= slot < 8:
                    raise ValueError("slot must be an integer in [0, 7]")
                evidence = nonce = None
                if "evidence" in body or "reveal_nonce" in body:
                    if not isinstance(body.get("evidence"), str):
                        raise ValueError("evidence must be base64 with reveal_nonce")
                    raw_nonce = body.get("reveal_nonce")
                    if (not isinstance(raw_nonce, str)
                            or not re.fullmatch(r"(?:[0-9a-f]{2})+", raw_nonce)):
                        raise ValueError("reveal_nonce must be nonempty lowercase hex")
                    evidence = base64.b64decode(body["evidence"], validate=True)
                    # NativeNode accepts hex text, and decodes it for commitment checking.
                    nonce = bytes.fromhex(raw_nonce).hex()
                return 200, self.node.record_replica_reveal(
                    coordinate, slot, evidence_digest=body["evidence_digest"],
                    checkpoint_sha256=body["checkpoint_sha256"],
                    result_digest=body["result_digest"], evidence=evidence,
                    reveal_nonce=nonce, worker_signature=_hex_bytes(
                        body["worker_signature_hex"], COMBINED_SIGNATURE_BYTES,
                        "worker_signature_hex"))

            if method == "GET" and path.startswith("/replica/group/"):
                if body:
                    raise ValueError("GET does not accept a body")
                coordinate = _digest(path[len("/replica/group/"):], "coordinate_digest")
                plan = self.node.replica_share_plan(coordinate)
                with self.node.store.read() as conn:
                    group = conn.execute(
                        "SELECT * FROM replica_groups WHERE coordinate_digest=?",
                        (coordinate,)).fetchone()
                if group is not None:
                    for key in ("status", "created_height", "settlement_day", "window_id",
                                "finalized_height"):
                        if key in group.keys():
                            plan[key] = group[key]
                return 200, plan
            return 404, {"error": "unknown route"}
        except NativeNodeError as exc:
            message = str(exc)
            code = 404 if message in {"unknown replica group", "unknown replica slot"} else (
                409 if message in _CONFLICTS else 400)
            return code, {"error": message}
        except (KeyError, TypeError, ValueError, RecursionError, OverflowError) as exc:
            return 400, {"error": str(exc)}
