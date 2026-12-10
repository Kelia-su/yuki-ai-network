from __future__ import annotations
import hashlib
from functools import lru_cache
from yuki import SIGNATURE_SUITE, canonical
from yuki.crypto.address import address_commitment
from yuki.crypto.hybrid import HybridKeyPair
from yuki.native_node import NativeNode
from yuki.replica_http import ReplicaOperatorAPI


@lru_cache(maxsize=None)
def _worker(index):
    return HybridKeyPair.from_seeds(bytes([index + 1]) * 32, bytes([index + 11]) * 32)


def _signature(node, coordinate, slot, digests):
    return _worker(slot).sign(canonical.canonical_json({
        "domain": "yuki-replica-reveal/v1", "coordinate_digest": coordinate,
        "slot": slot, "chain_id": node.chain_id,
        "worker_account": address_commitment(_worker(slot).public_key, network=node.network,
                                              suite=SIGNATURE_SUITE).hex(),
        "payout_account": _slots()[slot]["account_hex"], **digests}), ctx=canonical.MLDSA_CTX_REPLICA).to_bytes().hex()


def _backend_hash():
    import hashlib
    from yuki import canonical, text_lm
    return hashlib.sha256(canonical.canonical_json(
        text_lm.backend_fingerprint("cpu"))).hexdigest()


def _node(tmp_path):
    return NativeNode(tmp_path / "node.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())


def _slots():
    return [
        {"worker_public_key_hex": _worker(0).public_key.to_bytes().hex(), "account_hex": "11" * 32, "backend_hash": _backend_hash(), "commitment": "b" * 64},
        {"worker_public_key_hex": _worker(1).public_key.to_bytes().hex(), "account_hex": "22" * 32, "backend_hash": _backend_hash(), "commitment": "d" * 64},
    ]


def _create(api, coordinate="a" * 64):
    return api.dispatch("POST", "/replica/group", {
        "coordinate_digest": coordinate, "steps": 32, "settlement_day": 0, "assignment_account_hex": "11" * 32,
        "allow_unregistered_workers": True, "window_id": "http-window", "total_weight": 10, "slots": _slots(),
        "require_commitment": False})


def test_create_reveal_and_get_plan(tmp_path):
    node = _node(tmp_path); api = ReplicaOperatorAPI(node)
    try:
        status, body = _create(api)
        assert status == 200
        assert body["status"] == "collecting"
        digest = hashlib.sha256(b"evidence").hexdigest()
        for slot in range(2):
            status, body = api.dispatch("POST", "/replica/reveal", {
                "coordinate_digest": "a" * 64, "slot": slot,
                "evidence_digest": digest, "checkpoint_sha256": "e" * 64,
                "result_digest": digest,
                "worker_signature_hex": _signature(node, "a" * 64, slot, {
                    "evidence_digest": digest, "checkpoint_sha256": "e" * 64,
                    "result_digest": digest})})
            assert status == 200
            assert body["status"] == "revealed"
        status, plan = api.dispatch("GET", "/replica/group/" + "a" * 64, None)
        assert status == 200
        assert plan["total_weight"] == "10"
        assert [s["share_weight"] for s in plan["slots"]] == ["5", "5"]
        assert plan["status"] == "revealing"
    finally:
        node.store.close()


def test_bad_request_and_unknown_route(tmp_path):
    node = _node(tmp_path); api = ReplicaOperatorAPI(node)
    try:
        assert api.dispatch("GET", "/nope", None)[0] == 404
        assert api.dispatch("POST", "/replica/group", {})[0] == 400
        assert api.dispatch("POST", "/replica/group", {
            "coordinate_digest": "a" * 64, "steps": 32, "settlement_day": 0, "assignment_account_hex": "11" * 32,
            "window_id": "w", "total_weight": 10, "slots": []})[0] == 400
        assert api.dispatch("GET", "/replica/group/" + "a" * 64, None)[0] == 404
    finally:
        node.store.close()


def test_duplicate_group_is_conflict(tmp_path):
    node = _node(tmp_path); api = ReplicaOperatorAPI(node)
    try:
        assert _create(api)[0] == 200
        status, body = _create(api)
        assert status == 409
        assert "already exists" in body["error"]
    finally:
        node.store.close()


def test_http_assignment_account_is_required_and_validated(tmp_path):
    node = _node(tmp_path)
    api = ReplicaOperatorAPI(node)
    group = {"coordinate_digest": "a" * 64, "steps": 1, "settlement_day": 0,
             "window_id": "assignment", "total_weight": 10,
             "assignment_work_units": 10, "slots": _slots(),
             "allow_unregistered_workers": True}
    try:
        assert api.dispatch("POST", "/replica/group", group)[0] == 400
        for invalid in (None, 1, "", "gg" * 32, "ab" * 31, "ab" * 33):
            group["assignment_account_hex"] = invalid
            status, body = api.dispatch("POST", "/replica/group", group)
            assert status == 400 and "assignment_account_hex" in body["error"]
        group["assignment_account_hex"] = "77" * 32
        assert api.dispatch("POST", "/replica/group", group)[0] == 200
        with node.store.read() as conn:
            row = conn.execute("SELECT * FROM replica_groups").fetchone()
            assert row["assignment_account"] == bytes.fromhex("77" * 32)
            assert row["allow_unregistered_workers"] == 1
    finally:
        node.store.close()


def test_http_worker_hex_validation(tmp_path):
    node = _node(tmp_path)
    api = ReplicaOperatorAPI(node)
    try:
        group = {"coordinate_digest": "a" * 64, "steps": 1, "settlement_day": 0, "assignment_account_hex": "11" * 32,
                 "window_id": "hex", "total_weight": 10, "slots": _slots()}
        for invalid in (None, "", "gg" * 1344, "ab" * 1343, "ab " * 1344):
            group["slots"][0]["worker_public_key_hex"] = invalid
            assert api.dispatch("POST", "/replica/group", group)[0] == 400
        del group["slots"][0]["worker_public_key_hex"]
        assert api.dispatch("POST", "/replica/group", group)[0] == 400
        assert _create(api)[0] == 200
        reveal = {"coordinate_digest": "a" * 64, "slot": 0,
                  "evidence_digest": "b" * 64, "checkpoint_sha256": "c" * 64,
                  "result_digest": "d" * 64}
        assert api.dispatch("POST", "/replica/reveal", reveal)[0] == 400
        for invalid in (None, "", "gg" * 2484, "ab" * 2483, "00" * 2484):
            reveal["worker_signature_hex"] = invalid
            assert api.dispatch("POST", "/replica/reveal", reveal)[0] == 400
    finally:
        node.store.close()


def test_http_registry_default_override_and_account_fields(tmp_path):
    node = _node(tmp_path)
    api = ReplicaOperatorAPI(node)
    try:
        group = {"coordinate_digest": "a" * 64, "steps": 1, "settlement_day": 0, "assignment_account_hex": "11" * 32,
                 "window_id": "registry", "total_weight": 10,
                 "assignment_work_units": 10, "slots": _slots()}
        status, body = api.dispatch("POST", "/replica/group", group)
        assert status == 400 and "not registered" in body["error"]
        for invalid in (None, 0, 1, "true", [], {}):
            group["allow_unregistered_workers"] = invalid
            status, body = api.dispatch("POST", "/replica/group", group)
            assert status == 400 and "boolean" in body["error"]
        group["allow_unregistered_workers"] = True
        for index, slot in enumerate(group["slots"]):
            slot["payout_account_hex"] = slot.pop("account_hex")
            slot["worker_account_hex"] = address_commitment(_worker(index).public_key,
                network=node.network, suite=SIGNATURE_SUITE).hex()
        for field in ("payout_account_hex", "worker_account_hex"):
            original = group["slots"][0][field]
            for invalid in (None, 1, [], "", "gg" * 32, "ab" * 31):
                group["slots"][0][field] = invalid
                assert api.dispatch("POST", "/replica/group", group)[0] == 400
            group["slots"][0][field] = original
        group["slots"][0]["account_hex"] = "33" * 32
        assert api.dispatch("POST", "/replica/group", group)[0] == 400
        del group["slots"][0]["account_hex"]
        worker = group["slots"][0]["worker_account_hex"]
        group["slots"][0]["worker_account_hex"] = "44" * 32
        assert api.dispatch("POST", "/replica/group", group)[0] == 400
        group["slots"][0]["worker_account_hex"] = worker
        assert api.dispatch("POST", "/replica/group", group)[0] == 200
    finally:
        node.store.close()
