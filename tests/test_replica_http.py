from __future__ import annotations
import hashlib
from yuki.crypto.hybrid import HybridKeyPair
from yuki.native_node import NativeNode
from yuki.replica_http import ReplicaOperatorAPI


def _node(tmp_path):
    return NativeNode(tmp_path / "node.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())


def _slots():
    return [
        {"account_hex": "11" * 32, "backend_hash": "a" * 64, "commitment": "b" * 64},
        {"account_hex": "22" * 32, "backend_hash": "c" * 64, "commitment": "d" * 64},
    ]


def _create(api, coordinate="a" * 64):
    return api.dispatch("POST", "/replica/group", {
        "coordinate_digest": coordinate, "steps": 32, "settlement_day": 0,
        "window_id": "http-window", "total_weight": 10, "slots": _slots()})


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
                "result_digest": digest})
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
            "coordinate_digest": "a" * 64, "steps": 32, "settlement_day": 0,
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
