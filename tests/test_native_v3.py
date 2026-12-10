"""Native block v3 commitment tests."""
from __future__ import annotations

from pathlib import Path

from yuki.anchors import EMPTY_MODEL_ROOT
from yuki.crypto.hybrid import HybridKeyPair
from yuki.native_node import BlockValidationError, NativeBlock, NativeNode
import pytest
from yuki.native_state import app_commitment, params_hash


def make_node(tmp_path: Path) -> NativeNode:
    return NativeNode(
        tmp_path / "native.db",
        network="yuki-testnet",
        producer_key=HybridKeyPair.generate(),
        clock_day=0,
    )


def test_genesis_and_blocks_carry_v3_commitments(tmp_path):
    node = make_node(tmp_path)
    try:
        genesis = node.blocks()[0]
        assert genesis is not None
        assert genesis["version"] == 3
        for name in ("ledger_root", "model_root", "params_hash", "app_hash"):
            assert len(genesis[name]) == 64
        assert genesis["model_root"] == EMPTY_MODEL_ROOT.hex()
        assert genesis["ledger_root"] == node.state_commitment()
        assert genesis["app_hash"] == app_commitment(
            genesis["ledger_root"], genesis["model_root"],
            genesis["params_hash"])
        assert genesis["params_hash"] == params_hash(
            node.chain_id, node.network, node.producer_public)

        block = node.produce_block()
        assert block["version"] == 3
        assert block["ledger_root"] == node.state_commitment()
        assert block["app_hash"] == app_commitment(
            block["ledger_root"], block["model_root"], block["params_hash"])
        assert block["height"] == 1
        parsed = NativeBlock.from_dict(block)
        assert parsed.version == 3
        assert parsed.hash == block["hash"]
        assert node.blocks()[1] == block
    finally:
        node.store.close()


def test_v3_commitments_are_self_checked_and_strict(tmp_path):
    node = make_node(tmp_path)
    try:
        block = node.produce_block()
        payload = dict(block)
        payload["app_hash"] = "0" * 64
        with pytest.raises(BlockValidationError):
            NativeBlock.from_dict(payload)
        payload = dict(block)
        payload["params_hash"] = "z" * 64
        with pytest.raises(BlockValidationError):
            NativeBlock.from_dict(payload)
        payload = dict(block)
        payload["version"] = 2
        payload["domain"] = "yuki-native-block/v2"
        with pytest.raises(BlockValidationError):
            NativeBlock.from_dict(payload)
    finally:
        node.store.close()


def test_full_app_snapshot_rollback_restores_target_root(tmp_path):
    node = make_node(tmp_path)
    try:
        block1 = node.produce_block()
        root1 = block1["ledger_root"]
        block2 = node.produce_block()
        assert block2["ledger_root"] != root1
        result = node.rollback_to(1)
        assert result["full_snapshot"] is True
        assert result["ledger_root"] == root1
        assert node.state_commitment() == root1
        assert node.blocks()[-1]["height"] == 1
        assert node.blocks()[-1]["hash"] == block1["hash"]
    finally:
        node.store.close()


def test_v2_block_payload_remains_parseable_and_hash_stable(tmp_path):
    node = make_node(tmp_path)
    try:
        block = node.blocks()[0]
        v2 = {
            "domain": "yuki-native-block/v2",
            "version": 2,
            "height": 0,
            "previous_hash": "0" * 64,
            "state_root": block["state_root"],
            "tx_root": block["tx_root"],
            "txids": [],
            "reward_ids": [],
            "producer": block["producer"],
        }
        expected = NativeBlock(
            height=0, previous_hash="0" * 64, state_root=block["state_root"],
            tx_root=block["tx_root"], txids=(), reward_ids=(),
            producer=block["producer"], version=2)
        v2["hash"] = expected.hash
        parsed = NativeBlock.from_dict(v2)
        assert parsed.version == 2
        assert parsed.ledger_root == ""
        assert parsed.hash == parsed.to_dict()["hash"]
    finally:
        node.store.close()
