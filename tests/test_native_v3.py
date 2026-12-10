"""Native block v3/v4 commitment and reward_refs verification tests."""
from __future__ import annotations

from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sqlite3

import pytest

from yuki import SIGNATURE_SUITE, canonical
from yuki.accounts import registration_message
from yuki.anchors import EMPTY_MODEL_ROOT
from yuki.crypto.hybrid import HybridKeyPair
from yuki.native_node import (
    DOMAIN_NATIVE_BLOCK_SIGN,
    DOMAIN_NATIVE_BLOCK_SIGN_V3,
    DOMAIN_REWARD_REF,
    BlockValidationError,
    NativeBlock,
    NativeNode,
    compute_reward_refs,
)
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
        assert genesis["version"] == 4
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
        assert block["version"] == 4
        assert block["ledger_root"] == node.state_commitment()
        assert block["app_hash"] == app_commitment(
            block["ledger_root"], block["model_root"], block["params_hash"])
        assert block["height"] == 1
        parsed = NativeBlock.from_dict(block)
        assert parsed.version == 4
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


def _node_with_confirmed_rewards(tmp_path: Path, count: int = 2):
    db = tmp_path / "native.db"
    producer = HybridKeyPair.generate()
    node = NativeNode(
        db,
        network="yuki-testnet",
        producer_key=producer,
        clock_day=0,
    )
    alice_key = HybridKeyPair.generate()
    msg = registration_message(
        alice_key.public_key,
        network=node.network,
        suite=SIGNATURE_SUITE,
        activation_height=node.status()["height"],
    )
    alice = node.register(
        alice_key.public_key,
        alice_key.sign(msg, ctx=canonical.MLDSA_CTX_POP),
    )
    for idx in range(count):
        task = node.register_task(
            f"task-{idx}",
            account=alice,
            round_no=1,
            shard=idx,
            step_start=0,
            step_end=1,
            base_digest=bytes([idx + 1]) * 32,
            units_per_step=2,
        )
        work = node.submit_audited_work(
            task["task_id"],
            account=alice,
            result_digest=bytes([idx + 10]) * 32,
            audit_digest=bytes([idx + 20]) * 32,
            settlement_day=0,
            window_id="w0",
        )
        node.claim_reward(work["work_id"], Decimal(str(idx + 1)))
    node.advance_test_clock(8)
    node.resolve_disputes(0)
    node.freeze_day(0)
    block = None
    for _ in range(4):
        block = node.produce_block()
    return db, producer, node, block


def _resign_v4_block(
    conn: sqlite3.Connection,
    producer: HybridKeyPair,
    height: int,
    *,
    reward_refs: list[str],
    reward_ids: list[int] | None = None,
) -> None:
    row = conn.execute(
        "SELECT * FROM blocks WHERE height = ? AND canonical = 1", (height,)
    ).fetchone()
    rids = (
        tuple(json.loads(row["reward_ids_json"]))
        if reward_ids is None
        else tuple(reward_ids)
    )
    unsigned = NativeBlock(
        height=int(row["height"]),
        previous_hash=str(row["previous_hash"]),
        state_root=str(row["state_root"]),
        tx_root=str(row["tx_root"]),
        txids=tuple(json.loads(row["txids_json"])),
        reward_ids=rids,
        producer=str(row["producer"]),
        version=int(row["version"]),
        ledger_root=str(row["ledger_root"]),
        model_root=str(row["model_root"]),
        params_hash=str(row["params_hash"]),
        app_hash=str(row["app_hash"]),
        reward_refs=tuple(reward_refs),
    )
    sig = producer.sign(unsigned.signing_message(), ctx=DOMAIN_NATIVE_BLOCK_SIGN)
    conn.execute(
        "UPDATE blocks SET hash = ?, signature = ?, reward_ids_json = ?, "
        "reward_refs_json = ? WHERE height = ? AND canonical = 1",
        (
            unsigned.hash,
            sig.to_bytes().hex(),
            canonical.canonical_json(list(rids)).decode("utf-8"),
            canonical.canonical_json(list(reward_refs)).decode("utf-8"),
            height,
        ),
    )


def test_compute_reward_refs_helper_sorts_and_validates():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(
            "CREATE TABLE rewards ("
            "id INTEGER PRIMARY KEY, work_id TEXT, account BLOB, amount TEXT)"
        )
        acct_a = b"\x01" * 32
        acct_b = b"\x02" * 32
        conn.execute(
            "INSERT INTO rewards(id, work_id, account, amount) VALUES(?, ?, ?, ?)",
            (10, "wu-bbb", acct_a, "2.500000000000"),
        )
        conn.execute(
            "INSERT INTO rewards(id, work_id, account, amount) VALUES(?, ?, ?, ?)",
            (20, "wu-aaa", acct_b, "1.000000000000"),
        )
        assert compute_reward_refs(conn, []) == []

        expected_aaa = hashlib.sha256(
            canonical.tagged(
                DOMAIN_REWARD_REF,
                canonical.canonical_json(
                    {
                        "work_id": "wu-aaa",
                        "account": acct_b.hex(),
                        "amount": "1.000000000000",
                    }
                ),
            )
        ).hexdigest()
        expected_bbb = hashlib.sha256(
            canonical.tagged(
                DOMAIN_REWARD_REF,
                canonical.canonical_json(
                    {
                        "work_id": "wu-bbb",
                        "account": acct_a.hex(),
                        "amount": "2.500000000000",
                    }
                ),
            )
        ).hexdigest()
        # Sorted by work_id regardless of input id ordering.
        assert compute_reward_refs(conn, [10, 20]) == [expected_aaa, expected_bbb]
        assert compute_reward_refs(conn, [20, 10]) == [expected_aaa, expected_bbb]

        # Duplicate id, missing row, non-integer/bool id must fail.
        with pytest.raises(BlockValidationError, match="duplicate"):
            compute_reward_refs(conn, [10, 10])
        with pytest.raises(BlockValidationError, match="missing"):
            compute_reward_refs(conn, [10, 999])
        with pytest.raises(BlockValidationError, match="invalid reward id"):
            compute_reward_refs(conn, [True])  # type: ignore[list-item]
        with pytest.raises(BlockValidationError, match="invalid reward id"):
            compute_reward_refs(conn, [-1])

        # Malformed rows must fail.
        conn.execute(
            "INSERT INTO rewards(id, work_id, account, amount) VALUES(?, ?, ?, ?)",
            (30, "wu-bad-acct", b"\x03" * 16, "1.000000000000"),
        )
        with pytest.raises(BlockValidationError, match="account length"):
            compute_reward_refs(conn, [30])
        conn.execute(
            "INSERT INTO rewards(id, work_id, account, amount) VALUES(?, ?, ?, ?)",
            (31, "wu-bad-amt", acct_a, "not-a-decimal"),
        )
        with pytest.raises(BlockValidationError, match="malformed amount"):
            compute_reward_refs(conn, [31])
        conn.execute(
            "INSERT INTO rewards(id, work_id, account, amount) VALUES(?, ?, ?, ?)",
            (32, "", acct_a, "1.000000000000"),
        )
        with pytest.raises(BlockValidationError, match="malformed work_id"):
            compute_reward_refs(conn, [32])
        conn.execute(
            "INSERT INTO rewards(id, work_id, account, amount) VALUES(?, ?, ?, ?)",
            (33, "wu-zero", acct_a, "0"),
        )
        with pytest.raises(BlockValidationError, match="non-positive amount"):
            compute_reward_refs(conn, [33])
    finally:
        conn.close()


def test_v4_valid_block_with_rewards_passes_validate_chain_on_restart(tmp_path):
    db, producer, node, block = _node_with_confirmed_rewards(tmp_path, count=2)
    try:
        assert block["version"] == 4
        assert len(block["reward_ids"]) == 2
        assert len(block["reward_refs"]) == 2
        with node.store.read() as conn:
            assert list(block["reward_refs"]) == compute_reward_refs(
                conn, block["reward_ids"]
            )
    finally:
        node.store.close()

    restarted = NativeNode(db, network="yuki-testnet", producer_key=producer)
    try:
        assert restarted.blocks()[-1] == block
    finally:
        restarted.store.close()


def test_v4_tampered_reward_refs_fails_validate_chain_even_when_resigned(tmp_path):
    db, producer, node, block = _node_with_confirmed_rewards(tmp_path, count=2)
    height = block["height"]
    orig_refs = list(block["reward_refs"])
    try:
        # 1) Direct DB tamper of reward_refs_json fails validation.
        with node.store.transaction() as conn:
            conn.execute(
                "UPDATE blocks SET reward_refs_json = ? WHERE height = ? AND canonical = 1",
                (json.dumps(["aa" * 32, "bb" * 32]), height),
            )
            with pytest.raises(BlockValidationError):
                node._validate_chain(conn)
            raise RuntimeError("rollback")
    except RuntimeError:
        pass

    try:
        # 2) Malicious producer commits arbitrary refs with valid hash & signature.
        with node.store.transaction() as conn:
            _resign_v4_block(
                conn, producer, height, reward_refs=["aa" * 32, "bb" * 32]
            )
            with pytest.raises(BlockValidationError, match="do not match rewards table"):
                node._validate_chain(conn)
            raise RuntimeError("rollback")
    except RuntimeError:
        pass

    try:
        # 3) Malicious producer commits wrong sort order (reversed refs) with valid signature.
        with node.store.transaction() as conn:
            _resign_v4_block(
                conn, producer, height, reward_refs=list(reversed(orig_refs))
            )
            with pytest.raises(BlockValidationError, match="do not match rewards table"):
                node._validate_chain(conn)
            raise RuntimeError("rollback")
    except RuntimeError:
        pass

    try:
        # 4) Malicious producer commits fewer refs than reward_ids with valid signature.
        with node.store.transaction() as conn:
            _resign_v4_block(conn, producer, height, reward_refs=orig_refs[:1])
            with pytest.raises(BlockValidationError, match="count"):
                node._validate_chain(conn)
            raise RuntimeError("rollback")
    except RuntimeError:
        pass

    # Persisted tamper also rejects on full node restart.
    with node.store.transaction() as conn:
        _resign_v4_block(conn, producer, height, reward_refs=["cc" * 32, "dd" * 32])
    node.store.close()
    with pytest.raises(BlockValidationError, match="do not match rewards table"):
        NativeNode(db, network="yuki-testnet", producer_key=producer)


def test_v4_missing_reward_row_duplicate_and_extra_id_fail_validate_chain(tmp_path):
    db, producer, node, block = _node_with_confirmed_rewards(tmp_path, count=2)
    height = block["height"]
    rid0, rid1 = block["reward_ids"]
    try:
        # 1) Missing reward row in rewards table fails _validate_chain.
        with node.store.transaction() as conn:
            conn.execute("DELETE FROM rewards WHERE id = ?", (rid0,))
            with pytest.raises(BlockValidationError, match="missing"):
                node._validate_chain(conn)
            raise RuntimeError("rollback")
    except RuntimeError:
        pass

    try:
        # 2) Duplicate id in reward_ids_json fails _validate_chain.
        with node.store.transaction() as conn:
            conn.execute(
                "UPDATE blocks SET reward_ids_json = ? WHERE height = ? AND canonical = 1",
                (json.dumps([rid0, rid0]), height),
            )
            with pytest.raises(BlockValidationError, match="duplicate"):
                node._validate_chain(conn)
            raise RuntimeError("rollback")
    except RuntimeError:
        pass

    try:
        # 3) Extra id in reward_ids_json fails length check.
        with node.store.transaction() as conn:
            conn.execute(
                "UPDATE blocks SET reward_ids_json = ? WHERE height = ? AND canonical = 1",
                (json.dumps([rid0, rid1, 9999]), height),
            )
            with pytest.raises(BlockValidationError, match="count"):
                node._validate_chain(conn)
            raise RuntimeError("rollback")
    except RuntimeError:
        pass

    try:
        # 4) Missing id in reward_ids_json fails length check.
        with node.store.transaction() as conn:
            conn.execute(
                "UPDATE blocks SET reward_ids_json = ? WHERE height = ? AND canonical = 1",
                (json.dumps([rid0]), height),
            )
            with pytest.raises(BlockValidationError, match="count"):
                node._validate_chain(conn)
            raise RuntimeError("rollback")
    except RuntimeError:
        pass

    try:
        # 5) Swapping reward_ids to a non-existent id fails missing row check.
        with node.store.transaction() as conn:
            conn.execute(
                "UPDATE blocks SET reward_ids_json = ? WHERE height = ? AND canonical = 1",
                (json.dumps([rid0, 9999]), height),
            )
            with pytest.raises(BlockValidationError, match="missing"):
                node._validate_chain(conn)
            raise RuntimeError("rollback")
    except RuntimeError:
        pass

    try:
        # 6) Tampering reward amount in rewards table fails _validate_chain.
        with node.store.transaction() as conn:
            conn.execute(
                "UPDATE rewards SET amount = ? WHERE id = ?",
                ("999.000000000000", rid0),
            )
            with pytest.raises(BlockValidationError, match="do not match rewards table"):
                node._validate_chain(conn)
            raise RuntimeError("rollback")
    except RuntimeError:
        pass

    # Clean DB still validates.
    with node.store.read() as conn:
        node._validate_chain(conn)
    node.store.close()


def test_v3_block_rejects_reward_refs_and_keeps_v3_compatibility(tmp_path):
    db = tmp_path / "v3-compat.db"
    producer = HybridKeyPair.generate()
    node = NativeNode(db, network="yuki-testnet", producer_key=producer)
    try:
        with node.store.transaction() as conn:
            # Rewrite genesis as a valid v3 block (no reward_refs) and verify it passes.
            row = conn.execute(
                "SELECT * FROM blocks WHERE height = 0 AND canonical = 1"
            ).fetchone()
            v3_unsigned = NativeBlock(
                height=0,
                previous_hash=str(row["previous_hash"]),
                state_root=str(row["state_root"]),
                tx_root=str(row["tx_root"]),
                txids=(),
                reward_ids=(),
                producer=str(row["producer"]),
                version=3,
                ledger_root=str(row["ledger_root"]),
                model_root=str(row["model_root"]),
                params_hash=str(row["params_hash"]),
                app_hash=str(row["app_hash"]),
                reward_refs=(),
            )
            sig = producer.sign(
                v3_unsigned.signing_message(), ctx=DOMAIN_NATIVE_BLOCK_SIGN_V3
            )
            conn.execute(
                "UPDATE blocks SET version = 3, hash = ?, signature = ?, "
                "reward_refs_json = NULL WHERE height = 0 AND canonical = 1",
                (v3_unsigned.hash, sig.to_bytes().hex()),
            )
            node._validate_chain(conn)

            # Attaching reward_refs to a v3 block must be rejected.
            conn.execute(
                "UPDATE blocks SET reward_refs_json = ? WHERE height = 0 AND canonical = 1",
                (json.dumps(["aa" * 32]),),
            )
            with pytest.raises(BlockValidationError, match="pre-v4"):
                node._validate_chain(conn)
            raise RuntimeError("rollback")
    except RuntimeError:
        pass
    finally:
        node.store.close()
