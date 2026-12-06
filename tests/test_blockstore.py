"""Block persistence and finality marking."""

from __future__ import annotations

import types
from decimal import Decimal

import pytest

from yuki.blockstore import APPEAL_SLOTS, BlockStore, BlockStoreError
from yuki.chain import build_block, sign_block
from yuki.crypto import HybridKeyPair


def manifest(index: int):
    return types.SimpleNamespace(
        day=index, cap=Decimal("10"), denominator=Decimal("3840"),
        user_total=Decimal("9.9"), treasury=Decimal("0.1"), unissued=Decimal("0"),
        digest=bytes([index % 256]) * 32, leaf_root=bytes([(index + 1) % 256]) * 32,
    )


@pytest.fixture()
def producer():
    return HybridKeyPair.generate()


def make_chain(store: BlockStore, producer, count: int = 3) -> None:
    previous = None
    for index in range(count):
        header = sign_block(build_block(previous, manifest(index), slot=index, signer=producer), producer)
        store.append(header)
        previous = header


def test_append_and_reload(tmp_path, producer):
    store = BlockStore(tmp_path / "blocks.jsonl")
    make_chain(store, producer, 3)
    assert store.height() == 2

    reopened = BlockStore(tmp_path / "blocks.jsonl")
    headers = reopened.load()
    assert [header.index for header in headers] == [0, 1, 2]
    assert reopened.height() == 2


def test_resume_continues_the_chain(tmp_path, producer):
    store = BlockStore(tmp_path / "blocks.jsonl")
    make_chain(store, producer, 2)
    head = store.head()
    next_header = sign_block(build_block(head, manifest(2), slot=2, signer=producer), producer)
    store.append(next_header)
    assert store.height() == 2
    assert store.load()[-1].previous_hash == head.hash


def test_gap_and_broken_link_are_rejected(tmp_path, producer):
    store = BlockStore(tmp_path / "blocks.jsonl")
    make_chain(store, producer, 2)
    head = store.head()
    skipped = sign_block(build_block(head, manifest(5), slot=5, signer=producer), producer)
    # Simulate a gap by rewriting the header index and hash fields.
    bad = type(skipped)(**{**skipped.__dict__, "index": 9})
    with pytest.raises(BlockStoreError):
        store.append(bad)


def test_finality_follows_the_appeal_window(tmp_path, producer):
    store = BlockStore(tmp_path / "blocks.jsonl")
    make_chain(store, producer, 4)
    assert store.final_height(10) == -1
    assert store.final_height(APPEAL_SLOTS) == 0
    assert store.final_height(APPEAL_SLOTS + 10) == 3


def test_marker_cannot_claim_a_future_block(tmp_path, producer):
    store = BlockStore(tmp_path / "blocks.jsonl")
    make_chain(store, producer, 2)
    store.mark_final(APPEAL_SLOTS + 10)
    store.audit_finality(APPEAL_SLOTS + 10)
    with pytest.raises(BlockStoreError):
        store.audit_finality(5)


def test_empty_store(tmp_path):
    store = BlockStore(tmp_path / "blocks.jsonl")
    assert store.load() == []
    assert store.height() == -1
    assert store.final_height(APPEAL_SLOTS * 10) == -1
