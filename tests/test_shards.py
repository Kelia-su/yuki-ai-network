"""Content-addressed shards and manifests: tamper detection and availability."""

from __future__ import annotations

import json

import pytest

from yuki.shards import (
    CorruptShard,
    Manifest,
    MissingShard,
    ShardError,
    ShardStore,
    build_manifest,
    cid_of,
    ensure_available,
)


def store(tmp_path) -> ShardStore:
    return ShardStore(tmp_path / "store")


def test_put_and_get_roundtrip(tmp_path):
    shards = store(tmp_path)
    data = b"hello yuki" * 1000
    shard = shards.put(data, name="shard-0", license="CC0")
    assert shard.cid == cid_of(data)
    assert shards.get(shard.cid) == data
    assert shards.has(shard.cid)


def test_same_bytes_produce_one_shard(tmp_path):
    shards = store(tmp_path)
    first = shards.put(b"duplicate")
    second = shards.put(b"duplicate")
    assert first.cid == second.cid
    assert len(list((tmp_path / "store").rglob("*.*"))) == 0  # no temp files left behind


def test_corrupt_shard_is_detected(tmp_path):
    shards = store(tmp_path)
    shard = shards.put(b"original payload")
    path = tmp_path / "store" / shard.cid[:2] / shard.cid
    path.write_bytes(b"tampered payload!")
    with pytest.raises(CorruptShard):
        shards.get(shard.cid)


def test_missing_shard_raises(tmp_path):
    shards = store(tmp_path)
    with pytest.raises(MissingShard):
        shards.get("0" * 64)


def test_manifest_digest_is_stable_and_detects_edits(tmp_path):
    shards = store(tmp_path)
    manifest = build_manifest(shards, {"a": b"alpha", "b": b"beta"}, name="corpus-1", license="CC-BY")
    payload = manifest.to_dict()
    restored = Manifest.from_dict(payload)
    assert restored.digest == payload["digest"]
    assert restored.total_bytes == 9
    assert len(restored.shards) == 2

    payload["shards"][0]["size"] = 999
    with pytest.raises(ShardError):
        Manifest.from_dict(payload)


def test_manifest_roundtrip_through_disk(tmp_path):
    shards = store(tmp_path)
    manifest = build_manifest(shards, {"x": b"x" * 100}, name="tiny")
    path = tmp_path / "manifest.json"
    manifest.save(path)
    loaded = Manifest.load(path)
    assert loaded.cid == manifest.cid
    assert loaded.total_bytes == 100


def test_duplicate_shard_in_manifest_is_rejected():
    from yuki.shards import Shard

    shard = Shard(cid="a" * 64, size=1)
    with pytest.raises(ShardError):
        Manifest(name="dup", shards=[shard, shard])


def test_ensure_available_passes_when_complete(tmp_path):
    shards = store(tmp_path)
    manifest = build_manifest(shards, {"one": b"1", "two": b"2"}, name="ok")
    ensure_available(shards, manifest)


def test_ensure_available_reports_missing(tmp_path):
    shards = store(tmp_path)
    manifest = build_manifest(shards, {"one": b"1", "two": b"2"}, name="gap")
    (tmp_path / "store" / manifest.shards[0].cid[:2] / manifest.shards[0].cid).unlink()
    with pytest.raises(MissingShard):
        ensure_available(shards, manifest)


def test_ensure_available_reports_corruption(tmp_path):
    shards = store(tmp_path)
    manifest = build_manifest(shards, {"one": b"1"}, name="bad")
    path = tmp_path / "store" / manifest.shards[0].cid[:2] / manifest.shards[0].cid
    path.write_bytes(b"9")
    with pytest.raises(CorruptShard):
        ensure_available(shards, manifest)


def test_manifest_json_is_canonical(tmp_path):
    shards = store(tmp_path)
    manifest = build_manifest(shards, {"b": b"2", "a": b"1"}, name="canon")
    text = json.dumps(manifest.to_dict(), sort_keys=True)
    assert '"digest"' in text
    # Same inputs, different insertion order -> same digest.
    other = build_manifest(store(tmp_path / "second"), {"a": b"1", "b": b"2"}, name="canon")
    assert other.cid == manifest.cid
