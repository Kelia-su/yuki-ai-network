"""Content-addressed data shards and the manifest that lists them.

Independent verification needs the verifier to obtain *the same bytes* the
trainer used.  That only works if data is addressed by its hash and the manifest
pins that hash, so:

* a shard's id is ``sha256(contents)`` — bytes cannot be swapped without the id
  changing;
* the manifest is canonical JSON and carries its own digest;
* every read verifies the hash before returning data, so a corrupted or
  truncated file fails at the boundary instead of halfway through training.

Storage is a local directory here; the same interface maps onto S3/R2/COS later
(put/get/head), which is the point of keeping it behind ``ShardStore``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from . import canonical

DEFAULT_SHARD_BYTES = 64 * 1024 * 1024


class ShardError(ValueError):
    pass


class MissingShard(ShardError):
    pass


class CorruptShard(ShardError):
    pass


def cid_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Shard:
    cid: str
    size: int
    name: str = ""
    license: str = ""

    def __post_init__(self) -> None:
        if len(self.cid) != 64:
            raise ShardError("cid must be a 64-character sha256 hex digest")
        try:
            int(self.cid, 16)
        except ValueError as exc:
            raise ShardError(f"cid is not hex: {self.cid}") from exc
        if self.size < 0:
            raise ShardError("size must not be negative")

    def to_dict(self) -> dict:
        entry = {"cid": self.cid, "size": self.size}
        if self.name:
            entry["name"] = self.name
        if self.license:
            entry["license"] = self.license
        return entry

    @classmethod
    def from_dict(cls, data: dict) -> "Shard":
        return cls(
            cid=str(data["cid"]),
            size=int(data["size"]),
            name=str(data.get("name", "")),
            license=str(data.get("license", "")),
        )


class ShardStore:
    """Local, content-addressed blob store."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, cid: str) -> Path:
        return self.root / cid[:2] / cid

    def put(self, data: bytes, *, name: str = "", license: str = "") -> Shard:
        cid = cid_of(data)
        path = self._path(cid)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
        return Shard(cid=cid, size=len(data), name=name, license=license)

    def has(self, cid: str) -> bool:
        return self._path(cid).exists()

    def get(self, cid: str) -> bytes:
        path = self._path(cid)
        if not path.exists():
            raise MissingShard(f"shard {cid[:12]}… is not in {self.root}")
        data = path.read_bytes()
        if cid_of(data) != cid:
            raise CorruptShard(f"shard {cid[:12]}… does not match its cid")
        return data

    def verify(self, shard: Shard) -> None:
        data = self.get(shard.cid)
        if len(data) != shard.size:
            raise CorruptShard(
                f"shard {shard.cid[:12]}… is {len(data)} bytes, manifest says {shard.size}"
            )


@dataclass
class Manifest:
    """The set of shards a task depends on, plus its own digest."""

    name: str
    shards: list[Shard] = field(default_factory=list)
    digest: str = ""

    def __post_init__(self) -> None:
        seen = set()
        for shard in self.shards:
            if shard.cid in seen:
                raise ShardError(f"duplicate shard {shard.cid[:12]}…")
            seen.add(shard.cid)

    @property
    def total_bytes(self) -> int:
        return sum(shard.size for shard in self.shards)

    def to_dict(self) -> dict:
        payload = {
            "version": 1,
            "name": self.name,
            "total_bytes": self.total_bytes,
            "shards": [shard.to_dict() for shard in sorted(self.shards, key=lambda item: item.cid)],
        }
        payload["digest"] = hashlib.sha256(
            canonical.tagged(canonical.DOMAIN_SETTLEMENT_MANIFEST, canonical.canonical_json(payload))
        ).hexdigest()
        return payload

    @classmethod
    def from_dict(cls, data: dict) -> "Manifest":
        manifest = cls(
            name=str(data["name"]),
            shards=[Shard.from_dict(item) for item in data.get("shards", [])],
        )
        recomputed = manifest.to_dict()["digest"]
        if data.get("digest") != recomputed:
            raise ShardError("manifest digest mismatch: the manifest was modified")
        manifest.digest = recomputed
        return manifest

    @property
    def cid(self) -> str:
        return self.to_dict()["digest"]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Manifest":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def build_manifest(
    store: ShardStore,
    blobs: dict[str, bytes],
    *,
    name: str,
    license: str = "",
) -> Manifest:
    """Store every blob and return the manifest that pins them."""
    shards = [store.put(data, name=key, license=license) for key, data in blobs.items()]
    manifest = Manifest(name=name, shards=shards)
    manifest.digest = manifest.to_dict()["digest"]
    return manifest


def ensure_available(store: ShardStore, manifest: Manifest) -> None:
    """Fail loudly if any shard is missing or does not match its hash."""
    missing = [shard for shard in manifest.shards if not store.has(shard.cid)]
    if missing:
        raise MissingShard(
            f"{len(missing)} of {len(manifest.shards)} shards missing, first {missing[0].cid[:12]}…"
        )
    for shard in manifest.shards:
        store.verify(shard)
