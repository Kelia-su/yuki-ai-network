"""Content-addressed artefact storage for parameter deltas.

The HTTP share carries a *pointer*, not the weights: uploading tens of megabytes
inside a POST is wasteful and fragile.  The miner uploads the encoded delta to
the store, gets a content id back, and puts that id plus its sha256 in the
signed share.  The pool then:

1. fetches by id (which must equal the sha256 of the bytes);
2. checks the digest against the one the miner signed;
3. decodes and hands the arrays to the auditor.

Encoding is the same canonical layout used for the delta digest, so a byte-level
change anywhere invalidates both the digest and the decode.
"""

from __future__ import annotations

import hashlib
from typing import Mapping

import numpy as np

from . import canonical
from .shards import ShardStore


class ArtefactError(ValueError):
    pass


def encode_delta(delta: Mapping[str, np.ndarray]) -> bytes:
    parts = []
    for name in sorted(delta):
        array = np.ascontiguousarray(delta[name], dtype="<f8")
        parts.append(
            canonical.blob(name.encode())
            + canonical.u32(array.ndim)
            + b"".join(canonical.u32(size) for size in array.shape)
            + array.tobytes()
        )
    return b"".join(parts)


def decode_delta(blob: bytes) -> dict[str, np.ndarray]:
    reader = canonical.Reader(blob)
    delta: dict[str, np.ndarray] = {}
    while reader.remaining:
        name = reader.blob(field="tensor name").decode("utf-8")
        ndim = reader.u32(field="ndim")
        if ndim == 0 or ndim > 8:
            raise ArtefactError(f"{name}: implausible rank {ndim}")
        shape = tuple(reader.u32(field="dim") for _ in range(ndim))
        count = 1
        for size in shape:
            count *= size
        data = reader.take(count * 8, field=f"{name} data")
        delta[name] = np.frombuffer(data, dtype="<f8").reshape(shape).copy()
    return delta


class ArtefactStore:
    """Thin wrapper over the shard store: content id == sha256 of the bytes."""

    def __init__(self, root) -> None:
        self._shards = ShardStore(root)

    def upload(self, delta: Mapping[str, np.ndarray]) -> tuple[str, bytes]:
        blob = encode_delta(delta)
        shard = self._shards.put(blob, name="delta")
        return shard.cid, blob

    def fetch(self, cid: str, *, expected_digest: bytes | None = None) -> dict[str, np.ndarray]:
        try:
            blob = self._shards.get(cid)
        except Exception as exc:  # noqa: BLE001 - missing or corrupt
            raise ArtefactError(f"cannot fetch artefact {cid[:12]}…: {exc}") from exc
        if expected_digest is not None and hashlib.sha256(blob).digest() != expected_digest:
            raise ArtefactError("artefact digest does not match the signed share")
        return decode_delta(blob)

    def has(self, cid: str) -> bool:
        return self._shards.has(cid)
