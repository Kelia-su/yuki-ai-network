"""Top-k sparsification + int8 quantisation codec for training deltas.

Design
------
A full training delta (all float64 parameter differences) can be hundreds of MB
for a 500M-parameter model.  Top-k sparsification keeps only the
``ceil(total_elements * fraction)`` elements with the largest absolute values
and zeros the rest.  Optional int8 quantisation further compresses the retained
values by a factor of ~8 at the cost of a bounded rounding error.

The codec is STRICTLY OPT-IN.  When ``encode_evidence`` is called without
``delta_codec="topk"``, the evidence format is byte-identical to the original.
``parse_evidence`` detects the ``delta_codec`` header key and reconstructs the
full (sparse) delta dict automatically; all downstream callers (audit, fp16
guard, delta_digest) see a normal numpy array dict.

Wire format (after the evidence header, instead of raw float64 tensors)
-----------------------------------------------------------------------
  8  bytes  magic  YUKIDLTA
  4  bytes  version  uint32-LE = 1
  4  bytes  tensor count  uint32-LE
  per tensor:
    2  bytes  name length  uint16-LE
    N  bytes  name  UTF-8
    4  bytes  ndim  uint32-LE
    ndim × 4  bytes  shape  uint32-LE each
    1  byte   dtype tag  0=fp32-sparse, 1=int8-scaled
    if 0 (fp32-sparse):
      4  bytes  k  uint32-LE
      k × 4  bytes  flat indices  uint32-LE
      k × 4  bytes  float32 values
    if 1 (int8-scaled):
      8  bytes  scale  float64-LE
      4  bytes  k  uint32-LE
      k × 4  bytes  flat indices  uint32-LE
      k × 1  bytes  int8 values
  4  bytes  CRC-32 of all bytes before it  uint32-LE

Top-k tie-breaking: sort by (abs_value DESC, flat_index ASC) — deterministic.

Analytic error bound
--------------------
``codec_error_bound(delta, fraction, quantise)`` computes:

  relative_l2 = sqrt(dropped_sq + quantise_sq) / max(||delta||_2, eps)

where:
  dropped_sq  = sum of squared values NOT retained (the energy we threw away)
  quantise_sq = sum over retained values of (scale/254)^2  (worst-case int8
                rounding is ±scale/254; we over-bound all k values)
"""

from __future__ import annotations

import math
import struct
import zlib
from typing import Mapping

import numpy as np

MAGIC = b"YUKIDLTA"
CODEC_VERSION = 1

# Outer zlib compression prefix (2 magic bytes that cannot appear at the
# start of an uncompressed delta blob, since YUKIDLTA starts with 0x59).
# When encode_delta_topk produces a blob that is smaller after zlib level-6
# compression, the compressed form is stored with this prefix prepended.
# decode_delta_topk detects the prefix and decompresses before parsing,
# remaining fully backward compatible with uncompressed blobs.
_ZLIB_PREFIX = b"\x1f\x9c"

# Hard cap on decompressed delta size to prevent zip-bomb DoS/OOM.
# A legitimate top-k delta for a 7B-param model (fp32) is at most ~28 GB;
# for the prototype's CPU workloads the realistic ceiling is well under 1 GB.
# 256 MB is a generous safety margin while still blocking malicious payloads.
MAX_DECOMPRESSED_BYTES = 256 * 1024 * 1024  # 256 MB

_DTYPE_FP32 = 0
_DTYPE_INT8_SCALED = 1

_MAX_TENSOR_NDIM = 8                   # prevent stack-overflow in shape unpacking
_MAX_TENSOR_ELEMENTS = 128 * 1024 * 1024  # 128M elements ≈ 1 GB at fp64
# The per-tensor cap alone does not bound total allocation: a blob can name
# thousands of tensors, each under the cap, and the cumulative allocation is
# n_tensors × per-tensor bytes.  Cap both the tensor count and the total
# elements across the whole blob so decoding a ~500-byte header cannot
# request tens of gigabytes.
_MAX_TENSORS = 4096
_MAX_TOTAL_ELEMENTS = 512 * 1024 * 1024  # 512M elements ≈ 4 GB at fp64


class DeltaCodecError(ValueError):
    """Raised for malformed or unsupported codec blobs."""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _topk_indices(flat: np.ndarray, k: int) -> np.ndarray:
    """Return flat indices of the top-k elements by abs value, ties by index asc."""
    if k >= flat.size:
        return np.arange(flat.size, dtype=np.uint32)
    # argpartition is O(n); then sort just the top-k slice
    abs_vals = np.abs(flat)
    part = np.argpartition(abs_vals, flat.size - k)[flat.size - k:]
    # sort by (-abs_val, index) for determinism
    order = np.lexsort((part, -abs_vals[part]))
    return np.sort(part[order][:k]).astype(np.uint32)


def _encode_tensor(name: str, array: np.ndarray, *, fraction: float, quantise: bool) -> bytes:
    flat = array.flatten().astype(np.float64)
    total = flat.size
    k = int(math.ceil(total * fraction))
    k = max(0, min(k, total))

    indices = _topk_indices(flat, k)
    values = flat[indices]

    name_bytes = name.encode("utf-8")
    if len(name_bytes) > 65535:
        raise DeltaCodecError(f"tensor name too long: {name!r}")
    shape = array.shape
    ndim = len(shape)

    parts: list[bytes] = []
    parts.append(struct.pack("<H", len(name_bytes)))
    parts.append(name_bytes)
    parts.append(struct.pack("<I", ndim))
    for s in shape:
        parts.append(struct.pack("<I", s))

    if quantise and k > 0:
        scale = float(np.max(np.abs(values))) if k > 0 else 1.0
        if scale == 0.0:
            scale = 1.0
        # symmetric int8: map [-scale, scale] → [-127, 127]
        quantised = np.clip(np.round(values / scale * 127.0), -127, 127).astype(np.int8)
        parts.append(struct.pack("<B", _DTYPE_INT8_SCALED))
        parts.append(struct.pack("<d", scale))
        parts.append(struct.pack("<I", k))
        parts.append(indices.astype(np.uint32).tobytes())
        parts.append(quantised.tobytes())
    else:
        values_fp32 = values.astype(np.float32)
        parts.append(struct.pack("<B", _DTYPE_FP32))
        parts.append(struct.pack("<I", k))
        parts.append(indices.astype(np.uint32).tobytes())
        parts.append(values_fp32.tobytes())

    return b"".join(parts)


def _decode_tensor(data: bytes, offset: int, *,
                   total_so_far: int = 0) -> tuple[str, np.ndarray, int]:
    """Parse one tensor from data starting at offset; return (name, array, new_offset).

    ``total_so_far`` is the cumulative element count already allocated for
    earlier tensors in this blob; the cross-tensor budget is enforced **before**
    the ``np.zeros`` allocation so a crafted header can never trigger the
    allocation it intends to exhaust.
    """
    try:
        name_len = struct.unpack_from("<H", data, offset)[0]
        offset += 2
        name = data[offset: offset + name_len].decode("utf-8")
        offset += name_len
        ndim = struct.unpack_from("<I", data, offset)[0]
        offset += 4
        if ndim > _MAX_TENSOR_NDIM:
            raise DeltaCodecError(
                f"tensor ndim {ndim} exceeds maximum {_MAX_TENSOR_NDIM}")
        shape = struct.unpack_from(f"<{ndim}I", data, offset)
        offset += 4 * ndim
        total = math.prod(shape) if shape else 1
        if total > _MAX_TENSOR_ELEMENTS:
            raise DeltaCodecError(
                f"tensor element count {total} exceeds maximum {_MAX_TENSOR_ELEMENTS}")
        if total_so_far + total > _MAX_TOTAL_ELEMENTS:
            raise DeltaCodecError(
                f"cumulative tensor element count {total_so_far + total} "
                f"exceeds maximum {_MAX_TOTAL_ELEMENTS}")
        dtype_tag = struct.unpack_from("<B", data, offset)[0]
        offset += 1
    except struct.error as exc:
        raise DeltaCodecError(f"truncated tensor header: {exc}") from exc

    out = np.zeros(total, dtype=np.float64)

    if dtype_tag == _DTYPE_FP32:
        try:
            k = struct.unpack_from("<I", data, offset)[0]
            offset += 4
            indices = np.frombuffer(data, dtype=np.uint32, count=k, offset=offset)
            offset += 4 * k
            values = np.frombuffer(data, dtype=np.float32, count=k, offset=offset).astype(np.float64)
            offset += 4 * k
        except (struct.error, ValueError) as exc:
            raise DeltaCodecError(f"truncated fp32 tensor data: {exc}") from exc
        if k > 0 and not np.all(np.isfinite(values)):
            raise DeltaCodecError(
                f"tensor {name!r} fp32 values contain NaN or Inf")
    elif dtype_tag == _DTYPE_INT8_SCALED:
        try:
            scale = struct.unpack_from("<d", data, offset)[0]
            offset += 8
            if not math.isfinite(scale) or scale < 0:
                raise DeltaCodecError(
                    f"int8 scale must be finite and non-negative, got {scale!r}")
            k = struct.unpack_from("<I", data, offset)[0]
            offset += 4
            indices = np.frombuffer(data, dtype=np.uint32, count=k, offset=offset)
            offset += 4 * k
            q = np.frombuffer(data, dtype=np.int8, count=k, offset=offset).astype(np.float64)
            offset += k
            values = q / 127.0 * scale
        except (struct.error, ValueError) as exc:
            raise DeltaCodecError(f"truncated int8 tensor data: {exc}") from exc
    else:
        raise DeltaCodecError(f"unknown dtype tag: {dtype_tag}")

    if k > 0:
        if int(np.max(indices)) >= total:
            raise DeltaCodecError("tensor index out of range")
        out[indices] = values

    return name, out.reshape(shape), offset


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def encode_delta_topk(
    delta: Mapping[str, np.ndarray],
    *,
    fraction: float,
    quantise: bool = True,
    seed: bytes | None = None,  # reserved, unused
) -> bytes:
    """Encode a delta dict as a top-k sparse blob.

    Parameters
    ----------
    delta:
        Dict of tensor name → numpy array (any numeric dtype; treated as float64).
    fraction:
        Fraction of elements to retain per tensor; must be in (0, 1].
    quantise:
        If True, retained values are stored as int8 with a per-tensor scale.
    seed:
        Reserved for future deterministic tie-breaking; currently unused.

    Returns
    -------
    bytes
        Self-describing blob with magic, version, per-tensor data and CRC-32.
    """
    if not (0 < fraction <= 1.0):
        raise DeltaCodecError(f"fraction must be in (0, 1], got {fraction}")

    parts: list[bytes] = [MAGIC, struct.pack("<II", CODEC_VERSION, len(delta))]
    for name in sorted(delta):
        arr = np.asarray(delta[name], dtype=np.float64)
        parts.append(_encode_tensor(name, arr, fraction=fraction, quantise=quantise))

    body = b"".join(parts)
    crc = zlib.crc32(body) & 0xFFFFFFFF
    raw = body + struct.pack("<I", crc)
    # Apply outer zlib compression when it reduces size (sparse integer data
    # typically compresses 3-5× at level 6; dense fp32 blobs may not).
    compressed = _ZLIB_PREFIX + zlib.compress(raw, level=6)
    return compressed if len(compressed) < len(raw) else raw


def decode_delta_topk(blob: bytes) -> dict[str, np.ndarray]:
    """Decode a top-k codec blob back to a full (sparse) delta dict.

    Accepts both uncompressed blobs (starting with MAGIC) and zlib-compressed
    blobs (starting with _ZLIB_PREFIX).  Dropped elements are zero.
    Raises ``DeltaCodecError`` on any malformed input.
    """
    if blob[:2] == _ZLIB_PREFIX:
        try:
            dobj = zlib.decompressobj()
            blob = dobj.decompress(blob[2:], MAX_DECOMPRESSED_BYTES)
            if dobj.unconsumed_tail:
                raise DeltaCodecError(
                    f"decompressed delta exceeds {MAX_DECOMPRESSED_BYTES} bytes "
                    "(possible zip bomb)"
                )
        except zlib.error as exc:
            raise DeltaCodecError(f"zlib decompression failed: {exc}") from exc
    if len(blob) < len(MAGIC) + 12:
        raise DeltaCodecError("blob too short to be a valid codec blob")
    if not blob.startswith(MAGIC):
        raise DeltaCodecError(f"wrong magic: expected {MAGIC!r}, got {blob[:8]!r}")

    # verify CRC
    crc_stored = struct.unpack_from("<I", blob, len(blob) - 4)[0]
    crc_computed = zlib.crc32(blob[:-4]) & 0xFFFFFFFF
    if crc_stored != crc_computed:
        raise DeltaCodecError(
            f"CRC-32 mismatch: stored 0x{crc_stored:08x}, computed 0x{crc_computed:08x}")

    offset = len(MAGIC)
    try:
        version, n_tensors = struct.unpack_from("<II", blob, offset)
        offset += 8
    except struct.error as exc:
        raise DeltaCodecError(f"truncated header: {exc}") from exc

    if version != CODEC_VERSION:
        raise DeltaCodecError(f"unsupported codec version: {version}")
    if n_tensors > _MAX_TENSORS:
        raise DeltaCodecError(
            f"tensor count {n_tensors} exceeds maximum {_MAX_TENSORS}")

    delta: dict[str, np.ndarray] = {}
    total_elements = 0
    for _ in range(n_tensors):
        # Pass the running total down so the cross-tensor budget is enforced
        # before each tensor's allocation, not after it.
        name, arr, offset = _decode_tensor(blob, offset, total_so_far=total_elements)
        if name in delta:
            raise DeltaCodecError(f"duplicate tensor name: {name!r}")
        total_elements += int(arr.size)
        delta[name] = arr

    # offset should now be at the CRC field
    if offset != len(blob) - 4:
        raise DeltaCodecError(
            f"unexpected trailing bytes: offset={offset}, blob_len={len(blob)}")

    return delta


def codec_error_bound(
    delta: Mapping[str, np.ndarray],
    fraction: float,
    quantise: bool,
) -> float:
    """Analytic upper bound on relative-L2 of (original − decoded) / ‖original‖₂.

    Two sources of error:
    1. Dropped elements: their squared values contribute directly to ‖error‖².
    2. Quantisation rounding: each retained value rounded to int8 has worst-case
       error ±scale/127, so the per-tensor contribution is k × (scale/127)².

    Returns 0.0 when the original delta is all-zero (no error possible).
    """
    if not (0 < fraction <= 1.0):
        raise DeltaCodecError(f"fraction must be in (0, 1], got {fraction}")

    total_sq = 0.0
    dropped_sq = 0.0
    quant_sq = 0.0

    for name in sorted(delta):
        flat = np.asarray(delta[name], dtype=np.float64).flatten()
        total_sq += float(np.sum(flat ** 2))
        n = flat.size
        k = int(math.ceil(n * fraction))
        k = max(0, min(k, n))

        # find dropped elements
        if k < n:
            abs_vals = np.abs(flat)
            part = np.argpartition(abs_vals, n - k)[n - k:]
            kept_mask = np.zeros(n, dtype=bool)
            kept_mask[part] = True
            dropped_sq += float(np.sum(flat[~kept_mask] ** 2))
        # else all elements kept: dropped_sq contribution = 0

        if quantise and k > 0:
            abs_vals = np.abs(flat)
            part = np.argpartition(abs_vals, n - k)[n - k:]
            scale = float(np.max(np.abs(flat[part]))) if k > 0 else 0.0
            if scale > 0:
                # worst-case rounding is ±scale/127
                quant_sq += k * (scale / 127.0) ** 2

    norm = math.sqrt(max(total_sq, 1e-300))
    error = math.sqrt(dropped_sq + quant_sq)
    return error / norm
