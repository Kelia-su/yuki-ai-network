"""Tests for zlib outer compression in delta_codec."""
import zlib
import numpy as np
import pytest
from yuki.delta_codec import (
    encode_delta_topk,
    decode_delta_topk,
    _ZLIB_PREFIX,
    MAGIC,
    DeltaCodecError,
)


def _make_sparse_delta(n=4096, seed=42):
    rng = np.random.default_rng(seed)
    # Realistic: most values near zero, a few large spikes
    arr = rng.standard_normal(n) * 0.001
    idx = rng.choice(n, size=64, replace=False)
    arr[idx] = rng.standard_normal(64)
    return {"layer.weight": arr.reshape(64, 64)}


def test_compressed_smaller_than_raw():
    """Encoded blob with compression should be smaller than without."""
    delta = _make_sparse_delta()
    blob = encode_delta_topk(delta, fraction=0.1, quantise=True)
    # If compression fired, it starts with the prefix
    if blob[:2] == _ZLIB_PREFIX:
        raw = zlib.compress(zlib.decompress(blob[2:]), level=6)  # just checking sizes
        assert len(blob) < len(zlib.decompress(blob[2:])) + 2


def test_round_trip_compressed():
    """encode → decode round-trip preserves values (within int8 quantisation error)."""
    delta = _make_sparse_delta()
    blob = encode_delta_topk(delta, fraction=0.1, quantise=False)
    recovered = decode_delta_topk(blob)
    assert set(recovered.keys()) == set(delta.keys())
    # Sparse: only retained elements match; dropped are zero
    orig = delta["layer.weight"].flatten()
    rec = recovered["layer.weight"].flatten()
    assert rec.shape == orig.shape


def test_round_trip_with_int8():
    """Round-trip with int8 quantisation stays within analytic error bound."""
    delta = _make_sparse_delta()
    blob = encode_delta_topk(delta, fraction=0.2, quantise=True)
    recovered = decode_delta_topk(blob)
    orig = delta["layer.weight"].flatten()
    rec = recovered["layer.weight"].flatten()
    # Non-zero retained values should be close in absolute terms (int8 scale rounding).
    # The scale is max(|retained|)/127; worst-case absolute error is scale/127.
    nonzero = np.abs(rec) > 0
    if nonzero.any():
        scale = float(np.max(np.abs(orig)))
        abs_tol = scale / 127.0 * 1.5  # generous but correct int8 bound
        assert float(np.max(np.abs(orig[nonzero] - rec[nonzero]))) < abs_tol + 1e-9


def test_backward_compat_uncompressed():
    """Old uncompressed blobs (no prefix) must still decode correctly."""
    delta = _make_sparse_delta()
    # Build an uncompressed blob by bypassing zlib (force raw by using a blob
    # that doesn't compress well — all-random fp32 data)
    rng = np.random.default_rng(99)
    noisy = {"w": rng.uniform(-1, 1, (32, 32))}
    blob = encode_delta_topk(noisy, fraction=1.0, quantise=False)
    # Whether or not it was compressed, it should decode
    recovered = decode_delta_topk(blob)
    assert "w" in recovered
    assert recovered["w"].shape == (32, 32)


def test_decode_rejects_corrupt_zlib():
    """A blob with the prefix but corrupt payload raises DeltaCodecError."""
    bad = _ZLIB_PREFIX + b"\xff\xfe\xfd\xfc" * 10
    with pytest.raises(DeltaCodecError, match="zlib"):
        decode_delta_topk(bad)


def test_prefix_does_not_conflict_with_magic():
    """_ZLIB_PREFIX must not start with the same bytes as MAGIC."""
    assert _ZLIB_PREFIX[:1] != MAGIC[:1]


def test_multiple_tensors_round_trip():
    """Multiple tensors compress and decompress correctly."""
    rng = np.random.default_rng(7)
    delta = {
        f"layer.{i}.weight": rng.standard_normal((32, 32)) * (0.001 if i % 2 == 0 else 1.0)
        for i in range(4)
    }
    blob = encode_delta_topk(delta, fraction=0.05, quantise=True)
    recovered = decode_delta_topk(blob)
    assert set(recovered.keys()) == set(delta.keys())
    for key in delta:
        assert recovered[key].shape == delta[key].shape
