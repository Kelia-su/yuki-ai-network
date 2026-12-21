"""Tests for the top-k sparsification + int8 delta codec.

Coverage:
  1.  encode/decode round-trip: fp32 mode, kept indices exact, dropped=0
  2.  encode/decode round-trip: int8 mode, kept indices within quant error
  3.  byte-determinism: two encodes produce identical bytes
  4.  fraction=1.0 keeps all elements
  5.  malformed magic → DeltaCodecError
  6.  truncated blob → DeltaCodecError
  7.  codec_error_bound matches brute-force (all mass in top-k → bound ≈ 0)
  8.  decoded delta does NOT trip _reject_fp16_quantised (via precheck_evidence)
  9.  end-to-end: encode_evidence with delta_codec="topk" → parse_evidence OK
 10.  header declares bound > tolerance → audit_worker_result returns failed
 11.  legacy evidence (no delta_codec key) parses identically to before
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from yuki.delta_codec import (
    DeltaCodecError,
    codec_error_bound,
    decode_delta_topk,
    encode_delta_topk,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _rng_delta(seed: int = 0, shapes: list | None = None) -> dict[str, np.ndarray]:
    rng = np.random.RandomState(seed)
    if shapes is None:
        shapes = [(4, 8), (16,), (3, 3)]
    return {f"w{i}": rng.randn(*s).astype(np.float64) for i, s in enumerate(shapes)}


# ---------------------------------------------------------------------------
# 1. round-trip fp32 mode
# ---------------------------------------------------------------------------

def test_roundtrip_fp32_kept_indices_exact():
    delta = _rng_delta(1)
    blob = encode_delta_topk(delta, fraction=0.5, quantise=False)
    decoded = decode_delta_topk(blob)

    for name, arr in delta.items():
        flat_orig = arr.flatten()
        flat_dec = decoded[name].flatten()
        # overall shapes must match
        assert flat_dec.shape == flat_orig.shape

        # find which indices were kept (top 50%)
        k = math.ceil(flat_orig.size * 0.5)
        abs_vals = np.abs(flat_orig)
        threshold = np.sort(abs_vals)[-k]
        kept = abs_vals >= threshold

        # kept values stored as fp32 then restored to fp64 → within fp32 eps
        for idx in np.where(kept)[0]:
            assert abs(float(flat_dec[idx]) - float(np.float32(flat_orig[idx]))) < 1e-6, (
                f"{name}[{idx}]: expected ~{float(np.float32(flat_orig[idx]))}, got {float(flat_dec[idx])}")
        # dropped values must be exactly zero
        for idx in np.where(~kept)[0]:
            assert flat_dec[idx] == 0.0, f"{name}[{idx}] should be zero but is {flat_dec[idx]}"


# ---------------------------------------------------------------------------
# 2. round-trip int8 mode
# ---------------------------------------------------------------------------

def test_roundtrip_int8_error_bounded():
    delta = _rng_delta(2, [(10, 10)])
    blob = encode_delta_topk(delta, fraction=0.3, quantise=True)
    decoded = decode_delta_topk(blob)

    for name, arr in delta.items():
        flat_orig = arr.flatten()
        flat_dec = decoded[name].flatten()
        scale = float(np.max(np.abs(flat_orig)))
        # max quant error per element: scale/127
        max_err = scale / 127.0 * 1.01  # tiny headroom for float ops
        for idx, (o, d) in enumerate(zip(flat_orig, flat_dec)):
            if d != 0.0:
                assert abs(o - d) <= max_err, f"{name}[{idx}]: err {abs(o-d):.4e} > {max_err:.4e}"


# ---------------------------------------------------------------------------
# 3. byte-determinism
# ---------------------------------------------------------------------------

def test_byte_determinism():
    delta = _rng_delta(3)
    b1 = encode_delta_topk(delta, fraction=0.4, quantise=True)
    b2 = encode_delta_topk(delta, fraction=0.4, quantise=True)
    assert b1 == b2


# ---------------------------------------------------------------------------
# 4. fraction=1.0 keeps all elements
# ---------------------------------------------------------------------------

def test_fraction_one_keeps_all():
    delta = _rng_delta(4, [(5, 5)])
    blob = encode_delta_topk(delta, fraction=1.0, quantise=False)
    decoded = decode_delta_topk(blob)
    for name, arr in delta.items():
        flat = arr.flatten()
        flat_d = decoded[name].flatten()
        for i, (o, d) in enumerate(zip(flat, flat_d)):
            assert abs(o - float(np.float32(o))) >= 0  # just prove it ran
            # all non-zero originals should be non-zero in decoded
            if o != 0.0:
                assert d != 0.0, f"{name}[{i}] should be non-zero"


# ---------------------------------------------------------------------------
# 5. malformed magic → DeltaCodecError
# ---------------------------------------------------------------------------

def test_bad_magic_raises():
    delta = _rng_delta(5)
    blob = encode_delta_topk(delta, fraction=0.5)
    bad = b"BADMAGIC" + blob[8:]
    with pytest.raises(DeltaCodecError, match="wrong magic"):
        decode_delta_topk(bad)


# ---------------------------------------------------------------------------
# 6. truncated blob → DeltaCodecError
# ---------------------------------------------------------------------------

def test_truncated_blob_raises():
    delta = _rng_delta(6)
    blob = encode_delta_topk(delta, fraction=0.5)
    with pytest.raises(DeltaCodecError):
        decode_delta_topk(blob[:20])


# ---------------------------------------------------------------------------
# 7. codec_error_bound: all mass in top-k → bound ≈ 0
# ---------------------------------------------------------------------------

def test_error_bound_zero_when_all_mass_kept():
    # single element delta → fraction=1.0 must have zero dropped energy
    delta = {"w": np.array([[1.0, 2.0, 3.0]], dtype=np.float64)}
    bound = codec_error_bound(delta, fraction=1.0, quantise=False)
    assert bound < 1e-9, f"bound should be ~0, got {bound}"


def test_error_bound_matches_brute_force():
    rng = np.random.RandomState(7)
    arr = rng.randn(100).astype(np.float64)
    delta = {"w": arr}
    fraction = 0.3
    bound = codec_error_bound(delta, fraction=fraction, quantise=False)

    # brute-force: encode then measure actual relative-L2
    blob = encode_delta_topk(delta, fraction=fraction, quantise=False)
    decoded = decode_delta_topk(blob)
    diff_sq = float(np.sum((arr - decoded["w"].flatten()) ** 2))
    orig_sq = float(np.sum(arr ** 2))
    actual = math.sqrt(diff_sq) / math.sqrt(max(orig_sq, 1e-300))

    # analytic bound must be >= actual (it's an upper bound)
    assert bound >= actual - 1e-9, f"bound {bound:.4e} < actual {actual:.4e}"
    # and not too loose (within 10×)
    assert bound <= actual * 10 + 1e-9, f"bound {bound:.4e} far exceeds actual {actual:.4e}"


# ---------------------------------------------------------------------------
# 8. decoded delta does NOT trip _reject_fp16_quantised
# ---------------------------------------------------------------------------

torch = pytest.importorskip("torch")

from yuki import text_lm
from yuki.text_work import (
    TextWorkAssignment,
    encode_evidence,
    parse_evidence,
    run_worker_segment,
    audit_worker_result,
)


@pytest.fixture(scope="module")
def codec_fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("delta-codec")
    corpus_path = root / "corpus.txt"
    corpus_path.write_text(
        "The quick brown fox jumps over the lazy dog. " * 10, encoding="utf-8"
    )
    cfg = text_lm.TrainingConfig(
        context=8, n_layer=1, n_head=1, d_model=8, d_ff=16,
        batch=2, eval_batch=2, lr=1e-2, precision="float64", seed=99,
    )
    corpus = text_lm.load_corpus(corpus_path)
    baseline_path = root / "baseline.pt"
    text_lm.train(corpus, cfg, steps=2, checkpoint_path=baseline_path,
                  report_path=None, device="cpu")
    loaded = text_lm.load_checkpoint(
        baseline_path, expected_config=cfg, expected_corpus_sha256=corpus.sha256)
    account = bytes(range(32))
    assignment = TextWorkAssignment(
        task_id="test-codec-1", account=account, config=cfg,
        corpus_sha256=corpus.sha256,
        baseline_file_sha256=text_lm.checkpoint_sha256(baseline_path),
        baseline_weights_digest=loaded.payload["weights_digest"],
        start_step=loaded.step, end_step=loaded.step + 2, device="cpu",
    )
    worker_dir = root / "worker"
    honest = run_worker_segment(assignment, baseline_path=baseline_path,
                                corpus_path=corpus_path, work_dir=worker_dir)
    return {
        "root": root, "corpus_path": corpus_path, "baseline_path": baseline_path,
        "assignment": assignment, "honest": honest,
    }


def test_codec_evidence_passes_fp16_guard(codec_fixture):
    """parse_evidence on topk-encoded evidence must not raise fp16 guard."""
    fix = codec_fixture
    honest = fix["honest"]
    # Load honest evidence to get delta
    header_honest, delta_honest = parse_evidence(Path(honest.evidence_path).read_bytes())
    # Re-encode with topk codec
    codec_ev = encode_evidence(
        fix["assignment"],
        delta=delta_honest,
        result_checkpoint_sha256=honest.checkpoint_sha256,
        losses=list(honest.losses),
        delta_codec="topk",
        delta_topk_fraction=0.5,
        delta_quantise=True,
    )
    # Must not raise
    header2, delta2 = parse_evidence(codec_ev)
    assert header2.get("delta_codec") == "topk"
    for name in delta_honest:
        assert delta2[name].shape == delta_honest[name].shape


# ---------------------------------------------------------------------------
# 9. end-to-end encode/parse round-trip via evidence
# ---------------------------------------------------------------------------

def test_encode_parse_evidence_roundtrip(codec_fixture):
    fix = codec_fixture
    honest = fix["honest"]
    header_honest, delta_honest = parse_evidence(Path(honest.evidence_path).read_bytes())
    codec_ev = encode_evidence(
        fix["assignment"],
        delta=delta_honest,
        result_checkpoint_sha256=honest.checkpoint_sha256,
        losses=list(honest.losses),
        delta_codec="topk",
        delta_topk_fraction=1.0,   # keep all → no information loss
        delta_quantise=False,
    )
    _, delta2 = parse_evidence(codec_ev)
    for name, arr in delta_honest.items():
        np.testing.assert_allclose(
            delta2[name].astype(np.float32), arr.astype(np.float32),
            rtol=1e-5, atol=1e-6,
            err_msg=f"tensor {name} differs after round-trip",
        )


# ---------------------------------------------------------------------------
# 10. bound > tolerance → audit_worker_result returns failed verdict
# ---------------------------------------------------------------------------

def test_codec_bound_exceeds_tolerance_fails_audit(codec_fixture):
    fix = codec_fixture
    honest = fix["honest"]
    header_honest, delta_honest = parse_evidence(Path(honest.evidence_path).read_bytes())

    # Craft evidence with a deliberately large (fake) error bound in the header
    import json
    from yuki.text_work import EVIDENCE_MAGIC
    from yuki import canonical

    # Extract step_merkle_root from honest evidence so the P0-6a loss/Merkle
    # checks pass before we reach the codec error bound check.
    _merkle_hex = header_honest.get("step_merkle_root", "")
    _step_root = bytes.fromhex(_merkle_hex) if _merkle_hex else None

    # Build valid topk evidence first (include step_merkle_root so replay
    # verification passes; the tamper is only the codec error bound field).
    codec_ev = encode_evidence(
        fix["assignment"],
        delta=delta_honest,
        result_checkpoint_sha256=honest.checkpoint_sha256,
        losses=list(honest.losses),
        delta_codec="topk",
        delta_topk_fraction=0.5,
        delta_quantise=False,
        step_merkle_root=_step_root,
    )
    # Patch the header to have an absurdly large bound
    offset = len(EVIDENCE_MAGIC)
    header_len = int.from_bytes(codec_ev[offset:offset+4], "big")
    offset += 4
    hdr = json.loads(codec_ev[offset:offset+header_len])
    hdr["delta_codec_error_bound"] = "999.0"  # way above any tolerance; stored as text
    hdr_bytes = canonical.canonical_json(hdr)
    tampered = EVIDENCE_MAGIC + len(hdr_bytes).to_bytes(4, "big") + hdr_bytes + codec_ev[offset+header_len:]

    verdict = audit_worker_result(
        fix["assignment"],
        evidence_bytes=tampered,
        verify_share=False,
        baseline_path=fix["baseline_path"],
        corpus_path=fix["corpus_path"],
        auditor_dir=fix["root"] / "auditor_bound",
        result_checkpoint_path=fix["honest"].checkpoint_path,
    )
    assert not verdict.passed
    assert "codec error bound" in verdict.reason or "tolerance" in verdict.reason


# ---------------------------------------------------------------------------
# 11. legacy evidence parses identically
# ---------------------------------------------------------------------------

def test_legacy_evidence_parses_as_before(codec_fixture):
    fix = codec_fixture
    honest = fix["honest"]
    legacy_bytes = Path(honest.evidence_path).read_bytes()
    header, delta = parse_evidence(legacy_bytes)
    assert header.get("delta_codec") is None
    for name, arr in delta.items():
        assert arr.dtype == np.float64
        assert np.all(np.isfinite(arr))


# ---------------------------------------------------------------------------
# 12. n_tensors OOM guard: blob with excessive tensor count is rejected
# ---------------------------------------------------------------------------

def test_decode_rejects_excessive_tensor_count():
    """A blob claiming _MAX_TENSORS+1 tensors must be rejected immediately."""
    import struct, zlib
    from yuki.delta_codec import MAGIC, CODEC_VERSION, _MAX_TENSORS, DeltaCodecError, decode_delta_topk
    # Craft a blob whose header claims one more tensor than the limit.
    # We don't need valid tensor data: the guard fires before iterating.
    hdr = MAGIC + struct.pack("<II", CODEC_VERSION, _MAX_TENSORS + 1)
    crc = struct.pack("<I", zlib.crc32(hdr) & 0xFFFFFFFF)
    blob = hdr + crc
    import pytest
    with pytest.raises(DeltaCodecError, match="tensor count"):
        decode_delta_topk(blob)


# ---------------------------------------------------------------------------
# 13. cross-tensor cumulative element guard
# ---------------------------------------------------------------------------

def test_decode_rejects_excessive_cumulative_elements():
    """Multiple tensors whose combined size exceeds _MAX_TOTAL_ELEMENTS is rejected."""
    import struct, zlib, math
    from yuki.delta_codec import (
        MAGIC, CODEC_VERSION, _MAX_TOTAL_ELEMENTS, _MAX_TENSOR_ELEMENTS,
        DeltaCodecError, decode_delta_topk,
    )
    # Each tensor must be <= _MAX_TENSOR_ELEMENTS, but we craft enough of them
    # so the cumulative count exceeds _MAX_TOTAL_ELEMENTS.
    # _MAX_TOTAL_ELEMENTS = 512M, _MAX_TENSOR_ELEMENTS = 128M.
    # 5 tensors each at 128M → 640M > 512M → trips cumulative guard on tensor 5.
    per_tensor = _MAX_TENSOR_ELEMENTS  # exactly at the per-tensor limit

    def make_tensor_bytes(name: str, nelems: int) -> bytes:
        nb = name.encode()
        # shape = (nelems,), k=0, dtype = _DTYPE_FP32
        return (struct.pack("<H", len(nb)) + nb +
                struct.pack("<I", 1) + struct.pack("<I", nelems) +
                struct.pack("<B", 0) +  # _DTYPE_FP32
                struct.pack("<I", 0))   # k=0

    n_tensors = math.ceil(_MAX_TOTAL_ELEMENTS / per_tensor) + 1  # 5
    tensors_body = b"".join(
        make_tensor_bytes(str(i), per_tensor) for i in range(n_tensors)
    )
    body = MAGIC + struct.pack("<II", CODEC_VERSION, n_tensors) + tensors_body
    crc = struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)
    blob = body + crc
    import pytest
    with pytest.raises(DeltaCodecError, match="cumulative"):
        decode_delta_topk(blob)


# ---------------------------------------------------------------------------
# 14. fp32 NaN/Inf in values is rejected
# ---------------------------------------------------------------------------

def test_decode_fp32_rejects_nan_in_values():
    """A tensor with NaN values in the fp32 branch must be rejected."""
    import struct, zlib
    import numpy as np
    from yuki.delta_codec import (
        MAGIC, CODEC_VERSION, _DTYPE_FP32, DeltaCodecError, decode_delta_topk,
    )
    name_b = b"w"
    ndim = 1
    nelems = 4
    k = 2
    indices = np.array([0, 1], dtype=np.uint32)
    values = np.array([float("nan"), 1.0], dtype=np.float32)
    tensor = (struct.pack("<H", len(name_b)) + name_b +
              struct.pack("<I", ndim) + struct.pack("<I", nelems) +
              struct.pack("<B", _DTYPE_FP32) +
              struct.pack("<I", k) +
              indices.tobytes() + values.tobytes())
    body = MAGIC + struct.pack("<II", CODEC_VERSION, 1) + tensor
    crc = struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)
    blob = body + crc
    import pytest
    with pytest.raises(DeltaCodecError, match="NaN or Inf"):
        decode_delta_topk(blob)
