"""GPU backend: the assignment refuses unusable precision, evidence records the
backend, and an auditor refuses evidence from a different backend before replaying.

The tests run on a CPU-only host, so the cuda paths assert the *refusal* messages
rather than training on a GPU.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from yuki import SIGNATURE_SUITE, text_lm, text_work
from yuki.crypto.address import address_commitment
from yuki.crypto.hybrid import HybridKeyPair


def _config(precision="float64"):
    return text_lm.TrainingConfig(
        context=8, n_layer=1, n_head=1, d_model=8, d_ff=16, batch=2, eval_batch=2,
        lr=1e-2, precision=precision, seed=77,
    )


def _build(tmp_path, *, device="cpu", precision="float64"):
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text(
        ("Alice was beginning to get very tired of sitting by her sister. "
         "The rabbit hole went straight on like a tunnel for some way. ") * 4,
        encoding="utf-8")
    cfg = _config(precision)
    corpus = text_lm.load_corpus(corpus_path)
    baseline_path = tmp_path / "baseline.pt"
    text_lm.train(corpus, cfg, steps=1, checkpoint_path=baseline_path,
                  report_path=None, device="cpu")
    loaded = text_lm.load_checkpoint(baseline_path, expected_config=cfg,
                                     expected_corpus_sha256=corpus.sha256)
    key = HybridKeyPair.from_seeds(b"\x11" * 32, b"\x12" * 32)
    account = address_commitment(key.public_key, network="yuki-testnet",
                                 suite=SIGNATURE_SUITE)
    assignment = text_work.TextWorkAssignment(
        task_id="gpu-backend", account=account, config=cfg, corpus_sha256=corpus.sha256,
        baseline_file_sha256=text_lm.checkpoint_sha256(baseline_path),
        baseline_weights_digest=str(loaded.payload["weights_digest"]),
        start_step=1, end_step=2, device=device)
    return assignment, corpus_path, baseline_path, key


def _rewrite_header(raw: bytes, header: dict, tail_start: int) -> bytes:
    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    prefix = raw[: len(text_work.EVIDENCE_MAGIC)]
    length = len(header_bytes).to_bytes(4, "big")
    return b"".join([prefix, length, header_bytes, raw[tail_start:]])


def test_cuda_requires_float32(tmp_path):
    assignment, _, _, _ = _build(tmp_path)
    with pytest.raises(text_work.TextWorkError, match="float32"):
        text_work.TextWorkAssignment(
            task_id="bad", account=assignment.account, config=_config("float64"),
            corpus_sha256=assignment.corpus_sha256,
            baseline_file_sha256=assignment.baseline_file_sha256,
            baseline_weights_digest=assignment.baseline_weights_digest,
            start_step=1, end_step=2, device="cuda")


def test_cuda_assignment_fails_clearly_on_a_cpu_host(tmp_path):
    if torch.cuda.is_available():
        pytest.skip("this test asserts the CPU-host refusal")
    assignment, corpus_path, baseline_path, _ = _build(tmp_path, device="cuda",
                                                       precision="float32")
    with pytest.raises(Exception, match="CUDA"):
        text_work.run_worker_segment(
            assignment, baseline_path=baseline_path, corpus_path=corpus_path,
            work_dir=tmp_path / "worker")


def test_auditor_refuses_foreign_backend_before_replaying(tmp_path, monkeypatch):
    assignment, corpus_path, baseline_path, key = _build(tmp_path)
    worker = text_work.run_worker_segment(
        assignment, baseline_path=baseline_path, corpus_path=corpus_path,
        work_dir=tmp_path / "worker")
    raw = Path(worker.evidence_path).read_bytes()
    header, _ = text_work.parse_evidence(raw)
    tail_start = (len(text_work.EVIDENCE_MAGIC) + 4
                  + int.from_bytes(raw[len(text_work.EVIDENCE_MAGIC):][:4], "big"))
    header["backend"] = {"device": "cuda", "device_name": "RTX 3070",
                         "torch": "x", "cuda": "12.8", "cudnn": "9", "capability": "8.6"}
    evidence = _rewrite_header(raw, header, tail_start)
    share = text_work.build_signed_share(
        assignment, evidence_digest=hashlib.sha256(evidence).hexdigest(), key_pair=key)

    def explode(*args, **kwargs):  # pragma: no cover - must never run
        raise AssertionError("the auditor replayed despite a backend mismatch")

    monkeypatch.setattr(text_lm, "run_steps", explode)
    with pytest.raises(text_work.TextWorkError, match="backend mismatch"):
        text_work.audit_worker_result(
            assignment, evidence_bytes=evidence, signed_share=share,
            public_key=key.public_key, baseline_path=baseline_path,
            corpus_path=corpus_path, auditor_dir=tmp_path / "audit",
            result_checkpoint_path=worker.checkpoint_path)


def test_legacy_evidence_without_backend_still_audits(tmp_path):
    assignment, corpus_path, baseline_path, key = _build(tmp_path)
    worker = text_work.run_worker_segment(
        assignment, baseline_path=baseline_path, corpus_path=corpus_path,
        work_dir=tmp_path / "worker")
    raw = Path(worker.evidence_path).read_bytes()
    header, _ = text_work.parse_evidence(raw)
    tail_start = (len(text_work.EVIDENCE_MAGIC) + 4
                  + int.from_bytes(raw[len(text_work.EVIDENCE_MAGIC):][:4], "big"))
    header.pop("backend")
    evidence = _rewrite_header(raw, header, tail_start)
    share = text_work.build_signed_share(
        assignment, evidence_digest=hashlib.sha256(evidence).hexdigest(), key_pair=key)
    audit = text_work.audit_worker_result(
        assignment, evidence_bytes=evidence, signed_share=share,
        public_key=key.public_key, baseline_path=baseline_path,
        corpus_path=corpus_path, auditor_dir=tmp_path / "audit",
        result_checkpoint_path=worker.checkpoint_path)
    assert audit.passed is True


def test_auditor_that_cannot_run_the_backend_refuses_clearly(tmp_path, monkeypatch):
    """A missing backend must read as a refusal, not as an internal torch error."""
    assignment, corpus_path, baseline_path, key = _build(tmp_path)
    worker = text_work.run_worker_segment(
        assignment, baseline_path=baseline_path, corpus_path=corpus_path,
        work_dir=tmp_path / "worker")
    evidence = Path(worker.evidence_path).read_bytes()
    share = text_work.build_signed_share(
        assignment, evidence_digest=hashlib.sha256(evidence).hexdigest(), key_pair=key)

    def unavailable(device):  # pragma: no cover - exercised through audit
        raise text_lm.TextLMError("CUDA was requested but torch.cuda.is_available() is false")

    monkeypatch.setattr(text_lm, "backend_fingerprint", unavailable)
    with pytest.raises(text_work.TextWorkError, match="cannot run the cpu backend"):
        text_work.audit_worker_result(
            assignment, evidence_bytes=evidence, signed_share=share,
            public_key=key.public_key, baseline_path=baseline_path,
            corpus_path=corpus_path, auditor_dir=tmp_path / "audit",
            result_checkpoint_path=worker.checkpoint_path)
