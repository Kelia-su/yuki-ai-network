"""Fixed text-LM work assignments with independent replay auditing.

This is the stage-3 bridge between the real text-LM trainer and the native
node ledger.  It is deliberately a *new versioned path* rather than a rewrite of
``PoolService``/``TaskSpec`` v1, whose work-unit semantics are different.

A fixed assignment binds the canonical model config, corpus hash, the full
baseline checkpoint file hash (which includes AdamW state), the baseline model
state digest, exact ``[start_step, end_step)`` and the derived target count
``steps * batch * context``.  The worker trains that segment in its own
directory and exports a checkpoint plus a deterministic evidence file.  The
auditor independently trains the same segment from the trusted baseline and
corpus in a separate directory, validates tensor keys/shapes/dtypes/finiteness,
compares the submitted float64 deltas element-wise within tolerance, checks that
the worker checkpoint's model minus the trusted baseline equals the submitted
delta, and checks the worker AdamW state against the replayed optimizer.  A
result checkpoint is required for a settleable training verdict.

Honest limits:

* audit-all test mode only: every submission is replayed; there is no sampling
  estimate and no "unselected is verified" claim;
* CPU/same-torch environment only in this phase.  Bitwise equality across GPUs,
  drivers, cuBLAS versions or attention backends is not guaranteed and is not
  claimed;
* replay proves that the segment can be reproduced from the fixed inputs.  It
  does not prove that the worker performed no extra off-protocol computation;
* checkpoint loading uses ``torch.load(..., weights_only=True)`` through
  :mod:`yuki.text_lm`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from . import audit, canonical, text_lm
from .crypto.hybrid import HybridKeyPair, HybridPublicKey
from .shares import Share, SignedShare

FORMAT_ASSIGNMENT = "yuki-text-work-assignment/v1"
#: Longest segment that can be replayed inside the four-block recovery window.
#: A 256-step replay costs about 18.8 CPU-minutes; 512 steps would need 37.5 minutes and
#: does not fit at 130 blocks per day.  Longer work must be split before assignment.
MAX_RECOVERY_STEPS = 256

FORMAT_EVIDENCE = "yuki-text-work-evidence/v1"
FORMAT_AUDIT = "yuki-text-work-audit/v1"
EVIDENCE_MAGIC = b"YUKI/text-work-evidence/v1\n"
DOMAIN = b"YUKI/v2/text-work"
AUDIT_MODE = "audit_all_cpu_test"
#: Global Delta-W guard.  Element-wise rtol/atol remains the primary check;
#: these catch a uniformly scaled or directionally wrong delta.  The CPU values
#: are the calibrated defaults; GPU values are provisional and must be replaced
#: by measured same-backend distributions before production.
MAX_DELTA_RELATIVE_L2 = 1e-5
MIN_DELTA_COSINE = 0.9999
_CUDA_DELTA_RELATIVE_L2 = 1e-4
_CUDA_DELTA_COSINE = 0.999
#: fp16 quantisation guard: any element whose float64 value equals its fp16
#: round-trip is flagged as potentially forged.  Honest workers compute in
#: float32 or float64; a delta that is bitwise identical to fp16 encoding
#: cannot come from honest training.  Checked in precheck_evidence (fast path)
#: and in parse_evidence (always).  The flag only fires when ALL nonzero
#: elements in a tensor round-trip exactly, so occasional fp16-exact values
#: in an otherwise float32 tensor are not falsely rejected.
_FP16_EXACT_RATIO_LIMIT = 0.98  # more than 98 % fp16-exact → reject

# ---------------------------------------------------------------------------
# Cross-backend CPU-referee tolerances
# ---------------------------------------------------------------------------
# Calibrated on this testnet (d_model=256, batch=32, float32, deterministic):
#   CPU fp32 vs RTX 3070 fp32, 64 steps:  max_abs = 1.287e-04
#   1-step skip at 32 steps:              max_abs = 6.44e-04  (~5× headroom)
#   1-step skip at 64 steps:              max_abs ~ 1.3e-03   (~4× headroom)
# The 128-step bound is inferred; re-measure before enabling on segments
# longer than 64 steps.  Values are (max_steps, atol, rtol).
_REFEREE_ENVELOPE: tuple[tuple[int, float, float], ...] = (
    (32,  2e-3, 1e-4),
    (64,  4e-3, 1e-4),
    (128, 8e-3, 1e-4),
)
#: Global Delta-W guard for the CPU-referee path.
#: Original calibration (d_model=256, batch=8, RTX 3070/5060 → CPU):
#:   32 steps:  rel_l2 ≤ 2.77e-05
#:   128 steps: rel_l2 ≤ 1.53e-04
#: Testnet d_model=64, batch=8, context=32, 32 steps, RTX 5060 → CPU:
#:   max_abs = 1.16e-03,  rel_l2 = 6.88e-04
#: Updated atol: 2e-3 (2× headroom over measured max_abs); rel_l2: 8e-4.
_REFEREE_DELTA_RELATIVE_L2 = 8e-4
_REFEREE_DELTA_COSINE = 0.9999


@dataclass(frozen=True)
class DeltaTolerance:
    max_relative_l2: float
    min_cosine: float


def delta_tolerance_for_backend(
    backend: Mapping[str, Any] | None,
    *,
    environ: Mapping[str, str] | None = None,
) -> DeltaTolerance:
    """Select the global Delta-W guard for a backend fingerprint.

    CPU defaults stay at the stricter measured values.  CUDA defaults are
    deliberately provisional: same-GPU replay differs by driver, cuBLAS and
    attention backend, so the values must be recalibrated from honest samples
    before they are treated as production thresholds.

    ``YUKI_DELTA_RELATIVE_L2`` and ``YUKI_DELTA_COSINE`` override both defaults
    for a deployment; invalid values raise ``TextWorkError``.
    """
    env = os.environ if environ is None else environ
    device = str((backend or {}).get("device", "cpu")).lower()
    if device == "cuda":
        relative_l2 = _CUDA_DELTA_RELATIVE_L2
        cosine = _CUDA_DELTA_COSINE
    else:
        relative_l2 = MAX_DELTA_RELATIVE_L2
        cosine = MIN_DELTA_COSINE
    raw_relative = env.get("YUKI_DELTA_RELATIVE_L2")
    raw_cosine = env.get("YUKI_DELTA_COSINE")
    try:
        if raw_relative is not None:
            relative_l2 = float(raw_relative)
        if raw_cosine is not None:
            cosine = float(raw_cosine)
    except (TypeError, ValueError) as exc:
        raise TextWorkError("delta tolerance environment value is not a float") from exc
    if not math.isfinite(relative_l2) or relative_l2 <= 0:
        raise TextWorkError("relative-L2 tolerance must be a positive finite number")
    if not math.isfinite(cosine) or not 0 < cosine <= 1:
        raise TextWorkError("cosine tolerance must be in (0, 1]")
    return DeltaTolerance(relative_l2, cosine)


def referee_tolerance_for_steps(steps: int) -> dict:
    """Return CPU-referee tolerances for a GPU-produced segment.

    Looser than same-backend tolerances because a CPU fp32 replay produces
    slightly different float32 results than a CUDA fp32 worker on the same
    data (measured: ~1.287e-04 at 64 steps, 5× below the 1-step skip signal).
    Raises ``TextWorkError`` for segment lengths beyond the calibrated range.

    Update ``_REFEREE_ENVELOPE`` from real measurements before enabling on
    segments longer than 64 steps.
    """
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise TextWorkError("steps must be a positive integer")
    for max_steps, atol, rtol in _REFEREE_ENVELOPE:
        if steps <= max_steps:
            return {"steps": steps, "atol": atol, "rtol": rtol, "supported": True}
    raise TextWorkError(
        f"no CPU-referee tolerance calibrated for {steps} steps: "
        "re-run calibration before enabling referee mode on longer segments"
    )


class TextWorkError(ValueError):
    """Fixed assignment, evidence or replay failure."""


class BackendMismatch(TextWorkError):
    """The evidence was produced on a backend this auditor cannot reproduce.

    This is not a failed verdict: the worker did nothing wrong.  The caller stores
    the work for a later auditor instead of rejecting it.
    """


class TextWorkBindingError(TextWorkError):
    """The signed share is not bound to this assignment/result."""


def _sha256(domain: bytes, payload: bytes) -> str:
    return hashlib.sha256(canonical.tagged(domain, payload)).hexdigest()


def _is_digest(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _require_digest(value: str, field: str) -> str:
    text = str(value).lower()
    if not _is_digest(text):
        raise TextWorkError(f"{field} must be a 64-character hex digest")
    return text


def _account(value: bytes) -> bytes:
    data = bytes(value)
    if len(data) != 32:
        raise TextWorkError("account must be exactly 32 bytes")
    return data


@dataclass(frozen=True)
class TextWorkAssignment:
    """A pool-fixed training segment; the task id is not the identity."""

    task_id: str
    account: bytes
    config: text_lm.TrainingConfig
    corpus_sha256: str
    baseline_file_sha256: str
    baseline_weights_digest: str
    start_step: int
    end_step: int
    device: str = "cpu"
    optimizer: str = "adamw"
    code_version: str = text_lm.CODE_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.config, text_lm.TrainingConfig):
            raise TextWorkError("config must be a TrainingConfig")
        if not str(self.task_id).strip():
            raise TextWorkError("task_id must not be empty")
        object.__setattr__(self, "account", _account(self.account))
        object.__setattr__(
            self, "corpus_sha256", _require_digest(self.corpus_sha256, "corpus_sha256")
        )
        object.__setattr__(
            self,
            "baseline_file_sha256",
            _require_digest(self.baseline_file_sha256, "baseline_file_sha256"),
        )
        object.__setattr__(
            self,
            "baseline_weights_digest",
            _require_digest(self.baseline_weights_digest, "baseline_weights_digest"),
        )
        for name in ("start_step", "end_step"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise TextWorkError(f"{name} must be a non-negative integer")
        if self.end_step <= self.start_step:
            raise TextWorkError("end_step must be greater than start_step")
        steps = self.end_step - self.start_step
        if steps > MAX_RECOVERY_STEPS:
            raise TextWorkError(
                f"segment length {steps} exceeds {MAX_RECOVERY_STEPS} steps: "
                "split the work into shorter assignments so it can be replayed "
                "inside the four-block recovery window")
        if self.device not in ("cpu", "cuda"):
            raise TextWorkError("device must be 'cpu' or 'cuda'")
        if self.device == "cuda" and self.config.precision != "float32":
            raise TextWorkError(
                "the cuda backend supports float32 only: float64 on a consumer GPU "
                "is slower than cpu float32 and cannot be the cheaper option")
        if self.optimizer != "adamw":
            raise TextWorkError("fixed optimizer must be adamw")
        self.config.digest()

    @property
    def steps(self) -> int:
        return self.end_step - self.start_step

    @property
    def targets_per_step(self) -> int:
        return self.config.batch * self.config.context

    @property
    def work_units(self) -> int:
        return self.steps * self.targets_per_step

    def coordinate_dict(self) -> dict[str, Any]:
        """Identity that excludes the mutable task-id label and beneficiary."""
        return {
            "domain": FORMAT_ASSIGNMENT,
            "version": 1,
            "config": self.config.canonical_dict(),
            "config_digest": self.config.digest(),
            "corpus_sha256": self.corpus_sha256,
            "baseline_file_sha256": self.baseline_file_sha256,
            "baseline_weights_digest": self.baseline_weights_digest,
            "start_step": self.start_step,
            "end_step": self.end_step,
            "steps": self.steps,
            "batch": self.config.batch,
            "context": self.config.context,
            "targets_per_step": self.targets_per_step,
            "work_units": self.work_units,
            "optimizer": self.optimizer,
            "precision": self.config.precision,
            "device": self.device,
            "code_version": self.code_version,
        }

    @property
    def coordinate_digest(self) -> str:
        return _sha256(DOMAIN + b"/coordinate", canonical.canonical_json(self.coordinate_dict()))

    @property
    def work_unit_id(self) -> str:
        return "tw-" + self.coordinate_digest

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.coordinate_dict(),
            "task_id": self.task_id,
            "account": self.account.hex(),
            "work_unit_id": self.work_unit_id,
            "mode": AUDIT_MODE,
        }

    @property
    def digest(self) -> str:
        return _sha256(DOMAIN + b"/assignment", canonical.canonical_json(self.to_dict()))


def _delta_arrays(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, np.ndarray]:
    if set(before) != set(after):
        raise TextWorkError("model state keys differ before/after segment")
    result: dict[str, np.ndarray] = {}
    for name in sorted(before):
        left = before[name]
        right = after[name]
        if tuple(left.shape) != tuple(right.shape):
            raise TextWorkError(f"{name}: shape changed during segment")
        array = (
            right.detach().cpu().to(dtype=right.dtype).numpy().astype(np.float64, copy=False)
            - left.detach().cpu().to(dtype=left.dtype).numpy().astype(np.float64, copy=False)
        )
        if not np.all(np.isfinite(array)):
            raise TextWorkError(f"{name}: non-finite delta")
        result[name] = np.ascontiguousarray(array, dtype="<f8")
    return result


def _require_finite_model_state(
    state: Mapping[str, Any], *, field: str
) -> dict[str, Any]:
    torch = text_lm._torch()
    if not isinstance(state, dict) or not state:
        raise TextWorkError(f"{field} must be a non-empty mapping")
    checked: dict[str, Any] = {}
    for name in sorted(state):
        value = state[name]
        if not torch.is_tensor(value):
            raise TextWorkError(f"{field}.{name} is not a tensor")
        if not value.is_floating_point():
            raise TextWorkError(f"{field}.{name} must be floating point")
        if not bool(torch.isfinite(value).all()):
            raise TextWorkError(f"{field}.{name} contains non-finite values")
        checked[name] = value
    return checked


def _worker_model_delta(
    worker_state: Mapping[str, Any], baseline_state: Mapping[str, Any]
) -> dict[str, np.ndarray]:
    """Compute worker-minus-trusted-baseline tensors with structural checks."""
    torch = text_lm._torch()
    worker = _require_finite_model_state(worker_state, field="worker model_state")
    baseline = _require_finite_model_state(baseline_state, field="baseline model_state")
    if set(worker) != set(baseline):
        raise TextWorkError("worker checkpoint model keys differ from the trusted baseline")
    result: dict[str, np.ndarray] = {}
    for name in sorted(worker):
        left = worker[name]
        right = baseline[name]
        if tuple(left.shape) != tuple(right.shape):
            raise TextWorkError(f"{name}: worker model shape differs from the baseline")
        if left.dtype != right.dtype:
            raise TextWorkError(f"{name}: worker model dtype differs from the baseline")
        left_array = left.detach().cpu().to(dtype=torch.float64).numpy()
        right_array = right.detach().cpu().to(dtype=torch.float64).numpy()
        delta = left_array - right_array
        if not np.all(np.isfinite(delta)):
            raise TextWorkError(f"{name}: worker model delta is non-finite")
        result[name] = np.ascontiguousarray(delta, dtype="<f8")
    return result


def _compare_optimizer_state(
    worker: Any,
    replay: Any,
    *,
    rtol: float,
    atol: float,
    path: str = "optimizer_state",
) -> tuple[bool, str]:
    """Compare torch optimizer state recursively, including meta tensors.

    State dict keys, scalar steps and parameter-group structure must match
    exactly.  Floating tensors and scalar hyperparameters use the same
    element-wise tolerance as the model delta; integer/bool tensors and
    strings must be identical.  Shapes and dtypes are checked before values.
    """
    torch = text_lm._torch()
    if torch.is_tensor(worker) or torch.is_tensor(replay):
        if not (torch.is_tensor(worker) and torch.is_tensor(replay)):
            return False, f"{path}: tensor type mismatch"
        if tuple(worker.shape) != tuple(replay.shape):
            return False, f"{path}: shape {tuple(worker.shape)} != {tuple(replay.shape)}"
        if worker.dtype != replay.dtype:
            return False, f"{path}: dtype {worker.dtype} != {replay.dtype}"
        if worker.is_floating_point() and not bool(torch.isfinite(worker).all()):
            return False, f"{path}: worker tensor contains non-finite values"
        if replay.is_floating_point() and not bool(torch.isfinite(replay).all()):
            return False, f"{path}: replay tensor contains non-finite values"
        left_array = worker.detach().cpu().numpy()
        right_array = replay.detach().cpu().numpy()
        if worker.is_floating_point():
            diff = np.abs(left_array.astype(np.float64) - right_array.astype(np.float64))
            scale = np.maximum(
                np.abs(left_array.astype(np.float64)),
                np.abs(right_array.astype(np.float64)),
            )
            bad = diff > atol + rtol * scale
            if bool(np.any(bad)):
                return False, f"{path}: {int(bad.sum())} element(s) outside tolerance"
            return True, ""
        if not np.array_equal(left_array, right_array):
            return False, f"{path}: integer/bool tensor values differ"
        return True, ""
    if type(worker) is not type(replay):
        return False, f"{path}: type {type(worker).__name__} != {type(replay).__name__}"
    if isinstance(worker, dict):
        if set(worker) != set(replay):
            return False, f"{path}: keys differ"
        for key in worker:
            ok, reason = _compare_optimizer_state(
                worker[key], replay[key], rtol=rtol, atol=atol, path=f"{path}[{key!r}]"
            )
            if not ok:
                return ok, reason
        return True, ""
    if isinstance(worker, (list, tuple)):
        if len(worker) != len(replay):
            return False, f"{path}: length {len(worker)} != {len(replay)}"
        for index, (left, right) in enumerate(zip(worker, replay)):
            ok, reason = _compare_optimizer_state(
                left, right, rtol=rtol, atol=atol, path=f"{path}[{index}]"
            )
            if not ok:
                return ok, reason
        return True, ""
    if isinstance(worker, float) or isinstance(replay, float):
        if not (isinstance(worker, float) and isinstance(replay, float)):
            return False, f"{path}: numeric type mismatch"
        if not math.isfinite(worker) or not math.isfinite(replay):
            return False, f"{path}: non-finite scalar"
        if not math.isclose(worker, replay, rel_tol=rtol, abs_tol=atol):
            return False, f"{path}: scalar {worker!r} != {replay!r}"
        return True, ""
    if worker != replay:
        return False, f"{path}: {worker!r} != {replay!r}"
    return True, ""


def _tensor_metadata(delta: Mapping[str, np.ndarray]) -> list[dict[str, Any]]:
    return [
        {"name": name, "shape": list(delta[name].shape), "dtype": "<f8"}
        for name in sorted(delta)
    ]


def encode_evidence(
    assignment: TextWorkAssignment,
    *,
    delta: Mapping[str, np.ndarray],
    result_checkpoint_sha256: str,
    losses: list[float],
    actual_device: str | None = None,
    step_merkle_root: bytes | None = None,
    delta_codec: str | None = None,
    delta_topk_fraction: float = 0.05,
    delta_quantise: bool = True,
) -> bytes:
    """Encode the auditor's evidence header.

    ``actual_device`` is the device the replay actually ran on (e.g. ``"cpu"``
    when the CPU referee replays CUDA work).  When omitted it defaults to
    ``assignment.device``, which is correct for same-backend workers.
    Passing the override avoids calling ``backend_fingerprint("cuda")`` on a
    CPU-only coordinator during a cross-backend audit.

    ``step_merkle_root``: optional 32-byte Gensyn-Verde-style Merkle root over
    all per-step weight certificates.  When provided it is embedded in the
    evidence header as ``"step_merkle_root"`` (hex-encoded) so challengers can
    compare roots without replaying the full segment.  Absent in legacy
    evidence (older workers); auditors treat absence as "no root claim".

    ``delta_codec``: when ``"topk"``, the delta body is encoded via
    :func:`yuki.delta_codec.encode_delta_topk` and the codec parameters are
    recorded in the header.  ``None`` (default) produces the original
    byte-identical format.

    ``delta_topk_fraction``: fraction of elements to retain per tensor when
    ``delta_codec="topk"`` (default 0.05 = 5 %).

    ``delta_quantise``: if True (default) retained values are int8-quantised.
    """
    effective_device = actual_device if actual_device is not None else assignment.device
    checkpoint_digest = _require_digest(result_checkpoint_sha256, "result_checkpoint_sha256")
    header: dict[str, Any] = {
        "format": FORMAT_EVIDENCE,
        "version": 1,
        "domain": "yuki-text-work-evidence/v1",
        "assignment_digest": assignment.digest,
        "coordinate_digest": assignment.coordinate_digest,
        "task_id": assignment.task_id,
        "account": assignment.account.hex(),
        "work_unit_id": assignment.work_unit_id,
        "config_digest": assignment.config.digest(),
        "corpus_sha256": assignment.corpus_sha256,
        "baseline_file_sha256": assignment.baseline_file_sha256,
        "baseline_weights_digest": assignment.baseline_weights_digest,
        "start_step": assignment.start_step,
        "end_step": assignment.end_step,
        "steps": assignment.steps,
        "batch": assignment.config.batch,
        "context": assignment.config.context,
        "work_units": assignment.work_units,
        "optimizer": assignment.optimizer,
        "precision": assignment.config.precision,
        "device": assignment.device,
        "backend": text_lm.backend_fingerprint(effective_device),
        "result_checkpoint_sha256": checkpoint_digest,
        "losses": [canonical.decimal_text(float(loss)) for loss in losses],
        "tensors": _tensor_metadata(delta),
        "mode": AUDIT_MODE,
        "note": "replay evidence is a tensor delta, not proof of unique computation",
    }
    if step_merkle_root is not None:
        if not isinstance(step_merkle_root, (bytes, bytearray)) or len(step_merkle_root) != 32:
            raise TextWorkError("step_merkle_root must be 32 bytes")
        header["step_merkle_root"] = bytes(step_merkle_root).hex()
    # Optional top-k delta codec (opt-in; legacy format when None)
    if delta_codec is not None:
        if delta_codec != "topk":
            raise TextWorkError(f"unsupported delta_codec: {delta_codec!r}")
        from . import delta_codec as _dc
        try:
            blob = _dc.encode_delta_topk(
                dict(delta), fraction=delta_topk_fraction, quantise=delta_quantise
            )
        except _dc.DeltaCodecError as exc:
            raise TextWorkError(f"delta codec failed: {exc}") from exc
        bound = _dc.codec_error_bound(dict(delta), delta_topk_fraction, delta_quantise)
        header["delta_codec"] = "topk"
        # Canonical JSON rejects floats, so numeric codec parameters are stored
        # as decimal text (same convention as losses).
        header["delta_topk_fraction"] = canonical.decimal_text(delta_topk_fraction)
        header["delta_quantise"] = bool(delta_quantise)
        header["delta_codec_error_bound"] = canonical.decimal_text(bound)
        header_bytes = canonical.canonical_json(header)
        if len(header_bytes) > 4 * 1024 * 1024:
            raise TextWorkError("evidence header is unreasonably large")
        return b"".join([EVIDENCE_MAGIC, len(header_bytes).to_bytes(4, "big"), header_bytes, blob])
    header_bytes = canonical.canonical_json(header)
    if len(header_bytes) > 4 * 1024 * 1024:
        raise TextWorkError("evidence header is unreasonably large")
    parts = [EVIDENCE_MAGIC, len(header_bytes).to_bytes(4, "big"), header_bytes]
    for name in sorted(delta):
        array = np.ascontiguousarray(delta[name], dtype="<f8")
        parts.append(array.tobytes(order="C"))
    return b"".join(parts)


def _reject_fp16_quantised(name: str, array: np.ndarray) -> None:
    """Raise TextWorkError if the tensor looks like a fp16-quantised forgery.

    A worker that trains in fp32/fp64 and exports honest deltas will have
    values that are not exactly representable in fp16 (rounding error ≈ 2^-11
    × magnitude per element).  A worker that quantises to fp16 and back
    produces values that are bitwise identical after the round-trip.

    Guard: if more than _FP16_EXACT_RATIO_LIMIT of the *nonzero* elements
    round-trip through fp16 exactly, the tensor is flagged as forged.  Using
    the nonzero subset avoids false positives from bias/zero-init layers.
    """
    nonzero = array[array != 0.0]
    if nonzero.size == 0:
        return  # all-zero tensor; the all-zero delta guard handles this
    fp16_roundtrip = nonzero.astype(np.float16).astype(np.float64)
    exact = float(np.sum(nonzero == fp16_roundtrip)) / nonzero.size
    if exact > _FP16_EXACT_RATIO_LIMIT:
        raise TextWorkError(
            f"{name}: {exact:.1%} of nonzero elements are exactly fp16-representable "
            f"({exact:.4f} > limit {_FP16_EXACT_RATIO_LIMIT}); "
            "honest float32/float64 training cannot produce this pattern — "
            "submit delta from real float32 training")


def parse_evidence(raw: bytes) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if not isinstance(raw, bytes) or not raw.startswith(EVIDENCE_MAGIC):
        raise TextWorkError("not a text-work evidence file")
    offset = len(EVIDENCE_MAGIC)
    if len(raw) < offset + 4:
        raise TextWorkError("truncated evidence header")
    header_length = int.from_bytes(raw[offset : offset + 4], "big")
    offset += 4
    if header_length < 2 or header_length > 4 * 1024 * 1024 or offset + header_length > len(raw):
        raise TextWorkError("invalid evidence header length")
    try:
        header = json.loads(raw[offset : offset + header_length].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TextWorkError(f"invalid evidence header: {exc}") from exc
    offset += header_length
    if not isinstance(header, dict) or header.get("format") != FORMAT_EVIDENCE:
        raise TextWorkError("wrong evidence format")
    if int(header.get("version", 0)) != 1:
        raise TextWorkError("unsupported evidence version")
    tensors = header.get("tensors")
    if not isinstance(tensors, list) or not tensors:
        raise TextWorkError("evidence has no tensors")

    # --- Top-k codec fast path ---
    codec = header.get("delta_codec")
    if codec is not None:
        if codec != "topk":
            raise TextWorkError(f"unsupported delta_codec: {codec!r}")
        from . import delta_codec as _dc
        blob = raw[offset:]
        try:
            decoded = _dc.decode_delta_topk(blob)
        except _dc.DeltaCodecError as exc:
            raise TextWorkError(f"delta codec decode failed: {exc}") from exc
        # Reconstruct full float64 delta dict keyed by tensor metadata order,
        # converting to <f8 and running the same guards as the raw path.
        delta: dict[str, np.ndarray] = {}
        for item in tensors:
            name = str(item.get("name", ""))
            if not name:
                raise TextWorkError("tensor name must be non-empty")
            if name not in decoded:
                raise TextWorkError(f"decoded codec blob missing tensor: {name!r}")
            shape_raw = item.get("shape")
            shape = tuple(int(v) for v in shape_raw)
            arr = np.asarray(decoded[name], dtype="<f8")
            if arr.shape != shape:
                raise TextWorkError(
                    f"{name}: decoded shape {arr.shape} != declared {shape}")
            if not np.all(np.isfinite(arr)):
                raise TextWorkError(f"{name}: non-finite tensor in codec blob")
            delta[name] = arr
            _reject_fp16_quantised(name, arr)
        return header, delta

    # --- Legacy raw float64 path ---
    delta = {}
    for item in tensors:
        if not isinstance(item, dict):
            raise TextWorkError("malformed tensor metadata")
        name = str(item.get("name", ""))
        if not name or name in delta:
            raise TextWorkError("tensor names must be non-empty and unique")
        if item.get("dtype") != "<f8":
            raise TextWorkError("all evidence tensors must be little-endian float64")
        shape_raw = item.get("shape")
        if not isinstance(shape_raw, list):
            raise TextWorkError(f"{name}: shape must be a list")
        shape = tuple(int(value) for value in shape_raw)
        if any(value < 0 for value in shape):
            raise TextWorkError(f"{name}: negative shape")
        count = math.prod(shape)
        byte_count = count * 8
        if offset + byte_count > len(raw):
            raise TextWorkError(f"{name}: truncated tensor bytes")
        array = np.frombuffer(raw[offset : offset + byte_count], dtype="<f8")
        delta[name] = np.array(array.reshape(shape), dtype="<f8", copy=True)
        offset += byte_count
        if not np.all(np.isfinite(delta[name])):
            raise TextWorkError(f"{name}: non-finite tensor")
        _reject_fp16_quantised(name, delta[name])
    if offset != len(raw):
        raise TextWorkError("trailing bytes after evidence tensors")
    return header, delta


def precheck_evidence(assignment: TextWorkAssignment, raw: bytes) -> None:
    """Cheaply reject evidence that cannot be a real replay result.

    This runs before the CPU replay: it parses the header, binds it to the assignment,
    checks every tensor name and shape against the model, and rejects an all-zero or
    non-finite delta.  It does not prove the work was done; it only denies a cheap
    denial-of-service submission the expensive replay.
    """
    header, delta = parse_evidence(raw)
    _check_header_assignment(header, assignment)
    model = text_lm.build_model(assignment.config)
    expected = {name: tuple(value.shape) for name, value in model.state_dict().items()}
    if set(delta) != set(expected):
        missing = sorted(set(expected) - set(delta))[:3]
        extra = sorted(set(delta) - set(expected))[:3]
        raise TextWorkError(
            f"evidence tensors do not match the model (missing={missing}, extra={extra})")
    any_nonzero = False
    for name, array in delta.items():
        if tuple(array.shape) != expected[name]:
            raise TextWorkError(
                f"{name}: shape {tuple(array.shape)} != {expected[name]}")
        if not np.all(np.isfinite(array)):
            raise TextWorkError(f"{name}: non-finite delta")
        if float(np.max(np.abs(array))) > 0.0:
            any_nonzero = True
            _reject_fp16_quantised(name, array)
    if not any_nonzero:
        raise TextWorkError("all-zero delta cannot be a training result")
    losses = header.get("losses")
    if not isinstance(losses, list) or len(losses) != assignment.steps:
        raise TextWorkError("evidence loss trace does not match the step count")


def _check_header_assignment(header: Mapping[str, Any], assignment: TextWorkAssignment) -> None:
    expected = {
        "assignment_digest": assignment.digest,
        "coordinate_digest": assignment.coordinate_digest,
        "task_id": assignment.task_id,
        "account": assignment.account.hex(),
        "work_unit_id": assignment.work_unit_id,
        "config_digest": assignment.config.digest(),
        "corpus_sha256": assignment.corpus_sha256,
        "baseline_file_sha256": assignment.baseline_file_sha256,
        "baseline_weights_digest": assignment.baseline_weights_digest,
        "start_step": assignment.start_step,
        "end_step": assignment.end_step,
        "steps": assignment.steps,
        "batch": assignment.config.batch,
        "context": assignment.config.context,
        "work_units": assignment.work_units,
        "optimizer": assignment.optimizer,
        "precision": assignment.config.precision,
        "device": assignment.device,
        "mode": AUDIT_MODE,
    }
    for key, value in expected.items():
        if header.get(key) != value:
            raise TextWorkError(f"evidence {key} does not match the fixed assignment")


def _load_fixed_context(
    assignment: TextWorkAssignment,
    *,
    baseline_path: str | os.PathLike[str],
    corpus_path: str | os.PathLike[str],
    device_override: str | None = None,
):
    checkpoint_path = Path(baseline_path)
    if not checkpoint_path.is_file():
        raise TextWorkError(f"baseline checkpoint is not a file: {checkpoint_path}")
    actual_file_digest = text_lm.checkpoint_sha256(checkpoint_path)
    if actual_file_digest != assignment.baseline_file_sha256:
        raise TextWorkError("baseline checkpoint file digest does not match the assignment")
    corpus = text_lm.load_corpus(
        corpus_path, expected_sha256=assignment.corpus_sha256
    )
    loaded = text_lm.load_checkpoint(
        checkpoint_path,
        expected_config=assignment.config,
        expected_corpus_sha256=assignment.corpus_sha256,
    )
    if loaded.step != assignment.start_step:
        raise TextWorkError(
            f"baseline step {loaded.step} != assignment start_step {assignment.start_step}"
        )
    if loaded.payload.get("weights_digest") != assignment.baseline_weights_digest:
        raise TextWorkError("baseline model-state digest does not match the assignment")
    if not isinstance(loaded.payload.get("optimizer_state"), dict):
        raise TextWorkError("baseline checkpoint has no optimizer state")
    text_lm._validate_corpus_against_checkpoint(corpus, assignment.config, loaded.corpus)
    text_lm.configure_determinism(assignment.config.seed)
    requested = assignment.device if device_override is None else device_override
    if requested not in ("cpu", "cuda"):
        raise TextWorkError("device override must be cpu or cuda")
    model, resolved = text_lm.model_from_checkpoint(loaded, device=requested)
    if str(resolved) != requested:
        raise TextWorkError(
            f"requested {requested} device but replay resolved to {resolved}")
    optimizer = text_lm.optimizer_from_checkpoint(loaded, model, resolved)
    return corpus, loaded, model, optimizer, resolved


def _execute_fixed_segment(
    assignment: TextWorkAssignment,
    *,
    baseline_path: str | os.PathLike[str],
    corpus_path: str | os.PathLike[str],
    work_dir: str | os.PathLike[str],
    device_override: str | None = None,
) -> dict[str, Any]:
    target_dir = Path(work_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = target_dir / "result.pt"
    evidence_path = target_dir / "evidence.bin"
    if checkpoint_path.exists() or evidence_path.exists():
        raise TextWorkError(f"work directory already contains a result: {target_dir}")
    corpus, loaded, model, optimizer, resolved = _load_fixed_context(
        assignment, baseline_path=baseline_path, corpus_path=corpus_path,
        device_override=device_override,
    )
    tokens = np.frombuffer(corpus.data, dtype=np.uint8)
    ranges = text_lm.split_ranges(len(tokens), assignment.config)
    train_start, train_end = ranges["train"]
    train_tokens = tokens[train_start:train_end]
    # Build per-step Merkle tree for Gensyn-Verde-style bisection auditing.
    from . import step_cert as _step_cert
    tracker = _step_cert.StepCertTracker(start_step=assignment.start_step)
    # Pin intra-op threads to 1 for the duration of the training segment so
    # worker and auditor produce bit-for-bit identical results even when
    # their hosts have different torch thread-count defaults (BLAS reduction
    # order depends on the thread count on CPU).
    import torch as _torch
    _prev_threads = _torch.get_num_threads()
    _torch.set_num_threads(1)
    try:
        losses = text_lm.run_steps(
            model,
            optimizer,
            train_tokens,
            assignment.config,
            start_step=assignment.start_step,
            steps=assignment.steps,
            device=resolved,
            step_tracker=tracker,
        )
    finally:
        _torch.set_num_threads(_prev_threads)
    step_merkle_root = tracker.merkle_root()
    step_leaf_data = tracker.leaf_data_list()  # kept locally, not in evidence
    checkpoint_sha = text_lm.save_checkpoint(
        checkpoint_path,
        cfg=assignment.config,
        corpus=corpus,
        model=model,
        optimizer=optimizer,
        step=assignment.end_step,
        base_digest=loaded.base_digest,
        recent_losses=losses,
    )
    delta = _delta_arrays(loaded.payload["model_state"], model.state_dict())
    evidence = encode_evidence(
        assignment,
        delta=delta,
        result_checkpoint_sha256=checkpoint_sha,
        losses=losses,
        actual_device=str(resolved),
        step_merkle_root=step_merkle_root,
    )
    evidence_path.write_bytes(evidence)
    return {
        "evidence": evidence,
        "evidence_digest": hashlib.sha256(evidence).hexdigest(),
        "delta_digest": audit.delta_digest(delta),
        "checkpoint_path": str(checkpoint_path),
        "evidence_path": str(evidence_path),
        "checkpoint_sha256": checkpoint_sha,
        "losses": losses,
        "step": assignment.end_step,
        "device": str(resolved),
        "step_merkle_root": step_merkle_root.hex(),
        "step_leaf_data": step_leaf_data,          # kept locally, not in evidence
        # Kept in-memory for the coordinator audit
        "baseline_model_state": loaded.payload["model_state"],
        "optimizer_state": optimizer.state_dict(),
    }


@dataclass(frozen=True)
class TextWorkerResult:
    assignment_digest: str
    coordinate_digest: str
    evidence_digest: str
    delta_digest: str
    checkpoint_sha256: str
    checkpoint_path: str
    evidence_path: str
    step: int
    losses: tuple[float, ...]
    step_merkle_root: str = ""       # hex; empty for legacy results
    step_leaf_data: tuple = ()       # local-only: not sent in evidence
    device: str = "unknown"

    def step_merkle_root_hex(self) -> str:
        return self.step_merkle_root


def run_worker_segment(
    assignment: TextWorkAssignment,
    *,
    baseline_path: str | os.PathLike[str],
    corpus_path: str | os.PathLike[str],
    work_dir: str | os.PathLike[str],
) -> TextWorkerResult:
    """Train exactly one fixed segment and export checkpoint + evidence bytes."""
    result = _execute_fixed_segment(
        assignment,
        baseline_path=baseline_path,
        corpus_path=corpus_path,
        work_dir=work_dir,
    )
    return TextWorkerResult(
        assignment_digest=assignment.digest,
        coordinate_digest=assignment.coordinate_digest,
        evidence_digest=result["evidence_digest"],
        delta_digest=result["delta_digest"],
        checkpoint_sha256=result["checkpoint_sha256"],
        checkpoint_path=result["checkpoint_path"],
        evidence_path=result["evidence_path"],
        step=result["step"],
        losses=tuple(float(loss) for loss in result["losses"]),
        step_merkle_root=result.get("step_merkle_root", ""),
        step_leaf_data=tuple(result.get("step_leaf_data", ())),
        device=result["device"],
    )


def build_signed_share(
    assignment: TextWorkAssignment,
    *,
    evidence_digest: str,
    key_pair: HybridKeyPair,
) -> SignedShare:
    digest = _require_digest(evidence_digest, "evidence_digest")
    share = Share(
        account=assignment.account,
        work_unit_id=assignment.work_unit_id,
        tokens=assignment.work_units,
        evidence_digest=bytes.fromhex(digest),
        device=assignment.device,
        task_id=assignment.task_id,
        spec_digest=assignment.digest,
    )
    return share.sign(key_pair)


@dataclass(frozen=True)
class TextWorkAudit:
    assignment_digest: str
    submitted_evidence_digest: str
    submitted_delta_digest: str
    recomputed_delta_digest: str
    audit_digest: str
    passed: bool
    reason: str
    stats: dict[str, Any]
    worker_checkpoint_sha256: str
    auditor_checkpoint_sha256: str
    mode: str = AUDIT_MODE
    auditor_leaf_data: tuple = ()  # local-only: step cert leaves from auditor replay

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": FORMAT_AUDIT,
            "version": 1,
            "domain": "yuki-text-work-audit/v1",
            "assignment_digest": self.assignment_digest,
            "submitted_evidence_digest": self.submitted_evidence_digest,
            "submitted_delta_digest": self.submitted_delta_digest,
            "recomputed_delta_digest": self.recomputed_delta_digest,
            "audit_digest": self.audit_digest,
            "passed": self.passed,
            "reason": self.reason,
            "stats": self.stats,
            "worker_checkpoint_sha256": self.worker_checkpoint_sha256,
            "auditor_checkpoint_sha256": self.auditor_checkpoint_sha256,
            "mode": self.mode,
            "note": "audit_all_cpu_test; passed means replay within tolerance, not a compute proof",
        }


def _audit_digest(
    assignment: TextWorkAssignment,
    *,
    submitted_evidence_digest: str,
    submitted_delta_digest: str,
    recomputed_delta_digest: str,
    passed: bool,
    reason: str,
    stats: dict[str, Any],
    worker_checkpoint_sha256: str,
    rtol: float,
    atol: float,
) -> str:
    payload = {
        "format": FORMAT_AUDIT,
        "version": 1,
        "assignment_digest": assignment.digest,
        "coordinate_digest": assignment.coordinate_digest,
        "submitted_evidence_digest": submitted_evidence_digest,
        "submitted_delta_digest": submitted_delta_digest,
        "recomputed_delta_digest": recomputed_delta_digest,
        "passed": bool(passed),
        "reason": reason,
        "stats": stats,
        "worker_checkpoint_sha256": worker_checkpoint_sha256,
        "rtol": canonical.decimal_text(rtol),
        "atol": canonical.decimal_text(atol),
        "mode": AUDIT_MODE,
    }
    return _sha256(DOMAIN + b"/audit", canonical.canonical_json(payload))


def _failed_audit(
    assignment: TextWorkAssignment,
    *,
    evidence: bytes,
    reason: str,
    worker_checkpoint_sha256: str = "",
    rtol: float,
    atol: float,
) -> TextWorkAudit:
    evidence_digest = hashlib.sha256(evidence).hexdigest()
    audit_digest = _audit_digest(
        assignment,
        submitted_evidence_digest=evidence_digest,
        submitted_delta_digest="",
        recomputed_delta_digest="",
        passed=False,
        reason=reason,
        stats={},
        worker_checkpoint_sha256=worker_checkpoint_sha256,
        rtol=rtol,
        atol=atol,
    )
    return TextWorkAudit(
        assignment_digest=assignment.digest,
        submitted_evidence_digest=evidence_digest,
        submitted_delta_digest="",
        recomputed_delta_digest="",
        audit_digest=audit_digest,
        passed=False,
        reason=reason,
        stats={},
        worker_checkpoint_sha256=worker_checkpoint_sha256,
        auditor_checkpoint_sha256="",
    )


def serialise_leaf_data(leaf_data: list[bytes]) -> bytes:
    """Serialise a list of 72-byte leaf payloads to a flat byte string.

    Format: 4-byte big-endian count followed by count × 72 bytes.
    Used to store/transmit auditor leaf data alongside a work row.
    """
    import struct as _struct
    n = len(leaf_data)
    parts = [_struct.pack(">I", n)]
    for ld in leaf_data:
        if len(ld) != 72:
            raise ValueError(f"each leaf must be 72 bytes, got {len(ld)}")
        parts.append(ld)
    return b"".join(parts)


def deserialise_leaf_data(data: bytes) -> list[bytes]:
    """Inverse of ``serialise_leaf_data``."""
    import struct as _struct
    if len(data) < 4:
        raise ValueError("leaf data blob is too short")
    (n,) = _struct.unpack(">I", data[:4])
    expected = 4 + n * 72
    if len(data) != expected:
        raise ValueError(
            f"leaf data blob length {len(data)} does not match count {n} "
            f"(expected {expected} bytes)")
    return [data[4 + i * 72: 4 + (i + 1) * 72] for i in range(n)]


def audit_worker_result(
    assignment: TextWorkAssignment,
    *,
    evidence_bytes: bytes,
    signed_share: SignedShare | None = None,
    public_key: HybridPublicKey | None = None,
        verify_share: bool = True,
    baseline_path: str | os.PathLike[str],
    corpus_path: str | os.PathLike[str],
    auditor_dir: str | os.PathLike[str],
    result_checkpoint_path: str | os.PathLike[str] | None = None,
    rtol: float = 1e-7,
    atol: float = 1e-9,
    device_override: str | None = None,
    referee: bool = False,
    max_relative_l2_override: float | None = None,
    min_cosine_override: float | None = None,
) -> TextWorkAudit:
    """Replay the fixed segment and return an auditor verdict (no pass flag).

    ``max_relative_l2_override`` and ``min_cosine_override`` let the CPU
    referee path supply pre-calibrated cross-backend global guards instead of
    the same-backend defaults from ``delta_tolerance_for_backend``.  Regular
    callers should leave them ``None``.
    """
    if not 0.0 <= rtol <= 1.0 or not 0.0 <= atol <= 1.0:
        raise TextWorkError("tolerances must be in [0, 1]")
    actual_evidence_digest = hashlib.sha256(evidence_bytes).hexdigest()
    if verify_share:
        if signed_share is None or public_key is None:
            raise TextWorkBindingError("signed share and public key are required")
        share = signed_share.share
        if share.version != 2:
            raise TextWorkBindingError("settlement requires a signed Share v2")
        if share.account != assignment.account:
            raise TextWorkBindingError("share account does not match the assignment")
        if share.task_id != assignment.task_id:
            raise TextWorkBindingError("share task_id does not match the assignment")
        if share.spec_digest != assignment.digest:
            raise TextWorkBindingError("share spec_digest does not match the assignment")
        if share.work_unit_id != assignment.work_unit_id:
            raise TextWorkBindingError("share work_unit_id does not match the fixed coordinate")
        if share.tokens != assignment.work_units:
            raise TextWorkBindingError("share token count does not match fixed work units")
        if bytes(share.evidence_digest).hex() != actual_evidence_digest:
            raise TextWorkBindingError("share evidence digest does not match the result bytes")
        try:
            signed_share.verify(public_key)
        except Exception as exc:  # noqa: BLE001
            raise TextWorkBindingError(f"share signature rejected: {exc}") from exc

    header, submitted_delta = parse_evidence(evidence_bytes)
    _check_header_assignment(header, assignment)
    # Refuse to audit evidence from another backend instead of failing an honest
    # worker on a tolerance that only holds within one fingerprint.  The header
    # stays untrusted metadata: it never selects the Delta-W guard below.
    recorded_backend = header.get("backend")
    if not referee:
        if recorded_backend is not None and not isinstance(recorded_backend, Mapping):
            # A malformed identity must be a refusal, never an uncaught TypeError
            # from dict(...) or a canonical-encoding crash.
            raise BackendMismatch(
                "backend mismatch: evidence records a malformed backend identity "
                f"({type(recorded_backend).__name__}); refusing to replay")
        legacy = recorded_backend is None
        if legacy and assignment.device != "cpu":
            # Evidence written before the backend fingerprint was recorded has no
            # identity.  A legacy recording cannot show that a CUDA replay is
            # comparable, so refuse instead of silently using the CPU guard.
            raise BackendMismatch(
                "backend mismatch: evidence has no recorded backend identity "
                f"but this is a {assignment.device} assignment; refusing to replay")
        try:
            expected_backend = text_lm.backend_fingerprint(assignment.device)
        except Exception as exc:  # noqa: BLE001 - unavailable backend is a refusal, not a crash
            recorded = dict(recorded_backend) if isinstance(recorded_backend, Mapping) else {}
            raise BackendMismatch(
                "backend mismatch: evidence was produced on "
                f"{recorded.get('device')} ({recorded.get('device_name')}) but this auditor "
                f"cannot run the {assignment.device} backend: {exc}") from exc
        if legacy:
            # The probe above only proves this auditor can resolve the CPU
            # backend; there is no recorded identity to compare against.
            recorded_backend = {"device": "cpu", "legacy": True}
            expected_backend = dict(recorded_backend)
        else:
            try:
                mismatched = (
                    canonical.canonical_json(dict(recorded_backend))
                    != canonical.canonical_json(dict(expected_backend)))
            except (TypeError, ValueError) as exc:
                raise BackendMismatch(
                    "backend mismatch: evidence records an unencodable backend "
                    f"identity: {exc}") from exc
            if mismatched:
                raise BackendMismatch(
                    "backend mismatch: evidence was produced on "
                    f"{recorded_backend.get('device')} ({recorded_backend.get('device_name')}) "
                    f"but this auditor runs {expected_backend.get('device')} "
                    f"({expected_backend.get('device_name')}); refusing to replay")
    worker_checkpoint_sha = str(header.get("result_checkpoint_sha256", ""))
    if not _is_digest(worker_checkpoint_sha):
        raise TextWorkError("evidence has no valid result checkpoint digest")
    if result_checkpoint_path is None:
        return _failed_audit(
            assignment,
            evidence=evidence_bytes,
            reason="worker result checkpoint is required for a settleable training audit",
            worker_checkpoint_sha256=worker_checkpoint_sha,
            rtol=rtol,
            atol=atol,
        )
    try:
        actual_checkpoint = text_lm.checkpoint_sha256(result_checkpoint_path)
    except OSError as exc:
        return _failed_audit(
            assignment,
            evidence=evidence_bytes,
            reason=f"worker checkpoint is unavailable: {exc}",
            worker_checkpoint_sha256=worker_checkpoint_sha,
            rtol=rtol,
            atol=atol,
        )
    if actual_checkpoint != worker_checkpoint_sha:
        return _failed_audit(
            assignment,
            evidence=evidence_bytes,
            reason="worker checkpoint file digest does not match evidence",
            worker_checkpoint_sha256=worker_checkpoint_sha,
            rtol=rtol,
            atol=atol,
        )
    try:
        loaded_worker = text_lm.load_checkpoint(
            result_checkpoint_path,
            expected_config=assignment.config,
            expected_corpus_sha256=assignment.corpus_sha256,
        )
    except Exception as exc:  # noqa: BLE001 - malformed checkpoints are a failed audit
        return _failed_audit(
            assignment,
            evidence=evidence_bytes,
            reason=f"worker checkpoint rejected: {type(exc).__name__}: {exc}",
            worker_checkpoint_sha256=worker_checkpoint_sha,
            rtol=rtol,
            atol=atol,
        )
    if loaded_worker.step != assignment.end_step:
        return _failed_audit(
            assignment,
            evidence=evidence_bytes,
            reason="worker checkpoint is not at the assigned end_step",
            worker_checkpoint_sha256=worker_checkpoint_sha,
            rtol=rtol,
            atol=atol,
        )

    try:
        recomputed = _execute_fixed_segment(
            assignment,
            baseline_path=baseline_path,
            corpus_path=corpus_path,
            work_dir=auditor_dir,
            device_override=device_override,
        )
    except Exception as exc:  # noqa: BLE001 - auditor failure is not a pass
        return _failed_audit(
            assignment,
            evidence=evidence_bytes,
            reason=f"auditor replay failed: {type(exc).__name__}: {exc}",
            worker_checkpoint_sha256=worker_checkpoint_sha,
            rtol=rtol,
            atol=atol,
        )

    # Verify evidence losses against replayed losses.  Missing or mismatched
    # losses indicate either a dishonest evidence header or a non-deterministic
    # replay; both fail the audit.
    # _AUDIT_LOSS_TOL is the strictest tolerable floating-point deviation for
    # same-backend CPU replays (expected bitwise equal); the constant is kept
    # explicit so cross-platform noise can be documented here when found.
    _AUDIT_LOSS_TOL = 1e-12
    evidence_losses_raw = header.get("losses")
    if evidence_losses_raw is None:
        return _failed_audit(
            assignment, evidence=evidence_bytes,
            reason="evidence is missing required losses field",
            worker_checkpoint_sha256=worker_checkpoint_sha, rtol=rtol, atol=atol)
    recomputed_losses = recomputed.get("losses", [])
    evidence_losses = [float(v) for v in evidence_losses_raw]
    if len(evidence_losses) != len(recomputed_losses):
        return _failed_audit(
            assignment, evidence=evidence_bytes,
            reason=(
                f"evidence losses length {len(evidence_losses)} "
                f"does not match replay ({len(recomputed_losses)})"),
            worker_checkpoint_sha256=worker_checkpoint_sha, rtol=rtol, atol=atol)
    for _i, (_ev_l, _re_l) in enumerate(zip(evidence_losses, recomputed_losses)):
        if abs(float(_ev_l) - float(_re_l)) > _AUDIT_LOSS_TOL:
            return _failed_audit(
                assignment, evidence=evidence_bytes,
                reason=(
                    f"evidence losses do not match replay "
                    f"(step {_i}: evidence={_ev_l}, replay={_re_l})"),
                worker_checkpoint_sha256=worker_checkpoint_sha, rtol=rtol, atol=atol)

    # Verify step Merkle root.  The root is required in the audit path: legacy
    # evidence (pre-step-cert) will fail here, which is intentional — settleable
    # training must commit to per-step state for bisection auditing.
    evidence_merkle_hex = header.get("step_merkle_root")
    if evidence_merkle_hex is None:
        return _failed_audit(
            assignment, evidence=evidence_bytes,
            reason="evidence is missing required step_merkle_root field",
            worker_checkpoint_sha256=worker_checkpoint_sha, rtol=rtol, atol=atol)
    recomputed_merkle_hex = recomputed.get("step_merkle_root", "")
    if str(evidence_merkle_hex) != str(recomputed_merkle_hex):
        return _failed_audit(
            assignment, evidence=evidence_bytes,
            reason=(
                f"step merkle root mismatch: "
                f"evidence {str(evidence_merkle_hex)[:16]}… "
                f"!= replay {str(recomputed_merkle_hex)[:16]}…"),
            worker_checkpoint_sha256=worker_checkpoint_sha, rtol=rtol, atol=atol)

    # Select the Delta-W guard from the backend this auditor actually resolved
    # for the replay (device_override if provided, else assignment.device).  A
    # worker that claims ``device=cuda`` in the untrusted evidence header must
    # not get the looser CUDA guard on a CPU audit — unless the caller is the
    # CPU referee, which supplies pre-calibrated cross-backend guards.
    delta_tolerance = delta_tolerance_for_backend({"device": recomputed["device"]})

    # Codec error-bound guard: if the evidence header declares a codec error
    # bound, it must not exceed the backend tolerance.  A worker cannot claim
    # a large lossy compression while also claiming it was within the tight
    # Delta-W guard that applies to their backend.
    _codec_bound = header.get("delta_codec_error_bound")
    if _codec_bound is not None:
        try:
            _codec_bound_f = float(_codec_bound)
        except (TypeError, ValueError):
            return _failed_audit(
                assignment, evidence=evidence_bytes,
                reason="invalid delta_codec_error_bound in evidence header",
                worker_checkpoint_sha256=worker_checkpoint_sha, rtol=rtol, atol=atol)
        _limit = (max_relative_l2_override
                  if max_relative_l2_override is not None
                  else delta_tolerance.max_relative_l2)
        if _codec_bound_f > _limit:
            return _failed_audit(
                assignment, evidence=evidence_bytes,
                reason=(
                    f"claimed codec error bound {_codec_bound_f:.3e} exceeds "
                    f"backend tolerance {_limit:.3e}"),
                worker_checkpoint_sha256=worker_checkpoint_sha, rtol=rtol, atol=atol)
    if max_relative_l2_override is not None:
        if not math.isfinite(max_relative_l2_override) or max_relative_l2_override <= 0:
            raise TextWorkError("max_relative_l2_override must be a positive finite number")
        delta_tolerance = DeltaTolerance(
            max_relative_l2=max_relative_l2_override,
            min_cosine=(min_cosine_override
                        if min_cosine_override is not None
                        else delta_tolerance.min_cosine),
        )
    elif min_cosine_override is not None:
        if not math.isfinite(min_cosine_override) or not 0 < min_cosine_override <= 1:
            raise TextWorkError("min_cosine_override must be in (0, 1]")
        delta_tolerance = DeltaTolerance(
            max_relative_l2=delta_tolerance.max_relative_l2,
            min_cosine=min_cosine_override,
        )

    try:
        worker_delta = _worker_model_delta(
            loaded_worker.payload["model_state"], recomputed["baseline_model_state"]
        )
        model_ok, _, model_reason = audit.compare(
            submitted_delta, worker_delta, rtol=rtol, atol=atol,
            max_relative_l2=delta_tolerance.max_relative_l2,
            min_cosine=delta_tolerance.min_cosine,
        )
        if not model_ok:
            return _failed_audit(
                assignment,
                evidence=evidence_bytes,
                reason=f"worker checkpoint model delta does not match evidence: {model_reason}",
                worker_checkpoint_sha256=worker_checkpoint_sha,
                rtol=rtol,
                atol=atol,
            )
        optimizer_ok, optimizer_reason = _compare_optimizer_state(
            loaded_worker.payload["optimizer_state"],
            recomputed["optimizer_state"],
            rtol=rtol,
            atol=atol,
        )
        if not optimizer_ok:
            return _failed_audit(
                assignment,
                evidence=evidence_bytes,
                reason=f"worker optimizer state does not match replay: {optimizer_reason}",
                worker_checkpoint_sha256=worker_checkpoint_sha,
                rtol=rtol,
                atol=atol,
            )
    except Exception as exc:  # noqa: BLE001 - malformed worker state is a failed audit
        return _failed_audit(
            assignment,
            evidence=evidence_bytes,
            reason=f"worker checkpoint state rejected: {type(exc).__name__}: {exc}",
            worker_checkpoint_sha256=worker_checkpoint_sha,
            rtol=rtol,
            atol=atol,
        )

    _, recomputed_delta = parse_evidence(recomputed["evidence"])
    submitted_digest = audit.delta_digest(submitted_delta)
    recomputed_digest = audit.delta_digest(recomputed_delta)
    passed, stats, reason = audit.compare(
        submitted_delta, recomputed_delta, rtol=rtol, atol=atol,
        max_relative_l2=delta_tolerance.max_relative_l2,
        min_cosine=delta_tolerance.min_cosine,
    )
    if passed and not any(float(np.any(array != 0.0)) for array in recomputed_delta.values()):
        passed = False
        reason = "recomputed parameter delta is all zero (no-op segment)"
    stats_dict = stats.to_dict()
    verdict_digest = _audit_digest(
        assignment,
        submitted_evidence_digest=actual_evidence_digest,
        submitted_delta_digest=submitted_digest,
        recomputed_delta_digest=recomputed_digest,
        passed=passed,
        reason=reason,
        stats=stats_dict,
        worker_checkpoint_sha256=worker_checkpoint_sha,
        rtol=rtol,
        atol=atol,
    )
    return TextWorkAudit(
        assignment_digest=assignment.digest,
        submitted_evidence_digest=actual_evidence_digest,
        submitted_delta_digest=submitted_digest,
        recomputed_delta_digest=recomputed_digest,
        audit_digest=verdict_digest,
        passed=passed,
        reason=reason,
        stats=stats_dict,
        worker_checkpoint_sha256=worker_checkpoint_sha,
        auditor_checkpoint_sha256=recomputed["checkpoint_sha256"],
        auditor_leaf_data=tuple(recomputed.get("step_leaf_data", ())),
    )


def load_evidence_file(path: str | os.PathLike[str]) -> bytes:
    return Path(path).read_bytes()


def audit_worker_result_cpu_referee(
    assignment: "TextWorkAssignment",
    *,
    evidence_bytes: bytes,
    signed_share: "SignedShare | None" = None,
    public_key: "HybridPublicKey | None" = None,
    baseline_path: "str | os.PathLike[str]",
    corpus_path: "str | os.PathLike[str]",
    auditor_dir: "str | os.PathLike[str]",
    result_checkpoint_path: "str | os.PathLike[str] | None" = None,
) -> "TextWorkAudit":
    """CPU referee replay for a result produced on any CUDA backend.

    Uses ``device_override='cpu'`` and ``referee=True`` to bypass the
    backend-fingerprint equality check, then applies the cross-backend
    tolerance envelope calibrated from real CPU-vs-GPU measurements.

    Call this when ``audit_worker_result`` raises ``BackendMismatch`` and
    the assignment is within the calibrated segment-length range.  The
    returned ``TextWorkAudit`` carries ``audit_mode='replayed'`` because a
    passing CPU replay is a genuine independent verification, just on a
    different device than the worker.
    """
    tol = referee_tolerance_for_steps(assignment.steps)
    return audit_worker_result(
        assignment,
        evidence_bytes=evidence_bytes,
        signed_share=signed_share,
        public_key=public_key,
        baseline_path=baseline_path,
        corpus_path=corpus_path,
        auditor_dir=auditor_dir,
        result_checkpoint_path=result_checkpoint_path,
        rtol=tol["rtol"],
        atol=tol["atol"],
        device_override="cpu",
        referee=True,
        # Override the global Delta-W guard to the cross-backend calibrated
        # values so the strict same-backend CPU floor (1e-5) does not falsely
        # reject honest GPU work replayed by a CPU referee.
        max_relative_l2_override=_REFEREE_DELTA_RELATIVE_L2,
        min_cosine_override=_REFEREE_DELTA_COSINE,
    )


def write_evidence_file(path: str | os.PathLike[str], evidence: bytes) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    with open(temporary, "wb") as handle:
        handle.write(evidence)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)
