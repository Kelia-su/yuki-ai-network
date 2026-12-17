"""Byte-level Transformer language model: real text, real training, safe resume.

This is the stage-2 entry point that replaces the synthetic numpy experiment as
the *default* way to measure training work.  The numpy model in
``yuki.training`` is kept for the original accounting tests and is documented as
a synthetic fixture, not as the language-model path.

Scope, stated plainly:

* 2 Transformer layers, 4 heads, width 128, byte vocabulary (256), context 128,
  dropout 0.  It is a genuinely trainable next-byte model, not a chat model.
* PyTorch is an **optional** dependency.  Importing ``yuki`` or the accounting
  CLI never imports torch; ``_torch()`` imports it lazily and raises a clear
  error if the optional ``train`` extra is absent.
* Training is offline by default.  The caller supplies a UTF-8 corpus; nothing
  is downloaded and no tokenizer is fetched.
* The corpus is split into contiguous train/val/test byte ranges.  Every sampled
  window (``context + 1`` bytes) lies wholly inside one partition.  A training
  step predicts ``batch * context`` next bytes, so effective tokens are
  ``steps * batch * context``; samples are ``steps * batch``.  These are not the
  same number and neither is a hashrate.
* Minibatch selection is derived from ``(seed, step)``; dropout is fixed at 0.
  Training samples only the train-split byte view
  (``split_ranges(...)["train"]``); validation/test bytes are used only for
  evaluation.  A checkpoint stores model, optimizer, completed step, config and
  corpus summary.  Resume replays step selection and optimizer state, but is
  **conditional**, not unconditionally bitwise: deterministic algorithms are
  requested with ``warn_only=True`` and the attention backend/cuBLAS environment
  are not pinned, so torch may select a different valid kernel.  The report
  records these conditions.  Cross-device/kernel differences are a numerical
  boundary, not evidence of cheating.
* Checkpoints are torch-saved as tensor/primitive payloads and loaded with
  ``weights_only=True``.  The file is written to a temporary file and atomically
  replaced; config/corpus/weights digests are checked on resume.

Integration with P1, stated honestly: this module provides a verifiable task
descriptor (task id, baseline digest, config digest, corpus digest, steps,
context, targets, work units) and a checkpoint/report interface, but it is **not
yet wired into PoolService/P1 audit**.  PoolService ``TaskSpec`` v1 counts
``steps * batch`` for the numpy head task; a Transformer step has
``batch * context`` targets.  Reusing v1's ``work_units`` would **understate**
work by a factor of ``context`` (it would count samples, not predicted bytes).
The next phase should add a versioned TaskSpec v2 with
``context``/``targets_per_sample`` defaults that keep numpy tasks unchanged.

Command line::

    python -m yuki.text_lm train    --corpus PATH --checkpoint PATH [--steps 500]
    python -m yuki.text_lm resume   --corpus PATH --checkpoint PATH --steps N
    python -m yuki.text_lm eval     --corpus PATH --checkpoint PATH --split val
    python -m yuki.text_lm generate --checkpoint PATH --prompt "Alice"

See ``docs/text-lm.md`` for exact acceptance commands and the fixed Alice hash.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
from collections.abc import Mapping
import random
import sys
import tempfile
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import canonical
from .fileio import atomic_replace

FORMAT_CHECKPOINT = "yuki-text-lm-checkpoint"
FORMAT_REPORT = "yuki-text-lm-report"
FORMAT_VERSION = 1
VOCAB_SIZE = 256
DEFAULT_SEED = 20261206
CODE_VERSION = "yuki-text-lm/1"
TASK_NAMESPACE = "YUKI/v0.1/text-lm-task"

__all__ = [
    "Corpus",
    "LoadedCheckpoint",
    "TextLMError",
    "TrainingConfig",
    "TrainingTask",
    "build_model",
    "causal_mask",
    "checkpoint_sha256",
    "configure_determinism",
    "corpus_summary",
    "evaluate_checkpoint",
    "evaluate_tokens",
    "generate_from_checkpoint",
    "load_checkpoint",
    "load_corpus",
    "main",
    "make_batch",
    "make_optimizer",
    "partition_starts",
    "resume",
    "run_steps",
    "sample_starts",
    "split_ranges",
    "train",
    "weights_digest",
]


class TextLMError(ValueError):
    """Raised for bad corpora, configs, checkpoints and generation requests."""


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _digest(tag: str, payload: bytes) -> str:
    return hashlib.sha256(tag.encode("utf-8") + b"\x00" + payload).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_hex_digest(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _torch():
    """Import torch lazily so the accounting CLI never loads it."""
    # Must be set before any CUDA context is created, hence before the import.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise TextLMError(
            "PyTorch is required for text-lm training but is not installed; "
            "install the optional extra with 'pip install -e .[train]' "
            "(or 'pip install torch') in an isolated environment"
        ) from exc
    return torch


def _torch_dtype(torch, precision: str):
    return torch.float64 if precision == "float64" else torch.float32


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


_FLOAT_CONFIG_FIELDS = ("dropout", "lr", "weight_decay", "train_fraction", "val_fraction",
                        "outer_lr", "outer_momentum")


@dataclass(frozen=True)
class TrainingConfig:
    """Fixed architecture and optimiser configuration.

    Defaults are the stage-2 acceptance configuration: 2 layers, 4 heads,
    width 128, feed-forward 512, byte vocabulary, context 128, dropout 0.
    """

    context: int = 128
    n_layer: int = 2
    n_head: int = 4
    d_model: int = 128
    d_ff: int = 512
    dropout: float = 0.0
    batch: int = 16
    lr: float = 3e-4
    weight_decay: float = 0.0
    seed: int = DEFAULT_SEED
    precision: str = "float32"
    train_fraction: float = 0.8
    val_fraction: float = 0.1
    eval_batch: int = 16
    # Execution-mode flags (8GB-card path).  Both stay out of the config digest
    # while at their default False value so checkpoints written before these
    # fields existed still verify; enabling them changes the digest and with it
    # the assignment identity, which is required because AMP changes numerics.
    grad_checkpoint: bool = False
    amp: bool = False
    # DiLoCo outer-optimizer hyperparameters (Douillard et al. 2023 §5.1).
    # Excluded from the digest at their default values so existing checkpoints
    # remain compatible; non-default values change the digest intentionally.
    outer_lr: float = 0.7
    outer_momentum: float = 0.9

    def __post_init__(self) -> None:
        for name in ("context", "n_layer", "n_head", "d_model", "d_ff", "batch", "eval_batch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise TextLMError(f"{name} must be a positive integer")
        for name in ("grad_checkpoint", "amp"):
            if not isinstance(getattr(self, name), bool):
                raise TextLMError(f"{name} must be a JSON boolean")
        if not math.isfinite(self.outer_lr) or not 0.0 < self.outer_lr <= 2.0:
            raise TextLMError("outer_lr must be finite and in (0, 2.0]")
        if not math.isfinite(self.outer_momentum) or not 0.0 <= self.outer_momentum < 1.0:
            raise TextLMError("outer_momentum must be finite and in [0, 1)")
        if self.d_model % self.n_head:
            raise TextLMError("d_model must be divisible by n_head")
        if self.dropout != 0.0:
            raise TextLMError("dropout must be 0.0: stochastic layers break resume determinism")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise TextLMError("seed must be a non-negative integer")
        if not math.isfinite(self.lr) or not 0.0 < self.lr < 10.0:
            raise TextLMError("lr must be finite and in (0, 10)")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise TextLMError("weight_decay must be finite and non-negative")
        if self.precision not in ("float32", "float64"):
            raise TextLMError("precision must be float32 or float64")
        if not 0.0 < self.train_fraction < 1.0 or not 0.0 < self.val_fraction < 1.0:
            raise TextLMError("train/val fractions must be in (0, 1)")
        if self.train_fraction + self.val_fraction >= 1.0:
            raise TextLMError("train_fraction + val_fraction must be < 1")

    def to_dict(self) -> dict[str, Any]:
        return {field.name: getattr(self, field.name) for field in fields(self)}

    def canonical_dict(self) -> dict[str, Any]:
        """Config mapping safe for :func:`canonical.canonical_json`.

        The public ``to_dict()`` keeps the historical float representation so
        ``digest()`` and checkpoint compatibility are unchanged.  Canonical
        callers get the same values as explicit decimal strings instead.
        """
        data = self.to_dict()
        for name in _FLOAT_CONFIG_FIELDS:
            data[name] = canonical.decimal_text(data[name])
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingConfig":
        if not isinstance(data, dict):
            raise TextLMError("config must be a mapping")
        defaults = cls()
        allowed = {field.name for field in fields(cls)}
        unknown = set(data) - allowed
        if unknown:
            raise TextLMError(f"unknown config keys: {sorted(unknown)}")
        ints = {"context", "n_layer", "n_head", "d_model", "d_ff", "batch", "seed", "eval_batch"}
        floats = {"dropout", "lr", "weight_decay", "train_fraction", "val_fraction",
                  "outer_lr", "outer_momentum"}
        kwargs: dict[str, Any] = {}
        try:
            for name in allowed:
                raw = data.get(name, getattr(defaults, name))
                if name in ints:
                    if isinstance(raw, bool):
                        raise ValueError(f"{name} must not be bool")
                    kwargs[name] = int(raw)
                elif name in floats:
                    kwargs[name] = float(raw)
                elif name == "precision":
                    kwargs[name] = str(raw)
                elif name in ("grad_checkpoint", "amp"):
                    if not isinstance(raw, bool):
                        raise ValueError(f"{name} must be a JSON boolean (true/false), got {type(raw).__name__}")
                    kwargs[name] = raw
                else:  # pragma: no cover - all fields are covered above
                    kwargs[name] = raw
            return cls(**kwargs)
        except (TypeError, ValueError) as exc:
            raise TextLMError(f"invalid config: {exc}") from exc

    def digest(self) -> str:
        # grad_checkpoint and amp are excluded from the digest when at their
        # default (False) so that checkpoints written before these fields existed
        # still verify.  Enabling either flag changes the digest intentionally,
        # because AMP changes the numeric trajectory of training.
        data = self.to_dict()
        if not data.get("grad_checkpoint"):
            data.pop("grad_checkpoint", None)
        if not data.get("amp"):
            data.pop("amp", None)
        # outer_lr and outer_momentum are excluded at their defaults (0.7, 0.9)
        # so existing checkpoints remain verifiable.
        if data.get("outer_lr") == 0.7:
            data.pop("outer_lr", None)
        if data.get("outer_momentum") == 0.9:
            data.pop("outer_momentum", None)
        return _digest("YUKI/v0.1/text-lm/config", _canonical_json(data))


# ---------------------------------------------------------------------------
# corpus and contiguous splits
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Corpus:
    data: bytes
    sha256: str
    path: str


def load_corpus(path: str | os.PathLike[str], *, expected_sha256: str | None = None) -> Corpus:
    """Read a UTF-8 file once, hash it, and optionally pin the expected hash."""
    corpus_path = Path(path)
    if not corpus_path.is_file():
        raise TextLMError(f"corpus is not a file: {corpus_path}")
    raw = corpus_path.read_bytes()
    if not raw:
        raise TextLMError("corpus is empty")
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TextLMError(f"corpus is not valid UTF-8: {exc}") from exc
    actual = _sha256_bytes(raw)
    if expected_sha256 is not None:
        expected = expected_sha256.strip().lower()
        if not _is_hex_digest(expected):
            raise TextLMError("expected SHA256 must be 64 hexadecimal characters")
        if actual != expected:
            raise TextLMError(f"corpus SHA256 mismatch: expected {expected}, got {actual}")
    return Corpus(data=raw, sha256=actual, path=str(corpus_path))


def split_ranges(total: int, cfg: TrainingConfig) -> dict[str, tuple[int, int]]:
    """Contiguous byte ranges; no sample may cross a boundary."""
    if total <= 0:
        raise TextLMError("corpus is empty")
    n_train = int(total * cfg.train_fraction)
    n_val = int(total * cfg.val_fraction)
    ranges = {
        "train": (0, n_train),
        "val": (n_train, n_train + n_val),
        "test": (n_train + n_val, total),
    }
    for name, (start, end) in ranges.items():
        if end - start < cfg.context + 2:
            raise TextLMError(
                f"corpus too small for a {name} split: have {end - start} bytes, "
                f"need at least context+2={cfg.context + 2}"
            )
    assert ranges["train"][1] == ranges["val"][0]
    assert ranges["val"][1] == ranges["test"][0]
    assert ranges["test"][1] == total
    return ranges


def partition_starts(length: int, context: int) -> list[int]:
    """Deterministic non-overlapping evaluation windows inside one partition."""
    if length <= context:
        return []
    return list(range(0, length - context, context))


def corpus_summary(corpus: Corpus, cfg: TrainingConfig) -> dict[str, Any]:
    ranges = split_ranges(len(corpus.data), cfg)
    split: dict[str, Any] = {}
    for name, (start, end) in ranges.items():
        segment = corpus.data[start:end]
        split[name] = {
            "start": start,
            "end": end,
            "bytes": end - start,
            "sha256": _sha256_bytes(segment),
            "windows": len(partition_starts(end - start, cfg.context)),
        }
    return {
        "sha256": corpus.sha256,
        "bytes": len(corpus.data),
        "path": corpus.path,
        "split_policy": "contiguous-byte-80-10-10/v1",
        "split": split,
    }


def sample_starts(rng: random.Random, length: int, context: int, count: int) -> list[int]:
    """Sample window starts that keep ``context + 1`` bytes inside ``length``."""
    max_start = length - context - 1
    if max_start < 0:
        raise TextLMError("partition is shorter than context + 1 bytes")
    if count < 1:
        raise TextLMError("count must be positive")
    return [rng.randint(0, max_start) for _ in range(count)]


# ---------------------------------------------------------------------------
# model (torch imported lazily)
# ---------------------------------------------------------------------------

_MODEL_CLASS: Any = None


def _enable_gradient_checkpointing(model) -> None:
    """Patch the TransformerEncoder to replay each layer with torch.utils.checkpoint.

    Called once per training run when cfg.grad_checkpoint=True.  Safe to call
    multiple times (second call is a no-op because the patched forward already
    uses checkpointing).  Applies only to ByteTransformer; other model classes
    are silently skipped.
    """
    torch = _torch()
    from torch.utils.checkpoint import checkpoint as _ckpt

    encoder = getattr(model, "encoder", None)
    if encoder is None or not hasattr(encoder, "layers"):
        return
    if getattr(encoder, "_grad_checkpoint_patched", False):
        return

    def ckpt_forward(src, mask=None, src_key_padding_mask=None, is_causal=None):
        output = src
        for layer in encoder.layers:
            def _make_fn(l):
                def _fn(x):
                    return l(x, src_mask=mask, is_causal=False)
                return _fn
            output = _ckpt(_make_fn(layer), output, use_reentrant=False)
        if encoder.norm is not None:
            output = encoder.norm(output)
        return output

    encoder.forward = ckpt_forward
    encoder._grad_checkpoint_patched = True


def _model_class():
    global _MODEL_CLASS
    if _MODEL_CLASS is not None:
        return _MODEL_CLASS
    torch = _torch()
    from torch import nn

    class ByteTransformer(nn.Module):
        def __init__(self, cfg: TrainingConfig) -> None:
            super().__init__()
            self.context = int(cfg.context)
            self.vocab_size = VOCAB_SIZE
            self.token = nn.Embedding(VOCAB_SIZE, cfg.d_model)
            self.position = nn.Embedding(cfg.context, cfg.d_model)
            layer = nn.TransformerEncoderLayer(
                d_model=cfg.d_model,
                nhead=cfg.n_head,
                dim_feedforward=cfg.d_ff,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                layer, num_layers=cfg.n_layer, enable_nested_tensor=False
            )
            self.norm = nn.LayerNorm(cfg.d_model)
            self.head = nn.Linear(cfg.d_model, VOCAB_SIZE)

        def forward(self, tokens, mask=None):
            if tokens.ndim != 2:
                raise ValueError("tokens must have shape (batch, context)")
            length = int(tokens.shape[1])
            if not 1 <= length <= self.context:
                raise ValueError(f"sequence length {length} outside 1..{self.context}")
            positions = torch.arange(length, device=tokens.device)
            hidden = self.token(tokens) + self.position(positions).unsqueeze(0)
            hidden = self.encoder(hidden, mask=mask)
            return self.head(self.norm(hidden))

    _MODEL_CLASS = ByteTransformer
    return _MODEL_CLASS


def build_model(cfg: TrainingConfig):
    torch = _torch()
    model = _model_class()(cfg)
    return model.to(dtype=_torch_dtype(torch, cfg.precision))


def make_optimizer(model, cfg: TrainingConfig):
    torch = _torch()
    return torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=cfg.weight_decay,
        foreach=False,
    )


def causal_mask(length: int, device):
    torch = _torch()
    mask = torch.full((length, length), float("-inf"), device=device)
    return torch.triu(mask, diagonal=1)


def make_batch(tokens, starts: Sequence[int], context: int, device):
    """Return ``(inputs, targets)``; targets are the context next-byte labels."""
    torch = _torch()
    if not isinstance(tokens, np.ndarray):
        tokens = np.frombuffer(tokens, dtype=np.uint8)
    if not starts:
        raise TextLMError("cannot build an empty batch")
    windows = []
    for start in starts:
        start = int(start)
        window = tokens[start : start + context + 1]
        if len(window) != context + 1:
            raise TextLMError(f"window at {start} crosses the partition boundary")
        windows.append(window)
    array = np.stack(windows).astype(np.int64, copy=True)
    inputs = torch.from_numpy(array[:, :-1]).to(device)
    targets = torch.from_numpy(array[:, 1:]).to(device)
    return inputs, targets


# ---------------------------------------------------------------------------
# determinism and digests
# ---------------------------------------------------------------------------


def configure_determinism(seed: int) -> dict[str, Any]:
    torch = _torch()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
    except (AttributeError, RuntimeError):  # pragma: no cover - build dependent
        pass
    if torch.cuda.is_available():
        # Memory-efficient/flash attention are not deterministic on all builds.
        # Pin the math SDP backend before any replay/worker CUDA context.
        for name, enabled in (("enable_flash_sdp", False),
                              ("enable_mem_efficient_sdp", False),
                              ("enable_math_sdp", True)):
            try:
                getattr(torch.backends.cuda, name)(enabled)
            except (AttributeError, RuntimeError):
                pass
    torch.use_deterministic_algorithms(True, warn_only=False)
    return {
        "seed": seed,
        "tf32": False,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "deterministic_algorithms": True,
        "deterministic_algorithms_warn_only": False,
        "bitwise_reproducibility": "conditional",
        "guaranteed_bitwise": False,
        "requires_same": ["torch", "cuda", "cublas", "gpu", "driver", "os"],
        "attention_backend": "math SDP; flash/mem-efficient disabled on CUDA",
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "note": (
            "no unconditional bitwise claim: warn_only=True permits a fallback "
            "to a valid but nondeterministic kernel, and the attention/cuBLAS "
            "kernels are not pinned.  CPU resume equality is tested; GPU "
            "bitwise equality must be measured under the same torch/CUDA/GPU/"
            "driver/cuBLAS environment.  Cross-device differences are expected "
            "and are not evidence of cheating"
        ),
    }


def backend_fingerprint(device: str | None = "cpu") -> dict:
    """Identity of an execution backend, used to match auditor against worker.

    Two runs on the same device reproduce bitwise (measured on a 3070 and a 5060);
    different models diverge by about 6e-05 after 32 steps.  An auditor may only
    compare against evidence produced by the same fingerprint, so the identity has to
    be recorded with the result rather than assumed.
    """
    torch = _torch()
    resolved = resolve_device(device)
    name = str(resolved)
    info: dict = {
        "device": name,
        # The same card on Windows and Linux does not reproduce bitwise: the wheels
        # are different binaries, and 101 versus 154 differed by a few ulps in the
        # optimizer state.  The platform is part of the backend identity so those two
        # are never treated as interchangeable auditors.
        "platform": sys.platform,
        "torch": str(torch.__version__),
        "cuda": None,
        "cudnn": None,
        "device_name": "cpu",
        "capability": None,
    }
    if name.startswith("cuda"):
        # Use the device index from the resolved device object, not a
        # hardcoded 0 — on a multi-GPU host this would fingerprint the
        # wrong card when the worker is assigned a device other than cuda:0.
        device_index = resolved.index if resolved.index is not None else 0
        props = torch.cuda.get_device_properties(device_index)
        info.update(
            device_name=str(props.name),
            capability=f"{props.major}.{props.minor}",
            cuda=None if torch.version.cuda is None else str(torch.version.cuda),
            cudnn=(
                None
                if torch.backends.cudnn.version() is None
                else str(torch.backends.cudnn.version())
            ),
        )
    else:
        info["device_name"] = platform.processor() or "cpu"
    return info


def fingerprint_digest(fingerprint: Mapping[str, Any]) -> str:
    """Stable digest of a backend fingerprint."""
    return hashlib.sha256(canonical.canonical_json(dict(fingerprint))).hexdigest()


def resolve_device(name: str | None):
    torch = _torch()
    if name is None or name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise TextLMError("CUDA was requested but torch.cuda.is_available() is false")
    try:
        return torch.device(name)
    except (RuntimeError, ValueError) as exc:
        raise TextLMError(f"invalid device {name!r}: {exc}") from exc


def _environment(torch, device, determinism: dict[str, Any]) -> dict[str, Any]:
    gpu = None
    if torch.cuda.is_available():
        try:
            gpu = torch.cuda.get_device_name(torch.cuda.current_device())
        except Exception:  # pragma: no cover - defensive, driver dependent
            gpu = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "cuda_version": None if torch.version.cuda is None else str(torch.version.cuda),
        "cuda_available": torch.cuda.is_available(),
        "gpu": gpu,
        "device": str(device),
        "determinism": determinism,
    }


def state_dict_digest(state: dict[str, Any]) -> str:
    torch = _torch()
    hasher = hashlib.sha256()
    for key in sorted(state):
        value = state[key]
        if not torch.is_tensor(value):
            raise TextLMError(f"state entry {key!r} is not a tensor")
        tensor = value.detach().cpu().contiguous()
        hasher.update(
            f"{key}|{tensor.dtype}|{tuple(tensor.shape)}|".encode("utf-8")
        )
        hasher.update(tensor.numpy().tobytes())
    return hasher.hexdigest()


def weights_digest(model) -> str:
    return state_dict_digest(model.state_dict())


# ---------------------------------------------------------------------------
# training / evaluation loops
# ---------------------------------------------------------------------------


def _step_rng(seed: int, step: int) -> random.Random:
    material = f"{seed}:{step}".encode("ascii")
    derived = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
    return random.Random(derived)


def run_steps(model, optimizer, tokens, cfg: TrainingConfig, *, start_step: int, steps: int, device,
              step_tracker=None):
    """Run ``steps`` deterministic optimizer updates; return per-step mean loss.

    When ``cfg.grad_checkpoint`` is True, gradient checkpointing is applied to
    each TransformerEncoderLayer to trade recomputation for VRAM savings (~40%).
    When ``cfg.amp`` is True, autocast + GradScaler are used (fp16 activations,
    fp32 master weights); only valid on CUDA with precision='float32'.
    AMP is silently skipped on CPU (autocast with fp16 is unsupported there).

    ``step_tracker``: optional :class:`yuki.step_cert.StepCertTracker` instance.
    When provided, the model state dict is captured after each optimizer step and
    recorded as a Merkle leaf, enabling Gensyn-Verde-style bisection auditing.
    The caller retrieves the Merkle root via ``step_tracker.merkle_root()``.
    Passing a tracker adds one ``model.state_dict()`` call per step (~1–3 ms
    extra on CPU; negligible on GPU for large models).
    """
    if start_step < 0 or steps < 0:
        raise TextLMError("start_step and steps must be non-negative")
    if steps == 0:
        return []
    torch = _torch()
    if cfg.amp and str(device) != "cpu" and cfg.precision != "float32":
        raise TextLMError("amp requires precision='float32'")
    use_amp = cfg.amp and str(device) != "cpu"
    if cfg.grad_checkpoint:
        _enable_gradient_checkpointing(model)
    try:
        scaler = torch.amp.GradScaler("cuda") if use_amp else None
    except TypeError:  # older torch without device arg
        scaler = torch.cuda.amp.GradScaler() if use_amp else None  # type: ignore[attr-defined]
    mask = causal_mask(cfg.context, device)
    losses: list[float] = []
    model.train()
    for offset in range(steps):
        step = start_step + offset
        rng = _step_rng(cfg.seed, step)
        starts = sample_starts(rng, len(tokens), cfg.context, cfg.batch)
        inputs, targets = make_batch(tokens, starts, cfg.context, device)
        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            try:
                _autocast = torch.amp.autocast("cuda")
            except TypeError:  # older torch
                _autocast = torch.cuda.amp.autocast()  # type: ignore[attr-defined]
            with _autocast:
                logits = model(inputs, mask=mask)
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1)
                )
        else:
            logits = model(inputs, mask=mask)
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1)
            )
        if not bool(torch.isfinite(loss)):
            raise TextLMError(f"non-finite loss at step {step}; lower the learning rate")
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        losses.append(float(loss.detach().cpu()))
        # Step certificate: record weight state for Merkle bisection auditing.
        if step_tracker is not None:
            step_tracker.record(step, starts, model.state_dict())
    return losses


def evaluate_tokens(model, tokens, cfg: TrainingConfig, *, device) -> dict[str, Any]:
    """Deterministic loss over non-overlapping windows fully inside a partition."""
    torch = _torch()
    starts = partition_starts(len(tokens), cfg.context)
    if not starts:
        raise TextLMError("partition is too short for one evaluation window")
    model.eval()
    mask = causal_mask(cfg.context, device)
    total = 0.0
    targets_seen = 0
    with torch.no_grad():
        for offset in range(0, len(starts), cfg.eval_batch):
            chunk = starts[offset : offset + cfg.eval_batch]
            inputs, targets = make_batch(tokens, chunk, cfg.context, device)
            logits = model(inputs, mask=mask)
            loss_sum = torch.nn.functional.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE),
                targets.reshape(-1),
                reduction="sum",
            )
            total += float(loss_sum.detach().cpu())
            targets_seen += int(targets.numel())
    loss = total / targets_seen
    return {
        "loss": loss,
        "perplexity": math.exp(min(loss, 700.0)),
        "targets": targets_seen,
        "windows": len(starts),
        "bytes": int(len(tokens)),
    }


def _evaluate_splits(model, corpus: Corpus, cfg: TrainingConfig, device) -> dict[str, Any]:
    tokens = np.frombuffer(corpus.data, dtype=np.uint8)
    ranges = split_ranges(len(tokens), cfg)
    return {
        "train": evaluate_tokens(model, tokens[ranges["train"][0] : ranges["train"][1]], cfg, device=device),
        "validation": evaluate_tokens(model, tokens[ranges["val"][0] : ranges["val"][1]], cfg, device=device),
        "test": evaluate_tokens(model, tokens[ranges["test"][0] : ranges["test"][1]], cfg, device=device),
    }


# ---------------------------------------------------------------------------
# checkpoints and reports (atomic, weights_only)
# ---------------------------------------------------------------------------


def checkpoint_sha256(path: str | os.PathLike[str]) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _to_cpu(value: Any) -> Any:
    torch = _torch()
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu(item) for item in value)
    return value


def save_checkpoint(
    path: str | os.PathLike[str],
    *,
    cfg: TrainingConfig,
    corpus: Corpus,
    model,
    optimizer,
    step: int,
    base_digest: str,
    recent_losses: Sequence[float],
) -> str:
    torch = _torch()
    if step < 0:
        raise TextLMError("step must be non-negative")
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    model_state = {
        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
    }
    payload = {
        "format": FORMAT_CHECKPOINT,
        "format_version": FORMAT_VERSION,
        "code_version": CODE_VERSION,
        "config": cfg.to_dict(),
        "config_digest": cfg.digest(),
        "corpus": corpus_summary(corpus, cfg),
        "base_digest": base_digest,
        "weights_digest": state_dict_digest(model_state),
        "step": int(step),
        "samples": int(step) * cfg.batch,
        "effective_tokens": int(step) * cfg.batch * cfg.context,
        "model_state": model_state,
        "optimizer_state": _to_cpu(optimizer.state_dict()),
        "recent_losses": [float(loss) for loss in list(recent_losses)[-20:]],
        "created_with": {"torch": str(torch.__version__), "code_version": CODE_VERSION},
    }
    fd, temp_name = tempfile.mkstemp(
        prefix=checkpoint_path.name + ".", suffix=".tmp", dir=str(checkpoint_path.parent)
    )
    os.close(fd)
    try:
        torch.save(payload, temp_name)
        with open(temp_name, "rb+") as handle:
            handle.flush()
            os.fsync(handle.fileno())
        atomic_replace(temp_name, checkpoint_path)
    finally:
        try:
            os.unlink(temp_name)
        except OSError:
            pass  # preserve any primary checkpoint/replace exception
    return checkpoint_sha256(checkpoint_path)


@dataclass(frozen=True)
class LoadedCheckpoint:
    path: str
    payload: dict[str, Any]
    config: TrainingConfig
    step: int
    corpus: dict[str, Any]
    base_digest: str


def load_checkpoint(
    path: str | os.PathLike[str],
    *,
    expected_config: TrainingConfig | None = None,
    expected_corpus_sha256: str | None = None,
) -> LoadedCheckpoint:
    """Load safely, then verify config/corpus/weights/token accounting."""
    torch = _torch()
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise TextLMError(f"checkpoint is not a file: {checkpoint_path}")
    try:
        payload = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise TextLMError(
            f"refusing to load checkpoint {checkpoint_path}: weights_only load failed: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise TextLMError("checkpoint payload must be a mapping")
    if payload.get("format") != FORMAT_CHECKPOINT:
        raise TextLMError("not a yuki text-lm checkpoint")
    if payload.get("format_version") != FORMAT_VERSION:
        raise TextLMError(f"unsupported checkpoint format_version: {payload.get('format_version')!r}")
    try:
        cfg = TrainingConfig.from_dict(payload["config"])
    except (KeyError, TextLMError) as exc:
        raise TextLMError(f"invalid checkpoint config: {exc}") from exc
    if payload.get("config_digest") != cfg.digest():
        raise TextLMError("checkpoint config digest mismatch")
    if expected_config is not None and cfg.to_dict() != expected_config.to_dict():
        raise TextLMError("checkpoint config does not match the requested config")
    step = int(payload.get("step", -1))
    if step < 0:
        raise TextLMError("checkpoint step must be non-negative")
    expected_tokens = step * cfg.batch * cfg.context
    if int(payload.get("effective_tokens", -1)) != expected_tokens:
        raise TextLMError("checkpoint effective_tokens does not match steps*batch*context")
    if int(payload.get("samples", -1)) != step * cfg.batch:
        raise TextLMError("checkpoint sample count does not match steps*batch")
    corpus = payload.get("corpus")
    if not isinstance(corpus, dict) or not _is_hex_digest(corpus.get("sha256")):
        raise TextLMError("checkpoint corpus summary is missing or invalid")
    if expected_corpus_sha256 is not None:
        expected = expected_corpus_sha256.strip().lower()
        if corpus["sha256"].lower() != expected:
            raise TextLMError("checkpoint corpus SHA256 does not match the supplied corpus")
    base_digest = payload.get("base_digest")
    if not _is_hex_digest(base_digest):
        raise TextLMError("checkpoint base_digest is missing or invalid")
    model_state = payload.get("model_state")
    if not isinstance(model_state, dict) or not model_state:
        raise TextLMError("checkpoint model_state is missing")
    try:
        actual_weights = state_dict_digest(model_state)
    except (TextLMError, TypeError, ValueError) as exc:
        raise TextLMError(f"checkpoint model_state is invalid: {exc}") from exc
    if payload.get("weights_digest") != actual_weights:
        raise TextLMError("checkpoint weights digest mismatch")
    if not isinstance(payload.get("optimizer_state"), dict):
        raise TextLMError("checkpoint optimizer_state is missing")
    return LoadedCheckpoint(
        path=str(checkpoint_path),
        payload=payload,
        config=cfg,
        step=step,
        corpus=corpus,
        base_digest=base_digest,
    )


def _validate_corpus_against_checkpoint(
    corpus: Corpus, cfg: TrainingConfig, stored: dict[str, Any]
) -> None:
    if stored.get("sha256") != corpus.sha256:
        raise TextLMError("corpus SHA256 does not match checkpoint")
    fresh = corpus_summary(corpus, cfg)
    if fresh["bytes"] != stored.get("bytes"):
        raise TextLMError("corpus byte length does not match checkpoint")
    if fresh["split"] != stored.get("split"):
        raise TextLMError("corpus split summary does not match checkpoint")


def model_from_checkpoint(loaded: LoadedCheckpoint, *, device: str | None = "auto"):
    _torch()
    resolved = resolve_device(device)
    model = build_model(loaded.config).to(resolved)
    try:
        model.load_state_dict(loaded.payload["model_state"], strict=True)
    except Exception as exc:
        raise TextLMError(f"checkpoint state does not fit the model: {exc}") from exc
    model.eval()
    return model, resolved


def optimizer_from_checkpoint(loaded: LoadedCheckpoint, model, device):
    torch = _torch()
    optimizer = make_optimizer(model, loaded.config)
    try:
        optimizer.load_state_dict(loaded.payload["optimizer_state"])
    except Exception as exc:
        raise TextLMError(f"checkpoint optimizer state is invalid: {exc}") from exc
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if torch.is_tensor(value):
                state[key] = value.to(device)
    return optimizer


def _atomic_write_json(path: str | os.PathLike[str], payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        atomic_replace(temp_name, target)
    finally:
        try:
            os.unlink(temp_name)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# verifiable task descriptor (P1-facing, not yet wired to PoolService)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainingTask:
    task_id: str
    base_digest: str
    config_digest: str
    data_digest: str
    code_version: str
    steps: int
    batch: int
    context: int
    seed: int
    optimizer: str = "adamw"
    precision: str = "float32"

    def __post_init__(self) -> None:
        if not self.task_id:
            raise TextLMError("task_id must not be empty")
        for name in ("base_digest", "config_digest", "data_digest"):
            if not _is_hex_digest(getattr(self, name)):
                raise TextLMError(f"{name} must be a 64-character hex digest")
        for name in ("steps", "batch", "context"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise TextLMError(f"{name} must be a positive integer")
        if self.optimizer != "adamw":
            raise TextLMError("unsupported optimizer in task descriptor")
        if self.precision not in ("float32", "float64"):
            raise TextLMError("unsupported precision in task descriptor")

    @property
    def samples(self) -> int:
        return self.steps * self.batch

    @property
    def targets_per_sample(self) -> int:
        return self.context

    @property
    def work_units(self) -> int:
        """Effective next-token targets, not samples and not hashes."""
        return self.steps * self.batch * self.context

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "task_id": self.task_id,
            "base_digest": self.base_digest,
            "config_digest": self.config_digest,
            "data_digest": self.data_digest,
            "code_version": self.code_version,
            "steps": self.steps,
            "batch": self.batch,
            "context": self.context,
            "seed": self.seed,
            "optimizer": self.optimizer,
            "precision": self.precision,
            "samples": self.samples,
            "targets_per_sample": self.targets_per_sample,
            "work_units": self.work_units,
        }

    def digest(self) -> str:
        return _digest(TASK_NAMESPACE, _canonical_json(self.to_dict()))

    def pool_projection(self) -> dict[str, Any]:
        """Superset for a future PoolService TaskSpec v2 adapter."""
        projected = dict(self.to_dict())
        projected.update(
            {
                "shard_digest": self.data_digest,
                "data_order": "contiguous-byte-split/v1",
                "compatible_with_pool_task_spec_v1": False,
                "work_units_semantics": "steps*batch*context next-byte targets",
            }
        )
        return projected

    @classmethod
    def create(
        cls, cfg: TrainingConfig, data_digest: str, base_digest: str, steps: int
    ) -> "TrainingTask":
        material = {
            "base_digest": base_digest,
            "config_digest": cfg.digest(),
            "data_digest": data_digest,
            "code_version": CODE_VERSION,
            "steps": int(steps),
            "batch": cfg.batch,
            "context": cfg.context,
        }
        task_id = "lm1-" + _digest(TASK_NAMESPACE + "/id", _canonical_json(material))[:16]
        return cls(
            task_id=task_id,
            base_digest=base_digest,
            config_digest=cfg.digest(),
            data_digest=data_digest,
            code_version=CODE_VERSION,
            steps=int(steps),
            batch=cfg.batch,
            context=cfg.context,
            seed=cfg.seed,
            optimizer="adamw",
            precision=cfg.precision,
        )


# ---------------------------------------------------------------------------
# top-level train / resume / eval / generate
# ---------------------------------------------------------------------------


def _execute(
    *,
    corpus: Corpus,
    cfg: TrainingConfig,
    model,
    optimizer,
    start_step: int,
    steps: int,
    checkpoint_path: str | os.PathLike[str],
    report_path: str | os.PathLike[str] | None,
    device,
    base_digest: str,
    mode: str,
    determinism: dict[str, Any],
) -> dict[str, Any]:
    torch = _torch()
    if report_path is not None and Path(report_path).resolve() == Path(checkpoint_path).resolve():
        raise TextLMError("report path must differ from checkpoint path")
    tokens = np.frombuffer(corpus.data, dtype=np.uint8)
    summary = corpus_summary(corpus, cfg)
    ranges = split_ranges(len(tokens), cfg)
    train_start, train_end = ranges["train"]
    # Leakage guard: the optimizer may only ever see the train-split view.
    # run_steps() samples by len(tokens), so handing it the full corpus would
    # silently draw windows from validation/test.
    train_tokens = tokens[train_start:train_end]
    training_partition = dict(summary["split"]["train"])
    training_partition.update(
        {
            "name": "train",
            "window_bytes": cfg.context + 1,
            "windows_sampled": steps * cfg.batch,
            "sampled_from": "run_steps(train_tokens)",
        }
    )
    started = time.perf_counter()
    losses = run_steps(
        model,
        optimizer,
        train_tokens,
        cfg,
        start_step=start_step,
        steps=steps,
        device=device,
    )
    train_seconds = time.perf_counter() - started
    eval_started = time.perf_counter()
    splits = _evaluate_splits(model, corpus, cfg, device)
    eval_seconds = time.perf_counter() - eval_started
    total_seconds = train_seconds + eval_seconds
    step_after = start_step + steps
    checkpoint_digest = save_checkpoint(
        checkpoint_path,
        cfg=cfg,
        corpus=corpus,
        model=model,
        optimizer=optimizer,
        step=step_after,
        base_digest=base_digest,
        recent_losses=losses,
    )
    task = TrainingTask.create(cfg, corpus.sha256, base_digest, step_after)
    parameter_count = sum(int(parameter.numel()) for parameter in model.parameters())
    report = {
        "format": FORMAT_REPORT,
        "format_version": FORMAT_VERSION,
        "task": task.to_dict(),
        "task_digest": task.digest(),
        "pool_projection": task.pool_projection(),
        "run": {
            "mode": mode,
            "steps_this_run": steps,
            "total_steps": step_after,
            "samples_this_run": steps * cfg.batch,
            "samples_total": step_after * cfg.batch,
            "effective_tokens_this_run": steps * cfg.batch * cfg.context,
            "effective_tokens_total": step_after * cfg.batch * cfg.context,
            "note": "one target per predicted next byte; effective tokens != samples",
        },
        "config": cfg.to_dict(),
        "config_digest": cfg.digest(),
        "corpus": summary,
        "training_partition": training_partition,
        "model": {
            "parameters": parameter_count,
            "context": cfg.context,
            "n_layer": cfg.n_layer,
            "n_head": cfg.n_head,
            "d_model": cfg.d_model,
            "d_ff": cfg.d_ff,
            "vocab": VOCAB_SIZE,
        },
        "environment": _environment(torch, device, determinism),
        "metrics": {
            "loss_first": losses[0] if losses else None,
            "loss_last": losses[-1] if losses else None,
            "loss_mean": (sum(losses) / len(losses)) if losses else None,
            "train": splits["train"],
            "validation": splits["validation"],
            "test": splits["test"],
        },
        "timing": {
            "train_seconds": train_seconds,
            "eval_seconds": eval_seconds,
            "total_seconds": total_seconds,
            "steps_per_second": (steps / train_seconds) if train_seconds > 0 else None,
        },
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": checkpoint_digest,
            "step": step_after,
            "format_version": FORMAT_VERSION,
        },
    }
    if report_path is not None:
        _atomic_write_json(report_path, report)
    return report


def train(
    corpus: Corpus,
    cfg: TrainingConfig,
    *,
    steps: int,
    checkpoint_path: str | os.PathLike[str],
    report_path: str | os.PathLike[str] | None = None,
    device: str | None = "auto",
    overwrite: bool = False,
) -> dict[str, Any]:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise TextLMError("steps must be a positive integer")
    checkpoint = Path(checkpoint_path)
    if checkpoint.exists() and not overwrite:
        raise TextLMError(
            f"checkpoint already exists: {checkpoint}; use resume or pass overwrite=True"
        )
    resolved = resolve_device(device)
    determinism = configure_determinism(cfg.seed)
    model = build_model(cfg).to(resolved)
    base_digest = weights_digest(model)
    optimizer = make_optimizer(model, cfg)
    return _execute(
        corpus=corpus,
        cfg=cfg,
        model=model,
        optimizer=optimizer,
        start_step=0,
        steps=steps,
        checkpoint_path=checkpoint_path,
        report_path=report_path,
        device=resolved,
        base_digest=base_digest,
        mode="train",
        determinism=determinism,
    )


def resume(
    corpus: Corpus,
    checkpoint_path: str | os.PathLike[str],
    *,
    steps: int,
    report_path: str | os.PathLike[str] | None = None,
    device: str | None = "auto",
    expected_config: TrainingConfig | None = None,
) -> dict[str, Any]:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise TextLMError("steps must be a positive integer")
    loaded = load_checkpoint(
        checkpoint_path,
        expected_config=expected_config,
        expected_corpus_sha256=corpus.sha256,
    )
    cfg = loaded.config
    _validate_corpus_against_checkpoint(corpus, cfg, loaded.corpus)
    resolved = resolve_device(device)
    determinism = configure_determinism(cfg.seed)
    model = build_model(cfg).to(resolved)
    try:
        model.load_state_dict(loaded.payload["model_state"], strict=True)
    except Exception as exc:
        raise TextLMError(f"checkpoint state does not fit the model: {exc}") from exc
    optimizer = optimizer_from_checkpoint(loaded, model, resolved)
    return _execute(
        corpus=corpus,
        cfg=cfg,
        model=model,
        optimizer=optimizer,
        start_step=loaded.step,
        steps=steps,
        checkpoint_path=checkpoint_path,
        report_path=report_path,
        device=resolved,
        base_digest=loaded.base_digest,
        mode="resume",
        determinism=determinism,
    )


def evaluate_checkpoint(
    corpus: Corpus,
    checkpoint_path: str | os.PathLike[str],
    *,
    splits: Sequence[str] = ("val",),
    device: str | None = "auto",
) -> dict[str, Any]:
    loaded = load_checkpoint(checkpoint_path, expected_corpus_sha256=corpus.sha256)
    _validate_corpus_against_checkpoint(corpus, loaded.config, loaded.corpus)
    resolved = resolve_device(device)
    determinism = configure_determinism(loaded.config.seed)
    model, _ = model_from_checkpoint(loaded, device=str(resolved))
    tokens = np.frombuffer(corpus.data, dtype=np.uint8)
    ranges = split_ranges(len(tokens), loaded.config)
    result: dict[str, Any] = {}
    for split in splits:
        if split not in ranges:
            raise TextLMError(f"unknown split {split!r}; expected train, val or test")
        start, end = ranges[split]
        result[split] = evaluate_tokens(
            model, tokens[start:end], loaded.config, device=resolved
        )
    return {
        "checkpoint": str(checkpoint_path),
        "config": loaded.config.to_dict(),
        "corpus": loaded.corpus,
        "splits": result,
        "environment": _environment(_torch(), resolved, determinism),
    }


def generate_from_checkpoint(
    checkpoint_path: str | os.PathLike[str],
    prompt: str,
    *,
    max_new_tokens: int | None = None,
    device: str | None = "auto",
    seed: int = 0,
    temperature: float = 0.8,
    top_k: int = 0,
) -> dict[str, Any]:
    loaded = load_checkpoint(checkpoint_path)
    cfg = loaded.config
    if max_new_tokens is None:
        max_new_tokens = min(128, cfg.context)
    if (
        isinstance(max_new_tokens, bool)
        or not isinstance(max_new_tokens, int)
        or max_new_tokens < 0
    ):
        raise TextLMError("max_new_tokens must be a non-negative integer")
    if max_new_tokens > cfg.context:
        raise TextLMError(
            f"max_new_tokens={max_new_tokens} exceeds model context {cfg.context}"
        )
    if not isinstance(prompt, str) or not prompt:
        raise TextLMError("prompt must be a non-empty string")
    if not math.isfinite(temperature) or temperature < 0.0:
        raise TextLMError("temperature must be finite and non-negative")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise TextLMError("top_k must be a non-negative integer")
    torch = _torch()
    resolved = resolve_device(device)
    configure_determinism(seed)
    model, _ = model_from_checkpoint(loaded, device=str(resolved))
    prompt_bytes = prompt.encode("utf-8")
    used = prompt_bytes[-cfg.context :]
    truncated = len(used) != len(prompt_bytes)
    window = list(used)
    generated = bytearray()
    for index in range(max_new_tokens):
        inputs = torch.tensor([window[-cfg.context :]], dtype=torch.long, device=resolved)
        mask = causal_mask(int(inputs.shape[1]), resolved)
        with torch.no_grad():
            logits = model(inputs, mask=mask)[0, -1]
        if temperature == 0.0:
            next_id = int(torch.argmax(logits).item())
        else:
            scaled = logits.float() / temperature
            generator = torch.Generator(device=resolved).manual_seed(seed + index)
            if top_k > 0:
                values, indices = torch.topk(scaled, k=min(top_k, VOCAB_SIZE))
                probabilities = torch.softmax(values, dim=-1)
                pick = int(torch.multinomial(probabilities, 1, generator=generator).item())
                next_id = int(indices[pick].item())
            else:
                probabilities = torch.softmax(scaled, dim=-1)
                next_id = int(torch.multinomial(probabilities, 1, generator=generator).item())
        next_id &= 0xFF
        generated.append(next_id)
        window.append(next_id)
        if len(window) > cfg.context:
            window = window[-cfg.context:]
    return {
        "checkpoint": str(checkpoint_path),
        "text": bytes(generated).decode("utf-8", errors="replace"),
        "prompt": prompt,
        "prompt_bytes": len(prompt_bytes),
        "prompt_bytes_used": len(used),
        "truncated_prompt": truncated,
        "generated_bytes": len(generated),
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_k": top_k,
        "seed": seed,
        "context": cfg.context,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _default_report(checkpoint: str) -> str:
    path = Path(checkpoint)
    return str(path.with_name(path.stem + ".report.json"))


def _add_corpus_args(parser: argparse.ArgumentParser, *, checkpoint: bool = True) -> None:
    parser.add_argument("--corpus", required=True, help="UTF-8 text file (read locally, never downloaded)")
    parser.add_argument("--sha256", default=None, help="optional pinned corpus SHA256")
    if checkpoint:
        parser.add_argument("--checkpoint", required=True, help="checkpoint path")
    parser.add_argument("--report", default=None, help="JSON report path")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--steps", type=int, default=500, help="optimizer steps for this invocation")


def _print_report(report: dict[str, Any]) -> None:
    run = report["run"]
    metrics = report["metrics"]
    print(f"task: {report['task']['task_id']}")
    print(f"checkpoint: {report['checkpoint']['path']}")
    print(f"checkpoint sha256: {report['checkpoint']['sha256']}")
    print(f"device: {report['environment']['device']} | torch {report['environment']['torch']}")
    print(
        f"steps: {run['steps_this_run']} this run / {run['total_steps']} total | "
        f"samples: {run['samples_this_run']} this run"
    )
    print(
        f"effective tokens: {run['effective_tokens_this_run']} this run / "
        f"{run['effective_tokens_total']} total"
    )
    print(
        "loss: train split {:.4f} | val {:.4f} (ppl {:.2f}) | test {:.4f} (ppl {:.2f})".format(
            metrics["train"]["loss"],
            metrics["validation"]["loss"],
            metrics["validation"]["perplexity"],
            metrics["test"]["loss"],
            metrics["test"]["perplexity"],
        )
    )
    print(f"seconds: {report['timing']['total_seconds']:.2f}")


def _cmd_train(args: argparse.Namespace) -> int:
    corpus = load_corpus(args.corpus, expected_sha256=args.sha256)
    cfg = TrainingConfig(
        context=args.context,
        n_layer=args.n_layer,
        n_head=args.n_head,
        d_model=args.d_model,
        d_ff=args.d_ff,
        dropout=0.0,
        batch=args.batch,
        lr=args.lr,
        seed=args.seed,
        eval_batch=args.eval_batch,
        grad_checkpoint=bool(getattr(args, "grad_checkpoint", False)),
        amp=bool(getattr(args, "amp", False)),
    )
    report = train(
        corpus,
        cfg,
        steps=args.steps,
        checkpoint_path=args.checkpoint,
        report_path=args.report or _default_report(args.checkpoint),
        device=args.device,
        overwrite=args.overwrite,
    )
    _print_report(report)
    return 0


def _cmd_resume(args: argparse.Namespace) -> int:
    corpus = load_corpus(args.corpus, expected_sha256=args.sha256)
    report = resume(
        corpus,
        args.checkpoint,
        steps=args.steps,
        report_path=args.report or _default_report(args.checkpoint),
        device=args.device,
    )
    _print_report(report)
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    corpus = load_corpus(args.corpus, expected_sha256=args.sha256)
    splits = ("train", "val", "test") if args.split == "all" else (args.split,)
    result = evaluate_checkpoint(
        corpus, args.checkpoint, splits=splits, device=args.device
    )
    print(json.dumps(result["splits"], indent=2, sort_keys=True))
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    result = generate_from_checkpoint(
        args.checkpoint,
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        seed=args.seed,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print(result["text"])
    metadata = {key: value for key, value in result.items() if key != "text"}
    print(json.dumps(metadata, ensure_ascii=False, sort_keys=True), file=sys.stderr)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m yuki.text_lm",
        description="Byte-level PyTorch language model; offline, measured work, safe resume",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train_parser = sub.add_parser("train", help="train from scratch and write a checkpoint")
    _add_corpus_args(train_parser)
    train_parser.add_argument("--context", type=int, default=128)
    train_parser.add_argument("--n-layer", type=int, default=2)
    train_parser.add_argument("--n-head", type=int, default=4)
    train_parser.add_argument("--d-model", type=int, default=128)
    train_parser.add_argument("--d-ff", type=int, default=512)
    train_parser.add_argument("--batch", type=int, default=16)
    train_parser.add_argument("--lr", type=float, default=3e-4)
    train_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    train_parser.add_argument("--eval-batch", type=int, default=16)
    train_parser.add_argument("--grad-checkpoint", action="store_true",
                              help="enable gradient checkpointing (saves ~40%% VRAM, slower)")
    train_parser.add_argument("--amp", action="store_true",
                              help="enable mixed-precision (fp16 activations, CUDA only)")
    train_parser.add_argument("--overwrite", action="store_true")
    train_parser.set_defaults(func=_cmd_train)

    resume_parser = sub.add_parser("resume", help="continue a checkpoint after verifying it")
    _add_corpus_args(resume_parser)
    resume_parser.set_defaults(func=_cmd_resume)

    eval_parser = sub.add_parser("eval", help="evaluate held-out splits from a checkpoint")
    _add_corpus_args(eval_parser)
    eval_parser.add_argument("--split", choices=("train", "val", "test", "all"), default="val")
    eval_parser.set_defaults(func=_cmd_eval)

    generate_parser = sub.add_parser("generate", help="sample bytes from a checkpoint")
    generate_parser.add_argument("--checkpoint", required=True)
    generate_parser.add_argument("--prompt", required=True)
    generate_parser.add_argument("--max-new-tokens", type=int, default=None)
    generate_parser.add_argument("--temperature", type=float, default=0.8)
    generate_parser.add_argument("--top-k", type=int, default=0)
    generate_parser.add_argument("--seed", type=int, default=0)
    generate_parser.add_argument("--device", default="auto")
    generate_parser.set_defaults(func=_cmd_generate)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (TextLMError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
