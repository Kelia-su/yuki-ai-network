"""Measured local training (Roadmap stage 1/2 groundwork).

Everything before this module assumed contribution weights arrived from
somewhere.  That assumption is the largest gap in the prototype: the whitepaper
sells *verified useful computation*, and "verified" cannot mean "trust the
number a worker sent".  This module produces weights the only way a prototype
honestly can — by actually training a small model and counting the tokens it
optimised over.

Scope, stated plainly:

* The model is a tiny character/token-level softmax language model implemented
  in numpy. It is real training (real gradients, real loss) but it is not a
  0.47B transformer and proves nothing about training at that scale.
* Workers train on disjoint corpus shards and their parameters are averaged
  (FedAvg-style). This exercises the *accounting and recovery* path, not
  distributed-training quality.
* Verification recomputes the validation loss from the submitted parameters.
  That catches corrupt or misreported results. It is **not** a fraud proof: a
  worker that trained on the wrong data can still produce a self-consistent
  checkpoint.  Independent verification (§6) remains research.

Determinism is a design requirement, not a nicety: the per-step RNG is derived
from ``(seed, worker, step)`` so a checkpoint resume replays bit-identically and
two runs of the same spec can be compared by digest.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from . import canonical

PARAM_NAMES = ("E", "W1", "b1", "W2", "b2")
DTYPE = "<f8"


class TrainingError(ValueError):
    pass


@dataclass(frozen=True)
class TrainConfig:
    """Small enough to train in a second, large enough to actually learn."""

    vocab: int = 32
    context: int = 4
    embed: int = 12
    hidden: int = 24
    lr: float = 0.15
    batch: int = 16
    seed: int = 20261206
    corpus_size: int = 20_000
    eval_batches: int = 8
    noise: float = 0.15

    def __post_init__(self) -> None:
        for name in ("vocab", "context", "embed", "hidden", "batch", "eval_batches"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise TrainingError(f"{name} must be a positive integer")
        if self.context < 1 or self.vocab < 2:
            raise TrainingError("need context >= 1 and vocab >= 2")
        if not 0 < self.lr < 10:
            raise TrainingError("lr out of range")

    def to_dict(self) -> dict:
        return {
            "vocab": self.vocab,
            "context": self.context,
            "embed": self.embed,
            "hidden": self.hidden,
            "lr": f"{self.lr:.12g}",
            "batch": self.batch,
            "seed": self.seed,
            "corpus_size": self.corpus_size,
            "eval_batches": self.eval_batches,
            "noise": f"{self.noise:.12g}",
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TrainConfig":
        return cls(
            vocab=int(data["vocab"]),
            context=int(data["context"]),
            embed=int(data["embed"]),
            hidden=int(data["hidden"]),
            lr=float(data["lr"]),
            batch=int(data["batch"]),
            seed=int(data["seed"]),
            corpus_size=int(data.get("corpus_size", 20_000)),
            eval_batches=int(data.get("eval_batches", 8)),
            noise=float(data.get("noise", 0.15)),
        )

    def digest(self) -> bytes:
        return hashlib.sha256(
            canonical.tagged(b"YUKI/v0.7/train-config", canonical.canonical_json(self.to_dict()))
        ).digest()


# ---------------------------------------------------------------------------
# corpus
# ---------------------------------------------------------------------------


def build_corpus(cfg: TrainConfig, *, seed_offset: int = 0, size: int | None = None) -> np.ndarray:
    """Synthetic sequence with a *learnable* structure plus noise.

    The chain follows a fixed permutation of the vocabulary and is corrupted
    with probability ``noise``.  A uniform corpus would floor the loss at
    log(vocab) and prove nothing; this one has a real signal, so tests can
    assert that loss actually falls and that resume replays it exactly.
    """
    length = cfg.corpus_size if size is None else size
    # The transition rule is shared by every shard and by the eval corpus: only
    # the samples differ.  Otherwise a worker would be evaluated on a different
    # "language" and validation loss would look like a training failure.
    permutation = np.random.default_rng([cfg.seed, 7]).permutation(cfg.vocab)
    rng = np.random.default_rng([cfg.seed, seed_offset, 13])

    tokens = np.empty(length, dtype=np.int64)
    tokens[0] = 0
    draws = rng.random(length)
    noise = rng.random(length)
    for index in range(1, length):
        previous = tokens[index - 1]
        if noise[index] < cfg.noise:
            tokens[index] = int(draws[index] * cfg.vocab)
        else:
            tokens[index] = int(permutation[previous])
    return tokens


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------


def init_params(cfg: TrainConfig) -> dict[str, np.ndarray]:
    rng = np.random.default_rng([cfg.seed, 1])
    return {
        "E": rng.normal(0.0, 0.10, (cfg.vocab, cfg.embed)),
        "W1": rng.normal(0.0, 1.0 / np.sqrt(cfg.context * cfg.embed), (cfg.context * cfg.embed, cfg.hidden)),
        "b1": np.zeros(cfg.hidden),
        "W2": rng.normal(0.0, 1.0 / np.sqrt(cfg.hidden), (cfg.hidden, cfg.vocab)),
        "b2": np.zeros(cfg.vocab),
    }


def _forward(params: dict[str, np.ndarray], context_tokens: np.ndarray) -> tuple[np.ndarray, dict]:
    batch = context_tokens.shape[0]
    x = params["E"][context_tokens].reshape(batch, -1)
    hidden = np.tanh(x @ params["W1"] + params["b1"])
    logits = hidden @ params["W2"] + params["b2"]
    return logits, {"x": x, "hidden": hidden, "batch": batch}


def loss_and_grads(
    params: dict[str, np.ndarray],
    context_tokens: np.ndarray,
    targets: np.ndarray,
) -> tuple[float, dict[str, np.ndarray]]:
    logits, cache = _forward(params, context_tokens)
    hidden = cache["hidden"]
    batch = cache["batch"]

    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    rows = np.arange(batch)
    loss = float(-np.mean(np.log(probs[rows, targets] + 1e-12)))

    dlogits = probs.copy()
    dlogits[rows, targets] -= 1.0
    dlogits /= batch

    grads: dict[str, np.ndarray] = {}
    grads["W2"] = hidden.T @ dlogits
    grads["b2"] = dlogits.sum(axis=0)
    dhidden = dlogits @ params["W2"].T
    dpre = dhidden * (1.0 - hidden * hidden)
    grads["W1"] = cache["x"].T @ dpre
    grads["b1"] = dpre.sum(axis=0)
    dx = (dpre @ params["W1"].T).reshape(batch, -1, params["E"].shape[1])
    dE = np.zeros_like(params["E"])
    np.add.at(dE, context_tokens, dx)
    grads["E"] = dE
    return loss, grads


def evaluate(params: dict[str, np.ndarray], cfg: TrainConfig, eval_tokens: np.ndarray) -> float:
    """Deterministic validation loss over fixed, non-overlapping windows."""
    total = 0.0
    batches = 0
    usable = len(eval_tokens) - cfg.context - 1
    if usable < cfg.batch:
        raise TrainingError("evaluation corpus is too small")
    stride = cfg.batch
    for batch_index in range(cfg.eval_batches):
        start = batch_index * stride
        if start + cfg.batch > usable:
            break
        contexts = np.stack([eval_tokens[start + offset : start + offset + cfg.context] for offset in range(cfg.batch)])
        targets = eval_tokens[start + cfg.context : start + cfg.context + cfg.batch]
        logits, _ = _forward(params, contexts)
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=1, keepdims=True)
        rows = np.arange(len(targets))
        total += float(-np.mean(np.log(probs[rows, targets] + 1e-12)))
        batches += 1
    return total / max(batches, 1)


# ---------------------------------------------------------------------------
# serialisation
# ---------------------------------------------------------------------------


def serialize_params(params: dict[str, np.ndarray]) -> bytes:
    parts: list[bytes] = [canonical.u8(len(PARAM_NAMES))]
    for name in PARAM_NAMES:
        if name not in params:
            raise TrainingError(f"missing parameter {name}")
        array = np.ascontiguousarray(params[name], dtype=DTYPE)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.ndim != 2:
            raise TrainingError(f"parameter {name} must be 1-D or 2-D")
        rows, cols = array.shape
        parts.append(
            canonical.blob(name.encode())
            + canonical.u32(rows)
            + canonical.u32(cols)
            + array.tobytes(order="C")
        )
    return b"".join(parts)


def deserialize_params(blob: bytes) -> dict[str, np.ndarray]:
    reader = canonical.Reader(blob)
    count = reader.u8(field="parameter count")
    if count != len(PARAM_NAMES):
        raise TrainingError(f"expected {len(PARAM_NAMES)} parameters, got {count}")
    params: dict[str, np.ndarray] = {}
    for _ in range(count):
        name = reader.blob(field="parameter name").decode("utf-8")
        rows = reader.u32(field="rows")
        cols = reader.u32(field="cols")
        raw = reader.take(rows * cols * 8, field=f"{name} data")
        array = np.frombuffer(raw, dtype=DTYPE).reshape(rows, cols).copy()
        params[name] = array.reshape(-1) if name in ("b1", "b2") else array
    reader.finish()
    return params


def params_digest(params: dict[str, np.ndarray]) -> bytes:
    return hashlib.sha256(
        canonical.tagged(b"YUKI/v0.7/train-weights", serialize_params(params))
    ).digest()


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------


def _batch_rng(seed: int, worker: int, step: int) -> np.random.Generator:
    return np.random.default_rng([seed, worker, step, 11])


@dataclass
class Trainer:
    cfg: TrainConfig
    worker: int = 0
    params: dict[str, np.ndarray] = field(default_factory=dict)
    step: int = 0

    def __post_init__(self) -> None:
        if not self.params:
            self.params = init_params(self.cfg)
        if self.step < 0:
            raise TrainingError("step must not be negative")

    def train_steps(self, steps: int, *, tokens: np.ndarray) -> list[float]:
        if steps < 0:
            raise TrainingError("steps must not be negative")
        losses: list[float] = []
        for _ in range(steps):
            rng = _batch_rng(self.cfg.seed, self.worker, self.step)
            starts = rng.integers(0, len(tokens) - self.cfg.context - 1, size=self.cfg.batch)
            contexts = np.stack([tokens[s : s + self.cfg.context] for s in starts])
            targets = np.array([tokens[s + self.cfg.context] for s in starts])
            loss, grads = loss_and_grads(self.params, contexts, targets)
            for name in PARAM_NAMES:
                self.params[name] -= self.cfg.lr * grads[name]
            losses.append(loss)
            self.step += 1
        return losses

    def checkpoint(self) -> dict:
        return {
            "config": self.cfg.to_dict(),
            "worker": self.worker,
            "step": self.step,
            "weights": serialize_params(self.params),
        }

    @classmethod
    def from_checkpoint(cls, checkpoint: dict) -> "Trainer":
        return cls(
            cfg=TrainConfig.from_dict(checkpoint["config"]),
            worker=int(checkpoint["worker"]),
            params=deserialize_params(checkpoint["weights"]),
            step=int(checkpoint["step"]),
        )


@dataclass(frozen=True)
class TrainingResult:
    run_id: str
    config: TrainConfig
    worker: int
    shard: int
    steps: int
    batch: int
    tokens: int
    config_digest: bytes
    weights_digest: bytes
    val_loss: float
    losses: tuple[float, ...]
    weights: bytes

    @property
    def work_unit_id(self) -> str:
        return f"{self.run_id}:w{self.worker}:s{self.shard}"

    def summary(self) -> dict:
        return {
            "work_unit_id": self.work_unit_id,
            "worker": self.worker,
            "shard": self.shard,
            "steps": self.steps,
            "tokens": self.tokens,
            "val_loss": round(self.val_loss, 6),
            "first_loss": round(self.losses[0], 6) if self.losses else None,
            "last_loss": round(self.losses[-1], 6) if self.losses else None,
            "weights_digest": self.weights_digest.hex(),
            "config_digest": self.config_digest.hex(),
        }


def train_worker(
    cfg: TrainConfig,
    *,
    run_id: str,
    worker: int,
    shard: int,
    steps: int,
    tokens: np.ndarray | None = None,
    resume: dict | None = None,
) -> TrainingResult:
    trainer = Trainer.from_checkpoint(resume) if resume else Trainer(cfg, worker=worker)
    corpus = build_corpus(cfg, seed_offset=shard) if tokens is None else tokens
    losses = trainer.train_steps(steps, tokens=corpus)
    eval_tokens = build_corpus(cfg, seed_offset=1000 + shard, size=max(4096, cfg.eval_batches * cfg.batch * 4))
    val_loss = evaluate(trainer.params, cfg, eval_tokens)
    return TrainingResult(
        run_id=run_id,
        config=cfg,
        worker=worker,
        shard=shard,
        steps=trainer.step,
        batch=cfg.batch,
        tokens=trainer.step * cfg.batch,
        config_digest=cfg.digest(),
        weights_digest=params_digest(trainer.params),
        val_loss=val_loss,
        losses=tuple(losses),
        weights=serialize_params(trainer.params),
    )


def verify_result(result: TrainingResult) -> bool:
    """Recompute the validation loss from the submitted parameters.

    Catches truncated uploads, corrupted weights and misreported loss.  Does not
    and cannot prove the work was performed honestly — see the module docstring.
    """
    try:
        cfg = result.config
        params = deserialize_params(result.weights)
        if params_digest(params) != result.weights_digest:
            return False
        if cfg.digest() != result.config_digest:
            return False
        eval_tokens = build_corpus(
            cfg,
            seed_offset=1000 + result.shard,
            size=max(4096, cfg.eval_batches * cfg.batch * 4),
        )
        recomputed = evaluate(params, cfg, eval_tokens)
    except Exception:  # noqa: BLE001 - malformed submissions must not crash the verifier
        return False
    return abs(recomputed - result.val_loss) <= 1e-9


def average_params(results: Sequence[TrainingResult]) -> dict[str, np.ndarray]:
    if not results:
        raise TrainingError("need at least one result to average")
    accum: dict[str, np.ndarray] = {}
    for result in results:
        params = deserialize_params(result.weights)
        for name in PARAM_NAMES:
            accum[name] = accum.get(name, np.zeros_like(params[name])) + params[name]
    return {name: array / len(results) for name, array in accum.items()}
