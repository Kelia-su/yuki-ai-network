"""CPU acceptance tests for the byte-level text LM.

The fixtures use real public-domain prose (Alice in Wonderland, Gutenberg #11),
not random tensors.  Everything here runs on CPU in seconds; the longer GPU run
is an explicit operator command, not part of pytest.
"""

from __future__ import annotations

import math
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import yuki.text_lm as text_lm  # noqa: E402

from yuki.text_lm import (  # noqa: E402
    TextLMError,
    TrainingConfig,
    build_model,
    checkpoint_sha256,
    configure_determinism,
    corpus_summary,
    generate_from_checkpoint,
    load_checkpoint,
    load_corpus,
    make_optimizer,
    partition_starts,
    resume,
    run_steps,
    sample_starts,
    train,
)

# Public-domain excerpt, repeated enough to give each split real text.
TEXT = (
    "Alice was beginning to get very tired of sitting by her sister on the bank, "
    "and of having nothing to do: once or twice she had peeped into the book her "
    "sister was reading, but it had no pictures or conversations in it, and what "
    "is the use of a book, thought Alice, without pictures or conversations?\n\n"
    "So she was considering in her own mind, as well as she could, for the hot day "
    "made her feel very sleepy and stupid, whether the pleasure of making a "
    "daisy-chain would be worth the trouble of getting up and picking the daisies, "
    "when suddenly a White Rabbit with pink eyes ran close by her.\n\n"
    "There was nothing so very remarkable in that; nor did Alice think it so very "
    "much out of the way to hear the Rabbit say to itself, Oh dear! Oh dear! I "
    "shall be late! But when the Rabbit actually took a watch out of its "
    "waistcoat-pocket, and looked at it, and then hurried on, Alice started to her "
    "feet, for it flashed across her mind that she had never before seen a rabbit "
    "with either a waistcoat-pocket, or a watch to take out of it, and burning with "
    "curiosity, she ran across the field after it, and fortunately was just in time "
    "to see it pop down a large rabbit-hole under the hedge.\n\n"
) * 3

CFG = TrainingConfig(
    context=8,
    n_layer=2,
    n_head=2,
    d_model=32,
    d_ff=64,
    batch=4,
    lr=0.01,
    seed=1234,
    eval_batch=8,
)


@pytest.fixture()
def corpus_file(tmp_path: Path) -> Path:
    path = tmp_path / "alice.txt"
    path.write_text(TEXT, encoding="utf-8")
    return path


def test_defaults_match_stage_two_architecture():
    cfg = TrainingConfig()
    assert (cfg.n_layer, cfg.n_head, cfg.d_model, cfg.context) == (2, 4, 128, 128)
    assert cfg.dropout == 0.0
    assert cfg.batch == 16


def test_real_text_gradient_update(corpus_file: Path):
    corpus = load_corpus(corpus_file)
    configure_determinism(CFG.seed)
    model = build_model(CFG)
    optimizer = make_optimizer(model, CFG)
    tokens = np.frombuffer(corpus.data, dtype=np.uint8)
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    losses = run_steps(
        model, optimizer, tokens, CFG, start_step=0, steps=3, device="cpu"
    )
    assert len(losses) == 3
    assert all(math.isfinite(loss) for loss in losses)
    changed = [
        name
        for name, parameter in model.named_parameters()
        if not torch.equal(before[name], parameter.detach())
    ]
    assert changed, "no parameter changed after three real optimizer steps"


def test_contiguous_partitions_never_cross(corpus_file: Path):
    corpus = load_corpus(corpus_file)
    summary = corpus_summary(corpus, CFG)
    split = summary["split"]
    assert split["train"]["end"] == split["val"]["start"]
    assert split["val"]["end"] == split["test"]["start"]
    assert split["test"]["end"] == len(corpus.data)

    tokens = np.frombuffer(corpus.data, dtype=np.uint8)
    segments = []
    for name in ("train", "val", "test"):
        start, end = split[name]["start"], split[name]["end"]
        segment = tokens[start:end]
        segments.append(segment)
        starts = partition_starts(len(segment), CFG.context)
        assert starts, f"{name} split has no evaluation window"
        for window_start in starts:
            assert window_start >= 0
            assert window_start + CFG.context + 1 <= len(segment)
    assert np.concatenate(segments).tobytes() == corpus.data

    train_length = split["train"]["end"] - split["train"]["start"]
    for step in range(25):
        starts = sample_starts(random.Random(step), train_length, CFG.context, CFG.batch)
        assert max(starts) + CFG.context + 1 <= train_length


def test_top_level_train_and_resume_only_sample_train_partition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def block(marker: str, size: int) -> bytes:
        unit = (marker + " " + TEXT).encode("utf-8")
        return (unit * (size // len(unit) + 1))[:size]

    path = tmp_path / "leak-check.txt"
    path.write_bytes(
        block("TRAINONLY", 2400) + block("VALONLY", 300) + block("TESTONLY", 300)
    )
    corpus = load_corpus(path)
    split = corpus_summary(corpus, CFG)["split"]
    assert (split["train"]["start"], split["train"]["end"]) == (0, 2400)
    assert (split["val"]["start"], split["val"]["end"]) == (2400, 2700)
    assert (split["test"]["start"], split["test"]["end"]) == (2700, 3000)
    assert b"TRAINONLY" in corpus.data[0:2400]
    assert b"VALONLY" in corpus.data[2400:2700]
    assert b"TESTONLY" in corpus.data[2700:3000]

    # Intercept the actual view handed to the optimizer loop, not just the
    # split helper.  A regression here would sample validation/test windows.
    real_run_steps = text_lm.run_steps
    seen: list[np.ndarray] = []

    def spy(model, optimizer, tokens, cfg, **kwargs):
        seen.append(np.array(tokens, copy=True))
        return real_run_steps(model, optimizer, tokens, cfg, **kwargs)

    monkeypatch.setattr(text_lm, "run_steps", spy)
    expected = np.frombuffer(corpus.data, dtype=np.uint8)[0:2400]
    checkpoint = tmp_path / "leak.pt"

    report = text_lm.train(
        corpus, CFG, steps=3, checkpoint_path=checkpoint, device="cpu"
    )
    assert len(seen) == 1
    assert seen[0].tobytes() == expected.tobytes()
    assert b"VALONLY" not in seen[0].tobytes()
    assert b"TESTONLY" not in seen[0].tobytes()
    assert report["training_partition"]["start"] == 0
    assert report["training_partition"]["end"] == 2400
    assert report["training_partition"]["bytes"] == 2400
    assert report["training_partition"]["windows_sampled"] == 3 * CFG.batch

    seen.clear()
    resumed = text_lm.resume(corpus, checkpoint, steps=2, device="cpu")
    assert len(seen) == 1
    assert seen[0].tobytes() == expected.tobytes()
    assert b"VALONLY" not in seen[0].tobytes()
    assert b"TESTONLY" not in seen[0].tobytes()
    assert resumed["run"]["mode"] == "resume"
    assert resumed["training_partition"]["start"] == 0
    assert resumed["training_partition"]["end"] == 2400


def test_effective_tokens_differ_from_samples(corpus_file: Path, tmp_path: Path):
    corpus = load_corpus(corpus_file)
    report = train(
        corpus,
        CFG,
        steps=5,
        checkpoint_path=tmp_path / "ckpt.pt",
        report_path=tmp_path / "report.json",
        device="cpu",
    )
    run = report["run"]
    assert run["steps_this_run"] == 5
    assert run["samples_this_run"] == 5 * CFG.batch
    assert run["effective_tokens_this_run"] == 5 * CFG.batch * CFG.context
    assert run["effective_tokens_total"] == 5 * CFG.batch * CFG.context
    assert report["metrics"]["validation"]["targets"] > 0
    assert report["task"]["work_units"] == 5 * CFG.batch * CFG.context
    assert report["task"]["targets_per_sample"] == CFG.context
    assert report["corpus"]["sha256"] == corpus.sha256
    assert report["training_partition"]["name"] == "train"
    assert report["training_partition"]["windows_sampled"] == 5 * CFG.batch
    determinism = report["environment"]["determinism"]
    assert determinism["tf32"] is False
    assert determinism["deterministic_algorithms_warn_only"] is False
    assert determinism["bitwise_reproducibility"] == "conditional"
    assert determinism["guaranteed_bitwise"] is False
    assert determinism["attention_backend"] == "math SDP; flash/mem-efficient disabled on CUDA"
    assert determinism["cublas_workspace_config"]
    assert (tmp_path / "report.json").is_file()
    assert load_checkpoint(tmp_path / "ckpt.pt").step == 5


def test_checkpoint_uses_only_native_torch_types(corpus_file: Path, tmp_path: Path):
    corpus = load_corpus(corpus_file)
    checkpoint = tmp_path / "native.pt"
    report = train(
        corpus,
        CFG,
        steps=1,
        checkpoint_path=checkpoint,
        report_path=tmp_path / "native.json",
        device="cpu",
    )
    assert type(report["environment"]["torch"]) is str
    assert report["environment"]["torch"] == str(torch.__version__)
    assert (
        report["environment"]["cuda_version"] is None
        or type(report["environment"]["cuda_version"]) is str
    )

    # Direct safe load with no add_safe_globals() registration: the checkpoint
    # must contain only tensors and native primitives, never TorchVersion.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)

    def is_native(value) -> bool:
        if torch.is_tensor(value):
            return True
        if value is None or type(value) in (bool, int, float, str):
            return True
        if type(value) is list or type(value) is tuple:
            return all(is_native(item) for item in value)
        if type(value) is dict:
            return all(
                type(key) in (str, int) and is_native(item)
                for key, item in value.items()
            )
        return False

    assert is_native(payload)
    assert type(payload["created_with"]["torch"]) is str
    assert payload["created_with"]["torch"] == str(torch.__version__)
    assert type(payload["config"]["precision"]) is str
    assert type(payload["base_digest"]) is str
    assert type(payload["step"]) is int
    assert all(torch.is_tensor(value) for value in payload["model_state"].values())
    assert all(type(loss) is float for loss in payload["recent_losses"])


def test_cpu_checkpoint_resume_is_bitwise_identical(corpus_file: Path, tmp_path: Path):
    # CPU-only equality check.  GPU bitwise equality is conditional on the
    # selected attention/cuBLAS kernels and must be measured by the operator.
    corpus = load_corpus(corpus_file)
    straight_path = tmp_path / "straight.pt"
    split_path = tmp_path / "split.pt"
    train(corpus, CFG, steps=6, checkpoint_path=straight_path, device="cpu")
    train(corpus, CFG, steps=3, checkpoint_path=split_path, device="cpu")
    resumed = resume(corpus, split_path, steps=3, device="cpu")

    straight = load_checkpoint(straight_path)
    continued = load_checkpoint(split_path)
    assert straight.step == continued.step == 6
    for key, value in straight.payload["model_state"].items():
        assert torch.equal(value, continued.payload["model_state"][key]), key
    assert continued.payload["effective_tokens"] == 6 * CFG.batch * CFG.context
    assert resumed["run"]["effective_tokens_this_run"] == 3 * CFG.batch * CFG.context
    assert resumed["checkpoint"]["sha256"] == checkpoint_sha256(split_path)


def test_wrong_corpus_or_config_is_rejected(corpus_file: Path, tmp_path: Path):
    corpus = load_corpus(corpus_file)
    checkpoint = tmp_path / "ckpt.pt"
    train(corpus, CFG, steps=2, checkpoint_path=checkpoint, device="cpu")

    other_path = tmp_path / "other.txt"
    other_path.write_text(TEXT.replace("Alice", "Bob") + "\n", encoding="utf-8")
    other = load_corpus(other_path)
    with pytest.raises(TextLMError):
        resume(other, checkpoint, steps=1, device="cpu")

    with pytest.raises(TextLMError):
        load_checkpoint(checkpoint, expected_config=replace(CFG, lr=CFG.lr * 2))


def test_generation_is_context_limited(corpus_file: Path, tmp_path: Path):
    corpus = load_corpus(corpus_file)
    checkpoint = tmp_path / "ckpt.pt"
    train(corpus, CFG, steps=2, checkpoint_path=checkpoint, device="cpu")

    with pytest.raises(TextLMError):
        generate_from_checkpoint(
            checkpoint, "Alice", max_new_tokens=CFG.context + 1, temperature=0.0, device="cpu"
        )
    result = generate_from_checkpoint(
        checkpoint, "Alice", max_new_tokens=4, temperature=0.0, device="cpu"
    )
    assert result["generated_bytes"] == 4
    assert result["max_new_tokens"] == 4

    long_prompt = generate_from_checkpoint(
        checkpoint, "A" * 100, max_new_tokens=2, temperature=0.0, device="cpu"
    )
    assert long_prompt["truncated_prompt"] is True
    assert long_prompt["prompt_bytes_used"] == CFG.context


def test_unsafe_checkpoint_is_refused(tmp_path: Path):
    bad = tmp_path / "bad.pt"
    import torch

    torch.save({"format": "not-a-safe-payload", "payload": object()}, bad)
    with pytest.raises(TextLMError):
        load_checkpoint(bad)
