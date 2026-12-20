"""Commit-reveal protocol tests.

Covers:
- commit with delta_commitment + submit before reveal delay → DispatchConflict
- after advancing height past delay → receipt returned
- evidence delta differs from committed delta_commitment → DispatchConflict
- legacy commitment without delta_commitment still settles
- YUKI_REVEAL_DELAY_BLOCKS invalid value raises DispatchError; default is 2
"""
import base64
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

torch = pytest.importorskip("torch")

from yuki import SIGNATURE_SUITE, canonical, text_lm, text_work
from yuki.audit import delta_digest
from yuki.crypto.hybrid import HybridKeyPair
from yuki.crypto.wallet import Wallet
from yuki.accounts import registration_message
from yuki.native_node import NativeNode
from yuki.text_dispatch import (
    TextCoordinator, DispatchError, make_server,
    commitment_message, COMMIT_CONTEXT,
)
from yuki.text_protocol import digest


# ---------------------------------------------------------------------------
# Shared fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("cr-inputs")
    corpus = root / "corpus.txt"
    corpus.write_text("Alice followed the rabbit into the long tunnel. " * 12, encoding="utf-8")
    cfg = text_lm.TrainingConfig(
        context=8, n_layer=1, n_head=1, d_model=8, d_ff=16,
        batch=2, eval_batch=2, seed=77, precision="float64",
    )
    data = text_lm.load_corpus(corpus)
    baseline = root / "baseline.pt"
    text_lm.train(data, cfg, steps=1, checkpoint_path=baseline, device="cpu")
    wallet = Wallet.generate(account="cr-worker", network="yuki-testnet")
    treasury = Wallet.generate(account="cr-treasury", network="yuki-testnet")
    assignment = text_work.TextWorkAssignment(
        task_id="cr-task-1",
        account=wallet.address(),
        config=cfg,
        corpus_sha256=data.sha256,
        baseline_file_sha256=text_lm.checkpoint_sha256(baseline),
        baseline_weights_digest=text_lm.load_checkpoint(baseline).payload["weights_digest"],
        start_step=1,
        end_step=2,
    )
    produced = text_work.run_worker_segment(
        assignment, baseline_path=baseline, corpus_path=corpus,
        work_dir=root / "template",
    )
    evidence = Path(produced.evidence_path).read_bytes()
    signed = text_work.build_signed_share(
        assignment,
        evidence_digest=hashlib.sha256(evidence).hexdigest(),
        key_pair=wallet.key_pair(),
    )
    payload = {
        "assignment_digest": assignment.digest,
        "evidence": base64.b64encode(evidence).decode(),
        "checkpoint": base64.b64encode(Path(produced.checkpoint_path).read_bytes()).decode(),
        "signature": signed.signature.to_bytes().hex(),
    }
    # Compute delta_commitment for use in tests
    _, delta = text_work.parse_evidence(evidence)
    dc = delta_digest(delta)
    return SimpleNamespace(
        root=root, baseline=baseline, corpus=corpus,
        wallet=wallet, treasury=treasury,
        assignment=assignment, produced=produced,
        payload=payload, evidence=evidence, delta_commitment=dc,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _register(node, wallet):
    key = wallet.key_pair()
    msg = registration_message(
        key.public_key, network=node.network,
        suite=SIGNATURE_SUITE, activation_height=node.status()["height"],
    )
    node.register(key.public_key, key.sign(msg, ctx=canonical.MLDSA_CTX_POP))


def _setup(root, fixture, **env_overrides):
    """Create a fresh coordinator+server, applying env overrides for the duration."""
    for k, v in env_overrides.items():
        os.environ[k] = v
    try:
        producer = HybridKeyPair.generate()
        node = NativeNode(
            root / "node.db", network="yuki-testnet",
            producer_key=producer, treasury_account=fixture.treasury.address(),
        )
        _register(node, fixture.wallet)
        _register(node, fixture.treasury)
        coordinator = TextCoordinator(node, root / "coordinator")
        coordinator.register_task(
            fixture.assignment,
            baseline_path=fixture.baseline,
            corpus_path=fixture.corpus,
            settlement_day=0,
            window_id="window-0",
        )
        server = make_server(coordinator)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = "http://127.0.0.1:" + str(server.server_port)
        return SimpleNamespace(
            node=node, coordinator=coordinator, server=server,
            thread=thread, url=url,
        )
    finally:
        for k in env_overrides:
            os.environ.pop(k, None)


def _stop(ctx):
    ctx.server.shutdown()
    ctx.server.server_close()
    ctx.thread.join(10)
    ctx.node.store.close()


def _post_commit(url, wallet, assignment_digest, checkpoint_sha, evidence_sha,
                 delta_commitment=None):
    stamp = int(time.time())
    signature = wallet.key_pair().sign(
        commitment_message(assignment_digest, checkpoint_sha, evidence_sha, stamp,
                           delta_commitment=delta_commitment or ""),
        ctx=COMMIT_CONTEXT,
    )
    body = {
        "assignment_digest": assignment_digest,
        "checkpoint_sha256": checkpoint_sha,
        "evidence_sha256": evidence_sha,
    }
    if delta_commitment is not None:
        body["delta_commitment"] = delta_commitment
    req = Request(
        url + "/text-commit",
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "X-Yuki-Account": wallet.address().hex(),
            "X-Yuki-Time": str(stamp),
            "X-Yuki-Signature": signature.to_bytes().hex(),
        },
    )
    with urlopen(req, timeout=10) as r:
        return json.load(r)


def _post_result(url, payload):
    with urlopen(
        Request(url + "/text-result",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"}),
        timeout=60,
    ) as r:
        return json.load(r)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_reveal_delay_blocks_invalid_value_raises():
    """YUKI_REVEAL_DELAY_BLOCKS=bad must raise DispatchError at construction."""
    os.environ["YUKI_REVEAL_DELAY_BLOCKS"] = "bad"
    try:
        import tempfile
        producer = HybridKeyPair.generate()
        with tempfile.TemporaryDirectory() as d:
            node = NativeNode(
                Path(d) / "n.db", network="yuki-testnet",
                producer_key=producer, treasury_account=bytes(32),
            )
            try:
                with pytest.raises(DispatchError, match="YUKI_REVEAL_DELAY_BLOCKS"):
                    TextCoordinator(node, Path(d) / "coord")
            finally:
                node.store.close()
    finally:
        del os.environ["YUKI_REVEAL_DELAY_BLOCKS"]


def test_reveal_delay_blocks_default_is_2():
    """Default YUKI_REVEAL_DELAY_BLOCKS must be 2."""
    os.environ.pop("YUKI_REVEAL_DELAY_BLOCKS", None)
    import tempfile
    producer = HybridKeyPair.generate()
    with tempfile.TemporaryDirectory() as d:
        node = NativeNode(
            Path(d) / "n.db", network="yuki-testnet",
            producer_key=producer, treasury_account=bytes(32),
        )
        try:
            coordinator = TextCoordinator(node, Path(d) / "coord")
            assert coordinator.reveal_delay_blocks == 2
        finally:
            node.store.close()


def test_submit_before_reveal_delay_raises_conflict(tmp_path, fixture):
    """Submit with delta_commitment must be rejected before reveal delay elapses."""
    # Use delay=5 so the submit (at height 0) is definitely too early.
    os.environ["YUKI_REVEAL_DELAY_BLOCKS"] = "5"
    try:
        ctx = _setup(tmp_path, fixture)
    finally:
        os.environ.pop("YUKI_REVEAL_DELAY_BLOCKS", None)
    try:
        evidence_bytes = fixture.evidence
        checkpoint_sha = digest(base64.b64decode(fixture.payload["checkpoint"]))
        evidence_sha = digest(evidence_bytes)

        _post_commit(
            ctx.url, fixture.wallet,
            fixture.assignment.digest,
            checkpoint_sha, evidence_sha,
            delta_commitment=fixture.delta_commitment,
        )
        with pytest.raises(HTTPError) as exc:
            _post_result(ctx.url, fixture.payload)
        # The reveal delay is a transient state, not a permanent rejection:
        # the coordinator must answer 429 so the worker retries instead of
        # abandoning the submission.
        assert exc.value.code == 429
        body = json.loads(exc.value.read())
        assert "reveal window has not opened yet" in body["error"]
    finally:
        _stop(ctx)


def test_submit_after_reveal_delay_accepted(tmp_path, fixture):
    """Submit with delta_commitment succeeds once reveal delay has elapsed."""
    os.environ["YUKI_REVEAL_DELAY_BLOCKS"] = "2"
    try:
        ctx = _setup(tmp_path, fixture)
    finally:
        os.environ.pop("YUKI_REVEAL_DELAY_BLOCKS", None)
    try:
        evidence_bytes = fixture.evidence
        checkpoint_sha = digest(base64.b64decode(fixture.payload["checkpoint"]))
        evidence_sha = digest(evidence_bytes)

        _post_commit(
            ctx.url, fixture.wallet,
            fixture.assignment.digest,
            checkpoint_sha, evidence_sha,
            delta_commitment=fixture.delta_commitment,
        )
        # Advance chain height by 2 blocks to open the reveal window.
        for _ in range(2):
            ctx.node.produce_block()

        receipt = _post_result(ctx.url, fixture.payload)
        assert receipt["status"] in ("audited_pass", "pending_review")
    finally:
        _stop(ctx)


def test_submit_with_wrong_delta_commitment_rejected(tmp_path, fixture):
    """Submit whose evidence delta does not match committed delta_commitment must be rejected."""
    os.environ["YUKI_REVEAL_DELAY_BLOCKS"] = "2"
    try:
        ctx = _setup(tmp_path, fixture)
    finally:
        os.environ.pop("YUKI_REVEAL_DELAY_BLOCKS", None)
    try:
        evidence_bytes = fixture.evidence
        checkpoint_sha = digest(base64.b64decode(fixture.payload["checkpoint"]))
        evidence_sha = digest(evidence_bytes)

        # Commit a deliberately wrong delta_commitment (all-zero hex digest).
        wrong_dc = "0" * 64
        _post_commit(
            ctx.url, fixture.wallet,
            fixture.assignment.digest,
            checkpoint_sha, evidence_sha,
            delta_commitment=wrong_dc,
        )
        for _ in range(2):
            ctx.node.produce_block()

        with pytest.raises(HTTPError) as exc:
            _post_result(ctx.url, fixture.payload)
        assert exc.value.code == 409
        body = json.loads(exc.value.read())
        assert "delta" in body["error"]
    finally:
        _stop(ctx)


def test_legacy_commitment_without_delta_commitment_settles(tmp_path, fixture):
    """Commitments without delta_commitment (legacy) must still settle normally."""
    ctx = _setup(tmp_path, fixture)
    try:
        evidence_bytes = fixture.evidence
        checkpoint_sha = digest(base64.b64decode(fixture.payload["checkpoint"]))
        evidence_sha = digest(evidence_bytes)

        # Post a legacy commitment with no delta_commitment field.
        _post_commit(
            ctx.url, fixture.wallet,
            fixture.assignment.digest,
            checkpoint_sha, evidence_sha,
        )
        receipt = _post_result(ctx.url, fixture.payload)
        assert receipt["status"] in ("audited_pass", "pending_review")
    finally:
        _stop(ctx)
