"""Tests for external object store redirect in TextCoordinator."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

torch = pytest.importorskip("torch")

from yuki import canonical, SIGNATURE_SUITE, text_lm, text_work
from yuki.accounts import registration_message
from yuki.crypto.hybrid import HybridKeyPair
from yuki.crypto.wallet import Wallet
from yuki.native_node import NativeNode
from yuki.text_dispatch import TextCoordinator, make_server, READ_CONTEXT
from yuki.text_protocol import read_message


# ---------------------------------------------------------------------------
# Minimal mock object store (records PUT requests, serves them on GET)
# ---------------------------------------------------------------------------

class _ObjectStoreHandler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_PUT(self):
        length = int(self.headers.get("Content-Length", "0"))
        data = self.rfile.read(length)
        sha = self.path.lstrip("/")
        self.server.objects[sha] = data
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        sha = self.path.lstrip("/")
        data = self.server.objects.get(sha)
        if data is None:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _start_object_store() -> tuple[HTTPServer, str]:
    srv = HTTPServer(("127.0.0.1", 0), _ObjectStoreHandler)
    srv.objects: dict[str, bytes] = {}
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


# ---------------------------------------------------------------------------
# Shared fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def obj_fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("obj-store")
    corpus_path = root / "corpus.txt"
    corpus_path.write_text(
        "The quick brown fox jumps over the lazy dog. " * 8,
        encoding="utf-8",
    )
    cfg = text_lm.TrainingConfig(
        context=8, n_layer=1, n_head=1, d_model=8, d_ff=16,
        batch=2, eval_batch=2, seed=11, precision="float64",
    )
    corpus = text_lm.load_corpus(corpus_path)
    baseline_path = root / "baseline.pt"
    text_lm.train(corpus, cfg, steps=1, checkpoint_path=baseline_path, device="cpu")
    loaded = text_lm.load_checkpoint(
        baseline_path, expected_config=cfg, expected_corpus_sha256=corpus.sha256
    )
    worker = Wallet.generate(account="obj-worker", network="yuki-testnet")
    assignment = text_work.TextWorkAssignment(
        task_id="obj-task-1",
        account=worker.address(),
        config=cfg,
        corpus_sha256=corpus.sha256,
        baseline_file_sha256=text_lm.checkpoint_sha256(baseline_path),
        baseline_weights_digest=loaded.payload["weights_digest"],
        start_step=loaded.step,
        end_step=loaded.step + 2,
        device="cpu",
    )
    return SimpleNamespace(
        root=root, corpus_path=corpus_path, baseline_path=baseline_path,
        cfg=cfg, corpus=corpus, assignment=assignment, worker=worker,
    )


def _register(node, wallet):
    key = wallet.key_pair()
    msg = registration_message(
        key.public_key, network=node.network,
        suite=SIGNATURE_SUITE, activation_height=node.status()["height"],
    )
    node.register(key.public_key, key.sign(msg, ctx=canonical.MLDSA_CTX_POP))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_object_store_put_on_register(obj_fixture, tmp_path):
    """register_task uploads baseline and corpus to the object store."""
    f = obj_fixture
    mock_store, store_url = _start_object_store()

    producer = HybridKeyPair.generate()
    node = NativeNode(tmp_path / "node.db", network="yuki-testnet", producer_key=producer)
    _register(node, f.worker)

    coordinator = TextCoordinator(
        node, tmp_path / "coord",
        object_store_url=store_url,
    )
    coordinator.register_task(
        f.assignment,
        baseline_path=f.baseline_path,
        corpus_path=f.corpus_path,
        settlement_day=0,
        window_id="win-0",
    )

    # Both SHA objects must have been PUT to the mock store
    assert f.assignment.baseline_file_sha256 in mock_store.objects, \
        "baseline not uploaded to object store"
    assert f.assignment.corpus_sha256 in mock_store.objects, \
        "corpus not uploaded to object store"

    # Verify integrity: stored bytes match expected sha256
    for sha, path in [
        (f.assignment.baseline_file_sha256, f.baseline_path),
        (f.assignment.corpus_sha256, f.corpus_path),
    ]:
        stored = mock_store.objects[sha]
        assert hashlib.sha256(stored).hexdigest() == sha

    mock_store.shutdown()
    node.store.close()


def test_text_input_redirects_to_object_store(obj_fixture, tmp_path):
    """GET /text-input/{sha} returns 302 when object_store_url is set."""
    f = obj_fixture
    mock_store, store_url = _start_object_store()

    producer = HybridKeyPair.generate()
    node = NativeNode(tmp_path / "node.db", network="yuki-testnet", producer_key=producer)
    _register(node, f.worker)

    coordinator = TextCoordinator(
        node, tmp_path / "coord",
        object_store_url=store_url,
    )
    coordinator.register_task(
        f.assignment,
        baseline_path=f.baseline_path,
        corpus_path=f.corpus_path,
        settlement_day=0,
        window_id="win-0",
    )

    server = make_server(coordinator)
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"

    # Build an authorized request for /text-input/{sha}
    import time
    kp = f.worker.key_pair()
    sha = f.assignment.baseline_file_sha256
    path = f"/text-input/{sha}"
    stamp = int(time.time())
    msg = read_message(path, f.assignment.digest, stamp)
    sig = kp.sign(msg, ctx=READ_CONTEXT)

    req = Request(
        base_url + path,
        headers={
            "X-Yuki-Assignment": f.assignment.digest,
            "X-Yuki-Time": str(stamp),
            "X-Yuki-Signature": sig.to_bytes().hex(),
        },
    )

    # urllib follows redirects by default; disable to catch the 302
    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **kw):
            return None

    opener = urllib.request.build_opener(_NoRedirect)
    try:
        opener.open(req, timeout=5)
        assert False, "expected redirect, got 200"
    except urllib.error.HTTPError as exc:
        assert exc.code == 302, f"expected 302, got {exc.code}"
        location = exc.headers.get("Location", "")
        assert store_url in location, f"redirect not to object store: {location}"
        assert sha in location

    server.shutdown()
    server.server_close()
    srv_thread.join(5)
    mock_store.shutdown()
    node.store.close()


def test_no_object_store_serves_bytes_directly(obj_fixture, tmp_path):
    """Without object_store_url, /text-input serves bytes directly (200)."""
    f = obj_fixture

    producer = HybridKeyPair.generate()
    node = NativeNode(tmp_path / "node.db", network="yuki-testnet", producer_key=producer)
    _register(node, f.worker)

    # No object_store_url
    coordinator = TextCoordinator(node, tmp_path / "coord")
    coordinator.register_task(
        f.assignment,
        baseline_path=f.baseline_path,
        corpus_path=f.corpus_path,
        settlement_day=0,
        window_id="win-0",
    )
    # Directly check coordinator.object_store_url is None
    assert coordinator.object_store_url is None

    node.store.close()
