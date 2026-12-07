"""Measure how many audits per minute the coordinator sustains with N miners.

The dual-machine driver submits one round, waits for its receipt, then starts the
next, so it cannot show what the audit concurrency gate is worth. This benchmark
starts a loopback coordinator, registers one independent assignment per miner, and
lets real workers submit at the same time through ``worker_once`` - the same code
path a miner uses.

    python scripts/concurrent_bench.py --miners 4 --steps 512 --parallel 1
    python scripts/concurrent_bench.py --miners 4 --steps 512 --parallel 4

Each run prints wall time, completed submissions and audits per minute, and the
per-submission median. Compare two runs with the same --miners and --steps.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import tempfile
import threading
import traceback
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yuki import canonical, text_dispatch, text_lm, text_work  # noqa: E402
from yuki.crypto.hybrid import HybridKeyPair  # noqa: E402
from yuki.native_node import NativeNode  # noqa: E402
from yuki import SIGNATURE_SUITE  # noqa: E402
from yuki.accounts import registration_message  # noqa: E402
from yuki.text_dispatch import TextCoordinator, make_server  # noqa: E402
from yuki.crypto.wallet import Wallet  # noqa: E402

CORPUS_TEXT = ("Alice followed the rabbit into a long tunnel under the hill. " * 200)


def register(node: NativeNode, wallet: Wallet) -> None:
    key = wallet.key_pair()
    message = registration_message(key.public_key, network=node.network, suite=SIGNATURE_SUITE,
                                   activation_height=node.status()["height"])
    if not node.register(key.public_key, key.sign(message, ctx=canonical.MLDSA_CTX_POP)) == wallet.address():
        raise SystemExit("registration returned an unexpected address")


def build(root: Path, miners: int, steps: int, parallel: int):
    os.environ["YUKI_AUDIT_PARALLEL"] = str(parallel)
    corpus = root / "corpus.txt"
    corpus.write_text(CORPUS_TEXT, encoding="utf-8")
    data = text_lm.load_corpus(corpus)

    treasury = Wallet.generate(account="bench-treasury", network="yuki-testnet")
    node = NativeNode(root / "node.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate(),
                      treasury_account=treasury.address())
    register(node, treasury)
    coordinator = TextCoordinator(node, root / "coordinator")

    jobs = []
    for index in range(miners):
        # Each miner gets its own baseline: one baseline cannot feed overlapping
        # ranges, and a shared one would make the ranges overlap by definition.
        cfg = text_lm.TrainingConfig(context=64, n_layer=2, n_head=4, d_model=64,
                                     d_ff=256, batch=8, eval_batch=8,
                                     seed=11 + index, precision="float64")
        baseline = root / f"baseline-{index}.pt"
        text_lm.train(data, cfg, steps=1, checkpoint_path=baseline, device="cpu")
        wallet = Wallet.generate(account=f"bench-miner-{index}", network="yuki-testnet")
        register(node, wallet)
        assignment = text_work.TextWorkAssignment(
            task_id=f"bench-{index}", account=wallet.address(), config=cfg,
            corpus_sha256=data.sha256, baseline_file_sha256=text_lm.checkpoint_sha256(baseline),
            baseline_weights_digest=text_lm.load_checkpoint(baseline).payload["weights_digest"],
            start_step=1, end_step=1 + steps,
        )
        coordinator.register_task(assignment, baseline_path=baseline, corpus_path=corpus,
                                  settlement_day=0, window_id="window-0")
        jobs.append((wallet, assignment))
    server = make_server(coordinator)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    return node, coordinator, server, thread, url, jobs, None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--miners", type=int, default=4)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--slots", type=int, default=0, help="0 keeps the coordinator default")
    args = parser.parse_args()
    if args.slots:
        os.environ["YUKI_RESULT_SLOTS"] = str(args.slots)

    base = Path(os.environ.get("YUKI_BENCH_TMP", tempfile.gettempdir()))
    base.mkdir(parents=True, exist_ok=True)
    root = base / f"bench-{time.strftime('%Y%m%d-%H%M%S')}"
    root.mkdir(parents=True, exist_ok=False)
    if True:
        started = time.time()
        node, coordinator, server, thread, url, jobs, _ = build(root, args.miners, args.steps, args.parallel)
        try:
            results = []
            errors = []
            lock = threading.Lock()

            def mine(wallet, assignment):
                began = time.perf_counter()
                try:
                    text_dispatch.worker_once(url, assignment.digest, wallet,
                                              output_dir=root / f"worker-{wallet.account}")
                    with lock:
                        results.append(time.perf_counter() - began)
                except Exception as exc:  # noqa: BLE001 - report, do not abort the run
                    with lock:
                        errors.append(traceback.format_exc())

            threads = [threading.Thread(target=mine, args=job) for job in jobs]
            wall_start = time.perf_counter()
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            wall = time.perf_counter() - wall_start
            print(f"miners={args.miners} steps={args.steps} parallel={args.parallel} "
                  f"slots={coordinator.result_slot_count}")
            print(f"completed {len(results)}/{len(jobs)}  failed {len(errors)}  wall {wall:.1f}s")
            if results:
                print(f"per submission: median {statistics.median(results):.1f}s  "
                      f"min {min(results):.1f}s  max {max(results):.1f}s")
                print(f"throughput: {len(results) / wall * 60:.1f} submissions/minute")
            for error in errors[:3]:
                print(error)
            return 0 if not errors else 2
        finally:
            server.shutdown()
            server.server_close()
            thread.join(10)
            node.store.close()
            print(f"total {time.time() - started:.1f}s")


if __name__ == "__main__":
    raise SystemExit(main())
