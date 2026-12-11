#!/usr/bin/env python3
"""Run four real OS processes of the BFT prototype and compare committed app state."""
from __future__ import annotations

import asyncio
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from yuki.consensus.chain import Chain, ChainParams  # noqa: E402
from yuki.consensus.node import ConsensusNode  # noqa: E402


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


async def _wait_height(node: ConsensusNode, height: int, timeout: float = 15.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while node.chain.head.header.height < height:
        if loop.time() > deadline:
            raise TimeoutError(f"node {node.node_id} stuck at "
                               f"{node.chain.head.header.height}")
        await asyncio.sleep(0.02)


def worker(index: int, store_dir: str, endpoints, ready, start, results) -> None:
    async def run() -> None:
        validators = tuple(digest(f"val{i}") for i in range(4))
        params = ChainParams(chain_id=7, validators=validators)
        chain = Chain.genesis(
            params, {digest("alice"): 100}, require_signatures=False)
        node = ConsensusNode(
            chain, index, port=0, tls_required=False,
            store_path=str(Path(store_dir) / f"node-{index}.db"))
        try:
            await node.start()
            endpoints[str(index)] = (node.host, node.port)
            ready.put(index)
            while not start.is_set():
                await asyncio.sleep(0.01)
            while len(endpoints) < 4:
                await asyncio.sleep(0.01)
            await node.connect_peers(dict(endpoints))
            await asyncio.sleep(0.3)
            if index == 1:
                await node.propose(timestamp=1)
            await _wait_height(node, 1)
            results.put({
                "index": index,
                "height": node.chain.head.header.height,
                "hash": node.chain.head.header.hash_hex(),
                "ledger": node.chain.ledger.root_hex(),
            })
        except Exception as exc:  # noqa: BLE001
            results.put({"index": index, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            await node.stop()

    asyncio.run(run())


def main() -> int:
    context = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="yuki-four-proc-") as store_dir:
        manager = context.Manager()
        endpoints = manager.dict()
        ready = context.Queue()
        results = context.Queue()
        start = context.Event()
        processes = [
            context.Process(target=worker, args=(
                i, store_dir, endpoints, ready, start, results))
            for i in range(4)
        ]
        for process in processes:
            process.start()
        try:
            for _ in range(4):
                ready.get(timeout=15)
            start.set()
            rows = [results.get(timeout=30) for _ in range(4)]
        finally:
            for process in processes:
                process.join(timeout=5)
                if process.is_alive():
                    process.terminate()
            manager.shutdown()
        errors = [row for row in rows if "error" in row]
        if errors:
            print(json.dumps(errors, indent=2))
            return 1
        hashes = {row["hash"] for row in rows}
        ledgers = {row["ledger"] for row in rows}
        if len(hashes) != 1 or len(ledgers) != 1:
            print(json.dumps({"hashes": sorted(hashes),
                              "ledgers": sorted(ledgers)}, indent=2))
            return 1
        print(json.dumps({
            "height": rows[0]["height"],
            "block_hash": next(iter(hashes)),
            "ledger_root": next(iter(ledgers)),
            "processes": 4,
            "finality": "3 of 4 precommits",
        }, indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
