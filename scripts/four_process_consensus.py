#!/usr/bin/env python3
"""Run four real OS processes of the BFT prototype and compare app state.

Supports a normal four-validator round, an offline leader with a round timeout,
and a restarted validator that catches up through State Sync.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from yuki.consensus.chain import Chain, ChainParams  # noqa: E402
from yuki.consensus.node import ConsensusNode  # noqa: E402


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


async def _wait_height(node: ConsensusNode, height: int, timeout: float = 30.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while node.chain.head.header.height < height:
        if loop.time() > deadline:
            raise TimeoutError(f"node {node.node_id} stuck at "
                               f"{node.chain.head.header.height}")
        await asyncio.sleep(0.02)


def worker(index: int, expected: int, propose_index: int | None,
           sync_mode: bool, round_timeout: float, store_dir: str,
           endpoints, ready, start, results, hold,
           expect_height: int = 1) -> None:
    async def run() -> None:
        validators = tuple(digest(f"val{i}") for i in range(4))
        params = ChainParams(chain_id=7, validators=validators)
        chain = Chain.genesis(
            params, {digest("alice"): 100}, require_signatures=False)
        node = ConsensusNode(
            chain, index, port=0, tls_required=False,
            round_timeout=round_timeout,
            store_path=str(Path(store_dir) / f"node-{index}.db"))
        try:
            await node.start()
            endpoints[str(index)] = (node.host, node.port)
            ready.put(index)
            while not start.is_set():
                await asyncio.sleep(0.01)
            while len(endpoints) < expected:
                await asyncio.sleep(0.01)
            peers = {key: value for key, value in endpoints.items()
                     if int(key) != index}
            await node.connect_peers(peers)
            await asyncio.sleep(0.3)
            sync_log = None
            if sync_mode:
                sync_log = await node.sync_from(next(iter(peers)))
            elif propose_index == index:
                await node.propose(timestamp=1)
            if expect_height > 0:
                await _wait_height(node, expect_height)
            else:
                await asyncio.sleep(max(1.0, round_timeout * 2))
            results.put({
                "index": index,
                "height": node.chain.head.header.height,
                "hash": node.chain.head.header.hash_hex(),
                "ledger": node.chain.ledger.root_hex(),
                "sync_log": sync_log,
            })
            while hold is not None and not hold.is_set():
                await asyncio.sleep(0.01)
        except Exception as exc:  # noqa: BLE001
            results.put({"index": index, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            await node.stop()

    asyncio.run(run())


def _start(context, processes, *args):
    process = context.Process(target=worker, args=args)
    process.start()
    processes.append(process)
    return process


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline-index", type=int, default=None,
                        help="validator not started for the first round")
    parser.add_argument("--sync-restart", action="store_true",
                        help="restart the offline validator and State Sync it")
    parser.add_argument("--round-timeout", type=float, default=5.0)
    args = parser.parse_args()
    if args.offline_index is not None and not 0 <= args.offline_index < 4:
        parser.error("--offline-index must be in [0, 3]")
    if args.sync_restart and args.offline_index is None:
        parser.error("--sync-restart requires --offline-index")

    context = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="yuki-four-proc-") as store_dir:
        manager = context.Manager()
        endpoints = manager.dict()
        ready = context.Queue()
        results = context.Queue()
        start = context.Event()
        hold = context.Event()
        processes = []
        offline = args.offline_index
        initial = [i for i in range(4) if i != offline]
        propose_index = 1 if 1 in initial else None
        try:
            for index in initial:
                _start(context, processes, index, len(initial), propose_index,
                       False, args.round_timeout, store_dir, endpoints, ready,
                       start, results, hold)
            for _ in initial:
                ready.get(timeout=15)
            start.set()
            rows = [results.get(timeout=40) for _ in initial]
            if args.sync_restart:
                _start(context, processes, offline, len(initial), None, True,
                       args.round_timeout, store_dir, endpoints, ready, start,
                       results, hold)
                ready.get(timeout=15)
                rows.append(results.get(timeout=40))
        finally:
            hold.set()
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
                              "ledgers": sorted(ledgers), "rows": rows}, indent=2))
            return 1
        print(json.dumps({
            "height": rows[0]["height"],
            "block_hash": next(iter(hashes)),
            "ledger_root": next(iter(ledgers)),
            "processes": len(rows),
            "offline_index": offline,
            "sync_restart": args.sync_restart,
            "finality": "3 of 4 precommits" if offline is None else "3 of 3 online",
        }, indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
