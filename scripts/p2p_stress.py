#!/usr/bin/env python3
"""p2p_stress.py — Multi-process P2P network stress harness for the BFT prototype.

Scenarios
---------
normal      4 validators, full mesh, run to height 5.
loss        20% random message drop (monkey-patch send in each process);
            verify consensus still reaches height 3.
partition   Split 4 validators into 2+2 for 3 seconds, then reconnect;
            verify no fork (nodes may stall but must agree on canonical
            chain after healing).
slow        One node has 200 ms artificial delay; other 3 must still commit.

Usage
-----
    python scripts/p2p_stress.py --scenario normal
    python scripts/p2p_stress.py --scenario loss --loss-rate 0.2
    python scripts/p2p_stress.py --scenario partition
    python scripts/p2p_stress.py --scenario slow --delay-ms 200

Output is a JSON dict: {"scenario":…, "passed":bool, "heights":[…],
                        "duration_s":float, "notes":"…"}
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import multiprocessing as mp
import random
import time
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from yuki.consensus.chain import Chain, ChainParams  # noqa: E402
from yuki.consensus.node import ConsensusNode  # noqa: E402
from yuki.consensus.p2p import P2PClient  # noqa: E402


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _make_chain() -> Chain:
    validators = tuple(digest(f"val{i}") for i in range(4))
    params = ChainParams(chain_id=42, validators=validators)
    return Chain.genesis(params, {digest("alice"): 100}, require_signatures=False)


# ---------------------------------------------------------------------------
# helpers shared by all workers
# ---------------------------------------------------------------------------

async def _wait_height(node: ConsensusNode, height: int, timeout: float) -> bool:
    deadline = asyncio.get_event_loop().time() + timeout
    while node.chain.head.header.height < height:
        if asyncio.get_event_loop().time() > deadline:
            return False
        await asyncio.sleep(0.05)
    return True


async def _drive(node: ConsensusNode, target: int, timeout: float) -> bool:
    """Propose whenever the local validator is the round-0 proposer.

    The proposer for height H is validators[(H + round) % 4]; with round 0 that
    is validators[H % 4].  Every node runs this loop; only the designated
    proposer calls propose(), which broadcasts and lets peers vote.
    """
    proposed: set[int] = set()
    deadline = asyncio.get_event_loop().time() + timeout
    validators = node.chain.params.validators
    while True:
        if asyncio.get_event_loop().time() > deadline:
            return False
        next_height = node.chain.head.header.height + 1
        if next_height > target:
            return True
        if (next_height not in proposed
                and node.engine.round == 0
                and node.node_id == validators[next_height % len(validators)]):
            proposed.add(next_height)
            try:
                await node.propose(timestamp=next_height)
            except Exception:
                pass
        await asyncio.sleep(0.1)


async def _connect_all(nodes: list[ConsensusNode]) -> None:
    endpoint_map: dict[str, tuple[str, int]] = {
        n.node_id: (n.host, n.port) for n in nodes
    }
    for node in nodes:
        peers = {nid: ep for nid, ep in endpoint_map.items() if nid != node.node_id}
        await node.connect_peers(peers)
    await asyncio.sleep(0.3)


# ---------------------------------------------------------------------------
# scenario: normal
# ---------------------------------------------------------------------------

def _worker_normal(index: int, store_dir: str, endpoints, ready, start, results, hold) -> None:
    async def run() -> None:
        chain = _make_chain()
        node = ConsensusNode(
            chain, index, port=0, tls_required=False,
            round_timeout=1.0,
            store_path=str(Path(store_dir) / f"node-{index}.db"))
        await node.start()
        endpoints[str(index)] = (node.host, node.port)
        ready.put(index)
        while not start.is_set():
            await asyncio.sleep(0.01)
        while len(endpoints) < 4:
            await asyncio.sleep(0.01)
        peers = {k: v for k, v in endpoints.items() if int(k) != index}
        await node.connect_peers(peers)
        await asyncio.sleep(0.3)
        ok = await _drive(node, target=5, timeout=50.0)
        results.put({
            "index": index,
            "height": node.chain.head.header.height,
            "hash": node.chain.head.header.hash_hex(),
            "ok": ok,
        })
        while not hold.is_set():
            await asyncio.sleep(0.05)
        await node.stop()
    asyncio.run(run())


# ---------------------------------------------------------------------------
# scenario: loss  (monkey-patch P2PClient.request to randomly drop)
# ---------------------------------------------------------------------------

def _worker_loss(index: int, loss_rate: float, store_dir: str, endpoints, ready, start, results, hold) -> None:
    async def run() -> None:
        import yuki.consensus.p2p as p2p_mod
        _orig_request = P2PClient.request

        async def _lossy_request(self, message):  # noqa: ANN001
            if random.random() < loss_rate:
                raise p2p_mod.P2PError("simulated packet loss")
            return await _orig_request(self, message)

        P2PClient.request = _lossy_request  # type: ignore[method-assign]

        chain = _make_chain()
        node = ConsensusNode(
            chain, index, port=0, tls_required=False,
            round_timeout=4.0,
            store_path=str(Path(store_dir) / f"node-{index}.db"))
        await node.start()
        endpoints[str(index)] = (node.host, node.port)
        ready.put(index)
        while not start.is_set():
            await asyncio.sleep(0.01)
        while len(endpoints) < 4:
            await asyncio.sleep(0.01)
        peers = {k: v for k, v in endpoints.items() if int(k) != index}
        await node.connect_peers(peers)
        await asyncio.sleep(0.3)
        ok = await _drive(node, target=3, timeout=55.0)
        results.put({
            "index": index,
            "height": node.chain.head.header.height,
            "hash": node.chain.head.header.hash_hex(),
            "ok": ok,
        })
        while not hold.is_set():
            await asyncio.sleep(0.05)
        await node.stop()
    asyncio.run(run())


# ---------------------------------------------------------------------------
# scenario: partition
# ---------------------------------------------------------------------------

def _worker_partition(index: int, partition_seconds: float, store_dir: str,
                      endpoints, ready, start, results, hold) -> None:
    async def run() -> None:
        chain = _make_chain()
        node = ConsensusNode(
            chain, index, port=0, tls_required=False,
            round_timeout=1.5,
            store_path=str(Path(store_dir) / f"node-{index}.db"))
        await node.start()
        endpoints[str(index)] = (node.host, node.port)
        ready.put(index)
        while not start.is_set():
            await asyncio.sleep(0.01)
        while len(endpoints) < 4:
            await asyncio.sleep(0.01)

        # Partition: nodes 0,1 talk only to each other; nodes 2,3 same.
        partition = {0: {1}, 1: {0}, 2: {3}, 3: {2}}
        allowed = {str(j) for j in partition[index]}
        peers_full = {k: v for k, v in endpoints.items() if int(k) != index}
        peers_partitioned = {k: v for k, v in peers_full.items() if k in allowed}
        await node.connect_peers(peers_partitioned)
        await asyncio.sleep(0.3)

        # Drive consensus within partition while partition lasts
        drive_task = asyncio.create_task(_drive(node, target=5, timeout=partition_seconds + 15.0))

        # Let partition run then heal
        await asyncio.sleep(partition_seconds)

        # Reconnect to all peers
        for k, (h, p) in peers_full.items():
            if k not in node._clients:
                from yuki.consensus.p2p import P2PClient
                client = P2PClient(h, p, node_id=node.node_id)
                node._clients[k] = client
                try:
                    await client.request({"type": "HELLO",
                                          "height": node.chain.head.header.height})
                except Exception:
                    pass

        await drive_task  # finish driving after heal
        results.put({
            "index": index,
            "height": node.chain.head.header.height,
            "hash": node.chain.head.header.hash_hex() if node.chain.head.header.height > 0 else "",
        })
        while not hold.is_set():
            await asyncio.sleep(0.05)
        await node.stop()
    asyncio.run(run())


# ---------------------------------------------------------------------------
# scenario: slow  (200ms delay on one node's outgoing requests)
# ---------------------------------------------------------------------------

def _worker_slow(index: int, is_slow: bool, delay_ms: float,
                 store_dir: str, endpoints, ready, start, results, hold) -> None:
    async def run() -> None:
        if is_slow:
            _orig_request = P2PClient.request

            async def _slow_request(self, message):  # noqa: ANN001
                await asyncio.sleep(delay_ms / 1000.0)
                return await _orig_request(self, message)

            P2PClient.request = _slow_request  # type: ignore[method-assign]

        chain = _make_chain()
        node = ConsensusNode(
            chain, index, port=0, tls_required=False,
            round_timeout=4.0,
            store_path=str(Path(store_dir) / f"node-{index}.db"))
        await node.start()
        endpoints[str(index)] = (node.host, node.port)
        ready.put(index)
        while not start.is_set():
            await asyncio.sleep(0.01)
        while len(endpoints) < 4:
            await asyncio.sleep(0.01)
        peers = {k: v for k, v in endpoints.items() if int(k) != index}
        await node.connect_peers(peers)
        await asyncio.sleep(0.3)
        ok = await _drive(node, target=3, timeout=55.0)
        results.put({
            "index": index,
            "height": node.chain.head.header.height,
            "hash": node.chain.head.header.hash_hex(),
            "ok": ok,
            "slow": is_slow,
        })
        while not hold.is_set():
            await asyncio.sleep(0.05)
        await node.stop()
    asyncio.run(run())


# ---------------------------------------------------------------------------
# runners
# ---------------------------------------------------------------------------

def _run_scenario(context, store_dir: str, manager, scenario: str,
                  loss_rate: float, delay_ms: float,
                  partition_seconds: float) -> dict:
    endpoints = manager.dict()
    ready = context.Queue()
    results = context.Queue()
    start = context.Event()
    hold = context.Event()
    processes: list[mp.Process] = []
    t0 = time.monotonic()

    def launch(*args) -> None:
        p = context.Process(target=args[0], args=args[1:])
        p.start()
        processes.append(p)

    try:
        if scenario == "normal":
            for i in range(4):
                launch(_worker_normal, i, store_dir, endpoints, ready, start, results, hold)
            for _ in range(4):
                ready.get(timeout=20)
            start.set()
            rows = [results.get(timeout=60) for _ in range(4)]

        elif scenario == "loss":
            for i in range(4):
                launch(_worker_loss, i, loss_rate, store_dir, endpoints, ready, start, results, hold)
            for _ in range(4):
                ready.get(timeout=20)
            start.set()
            rows = [results.get(timeout=70) for _ in range(4)]

        elif scenario == "partition":
            for i in range(4):
                launch(_worker_partition, i, partition_seconds, store_dir, endpoints, ready, start, results, hold)
            for _ in range(4):
                ready.get(timeout=20)
            start.set()
            rows = [results.get(timeout=70) for _ in range(4)]

        elif scenario == "slow":
            for i in range(4):
                is_slow = (i == 3)  # last node is artificially slow
                launch(_worker_slow, i, is_slow, delay_ms, store_dir, endpoints, ready, start, results, hold)
            for _ in range(4):
                ready.get(timeout=20)
            start.set()
            rows = [results.get(timeout=70) for _ in range(4)]

        else:
            raise ValueError(f"unknown scenario: {scenario!r}")

    finally:
        hold.set()
        for p in processes:
            p.join(timeout=8)
            if p.is_alive():
                p.terminate()

    duration = time.monotonic() - t0
    return _evaluate(scenario, rows, duration)


def _evaluate(scenario: str, rows: list[dict], duration: float) -> dict:
    errors = [r for r in rows if "error" in r]
    if errors:
        return {
            "scenario": scenario,
            "passed": False,
            "heights": [],
            "duration_s": round(duration, 2),
            "notes": f"worker errors: {errors}",
        }

    heights = [r["height"] for r in rows]
    hashes_at = {}  # height -> set of hashes
    for r in rows:
        h = r["height"]
        bh = r.get("hash", "")
        if h > 0:
            hashes_at.setdefault(h, set()).add(bh)

    fork = any(len(v) > 1 for v in hashes_at.values())

    if scenario == "normal":
        passed = all(h >= 5 for h in heights) and not fork
        notes = "" if passed else f"expected all heights>=5, got {heights}; fork={fork}"
    elif scenario == "loss":
        passed = all(h >= 3 for h in heights) and not fork
        notes = "" if passed else f"expected all heights>=3 under loss, got {heights}; fork={fork}"
    elif scenario == "partition":
        # After healing, nodes may be at different heights but must not fork
        passed = not fork
        notes = f"heights={heights}; fork={fork}"
        if not passed:
            notes = f"FORK DETECTED at heights {heights}: {hashes_at}"
    elif scenario == "slow":
        # Non-slow nodes must commit at least to height 3
        fast_heights = [r["height"] for r in rows if not r.get("slow")]
        passed = all(h >= 3 for h in fast_heights) and not fork
        notes = "" if passed else f"fast node heights={fast_heights}; fork={fork}"
    else:
        passed = not fork
        notes = f"heights={heights}"

    return {
        "scenario": scenario,
        "passed": passed,
        "heights": heights,
        "duration_s": round(duration, 2),
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Yuki P2P stress test harness")
    parser.add_argument("--scenario",
                        choices=["normal", "loss", "partition", "slow"],
                        default="normal")
    parser.add_argument("--loss-rate", type=float, default=0.2,
                        help="fraction of messages to drop (loss scenario)")
    parser.add_argument("--delay-ms", type=float, default=200.0,
                        help="artificial delay in ms for the slow node")
    parser.add_argument("--partition-seconds", type=float, default=3.0,
                        help="seconds to maintain partition before healing")
    args = parser.parse_args()

    context = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="yuki-p2p-stress-") as store_dir:
        manager = context.Manager()
        try:
            result = _run_scenario(
                context, store_dir, manager,
                scenario=args.scenario,
                loss_rate=args.loss_rate,
                delay_ms=args.delay_ms,
                partition_seconds=args.partition_seconds,
            )
        finally:
            manager.shutdown()

    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
