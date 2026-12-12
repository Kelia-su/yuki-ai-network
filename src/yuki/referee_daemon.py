"""Long-running referee loop for disputed replica groups."""

from __future__ import annotations

import time
from typing import Callable

from .native_node import NativeNode, NativeNodeError

Resolver = Callable[[str, int], dict | None]


class RefereeDaemon:
    """Poll disputed groups, replay slots, submit attestations, apply threshold."""

    def __init__(self, node: NativeNode, resolver: Resolver, *,
                 threshold: int = 2, max_groups: int = 20) -> None:
        if node.referee_key is None:
            raise ValueError("node has no referee key")
        if type(threshold) is not int or threshold < 1:
            raise ValueError("threshold must be positive")
        self.node = node
        self.resolver = resolver
        self.threshold = threshold
        self.max_groups = max_groups

    def run_once(self) -> dict:
        replayed = 0
        applied = 0
        errors: list[str] = []
        sync_clock = getattr(self.node, "sync_clock_to_utc", None)
        if (callable(sync_clock)
                and getattr(self.node, "genesis_utc", None) is not None):
            try:
                sync_clock()
            except NativeNodeError as exc:
                errors.append(f"clock: {exc}")
        groups = self.node.disputed_replica_groups()[:self.max_groups]
        for group in groups:
            coordinate = str(group["coordinate_digest"])
            for slot in range(int(group["slot_count"])):
                spec = self.resolver(coordinate, slot)
                if spec is None:
                    continue
                try:
                    self.node.replay_referee_slot(
                        spec["assignment"],
                        slot=slot,
                        baseline_path=spec["baseline_path"],
                        corpus_path=spec["corpus_path"],
                        result_checkpoint_path=spec["result_checkpoint_path"],
                        auditor_dir=spec["auditor_dir"],
                        rtol=spec.get("rtol", 1e-7),
                        atol=spec.get("atol", 1e-4),
                    )
                    replayed += 1
                except NativeNodeError as exc:
                    if "already attested" not in str(exc):
                        errors.append(f"{coordinate}:{slot}: {exc}")
            try:
                result = self.node.apply_referee_attestations(
                    coordinate, threshold=self.threshold)
                if result.get("referee_verified") == 1:
                    applied += 1
            except NativeNodeError as exc:
                errors.append(f"{coordinate}: apply: {exc}")
        return {"groups": len(groups), "replayed": replayed,
                "applied": applied, "errors": errors}

    def run_forever(self, interval: float = 5.0) -> None:
        while True:
            self.run_once()
            time.sleep(max(0.1, interval))


def load_resolver(target: str) -> Resolver:
    """Load ``module:function`` as a resolver."""
    module_name, separator, function_name = target.partition(":")
    if not separator or not module_name or not function_name:
        raise ValueError("resolver must be module:function")
    module = __import__(module_name, fromlist=[function_name])
    resolver = getattr(module, function_name)
    if not callable(resolver):
        raise ValueError("resolver target is not callable")
    return resolver
