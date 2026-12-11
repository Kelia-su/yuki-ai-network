from __future__ import annotations

from yuki.native_node import NativeNodeError
from yuki.referee_daemon import RefereeDaemon


class FakeNode:
    def __init__(self) -> None:
        self.referee_key = object()
        self.replayed = []
        self.applied = []

    def disputed_replica_groups(self):
        return [{"coordinate_digest": "a" * 64, "slot_count": 2,
                 "created_height": 0, "assignment_id": "b" * 64}]

    def replay_referee_slot(self, assignment, *, slot, **kwargs):
        self.replayed.append((assignment, slot, kwargs))
        return {"passed": True}

    def apply_referee_attestations(self, coordinate, *, threshold):
        self.applied.append((coordinate, threshold))
        return {"referee_verified": 1}


def test_referee_daemon_replays_and_applies():
    node = FakeNode()
    spec = {"assignment": "assignment", "baseline_path": "base",
            "corpus_path": "corpus", "result_checkpoint_path": "checkpoint",
            "auditor_dir": "audit"}
    daemon = RefereeDaemon(node, lambda coordinate, slot: spec, threshold=2)
    result = daemon.run_once()
    assert result == {"groups": 1, "replayed": 2, "applied": 1, "errors": []}
    assert [slot for _, slot, _ in node.replayed] == [0, 1]
    assert node.applied == [("a" * 64, 2)]


def test_referee_daemon_skips_missing_resolver():
    node = FakeNode()
    daemon = RefereeDaemon(node, lambda coordinate, slot: None)
    result = daemon.run_once()
    assert result["replayed"] == 0


def test_referee_daemon_records_replay_errors():
    node = FakeNode()

    def fail(assignment, *, slot, **kwargs):
        raise NativeNodeError("replay failed")

    node.replay_referee_slot = fail
    daemon = RefereeDaemon(node, lambda coordinate, slot: {
        "assignment": "a", "baseline_path": "b", "corpus_path": "c",
        "result_checkpoint_path": "d", "auditor_dir": "e"})
    result = daemon.run_once()
    assert result["replayed"] == 0
    assert len(result["errors"]) == 2
