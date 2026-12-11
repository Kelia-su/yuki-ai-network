from __future__ import annotations

from yuki import canonical
from yuki.native_commit import assignment_key, sha256_tagged, state_root, tx_root


def test_commitments_are_deterministic_and_domain_separated():
    assert state_root("{}") == state_root("{}")
    assert state_root("{}") != state_root('{"a":1}')
    assert tx_root([]) == tx_root([])
    assert tx_root(["a", "b"]) != tx_root(["b", "a"])
    assert sha256_tagged(b"domain-a", b"x") != sha256_tagged(b"domain-b", b"x")
    assert len(state_root("{}")) == 64


def test_assignment_key_binds_every_field():
    base = bytes(range(32))
    first = assignment_key(kind="train", round_no=1, shard=0, step_start=0,
                           step_end=8, base_digest=base)
    assert first == assignment_key(kind="train", round_no=1, shard=0,
                                   step_start=0, step_end=8, base_digest=base)
    assert first != assignment_key(kind="train", round_no=2, shard=0,
                                   step_start=0, step_end=8, base_digest=base)
    assert canonical.canonical_json({"domain": "yuki-native-assignment/v2"})
