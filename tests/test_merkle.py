"""Tests for src/yuki/merkle.py"""
import sys
sys.path.insert(0, "src")

import math
import pytest
from yuki.merkle import (
    leaf_hash, node_hash, root, root_of_data, audit_path, verify_inclusion, MerkleError
)

LEAVES_DATA = [bytes([i] * 20) for i in range(20)]


def _leaf_hashes(n):
    return [leaf_hash(LEAVES_DATA[i]) for i in range(n)]


def test_root_single_leaf_equals_leaf_hash():
    lh = leaf_hash(b"hello")
    assert root([lh]) == lh


def test_root_two_leaves_equals_node_of_two_leaf_hashes():
    a = leaf_hash(LEAVES_DATA[0])
    b = leaf_hash(LEAVES_DATA[1])
    assert root([a, b]) == node_hash(a, b)


def test_root_is_32_bytes_for_various_sizes():
    for n in (1, 2, 3, 4, 8, 15, 16, 17):
        r = root(_leaf_hashes(n))
        assert isinstance(r, bytes) and len(r) == 32, f"failed for n={n}"


def test_root_of_data_matches_manual_leaf_hash_then_root():
    items = [LEAVES_DATA[i] for i in range(4)]
    assert root_of_data(items) == root([leaf_hash(item) for item in items])


def test_domain_separation_leaf_vs_node():
    data = bytes(32)
    lh = leaf_hash(data)
    nh = node_hash(data[:16] + bytes(16), bytes(16) + data[16:])
    assert lh != nh


def test_merkle_error_on_non_bytes_leaf():
    with pytest.raises(MerkleError):
        leaf_hash("not bytes")


def test_merkle_error_on_empty_root():
    with pytest.raises(MerkleError):
        root([])


def test_verify_inclusion_all_indices_in_7_leaf_tree():
    n = 7
    items = [LEAVES_DATA[i] for i in range(n)]
    hashes = [leaf_hash(item) for item in items]
    r = root(hashes)
    for i in range(n):
        path = audit_path(i, hashes)
        assert verify_inclusion(items[i], index=i, size=n, path=path, expected_root=r), \
            f"inclusion failed for index {i}"


def test_verify_inclusion_tampered_leaf_rejects():
    n = 5
    items = [LEAVES_DATA[i] for i in range(n)]
    hashes = [leaf_hash(item) for item in items]
    r = root(hashes)
    path = audit_path(2, hashes)
    tampered = bytes([0xFF] * 20)
    assert not verify_inclusion(tampered, index=2, size=n, path=path, expected_root=r)


def test_verify_inclusion_wrong_root_rejects():
    n = 4
    items = [LEAVES_DATA[i] for i in range(n)]
    hashes = [leaf_hash(item) for item in items]
    r = root(hashes)
    path = audit_path(0, hashes)
    wrong_root = bytes(32)
    assert not verify_inclusion(items[0], index=0, size=n, path=path, expected_root=wrong_root)


def test_audit_path_length_for_power_of_two():
    for exp in range(1, 5):
        n = 2 ** exp
        hashes = _leaf_hashes(n)
        for i in range(n):
            path = audit_path(i, hashes)
            # For power-of-two n, path length should be exactly log2(n)
            assert len(path) == exp, f"n={n}, i={i}: expected path length {exp}, got {len(path)}"


def test_node_hash_rejects_wrong_size_inputs():
    with pytest.raises(Exception):
        node_hash(b"short", bytes(32))
    with pytest.raises(Exception):
        node_hash(bytes(32), b"short")
