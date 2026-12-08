"""Canonical test vectors: every node must reproduce the reference hashes."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from yuki.canonical_vectors import SPEC_VERSION, VECTORS, check


def test_spec_version_is_positive():
    assert SPEC_VERSION >= 1


def test_vector_ids_are_unique():
    identifiers = [vector.vector_id for vector in VECTORS]
    assert len(identifiers) == len(set(identifiers))


def test_every_vector_passes_on_cpu():
    for vector in VECTORS:
        result = check(vector, "cpu")
        assert result["loss_ok"], f"{vector.vector_id}: loss {result['loss']!r}"
        assert result["hash_ok"], f"{vector.vector_id}: hash {result['hash']}"
        assert result["passed"]


def test_a_tampered_expectation_fails():
    """Sanity: the comparison is not trivially true."""
    vector = VECTORS[0]
    from dataclasses import replace

    broken = replace(vector, expected_hash="0" * 64)
    assert not check(broken, "cpu")["passed"]
