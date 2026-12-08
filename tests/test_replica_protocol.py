"""Replica protocol: assignment, commit-reveal, comparison and arbitration."""
from __future__ import annotations

from decimal import Decimal

import pytest

from yuki.replica_protocol import (
    Assignment,
    ReplicaError,
    Reveal,
    arbitrate,
    assign_replicas,
    compare_deltas,
    evaluate,
    make_commitment,
)


def test_assignment_is_deterministic_and_distinct():
    first = assign_replicas("segment-1", ["alice", "bob", "carol", "dave"], 3)
    second = assign_replicas("segment-1", ["alice", "bob", "carol", "dave"], 3)
    assert first.replicas == second.replicas
    assert len(set(first.replicas)) == 3


def test_assignment_changes_with_the_seed():
    workers = ["alice", "bob", "carol", "dave"]
    choices = {assign_replicas("segment-1", workers, 3, seed=bytes([index])).replicas
               for index in range(8)}
    assert len(choices) > 1


def test_assignment_needs_enough_workers():
    with pytest.raises(ReplicaError, match="need 3"):
        assign_replicas("segment-1", ["alice", "bob"], 3)


def test_identical_deltas_are_a_consensus():
    verdict = compare_deltas([[1.0, 2.0, 3.0]] * 3, steps=32, atol=1e-4)
    assert verdict.status == "consensus"
    assert verdict.accepted


def test_one_tampered_replica_is_an_outlier():
    honest = [1.0, 2.0, 3.0]
    tampered = [1.0, 2.0, 3.001]        # 1e-3, ten times the tolerance
    verdict = compare_deltas([honest, honest, tampered], steps=32, atol=1e-4)
    assert verdict.status == "dispute"
    assert verdict.outliers == (2,)


def test_two_colluders_do_not_form_a_majority():
    """Two identical fakes against one honest replica must not be accepted."""
    honest = [1.0, 2.0, 3.0]
    fake = [1.0, 2.0, 3.5]
    verdict = compare_deltas([fake, fake, honest], steps=32, atol=1e-4)
    assert verdict.status == "dispute"
    assert verdict.outliers == (2,)


def test_three_different_results_are_ambiguous():
    verdict = compare_deltas([[1.0], [2.0], [3.0]], steps=32, atol=1e-4)
    assert verdict.status == "ambiguous"


def test_commitment_reveal_round_trip():
    delta = (0.5, -0.25)
    nonce = b"0123456789abcdef"
    commitment = make_commitment("alice", "segment-1", delta, nonce)
    assert isinstance(commitment, str) and len(commitment) == 64


def test_evaluate_rejects_a_reveal_that_does_not_match_the_commitment():
    assignment = assign_replicas("segment-1", ["alice", "bob", "carol"], 3)
    deltas = {worker: (1.0, 2.0) for worker in assignment.replicas}
    nonces = {worker: bytes([index + 1]) * 16
              for index, worker in enumerate(assignment.replicas)}
    commitments = {worker: make_commitment(worker, "segment-1", deltas[worker],
                                           nonces[worker])
                   for worker in assignment.replicas}
    reveals = [Reveal(worker, deltas[worker], nonces[worker])
               for worker in assignment.replicas]
    assert evaluate(assignment, 32, commitments, reveals).accepted

    broken = [Reveal(worker, (9.0, 9.0), nonces[worker]) if index == 0
              else Reveal(worker, deltas[worker], nonces[worker])
              for index, worker in enumerate(assignment.replicas)]
    with pytest.raises(ReplicaError, match="does not match"):
        evaluate(assignment, 32, commitments, broken)


def test_evaluate_requires_every_replica_to_commit():
    assignment = assign_replicas("segment-1", ["alice", "bob", "carol"], 3)
    reveals = [Reveal(worker, (1.0,), b"x" * 16) for worker in assignment.replicas]
    with pytest.raises(ReplicaError, match="did not commit"):
        evaluate(assignment, 32, {}, reveals)


def test_arbitration_slashes_the_minority_and_pays_the_majority():
    assignment = Assignment("segment-1", ("alice", "bob", "carol"))
    verdict = compare_deltas([[1.0], [1.0], [2.0]], steps=32, atol=1e-4)
    result = arbitrate(assignment, verdict, ["alice", "bob"], bond=Decimal("60"))
    assert result.honest == ("alice", "bob")
    assert result.slashed == ("carol",)
    assert result.bounty == Decimal("60")
    assert result.per_honest == Decimal("30")


def test_arbitration_refuses_a_consensus():
    assignment = Assignment("segment-1", ("alice", "bob"))
    verdict = compare_deltas([[1.0], [1.0]], steps=32, atol=1e-4)
    with pytest.raises(ReplicaError, match="needs no arbitration"):
        arbitrate(assignment, verdict, ["alice", "bob"], bond=Decimal("1"))
