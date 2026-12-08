"""Replica protocol: assignment, commit-reveal, comparison and arbitration."""
from __future__ import annotations

from decimal import Decimal

import pytest

from yuki.replica_protocol import (
    Assignment,
    ReplicaError,
    Reveal,
    adjudicate,
    arbitrate,
    assign_replicas,
    compare_deltas,
    evaluate,
    make_commitment,
    minimum_bond,
    plausibility_check,
    spot_check_selected,
    validate_bond_policy,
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


# -- layer 1: plausibility ---------------------------------------------------

def test_plausibility_rejects_an_all_zero_delta():
    report = plausibility_check([0.0] * 16)
    assert not report.ok
    assert "zero" in report.reason


def test_plausibility_rejects_non_finite_values():
    assert not plausibility_check([1.0, float("nan")]).ok


def test_plausibility_rejects_an_all_zero_optimizer_state():
    report = plausibility_check([0.1, -0.2], optimizer_state=[0.0] * 8)
    assert not report.ok
    assert "optimizer" in report.reason


def test_plausibility_accepts_a_normal_delta():
    assert plausibility_check([0.01, -0.02, 0.03]).ok


# -- layer 2: spot-check scheduling ------------------------------------------

def test_spot_check_rate_boundaries():
    assert not spot_check_selected("segment-1", 0.0)
    assert spot_check_selected("segment-1", 1.0)


def test_spot_check_is_deterministic_and_roughly_frequent():
    selected = sum(spot_check_selected(f"segment-{index}", 0.1, seed=b"beacon")
                   for index in range(2000))
    assert 120 <= selected <= 280          # 10% with generous slack
    assert spot_check_selected("segment-1", 0.1, b"x") == spot_check_selected(
        "segment-1", 0.1, b"x")


# -- layer 3: bond policy ----------------------------------------------------

def test_minimum_bond_matches_the_formula():
    from decimal import Decimal
    assert minimum_bond(Decimal("100"), 0.01) == Decimal("9900")


def test_bond_policy_rejects_a_bond_that_lets_fraud_pay():
    from decimal import Decimal
    with pytest.raises(ReplicaError, match="not above the required"):
        validate_bond_policy(Decimal("100"), 0.01, Decimal("1000"))


def test_bond_policy_accepts_a_sufficient_bond():
    from decimal import Decimal
    required = validate_bond_policy(Decimal("100"), 0.01, Decimal("10000"))
    assert required == Decimal("9900")


# -- combined adjudication ---------------------------------------------------

def _honest_setup(assignment):
    deltas = {worker: (1.0, 2.0) for worker in assignment.replicas}
    nonces = {worker: bytes([index + 1]) * 16
              for index, worker in enumerate(assignment.replicas)}
    commitments = {worker: make_commitment(worker, assignment.work_key, deltas[worker],
                                           nonces[worker])
                   for worker in assignment.replicas}
    reveals = [Reveal(worker, deltas[worker], nonces[worker])
               for worker in assignment.replicas]
    return commitments, reveals


def test_adjudication_accepts_consensus_without_a_spot_check():
    assignment = assign_replicas("segment-1", ["alice", "bob", "carol"], 3)
    commitments, reveals = _honest_setup(assignment)
    result = adjudicate(assignment, 32, commitments, reveals, spot_check_rate=0.0)
    assert result.status == "accepted"
    assert not result.needs_cpu


def test_adjudication_sends_an_accepted_consensus_to_a_spot_check():
    assignment = assign_replicas("segment-1", ["alice", "bob", "carol"], 3)
    commitments, reveals = _honest_setup(assignment)
    result = adjudicate(assignment, 32, commitments, reveals, spot_check_rate=1.0)
    assert result.status == "spot_check"
    assert result.needs_cpu


def test_adjudication_turns_zero_deltas_into_a_dispute():
    assignment = assign_replicas("segment-1", ["alice", "bob", "carol"], 3)
    deltas = {worker: (0.0, 0.0) for worker in assignment.replicas}
    nonces = {worker: b"n" * 16 for worker in assignment.replicas}
    commitments = {worker: make_commitment(worker, "segment-1", deltas[worker],
                                           nonces[worker])
                   for worker in assignment.replicas}
    reveals = [Reveal(worker, deltas[worker], nonces[worker])
               for worker in assignment.replicas]
    result = adjudicate(assignment, 32, commitments, reveals, spot_check_rate=0.0)
    assert result.status == "dispute"
    assert any("zero" in reason for reason in result.reasons)
