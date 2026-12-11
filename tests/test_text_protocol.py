from __future__ import annotations

import hashlib

import pytest

from yuki.text_protocol import (
    DispatchError, challenge_message, check_lan_token, checked_digest,
    commitment_message, mining_message, promote_message, read_message,
    result_message, validate_endpoint, would_sample)


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def test_signing_messages_are_deterministic_and_domain_separated():
    assert read_message("/text-input/1", digest("a"), 1) == read_message(
        "/text-input/1", digest("a"), 1)
    assert read_message("/text-input/1", digest("a"), 1) != mining_message(
        "/text-input/1", bytes(32), 1)
    assert challenge_message("w", 1) != promote_message(1)
    assert commitment_message(digest("a"), digest("b"), digest("c"), 1) != (
        result_message(digest("a"), 1, 10, digest("c")))


def test_endpoint_and_token_validation():
    assert validate_endpoint("http://127.0.0.1:8000/") == "http://127.0.0.1:8000"
    with pytest.raises(DispatchError):
        validate_endpoint("http://example.com")
    with pytest.raises(DispatchError):
        validate_endpoint("http://192.168.1.2:8000")
    assert validate_endpoint("http://192.168.1.2:8000", allow_lan=True)
    with pytest.raises(DispatchError):
        check_lan_token("short")
    assert check_lan_token("x" * 32) == "x" * 32


def test_digest_and_sampling_boundaries():
    assert checked_digest(digest("x")) == digest("x")
    with pytest.raises(DispatchError):
        checked_digest("A" * 64)
    assert would_sample(digest("seed"), 1.0) is True
    with pytest.raises(DispatchError):
        would_sample(digest("seed"), 0.0)
