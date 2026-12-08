"""Block headers: signatures, serialisation and chain linkage."""

from __future__ import annotations

import types

import pytest

from yuki.chain import (
    GENESIS_PREVIOUS,
    BlockHeader,
    ChainError,
    build_block,
    epoch_end_height,
    epoch_for_height,
    epoch_start_height,
    sign_block,
    verify_block,
    verify_chain,
)
from yuki.crypto import HybridKeyPair


def manifest(day: int, user_total: str = "9.90000000"):
    return types.SimpleNamespace(
        day=day,
        cap=__import__("decimal").Decimal("10"),
        denominator=__import__("decimal").Decimal("3840"),
        user_total=__import__("decimal").Decimal(user_total),
        treasury=__import__("decimal").Decimal("0.1"),
        unissued=__import__("decimal").Decimal("0"),
        digest=bytes([day % 256]) * 32,
        leaf_root=bytes([(day + 1) % 256]) * 32,
    )


def chain(count: int = 3) -> tuple[list[BlockHeader], HybridKeyPair]:
    producer = HybridKeyPair.generate()
    headers: list[BlockHeader] = []
    previous = None
    for index in range(count):
        header = sign_block(build_block(previous, manifest(index), slot=index, signer=producer), producer)
        headers.append(header)
        previous = header
    return headers, producer


def test_genesis_links_to_the_empty_hash():
    headers, _ = chain(1)
    assert headers[0].index == 0
    assert headers[0].previous_hash == GENESIS_PREVIOUS


def test_signed_chain_verifies():
    headers, producer = chain(4)
    verify_chain(headers)
    for header in headers:
        verify_block(header, producer.public_key)


def test_serialisation_keeps_the_signature():
    """Regression: to_dict/from_dict must carry producer and signature."""
    headers, producer = chain(2)
    for header in headers:
        restored = BlockHeader.from_dict(header.to_dict())
        assert restored.producer == header.producer
        assert restored.signature == header.signature
        assert restored.hash == header.hash
        verify_block(restored, producer.public_key)


def test_unsigned_block_is_rejected():
    producer = HybridKeyPair.generate()
    header = build_block(None, manifest(0), slot=0, signer=producer)
    with pytest.raises(ChainError):
        verify_block(header, producer.public_key)


def test_signature_from_another_key_is_rejected():
    headers, producer = chain(1)
    impostor = HybridKeyPair.generate()
    with pytest.raises(ChainError):
        verify_block(headers[0], impostor.public_key)


def test_tampered_signature_is_rejected():
    headers, producer = chain(1)
    bad = bytes.fromhex(headers[0].signature)
    broken = bad[:-1] + bytes([bad[-1] ^ 0x01])
    tampered = type(headers[0])(**{**headers[0].__dict__, "signature": broken.hex()})
    with pytest.raises(Exception):
        verify_block(tampered, producer.public_key)


def test_edited_field_breaks_the_hash():
    headers, _ = chain(1)
    payload = headers[0].to_dict()
    payload["user_total"] = "99.00000000"
    with pytest.raises(ChainError):
        BlockHeader.from_dict(payload)


def test_broken_link_is_detected():
    headers, _ = chain(4)
    broken = [headers[0], headers[1], headers[3]]
    with pytest.raises(ChainError):
        verify_chain(broken)


def test_slot_must_increase():
    headers, producer = chain(2)
    swapped = [headers[0], type(headers[1])(**{**headers[1].__dict__, "slot": -1})]
    with pytest.raises(ChainError):
        verify_chain(swapped)


def test_epoch_boundaries_are_one_based():
    assert epoch_for_height(0) == 0
    assert epoch_for_height(1) == 0
    assert epoch_for_height(100) == 0
    assert epoch_for_height(101) == 1
    assert epoch_for_height(200) == 1
    assert epoch_start_height(0) == 1
    assert epoch_start_height(1) == 101
    assert epoch_end_height(0) == 100
    assert epoch_end_height(1) == 200
    with pytest.raises(ChainError):
        epoch_for_height(-1)
