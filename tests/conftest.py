from __future__ import annotations

import pytest

from yuki import canonical
from yuki.accounts import AccountRegistry, registration_message
from yuki.crypto import Wallet


@pytest.fixture(scope="session")
def wallet() -> Wallet:
    """One reusable wallet: ML-DSA key generation is not free."""
    return Wallet.generate(account="test-account")


def register_into(registry: AccountRegistry, wallet: Wallet) -> bytes:
    key_pair = wallet.key_pair(1)
    message = registration_message(
        key_pair.public_key,
        network=registry.network,
        suite=registry.suite,
        activation_height=registry.height,
    )
    proof = key_pair.sign(message, ctx=canonical.MLDSA_CTX_POP)
    return registry.register(key_pair.public_key, proof)


def fake_address(seed: int) -> bytes:
    return bytes([seed % 256]) * 32
