"""Yuki AI Network — local reference prototype.

This package implements the *testable* parts of the v0.7 whitepaper as a
single-process simulation:

* ``units``      exact eight-decimal YUKI arithmetic (floor8, never floats)
* ``canonical``  canonical byte encodings and domain separation
* ``issuance``   the 181-protocol-month issuance schedule
* ``crypto``     Ed25519 + ML-DSA-44 hybrid authorization, wallet derivation,
                 encrypted local backups
* ``accounts``   native account registry, nonces, transfers, key rotation
* ``settlement`` frozen daily manifests, pool shares, floor8 rewards, Merkle
                 commitments, idempotent execution
* ``leases``     work-unit leases with fencing tokens and deterministic replay
* ``quota``      atomic free-quota reservations with lease-based release
* ``execution``  a simulated execution layer with finality and reorg recovery

Scope limits are deliberate and documented in ``IMPLEMENTATION.md``: there is
no consensus protocol, no chain, no distributed training, no network service
and no real asset.  Test YUKI has no value.  Numbers produced here are
simulation output, not a claim of production readiness.
"""

from __future__ import annotations

__version__ = "0.2.0"
__whitepaper_version__ = "0.9"

NETWORK_NAME = "yuki-testnet"
#: Chain identifier bound into every signed envelope (4 bytes, Section 20.8).
CHAIN_ID = 0x59554B01       # "YUK" + testnet marker
#: Mainnet chain id — distinct from testnet so testnet signatures cannot replay.
#: Frozen at genesis; changing this after launch is a hard fork.
MAINNET_CHAIN_ID = 0x59554B00  # "YUK" + mainnet marker (0x00 = production)
PROTOCOL_VERSION = 1
SIGNATURE_SUITE = "ed25519+ml-dsa-44"

__all__ = [
    "__version__",
    "__whitepaper_version__",
    "NETWORK_NAME",
    "CHAIN_ID",
    "MAINNET_CHAIN_ID",
    "PROTOCOL_VERSION",
    "SIGNATURE_SUITE",
]
