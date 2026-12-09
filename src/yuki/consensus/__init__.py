"""Experimental native-consensus types for the plan-B migration.

This package is a scaffold, not a running consensus engine.  It fixes the block,
transaction, app-hash and vote interfaces before P2P/BFT code is added, so the
current single-producer testnode is not silently mixed with a half-built network.
"""
from .types import (
    Block,
    BlockHeader,
    CommitCertificate,
    ConsensusError,
    Transaction,
    Vote,
    block_tx_root,
)
from .state import AppState, StateError, app_hash

__all__ = [
    "AppState",
    "Block",
    "BlockHeader",
    "CommitCertificate",
    "ConsensusError",
    "StateError",
    "Transaction",
    "Vote",
    "app_hash",
    "block_tx_root",
]
