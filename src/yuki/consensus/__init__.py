"""Native-consensus prototype for the plan-B migration.

The package contains executable local ledger/chain, 4-validator BFT, P2P and
four-node demo code. It is still a prototype: test signatures, no TLS, no
persistence and no NativeNode/reward-state integration.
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
