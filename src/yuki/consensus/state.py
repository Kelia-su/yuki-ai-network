"""App-state roots for the native consensus scaffold.

The full ledger state is represented by a root, not by a dict of all tables.  A
future implementation supplies a canonical state encoder; this module freezes
the composition rule so block headers cannot silently omit either the ledger or
the model timeline.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from .. import canonical

DOMAIN_APP = b"YUKI/consensus/app/v1"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class StateError(ValueError):
    pass


def _root(value: bytes | str, field: str) -> str:
    if isinstance(value, bytes):
        if len(value) != 32:
            raise StateError(f"{field} must be 32 bytes")
        return value.hex()
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise StateError(f"{field} must be 64 lowercase hex characters")
    if len(bytes.fromhex(value)) != 32:
        raise StateError(f"{field} must decode to 32 bytes")
    return value


@dataclass(frozen=True)
class AppState:
    ledger_root: str
    model_root: str
    params_hash: str

    def __post_init__(self) -> None:
        # Normalize byte roots to their canonical text form so equality and
        # serialization do not depend on the caller's input representation.
        object.__setattr__(self, "ledger_root", _root(self.ledger_root, "ledger_root"))
        object.__setattr__(self, "model_root", _root(self.model_root, "model_root"))
        object.__setattr__(self, "params_hash", _root(self.params_hash, "params_hash"))

    def payload(self) -> dict:
        return {
            "domain": "yuki-app-state/v1",
            "ledger_root": _root(self.ledger_root, "ledger_root"),
            "model_root": _root(self.model_root, "model_root"),
            "params_hash": _root(self.params_hash, "params_hash"),
        }

    def digest(self) -> bytes:
        return hashlib.sha256(canonical.tagged(
            DOMAIN_APP, canonical.canonical_json(self.payload())
        )).digest()

    def digest_hex(self) -> str:
        return self.digest().hex()


def app_hash(ledger_root: str | bytes, model_root: str | bytes,
             params_hash: str | bytes) -> bytes:
    return AppState(
        ledger_root=_root(ledger_root, "ledger_root"),
        model_root=_root(model_root, "model_root"),
        params_hash=_root(params_hash, "params_hash"),
    ).digest()
