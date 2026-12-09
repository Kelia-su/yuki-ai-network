"""App-state roots for the native consensus scaffold.

The full ledger state is intentionally represented by a root, not by a dict of
all tables.  A future implementation supplies a canonical state encoder; this
module only freezes the composition rule so block headers cannot silently omit
either the ledger or the model timeline.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from .. import canonical

DOMAIN_APP = b"YUKI/consensus/app/v1"


class StateError(ValueError):
    pass


def _root(value: bytes | str, field: str) -> str:
    if isinstance(value, bytes):
        if len(value) != 32:
            raise StateError(f"{field} must be 32 bytes")
        return value.hex()
    text = str(value)
    if len(text) != 64:
        raise StateError(f"{field} must be a 64-character hex digest")
    try:
        bytes.fromhex(text)
    except ValueError as exc:
        raise StateError(f"{field} must be valid hex") from exc
    return text.lower()


@dataclass(frozen=True)
class AppState:
    ledger_root: str
    model_root: str
    params_hash: str

    def __post_init__(self) -> None:
        _root(self.ledger_root, "ledger_root")
        _root(self.model_root, "model_root")
        _root(self.params_hash, "params_hash")

    def payload(self) -> dict:
        return {
            "domain": "yuki-app-state/v1",
            "ledger_root": _root(self.ledger_root, "ledger_root"),
            "model_root": _root(self.model_root, "model_root"),
            "params_hash": _root(self.params_hash, "params_hash"),
        }

    def digest(self) -> bytes:
        return hashlib.sha256(
            DOMAIN_APP + b"|" + canonical.canonical_json(self.payload())
        ).digest()

    def digest_hex(self) -> str:
        return self.digest().hex()


def app_hash(ledger_root: str | bytes, model_root: str | bytes,
             params_hash: str | bytes) -> bytes:
    return AppState(
        ledger_root=_root(ledger_root, "ledger_root"),
        model_root=_root(model_root, "model_root"),
        params_hash=_root(params_hash, "params_hash"),
    ).digest()
