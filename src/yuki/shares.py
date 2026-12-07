"""Signed share submissions, so payouts rest on verified work, not local files.

The demo used to read ``tokens`` straight out of a result file and put zeros in
``evidence_digest``.  Anyone able to edit that file could change the payout, and
the block signature said nothing about it.  This module closes that gap:

* a share is signed by the miner's hybrid key over a canonical payload that
  includes the account, unit id, token count and the digest of the artefact;
* the pool verifies the signature against the *registered* key before the share
  counts, so editing the file invalidates the share instead of inflating it;
* the artefact digest must be a real 32-byte hash of the uploaded result, never
  zeros, and the pool recomputes it when the artefact is available;
* one share per (account, unit): replaying or duplicating is rejected.

This is not proof that the training happened - that needs independent
re-execution - but it does mean the payout cannot be changed by editing a file
after the fact.
"""

from __future__ import annotations

import json

import hashlib
from dataclasses import dataclass
from pathlib import Path

from . import canonical, units
from .crypto.hybrid import HybridKeyPair, HybridPublicKey, HybridSignature, verify as hybrid_verify

#: Version 1 is the original account/unit/token/artefact envelope.  It does not
#: bind a task or a fixed task-spec digest, so the pool rejects it for settlement.
#: Version 2 adds those fields and uses its own signing context; a v1 signature is
#: never reinterpreted as v2.
SIGN_CTX = b"YUKI/v0.7/share"
SIGN_CTX_V2 = b"YUKI/v0.8/share"
SHARE_VERSION = 2


class ShareError(ValueError):
    pass


class DuplicateShare(ShareError):
    pass


def artefact_digest(path: str | Path) -> bytes:
    """Hash of a submitted result file, used as the share's evidence digest."""
    return hashlib.sha256(Path(path).read_bytes()).digest()


@dataclass(frozen=True)
class Share:
    account: bytes
    work_unit_id: str
    tokens: int
    evidence_digest: bytes
    device: str = ""
    #: Version 2 binding.  Both fields must be present together; leaving both
    #: empty produces the legacy v1 envelope, which is transport-only.
    task_id: str = ""
    spec_digest: str = ""

    def __post_init__(self) -> None:
        canonical.fixed(self.account, 32, field="account")
        canonical.fixed(self.evidence_digest, 32, field="evidence_digest")
        if not self.work_unit_id:
            raise ShareError("work_unit_id must not be empty")
        if self.tokens <= 0:
            raise ShareError("tokens must be positive")
        if self.evidence_digest == b"\x00" * 32:
            raise ShareError("evidence digest must be a real hash, not zeros")
        if bool(self.task_id) != bool(self.spec_digest):
            raise ShareError("task_id and spec_digest must be set together")
        if self.spec_digest and (
            len(self.spec_digest) != 64
            or any(char not in "0123456789abcdef" for char in self.spec_digest)
        ):
            raise ShareError("spec_digest must be a 64-character lowercase sha256 hex digest")

    @property
    def version(self) -> int:
        return SHARE_VERSION if self.task_id else 1

    def signing_context(self) -> bytes:
        return SIGN_CTX_V2 if self.version == SHARE_VERSION else SIGN_CTX

    def payload(self) -> dict:
        if self.version == 1:
            return {
                "domain": "yuki-share/v1",
                "account": self.account.hex(),
                "work_unit_id": self.work_unit_id,
                "tokens": int(self.tokens),
                "evidence_digest": self.evidence_digest.hex(),
                "device": self.device,
            }
        return {
            "domain": "yuki-share/v2",
            "version": SHARE_VERSION,
            "account": self.account.hex(),
            "work_unit_id": self.work_unit_id,
            "tokens": int(self.tokens),
            "evidence_digest": self.evidence_digest.hex(),
            "device": self.device,
            "task_id": self.task_id,
            "spec_digest": self.spec_digest,
        }

    def signing_message(self) -> bytes:
        return canonical.tagged(self.signing_context(), canonical.canonical_json(self.payload()))

    def sign(self, key_pair: HybridKeyPair) -> "SignedShare":
        return SignedShare(
            share=self,
            signature=key_pair.sign(self.signing_message(), ctx=self.signing_context()),
        )

    @property
    def weight(self):
        return units.as_decimal(self.tokens)


@dataclass(frozen=True)
class SignedShare:
    share: Share
    signature: HybridSignature

    def to_bytes(self) -> bytes:
        """Stable encoding, so the digest of a stored share is reproducible.

        A challenge replay needs the signature that settled a work; nothing else in
        the system can reconstruct it, so it is stored and referenced by this digest.
        """
        return canonical.canonical_json({
            "share": self.share.payload(),
            "signature": self.signature.to_bytes().hex(),
        })

    @classmethod
    def from_bytes(cls, data: bytes) -> "SignedShare":
        obj = json.loads(data.decode("utf-8"))
        payload = obj["share"]
        share = Share(
            account=bytes.fromhex(payload["account"]),
            work_unit_id=str(payload["work_unit_id"]),
            tokens=int(payload["tokens"]),
            evidence_digest=bytes.fromhex(payload["evidence_digest"]),
            device=str(payload.get("device", "")),
            task_id=str(payload.get("task_id", "")),
            spec_digest=str(payload.get("spec_digest", "")),
        )
        return cls(share, HybridSignature.from_bytes(bytes.fromhex(obj["signature"])))

    def verify(self, public_key: HybridPublicKey) -> None:
        hybrid_verify(
            public_key,
            self.share.signing_message(),
            self.signature,
            ctx=self.share.signing_context(),
        )


class ShareLedger:
    """Accepts verified shares exactly once per (account, unit)."""

    def __init__(self) -> None:
        self._accepted: dict[tuple[bytes, str], Share] = {}

    def submit(self, signed: SignedShare, public_key: HybridPublicKey, *, artefact: bytes | None = None) -> Share:
        try:
            signed.verify(public_key)
        except Exception as exc:  # noqa: BLE001 - normalise hybrid errors
            raise ShareError(f"share signature rejected: {exc}") from exc
        share = signed.share
        if artefact is not None and hashlib.sha256(artefact).digest() != share.evidence_digest:
            raise ShareError("evidence digest does not match the submitted artefact")
        key = (share.account, share.work_unit_id)
        if key in self._accepted:
            raise DuplicateShare(f"share {share.work_unit_id} already accepted for this account")
        self._accepted[key] = share
        return share

    def shares(self) -> tuple[Share, ...]:
        return tuple(self._accepted.values())

    def totals(self) -> dict[bytes, int]:
        totals: dict[bytes, int] = {}
        for share in self._accepted.values():
            totals[share.account] = totals.get(share.account, 0) + share.tokens
        return totals
