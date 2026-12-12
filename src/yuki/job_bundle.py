"""Signed VPS job bundles for the range-fetch worker design."""
from __future__ import annotations

import hashlib
from typing import Any, Mapping

from . import canonical
from .crypto.hybrid import HybridKeyPair, HybridPublicKey, HybridSignature

DOMAIN = "yuki-job-bundle/v1"
CTX = b"YUKI/job-bundle/v1"


class BundleSignatureError(ValueError):
    pass


def _canonical_bytes(bundle: Mapping[str, Any]) -> bytes:
    if not isinstance(bundle, Mapping):
        raise BundleSignatureError("bundle must be an object")
    try:
        return canonical.canonical_json(dict(bundle))
    except canonical.CanonicalError as exc:
        raise BundleSignatureError(f"bundle is not canonical JSON: {exc}") from exc


def bundle_digest(bundle: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical.tagged(
        b"YUKI/job-bundle-id/v1", _canonical_bytes(bundle))).hexdigest()


def sign_bundle(bundle: Mapping[str, Any], key: HybridKeyPair) -> dict:
    if not isinstance(key, HybridKeyPair):
        raise BundleSignatureError("key must be a HybridKeyPair")
    signature = key.sign(_canonical_bytes(bundle), ctx=CTX)
    return {
        "domain": DOMAIN,
        "bundle": dict(bundle),
        "signer_public_key": key.public_key.to_bytes().hex(),
        "signature": signature.to_bytes().hex(),
    }


def verify_bundle(envelope: Mapping[str, Any], *,
                  expected_signer_hex: str) -> dict:
    if not isinstance(envelope, Mapping):
        raise BundleSignatureError("envelope must be an object")
    if envelope.get("domain") != DOMAIN:
        raise BundleSignatureError("wrong bundle domain")
    bundle = envelope.get("bundle")
    if not isinstance(bundle, Mapping):
        raise BundleSignatureError("bundle is missing")
    signer_hex = envelope.get("signer_public_key")
    signature_hex = envelope.get("signature")
    if not isinstance(signer_hex, str) or not isinstance(signature_hex, str):
        raise BundleSignatureError("signer/signature must be hex strings")
    if signer_hex != expected_signer_hex:
        raise BundleSignatureError("bundle signer is not the pinned VPS key")
    try:
        public_key = HybridPublicKey.from_bytes(bytes.fromhex(signer_hex))
        signature = HybridSignature.from_bytes(bytes.fromhex(signature_hex))
        canonical.verify(public_key, _canonical_bytes(bundle), signature, ctx=CTX)
    except Exception as exc:  # noqa: BLE001
        raise BundleSignatureError(f"bundle signature rejected: {exc}") from exc
    return dict(bundle)
