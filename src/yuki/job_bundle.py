"""Signed VPS job bundles for the range-fetch worker design.

A bundle is a canonical JSON object signed with a hybrid key.  When the caller
supplies ``chain_id``/``network`` (or includes those fields in the bundle), the
envelope signs them too, so a descriptor built for one chain or network cannot
be replayed on another.  The ledger requires the chain binding and, when the
chain configures ``native_network``, the network binding.
"""
from __future__ import annotations

import hashlib
from typing import Any, Callable, Mapping

from . import canonical
from .crypto.hybrid import HybridKeyPair, HybridPublicKey, HybridSignature

DOMAIN = "yuki-job-bundle/v1"
CTX = b"YUKI/job-bundle/v1"
CHAIN_ID_FIELD = "chain_id"
NETWORK_FIELD = "network"
_MISSING = object()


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


def _check_chain_id(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise BundleSignatureError("bundle chain_id must be a non-negative integer")
    return value


def _check_network(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise BundleSignatureError("bundle network must be a non-empty string")
    return value


def _bind_field(bundle: dict, field: str, value: Any,
                validator: Callable[[Any], Any]) -> None:
    """Add a chain/network binding to the signed bundle, or validate it.

    A binding supplied as an argument must agree with a value already present in
    the bundle; silently overriding one of the two would sign a descriptor the
    caller did not build.
    """
    existing = bundle.get(field, _MISSING)
    if value is not None:
        checked = validator(value)
        if existing is not _MISSING and existing != checked:
            raise BundleSignatureError(
                f"bundle already carries a different {field}")
        bundle[field] = checked
    elif existing is not _MISSING:
        validator(existing)


def sign_bundle(bundle: Mapping[str, Any], key: HybridKeyPair, *,
                chain_id: int | None = None,
                network: str | None = None) -> dict:
    """Sign ``bundle``, binding ``chain_id``/``network`` when provided.

    The returned envelope's bundle is a copy of the input plus the optional
    binding fields, so :func:`bundle_digest` covers them too.  Values already in
    the bundle are kept; a contradictory argument is rejected.
    """
    if not isinstance(key, HybridKeyPair):
        raise BundleSignatureError("key must be a HybridKeyPair")
    if not isinstance(bundle, Mapping):
        raise BundleSignatureError("bundle must be an object")
    signed = dict(bundle)
    _bind_field(signed, CHAIN_ID_FIELD, chain_id, _check_chain_id)
    _bind_field(signed, NETWORK_FIELD, network, _check_network)
    signature = key.sign(_canonical_bytes(signed), ctx=CTX)
    return {
        "domain": DOMAIN,
        "bundle": signed,
        "signer_public_key": key.public_key.to_bytes().hex(),
        "signature": signature.to_bytes().hex(),
    }


def verify_bundle(envelope: Mapping[str, Any], *,
                  expected_signer_hex: str,
                  expected_chain_id: int | None = None,
                  expected_network: str | None = None) -> dict:
    """Verify the envelope signature and its optional chain/network binding.

    ``expected_chain_id``/``expected_network`` enforce the corresponding signed
    field when provided: the bundle must carry it and it must match exactly.
    """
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

    # The binding fields are inside the signed bytes, so these checks only need
    # to compare them against the relying party's expected chain/network.
    bound_chain_id = (_check_chain_id(bundle[CHAIN_ID_FIELD])
                      if CHAIN_ID_FIELD in bundle else None)
    bound_network = (_check_network(bundle[NETWORK_FIELD])
                     if NETWORK_FIELD in bundle else None)
    if expected_chain_id is not None:
        expected = _check_chain_id(expected_chain_id)
        if bound_chain_id is None:
            raise BundleSignatureError("bundle is not bound to a chain_id")
        if bound_chain_id != expected:
            raise BundleSignatureError(
                "bundle chain_id does not match the expected chain")
    if expected_network is not None:
        expected = _check_network(expected_network)
        if bound_network is None:
            raise BundleSignatureError("bundle is not bound to a network")
        if bound_network != expected:
            raise BundleSignatureError(
                "bundle network does not match the expected network")
    return dict(bundle)
