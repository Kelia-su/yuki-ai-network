from __future__ import annotations

import json

from yuki import SIGNATURE_SUITE, canonical
from yuki.accounts import registration_message
from yuki.crypto.hybrid import HybridKeyPair
from yuki.native_export import export_state, write_export
from yuki.native_node import NativeNode


def test_export_is_deterministic_and_contains_accounts(tmp_path):
    db = tmp_path / "node.db"
    node = NativeNode(db, network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    key = HybridKeyPair.generate()
    message = registration_message(
        key.public_key, network=node.network, suite=SIGNATURE_SUITE,
        activation_height=node.status()["height"])
    account = node.register(
        key.public_key, key.sign(message, ctx=canonical.MLDSA_CTX_POP))
    node.store.close()

    first = export_state(db)
    second = export_state(db)
    assert first == second
    assert first["state_digest"] == second["state_digest"]
    assert any(item.get("address") == account.hex()
               for item in first["document"]["accounts"])
    out = tmp_path / "export.json"
    written = write_export(db, out)
    assert json.loads(out.read_text(encoding="utf-8"))["state_digest"] == written["state_digest"]
