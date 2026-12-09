"""End-to-end wallet CLI: create, fund, offline sign, submit, replay, history."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from yuki.cli import main


def _create(keystore: Path, state: Path, name: str) -> str:
    assert main(["wallet", "create", "--keystore", str(keystore), "--state", str(state),
                 "--name", name, "--password", "pw", "--fast-kdf"]) == 0
    data = json.loads(state.read_text(encoding="utf-8"))
    return [item["address"] for item in data["accounts"] if item["public_key"]][-1]


def test_wallet_offline_signing_flow(tmp_path):
    state = tmp_path / "state.json"
    alice_ks = tmp_path / "alice.ks"
    bob_ks = tmp_path / "bob.ks"

    alice = _create(alice_ks, state, "alice")
    bob = _create(bob_ks, state, "bob")
    assert alice != bob

    assert main(["wallet", "fund", "--state", str(state), "--address", alice, "--amount", "100"]) == 0

    before = hashlib.sha256(state.read_bytes()).hexdigest()
    tx = tmp_path / "tx.json"
    assert main(["wallet", "sign", "--keystore", str(alice_ks), "--state", str(state),
                 "--to", bob, "--amount", "5", "--fee", "0.1", "--out", str(tx),
                 "--password", "pw"]) == 0
    # Signing must not mutate chain state.
    assert hashlib.sha256(state.read_bytes()).hexdigest() == before
    payload = json.loads(tx.read_text(encoding="utf-8"))
    assert payload["format"] == "yuki-signed-tx-v1"
    assert len(bytes.fromhex(payload["envelope"])) == 107
    assert len(bytes.fromhex(payload["signature"])) == 2484

    assert main(["wallet", "submit", "--state", str(state), "--tx", str(tx)]) == 0
    data = json.loads(state.read_text(encoding="utf-8"))
    balances = {item["address"]: item["balance"] for item in data["accounts"]}
    assert balances[alice] == "94.900000000000"
    assert balances[bob] == "5.000000000000"

    # Replaying the same signed file must be rejected by the nonce check.
    assert main(["wallet", "submit", "--state", str(state), "--tx", str(tx)]) == 1

    history = state.with_suffix(".json.history.jsonl")
    records = [json.loads(line) for line in history.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["source"] == "offline"
    assert records[0]["nonce"] == 0
    assert records[0]["txid"] == payload["txid"]
    assert main(["wallet", "history", "--state", str(state), "--verify"]) == 0
    tampered = history.read_text(encoding="utf-8").replace("\"5.000000000000\"", "\"9.000000000000\"")
    history.write_text(tampered, encoding="utf-8")
    assert main(["wallet", "history", "--state", str(state), "--verify"]) == 1


def test_wallet_rejects_unknown_recipient(tmp_path):
    state = tmp_path / "state.json"
    keystore = tmp_path / "alice.ks"
    alice = _create(keystore, state, "alice")
    assert main(["wallet", "fund", "--state", str(state), "--address", alice, "--amount", "10"]) == 0
    missing = "11" * 32
    assert main(["wallet", "send", "--keystore", str(keystore), "--state", str(state),
                 "--to", missing, "--amount", "1", "--password", "pw"]) == 1
