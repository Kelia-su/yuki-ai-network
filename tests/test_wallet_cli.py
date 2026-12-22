"""End-to-end wallet CLI: create, fund, offline sign, submit, replay, history."""

from __future__ import annotations

import hashlib
import json
import secrets
from pathlib import Path

import pytest

from yuki import miner_wallet
from yuki.cli import main
from yuki.crypto import backup


@pytest.fixture
def miner_password(monkeypatch):
    password = secrets.token_urlsafe()
    monkeypatch.setenv("TEST_WALLET_PASSWORD", password)
    encrypt = backup.encrypt_backup

    def encrypt_for_test(*args, **kwargs):
        return encrypt(*args, **kwargs, params=backup.Argon2Params.test_profile())

    monkeypatch.setattr(backup, "encrypt_backup", encrypt_for_test)
    return password


@pytest.fixture
def miner_backup(tmp_path, miner_password, capsys):
    target = tmp_path / "new" / "test.yukibak"
    assert miner_wallet.main([
        "--out", str(target), "--password-env", "TEST_WALLET_PASSWORD",
        "--account", "offline-test", "--network", "yuki-devnet",
    ]) == 0
    created = capsys.readouterr()
    assert miner_password not in created.out + created.err
    return target, miner_password, created.out


def test_miner_wallet_verify_recovers_address(miner_backup, monkeypatch, capsys):
    from yuki.crypto.address import format_address
    from yuki.crypto.wallet import Wallet

    target, password, created = miner_backup
    original = target.read_bytes()
    restored = Wallet(backup.decrypt_backup(original, password), account="offline-test",
                      network="yuki-devnet")
    prompts = iter([password])
    monkeypatch.setattr("getpass.getpass", lambda prompt: next(prompts))
    assert miner_wallet.main(["--verify", str(target)]) == 0
    verified = capsys.readouterr()
    assert not verified.err
    assert "Backup verified:" in verified.out
    assert "Wallet created:" not in verified.out
    assert password not in verified.out
    for output in (created, verified.out):
        assert "Account label:  offline-test" in output
        assert "Network:        yuki-devnet" in output
        assert f"Address:        {format_address(restored.address())}" in output
    assert target.read_bytes() == original


@pytest.mark.parametrize("damage", [False, True], ids=["wrong-password", "damaged"])
def test_miner_wallet_verify_failure(miner_backup, monkeypatch, capsys, damage):
    target, password, _ = miner_backup
    if damage:
        target.write_bytes(target.read_bytes()[:-1])
    else:
        password = secrets.token_urlsafe()
        monkeypatch.setenv("TEST_WALLET_PASSWORD", password)
    before = target.read_bytes()
    result = miner_wallet.main(["--verify", str(target), "--password-env", "TEST_WALLET_PASSWORD"])
    assert result == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert "cannot verify" in captured.err
    assert password not in captured.err
    assert target.read_bytes() == before


def test_miner_wallet_preserves_concurrent_output(tmp_path, miner_password, monkeypatch, capsys):
    target = tmp_path / "concurrent.yukibak"
    encrypt = backup.encrypt_backup

    def occupy_path(*args, **kwargs):
        target.write_bytes(b"existing file")
        return encrypt(*args, **kwargs)

    monkeypatch.setattr(backup, "encrypt_backup", occupy_path)
    result = miner_wallet.main(["--out", str(target), "--password-env", "TEST_WALLET_PASSWORD"])
    captured = capsys.readouterr()
    assert result == 1
    assert "already exists" in captured.err
    assert not captured.out
    assert target.read_bytes() == b"existing file"


def test_miner_wallet_sync_failure(tmp_path, miner_password, monkeypatch, capsys):
    target = tmp_path / "unsynced.yukibak"

    def fail_sync(fd):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(miner_wallet.os, "fsync", fail_sync)
    result = miner_wallet.main(["--out", str(target), "--password-env", "TEST_WALLET_PASSWORD"])
    captured = capsys.readouterr()
    assert result == 1
    assert not captured.out
    assert "incomplete" in captured.err
    assert miner_password not in captured.err


def test_miner_wallet_verify_rejects_creation_options(tmp_path):
    target = tmp_path / "unused.yukibak"
    for option in (["--out", str(target)], ["--account", "miner"], ["--network", "yuki-testnet"]):
        with pytest.raises(SystemExit) as error:
            miner_wallet.main(["--verify", str(target), *option])
        assert error.value.code == 2
    assert not target.exists()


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
