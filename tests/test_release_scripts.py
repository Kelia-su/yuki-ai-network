"""Offline tests for the release scripts' argument parsing and validation.

These tests never open a connection: they only exercise the argparse layer,
the node-binding validation and beacon construction in
``scripts/submit_spot_beacon.py`` and the CLI contract of
``scripts/build_release.py``.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from yuki import CHAIN_ID, NETWORK_NAME
from yuki.node_store import SUPPORTED_NETWORKS

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


submit_spot_beacon = _load("submit_spot_beacon")
build_release = _load("build_release")


def _required_argv() -> list[str]:
    return [
        "--url", "https://127.0.0.1:9",
        "--height", "5",
        "--seed-ed", "00" * 32,
        "--seed-ml", "11" * 32,
        "--cert", "cert.pem",
        "--key", "key.pem",
        "--ca", "ca.pem",
    ]


# --- submit_spot_beacon.py ---------------------------------------------------


def test_spot_beacon_defaults_match_node_defaults():
    parser = submit_spot_beacon.build_parser()
    args = parser.parse_args(_required_argv())
    assert NETWORK_NAME in SUPPORTED_NETWORKS
    assert args.network == NETWORK_NAME
    assert args.chain_id == CHAIN_ID
    assert submit_spot_beacon.validate_node_binding(
        args.network, args.chain_id) == []


@pytest.mark.parametrize(
    "value", [str(CHAIN_ID), f"0x{CHAIN_ID:08X}", f"0x{CHAIN_ID:08x}"])
def test_spot_beacon_chain_id_accepts_decimal_and_hex(value):
    parser = submit_spot_beacon.build_parser()
    args = parser.parse_args([*_required_argv(), "--chain-id", value])
    assert args.chain_id == CHAIN_ID


@pytest.mark.parametrize("value", ["not-a-number", "12.5", "--chain-id=-1"])
def test_spot_beacon_rejects_invalid_chain_id(value):
    parser = submit_spot_beacon.build_parser()
    argv = _required_argv()
    if value.startswith("--chain-id="):
        argv.append(value)
    else:
        argv.extend(["--chain-id", value])
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(argv)
    assert excinfo.value.code == 2


def test_spot_beacon_rejects_unknown_network(capsys):
    parser = submit_spot_beacon.build_parser()
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args([*_required_argv(), "--network", "mainnet"])
    assert excinfo.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_spot_beacon_validation_rejects_chain_id_mismatch():
    errors = submit_spot_beacon.validate_node_binding(
        NETWORK_NAME, CHAIN_ID ^ 1)
    assert len(errors) == 1
    assert "node default" in errors[0]


def test_spot_beacon_validation_rejects_unsupported_network():
    errors = submit_spot_beacon.validate_node_binding("regtest", CHAIN_ID)
    assert len(errors) == 1
    assert "network must be one of" in errors[0]


def test_spot_beacon_binds_parsed_node_identity():
    parser = submit_spot_beacon.build_parser()
    args = parser.parse_args([
        *_required_argv(),
        "--network", "yuki-devnet",
        "--chain-id", f"0x{CHAIN_ID:08x}",
    ])
    beacon = submit_spot_beacon.build_beacon(args, b"\x07" * 32)
    assert beacon.height == 5
    assert beacon.value == b"\x07" * 32
    assert beacon.chain_id == CHAIN_ID
    assert beacon.network == "yuki-devnet"
    assert beacon.body()["chain_id"] == CHAIN_ID
    assert beacon.body()["network"] == "yuki-devnet"


def test_spot_beacon_main_fails_before_network_on_bad_chain_id(capsys):
    with pytest.raises(SystemExit) as excinfo:
        submit_spot_beacon.main(
            [*_required_argv(), f"--chain-id={CHAIN_ID ^ 1}"])
    assert excinfo.value.code == 2
    assert "node default" in capsys.readouterr().err


# --- build_release.py --------------------------------------------------------


def test_build_release_defaults():
    parser = build_release.build_parser()
    args = parser.parse_args([])
    assert args.outdir == build_release.ROOT / "dist"
    assert args.epoch is None
    assert args.worktree is False
    assert args.include_untracked is False
    assert args.sha256sums is False
    assert args.check_reproducible is False
    assert args.verify is False


def test_build_release_parses_flags(tmp_path):
    parser = build_release.build_parser()
    args = parser.parse_args([
        "--outdir", str(tmp_path),
        "--epoch", "1700000000",
        "--worktree",
        "--include-untracked",
        "--sha256sums",
        "--check-reproducible",
    ])
    assert args.outdir == tmp_path
    assert args.epoch == 1700000000
    assert args.worktree is True
    assert args.include_untracked is True
    assert args.sha256sums is True
    assert args.check_reproducible is True
    assert args.verify is False


def test_build_release_rejects_non_integer_epoch():
    parser = build_release.build_parser()
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["--epoch", "yesterday"])
    assert excinfo.value.code == 2


def test_build_release_include_untracked_requires_worktree(capsys):
    assert build_release.main(["--include-untracked"]) == 1
    assert "--include-untracked requires --worktree" in capsys.readouterr().err


def test_build_release_verify_reports_missing_sums(tmp_path, capsys):
    assert build_release.main(["--verify", "--outdir", str(tmp_path)]) == 1
    assert "SHA256SUMS" in capsys.readouterr().err
