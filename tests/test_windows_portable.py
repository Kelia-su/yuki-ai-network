"""Portable menu and archive layout without a Windows runtime or GPU."""
from pathlib import Path
import tomllib
from unittest.mock import Mock
import zipfile

import pytest

from scripts import build_windows_portable, portable_start
from yuki import miner, miner_wallet


def answers(monkeypatch, *values):
    monkeypatch.setattr("builtins.input", Mock(side_effect=values))


@pytest.mark.parametrize("choice,module,flag", [
    ("1", miner_wallet, "--out"), ("2", miner_wallet, "--verify"),
    ("4", miner, "--config"), ("5", miner, "--config"),
])
def test_quoted_path_and_exit_code(tmp_path, monkeypatch, choice, module, flag):
    target = tmp_path / "测试 01" / "worker"
    answers(monkeypatch, choice, f'"{target}"')
    operation = Mock(return_value=7)
    monkeypatch.setattr(module, "main", operation)
    assert portable_start.main() == 7
    operation.assert_called_once_with([flag, str(target)] + (["--dry-run"] if choice == "4" else []))


@pytest.mark.parametrize("allow", [False, True])
def test_manual_launch(tmp_path, monkeypatch, allow):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    url = "http://127.0.0.1:8000"
    token = tmp_path / "token file"
    answers(monkeypatch, "6", url, "", "", "y" if allow else "", f'"{token}"', "")
    launch = Mock(return_value=0)
    monkeypatch.setattr(miner, "main", launch)
    assert portable_start.main() == 0
    config, args = miner.parse_config(launch.call_args.args[0])
    assert config.wallet == tmp_path / "YukiMiner" / "worker.yukibak"
    assert config.workdir == tmp_path / "YukiMiner" / "jobs"
    assert config.password_env is None and not args.dry_run
    assert config.allow_lan is allow
    assert config.lan_token_file == (token if allow else None)


def test_menu_exit(monkeypatch):
    answers(monkeypatch, "0")
    assert portable_start.main() == 0


def test_archive_launchers(tmp_path):
    output = tmp_path / "menu.zip"
    project = tomllib.loads((build_windows_portable.ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    build_windows_portable.build(output, {}, project, "test")
    with zipfile.ZipFile(output) as archive:
        assert archive.read("yuki-miner/runtime/portable_start.py") == Path(portable_start.__file__).read_bytes()
        for launcher in ("Start", "yuki-miner", "yuki-wallet"):
            command = archive.read(f"yuki-miner/{launcher}.cmd")
            assert b'"%~dp0runtime\\python.exe" -I -B -X utf8' in command