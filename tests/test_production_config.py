import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_production_config.py"
spec = importlib.util.spec_from_file_location("check_production_config", SCRIPT)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


@pytest.fixture
def config(tmp_path):
    environ = {"YUKI_REPLICA_MTLS": "1", "YUKI_REPLICA_SPOT_CHECK_RATE": "0.001"}
    for suffix in ("CERT", "KEY", "CLIENT_CA", "CRL"):
        path = tmp_path / suffix
        path.write_text("test TLS fixture", encoding="utf-8")
        environ[f"YUKI_REPLICA_TLS_{suffix}"] = str(path)
    return environ


def test_complete_config_is_accepted(config):
    original = dict(config)
    assert checker.check_production_config(config) == []
    assert config == original


def test_insecure_mode_is_rejected(config):
    config["YUKI_ALLOW_INSECURE_REPLICA_TEST_MODE"] = "1"
    assert any("YUKI_ALLOW_INSECURE_REPLICA_TEST_MODE" in error
               for error in checker.check_production_config(config))


@pytest.mark.parametrize("value", [None, "0", "true", ""])
def test_mtls_is_required(config, value):
    config.pop("YUKI_REPLICA_MTLS")
    if value is not None:
        config["YUKI_REPLICA_MTLS"] = value
    assert any("YUKI_REPLICA_MTLS" in error
               for error in checker.check_production_config(config))


@pytest.mark.parametrize("value", [None, "", "invalid", "0", "-1", "0.000999",
                                    "nan", "inf", "1.1"])
def test_spot_check_rate_is_required_and_validated(config, value):
    config.pop("YUKI_REPLICA_SPOT_CHECK_RATE")
    if value is not None:
        config["YUKI_REPLICA_SPOT_CHECK_RATE"] = value
    assert any("YUKI_REPLICA_SPOT_CHECK_RATE" in error
               for error in checker.check_production_config(config))


@pytest.mark.parametrize("suffix", ["CERT", "KEY", "CLIENT_CA", "CRL"])
@pytest.mark.parametrize("value", [None, "", "missing-file", "directory"])
def test_tls_files_are_required(config, tmp_path, suffix, value):
    name = f"YUKI_REPLICA_TLS_{suffix}"
    config.pop(name)
    if value is not None:
        config[name] = str(tmp_path) if value == "directory" else value
    assert any(name in error for error in checker.check_production_config(config))


def test_cli_exit_codes_and_output(config):
    environ = {name: value for name, value in os.environ.items()
               if not name.startswith("YUKI_")}
    environ.update(config)
    result = subprocess.run([sys.executable, "-B", str(SCRIPT)], env=environ,
                            capture_output=True, text=True)
    assert result.returncode == 0
    assert result.stdout.strip() == "production config OK"
    environ["YUKI_ALLOW_INSECURE_REPLICA_TEST_MODE"] = "1"
    result = subprocess.run([sys.executable, "-B", str(SCRIPT)], env=environ,
                            capture_output=True, text=True)
    assert result.returncode == 1
    assert "YUKI_ALLOW_INSECURE_REPLICA_TEST_MODE" in result.stdout
