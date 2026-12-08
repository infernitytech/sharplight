from __future__ import annotations

import logging
from pathlib import Path

import pytest

import sharplight


def test_versions(library: None) -> None:
    assert sharplight.abi_version() == sharplight.ABI_VERSION
    assert sharplight.library_version().count(".") >= 2


def test_devices_list_the_cpu(engine: sharplight.Engine) -> None:
    devices = engine.devices
    cpu = [d for d in devices if d.provider == "cpu"]
    assert cpu and cpu[0].id == "cpu:0" and cpu[0].kind == sharplight.DeviceKind.CPU and cpu[0].total_memory > 0
    assert int(cpu[0].capabilities["threads"]) > 0  # #2395
    assert engine.select_device("cpu").id == "cpu:0"


def test_unknown_device_is_an_invalid_argument(engine: sharplight.Engine) -> None:
    with pytest.raises(sharplight.InvalidArgumentError) as error:
        engine.select_device("nonsense:7")
    assert error.value.status == 1 and error.value.status_name == "invalid_argument"


def test_unknown_provider_is_refused(library: None, tmp_path: Path) -> None:
    with pytest.raises(sharplight.InvalidArgumentError):
        sharplight.Engine(tmp_path, providers=["nonsense"])


def test_missing_model_is_a_file_error(engine: sharplight.Engine, tmp_path: Path) -> None:
    with pytest.raises(sharplight.FileError, match="missing.gguf"):
        engine.load_model(tmp_path / "missing.gguf", device="cpu")


def test_restart_not_required(engine: sharplight.Engine) -> None:
    assert not engine.restart_required().restart_required


def test_closed_engine_refuses_calls(library: None, tmp_path: Path) -> None:
    engine = sharplight.Engine(tmp_path)
    engine.close()
    engine.close()
    assert engine.closed
    with pytest.raises(ValueError):
        engine.devices


def test_logs_go_to_logging(library: None, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="sharplight"):
        with sharplight.Engine(tmp_path) as engine:
            engine.select_device("cpu")
    assert any("cpu:0" in r.getMessage() for r in caplog.records if r.name == "sharplight")


def test_log_callback(library: None, tmp_path: Path) -> None:
    lines: list[tuple[sharplight.LogLevel, str, str]] = []
    with sharplight.Engine(tmp_path, log_level=sharplight.LogLevel.INFO, on_log=lambda *line: lines.append(line)) as engine:
        engine.select_device("cpu")
    assert any("cpu:0" in message for _, _, message in lines)
