from __future__ import annotations

import importlib.util
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "build_wheel.py"
spec = importlib.util.spec_from_file_location("build_wheel", TOOL)
assert spec and spec.loader
build_wheel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_wheel)


@pytest.mark.parametrize(
    ("nuget", "expected"),
    [("0.6.0-alpha.639", "0.6.0a639"), ("0.6.1324-alpha", "0.6.1324a0"), ("0.6.2", "0.6.2"), ("1.0.0-rc.2+abc", "1.0.0rc2")],
)
def test_pep440(nuget: str, expected: str) -> None:
    assert build_wheel.pep440(nuget) == expected


def fake_package(root: Path, rid: str) -> Path:
    folder = root / f"sharplight-c-0.6.0-alpha.7-{rid}"
    (folder / "lib").mkdir(parents=True)
    (folder / "licenses").mkdir()
    (folder / "lib" / "libSharplight.Native.so").write_bytes(b"\x7fELF")
    (folder / "lib" / "libslang-compiler.so").write_bytes(b"\x7fELF")
    (folder / "LICENSE").write_text("MIT")
    (folder / "THIRD-PARTY-NOTICES.md").write_text("notices")
    (folder / "licenses" / "Apache-2.0-WITH-LLVM-exception.txt").write_text("apache")
    (folder / "VERSION").write_text(f"0.6.0-alpha.7 {rid}\n")
    return folder


def test_wheel_layout(tmp_path: Path) -> None:
    wheel = build_wheel.build(fake_package(tmp_path, "linux-x64"), tmp_path / "dist", None)
    assert wheel.name == "sharplight-0.6.0a7-py3-none-manylinux_2_34_x86_64.whl"
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        assert {"sharplight/__init__.py", "sharplight/_native.py", "sharplight/py.typed", "sharplight/_lib/libSharplight.Native.so"} <= names
        assert "sharplight-0.6.0a7.dist-info/licenses/licenses/Apache-2.0-WITH-LLVM-exception.txt" in names
        assert b'__version__ = "0.6.0a7"' in archive.read("sharplight/__init__.py")
        meta = archive.read("sharplight-0.6.0a7.dist-info/METADATA").decode()
        assert "Version: 0.6.0a7" in meta and "License-Expression: MIT AND Apache-2.0 WITH LLVM-exception\n" in meta
        record = archive.read("sharplight-0.6.0a7.dist-info/RECORD").decode()
        assert all(name in record for name in names)


def test_wheel_installs(tmp_path: Path) -> None:
    wheel = build_wheel.build(fake_package(tmp_path, "linux-x64"), tmp_path / "dist", "0.6.0a7")
    target = tmp_path / "site"
    pip = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(target), "--platform", "manylinux_2_34_x86_64",
         "--only-binary=:all:", str(wheel)],
        capture_output=True,
        text=True,
    )
    if "No module named pip" in pip.stderr:
        pytest.skip("no pip")
    assert pip.returncode == 0, pip.stderr
    assert (target / "sharplight" / "_lib" / "libSharplight.Native.so").exists()


def test_unknown_runtime_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="linux-bionic-arm64"):
        build_wheel.build(fake_package(tmp_path, "linux-bionic-arm64"), tmp_path / "dist", None)
