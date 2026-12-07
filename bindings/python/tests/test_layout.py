"""Every ctypes struct of sharplight._native has the size and field offsets of its C type in sharplight.h.

Compiles a small C program against the header (``SHARPLIGHT_INCLUDE``, else the repository's src/Sharplight.Native/include) with the C
compiler on PATH (``CC``, else cc / clang / gcc); skipped without one. Needs no library.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from sharplight import _native

HERE = Path(__file__).resolve().parent


def _include() -> Path:
    env = os.environ.get("SHARPLIGHT_INCLUDE")
    return Path(env) if env else HERE.parents[2] / "src" / "Sharplight.Native" / "include"


def _compiler() -> str | None:
    for name in (os.environ.get("CC"), "cc", "clang", "gcc"):
        if name and shutil.which(name):
            return name
    return None


def _c_layouts(tmp_path: Path) -> dict[str, list[int]]:
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C compiler on PATH")
    include = _include()
    if not (include / "sharplight.h").exists():
        pytest.skip(f"no sharplight.h in {include}")
    lines = ["#include <stddef.h>", "#include <stdio.h>", "#include <sharplight.h>", "int main(void) {"]
    for struct in _native.STRUCTS:
        c = struct._c_name_
        values = ", ".join([f"(size_t)sizeof({c})"] + [f"(size_t)offsetof({c}, {f[0]})" for f in struct._fields_])
        formats = " ".join(["%zu"] * (len(struct._fields_) + 1))
        lines.append(f'    printf("{c} {formats}\\n", {values});')
    lines += ["    return 0;", "}"]
    source = tmp_path / "layout.c"
    source.write_text("\n".join(lines) + "\n")
    exe = tmp_path / ("layout.exe" if os.name == "nt" else "layout")
    subprocess.run([compiler, "-std=c11", f"-I{include}", str(source), "-o", str(exe)], check=True)
    output = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
    layouts: dict[str, list[int]] = {}
    for line in output.splitlines():
        name, *numbers = line.split()
        layouts[name] = [int(n) for n in numbers]
    return layouts


def test_every_struct_matches_the_header(tmp_path: Path) -> None:
    layouts = _c_layouts(tmp_path)
    mismatches = []
    for struct in _native.STRUCTS:
        expected = [ctypes.sizeof(struct)] + [getattr(struct, f[0]).offset for f in struct._fields_]
        if layouts[struct._c_name_] != expected:
            mismatches.append(f"{struct._c_name_}: C {layouts[struct._c_name_]} vs ctypes {expected}")
    assert not mismatches, "\n".join(mismatches)


def test_struct_list_is_complete() -> None:
    assert len(_native.STRUCTS) >= 30
    assert len({s._c_name_ for s in _native.STRUCTS}) == len(_native.STRUCTS)
