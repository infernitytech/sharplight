#!/usr/bin/env python3
"""Builds the platform wheel of the sharplight Python package from a C API package (packaging/c-api/package.sh output).

    python3 bindings/python/tools/build_wheel.py <sharplight-c-VERSION-RID folder or .tar.gz / .zip> [--out DIR] [--version PEP440]

The wheel holds the pure-Python package (bindings/python/sharplight) plus the package's lib/ folder as sharplight/_lib (the library, Slang,
NVRTC and the CUDA headers where the runtime has them), and its LICENSE, THIRD-PARTY-NOTICES.md and licenses/ as license files. The version
is the C API package's (its VERSION file, NuGet form 0.6.0-alpha.639) in PEP 440 form (0.6.0a639); the platform tag follows the runtime:

    linux-x64    manylinux_2_34_x86_64     (glibc 2.34 and GLIBCXX_3.4.29: Slang's floor, docs/c-api.md "Distribution")
    linux-arm64  manylinux_2_34_aarch64
    osx-arm64    macosx_14_0_arm64         (macOS 14, as the Studio app)
    win-x64      win_amd64
    win-arm64    win_arm64

Android runtimes (linux-bionic-*) are not packaged as wheels. Only the standard library is used: no build backend, deterministic output
(sorted entries, fixed timestamps).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import re
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent / "sharplight"
README = HERE.parent / "README.md"

PLATFORMS = {
    "linux-x64": "manylinux_2_34_x86_64",
    "linux-arm64": "manylinux_2_34_aarch64",
    "osx-arm64": "macosx_14_0_arm64",
    "win-x64": "win_amd64",
    "win-arm64": "win_arm64",
}

PRERELEASES = {"alpha": "a", "beta": "b", "rc": "rc", "preview": "rc"}

TIMESTAMP = (2026, 1, 1, 0, 0, 0)


def pep440(version: str) -> str:
    """NuGet / SemVer 2 version of Nerdbank.GitVersioning (0.6.0-alpha.639, 0.6.1324-alpha, 0.6.2) as PEP 440 (0.6.0a639, 0.6.1324a0)."""
    version = version.split("+", 1)[0]
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:-([A-Za-z]+)(?:[.\-]?(\d+))?)?", version)
    if not match:
        raise ValueError(f"cannot convert version {version!r} to PEP 440")
    major, minor, patch, label, number = match.groups()
    base = f"{int(major)}.{int(minor)}.{int(patch)}"
    if label is None:
        return base
    if label.lower() not in PRERELEASES:
        raise ValueError(f"unknown prerelease label {label!r} in {version!r}")
    return f"{base}{PRERELEASES[label.lower()]}{int(number or 0)}"


def source_folder(source: Path, scratch: Path) -> Path:
    if source.is_dir():
        return source
    if source.suffix == ".zip":
        with zipfile.ZipFile(source) as archive:
            archive.extractall(scratch)
    else:
        with tarfile.open(source) as archive:
            archive.extractall(scratch, filter="data")
    folders = [p for p in scratch.iterdir() if p.is_dir()]
    if len(folders) != 1:
        raise ValueError(f"{source}: expected one folder in the archive, found {[p.name for p in folders]}")
    return folders[0]


def metadata(version: str, license_files: list[str]) -> str:
    lines = [
        "Metadata-Version: 2.4",
        "Name: sharplight",
        f"Version: {version}",
        "Summary: Sharplight inference engine for Python: LLMs, speech, embeddings, vision, image / video / 3D generation, audio and more,"
        " on CUDA, Vulkan, Metal and the CPU",
        "Home-page: https://github.com/infernitytech/sharplight",
        "Project-URL: Source, https://github.com/infernitytech/sharplight/tree/main/bindings/python",
        "Project-URL: Documentation, https://github.com/infernitytech/sharplight/blob/main/docs/python.md",
    ]
    expression = "MIT AND Apache-2.0 WITH LLVM-exception"
    if any(name.endswith("LICENSE-NVIDIA-CUDA.txt") for name in license_files):
        expression += " AND LicenseRef-NVIDIA-CUDA"  # NVRTC and the CUDA headers (linux-x64, win-x64)
    lines.append(f"License-Expression: {expression}")
    lines += [f"License-File: {name}" for name in license_files]
    lines += [
        "Requires-Python: >=3.9",
        "Provides-Extra: numpy",
        "Requires-Dist: numpy; extra == 'numpy'",
        "Provides-Extra: pillow",
        "Requires-Dist: pillow; extra == 'pillow'",
        "Classifier: Programming Language :: Python :: 3",
        "Classifier: Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Description-Content-Type: text/markdown",
        "",
        README.read_text(encoding="utf-8"),
    ]
    return "\n".join(lines)


def build(source: Path, out: Path, version: str | None) -> Path:
    with tempfile.TemporaryDirectory() as scratch_name:
        folder = source_folder(source, Path(scratch_name))
        package_version, rid = (folder / "VERSION").read_text().split()
        if rid not in PLATFORMS:
            raise ValueError(f"no wheel platform for runtime {rid} (known: {', '.join(PLATFORMS)})")
        version = version or pep440(package_version)
        tag = f"py3-none-{PLATFORMS[rid]}"
        dist_info = f"sharplight-{version}.dist-info"

        files: dict[str, bytes] = {}
        for path in sorted(PACKAGE.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix in (".py", ".typed"):
                data = path.read_bytes()
                if path.name == "__init__.py" and path.parent == PACKAGE:
                    data = re.sub(rb'__version__ = "[^"]*"', f'__version__ = "{version}"'.encode(), data, count=1)
                files[f"sharplight/{path.relative_to(PACKAGE).as_posix()}"] = data
        lib = folder / "lib"
        if not any(lib.glob("*Sharplight.Native.*")):
            raise ValueError(f"{lib}: no Sharplight.Native library")
        for path in sorted(lib.iterdir()):
            if path.is_file() and path.suffix not in (".lib",):  # the Windows import library is for C linkers only
                files[f"sharplight/_lib/{path.name}"] = path.read_bytes()
        license_files = []
        for name in ["LICENSE", "THIRD-PARTY-NOTICES.md"] + [f"licenses/{p.name}" for p in sorted((folder / "licenses").glob("*"))]:
            if (folder / name).is_file():
                files[f"{dist_info}/licenses/{name}"] = (folder / name).read_bytes()
                license_files.append(name)
        files[f"{dist_info}/METADATA"] = metadata(version, license_files).encode("utf-8")
        files[f"{dist_info}/WHEEL"] = (
            f"Wheel-Version: 1.0\nGenerator: sharplight build_wheel.py\nRoot-Is-Purelib: false\nTag: {tag}\n".encode()
        )
        record = io.StringIO()
        for name, data in files.items():
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            record.write(f"{name},sha256={digest},{len(data)}\n")
        record.write(f"{dist_info}/RECORD,,\n")
        files[f"{dist_info}/RECORD"] = record.getvalue().encode()

        out.mkdir(parents=True, exist_ok=True)
        wheel = out / f"sharplight-{version}-{tag}.whl"
        with zipfile.ZipFile(wheel, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, data in files.items():
                info = zipfile.ZipInfo(name, TIMESTAMP)
                executable = name.startswith("sharplight/_lib/") and not name.endswith((".h", ".hpp"))
                info.external_attr = (0o755 if executable else 0o644) << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, data)
        return wheel


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", type=Path, help="C API package: sharplight-c-VERSION-RID folder, .tar.gz or .zip")
    parser.add_argument("--out", type=Path, default=Path("dist"), help="output folder (default dist)")
    parser.add_argument("--version", help="PEP 440 version (default: the C API package's, converted)")
    args = parser.parse_args()
    wheel = build(args.source, args.out, args.version)
    print(wheel)
    return 0


if __name__ == "__main__":
    sys.exit(main())
