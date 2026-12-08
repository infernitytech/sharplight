#!/usr/bin/env bash
# bindings/python/tools/ci-test.sh PACKAGE OUT_DIR
#
# Builds the wheel of a C API package (packaging/c-api/package.sh output: the sharplight-c-VERSION-RID folder) into OUT_DIR, installs it
# into a new virtual environment and runs the Python tests against the installed wheel (its bundled library, not SHARPLIGHT_LIBRARY).
# Models: the SHARPLIGHT_TEST_* variables of bindings/python/tests/conftest.py; tests whose model is missing skip.
#   PYTHON=<interpreter>   the Python to build with and to create the environment from (default python3, else python)
set -euo pipefail
# Windows runners (Git Bash): a native Python does not read MSYS paths (/tmp/..., /d/a/...), so paths go through cygpath -m there.
native() { if command -v cygpath > /dev/null; then cygpath -m "$1"; else printf '%s' "$1"; fi; }
package="$(native "$1")"
mkdir -p "$2"
out="$(native "$(cd "$2" && pwd)")"
here="$(cd "$(dirname "$0")" && pwd)"
# Their python3 may be the Microsoft Store alias, which runs nothing.
python="${PYTHON:-python3}"
if ! "$python" -c '' > /dev/null 2>&1; then python=python; fi
"$python" "$(native "$here/build_wheel.py")" "$package" --out "$out"
venv="$(native "$(mktemp -d)")/venv"
"$python" -m venv "$venv"
if [[ -x "$venv/bin/python" ]]; then vpy="$venv/bin/python"; else vpy="$venv/Scripts/python.exe"; fi
"$vpy" -m pip install --quiet --disable-pip-version-check "$out"/sharplight-*.whl pytest numpy
# Outside the source tree, so the installed package is imported.
cd "$(dirname "$venv")"
env -u SHARPLIGHT_LIBRARY "$vpy" -m pytest -p no:cacheprovider -rs "$(native "$here/../tests")"
