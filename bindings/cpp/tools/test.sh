#!/usr/bin/env bash
# Builds and runs the C++ bindings' tests and example without CMake (docs/cpp.md, "Development and tests"):
#   SHARPLIGHT_LIBRARY=<folder with libSharplight.Native.*> bindings/cpp/tools/test.sh [test name filter]
# The header comes from SHARPLIGHT_INCLUDE (default: the repository's src/Sharplight.Native/include). CXX (default c++) builds with
# -std=c++17 -Wall -Wextra -Wpedantic -Werror; the binaries go to $SHARPLIGHT_SCRATCH/cpp-bindings (default /tmp/sharplight).
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
repo="$(cd "$here/../.." && pwd)"
lib="${SHARPLIGHT_LIBRARY:?set SHARPLIGHT_LIBRARY to the folder with libSharplight.Native}"
[ -f "$lib" ] && lib="$(dirname "$lib")"
include="${SHARPLIGHT_INCLUDE:-$repo/src/Sharplight.Native/include}"
out="${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/cpp-bindings"
mkdir -p "$out"
cxx="${CXX:-c++}"
flags=(-std=c++17 -O1 -g -Wall -Wextra -Wpedantic -Werror -Wshadow -Wconversion -Wno-sign-conversion -I "$here/include" -I "$include")
link=(-L "$lib" -lSharplight.Native -Wl,-rpath,"$lib" -pthread)
"$cxx" "${flags[@]}" "$here/tests/library_tests.cpp" -o "$out/sharplight_tests" "${link[@]}"
"$cxx" "${flags[@]}" "$here/examples/chat.cpp" -o "$out/chat" "${link[@]}"
"$out/sharplight_tests" "$@"
