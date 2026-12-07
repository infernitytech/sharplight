#!/usr/bin/env bash
# The C++ bindings against a C API release package (#2117; c-api.yml, after each runtime's package and smoke test):
#
#   bindings/cpp/tools/ci-test.sh <unpacked sharplight-c-<version>-<rid>> [build folder]
#
# For each compiler of the platform (Linux: GCC and Clang; macOS: Apple clang; Windows: MSVC through CMake's default Visual Studio generator,
# /W4 /WX /permissive-) bindings/cpp is configured with SHARPLIGHT_ROOT=<package> (this checkout's headers, the package's library), built with
# the warnings as errors (CMakeLists.txt) and its ctest run; then once more with SHARPLIGHT_CPP_FROM_PACKAGE=ON, i.e. find_package(Sharplight)
# on the package: its lib/cmake/Sharplight config, its include/sharplight/*.hpp. The tests skip models they lack: set
# SHARPLIGHT_TEST_CHAT_MODEL / SHARPLIGHT_TEST_SPEECH_MODEL / SHARPLIGHT_TEST_SPEECH_WAV (tests/library_tests.cpp). CXX_COMPILERS overrides the
# compiler list (space-separated, e.g. "g++ clang++"; "default" = CMake's choice).
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
package="${1:?unpacked C API package}"
build="${2:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/cpp-bindings-ci}"
if command -v cygpath > /dev/null; then
    # CMake on Windows wants C:/... paths.
    package="$(cygpath -m "$package")"
    build="$(cygpath -m "$build")"
    here_cmake="$(cygpath -m "$here")"
else
    here_cmake="$here"
fi
[[ -f "$package/include/sharplight.h" ]] || { echo "c-api-check: cpp $package is not a C API package (no include/sharplight.h)" >&2; exit 1; }

case "$(uname -s)" in
    Linux) compilers="${CXX_COMPILERS:-g++ clang++}" ;;
    *) compilers="${CXX_COMPILERS:-default}" ;;
esac
command -v cmake > /dev/null || { echo "c-api-check: cpp no cmake on PATH" >&2; exit 1; }
cmake --version | head -1

# run NAME [cmake arguments]: configure, build, test.
run() {
    local name="$1"
    shift
    local dir="$build/$name"
    rm -rf "$dir"
    echo "c-api-check: cpp $name"
    cmake -S "$here_cmake" -B "$dir" -DCMAKE_BUILD_TYPE=Release "$@"
    cmake --build "$dir" --config Release --parallel
    (cd "$dir" && ctest -C Release --output-on-failure --timeout 1200)
}

first=""
for compiler in $compilers; do
    args=()
    if [[ "$compiler" != default ]]; then
        command -v "$compiler" > /dev/null || { echo "c-api-check: cpp no $compiler on PATH" >&2; exit 1; }
        args+=("-DCMAKE_CXX_COMPILER=$compiler")
        "$compiler" --version | head -1
    fi
    [[ -n "$first" ]] || first="$compiler"
    run "checkout-$compiler" -DSHARPLIGHT_ROOT="$package" ${args[@]+"${args[@]}"}
done
args=()
if [[ "$first" != default ]]; then args+=("-DCMAKE_CXX_COMPILER=$first"); fi
run "package-$first" -DSHARPLIGHT_CPP_FROM_PACKAGE=ON -DCMAKE_PREFIX_PATH="$package" ${args[@]+"${args[@]}"}
echo "c-api-check: cpp passed ($compilers; package config with $first)"
