#!/usr/bin/env bash
# Builds Sharplight's native CPU library (#1803: the SME int8 GEMM of Apple M4 and later, src/sme_int8.c).
#   build.sh [osx-arm64] [--test]
# Only osx-arm64 has a kernel here; on other hosts the script does nothing (Sharplight.Cpu runs its managed kernels without the library).
# It needs an Apple clang with SME ACLE support (arm_sme.h, __arm_locally_streaming; Xcode 16 or later). --test also builds and runs tests/sme_int8_test.c (skips without SME).
# Environment: SLCPU_OUT (output root, default native/sharplight_cpu/out); the library goes to $SLCPU_OUT/osx-arm64/libsharplight_cpu.dylib.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out_root="${SLCPU_OUT:-$here/out}"
rid="osx-arm64"
test=0
for arg in "$@"; do
    case "$arg" in
        osx-arm64|all) ;;
        --test) test=1 ;;
        *) echo "unknown argument $arg (only osx-arm64 has a native CPU kernel)" >&2; exit 2 ;;
    esac
done

if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
    echo "sharplight_cpu: nothing to build on $(uname -s)/$(uname -m) (osx-arm64 only)"
    exit 0
fi

out="$out_root/$rid"
mkdir -p "$out"
# apple-m1 + SME: the M1 baseline everywhere (the library loads on M1-M3, where Sharplight.Cpu never calls its kernels because FEAT_SME
# is 0) and SME only inside the streaming kernel. Never -march=armv9.2-a: Apple cores have no SVE outside streaming mode (SIGILL).
flags=(-target arm64-apple-macos11.0 -mcpu=apple-m1+sme -std=c11 -O3 -fvisibility=hidden -fPIC -DNDEBUG -Wall -Wextra -Werror -I"$here/include")
clang "${flags[@]}" -dynamiclib -Wl,-install_name,@rpath/libsharplight_cpu.dylib "$here/src/sme_int8.c" -o "$out/libsharplight_cpu.dylib.tmp"
mv "$out/libsharplight_cpu.dylib.tmp" "$out/libsharplight_cpu.dylib"
echo "built $out/libsharplight_cpu.dylib"

if [ "$test" = 1 ]; then
    clang "${flags[@]}" "$here/tests/sme_int8_test.c" -L"$out" -lsharplight_cpu -Wl,-rpath,"$out" -o "$out/sme_int8_test"
    "$out/sme_int8_test"
fi
