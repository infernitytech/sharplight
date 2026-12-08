#!/usr/bin/env bash
# Builds Sharplight's native CPU library: the SME int8 GEMM of Apple M4 and later (#1803, src/sme_int8.c, osx-arm64) or the AMX int8 / bf16
# GEMMs of Intel Xeon 4th gen and later (#2036, src/amx.c, linux-x64).
#   build.sh [osx-arm64|linux-x64] [--test]
# Without a target the host's is built; on other hosts the script does nothing (Sharplight.Cpu runs its managed kernels without the library).
# osx-arm64 needs an Apple clang with SME ACLE support (arm_sme.h, __arm_locally_streaming; Xcode 16 or later); linux-x64 a gcc (11+) or clang
# (12+) with AMX intrinsics ($CC, default cc). --test also builds and runs tests/sme_int8_test.c / tests/amx_test.c (they skip without the unit);
# SLCPU_TEST_RUNNER prefixes the test command (AMX without the hardware: SLCPU_TEST_RUNNER="sde64 -spr --", Intel SDE).
# Environment: SLCPU_OUT (output root, default native/sharplight_cpu/out); the library goes to $SLCPU_OUT/<rid>/libsharplight_cpu.{dylib,so}.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out_root="${SLCPU_OUT:-$here/out}"
host="$(uname -s)/$(uname -m)"
case "$host" in
    Darwin/arm64) host_rid=osx-arm64 ;;
    Linux/x86_64) host_rid=linux-x64 ;;
    *) host_rid="" ;;
esac
rid=""
test=0
for arg in "$@"; do
    case "$arg" in
        osx-arm64|linux-x64) rid="$arg" ;;
        all) ;;
        --test) test=1 ;;
        *) echo "unknown argument $arg (native CPU kernels exist for osx-arm64 and linux-x64)" >&2; exit 2 ;;
    esac
done

rid="${rid:-$host_rid}"
if [ -z "$rid" ] || [ "$rid" != "$host_rid" ]; then
    echo "sharplight_cpu: nothing to build for ${rid:-this host} on $host (osx-arm64 and linux-x64 build on their own hosts)"
    exit 0
fi

out="$out_root/$rid"
mkdir -p "$out"
runner=()
if [ -n "${SLCPU_TEST_RUNNER:-}" ]; then
    read -r -a runner <<< "$SLCPU_TEST_RUNNER"
fi

if [ "$rid" = osx-arm64 ]; then
    # apple-m1 + SME: the M1 baseline everywhere (the library loads on M1-M3, where Sharplight.Cpu never calls its kernels because FEAT_SME
    # is 0) and SME only inside the streaming kernel. Never -march=armv9.2-a: Apple cores have no SVE outside streaming mode (SIGILL).
    flags=(-target arm64-apple-macos11.0 -mcpu=apple-m1+sme -std=c11 -O3 -fvisibility=hidden -fPIC -DNDEBUG -Wall -Wextra -Werror -I"$here/include")
    clang "${flags[@]}" -dynamiclib -Wl,-install_name,@rpath/libsharplight_cpu.dylib "$here/src/sme_int8.c" -o "$out/libsharplight_cpu.dylib.tmp"
    mv "$out/libsharplight_cpu.dylib.tmp" "$out/libsharplight_cpu.dylib"
    echo "built $out/libsharplight_cpu.dylib"
    if [ "$test" = 1 ]; then
        clang "${flags[@]}" "$here/tests/sme_int8_test.c" -L"$out" -lsharplight_cpu -Wl,-rpath,"$out" -o "$out/sme_int8_test"
        ${runner[@]+"${runner[@]}"} "$out/sme_int8_test"
    fi
    exit 0
fi

# x86-64-v2 (.NET 11's own x64 baseline) everywhere; AMX only in the functions with the target attribute, which Sharplight.Cpu calls only
# where CPUID and XCR0 report the tile unit, so the library loads on every x64 CPU.
cc="${CC:-cc}"
flags=(-march=x86-64-v2 -std=gnu11 -O3 -fvisibility=hidden -fPIC -DNDEBUG -Wall -Wextra -Werror -I"$here/include")
"$cc" "${flags[@]}" -shared -Wl,-soname,libsharplight_cpu.so "$here/src/amx.c" -o "$out/libsharplight_cpu.so.tmp"
mv "$out/libsharplight_cpu.so.tmp" "$out/libsharplight_cpu.so"
echo "built $out/libsharplight_cpu.so"
if [ "$test" = 1 ]; then
    "$cc" "${flags[@]}" "$here/tests/amx_test.c" -L"$out" -lsharplight_cpu -Wl,-rpath,"$out" -lm -o "$out/amx_test"
    ${runner[@]+"${runner[@]}"} "$out/amx_test"
fi
