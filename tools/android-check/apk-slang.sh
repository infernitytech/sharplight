#!/usr/bin/env bash
# tools/android-check/apk-slang.sh APK [ABI...] — the Slang files of a .NET for Android APK (#1114, docs/android.md "Slang built for
# Android"): each ABI given (arm64-v8a, x86_64) must hold exactly lib/<abi>/libslang-compiler.so, built for Android (ELF of the ABI's
# machine, only Android's system libraries, no glibc symbol versions: Sharplight.Native.KernelCompiler.Android's); every other ABI no
# libslang* at all (Sharplight.Shaders drops SlangShaderSharp's glibc builds from android-* builds). No ABI given: no libslang* anywhere.
# READELF (default readelf, or the NDK's llvm-readelf).
set -euo pipefail
[[ $# -ge 1 ]] || { sed -n '2,7p' "$0" >&2; exit 2; }
apk="$1"
shift
readelf="${READELF:-readelf}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
files=$(unzip -Z1 "$apk")
abis=$(grep -oE '^lib/[^/]+/' <<< "$files" | cut -d/ -f2 | sort -u)
status=0
for abi in $abis; do
    slang=$(grep -E "^lib/$abi/libslang" <<< "$files" | sort | tr '\n' ' ' || true)
    if [[ " $* " == *" $abi "* ]]; then
        if [[ "$slang" != "lib/$abi/libslang-compiler.so " ]]; then
            echo "apk-slang: lib/$abi holds '${slang% }', expected lib/$abi/libslang-compiler.so alone" >&2
            status=1
            continue
        fi
        case "$abi" in
            arm64-v8a) machine='AArch64' ;;
            x86_64) machine='X86-64|Advanced Micro Devices X86-64' ;;
            *) echo "apk-slang: unknown ABI $abi" >&2; status=1; continue ;;
        esac
        unzip -q -o "$apk" "lib/$abi/libslang-compiler.so" -d "$work"
        lib="$work/lib/$abi/libslang-compiler.so"
        "$readelf" -h "$lib" | grep -cE "Machine:.*($machine)" > /dev/null || { echo "apk-slang: lib/$abi/libslang-compiler.so is not $machine" >&2; status=1; }
        needed=$("$readelf" -d "$lib" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | sort | tr '\n' ' ')
        for n in $needed; do
            [[ "$n" =~ ^lib(c|m|dl|log)\.so$ ]] || { echo "apk-slang: lib/$abi/libslang-compiler.so needs $n (a glibc build?)" >&2; status=1; }
        done
        if "$readelf" --dyn-syms -V "$lib" | grep -c GLIBC_ > /dev/null; then
            echo "apk-slang: lib/$abi/libslang-compiler.so references glibc symbol versions (SlangShaderSharp's linux build)" >&2
            status=1
        fi
        echo "apk-slang: lib/$abi/libslang-compiler.so: $(stat -c %s "$lib") bytes, needs $needed"
    elif [[ -n "$slang" ]]; then
        echo "apk-slang: lib/$abi holds ${slang% } (none expected)" >&2
        status=1
    else
        echo "apk-slang: lib/$abi: no Slang"
    fi
done
[[ -n "$abis" ]] || { echo "apk-slang: $apk has no lib/<abi>/ folder" >&2; status=1; }
exit $status
