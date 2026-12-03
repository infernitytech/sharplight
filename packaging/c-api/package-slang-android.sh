#!/usr/bin/env bash
# Packs the opt-in Android kernel compiler (#1114, docs/android.md "Slang built for Android"): Slang's libslang-compiler.so built for
# bionic by tools/android-check/build-slang.sh, one release archive per ABI, which Sharplight.Native.KernelCompiler.Android (NuGet) is
# packed from (pack-nuget.sh):
#
#   OUT_DIR/sharplight-c-VERSION-linux-bionic-<arch>-slang.tar.gz   lib/libslang-compiler.so, BUILD-INFO.txt, README.md, licenses/ (with
#                                                                    Slang's own LICENSE-slang.txt of the built tag),
#                                                                    THIRD-PARTY-NOTICES.md
#
#   packaging/c-api/package-slang-android.sh <build-slang.sh out dir> <version> <out dir> [rids (linux-bionic-arm64 linux-bionic-x64)]
#
# Checks each library as package.sh checks the Android packages: the ABI's ELF machine, Android system libraries only, no glibc symbol
# versions (READELF=llvm-readelf where binutils' readelf is missing).
set -euo pipefail
slang=${1:?build-slang.sh output folder}
version=${2:?version}
out=${3:?output folder}
rids=(${4:-linux-bionic-arm64 linux-bionic-x64})
here="$(cd "$(dirname "$0")" && pwd)"
readelf="${READELF:-readelf}"
mkdir -p "$out"
out=$(cd "$out" && pwd)
[[ -f "$slang/LICENSE-slang.txt" && -f "$slang/BUILD-INFO.txt" ]] || { echo "package-slang: $slang is no build-slang.sh output (LICENSE-slang.txt, BUILD-INFO.txt)" >&2; exit 1; }
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

for rid in "${rids[@]}"; do
    case "$rid" in
        linux-bionic-x64) elf_arch='x86-64' ;;
        linux-bionic-arm64) elf_arch='ARM aarch64' ;;
        *) echo "package-slang: $rid is not an Android runtime" >&2; exit 1 ;;
    esac
    lib="$slang/$rid/libslang-compiler.so"
    [[ -f "$lib" ]] || { echo "package-slang: no $rid/libslang-compiler.so in $slang" >&2; exit 1; }
    file -b "$lib" | grep -q "ELF 64-bit LSB shared object, $elf_arch" \
        || { echo "package-slang: $lib is not a $elf_arch ELF library: $(file -b "$lib")" >&2; exit 1; }
    needed="$("$readelf" -d "$lib" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p')"
    if bad="$(echo "$needed" | grep -vxE 'lib(c|m|dl|log)\.so')"; then
        echo "package-slang: $rid/libslang-compiler.so needs libraries Android does not have: $(echo $bad)" >&2
        exit 1
    fi
    if "$readelf" --dyn-syms -V "$lib" | grep -c GLIBC_ > /dev/null; then
        echo "package-slang: $rid/libslang-compiler.so references glibc symbol versions (a desktop build?)" >&2
        exit 1
    fi

    name="sharplight-c-$version-$rid-slang"
    package="$work/$name"
    mkdir -p "$package/lib" "$package/licenses"
    cp "$lib" "$package/lib/"
    cp "$slang/BUILD-INFO.txt" "$package/"
    cp "$here/README.KernelCompiler.Android.md" "$package/README.md"
    cp "$here/THIRD-PARTY-NOTICES.md" "$package/"
    cp "$here/licenses/Apache-2.0-WITH-LLVM-exception.txt" "$package/licenses/"
    cp "$slang/LICENSE-slang.txt" "$package/licenses/"
    echo "$version $rid slang" > "$package/VERSION"
    tar -C "$work" -czf "$out/$name.tar.gz" "$name"
    echo "package-slang: $name.tar.gz ($(du -h "$out/$name.tar.gz" | cut -f1)), libslang-compiler.so $(stat -c %s "$lib") bytes, needs $(echo $needed)"
done
