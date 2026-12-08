#!/usr/bin/env bash
# packaging/c-api/package.sh RID PUBLISH_DIR VERSION OUT_DIR
#
# Lays out a published C API library (dotnet publish src/Sharplight.Native -r RID) as the release package of that runtime and
# archives it (docs/c-api.md "Distribution"):
#
#   OUT_DIR/sharplight-c-VERSION-RID/            include/sharplight.h, include/sharplight/*.hpp (the C++ bindings, #2117), lib/ (the
#                                                library, Slang, the Windows import library; linux-x64 / win-x64 also NVRTC and the CUDA
#                                                floating-point headers, #1120), lib/cmake/Sharplight/ (find_package(Sharplight)), LICENSE,
#                                                THIRD-PARTY-NOTICES.md, licenses/ (linux-x64 / win-x64 with NVIDIA's CUDA EULA), README.md
#   OUT_DIR/sharplight-c-VERSION-RID.tar.gz      (.zip for win-*): that folder
#   OUT_DIR/sharplight-c-VERSION-RID-symbols.*   debug information (.dbg, .dSYM, .pdb), not needed at run time
#
# It fails when the publish has a file it does not know (a new native dependency must be added here on purpose, e.g. MoltenVK must not
# come along on macOS, #661), when a file is missing, and checks the binaries: every binary is built for the RID's architecture; Linux
# the glibc they need (at most GLIBC_MAX, default 2.34: Slang's floor, RHEL 9 / Ubuntu 22.04; the library itself is linked against the
# glibc 2.27 sysroot of tools/aot-check/sysroot.py, #697), macOS that every Mach-O links only system libraries and its own folder,
# Windows that no DLL needs the Visual C++ redistributable. Android (linux-bionic-arm64 / -x64, #708): the library alone, without Slang
# (the publish brings linux-arm64's glibc builds of it through the RID fallback; they cannot load on Android), linked against Android's
# system libraries only, with the SONAME bionic's linker needs for the versioned exports.
#
#   SLANG_BIONIC_DIR=<dir>   Android only (#849): adds the Android build of Slang (<dir>/<rid>/libslang-compiler.so, the output of
#                            tools/android-check/build-slang.sh) to lib/, so the Vulkan provider can compile kernels on the device (GGUF /
#                            ONNX without a precompile step). +26 MB (arm64); without it the package is the library alone, as before.
set -euo pipefail
rid="$1"
publish="$(cd "$2" && pwd)"
version="$3"
mkdir -p "$4"
out="$(cd "$4" && pwd)"
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"

# The CUDA provider's files (#1120, Sharplight.Native.csproj NativeCuda): NVIDIA's runtime compiler and the floating-point headers it
# compiles the kernels against, from Sharplight.Cuda.Runtime (pinned NVIDIA redistributables, CUDA EULA Attachment A).
cuda_headers=(cuda_fp16.h cuda_fp16.hpp cuda_bf16.h cuda_bf16.hpp cuda_fp8.h cuda_fp8.hpp)
cuda=false
# Run-time files (lib/), debug files (symbols archive) and files left out, per runtime. No slang-glslang (SPIRV-Tools): Sharplight compiles
# SPIR-V at optimization level 0, which never loads it, and the build leaves it out (#1112, src/Sharplight.Shaders/buildTransitive).
case "$rid" in
    linux-bionic-*)
        runtime=(libSharplight.Native.so)
        symbols=(libSharplight.Native.so.dbg)
        dropped='^libslang-compiler\.so$' ;;
    linux-x64)
        # libsharplight_cpu.so: the AMX int8 / bf16 kernels of Intel Xeon 4th gen+ (#2036, native/sharplight_cpu; the CPU provider runs without it).
        runtime=(libSharplight.Native.so libslang-compiler.so libsharplight_cpu.so libnvrtc.so.13 libnvrtc-builtins.so.13.0 "${cuda_headers[@]}")
        symbols=(libSharplight.Native.so.dbg)
        cuda=true ;;
    linux-*)
        runtime=(libSharplight.Native.so libslang-compiler.so)
        symbols=(libSharplight.Native.so.dbg) ;;
    osx-*)
        # libsharplight_cpu.dylib: the SME int8 kernel of Apple M4+ (#1803, native/sharplight_cpu; the CPU provider runs without it).
        runtime=(libSharplight.Native.dylib libslang-compiler.dylib libsharplight_cpu.dylib)
        symbols=(libSharplight.Native.dylib.dSYM) ;;
    win-x64)
        runtime=(Sharplight.Native.dll Sharplight.Native.lib slang-compiler.dll nvrtc64_130_0.dll nvrtc-builtins64_130.dll "${cuda_headers[@]}")
        symbols=(Sharplight.Native.pdb)
        cuda=true ;;
    win-*)
        runtime=(Sharplight.Native.dll Sharplight.Native.lib slang-compiler.dll)
        symbols=(Sharplight.Native.pdb) ;;
    *) echo "package: unknown RID $rid" >&2; exit 1 ;;
esac
# The managed assemblies' .pdb files describe IL that NativeAOT compiled into the library: no use to a C host.
ignored='^(include|Sharplight\.[A-Za-z.]+\.pdb|Sharplight\.Native\.exp)$'
# Files a runtime's publish has that its package leaves out on purpose (Android: Slang's glibc builds).
dropped="${dropped:-^$}"

name="sharplight-c-$version-$rid"
package="$out/$name"
rm -rf "$package" "$out/$name-symbols"
mkdir -p "$package/include" "$package/lib" "$package/licenses" "$out/$name-symbols"

# Android's own Slang build (opt-in, #849): checked below with the library.
slang_bionic=""
if [[ "$rid" == linux-bionic-* && -n "${SLANG_BIONIC_DIR:-}" ]]; then
    slang_bionic="$SLANG_BIONIC_DIR/$rid/libslang-compiler.so"
    [[ -f "$slang_bionic" ]] || { echo "package: SLANG_BIONIC_DIR has no $rid/libslang-compiler.so ($slang_bionic)" >&2; exit 1; }
fi

# Every problem with the file list at once: a CI round per missing or extra file is slow (#696).
missing=()
for file in "${runtime[@]}"; do
    if [[ -e "$publish/$file" ]]; then cp -R "$publish/$file" "$package/lib/"; else missing+=("$file"); fi
done
for file in "${symbols[@]}"; do
    if [[ -e "$publish/$file" ]]; then
        cp -R "$publish/$file" "$out/$name-symbols/"
    else
        echo "package: no $file (debug information) in $publish" >&2
    fi
done
known=" ${runtime[*]} ${symbols[*]} "
unknown=()
while IFS= read -r file; do
    if [[ "$known" != *" $file "* && ! "$file" =~ $ignored && ! "$file" =~ $dropped ]]; then unknown+=("$file"); fi
done < <(ls -1 "$publish")
if [[ ${#missing[@]} -gt 0 ]]; then
    echo "package: $publish has no ${missing[*]}" >&2
fi
if [[ ${#unknown[@]} -gt 0 ]]; then
    echo "package: $publish has files the $rid package does not list: ${unknown[*]} (add them to packaging/c-api/package.sh on purpose)" >&2
fi
if [[ ${#missing[@]} -gt 0 || ${#unknown[@]} -gt 0 ]]; then
    echo "package: $publish holds: $(ls -1 "$publish" | tr '\n' ' ')" >&2
    exit 1
fi

if [[ -n "$slang_bionic" ]]; then
    cp "$slang_bionic" "$package/lib/libslang-compiler.so"
fi
cp "$repo/src/Sharplight.Native/include/sharplight.h" "$package/include/"
# The header-only C++17 bindings (#2117, bindings/cpp, docs/cpp.md) and the CMake package config: find_package(Sharplight) on the unpacked
# package gives sharplight::native and sharplight::cpp. The version file takes the release's major.minor.patch (no prerelease suffix:
# CMake versions are numeric) and accepts requests of the same major.minor (0.x: minor versions break the API) up to that version.
mkdir -p "$package/include/sharplight" "$package/lib/cmake/Sharplight"
cp "$repo"/bindings/cpp/include/sharplight/*.hpp "$package/include/sharplight/"
cp "$repo/bindings/cpp/cmake/SharplightConfig.cmake" "$package/lib/cmake/Sharplight/"
cmake_version="${version%%-*}"
cmake_version="${cmake_version%%+*}"
sed "s/@SHARPLIGHT_VERSION@/$cmake_version/" "$repo/bindings/cpp/cmake/SharplightConfigVersion.cmake.in" > "$package/lib/cmake/Sharplight/SharplightConfigVersion.cmake"
cp "$repo/LICENSE" "$package/LICENSE"
cp "$here/THIRD-PARTY-NOTICES.md" "$here/README.md" "$package/"
cp "$here/licenses/"* "$package/licenses/"
if [[ "$cuda" == true ]]; then
    # NVIDIA's license comes with the archives Sharplight.Cuda.Runtime fetched for this runtime (the publish built it for the RID).
    nvidia_license=("$repo"/src/Sharplight.Cuda.Runtime/obj/cuda-redist/*/"$rid"/LICENSE-NVIDIA-CUDA.txt)
    if [[ ! -f "${nvidia_license[0]}" ]]; then
        echo "package: no NVIDIA CUDA license for $rid (expected src/Sharplight.Cuda.Runtime/obj/cuda-redist/<version>/$rid/LICENSE-NVIDIA-CUDA.txt from the publish)" >&2
        exit 1
    fi
    cp "${nvidia_license[0]}" "$package/licenses/LICENSE-NVIDIA-CUDA.txt"
fi
echo "$version $rid" > "$package/VERSION"

case "$rid" in
    *-x64) elf_arch='x86-64' pe_arch='x86_64' ;;
    *-arm64) elf_arch='ARM aarch64' pe_arch='aarch64' ;;
    *) echo "package: unknown architecture of $rid" >&2; exit 1 ;;
esac
glibc_max="${GLIBC_MAX:-2.34}"
case "$rid" in
    linux-bionic-*)
        # Android's system libraries only (NDK "stable APIs"), no glibc symbol versions, and the SONAME (Sharplight.Native.csproj).
        readelf="${READELF:-readelf}"
        for lib in "$package"/lib/*.so; do
            file -b "$lib" | grep -q "ELF 64-bit LSB shared object, $elf_arch" \
                || { echo "package: $lib is not a $elf_arch ELF library: $(file -b "$lib")" >&2; exit 1; }
            needed="$("$readelf" -d "$lib" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p')"
            echo "package: $(basename "$lib") needs $(echo $needed)"
            if bad="$(echo "$needed" | grep -vxE 'lib(c|m|dl|z|log|android)\.so')"; then
                echo "package: $(basename "$lib") needs libraries Android does not have: $(echo $bad)" >&2
                exit 1
            fi
            if "$readelf" --dyn-syms -V "$lib" | grep -c 'GLIBC_' > /dev/null; then
                echo "package: $(basename "$lib") references glibc symbol versions" >&2
                exit 1
            fi
        done
        so="$package/lib/libSharplight.Native.so"
        "$readelf" -d "$so" | grep -c 'Library soname: \[libSharplight.Native.so\]' > /dev/null \
            || { echo "package: libSharplight.Native.so has no SONAME libSharplight.Native.so" >&2; exit 1; } ;;
    linux-*)
        for file in "$package"/lib/*.so*; do
            file -b "$file" | grep -q "ELF 64-bit LSB shared object, $elf_arch" \
                || { echo "package: $file is not a $elf_arch ELF library: $(file -b "$file")" >&2; exit 1; }
        done
        # Each file's floor goes into the report (the library itself 2.27 from the sysroot, Slang 2.34), then the package's.
        for file in "$package"/lib/*.so*; do
            own="$(objdump -T "$file" | grep -oE 'GLIBC_[0-9]+\.[0-9]+' | sort -t. -k2 -n -u | tail -1)"
            echo "package:   $(basename "$file") needs ${own:-no versioned glibc}"
        done
        floor="$(for file in "$package"/lib/*.so*; do objdump -T "$file" | grep -oE 'GLIBC_[0-9]+\.[0-9]+' ; done | sort -t. -k2 -n -u | tail -1)"
        echo "package: $rid needs ${floor:-no versioned} glibc symbols (at most $glibc_max allowed)"
        if [[ -n "$floor" ]] && [[ "$(printf '%s\n%s\n' "${floor#GLIBC_}" "$glibc_max" | sort -t. -k1,1n -k2,2n | tail -1)" != "$glibc_max" ]]; then
            echo "package: $floor is newer than GLIBC_MAX=$glibc_max" >&2
            exit 1
        fi ;;
    osx-*)
        for file in "$package"/lib/*.dylib; do
            file -b "$file" | grep -qE 'Mach-O 64-bit dynamically linked shared library arm64' \
                || { echo "package: $file is not an arm64 Mach-O library: $(file -b "$file")" >&2; exit 1; }
            # Dependencies: the system, or the package's own folder (@rpath / @loader_path); never MoltenVK or Homebrew.
            if bad="$(otool -L "$file" | tail -n +2 | awk '{print $1}' | grep -vE '^(/usr/lib/|/System/Library/|@rpath/|@loader_path/)')"; then
                echo "package: $file links outside the system and its folder: $bad" >&2
                exit 1
            fi
        done
        otool -D "$package/lib/libSharplight.Native.dylib" | grep -q '@rpath/libSharplight.Native.dylib' \
            || { echo "package: libSharplight.Native.dylib's install name is not @rpath/libSharplight.Native.dylib" >&2; exit 1; } ;;
    win-*)
        # System DLLs only (the Universal CRT is part of Windows 10): no Visual C++ redistributable for the host to install.
        for file in "$package"/lib/*.dll; do
            if command -v llvm-readobj > /dev/null; then
                arch="$(llvm-readobj --file-headers "$file" | awk '/^ *Arch:/ {print $2}')"
                if ! echo "$arch" | grep -iqE "^($pe_arch)$"; then
                    echo "package: $file is not a $rid DLL (Arch: $arch)" >&2
                    exit 1
                fi
                imports="$(llvm-readobj --coff-imports "$file" | awk '/Name:/ && !/Symbol/ {print $2}')"
            else
                imports="$(objdump -p "$file" | awk '/DLL Name:/ {print $3}')"
            fi
            echo "package: $(basename "$file") imports: $(echo $imports)"
            if echo "$imports" | grep -iqE '^(vcruntime|msvcp|concrt)'; then
                echo "package: $file needs the Visual C++ redistributable" >&2
                exit 1
            fi
        done ;;
esac
if find "$package" -iname '*moltenvk*' | grep -c . > /dev/null; then
    echo "package: MoltenVK must not be in the C API package (#661)" >&2
    exit 1
fi

cd "$out"
if [[ "$rid" == win-* ]]; then
    rm -f "$name.zip" "$name-symbols.zip"
    python3 -m zipfile -c "$name.zip" "$name" 2>/dev/null || python -m zipfile -c "$name.zip" "$name"
    python3 -m zipfile -c "$name-symbols.zip" "$name-symbols" 2>/dev/null || python -m zipfile -c "$name-symbols.zip" "$name-symbols"
else
    tar -czf "$name.tar.gz" "$name"
    tar -czf "$name-symbols.tar.gz" "$name-symbols"
fi
rm -rf "$name-symbols"
echo "package: $out/$name ($(du -sh "$name" | cut -f1)):"
find "$name" -type f | sort | sed 's/^/package:   /'
