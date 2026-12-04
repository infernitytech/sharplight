#!/usr/bin/env bash
# Builds Slang's compiler libraries for Android (bionic) with the NDK (#849, docs/android.md "Vulkan kernels on the device"): Slang
# publishes no Android binaries, so without this the Vulkan provider on a phone runs precompiled kernels only (#798). The output is what
# `KernelCompiler` probes for next to the Sharplight libraries, under the desktop packages' file names:
#
#   OUT/linux-bionic-arm64/libslang-compiler.so   (and linux-bionic-x64 for emulators / Chromebooks)
#   OUT/linux-bionic-*/symbols/*.dwarf                                   split debug information, not needed at run time
#   OUT/LICENSE-slang.txt, OUT/BUILD-INFO.txt                           Slang's license (Apache-2.0 WITH LLVM-exception), the build's tag and flags
#   OUT/include/                                                         Slang's headers of the tag (to build tools/android-check/slang-smoke.cpp)
#
#   tools/android-check/build-slang.sh [work dir (~/scratch/slang-android)] [out dir (WORK/out)] [ABIs (arm64-v8a x86_64)]
#   SLANG_VERSION=2026.22   default: SlangShaderSharp's version in Directory.Packages.props (the bindings and the library must match)
#   ANDROID_NDK_HOME=...    default: downloads NDK r28c into WORK
#   WITH_GLSLANG=1          also builds libslang-glslang-<version>.so (SPIRV-Tools: spirv-opt / validation), see below
#
# The version is the SlangShaderSharp package's (2026.22.0 -> tag v2026.22), so device and desktop compile the same SPIR-V. Builds
# Slang's host generators first (a cross build needs them), then each ABI with upstream's Android presets' feature set and the release
# workflow's flags (LTO, no develop-build standard modules), and these trims: only the `slang` target (libslang-compiler), no slangc / slangi / slang-rt / proxy / DXIL / record-replay layer, no embedded core-module source, --gc-sections + --icf.
# API level 28 (Android 9), not the engine's 24: Slang's process code calls posix_spawn (bionic API 28). The Vulkan provider needs Vulkan
# 1.3, which Android 13+ devices ship, so no Vulkan-capable phone is lost; on older ones the library does not load and the probe reports
# the kernel compiler unavailable (precompiled kernels only), as before. libc++ is linked statically: the libraries need only
# libc / libm / libdl (checked below).
#
# slang-glslang is not needed at run time: it holds SPIRV-Tools, which Slang loads for spirv-opt (default optimization level), linking and
# validation. Sharplight compiles SPIR-V at optimization level 0, which never loads it, and no package ships it (#1112): leaving it out
# gives the device the desktop's SPIR-V byte for byte (tools/android-check/slang-compare.sh) and saves 7 MB. Slang opens it as
# libslang-glslang-<version>.so; WITH_GLSLANG=1 builds it under that name, for experiments with spirv-opt.
#
# Needs git, cmake >= 3.26, ninja, a host C++ compiler (gcc / clang), curl + unzip for the NDK; ~8 min on 48 cores (generators
# ~3 min, each ABI ~3 min).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
work=${1:-$HOME/scratch/slang-android}
mkdir -p "$work"
work=$(cd "$work" && pwd)
out=${2:-$work/out}
abis=(${3:-arm64-v8a x86_64})
version=${SLANG_VERSION:-$(sed -n 's/.*Include="SlangShaderSharp" Version="\([0-9]*\.[0-9]*\)\.0".*/\1/p' "$repo/Directory.Packages.props")}
[[ -n "$version" ]] || { echo "build-slang: no SlangShaderSharp version in Directory.Packages.props (set SLANG_VERSION)" >&2; exit 2; }
api=28
jobs=${JOBS:-$(nproc)}

if [[ -z "${ANDROID_NDK_HOME:-}" ]]; then
    ANDROID_NDK_HOME="$work/android-ndk-r28c"
    if [[ ! -f "$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" ]]; then
        curl -sSfL -o "$work/ndk.zip" https://dl.google.com/android/repository/android-ndk-r28c-linux.zip
        unzip -q -o "$work/ndk.zip" -d "$work" && rm "$work/ndk.zip"
    fi
fi
export ANDROID_NDK_HOME
llvm="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin"

src="$work/slang-$version"
if [[ ! -d "$src/.git" ]]; then
    git clone -q --recursive --depth 1 --shallow-submodules -b "v$version" https://github.com/shader-slang/slang.git "$src"
fi

# Host generators (slang-bootstrap builds the embedded core module, slang-embed / -fiddle / ... generate sources).
generators="$work/generators-$version"
if [[ ! -x "$generators/bin/slang-bootstrap" ]]; then
    (cd "$src" && nice -n 10 cmake --preset generators --fresh >/dev/null \
        && nice -n 10 cmake --build build --config Release --target all-generators -j "$jobs" >/dev/null \
        && cmake --install build --config Release --prefix "$generators" --component generators >/dev/null)
fi

for abi in "${abis[@]}"; do
    case "$abi" in
        arm64-v8a) rid=linux-bionic-arm64 machine=AArch64 ;;
        x86_64) rid=linux-bionic-x64 machine=X86-64 ;;
        *) echo "build-slang: unknown ABI $abi" >&2; exit 2 ;;
    esac
    build="$work/build-$version-$abi"
    nice -n 10 cmake -S "$src" -B "$build" -G Ninja --fresh \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
        -DANDROID_ABI="$abi" -DANDROID_PLATFORM="android-$api" \
        -DSLANG_GENERATORS_PATH="$generators/bin" \
        -DSLANG_ENABLE_GFX=OFF -DSLANG_ENABLE_SLANG_RHI=OFF -DSLANG_ENABLE_TESTS=OFF -DSLANG_ENABLE_SLANGD=OFF \
        -DSLANG_ENABLE_REPLAYER=OFF -DSLANG_SLANG_LLVM_FLAVOR=DISABLE -DSLANG_ENABLE_EXAMPLES=OFF -DSLANG_ENABLE_XLIB=OFF \
        -DSLANG_ENABLE_CUDA=OFF -DSLANG_ENABLE_OPTIX=OFF -DSLANG_ENABLE_NVAPI=OFF -DSLANG_ENABLE_AFTERMATH=OFF \
        -DSLANG_ENABLE_SLANGC=OFF -DSLANG_ENABLE_SLANGI=OFF -DSLANG_ENABLE_SLANGRT=OFF -DSLANG_ENABLE_SLANG_PROXY=OFF \
        -DSLANG_ENABLE_DXIL=OFF -DSLANG_ENABLE_RECORD_REPLAY=OFF -DSLANG_EMBED_CORE_MODULE_SOURCE=OFF \
        -DSLANG_ENABLE_SLANG_GLSLANG="$([[ "${WITH_GLSLANG:-0}" == 1 ]] && echo ON || echo OFF)" -DSLANG_ENABLE_RELEASE_LTO=ON -DSLANG_STANDARD_MODULE_DEVELOP_BUILD=OFF -DSLANG_INSTALL_USER_SKILLS=OFF \
        -DCMAKE_SHARED_LINKER_FLAGS="-Wl,--gc-sections -Wl,--icf=all" >"$work/configure-$abi.log"
    targets=(slang)
    [[ "${WITH_GLSLANG:-0}" == 1 ]] && targets+=(slang-glslang)
    nice -n 10 cmake --build "$build" --target "${targets[@]}" -j "$jobs" >"$work/build-$abi.log" \
        || { tail -n 30 "$work/build-$abi.log" >&2; exit 1; }

    dest="$out/$rid"
    rm -rf "$dest" && mkdir -p "$dest/symbols"
    lib="$build/Release/lib"
    [[ -d "$lib" ]] || lib="$build/lib"
    cp "$lib/libslang-compiler.so" "$dest/"
    [[ "${WITH_GLSLANG:-0}" == 1 ]] && cp "$lib/libslang-glslang-$version.so" "$dest/"
    for f in "$dest"/*.so; do
        if [[ -f "$lib/$(basename "$f").dwarf" ]]; then cp "$lib/$(basename "$f").dwarf" "$dest/symbols/"; fi
    done
    "$llvm/llvm-strip" --strip-unneeded "$dest"/*.so

    # Checks: the ABI's machine, bionic's system libraries only (no libc++_shared, no glibc), no symbol versions bionic lacks.
    for f in "$dest"/*.so; do
        "$llvm/llvm-readelf" -h "$f" | grep -c "Machine:.*$machine" > /dev/null || { echo "build-slang: $f is not $machine" >&2; exit 1; }
        needed=$("$llvm/llvm-readelf" -d "$f" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | sort | tr '\n' ' ')
        for n in $needed; do
            [[ "$n" =~ ^lib(c|m|dl|log)\.so$ ]] || { echo "build-slang: $f needs $n (only libc / libm / libdl / liblog)" >&2; exit 1; }
        done
        if "$llvm/llvm-readelf" -V "$f" | grep -c GLIBC_ > /dev/null; then echo "build-slang: $f references glibc symbol versions" >&2; exit 1; fi
        echo "$rid/$(basename "$f"): $(stat -c %s "$f") bytes, gzip $(gzip -9c "$f" | wc -c), needs $needed"
    done
done

cp "$src/LICENSE" "$out/LICENSE-slang.txt"
rm -rf "$out/include" && cp -r "$src/include" "$out/include"
{
    echo "Slang v$version ($(git -C "$src" rev-parse HEAD)), https://github.com/shader-slang/slang"
    echo "Built by sharplight tools/android-check/build-slang.sh with $(sed -n 's/^Pkg.Revision *= *//p' "$ANDROID_NDK_HOME/source.properties" | sed 's/^/NDK /'), API $api, ABIs ${abis[*]}"
} > "$out/BUILD-INFO.txt"
echo "$out"
