#!/usr/bin/env bash
# Packs the NuGet package Sharplight.Native from the seven c-api-<rid> archives of a c-api.yml run (docs/c-api.md "Distribution") and
# checks its files: every runtime's native/ folder, the Windows import libraries, the header and the C++ bindings' headers, Android folders holding only the library.
# Then the opt-in Sharplight.Native.KernelCompiler.Android (#1114) from the two sharplight-c-*-linux-bionic-<arch>-slang archives
# (packaging/c-api/package-slang-android.sh): exactly runtimes/linux-bionic-{arm64,x64}/native/libslang-compiler.so.
#
#   packaging/c-api/pack-nuget.sh <folder with sharplight-c-*.tar.gz / .zip> <output folder> [package version]
#
# Without a version the package takes nbgv's (the c-api.yml `nuget` job); the nightly nuget.org prerelease (#1074) passes
# tools/prerelease-target.sh's 0.X.0-alpha.<height>, applied through -p:SharplightPackageVersion (Directory.Build.targets).
# Symbol archives and other files in the input folder (a .nupkg of the same run) are ignored. Set CAPI_REQUIRE_ALL_RUNTIMES=false for
# local checks with fewer runtimes (the file checks are skipped then). The Android kernel compiler is required as well unless
# CAPI_REQUIRE_SLANG_ANDROID=false (default: as CAPI_REQUIRE_ALL_RUNTIMES); without the requirement it is packed when its archives are there.
set -euo pipefail

dist=${1:?archive folder}
out=${2:?output folder}
version=${3:-}
require_all=${CAPI_REQUIRE_ALL_RUNTIMES:-true}
require_slang=${CAPI_REQUIRE_SLANG_ANDROID:-$require_all}
cd "$(dirname "$0")/../.."

packages=$(mktemp -d)
trap 'rm -rf "$packages"' EXIT
shopt -s nullglob
for archive in "$dist"/*.tar.gz "$dist"/*.zip; do
  case "$archive" in
    *-symbols.*) ;;
    *.tar.gz) tar -xzf "$archive" -C "$packages" ;;
    *.zip) unzip -q "$archive" -d "$packages" ;;
  esac
done
shopt -u nullglob
ls "$packages"

args=(-c Release -p:CApiPackages="$packages" -p:CApiRequireAllRuntimes="$require_all" -o "$out")
if [[ -n $version ]]; then args+=(-p:SharplightPackageVersion="$version"); fi
dotnet pack packaging/c-api/Sharplight.Native.Package.csproj "${args[@]}"

pkg=$(ls "$out"/Sharplight.Native.*.nupkg | grep -v '\.symbols\.' | grep -v '^.*/Sharplight\.Native\.KernelCompiler\.' | head -1)
echo "package: $(basename "$pkg") ($(du -h "$pkg" | cut -f1))"
if [[ -n $version && $(basename "$pkg") != "Sharplight.Native.$version.nupkg" ]]; then
  echo "package: expected Sharplight.Native.$version.nupkg"
  exit 1
fi
missing=0
if [[ $require_all == true ]]; then
  files=$(unzip -Z1 "$pkg")
  for rid in linux-x64 linux-arm64 osx-arm64 win-x64 win-arm64 linux-bionic-arm64 linux-bionic-x64; do
    grep -q "^runtimes/$rid/native/." <<< "$files" || { echo "package: missing runtimes/$rid/native"; missing=1; }
  done
  # Android: the library alone. NuGet takes the nearest RID folder whole (android-arm64 -> linux-bionic-arm64 -> linux-arm64),
  # so a glibc Slang here would end up in Android apps.
  for rid in linux-bionic-arm64 linux-bionic-x64; do
    extra=$(grep "^runtimes/$rid/native/." <<< "$files" | grep -vx "runtimes/$rid/native/libSharplight.Native.so" || true)
    [[ -z "$extra" ]] || { echo "package: runtimes/$rid/native holds more than libSharplight.Native.so: $(echo $extra)"; missing=1; }
  done
  for rid in win-x64 win-arm64; do
    grep -qx "build/native/lib/$rid/Sharplight.Native.lib" <<< "$files" || { echo "package: missing build/native/lib/$rid/Sharplight.Native.lib"; missing=1; }
  done
  grep -qx "build/native/include/sharplight.h" <<< "$files" || { echo "package: missing build/native/include/sharplight.h"; missing=1; }
  grep -qx "build/native/include/sharplight/sharplight.hpp" <<< "$files" || { echo "package: missing build/native/include/sharplight/sharplight.hpp (C++ bindings)"; missing=1; }
  grep -E "^(runtimes|build/native)/.*[^/]$" <<< "$files" | sed "s/^/package:   /"
fi

# The opt-in Android kernel compiler (#1114): Slang built for bionic, nothing else in runtimes/.
shopt -s nullglob
slang_archives=("$packages"/sharplight-c-*-linux-bionic-*-slang)
shopt -u nullglob
if [[ $require_slang == true || ${#slang_archives[@]} -gt 0 ]]; then
  dotnet pack packaging/c-api/Sharplight.Native.KernelCompiler.Android.Package.csproj "${args[@]}" || missing=1
  compiler=$(ls "$out"/Sharplight.Native.KernelCompiler.Android.*.nupkg 2>/dev/null | head -1 || true)
  if [[ -z $compiler ]]; then
    echo "package: no Sharplight.Native.KernelCompiler.Android package"
    missing=1
  else
    echo "package: $(basename "$compiler") ($(du -h "$compiler" | cut -f1))"
    if [[ -n $version && $(basename "$compiler") != "Sharplight.Native.KernelCompiler.Android.$version.nupkg" ]]; then
      echo "package: expected Sharplight.Native.KernelCompiler.Android.$version.nupkg"
      missing=1
    fi
    native=$(unzip -Z1 "$compiler" | grep "^runtimes/.*[^/]$" | sort | tr '\n' ' ')
    expected="runtimes/linux-bionic-arm64/native/libslang-compiler.so runtimes/linux-bionic-x64/native/libslang-compiler.so "
    [[ "$native" == "$expected" ]] || { echo "package: $(basename "$compiler") runtimes/ holds '$native', expected '$expected'"; missing=1; }
    echo "$native" | tr ' ' '\n' | grep . | sed "s/^/package:   /"
  fi
fi
exit $missing
