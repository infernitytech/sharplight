#!/usr/bin/env bash
# Packs the NuGet package Sharplight.Native from the seven c-api-<rid> archives of a c-api.yml run (docs/c-api.md "Distribution") and
# checks its files: every runtime's native/ folder, the Windows import libraries, the header, Android folders holding only the library.
#
#   packaging/c-api/pack-nuget.sh <folder with sharplight-c-*.tar.gz / .zip> <output folder> [package version]
#
# Without a version the package takes nbgv's (the c-api.yml `nuget` job); the nightly nuget.org prerelease (#1074) passes
# tools/prerelease-target.sh's 0.X.0-alpha.<height>, applied through -p:SharplightPackageVersion (Directory.Build.targets).
# Symbol archives and other files in the input folder (a .nupkg of the same run) are ignored. Set CAPI_REQUIRE_ALL_RUNTIMES=false for
# local checks with fewer runtimes (the file checks are skipped then).
set -euo pipefail

dist=${1:?archive folder}
out=${2:?output folder}
version=${3:-}
require_all=${CAPI_REQUIRE_ALL_RUNTIMES:-true}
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

pkg=$(ls "$out"/Sharplight.Native.*.nupkg | grep -v '\.symbols\.' | head -1)
echo "package: $(basename "$pkg") ($(du -h "$pkg" | cut -f1))"
if [[ -n $version && $(basename "$pkg") != "Sharplight.Native.$version.nupkg" ]]; then
  echo "package: expected Sharplight.Native.$version.nupkg"
  exit 1
fi
[[ $require_all == true ]] || exit 0

files=$(unzip -Z1 "$pkg")
missing=0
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
grep -E "^(runtimes|build/native)/.*[^/]$" <<< "$files" | sed "s/^/package:   /"
exit $missing
