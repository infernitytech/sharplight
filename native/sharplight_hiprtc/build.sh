#!/usr/bin/env bash
# Builds sharplight-hiprtc, the hiprtc compile worker of the HIP provider (#2399; src/sharplight_hiprtc.c, one C file, no ROCm needed:
# it loads libhiprtc with dlopen at run time).
#   build.sh [linux-x64|linux-arm64]
# Only Linux hosts build (their own architecture); elsewhere the script does nothing and the provider compiles in process.
# Environment: CC (default cc), SLHIPRTC_OUT (output root, default native/sharplight_hiprtc/out); the worker goes to
# $SLHIPRTC_OUT/<rid>/sharplight-hiprtc.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out_root="${SLHIPRTC_OUT:-$here/out}"
case "$(uname -s)/$(uname -m)" in
    Linux/x86_64) host_rid=linux-x64 ;;
    Linux/aarch64) host_rid=linux-arm64 ;;
    *) host_rid="" ;;
esac
rid="${1:-$host_rid}"
if [ -z "$host_rid" ] || [ "$rid" != "$host_rid" ]; then
    echo "sharplight_hiprtc: nothing to build for ${rid:-this host} on $(uname -s)/$(uname -m) (Linux hosts build their own worker)"
    exit 0
fi

out="$out_root/$rid"
mkdir -p "$out"
"${CC:-cc}" -std=c11 -O2 -Wall -Wextra -Werror -o "$out/sharplight-hiprtc.tmp" "$here/src/sharplight_hiprtc.c" -ldl
mv -f "$out/sharplight-hiprtc.tmp" "$out/sharplight-hiprtc"
echo "sharplight_hiprtc: $out/sharplight-hiprtc"
