#!/usr/bin/env bash
# Downloads the pinned bashkit C ABI release archive (https://github.com/everruns/bashkit/releases) for this machine,
# checks its SHA-256 against the digest pinned here and puts the native library into native/<rid>/ next to this script.
# Usage: ./fetch-native.sh [rid]   (rid: linux-x64, linux-arm64, osx-x64, osx-arm64, win-x64; default: this machine)
set -euo pipefail
VERSION=v0.23.0
here="$(cd "$(dirname "$0")" && pwd)"
rid="${1:-}"
if [[ -z "$rid" ]]; then
  case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) rid=linux-x64 ;;
    Linux-aarch64) rid=linux-arm64 ;;
    Darwin-x86_64) rid=osx-x64 ;;
    Darwin-arm64) rid=osx-arm64 ;;
    *) echo "unsupported platform $(uname -s)-$(uname -m); pass a rid" >&2; exit 2 ;;
  esac
fi
case "$rid" in
  linux-x64)   target=x86_64-unknown-linux-gnu;  ext=tar.gz; lib=libbashkit.so;    sha=08c0abd93aaa211cbcf5391c13e7f559c3a041db097c6d2147068cecfab96377 ;;
  linux-arm64) target=aarch64-unknown-linux-gnu; ext=tar.gz; lib=libbashkit.so;    sha=33b7ff9d6527a43869c51c4b9ec37d2bde4c7a3b2775259a53b6255ae20d7e9f ;;
  osx-x64)     target=x86_64-apple-darwin;       ext=tar.gz; lib=libbashkit.dylib; sha=f6f4861ba04fe72149d06d13514c6958648f014998cbb5e0b9bb836ca4187291 ;;
  osx-arm64)   target=aarch64-apple-darwin;      ext=tar.gz; lib=libbashkit.dylib; sha=52b4932cfedbe55eefd9bd80f1ac6c087e83aa6b14e3d322e566031e5abc612b ;;
  win-x64)     target=x86_64-pc-windows-msvc;    ext=zip;    lib=bashkit.dll;      sha=c60ebaa13acf2cba6e6b1d7bae6bbf1393b899a324eb1bd925ccac68af53e0a1 ;;
  *) echo "unknown rid $rid" >&2; exit 2 ;;
esac
name="bashkit-capi-$target.$ext"
url="https://github.com/everruns/bashkit/releases/download/$VERSION/$name"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
curl -fsSL "$url" -o "$tmp/$name"
actual="$( (sha256sum "$tmp/$name" 2>/dev/null || shasum -a 256 "$tmp/$name") | cut -d' ' -f1)"
if [[ "$actual" != "$sha" ]]; then
  echo "SHA-256 mismatch for $name: expected $sha, got $actual" >&2
  exit 1
fi
mkdir -p "$tmp/x" "$here/native/$rid"
if [[ "$ext" == zip ]]; then unzip -q "$tmp/$name" -d "$tmp/x"; else tar xzf "$tmp/$name" -C "$tmp/x"; fi
cp "$(find "$tmp/x" -name "$lib" | head -1)" "$here/native/$rid/$lib"
cp "$(find "$tmp/x" -maxdepth 2 -name LICENSE | head -1)" "$here/native/$rid/LICENSE.bashkit"
echo "bashkit $VERSION ($rid) -> $here/native/$rid/$lib"
