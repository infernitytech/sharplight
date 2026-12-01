#!/usr/bin/env bash
# Publishes tools/aot-check as a NativeAOT executable (ILC analyses every library under src/), fails on any trim/AOT warning
# (IL2xxx/IL3xxx) and runs the executable's HTTP smoke test; arguments go to it (MODEL [DEVICE]: also load and query a chat model). Needs clang (or gcc: CPP_LINKER=gcc) and zlib. See docs/native-aot.md.
set -euo pipefail
cd "$(dirname "$0")/../.."
rid="${RID:-linux-x64}"
out="$(mktemp -d)"
log="$out/publish.log"
extra=()
if [[ -n "${CPP_LINKER:-}" ]]; then extra+=("-p:CppCompilerAndLinker=$CPP_LINKER"); fi
dotnet publish tools/aot-check/Sharplight.AotCheck -c Release -r "$rid" -o "$out/bin" "${extra[@]}" 2>&1 | tee "$log"
warnings="$(grep -E 'warning IL[0-9]+' "$log" | sed -E 's/ \[[^]]*\]$//' | sort -u || true)"
if [[ -n "$warnings" ]]; then
    echo "$warnings"
    echo "aot-check: $(echo "$warnings" | wc -l) trim/AOT warning(s)" >&2
    exit 1
fi
"$out/bin/Sharplight.AotCheck" "$@"
