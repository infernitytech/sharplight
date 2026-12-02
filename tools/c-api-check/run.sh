#!/usr/bin/env bash
# Publishes the C API library (src/Sharplight.Native) with NativeAOT, fails on any trim/AOT warning (IL2xxx/IL3xxx), builds smoke.c
# against its header and runs it. The host executable lies in another folder than the library, and the environment points Sharplight
# at folders the engine must not touch. Needs gcc (CC), clang (or CPP_LINKER=gcc) and zlib. See docs/c-api.md.
# Plan-fit and a failing load run on a GGUF header fixture of the repository. SHARPLIGHT_SMOKE_MODEL=<small GGUF chat model> also
# prepares, loads, cancels and unloads it, on SHARPLIGHT_SMOKE_DEVICE (default auto).
set -euo pipefail
cd "$(dirname "$0")/../.."
source tools/aot-check/publish.sh
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
publish_aot src/Sharplight.Native "$out/lib"
mkdir "$out/host" "$out/home"
header="$(realpath tests/Sharplight.Import.Gguf.Tests/Fixtures/Llama-3.2-1B-Instruct-Q4_0_4_4.header.gguf)"
"${CC:-gcc}" -std=c11 -Wall -Wextra -Werror -pedantic -I"$out/lib/include" tools/c-api-check/smoke.c -o "$out/host/smoke" \
    "$out/lib/libSharplight.Native.so" -Wl,-rpath,"$out/lib" -pthread
(cd "$out/host" && env -u XDG_CONFIG_HOME -u XDG_CACHE_HOME -u XDG_DATA_HOME HOME="$out/home" SHARPLIGHT_HOME="$out/env-home" SHARPLIGHT_COMPILATION_CACHE="$out/env-cache" \
    ./smoke "$out/störage" "$header" ${SHARPLIGHT_SMOKE_MODEL:+"$(realpath "$SHARPLIGHT_SMOKE_MODEL")"} ${SHARPLIGHT_SMOKE_DEVICE:+"$SHARPLIGHT_SMOKE_DEVICE"} 2> "$out/stderr.txt") || { cat "$out/stderr.txt" >&2; exit 1; }
if [[ -s "$out/stderr.txt" ]]; then
    echo "c-api-check: something wrote to stderr:" >&2
    cat "$out/stderr.txt" >&2
    exit 1
fi
for untouched in "$out/env-home" "$out/env-cache" "$out/home/.config/sharplight" "$out/home/.cache/sharplight" "$out/home/.local/share/sharplight"; do
    if [[ -e "$untouched" ]]; then
        echo "c-api-check: the engine wrote to $untouched" >&2
        exit 1
    fi
done
# The exports are exactly the functions of the header.
diff <(grep -oE '\bsharplight_[a-z_]+\(' src/Sharplight.Native/include/sharplight.h | tr -d '(' | sort -u | grep -vE '^sharplight_device_at$') \
    <(nm -D --defined-only "$out/lib/libSharplight.Native.so" | awk '{sub(/@.*/, "", $3); print $3}' | grep '^sharplight_' | sort -u)
echo "c-api-check: passed"
