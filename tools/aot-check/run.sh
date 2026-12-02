#!/usr/bin/env bash
# Publishes tools/aot-check as a NativeAOT executable (ILC analyses every library under src/), fails on any trim/AOT warning
# (IL2xxx/IL3xxx) and runs the executable's HTTP smoke test. run.sh MODEL [DEVICE...] also loads a chat model and queries it, once per
# device (default cpu; e.g. `run.sh model.gguf metal cpu`). Needs clang (or gcc: CPP_LINKER=gcc) and zlib. RID (default linux-x64)
# and AOT_CODESIGN (macOS, publish.sh) choose the target. See docs/native-aot.md.
set -euo pipefail
cd "$(dirname "$0")/../.."
source tools/aot-check/publish.sh
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
publish_aot tools/aot-check/Sharplight.AotCheck "$out/bin"
if [[ $# -le 2 ]]; then
    "$out/bin/Sharplight.AotCheck" "$@"
else
    model="$1"
    shift
    for device in "$@"; do
        echo "aot-check: $device"
        "$out/bin/Sharplight.AotCheck" "$model" "$device"
    done
fi
