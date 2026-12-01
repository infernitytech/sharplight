#!/usr/bin/env bash
# Publishes tools/aot-check as a NativeAOT executable (ILC analyses every library under src/), fails on any trim/AOT warning
# (IL2xxx/IL3xxx) and runs the executable's HTTP smoke test; arguments go to it (MODEL [DEVICE]: also load and query a chat model). Needs clang (or gcc: CPP_LINKER=gcc) and zlib. See docs/native-aot.md.
set -euo pipefail
cd "$(dirname "$0")/../.."
source tools/aot-check/publish.sh
out="$(mktemp -d)"
publish_aot tools/aot-check/Sharplight.AotCheck "$out/bin"
"$out/bin/Sharplight.AotCheck" "$@"
