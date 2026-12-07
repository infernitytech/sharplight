#!/usr/bin/env bash
# Browser sample check (docs/web.md, #2126): publishes samples/Sharplight.WebSample for browser-wasm (Mono interpreter, trimmed, the runtime
# relinked for 4 GiB of memory; WASM_AOT=1 compiles it ahead of time, several minutes), fails on any trim warning, then runs
# browser-test.py in headless Chromium with MODEL (a GGUF chat model that answers "What is the capital of France?" with Paris, such as
# SmolLM2-135M-Instruct Q8_0). Usage: run.sh MODEL. Needs the wasm-tools workload; PYTHON = a Python with playwright (default python3),
# CHROMIUM = a Chromium / chrome-headless-shell binary (default: Playwright's own). WEB_SAMPLE_OUT keeps the publish output.
set -euo pipefail
cd "$(dirname "$0")/../../.."
model="${1:?usage: run.sh MODEL}"
model="$(cd "$(dirname "$model")" && pwd)/$(basename "$model")"
if ! dotnet workload list | grep -c '^wasm-tools ' > /dev/null; then
    echo "web-sample: the wasm-tools workload is missing: dotnet workload install wasm-tools" >&2
    exit 1
fi
out="${WEB_SAMPLE_OUT:-$(mktemp -d)}"
mkdir -p "$out"
[[ -n "${WEB_SAMPLE_OUT:-}" ]] || trap 'rm -rf "$out"' EXIT
aot=false
if [[ "${WASM_AOT:-0}" == 1 ]]; then aot=true; fi
log="$out/publish.log"
dotnet publish samples/Sharplight.WebSample -c Release -p:RunAOTCompilation=$aot -o "$out/publish" > "$log" 2>&1 || { cat "$log"; exit 1; }
warnings="$(grep -E 'warning (IL[0-9]+|CS[0-9]+)' "$log" | sed -E 's/ \[[^]]*\]$//' | sort -u || true)"
if [[ -n "$warnings" ]]; then
    echo "$warnings"
    echo "web-sample: $(echo "$warnings" | wc -l) warning(s)" >&2
    exit 1
fi
echo "web-sample: $(du -sh "$out/publish/wwwroot/_framework" | cut -f1) in _framework (AOT $aot)"
args=()
if [[ -n "${CHROMIUM:-}" ]]; then args+=(--chromium "$CHROMIUM"); fi
"${PYTHON:-python3}" samples/Sharplight.WebSample/test/browser-test.py "$out/publish/wwwroot" "$model" "${args[@]}"
