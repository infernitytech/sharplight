#!/usr/bin/env bash
# WebAssembly check (docs/native-aot.md "WebAssembly", #2092): publishes tools/wasm-check/Sharplight.WasmCheck for browser-wasm (Mono
# runtime, trimmed; WASM_AOT=1 compiles it ahead of time to WebAssembly, several minutes), fails on any trim warning, runs it under Node
# with MODEL (a GGUF chat model, copied into the runtime's in-memory file system) on the CPU provider and compares its greedy token ids
# with the same program on the host (Sharplight.WasmCheck.Host). Usage: run.sh MODEL [MAX_TOKENS]. Needs the wasm-tools workload
# (`dotnet workload install wasm-tools`); Node from PATH, NODE=<path>, or the Node the workload's Emscripten pack ships.
# WASM_THREADS=N (#2125) builds the multithreaded runtime instead (WasmEnableThreads; it refuses Node and needs SharedArrayBuffer) and runs
# it in headless Chrome (CHROME=<path>, else google-chrome / chromium from PATH) through browser-run.mjs, with navigator.hardwareConcurrency
# and the CPU device's threads set to N. WASM_PROMPT_REPEAT=K puts K filler sentences before the prompt (prefill measurements).
set -euo pipefail
cd "$(dirname "$0")/../.."
model="${1:?usage: run.sh MODEL [MAX_TOKENS]}"
tokens="${2:-16}"
model="$(cd "$(dirname "$model")" && pwd)/$(basename "$model")"
if ! dotnet workload list | grep -c '^wasm-tools ' > /dev/null; then
    echo "wasm-check: the wasm-tools workload is missing: dotnet workload install wasm-tools" >&2
    exit 1
fi
node="${NODE:-$(command -v node || true)}"
if [[ -z "$node" ]]; then
    node="$(ls -d "$(dirname "$(readlink -f "$(command -v dotnet)")")"/packs/Microsoft.NET.Runtime.Emscripten.*.Node.*/*/tools/bin/node 2>/dev/null | tail -1 || true)"
fi
[[ -x "$node" ]] || { echo "wasm-check: no Node found (set NODE)" >&2; exit 1; }
out="${WASM_CHECK_OUT:-$(mktemp -d)}"
mkdir -p "$out"
[[ -n "${WASM_CHECK_OUT:-}" ]] || trap 'rm -rf "$out"' EXIT
aot=false
if [[ "${WASM_AOT:-0}" == 1 ]]; then aot=true; fi
threads="${WASM_THREADS:-0}"
repeat="${WASM_PROMPT_REPEAT:-0}"
mt=false
if [[ "$threads" -gt 0 ]]; then mt=true; fi
log="$out/publish.log"
dotnet publish tools/wasm-check/Sharplight.WasmCheck -c Release -p:RunAOTCompilation=$aot -p:WasmEnableThreads=$mt -o "$out/wasm" > "$log" 2>&1 || { cat "$log"; exit 1; }
warnings="$(grep -E 'warning IL[0-9]+' "$log" | sed -E 's/ \[[^]]*\]$//' | sort -u || true)"
if [[ -n "$warnings" ]]; then
    echo "$warnings"
    echo "wasm-check: $(echo "$warnings" | wc -l) trim warning(s)" >&2
    exit 1
fi
cp tools/wasm-check/Sharplight.WasmCheck/main.mjs tools/wasm-check/Sharplight.WasmCheck/browser.* "$out/wasm/wwwroot/"
echo "wasm-check: $(du -sh "$out/wasm/wwwroot/_framework" | cut -f1) in _framework (AOT $aot, threads $mt), Node $("$node" --version)"
if [[ "$mt" == true ]]; then
    HARDWARE_CONCURRENCY="$threads" "$node" tools/wasm-check/browser-run.mjs "$out/wasm/wwwroot" "$model" "$tokens" "$threads" "$repeat" | tee "$out/wasm.txt"
    [[ "${PIPESTATUS[0]}" == 0 ]] || { echo "wasm-check: FAIL, the browser run failed" >&2; exit 1; }
else
    (cd "$out/wasm/wwwroot" && "$node" main.mjs "$model" "$tokens" 0 "$repeat") | tee "$out/wasm.txt"
fi
dotnet build tools/wasm-check/Sharplight.WasmCheck.Host -c Release -o "$out/host" > "$out/host.log" 2>&1 || { cat "$out/host.log"; exit 1; }
# The kernels the WebAssembly build runs: the 128-bit tier (SIMD128 is its only vector width) with the fused integer dots of the sdot
# forms (#2124; browser-wasm takes the i32x4.dot_i16x8_s form, the host the SSSE3 emulation, which gives the same bits). .NET 11 ignores
# DOTNET_EnableSSSE3=0 (x86-64-v2 is its baseline), so the host can't run the WebAssembly form itself; INT_DOT_MAX_ROWS=4 is that form's
# row limit of the int-dot rows (MatMulOp.IntDotMaxRows).
SHARPLIGHT_CPU_ISA=v128 SHARPLIGHT_CPU_INT_DOT_EMULATE_SDOT=1 SHARPLIGHT_CPU_INT_DOT_MAX_ROWS=4 dotnet "$out/host/Sharplight.WasmCheck.Host.dll" "$model" "$tokens" 0 "$repeat" | tee "$out/host.txt"
wasm_ids="$(grep '^wasm-check: ids:' "$out/wasm.txt")"
host_ids="$(grep '^wasm-check: ids:' "$out/host.txt")"
if [[ "$wasm_ids" != "$host_ids" ]]; then
    echo "wasm-check: FAIL, browser-wasm and host token ids differ" >&2
    exit 1
fi
echo "wasm-check: browser-wasm and host generate the same $tokens tokens"
