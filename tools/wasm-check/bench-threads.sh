#!/usr/bin/env bash
# Thread sweep of the multithreaded WebAssembly build (#2125, docs/benchmarks/2125.md): publishes Sharplight.WasmCheck with
# WasmEnableThreads (AOT unless WASM_AOT=0) once, then runs it in headless Chrome (browser-run.mjs) with navigator.hardwareConcurrency and
# the CPU device's threads at each count of THREADS (default "1 2 4 8"), RUNS times each (default 3), for decode (the plain prompt,
# MAX_TOKENS tokens) and prefill (WASM_PROMPT_REPEAT filler sentences, default 24, ~260 tokens, 1 token), and prints the
# "prefill ... decode ..." lines. Usage: bench-threads.sh MODEL [MAX_TOKENS]. WASM_CHECK_OUT keeps the build.
set -euo pipefail
cd "$(dirname "$0")/../.."
model="${1:?usage: bench-threads.sh MODEL [MAX_TOKENS]}"
tokens="${2:-64}"
model="$(cd "$(dirname "$model")" && pwd)/$(basename "$model")"
node="${NODE:-$(command -v node)}"
out="${WASM_CHECK_OUT:-$(mktemp -d)}"
mkdir -p "$out"
[[ -n "${WASM_CHECK_OUT:-}" ]] || trap 'rm -rf "$out"' EXIT
aot=true
if [[ "${WASM_AOT:-1}" == 0 ]]; then aot=false; fi
if [[ ! -f "$out/wasm/wwwroot/browser.html" || "${WASM_REBUILD:-1}" == 1 ]]; then
    dotnet publish tools/wasm-check/Sharplight.WasmCheck -c Release -p:RunAOTCompilation=$aot -p:WasmEnableThreads=true -o "$out/wasm" \
        > "$out/publish.log" 2>&1 || { cat "$out/publish.log"; exit 1; }
    cp tools/wasm-check/Sharplight.WasmCheck/browser.* "$out/wasm/wwwroot/"
fi
repeat="${WASM_PROMPT_REPEAT:-24}"
for threads in ${THREADS:-1 2 4 8}; do
    for run in $(seq "${RUNS:-3}"); do
        for mode in decode prefill; do
            if [[ "$mode" == decode ]]; then args=("$tokens" "$threads" 0); else args=(1 "$threads" "$repeat"); fi
            HARDWARE_CONCURRENCY="$threads" "$node" tools/wasm-check/browser-run.mjs "$out/wasm/wwwroot" "$model" "${args[@]}" > "$out/run.txt" 2>&1 \
                || { cat "$out/run.txt"; exit 1; }
            echo "threads $threads run $run $mode: $(grep '^wasm-check: prefill' "$out/run.txt" | sed 's/^wasm-check: //')" \
                "| $(grep '^wasm-check: page main thread: ' "$out/run.txt" | sed -E 's/^wasm-check: page main thread: (longest stall [0-9]+ ms).*/main thread \1/')"
        done
    done
done
