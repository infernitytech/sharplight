#!/usr/bin/env bash
# WebGPU browser check (#2130, docs/notes/webgpu.md "Browser"): publishes tools/webgpu-browser/Sharplight.WebGpuBrowser for browser-wasm
# (Mono, emdawnwebgpu + JSPI through src/Sharplight.WebGpu/browser), reads the WebGPU device profile of headless Chrome, converts MODEL (a GGUF)
# to a package precompiled for that profile on the host (Slang does not run in WebAssembly), generates greedily in Chrome on the WebGPU
# device and compares the token ids with the CPU provider on the host (same prompt and options as WebGpuLlmTests), and the logits of
# the CPU's tokens teacher-forced on both sides (Host compare, WebGpuLlmTests' checks: logits within 1.0 per step, the CPU's token at
# most 0.1 below WebGPU's top; different ids only at such a near tie).
# Usage: run.sh MODEL [TOKENS]
#   CHROME=<binary>   Chrome / Chrome for Testing 137+ (WebGPU and JSPI); default: google-chrome / chromium from PATH, or the macOS app
#   GPU=1             use the real adapter instead of SwiftShader (Chrome's CPU WebGPU adapter, the default so no GPU is touched)
#   UNIFORMITY=off    turn Tint's uniformity analysis off (WebGpuProviderOptions.DisableUniformityAnalysis, which Chrome accepts only with
#                     --enable-unsafe-webgpu, passed here); default on, as end users' browsers run it: the kernels are uniform-provable (#2146)
#   TIMEOUT=<s>       seconds per Chrome run (default 1800)
#   TOGGLES="NAME=VALUE ..."  feature toggles for the .NET runtime in Chrome (environment variables of the page's runtime, e.g.
#                     SHARPLIGHT_WEBGPU_SWITCH_CHAINS=0 for an A/B; #2147)
#   WEBGPU_BROWSER_OUT=<dir>  keep the outputs there (default: a temporary folder)
set -euo pipefail
cd "$(dirname "$0")/../.."
model="${1:?usage: run.sh MODEL [TOKENS]}"
tokens="${2:-16}"
model="$(cd "$(dirname "$model")" && pwd)/$(basename "$model")"
if ! dotnet workload list | grep -c '^wasm-tools ' > /dev/null; then
    echo "webgpu-browser: the wasm-tools workload is missing: dotnet workload install wasm-tools" >&2
    exit 1
fi
chrome="${CHROME:-}"
if [[ -z "$chrome" ]]; then
    for candidate in google-chrome google-chrome-stable chromium chromium-browser \
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
        "/Applications/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"; do
        if command -v "$candidate" > /dev/null 2>&1 || [[ -x "$candidate" ]]; then
            chrome="$candidate"
            break
        fi
    done
fi
[[ -n "$chrome" ]] || { echo "webgpu-browser: no Chrome found (set CHROME)" >&2; exit 1; }
out="${WEBGPU_BROWSER_OUT:-$(mktemp -d)}"
mkdir -p "$out"
port="${PORT:-$((8900 + RANDOM % 900))}"
server=""
cleanup() {
    [[ -z "$server" ]] || kill "$server" 2> /dev/null || true
    [[ -n "${WEBGPU_BROWSER_OUT:-}" ]] || rm -rf "$out"
}
trap cleanup EXIT

echo "webgpu-browser: publishing (first build: copies the Emscripten cache and builds emdawnwebgpu)"
dotnet publish tools/webgpu-browser/Sharplight.WebGpuBrowser -c Release -o "$out/wasm" > "$out/publish.log" 2>&1 || { cat "$out/publish.log"; exit 1; }
dotnet build tools/webgpu-browser/Sharplight.WebGpuBrowser.Host -c Release -o "$out/host" > "$out/host.log" 2>&1 || { cat "$out/host.log"; exit 1; }
python3 tools/webgpu-browser/serve.py "$out/wasm/wwwroot" "$port" "$out" > "$out/serve.log" 2>&1 &
server=$!

adapter=(--use-webgpu-adapter=swiftshader --enable-unsafe-swiftshader)
if [[ "${GPU:-0}" == 1 ]]; then adapter=(); fi
# browse NAME QUERY: runs index.html?QUERY in headless Chrome until the page reports done / error; its lines go to $out/NAME.txt.
browse() {
    local name="$1" query="$2" lines
    lines=$(wc -l < "$out/serve.log")
    "$chrome" --headless=new --user-data-dir="$out/profile-$name" --no-first-run --disable-gpu-watchdog --enable-unsafe-webgpu \
        ${adapter[@]+"${adapter[@]}"} "http://127.0.0.1:$port/index.html?$query" > "$out/chrome-$name.log" 2>&1 &
    local browser=$! waited=0
    until tail -n +"$((lines + 1))" "$out/serve.log" | grep -c -E '^webgpu-browser: (done|error)' > /dev/null; do
        if (( waited >= ${TIMEOUT:-1800} )); then
            echo "webgpu-browser: Chrome timed out ($name)" >&2
            break
        fi
        sleep 1
        waited=$((waited + 1))
    done
    kill "$browser" 2> /dev/null || true
    wait "$browser" 2> /dev/null || true
    tail -n +"$((lines + 1))" "$out/serve.log" | tee "$out/$name.txt"
    grep -c '^webgpu-browser: done' "$out/$name.txt" > /dev/null
}

browse profile "mode=profile" || { echo "webgpu-browser: FAIL, no WebGPU device profile" >&2; exit 1; }
sed -n 's/^webgpu-browser: profile //p' "$out/profile.txt" > "$out/profile.json"
dotnet "$out/host/Sharplight.WebGpuBrowser.Host.dll" prepare "$model" "$out/profile.json" "$out/model.slm"
dotnet "$out/host/Sharplight.WebGpuBrowser.Host.dll" reference "$model" "$tokens" "$out/host-logits.bin" | tee "$out/host.txt"
host_ids="$(grep '^webgpu-browser: ids:' "$out/host.txt")"
forced="$(echo "${host_ids#webgpu-browser: ids: }" | tr ' ' '+')"
uniformity=""
if [[ "${UNIFORMITY:-on}" == off ]]; then uniformity="&uniformity=off"; fi
toggles=""
for toggle in ${TOGGLES:-}; do toggles+="&toggle=$toggle"; done
browse generate "mode=generate&model=model.slm&tokens=$tokens$uniformity$toggles&forced=$forced" || { echo "webgpu-browser: FAIL, generation in Chrome failed" >&2; exit 1; }
browser_ids="$(grep '^webgpu-browser: ids:' "$out/generate.txt")"
compare=0
dotnet "$out/host/Sharplight.WebGpuBrowser.Host.dll" compare "$out/host.txt" "$out/host-logits.bin" "$out/generate.txt" "$out/browser-logits.bin" \
    | tee "$out/compare.txt" || compare=1
if (( compare != 0 )); then
    echo "webgpu-browser: FAIL, WebGPU in Chrome and the host CPU disagree beyond a near tie or the tolerance (see the steps above)" >&2
    exit 1
fi
if [[ "$browser_ids" != "$host_ids" ]]; then
    echo "webgpu-browser: WebGPU in Chrome and the host CPU differ at a near tie (logits within tolerance)"
else
    echo "webgpu-browser: WebGPU in Chrome and the host CPU generate the same $tokens tokens"
fi
