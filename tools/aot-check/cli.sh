#!/usr/bin/env bash
# Publishes the sharplight CLI (samples/Sharplight.Cli) with NativeAOT, fails on any trim/AOT warning (IL2xxx/IL3xxx) and starts it.
# With a model (cli.sh MODEL [serve arguments, e.g. --cpu]) it also traces a greedy completion on the CPU and runs `sharplight serve`
# with /health, /metrics and chat completions: plain, streamed and with a json_schema (PORT, default 18631). Needs clang (or gcc:
# CPP_LINKER=gcc) and zlib, with a model also curl and python3. See docs/native-aot.md.
# On linux-x64 / win-x64 it also publishes the AVX-512 companion (sharplight-avx512, a second ILC run) and checks which build the
# CPU provider runs: AVX-512 kernels exactly when /proc/cpuinfo lists the x86-64-v4 sets (AOT_AVX512_COMPANION=0 skips it).
set -euo pipefail
cd "$(dirname "$0")/../.."
source tools/aot-check/publish.sh
out="$(mktemp -d)"
server=""
trap 'if [[ -n "$server" ]]; then kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true; fi; rm -rf "$out"' EXIT
companion=0
case "${RID:-linux-x64}" in linux-x64|win-x64) companion="${AOT_AVX512_COMPANION:-1}" ;; esac
if [[ "$companion" == 1 ]]; then
    start=$SECONDS
    publish_aot samples/Sharplight.Cli "$out/bin" -p:PublishAot=true -p:SharplightAvx512Companion=true
    # The csproj's message times the second (x86-64-v4) publish; the rest of the total is restore, build and the v3 publish (#750).
    second="$(sed -nE 's/.*sharplight-avx512.*its publish took ([0-9]+) s.*/\1/p' "$out/bin.log" | head -n 1)"
    echo "aot-check: publish with the AVX-512 companion took $((SECONDS - start)) s, of which the x86-64-v4 publish ${second:-?} s"
else
    publish_aot samples/Sharplight.Cli "$out/bin" -p:PublishAot=true
fi
sharplight="$out/bin/sharplight"
"$sharplight" --help > /dev/null
"$sharplight" serve --help > /dev/null
"$sharplight" --devices
if [[ "$companion" == 1 ]]; then
    exe=""; [[ "${RID:-linux-x64}" == win-* ]] && exe=".exe"
    [[ -x "$out/bin/sharplight-avx512$exe" ]] || { echo "aot-check: sharplight-avx512$exe was not published" >&2; exit 1; }
    isa() { "$@" --devices | sed -nE 's/.*isa=([a-z0-9]+).*/\1/p' | head -n 1; }
    v3="$(SHARPLIGHT_AOT_COMPANION=0 isa "$sharplight")"
    v4="$(isa "$out/bin/sharplight-avx512$exe" 2>/dev/null || true)"
    chosen="$(isa "$sharplight")"
    avx512="no /proc/cpuinfo"
    if [[ -r /proc/cpuinfo ]]; then
        avx512="$(grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' | grep -cxE 'avx512(f|bw|cd|dq|vl)' || true)/5 AVX-512 sets in /proc/cpuinfo"
    fi
    echo "aot-check: CPU kernels x86-64-v3 build $v3, x86-64-v4 build ${v4:-(does not start here)}, sharplight runs $chosen ($avx512)"
    [[ "$v3" != avx512* ]] || { echo "aot-check: the x86-64-v3 build uses AVX-512 kernels" >&2; exit 1; }
    if [[ -r /proc/cpuinfo ]]; then
        # The kernel lists the AVX-512 sets only when it also enables their register state. Under MSYS / Git Bash (win-x64) Cygwin
        # emulates /proc/cpuinfo from CPUID; Windows enables the AVX-512 state wherever the CPU has it (the CLI asks
        # IsProcessorFeaturePresent there).
        want="$v3"
        if [[ "$avx512" == 5/5* ]]; then want="$v4"; fi
        [[ "$chosen" == "$want" ]] || { echo "aot-check: sharplight runs $chosen, expected $want" >&2; exit 1; }
    else
        [[ "$chosen" == "$v3" || "$chosen" == "$v4" ]] || { echo "aot-check: sharplight runs $chosen" >&2; exit 1; }
    fi
fi
if [[ $# -gt 0 ]]; then
    model="$1"
    shift
    "$sharplight" "$model" --cpu --chat -p "Say hi" -n 8 --trace "$out/trace.json"
    python3 -c 'import json, sys; t = json.load(open(sys.argv[1])); assert t["prompt"] and t["ids"] and len(t["gaps"]) == len(t["ids"]) and t["text"]' "$out/trace.json"

    url="http://127.0.0.1:${PORT:-18631}"
    "$sharplight" serve "$model" --listen "$url" "$@" 2> >(tee "$out/serve.log" >&2) &
    server=$!
    for ((i = 0; i < 300; i++)); do
        if curl -fsS "$url/v1/models" > "$out/models.json" 2>/dev/null; then break; fi
        kill -0 "$server" 2>/dev/null || { echo "aot-check: sharplight serve ended" >&2; exit 1; }
        sleep 1
    done
    name="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["data"][0]["id"])' "$out/models.json")"
    request="$(python3 -c 'import json, sys; print(json.dumps({"model": sys.argv[1], "max_tokens": 16, "messages": [{"role": "user", "content": "Say hi"}]}))' "$name")"
    curl -fsS "$url/v1/chat/completions" -H 'Content-Type: application/json' -d "$request" | tee "$out/chat.json"
    echo
    python3 -c 'import json, sys; assert json.load(open(sys.argv[1]))["usage"]["completion_tokens"] > 0' "$out/chat.json"
    curl -fsSN "$url/v1/chat/completions" -H 'Content-Type: application/json' -d "${request%\}}, \"stream\": true}" > "$out/stream.txt"
    grep -q '^data: \[DONE\]' "$out/stream.txt"
    curl -fsS "$url/health" > /dev/null
    curl -fsS "$url/metrics" | grep -c '^sharplight_requests_submitted_total' > /dev/null
    # Structured output: constrained decoding makes even a tiny model's answer valid JSON of the schema. Thinking is off, so a reasoning
    # model (Qwen3) doesn't spend max_tokens in reasoning_content before the constrained answer starts.
    request="$(python3 -c 'import json, sys; print(json.dumps({"model": sys.argv[1], "max_tokens": 64, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": "Name a large city."}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "city", "strict": True, "schema": {"type": "object",
            "properties": {"city": {"type": "string"}}, "required": ["city"], "additionalProperties": False}}}}))' "$name")"
    curl -fsS "$url/v1/chat/completions" -H 'Content-Type: application/json' -d "$request" | tee "$out/schema.json"
    echo
    python3 -c 'import json, sys; c = json.loads(json.load(open(sys.argv[1]))["choices"][0]["message"]["content"]); assert isinstance(c["city"], str)' "$out/schema.json"
fi
echo "aot-check: sharplight CLI passed"
