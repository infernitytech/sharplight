#!/usr/bin/env bash
# Publishes the sharplight CLI (samples/Sharplight.Cli) with NativeAOT, fails on any trim/AOT warning (IL2xxx/IL3xxx) and starts it.
# With a model (cli.sh MODEL [serve arguments, e.g. --cpu]) it also traces a greedy completion on the CPU and runs `sharplight serve`
# with /health, /metrics and chat completions: plain, streamed and with a json_schema (PORT, default 18631). Needs clang (or gcc:
# CPP_LINKER=gcc) and zlib, with a model also curl and python3. See docs/native-aot.md.
set -euo pipefail
cd "$(dirname "$0")/../.."
source tools/aot-check/publish.sh
out="$(mktemp -d)"
server=""
trap 'if [[ -n "$server" ]]; then kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true; fi; rm -rf "$out"' EXIT
publish_aot samples/Sharplight.Cli "$out/bin" -p:PublishAot=true
sharplight="$out/bin/sharplight"
"$sharplight" --help > /dev/null
"$sharplight" serve --help > /dev/null
"$sharplight" --devices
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
    curl -fsS "$url/metrics" | grep -q '^sharplight_requests_submitted_total'
    # Structured output: constrained decoding makes even a tiny model's answer valid JSON of the schema.
    request="$(python3 -c 'import json, sys; print(json.dumps({"model": sys.argv[1], "max_tokens": 64, "temperature": 0,
        "messages": [{"role": "user", "content": "Name a large city."}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "city", "strict": True, "schema": {"type": "object",
            "properties": {"city": {"type": "string"}}, "required": ["city"], "additionalProperties": False}}}}))' "$name")"
    curl -fsS "$url/v1/chat/completions" -H 'Content-Type: application/json' -d "$request" | tee "$out/schema.json"
    echo
    python3 -c 'import json, sys; c = json.loads(json.load(open(sys.argv[1]))["choices"][0]["message"]["content"]); assert isinstance(c["city"], str)' "$out/schema.json"
fi
echo "aot-check: sharplight CLI passed"
