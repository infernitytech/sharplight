#!/usr/bin/env bash
# WGSL check in Chrome (#2146, docs/notes/webgpu.md "Browser"): runs every *.wgsl file of DIR through Tint (Dawn's WGSL compiler, the one
# Chrome / Edge use) in headless Chrome and prints its errors — WGSL's uniformity analysis included, which naga (wgpu-native) does not
# enforce. Only shader modules are created (createShaderModule + getCompilationInfo), so no kernel is compiled for the adapter.
# The files get what WebGpuKernelSource adds for a device with the standard `subgroups` feature: the `// sharplight-` header lines
# dropped, `diagnostic(off, subgroup_uniformity);` after the enable lines.
# Dump the WGSL of a model or a test with SHARPLIGHT_DUMP_KERNELS=<dir> (SlangCompiler writes <kernel>_<entry>_<key>.wgsl), e.g.
#   SHARPLIGHT_DUMP_KERNELS=$dir dotnet <host>/Sharplight.WebGpuBrowser.Host.dll prepare MODEL.gguf profile.json out.slm
# Usage: check-wgsl.sh DIR      exit code 0 when every file passes
#   CHROME=<binary>   Chrome / Chrome for Testing (see run.sh); SwiftShader adapter unless GPU=1
set -euo pipefail
dir="$(cd "${1:?usage: check-wgsl.sh DIR}" && pwd)"
here="$(cd "$(dirname "$0")" && pwd)"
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
[[ -n "$chrome" ]] || { echo "check-wgsl: no Chrome found (set CHROME)" >&2; exit 1; }
out="$(mktemp -d)"
server=""
browser=""
cleanup() {
    [[ -z "$browser" ]] || { kill "$browser" 2> /dev/null; wait "$browser" 2> /dev/null; } || true
    [[ -z "$server" ]] || { kill "$server" 2> /dev/null; wait "$server" 2> /dev/null; } || true
    rm -rf "$out"
}
trap cleanup EXIT

mkdir -p "$out/root/wgsl"
cp "$here/tint/index.html" "$here/tint/tint.js" "$out/root/"
python3 - "$dir" "$out/root" <<'PY'
import json, os, sys
src, root = sys.argv[1], sys.argv[2]
names = sorted(n for n in os.listdir(src) if n.endswith('.wgsl'))
for name in names:
    with open(os.path.join(src, name), encoding='utf-8') as f:
        lines = [l for l in f.read().split('\n') if not l.startswith('// sharplight-')]
    if any(l.strip() == 'enable subgroups;' for l in lines):
        at = 0
        for i, l in enumerate(lines):
            t = l.strip()
            if t.startswith(('enable ', 'requires ', 'diagnostic')):
                at = i + 1
            elif t and not t.startswith('//'):
                break
        lines.insert(at, 'diagnostic(off, subgroup_uniformity);')
    with open(os.path.join(root, 'wgsl', name), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
with open(os.path.join(root, 'list.json'), 'w') as f:
    json.dump(names, f)
print(f'check-wgsl: {len(names)} shaders')
PY

port="${PORT:-$((8900 + RANDOM % 900))}"
python3 "$here/serve.py" "$out/root" "$port" > "$out/serve.log" 2>&1 &
server=$!
sleep 1
adapter=(--use-webgpu-adapter=swiftshader --enable-unsafe-swiftshader)
if [[ "${GPU:-0}" == 1 ]]; then adapter=(); fi
sleep 1
# --enable-unsafe-webgpu: headless Chrome offers no adapter without it (GPU blocklist); it does not turn the uniformity analysis off
# (only a shader's `enable chromium_disable_uniformity_analysis;` would, and the files have none).
"$chrome" --headless=new --user-data-dir="$out/profile" --no-first-run --enable-unsafe-webgpu ${adapter[@]+"${adapter[@]}"} \
    "http://127.0.0.1:$port/index.html" > "$out/chrome.log" 2>&1 &
browser=$!
waited=0
until grep -c -E '^webgpu-browser: (done|error)' "$out/serve.log" > /dev/null; do
    if (( waited >= ${TIMEOUT:-600} )); then
        echo "check-wgsl: Chrome timed out" >&2
        break
    fi
    sleep 1
    waited=$((waited + 1))
done
grep -v '^webgpu-tint: ok ' "$out/serve.log" || true
grep -c '^webgpu-browser: done' "$out/serve.log" > /dev/null || exit 1
! grep -c '^webgpu-tint: FAIL ' "$out/serve.log" > /dev/null
