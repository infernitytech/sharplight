# #2408: counts the BF16 .scales / .biases values of an MLX affine checkpoint that are no exact f16 values, per tensor, fetching only those
# tensors from the Hub by HTTP range requests (retries on 429).   usage: python -I count_nonhalf_scales.py <repo id>   (needs numpy)
import json, struct, sys, urllib.request
import numpy as np
import time, urllib.error
def get(url, rng=None):
    for attempt in range(12):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {})
            return urllib.request.urlopen(req).read()
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500: raise
            time.sleep(min(300, 10 * 2 ** attempt))
    raise SystemExit("giving up")
repo = sys.argv[1]
base = f"https://huggingface.co/{repo}/resolve/main/"
try:
    files = sorted(set(json.loads(get(base + "model.safetensors.index.json"))["weight_map"].values()))
except Exception:
    files = ["model.safetensors"]
cfg = json.loads(get(base + "config.json")); print(repo, cfg.get("quantization"))
bad = []; total = 0; groups=0
for f in files:
    n = struct.unpack("<Q", get(base + f, (0, 7)))[0]
    hdr = json.loads(get(base + f, (8, 7 + n)))
    items = sorted(((t["data_offsets"][0], t["data_offsets"][1], name, t) for name, t in hdr.items() if name != "__metadata__"
                    and (name.endswith(".scales") or name.endswith(".biases"))))
    spans = []
    for a, b, name, t in items:
        if spans and spans[-1][1] == a and b - spans[-1][0] < 64 << 20: spans[-1][1] = b; spans[-1][2].append((a, b, name, t))
        else: spans.append([a, b, [(a, b, name, t)]])
    for sa, sb, members in spans:
      blob = get(base + f, (8 + n + sa, 8 + n + sb - 1))
      for a, b, name, t in members:
        if t["dtype"] != "BF16": print("dtype", name, t["dtype"]); continue
        raw = np.frombuffer(blob[a - sa:b - sa], dtype=np.uint16)
        x = (raw.astype(np.uint32) << 16).view(np.float32)
        h = x.astype(np.float16).astype(np.float32)
        nb = int(np.sum((h != x) & np.isfinite(x)))
        total += 1; groups += x.size
        if nb: bad.append((name, nb, x.size, float(np.min(np.abs(x[x != 0]))) if np.any(x != 0) else 0.0))
print(f"tensors {total}, values {groups}, tensors with non-f16 values {len(bad)}")
for r in bad: print("  ", r)
