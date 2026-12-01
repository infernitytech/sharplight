"""Fetch only the vision_tower / mm_projector tensors of a sharded Hugging Face safetensors checkpoint through HTTP range requests (issue #169:
Kimi K3.1-Pro's tower is ~0.9 GB of a ~600 GB release, in its last two shards). Writes them, dtype and bytes as stored, to one model.safetensors;
copy config.json / preprocessor_config.json next to it and run llama.cpp's `convert_hf_to_gguf.py <dir> --mmproj` on the directory.

    python -I fetch_hf_vision_tensors.py <repo> <out model.safetensors> <local model.safetensors.index.json> [prefixes, default vision_tower,mm_projector; Hy4-flash: vit.]
"""
import json, struct, sys, requests
repo, out, index = sys.argv[1], sys.argv[2], sys.argv[3]
prefixes = tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else ("vision_tower", "mm_projector")
wm = json.load(open(index))["weight_map"]
shards = sorted({s for k, s in wm.items() if k.startswith(prefixes)})
sess = requests.Session()
def get(url, a, b):
    r = sess.get(url, headers={"Range": f"bytes={a}-{b-1}"}, allow_redirects=True, timeout=600)
    r.raise_for_status(); assert len(r.content) == b - a, (len(r.content), b - a); return r.content
tensors = []
for s in shards:
    url = f"https://huggingface.co/{repo}/resolve/main/{s}"
    n = struct.unpack("<Q", get(url, 0, 8))[0]
    hdr = json.loads(get(url, 8, 8 + n))
    sel = sorted(((k, v) for k, v in hdr.items() if k.startswith(prefixes)), key=lambda kv: kv[1]["data_offsets"][0])
    a, b = sel[0][1]["data_offsets"][0], sel[-1][1]["data_offsets"][1]
    print(s, len(sel), "tensors", (b - a) / 1e6, "MB", flush=True)
    blob = get(url, 8 + n + a, 8 + n + b)
    for k, v in sel:
        o0, o1 = v["data_offsets"]
        tensors.append((k, v["dtype"], v["shape"], blob[o0 - a:o1 - a]))
header, off = {}, 0
for k, dt, sh, data in tensors:
    header[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(data)]}; off += len(data)
h = json.dumps(header).encode(); h += b" " * ((8 - len(h) % 8) % 8)
with open(out, "wb") as f:
    f.write(struct.pack("<Q", len(h))); f.write(h)
    for t in tensors: f.write(t[3])
print("wrote", out, len(tensors), set(t[1] for t in tensors))
