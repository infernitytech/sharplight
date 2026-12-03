"""Builds the MiniCPM-o 2.6 TTS folder the engine opens (MiniCpmoChatTtsImporter) from openbmb/MiniCPM-o-2_6 on the Hugging Face Hub, without
downloading the 16 GB checkpoint: the tts.* tensors are read with HTTP range requests from the shard that holds them.

Usage:
    python -I fetch_minicpmo26_tts.py <out folder> [--revision main]

Writes <out>/config.json, <out>/model.safetensors (the tts.* tensors as stored, bf16; about 0.5 GB), <out>/assets/Vocos.pt and
<out>/assets/chattts_tokenizer/{tokenizer.json,tokenizer_config.json,special_tokens_map.json}. Standard library only.
"""
import argparse
import json
import os
import struct
import urllib.request

REPO = "https://huggingface.co/openbmb/MiniCPM-o-2_6/resolve/{rev}/{path}"


def fetch(url, start=None, end=None):
    headers = {} if start is None else {"Range": f"bytes={start}-{end - 1}"}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--revision", default="main")
    args = ap.parse_args()
    url = lambda path: REPO.format(rev=args.revision, path=path)
    os.makedirs(os.path.join(args.out, "assets", "chattts_tokenizer"), exist_ok=True)
    for path in ["config.json", "assets/Vocos.pt"] + [f"assets/chattts_tokenizer/{n}" for n in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")]:
        with open(os.path.join(args.out, path), "wb") as f:
            f.write(fetch(url(path)))

    index = json.loads(fetch(url("model.safetensors.index.json")))["weight_map"]
    shards = sorted({v for k, v in index.items() if k.startswith("tts.")})
    out, blobs, offset = {}, [], 0
    for shard in shards:
        n = struct.unpack("<Q", fetch(url(shard), 0, 8))[0]
        header = json.loads(fetch(url(shard), 8, 8 + n))
        base = 8 + n
        for name in sorted(k for k in header if k.startswith("tts.")):
            entry = header[name]
            a, b = entry["data_offsets"]
            data = fetch(url(shard), base + a, base + b)
            assert len(data) == b - a, name
            out[name] = {"dtype": entry["dtype"], "shape": entry["shape"], "data_offsets": [offset, offset + len(data)]}
            blobs.append(data)
            offset += len(data)

    header = json.dumps(out).encode()
    header += b" " * ((8 - len(header) % 8) % 8)
    with open(os.path.join(args.out, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        for data in blobs:
            f.write(data)
    print(f"{len(out)} tensors, {offset} bytes")


if __name__ == "__main__":
    main()
