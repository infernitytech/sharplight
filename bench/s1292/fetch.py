#!/usr/bin/env python3
"""Download one checkpoint of the #1292 manifest (bench/s1292/models.tsv) from huggingface.co, standard library only.

usage: fetch.py <repo> <file|-> <dest dir>
  GGUF rows (<file> given): <dest>/<file>; prints that path. A split GGUF (<file> = <stem>-00001-of-0000N.gguf) downloads every
  shard of it; the printed path is the first shard, which llama.cpp and Sharplight open (#2330).
  hf / mlx rows (<file> = -): every config / tokenizer / *.safetensors file of the repo into <dest>/; prints <dest>.
  Image / audio projector files (mmproj*) and other GGUFs of a safetensors repo are skipped. Files whose size already matches
  are not downloaded again. HF_TOKEN (optional) is sent as a bearer token for gated repos."""
import json
import os
import re
import sys
import urllib.request

KEEP_SUFFIXES = (".json", ".safetensors", ".model", ".txt", ".jinja", ".tiktoken")


def request(url):
    req = urllib.request.Request(url, headers={"User-Agent": "sharplight-bench"})
    tok = os.environ.get("HF_TOKEN")
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    return urllib.request.urlopen(req, timeout=60)


def download(repo, name, size, dest):
    path = os.path.join(dest, name)
    if size and os.path.exists(path) and os.path.getsize(path) == size:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    print(f"fetch {repo}/{name} ({(size or 0) / 1e9:.2f} GB)", file=sys.stderr, flush=True)
    with request(f"https://huggingface.co/{repo}/resolve/main/{name}") as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            f.write(chunk)
    if size and os.path.getsize(tmp) != size:
        raise SystemExit(f"{name}: got {os.path.getsize(tmp)} bytes, expected {size}")
    os.replace(tmp, path)
    return path


SPLIT = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")


def shards(file, siblings):
    """The files of a split GGUF named by its first shard (<stem>-00001-of-0000N.gguf), else [file]."""
    m = SPLIT.match(file)
    if not m:
        return [file]
    stem, count = m.group(1), int(m.group(3))
    names = [f"{stem}-{i:05d}-of-{count:05d}.gguf" for i in range(1, count + 1)]
    missing = [n for n in names if n not in siblings]
    if missing:
        raise SystemExit(f"split GGUF {file}: shards missing in the repo: {', '.join(missing)}")
    return names


def main():
    repo, file, dest = sys.argv[1:4]
    if repo.startswith("local/"):
        # made on this host, e.g. by bench/s1292/convert_e4b_nvfp4.sh (#1293): nothing to download
        path = os.path.join(dest, file) if file != "-" else dest
        if not os.path.exists(path):
            raise SystemExit(f"{path} is missing: {repo} is made locally (see bench/s1292/README.md)")
        print(path)
        return
    with request(f"https://huggingface.co/api/models/{repo}?blobs=true") as r:
        siblings = {s["rfilename"]: s.get("size") for s in json.load(r)["siblings"]}
    if file != "-":
        if file not in siblings:
            raise SystemExit(f"{repo} has no {file}")
        for shard in shards(file, siblings):
            download(repo, shard, siblings[shard], dest)
        print(os.path.join(dest, file))
        return
    for name, size in sorted(siblings.items()):
        base = os.path.basename(name)
        if base.startswith("mmproj") or not name.endswith(KEEP_SUFFIXES) or "/" in name and not name.startswith("tokenizer"):
            continue
        download(repo, name, size, dest)
    print(dest)


if __name__ == "__main__":
    main()
