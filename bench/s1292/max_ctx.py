#!/usr/bin/env python3
"""Largest context of a checkpoint (#2825), standard library only.

usage: max_ctx.py <checkpoint dir | .gguf file> [reserve]
  Prints the model's maximum context (its trained position count) minus <reserve> (default 0). bench/s1292/run.sh calls it with
  reserve 128 for the "max" entry of CTXS: s1251_matrix.sh sizes every engine's context as N + 128 (64 decode steps and margin),
  so the measured prompt N plus that room is exactly the model's maximum.
  - Directory (hf / mlx rows): config.json, max_position_embeddings (or max_sequence_length / seq_length / n_positions /
    max_seq_len), in text_config first for multimodal configs (Gemma 4). RoPE-scaling factors (YaRN) are not applied: the limit
    is the model's own context, not an extended one.
  - GGUF file: the "<general.architecture>.context_length" metadata key (first shard of a split GGUF).
Exit code 1 (and a message on stderr) when no limit is found."""
import json
import os
import struct
import sys

CONFIG_KEYS = ("max_position_embeddings", "max_sequence_length", "seq_length", "n_positions", "max_seq_len")

# GGUF metadata value types: id -> struct format of a scalar (8 = string, 9 = array are handled apart)
GGUF_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def from_config(path):
    with open(os.path.join(path, "config.json")) as f:
        cfg = json.load(f)
    for section in (cfg.get("text_config") or {}, cfg.get("llm_config") or {}, cfg):
        for k in CONFIG_KEYS:
            v = section.get(k)
            if isinstance(v, int) and v > 0:
                return v
    return None


def _read(f, fmt):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def _string(f):
    return f.read(_read(f, "<Q")).decode("utf-8", "replace")


def _value(f, t):
    if t in GGUF_SCALARS:
        return _read(f, GGUF_SCALARS[t])
    if t == 8:
        return _string(f)
    if t == 9:
        et = _read(f, "<I"); n = _read(f, "<Q")
        if et in GGUF_SCALARS:  # skip scalar arrays (token scores / types) without decoding them
            f.seek(n * struct.calcsize(GGUF_SCALARS[et]), 1)
            return None
        for _ in range(n):
            _value(f, et)
        return None
    raise ValueError(f"unknown GGUF value type {t}")


def gguf_metadata(path):
    """Scalar and string metadata of a GGUF file (arrays are skipped)."""
    meta = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        version = _read(f, "<I")
        if version < 2:
            raise ValueError(f"GGUF version {version} is not supported")
        _read(f, "<Q")  # tensor count
        for _ in range(_read(f, "<Q")):
            key = _string(f)
            meta[key] = _value(f, _read(f, "<I"))
    return meta


def from_gguf(path):
    meta = gguf_metadata(path)
    arch = meta.get("general.architecture")
    v = meta.get(f"{arch}.context_length") if arch else None
    return int(v) if v else None


def max_ctx(path):
    return from_config(path) if os.path.isdir(path) else from_gguf(path)


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    path = sys.argv[1]; reserve = int(sys.argv[2]) if len(sys.argv) == 3 else 0
    n = max_ctx(path)
    if not n:
        print(f"max_ctx.py: no context limit found in {path}", file=sys.stderr)
        sys.exit(1)
    print(n - reserve)


if __name__ == "__main__":
    main()
