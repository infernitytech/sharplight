#!/usr/bin/env python3
"""#2825: max_ctx.py reads a checkpoint's trained context (config.json or GGUF metadata) for run.sh's CTXS entry "max", and
table.py labels such a point.
run: python3 bench/s1292/test_max_ctx.py"""
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import max_ctx  # noqa: E402
import table  # noqa: E402


def gguf_string(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, arch, ctx):
    kvs = [
        gguf_string("general.architecture") + struct.pack("<I", 8) + gguf_string(arch),
        # a string array and a float array before the key, as tokenizer metadata in real files
        gguf_string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + gguf_string("a") + gguf_string("bc"),
        gguf_string("tokenizer.ggml.scores") + struct.pack("<IIQ", 9, 6, 3) + struct.pack("<3f", 0.0, 1.0, 2.0),
        gguf_string(f"{arch}.context_length") + struct.pack("<II", 4, ctx),
        gguf_string(f"{arch}.block_count") + struct.pack("<I", 4) + struct.pack("<I", 42),
    ]
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs))


class MaxCtxTests(unittest.TestCase):
    def test_multimodal_config_reads_text_config(self):
        with tempfile.TemporaryDirectory() as d:
            json.dump({"max_position_embeddings": 4096, "text_config": {"max_position_embeddings": 131072}},
                      open(os.path.join(d, "config.json"), "w"))
            self.assertEqual(max_ctx.max_ctx(d), 131072)

    def test_flat_config(self):
        with tempfile.TemporaryDirectory() as d:
            json.dump({"max_position_embeddings": 262144, "rope_scaling": {"type": "yarn", "factor": 4.0}},
                      open(os.path.join(d, "config.json"), "w"))
            self.assertEqual(max_ctx.max_ctx(d), 262144)  # the trained context, not the YaRN-extended one

    def test_gguf_context_length(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.gguf"); write_gguf(p, "gemma4", 131072)
            self.assertEqual(max_ctx.max_ctx(p), 131072)

    def test_cli_subtracts_reserve_and_fails_without_limit(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.gguf"); write_gguf(p, "qwen4exp", 262144)
            out = subprocess.run([sys.executable, "-I", os.path.join(HERE, "max_ctx.py"), p, "128"], capture_output=True, text=True)
            self.assertEqual(out.stdout.strip(), "262016")
            json.dump({"hidden_size": 8}, open(os.path.join(d, "config.json"), "w"))
            out = subprocess.run([sys.executable, "-I", os.path.join(HERE, "max_ctx.py"), d, "128"], capture_output=True, text=True)
            self.assertEqual(out.returncode, 1)

    def test_label(self):
        self.assertEqual(table.ctx_label(512), "512")
        self.assertEqual(table.ctx_label(32768), "32K")
        self.assertEqual(table.ctx_label(130944), "128K-128")
        self.assertEqual(table.ctx_label(1000), "1000")


if __name__ == "__main__":
    unittest.main()
