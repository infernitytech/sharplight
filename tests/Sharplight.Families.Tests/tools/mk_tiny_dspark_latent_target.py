"""Tiny DSpark drafter for a latent_decoder target (#923): the tiny Mistral Large 4 target with a mistral4 DSpark drafter.

The tiny mistral4 DSpark drafter of #740 (tiny-random-dspark-mistral4-f32.gguf: hidden size 64, target layers [1, 3, 5], vanilla Markov head)
was made for the tiny Qwen3 target, whose vocabulary has 151936 tokens; the tiny Mistral Large 4 target of #877 / #927
(tiny-random-mistral-large4-native-f32.gguf) has the same hidden size, 8 layers, but 512 tokens. This copies the drafter with its Markov
rows (markov_w1 / markov_w2, one per token) cut to the target's vocabulary, so the pair runs as a target and its drafter
(`SpeculativeDecodingTests.DflashDrafter_OnLatentDecoderTarget_*`). Everything else (metadata, tensors) is copied as is.

Usage: mk_tiny_dspark_latent_target.py [DRAFTER_GGUF] [TARGET_GGUF] [OUT_GGUF]
Defaults: ~/models/gguf/tiny-random-dspark-mistral4-f32.gguf, ~/models/gguf/tiny-random-mistral-large4-native-f32.gguf,
~/models/gguf/tiny-random-dspark-mistral4-v512-f32.gguf. Needs numpy and gguf (llama.cpp's gguf-py).
"""

import os
import sys

import gguf
import numpy as np

HOME = os.path.expanduser("~")


def arg(i, default):
    """Command-line argument i; missing or empty = the default."""
    return sys.argv[i] if len(sys.argv) > i and sys.argv[i] else default


def vocab_size(reader):
    """Rows of the token embedding (the tokenizer's token count when the GGUF has no embedding)."""
    for t in reader.tensors:
        if t.name == "token_embd.weight":
            return int(t.shape[1])
    return len(reader.fields["tokenizer.ggml.tokens"].data)


def main():
    drafter_path = arg(1, os.path.join(HOME, "models/gguf/tiny-random-dspark-mistral4-f32.gguf"))
    target_path = arg(2, os.path.join(HOME, "models/gguf/tiny-random-mistral-large4-native-f32.gguf"))
    out_path = arg(3, os.path.join(HOME, "models/gguf/tiny-random-dspark-mistral4-v512-f32.gguf"))
    drafter = gguf.GGUFReader(drafter_path)
    n_vocab = vocab_size(gguf.GGUFReader(target_path))
    arch = drafter.fields["general.architecture"].contents()
    writer = gguf.GGUFWriter(out_path, arch)
    for name, field in drafter.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture":
            continue
        value = field.contents()
        vtype = field.types[0]
        if vtype == gguf.GGUFValueType.ARRAY:
            writer.add_key_value(name, value, vtype, sub_type=field.types[-1])
        else:
            writer.add_key_value(name, value, vtype)

    for t in drafter.tensors:
        data = np.array(t.data)
        if t.name in ("markov_w1.weight", "markov_w2.weight"):
            # numpy shape [rows, rank]: one row per token
            data = np.ascontiguousarray(data[:n_vocab])
        writer.add_tensor(t.name, data, raw_dtype=t.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"{out_path}: Markov rows cut to {n_vocab}")


if __name__ == "__main__":
    main()
