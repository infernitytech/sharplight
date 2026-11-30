"""A one-layer deepseek2 text GGUF of Kimi K2.5's width (7168) for loading a real Kimi mmproj's tower alone (issue #169).

The engine (LatentDecoderAdapter checks the projector's output width) and libmtmd (mtmd_image_embeddings.c) both need a text model to load an
mmproj; no layer runs for the tower. The stub copies the tiny K2.5 text GGUF (vocabulary with the Kimi media tokens, MLA geometry, tokenizer) and
replaces its width by <hidden>: block 0 only (dense), random weights (seeded), all f32 (~60 MB).

    python mk_kimi_stub_text_gguf.py <llama.cpp source> <tiny-random-kimi-k25-vl-f32.gguf> <out.gguf> [<hidden, default 7168>]
"""
import os
import sys

import numpy as np

llama, source, out = sys.argv[1:4]
hidden = int(sys.argv[4]) if len(sys.argv) > 4 else 7168
sys.path.insert(0, os.path.join(llama, "gguf-py"))
import gguf  # noqa: E402

reader = gguf.GGUFReader(source)
arch = "deepseek2"
writer = gguf.GGUFWriter(out, arch)
for key, field in reader.fields.items():
    if key.startswith("GGUF.") or key == "general.architecture":
        continue
    value = field.contents()
    if key == f"{arch}.embedding_length":
        value = hidden
    elif key == f"{arch}.block_count":
        value = 1
    elif key == "general.name":
        value = "kimi-k25-stub-text"
    vtype = field.types[0]
    if vtype == gguf.GGUFValueType.ARRAY:
        writer.add_key_value(key, value, vtype, sub_type=field.types[-1])
    else:
        writer.add_key_value(key, value, vtype)

old = int(reader.fields[f"{arch}.embedding_length"].contents())
rng = np.random.default_rng(169)
for t in reader.tensors:
    if not (t.name.startswith("blk.0.") or not t.name.startswith("blk.")):
        continue
    # GGUF shapes are innermost first; the width is the input dimension of every projection out of the residual stream, the output dimension of
    # attn_output / ffn_down, and the whole shape of the norms. attn_output's input (heads × value length) can equal the old width, so it keeps it.
    shape = [int(d) for d in t.shape]
    if t.name.endswith("attn_output.weight"):
        shape = [shape[0], hidden]
    else:
        shape = [hidden if d == old else d for d in shape]
    if t.name.endswith("norm.weight"):
        data = np.ones(list(reversed(shape)), dtype=np.float32)
    else:
        data = (rng.standard_normal(list(reversed(shape))) * 0.02).astype(np.float32)
    writer.add_tensor(t.name, data)

writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
print(f"{out}: deepseek2, 1 layer, width {hidden}")
