#!/usr/bin/env python3
"""Reference rows of the trellis-quantized tables of an ExLlamaV3 (EXL3) checkpoint, from exllamav3's own codec (see docs/model-support.md).

  python -I tools/exl3-reference-tables.py <exllamav3 checkout> <model-dir> [<rows>]

exllamav3 stores token embeddings as X.trellis [vocab, G (1 + 16 K)] + X.signs F16 [G, 256] and hashed n-gram tables as X.trellis or
X.shard_i.trellis [rows, 1 + D K / 16] + X.head_bias F16 [heads, D] + X.head_offsets I64 [heads] (+ head_vocab_sizes / layer_multipliers);
both are rings of its `quant/exl3_lib/ngram_codec.py`. For the first <rows> (default 256) rows of every such tensor this decodes them with
that module's torch reference `dequant_rows` (loaded from the checkout by path; it needs only torch), exactly as exllamav3 does:
token embeddings group by group with their signs, trimmed to the config's hidden size (`Embedding` / `TableEmbedding.decode`), n-gram rows
with the bias of the head owning the row (`NGramEmbedding.fetch_rows`: searchsorted over head_offsets), then to f16. Writes
  X.weight / X.shard_i.weight  F16 [rows, width]
to <model-dir>/sharplight-reference/tables.safetensors. CPU only (torch CPU is enough).
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

checkout, model = Path(sys.argv[1]), Path(sys.argv[2])
count = int(sys.argv[3]) if len(sys.argv) > 3 else 256
spec = importlib.util.spec_from_file_location("ngram_codec", checkout / "exllamav3/modules/quant/exl3_lib/ngram_codec.py")
codec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(codec)
codebook = codec.mul1_codebook("cpu")

config = json.loads((model / "config.json").read_text())
text = config.get("text_config", config)
hidden = text.get("hidden_size", config.get("hidden_size"))

tensors = {}
for file in sorted(model.glob("*.safetensors")):
    with safe_open(file, "pt") as f:
        for name in f.keys():
            tensors[name] = (file, name)


def load(name):
    file, key = tensors[name]
    with safe_open(file, "pt") as f:
        return f.get_tensor(key)


out = {}
for name in sorted(tensors):
    if not name.endswith(".trellis"):
        continue
    module = name[:-len(".trellis")]
    shard = re.match(r"^(.+)\.shard_(\d+)$", module)
    table = shard.group(1) if shard else module
    if table + ".head_offsets" in tensors:
        trellis = load(name)
        bias = load(table + ".head_bias").float()
        offsets = load(table + ".head_offsets").long()
        dim = bias.shape[1]
        K = (trellis.shape[1] - 1) * 16 // dim
        first = int(shard.group(2)) * load(table + ".shard_0.trellis").shape[0] if shard else 0
        rows = trellis[:count]
        uids = torch.arange(first, first + rows.shape[0])
        heads = (torch.searchsorted(offsets, uids, right=True) - 1).clamp(0, offsets.shape[0] - 1)
        out[module + ".weight"] = codec.dequant_rows(rows, K, codebook, bias[heads]).half()
        print(f"{module}: n-gram rows {first}..{first + rows.shape[0] - 1}, D {dim}, K {K}")
    elif module + ".signs" in tensors:
        trellis = load(name)
        signs = load(module + ".signs")
        groups = signs.shape[0]
        K = (trellis.shape[1] // groups - 1) // 16
        rows = trellis[:count]
        U = rows.shape[0]
        # TableEmbedding.decode's CPU path
        dec = codec.dequant_rows(rows.reshape(U * groups, -1), K, codebook, signs=signs.repeat(U, 1)).half()
        out[module + ".weight"] = dec.view(U, -1)[:, :hidden].contiguous()
        print(f"{module}: embedding rows 0..{U - 1}, {groups} groups, K {K}, hidden {hidden}")

(model / "sharplight-reference").mkdir(exist_ok=True)
save_file(out, str(model / "sharplight-reference" / "tables.safetensors"))
