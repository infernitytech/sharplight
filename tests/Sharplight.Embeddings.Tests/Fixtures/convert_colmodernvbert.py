"""Converts the sentence-transformers release of ColModernVBERT into a transformers `colmodernvbert` checkpoint (ColModernVBertForRetrieval layout).

    python convert_colmodernvbert.py SRC_DIR OUT_DIR

SRC_DIR is ModernVBERT/colmodernvbert-merged: config.json is the `modernvbert` model's, model.safetensors holds `model.*` and `custom_text_proj.*`
(the same projection is the Dense module `1_Dense`; checked). The tensors are renamed, not changed. Needs torch, safetensors and transformers 5
(ColModernVBertForRetrieval loads the result strictly).
"""
import json
import os
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file
from transformers import ColModernVBertForRetrieval

SRC, OUT = sys.argv[1:3]


def hf_name(name):
    if name.startswith("custom_text_proj."):
        return "embedding_proj_layer." + name[len("custom_text_proj."):]
    for prefix, replacement in (("model.vision_model.vision_model.", "vlm.vision_model."), ("model.", "vlm.")):
        if name.startswith(prefix):
            return replacement + name[len(prefix):]
    raise ValueError(name)


source = load_file(os.path.join(SRC, "model.safetensors"))
dense = load_file(os.path.join(SRC, "1_Dense", "model.safetensors"))
for part in ("weight", "bias"):
    assert torch.equal(source[f"custom_text_proj.{part}"], dense[f"linear.{part}"]), "the Dense module is not the checkpoint's projection"
vlm = json.load(open(os.path.join(SRC, "config.json")))
version = vlm.pop("transformers_version")
config = {"architectures": ["ColModernVBertForRetrieval"], "model_type": "colmodernvbert", "embedding_dim": dense["linear.weight"].shape[0],
          "dtype": "float32", "transformers_version": version, "vlm_config": vlm}
os.makedirs(OUT, exist_ok=True)
json.dump(config, open(os.path.join(OUT, "config.json"), "w"), indent=2)
save_file({hf_name(k): v.contiguous() for k, v in source.items()}, os.path.join(OUT, "model.safetensors"), metadata={"format": "pt"})
for f in ("preprocessor_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"):
    shutil.copy(os.path.join(SRC, f), OUT)
_, info = ColModernVBertForRetrieval.from_pretrained(OUT, output_loading_info=True)
print({k: sorted(v) for k, v in info.items() if v})
