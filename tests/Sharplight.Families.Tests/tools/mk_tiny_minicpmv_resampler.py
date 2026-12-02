"""Writes a tiny random MiniCPM-V checkpoint of the perceiver-resampler releases (openbmb's remote code: MiniCPM-V 4.5 or MiniCPM-Llama3-V 2.5).

Usage: python mk_tiny_minicpmv_resampler.py <4_5|2_5> <release dir> <out_dir>

<release dir> holds the release's code, configs and tokenizer files only (openbmb/MiniCPM-V-4_5 or openbmb/MiniCPM-Llama3-V-2_5 without weights;
tools/model-assets/stage_remote.py stages them); the code runs on the tiny config only, so run this sandboxed (tools/model-assets/run_remote_sandboxed.sh)
in a venv with the release's transformers (4.51 works for both, plus torchvision for the 4.5 code).
Tower: SigLIP (4.5, modeling_navit_siglip) or Idefics2 (2.5) with 2 layers of width 64, 2 heads, patch 14 and a 10×10 learned position grid; the
resampler with 8 learned queries over each view, d_head 128. Slices of 112 pixels (scale_resolution), at most 9. Text model: Qwen3 (4.5; width 256,
so the resampler has 2 heads) or Llama 3 (2.5; width 128, one head), 2 layers.
Besides the checkpoint, <out_dir> gets what llama.cpp's legacy MiniCPM-V converters read (minicpmv-surgery.py's outputs): minicpmv.clip and
minicpmv.projector (tools/mtmd/legacy-models/minicpmv-convert-image-encoder-to-gguf.py) and llm/ (the text model for convert_hf_to_gguf.py).
Weights are drawn wider than the default init so the greedy continuation depends on the input; the patch-embedding kernel holds f16 values
(the converter's storage type), so the HF import and the GGUF pair give the same canonical model (MappingTests, #172). minicpmv_resampler_reference.py writes the reference.
"""
import json
import os
import shutil
import sys

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

variant, release, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
torch.manual_seed(141 if variant == "4_5" else 142)
for f in os.listdir(release):
    if f.endswith(".py") or f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt",
                                  "generation_config.json"):
        shutil.copy(os.path.join(release, f), os.path.join(out, f))

config = json.load(open(os.path.join(release, "config.json")))
vision = dict(hidden_size=64, image_size=140, intermediate_size=128, num_attention_heads=2, num_hidden_layers=2, patch_size=14,
              model_type=config["vision_config"].get("model_type", "siglip"))
if variant == "4_5":
    text = dict(hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=64, max_window_layers=2)
else:
    text = dict(hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
config.update(text, query_num=8, image_size=112, max_position_embeddings=4096, vision_config=vision, drop_vision_last_layer=False,
              slice_config={"max_slice_nums": 9, "patch_size": 14, "scale_resolution": 112, "model_type": "minicpmv"}, torch_dtype="float32")
config.pop("_name_or_path", None)
json.dump(config, open(os.path.join(out, "config.json"), "w"), indent=2)

pre = json.load(open(os.path.join(release, "preprocessor_config.json")))
pre.update(scale_resolution=112, image_feature_size=8)
json.dump(pre, open(os.path.join(out, "preprocessor_config.json"), "w"), indent=2)

cfg = AutoConfig.from_pretrained(out, trust_remote_code=True)
model = AutoModel.from_config(cfg, trust_remote_code=True, torch_dtype=torch.float32).eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        if "position_embedding" in name:
            p.normal_(0, 0.5)
        elif name.startswith("resampler.query"):
            p.normal_(0, 1.0)
        elif "norm" in name or name.startswith("resampler.ln_"):
            # LayerNorm / RMS norm scales (the text model's RMS norms store the scale itself as well).
            p.copy_(torch.randn_like(p) * 0.1 + 1.0) if name.endswith("weight") else p.normal_(0, 0.05)
        elif name == "resampler.proj":
            p.normal_(0, 0.1)
        elif name.endswith("bias"):
            p.normal_(0, 0.05)
        else:
            p.normal_(0, 0.08)
    # llama.cpp's legacy converter stores the patch-embedding kernel in f16 whatever the output type: keep f16 values in the checkpoint too, so
    # the safetensors and the mmproj hold the same weights and one reference serves both imports (#172).
    patch = model.vpm.embeddings.patch_embedding.weight
    patch.copy_(patch.half().float())

model.save_pretrained(out, safe_serialization=True)
# AutoModel's save drops the remote code's auto_map when the config came from a dict; keep the release's.
saved = json.load(open(os.path.join(out, "config.json")))
saved["auto_map"] = config["auto_map"]
saved["architectures"] = config["architectures"]
json.dump(saved, open(os.path.join(out, "config.json"), "w"), indent=2)

# minicpmv-surgery.py: the resampler and the tower for the legacy mmproj converter, the text model on its own.
state = model.state_dict()
torch.save({k: v.float() for k, v in state.items() if k.startswith("resampler")}, os.path.join(out, "minicpmv.projector"))
torch.save({k.replace("vpm.", ""): v.float() for k, v in state.items() if k.startswith("vpm")}, os.path.join(out, "minicpmv.clip"))
model.llm.save_pretrained(os.path.join(out, "llm"), safe_serialization=True)
AutoTokenizer.from_pretrained(out, trust_remote_code=True).save_pretrained(os.path.join(out, "llm"))
# The converter loads the tokenizer without remote code: a plain fast tokenizer.
for f in os.listdir(os.path.join(out, "llm")):
    if f.endswith(".py"):
        os.remove(os.path.join(out, "llm", f))
tc_path = os.path.join(out, "llm", "tokenizer_config.json")
tc = json.load(open(tc_path))
tc.pop("auto_map", None)
tc["tokenizer_class"] = "PreTrainedTokenizerFast"
json.dump(tc, open(tc_path, "w"), indent=2)
lc_path = os.path.join(out, "llm", "config.json")
lc = json.load(open(lc_path))
lc.pop("auto_map", None)
json.dump(lc, open(lc_path, "w"), indent=2)
print("wrote", out)
