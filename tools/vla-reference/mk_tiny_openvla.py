"""Writes a tiny random OpenVLA checkpoint (issue #29) with the real one's structure: the remote code (modeling_prismatic.py), the
fused DINOv2-reg4 + SigLIP timm towers (tiny widths, three blocks each, real head sizes 64 / 72), the three-layer projector and a
two-layer Llama with the real (padded) vocabulary, tokenizer, processor and norm_stats. Weights are float32, re-drawn so that
LayerScale, norms and logits are far from their initial values.

Usage: python mk_tiny_openvla.py <openvla-7b dir (config, code, tokenizer)> <out dir>
Needs the reference venv (torch, transformers 4.40.1, timm 0.9.16; tools/vla-reference/README.md).
"""
import json
import shutil
import sys
from pathlib import Path

import timm
import torch

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for name in ["configuration_prismatic.py", "modeling_prismatic.py", "processing_prismatic.py", "preprocessor_config.json",
             "processor_config.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json",
             "added_tokens.json", "generation_config.json"]:
    shutil.copy(src / name, out / name)

config = json.loads((src / "config.json").read_text())
config["text_config"] = {"model_type": "llama", "pad_token_id": 32000, "vocab_size": 32064, "hidden_size": 64, "intermediate_size": 128,
                         "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 4}
config["torch_dtype"] = "float32"
(out / "config.json").write_text(json.dumps(config, indent=2))


sys.path.insert(0, str(Path(__file__).resolve().parent))
from tiny_vits import tiny  # noqa: E402

timm.create_model = tiny
from transformers import AutoConfig, AutoModelForVision2Seq  # noqa: E402  (after the patch: the remote code calls timm.create_model)

torch.manual_seed(29)
cfg = AutoConfig.from_pretrained(out, trust_remote_code=True)
model = AutoModelForVision2Seq.from_config(cfg, trust_remote_code=True, torch_dtype=torch.float32)
with torch.no_grad():
    for name, p in model.named_parameters():
        if name.endswith("scale_factor"):
            p.uniform_(0.3, 1.0)
        elif "norm" in name and name.endswith("weight"):
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif name.endswith("bias"):
            p.normal_(0, 0.05)
        elif "language_model" in name:
            p.normal_(0, 0.15)
        else:
            p.normal_(0, 0.08)
model.save_pretrained(out, safe_serialization=True)
# save_pretrained rewrites config.json without the remote-code map when the class came from from_config: keep the original's.
saved = json.loads((out / "config.json").read_text())
saved["auto_map"] = config["auto_map"]
(out / "config.json").write_text(json.dumps(saved, indent=2))
(out / "sharplight_tiny_vits").write_text("timm towers: tools/vla-reference/tiny_vits.py\n")
print("wrote", out)
