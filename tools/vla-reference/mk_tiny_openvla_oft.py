"""Writes a tiny random OpenVLA-OFT checkpoint (issue #1807) with the real one's structure: openvla-oft's remote code, processor, tokenizer and
dataset statistics from an OFT checkpoint (moojink/openvla-7b-oft-finetuned-libero-*), the fused tiny timm towers of tiny_vits.py, a two-layer Llama
(hidden 64, grouped-query attention to exercise the kv-head path) and the L1-regression action head and proprio projector of the LIBERO constants
(chunk 8, 7 action values, 8 state values) as DDP checkpoints ("module." names) beside it. float32.

Usage: python mk_tiny_openvla_oft.py <OFT checkpoint dir> <out dir> libero
Needs the reference venv (tools/vla-reference/README.md) and the openvla-oft clone (oft_stack.py).
"""
import json
import shutil
import sys
from pathlib import Path

import timm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oft_stack  # noqa: E402,F401
from oft_stack import L1RegressionActionHead, ProprioProjector, constants  # noqa: E402
from tiny_vits import tiny  # noqa: E402

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for name in ["configuration_prismatic.py", "modeling_prismatic.py", "processing_prismatic.py", "preprocessor_config.json",
             "processor_config.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json",
             "added_tokens.json", "generation_config.json", "dataset_statistics.json"]:
    shutil.copy(src / name, out / name)

config = json.loads((src / "config.json").read_text())
config["text_config"] = {"model_type": "llama", "pad_token_id": 32000, "vocab_size": 32064, "hidden_size": 64, "intermediate_size": 128,
                         "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2}
config["torch_dtype"] = "float32"
(out / "config.json").write_text(json.dumps(config, indent=2))

timm.create_model = tiny
from transformers import AutoConfig, AutoModelForVision2Seq  # noqa: E402

torch.manual_seed(1807)
cfg = AutoConfig.from_pretrained(out, trust_remote_code=True)
model = AutoModelForVision2Seq.from_config(cfg, trust_remote_code=True, torch_dtype=torch.float32)
action_head = L1RegressionActionHead(input_dim=64, hidden_dim=64, action_dim=constants.ACTION_DIM)
proprio_projector = ProprioProjector(llm_dim=64, proprio_dim=constants.PROPRIO_DIM)
with torch.no_grad():
    for module in (model, action_head, proprio_projector):
        for name, p in module.named_parameters():
            if name.endswith("scale_factor"):
                p.uniform_(0.3, 1.0)
            elif ("norm" in name or "ffn.0" in name) and name.endswith("weight"):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.normal_(0, 0.05)
            elif "language_model" in name:
                p.normal_(0, 0.15)
            elif module is not model:
                p.normal_(0, 1.5 / p.shape[-1] ** 0.5)
            else:
                p.normal_(0, 0.08)
model.save_pretrained(out, safe_serialization=True)
saved = json.loads((out / "config.json").read_text())
saved["auto_map"] = config["auto_map"]
(out / "config.json").write_text(json.dumps(saved, indent=2))
torch.save({"module." + k: v for k, v in action_head.state_dict().items()}, out / "action_head--1807_checkpoint.pt")
torch.save({"module." + k: v for k, v in proprio_projector.state_dict().items()}, out / "proprio_projector--1807_checkpoint.pt")
(out / "sharplight_tiny_vits").write_text("timm towers: tools/vla-reference/tiny_vits.py\n")
print("wrote", out)
