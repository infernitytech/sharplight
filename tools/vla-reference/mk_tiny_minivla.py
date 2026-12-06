"""Writes a tiny random MiniVLA run (issue #1911) with the real one's structure: a Prismatic run folder (config.json of
Stanford-ILIAD/minivla-history2-vq-libero90-prismatic: two frames, the libero VQ action tokenizer over the extra tokens), the tiny DINOv2 + SigLIP towers
of tiny_vits.py, the fused GELU projector, a two-layer Qwen2 (tiny_minivla.py) with the real vocabulary, a training checkpoint as Prismatic saves it
({"model": {"vision_backbone", "projector", "llm_backbone"}}), and from the real VQ run folder the dataset statistics, Qwen2.5's tokenizer (tokenizer/)
and the VQ-VAE (vq/). Weights are float32, re-drawn so that LayerScale, norms and logits are far from their initial values; the action tokens' embedding rows
are scaled up so that greedy decoding picks them.

Usage: python -I mk_tiny_minivla.py <minivla-vq-libero90 run dir> <out dir>
Needs the MiniVLA reference venv (tools/vla-reference/README.md).
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import minivla_stack  # noqa: E402

minivla_stack.use_tiny_towers()
import tiny_minivla  # noqa: E402

tiny_minivla.patch_qwen_config()

import torch  # noqa: E402
from prismatic.conf import ModelConfig  # noqa: E402
from prismatic.models.materialize import get_llm_backbone_and_tokenizer, get_vision_backbone_and_transform  # noqa: E402
from prismatic.models.vlms import PrismaticVLM  # noqa: E402

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
config = json.loads((src / "config.json").read_text())
config["vla"]["action_tokenizer"] = "libero_vq_extra_action_tokenizer"
config["vla"]["image_sequence_len"] = 2
config["vla"]["type"] = config["vla"]["vla_id"] = "prism-qwen25-dinosiglip-224px-t2+0_5b+mx-libero-90"
config["pretrained_checkpoint"] = None
(out / "config.json").write_text(json.dumps(config, indent=2))
shutil.copy(src / "dataset_statistics.json", out / "dataset_statistics.json")
shutil.copytree(src / "tokenizer", out / "tokenizer", dirs_exist_ok=True)
shutil.copytree(src / "vq", out / "vq", dirs_exist_ok=True)

model_cfg = ModelConfig.get_choice_class(config["vla"]["base_vlm"])()
vision, _ = get_vision_backbone_and_transform(model_cfg.vision_backbone_id, model_cfg.image_resize_strategy, 2)
llm, _ = get_llm_backbone_and_tokenizer(model_cfg.llm_backbone_id, llm_max_length=model_cfg.llm_max_length, inference_mode=True)
torch.manual_seed(1911)
vlm = PrismaticVLM(model_cfg.model_id, vision, llm, arch_specifier=model_cfg.arch_specifier)
with torch.no_grad():
    for name, p in vlm.named_parameters():
        if name.endswith("gamma"):
            p.uniform_(0.3, 1.0)
        elif "norm" in name and name.endswith("weight"):
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif name.endswith("bias"):
            p.normal_(0, 0.05)
        elif name.startswith("llm_backbone"):
            p.normal_(0, 0.15)
        else:
            p.normal_(0, 0.08)
    # Make the VQ action tokens (the last 128 ids below len(tokenizer) = 151,665 + 256 extra) likely winners of the tied head, so that the
    # generated codes vary instead of clamping.
    embed = vlm.llm_backbone.llm.get_input_embeddings().weight
    embed[151921 - 128:151921] *= 6
(out / "checkpoints").mkdir(exist_ok=True)
state = {key: getattr(vlm, key).state_dict() for key in ("vision_backbone", "projector", "llm_backbone")}
torch.save({"model": state}, out / "checkpoints" / "step-000100-epoch-00-loss=1.0000.pt")
(out / "sharplight_tiny_minivla").write_text("towers: tools/vla-reference/tiny_vits.py, language model: tiny_minivla.py\n")
print("wrote", out)
