"""Writes a tiny random LeRobot pi0 checkpoint (issue #1805) in the layout of lerobot/pi0_libero_finetuned_v044: config.json (PI0Config:
two cameras plus one empty camera, an 8-value state, 7-value actions, MEAN_STD normalization), model.safetensors (the real tensor names,
tiny widths from tiny_pi0.py, no tied embed_tokens: like the released checkpoints, the PaliGemma lm_head carries the embedding), the processor
pipelines with synthetic dataset statistics (policy_{pre,post}processor*.json / .safetensors), train_config.json naming the dataset and the
PaliGemma tokenizer files (LeRobot fetches them from google/paligemma-3b-pt-224; Sharplight's importer reads them from the folder).
Weights are float32, re-drawn so that norms and projections are far from their initial values.

Usage: python -I mk_tiny_pi0.py <PaliGemma checkpoint dir (tokenizer files)> <out dir>
Needs the pi0 reference venv (lerobot 0.7, transformers 5.22; tools/vla-reference/README.md).
"""
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tiny_pi0  # noqa: E402

tiny_pi0.patch()
from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature  # noqa: E402
from lerobot.policies.pi0.configuration_pi0 import PI0Config  # noqa: E402
from lerobot.policies.pi0.modeling_pi0 import PI0Policy  # noqa: E402
from lerobot.policies.pi0.processor_pi0 import make_pi0_pre_post_processors  # noqa: E402

tokenizer_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for name in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model", "added_tokens.json"]:
    if (tokenizer_dir / name).exists():
        shutil.copy(tokenizer_dir / name, out / name)

STATE, ACTION = 8, 7
config = PI0Config(
    input_features={
        "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
        "observation.images.image2": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(STATE,)),
    },
    output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(ACTION,))},
    empty_cameras=1,
    dtype=torch.float32,
    device="cpu",
    text_tokenizer_name=str(tokenizer_dir),
)

torch.manual_seed(1805)
policy = PI0Policy(config)
with torch.no_grad():
    for name, p in policy.named_parameters():
        if "layernorm" in name or name.endswith("norm.weight"):
            p.copy_(0.3 * torch.randn_like(p))  # Gemma's RMSNorm scales by 1 + w; SigLIP's LayerNorm weights are re-drawn around 0.3 too
        elif name.endswith("bias"):
            p.normal_(0, 0.05)
        elif "embed_tokens" in name or "lm_head" in name:
            p.normal_(0, 0.5)
        else:
            p.normal_(0, 1.5 / p.shape[-1] ** 0.5 if p.ndim > 1 else 0.1)

state = {k: v.contiguous() for k, v in policy.state_dict().items()}
# The released checkpoints carry the PaliGemma embedding only as lm_head (from_pretrained copies it into embed_tokens).
embed = "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
state["model.paligemma_with_expert.paligemma.lm_head.weight"] = state.pop(embed).clone()
save_file(state, str(out / "model.safetensors"))

g = torch.Generator().manual_seed(18050)


def stats(n):
    mean = torch.randn(n, generator=g) * 0.5
    std = torch.rand(n, generator=g) * 0.8 + 0.2
    return {"mean": mean, "std": std, "min": mean - 2 * std, "max": mean + 2 * std, "q01": mean - 1.8 * std, "q99": mean + 1.9 * std,
            "count": torch.tensor([1000.0])}


dataset_stats = {"observation.state": stats(STATE), "action": stats(ACTION)}
pre, post = make_pi0_pre_post_processors(config, dataset_stats=dataset_stats)
pre.save_pretrained(out)
post.save_pretrained(out)
config.save_pretrained(out)
# The pipeline saved a local tokenizer beside it (tokenizer/): name the Hub one as the released checkpoints do, the files stay in the root.
shutil.rmtree(out / "tokenizer", ignore_errors=True)
for file in [out / "config.json", out / "policy_preprocessor.json"]:
    text = file.read_text().replace(str(tokenizer_dir), "google/paligemma-3b-pt-224").replace('"tokenizer_name": "tokenizer"', '"tokenizer_name": "google/paligemma-3b-pt-224"')
    file.write_text(text)
cfg = json.loads((out / "config.json").read_text())
cfg["dtype"] = "float32"
(out / "config.json").write_text(json.dumps(cfg, indent=4))
(out / "train_config.json").write_text(json.dumps({"dataset": {"repo_id": "sharplight/tiny-libero"}}, indent=2))
(out / "sharplight_tiny_pi0").write_text("tiny widths: tools/vla-reference/tiny_pi0.py\n")
print("wrote", out)
