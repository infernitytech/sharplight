"""Writes a tiny random LeRobot pi0-FAST checkpoint (issue #1906) in the layout of lerobot/pi0fast-libero: config.json (PI0FastConfig: two cameras
plus one empty camera, an 8-value state, 7-value actions, 10-action chunks, MEAN_STD normalization, at most 48 decoded tokens), model.safetensors (the
real tensor names, tiny widths from tiny_pi0_fast.py, embed_tokens and an untied lm_head as the fine-tunes store them), the processor pipelines with
synthetic dataset statistics, train_config.json naming the dataset, the PaliGemma tokenizer files and the FAST action tokenizer in action_tokenizer/.
Weights are float32, re-drawn so that norms and projections are far from their initial values; the lm_head rows of the FAST action tokens and of the
end marker "|" are scaled up so that greedy decoding emits action tokens (decodable chunks) and may stop.

Usage: python -I mk_tiny_pi0_fast.py <PaliGemma checkpoint dir (tokenizer files)> <FAST tokenizer dir> <out dir>
Needs the pi0 reference venv (lerobot 0.7, transformers 5.22, scipy; tools/vla-reference/README.md).
"""
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tiny_pi0_fast  # noqa: E402

tiny_pi0_fast.patch()
from lerobot.configs import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.pi0_fast.configuration_pi0_fast import PI0FastConfig  # noqa: E402
from lerobot.policies.pi0_fast.modeling_pi0_fast import PI0FastPolicy  # noqa: E402
from lerobot.policies.pi0_fast.processor_pi0_fast import make_pi0_fast_pre_post_processors  # noqa: E402

tokenizer_dir, fast_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
for name in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model", "added_tokens.json"]:
    if (tokenizer_dir / name).exists():
        shutil.copy(tokenizer_dir / name, out / name)
(out / "action_tokenizer").mkdir(exist_ok=True)
for name in ["processor_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "processing_action_tokenizer.py"]:
    shutil.copy(fast_dir / name, out / "action_tokenizer" / name)

STATE, ACTION, HORIZON = 8, 7, 10
config = PI0FastConfig(
    input_features={
        "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
        "observation.images.image2": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(STATE,)),
    },
    output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(ACTION,))},
    empty_cameras=1,
    chunk_size=HORIZON,
    n_action_steps=HORIZON,
    max_decoding_steps=48,
    dtype=torch.float32,
    device="cpu",
    text_tokenizer_name=str(tokenizer_dir),
    action_tokenizer_name=str(out / "action_tokenizer"),
)

torch.manual_seed(1906)
policy = PI0FastPolicy(config)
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
head = "model.paligemma_with_expert.paligemma.lm_head.weight"
embed = "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
tok = policy._paligemma_tokenizer
fast_vocab = len(policy.action_tokenizer.bpe_tokenizer)
top = tok.vocab_size - 1 - config.fast_skip_tokens
lm = torch.randn(state[embed].shape, generator=torch.Generator().manual_seed(19060)) * 0.5
lm[top - fast_vocab + 1: top + 1] *= 3.0
lm[tok.convert_tokens_to_ids("|")] *= 3.5
state[head] = lm.contiguous()
save_file(state, str(out / "model.safetensors"))

g = torch.Generator().manual_seed(19061)


def stats(n):
    mean = torch.randn(n, generator=g) * 0.5
    std = torch.rand(n, generator=g) * 0.8 + 0.2
    return {"mean": mean, "std": std, "min": mean - 2 * std, "max": mean + 2 * std, "q01": mean - 1.8 * std, "q99": mean + 1.9 * std,
            "count": torch.tensor([1000.0])}


dataset_stats = {"observation.state": stats(STATE), "action": stats(ACTION)}
pre, post = make_pi0_fast_pre_post_processors(config, dataset_stats=dataset_stats)
pre.save_pretrained(out)
post.save_pretrained(out)
config.save_pretrained(out)
shutil.rmtree(out / "tokenizer", ignore_errors=True)
for file in [out / "config.json", out / "policy_preprocessor.json"]:
    text = file.read_text().replace(str(out / "action_tokenizer"), "lerobot/fast-action-tokenizer").replace(str(tokenizer_dir), "google/paligemma-3b-pt-224")
    text = text.replace('"tokenizer_name": "tokenizer"', '"tokenizer_name": "google/paligemma-3b-pt-224"')
    file.write_text(text)
cfg = json.loads((out / "config.json").read_text())
cfg["dtype"] = "float32"
(out / "config.json").write_text(json.dumps(cfg, indent=4))
(out / "train_config.json").write_text(json.dumps({"dataset": {"repo_id": "sharplight/tiny-libero"}}, indent=2))
(out / "sharplight_tiny_pi0_fast").write_text("tiny widths: tools/vla-reference/tiny_pi0_fast.py\n")
print("wrote", out)
