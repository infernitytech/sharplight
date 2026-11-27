"""Builds tiny random PaliGemma checkpoints (PaliGemmaForConditionalGeneration, the real tokenizer): `paligemma` (Gemma text model) and
`paligemma2` (Gemma 2 text model) for the text-decoder cases (their 28-pixel tower gives 4 image tokens), and `paligemma-vl` /
`paligemma2-vl` for the image prefix (#105): a two-layer SigLIP tower on 56-pixel images (16 image tokens) with a preprocessor_config.json;
paligemma2-vl's sliding window (32) is wider than its image prompt; paligemma2-vl-window's (8) is shorter than the prefix, whose rows still see
the whole prefix in the sliding-window layers (transformers' "(causal AND window) OR block", #148). The text configs leave head_dim out, as the
released ones do (the Gemma default of 256 applies, not hidden size over head count).

The tokenizer comes from TOKENIZER_DIR when set (e.g. a local copy of the ungated fal/paligemma-3b-mix-224, the same tokenizer files), else
from google/paligemma-3b-pt-224 (gated; HF_TOKEN or the stored token).

Usage: python mk_tiny_paligemma.py paligemma|paligemma2|paligemma-vl|paligemma2-vl|paligemma2-vl-window <outdir>
"""
import json
import os
import shutil
import sys
import urllib.request

import torch
from transformers import PaliGemmaConfig, PaliGemmaForConditionalGeneration

TOKENIZER_REPO = "google/paligemma-3b-pt-224"
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]

TEXT = {
    "paligemma": dict(model_type="gemma", hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=1,
                      num_hidden_layers=4, vocab_size=257216, max_position_embeddings=8192),
    "paligemma2": dict(model_type="gemma2", hidden_size=72, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
                       num_hidden_layers=4, vocab_size=257216, max_position_embeddings=8192, query_pre_attn_scalar=256,
                       attn_logit_softcapping=50.0, final_logit_softcapping=30.0, sliding_window=5,
                       hidden_activation="gelu_pytorch_tanh"),
}
TEXT["paligemma-vl"] = TEXT["paligemma"]
TEXT["paligemma2-vl"] = dict(TEXT["paligemma2"], sliding_window=32)
TEXT["paligemma2-vl-window"] = dict(TEXT["paligemma2"], sliding_window=8)


def fetch(name, target):
    local = os.environ.get("TOKENIZER_DIR")
    if local:
        shutil.copyfile(os.path.join(local, name), target)
        return
    token_file = os.path.expanduser("~/.cache/huggingface/token")
    token = os.environ.get("HF_TOKEN") or (open(token_file).read().strip() if os.path.exists(token_file) else "")
    headers = {"Authorization": "Bearer " + token} if token else {}
    url = f"https://huggingface.co/{TOKENIZER_REPO}/resolve/main/{name}"
    with open(target, "wb") as f:
        f.write(urllib.request.urlopen(urllib.request.Request(url, headers=headers)).read())


def main():
    family, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    text = dict(TEXT[family])
    vl = "-vl" in family
    vision = dict(model_type="siglip_vision_model", hidden_size=32, intermediate_size=64, num_attention_heads=2, num_hidden_layers=2 if vl else 1,
                  patch_size=14, image_size=56 if vl else 28, projection_dim=text["hidden_size"])
    config = PaliGemmaConfig(text_config=text, vision_config=vision, image_token_index=257152, projection_dim=text["hidden_size"],
                             bos_token_id=2, eos_token_id=1, pad_token_id=0)
    torch.manual_seed(0)
    model = PaliGemmaForConditionalGeneration(config).to(torch.float32)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith("language_model.norm.weight"):
                p.copy_(7.0 + 0.3 * torch.randn_like(p))  # a final norm of about 8 spreads the tied head's small logits apart
            elif p.dim() == 1 and "norm" in n:
                p.copy_(0.3 * torch.randn_like(p))        # Gemma norms are 1 + w
            elif "embed" in n:
                p.copy_(torch.randn_like(p) * 0.05)   # scaled by sqrt(hidden) on input
            else:
                p.copy_(torch.randn_like(p) * 0.3)
    model.save_pretrained(out, safe_serialization=True)
    if vl:
        # SiglipImageProcessor's settings as the released checkpoints store them (written directly: transformers 5's processor needs torchvision).
        side = vision["image_size"]
        with open(os.path.join(out, "preprocessor_config.json"), "w") as f:
            json.dump({"do_normalize": True, "do_rescale": True, "do_resize": True, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                       "image_processor_type": "SiglipImageProcessor", "image_seq_length": (side // 14) ** 2, "processor_class": "PaliGemmaProcessor",
                       "resample": 3, "rescale_factor": 1 / 255, "size": {"height": side, "width": side}}, f, indent=2)
    for name in TOKENIZER_FILES:
        fetch(name, os.path.join(out, name))
    print("done", family, sum(p.numel() for p in model.parameters()))


if __name__ == "__main__":
    main()
