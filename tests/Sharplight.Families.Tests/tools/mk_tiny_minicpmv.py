"""Writes a tiny random MiniCPM-V 4.6 (transformers' minicpmv4_6) or, with --v47, 4.7 (minicpmv4_7) checkpoint for the image tests.

Usage: python mk_tiny_minicpmv.py <tokenizer_dir> <out_dir> [--4x] [--v47] [--moe]

<tokenizer_dir> holds the real model's tokenizer files (openbmb/MiniCPM-V-4.6 or -4.7-1B: tokenizer.json, tokenizer_config.json, chat_template.jinja);
they are copied, with preprocessor_config.json scaled to the tiny tower.
Tower: SigLIP (3 layers, width 32, 2 heads, patch 8, an 8×8 learned position grid read by NaViT buckets), the window-attention ViT merger
after layer 1 (2×2 windows, then the 2×2 downsample MLP) and the final 2×2 DownsampleMLP to the text width: 16 patches per image token.
--4x writes downsample_mode "4x" (no ViT merger: 4 patches per image token; llama.cpp's converter then leaves the merger tensors out).
Slices of 128 pixels (scale_resolution), at most 9. Text model: Qwen3.5 (3 linear-attention layers, 1 full-attention layer, width 64).
--v47: MiniCPMV4_7ForConditionalGeneration (the same tower and text model, canvas M-RoPE positions; the marker token ids image_start_id ...
newline_id from the tokenizer, as the release's config.json has them).
--moe: the text model is Qwen3.5-MoE (qwen3_5_moe_text: 4 experts, 2 per token, a gated shared expert; transformers 5 stores the experts fused as
mlp.experts.gate_up_proj / down_proj), the layout of MiniCPM-V-4.7-35B-A3B (#258).
Weights are drawn wider than the default init so the greedy continuation depends on the input. tools/siglip_vl_reference.py writes the
references, llama.cpp HEAD's convert_hf_to_gguf.py the GGUF and (--mmproj) the projector files.
"""
import json
import os
import shutil
import sys

import torch
import transformers
from transformers import AutoTokenizer

tokenizer_dir, out = sys.argv[1], sys.argv[2]
four = "--4x" in sys.argv
v47 = "--v47" in sys.argv
moe = "--moe" in sys.argv
version = "4_7" if v47 else "4_6"
torch.manual_seed((83 if four else 79) + (10 if v47 else 0) + (20 if moe else 0))
text = dict(model_type="qwen3_5_text", vocab_size=248320, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
            num_key_value_heads=2, head_dim=32, layer_types=["linear_attention"] * 3 + ["full_attention"], full_attention_interval=4,
            linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4, linear_value_head_dim=16,
            attn_output_gate=True, rms_norm_eps=1e-6, max_position_embeddings=4096, tie_word_embeddings=True,
            rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25})
if moe:
    del text["intermediate_size"]
    text.update(model_type="qwen3_5_moe_text", num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32)
vision = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=2, image_size=64, patch_size=8,
              hidden_act="gelu_pytorch_tanh", layer_norm_eps=1e-6)
extra = {}
if v47:
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    ids = {k: tok.convert_tokens_to_ids(t) for k, t in (("image_start_id", "<image>"), ("image_end_id", "</image>"), ("slice_start_id", "<slice>"),
                                                         ("slice_end_id", "</slice>"))}
    ids["newline_id"] = tok("\n", add_special_tokens=False).input_ids[0]
    extra = dict(ids, mrope_mode="canvas")
else:
    extra = dict(image_size=128)
config = getattr(transformers, f"MiniCPMV{version}Config")(text_config=text, vision_config=vision, insert_layer_id=1, image_token_id=248056,
                                                           video_token_id=248057, tie_word_embeddings=True, downsample_mode="4x" if four else "16x", **extra)
config.architectures = [f"MiniCPMV{version}ForConditionalGeneration"]
model = getattr(transformers, f"MiniCPMV{version}ForConditionalGeneration")(config).eval()

with torch.no_grad():
    for name, p in model.named_parameters():
        if "position_embedding" in name:
            p.normal_(0, 0.5)
        elif ("norm" in name and name.endswith("weight")) and "language_model" not in name:
            # LayerNorms store the scale itself.
            p.copy_(torch.randn_like(p) * 0.1 + 1.0)
        elif "language_model" in name and "norm" in name and name.endswith("weight"):
            # Qwen3.5's RMS norms store w with the scale 1 + w (the gated delta rule's norm the scale itself).
            p.copy_(torch.randn_like(p) * 0.1 + (1.0 if "linear_attn.norm" in name else 0.0))
        elif name.endswith("A_log"):
            p.copy_(torch.log(torch.rand_like(p) * 8 + 1))
        elif name.endswith("dt_bias"):
            p.copy_(torch.randn_like(p) * 0.3)
        elif name.endswith("bias"):
            p.normal_(0, 0.05)
        else:
            p.normal_(0, 0.08)

model.save_pretrained(out, safe_serialization=True)
if moe:
    # save_pretrained splits the fused experts per expert; the release stores them fused (mlp.experts.gate_up_proj [E, 2I, H], down_proj [E, H, I]).
    from safetensors.torch import save_file
    fused = {k: v.detach().contiguous() for k, v in model.state_dict().items()}
    if config.tie_word_embeddings:
        fused.pop("lm_head.weight", None)
    save_file(fused, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
    if os.path.exists(os.path.join(tokenizer_dir, f)):
        shutil.copy(os.path.join(tokenizer_dir, f), os.path.join(out, f))
pre = {"image_processor_type": "MiniCPMV4_6ImageProcessor", "processor_class": f"MiniCPMV{version}Processor", "max_slice_nums": 9,
       "scale_resolution": 128, "patch_size": 8, "use_image_id": True, "slice_mode": True, "image_mean": [0.5, 0.5, 0.5],
       "image_std": [0.5, 0.5, 0.5]}
if four:
    pre["downsample_mode"] = "4x"
json.dump(pre, open(os.path.join(out, "preprocessor_config.json"), "w"), indent=2)
print("wrote", out)
