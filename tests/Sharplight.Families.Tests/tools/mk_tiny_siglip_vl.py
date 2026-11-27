"""Writes a tiny random Gemma 3 (HF gemma3), Gemma 4 (gemma4), Idefics3 / SmolVLM (idefics3), LFM2-VL (lfm2_vl), LFM3-VL (lfm3_vl) or InternVL
(internvl, internvl_rms) vision-language checkpoint for the image tests.

Usage: python mk_tiny_siglip_vl.py <gemma3|gemma4|idefics3|lfm2_vl|lfm3_vl|internvl|internvl_rms> <tokenizer_dir> <out_dir>

<tokenizer_dir> holds the real model's tokenizer and processor files (gemma3: e.g. unsloth/gemma-3-4b-it; idefics3:
HuggingFaceTB/SmolVLM-256M-Instruct, *.json / *.model / *.txt only); they are copied, with the processor configs scaled to the tiny tower.
Both towers are SigLIP (2 layers, width 32, patch 8, 64-pixel images = an 8×8 patch grid):
- gemma3: 4×4 average pooling to 2×2 = 4 image tokens, soft-embedding norm and input projection; Gemma 3 text model (6 layers, head_dim 32).
- idefics3: 64-pixel tiles, pixel shuffle with scale factor 2 (16 tokens per tile) and the linear connector; Llama text model (2 layers).
- lfm2_vl (tokenizer: LiquidAI/LFM2-VL-450M): a SigLIP 2 NaFlex tower instead (patch 16, the size llama.cpp's converter assumes; a 4×4 learned
  position grid resampled to every view), pixel unshuffle by 2, LayerNorm and GELU MLP; LFM2 text model (conv, conv, attention, conv layers).
- lfm3_vl (tokenizer: LiquidAI/LFM3-VL-2B, or ~/models/hf/tiny-random-lfm3 plus that repo's chat template): not SigLIP but LFM3-VL's own
  tower (width 32, 2 query / 1 key-value heads, patch 16, temporal pair; layers conv, attention, conv: gated 3×3 depthwise convolution and GQA with
  per-head q/k RMS norms and axial 2-D rope), the Qwen2-VL merger (LayerNorm per patch, 2×2 merge, GELU MLP); LFM3 text model (conv,
  full attention, conv, sliding attention). The references come from tools/hf_image_reference.py (Qwen2-VL-style pixel values).
- internvl (tokenizer: OpenGVLab/InternVL3-1B-hf): an InternViT tower instead (class token, learned 8×8 + 1 position table, layer scale,
  exact GELU; 64-pixel tiles), pixel shuffle by 2 (16 tokens per tile), LayerNorm and GELU MLP projector; Qwen2 text model (2 layers).
  internvl_rms: the same with the 6B ViT's RMS norms and full-width query / key RMS norms (InternVL 2.5 / 3 26B..78B).
  vision_config.architectures is InternVisionModel, which selects llama.cpp's mmproj converter (it reads the Intern-S1 tensor names).
- gemma4 (tokenizer: google/gemma-4-31B-it, its tokenizer / chat template / processor_config files): the Gemma 4 vision tower instead (2 layers,
  width 32, patch 16, 3×3 pooling, standardization) and a Gemma 4 text model (4 layers, sliding window 8 / full, alternating) with
  use_bidirectional_attention "vision" (the 12B / 26B-A4B / 31B setting: an image's rows attend to each other in the sliding layers only;
  issue #104). Text width 64, so the mmproj is not E2B's / E4B's width.
Weights are drawn wider than the default init so the greedy continuation depends on the input. tools/siglip_vl_reference.py writes the
references, tools/convert_tiny_mmproj.py the GGUF / mmproj files.
"""
import json
import os
import shutil
import sys

import torch
from transformers import (Gemma3Config, Gemma3ForConditionalGeneration, Gemma4Config, Gemma4ForConditionalGeneration, Idefics3Config, Idefics3ForConditionalGeneration, InternVLConfig,
                          InternVLForConditionalGeneration, Lfm2VlConfig, Lfm2VlForConditionalGeneration)
try:
    from transformers import Lfm3VlConfig, Lfm3VlForConditionalGeneration
except ImportError:   # transformers before LFM3-VL
    Lfm3VlConfig = Lfm3VlForConditionalGeneration = None

kind, tokenizer_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
torch.manual_seed({"gemma3": 53, "gemma4": 79, "idefics3": 59, "internvl": 71, "internvl_rms": 73, "lfm3_vl": 83}.get(kind, 67))
vision = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, image_size=64, patch_size=8,
              hidden_act="gelu_pytorch_tanh", layer_norm_eps=1e-6)
if kind == "gemma3":
    # Six layers: Gemma 3's pattern of five sliding-window layers and one global layer (llama.cpp assumes it).
    text = dict(vocab_size=262208, hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=2, num_key_value_heads=1,
                head_dim=32, query_pre_attn_scalar=32, sliding_window=512, max_position_embeddings=1024, rms_norm_eps=1e-6,
                layer_types=["sliding_attention"] * 5 + ["full_attention"])
    config = Gemma3Config(text_config=text, vision_config=dict(vision, model_type="siglip_vision_model", vision_use_head=False), mm_tokens_per_image=4,
                          boi_token_index=255999, eoi_token_index=256000, image_token_index=262144, tie_word_embeddings=True)
    config.architectures = ["Gemma3ForConditionalGeneration"]
    model = Gemma3ForConditionalGeneration(config).eval()
elif kind == "gemma4":
    text = dict(vocab_size=262144, hidden_size=64, intermediate_size=96, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                head_dim=16, global_head_dim=32, hidden_size_per_layer_input=0, num_kv_shared_layers=0,
                layer_types=["sliding_attention", "full_attention"] * 2, sliding_window=8, max_position_embeddings=1024,
                final_logit_softcapping=30.0, rms_norm_eps=1e-6, tie_word_embeddings=False, use_bidirectional_attention="vision",
                rope_parameters={"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
                                 "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}})
    vision_g = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, head_dim=16,
                    global_head_dim=16, patch_size=16, pooling_kernel_size=3, position_embedding_size=64, standardize=True, rms_norm_eps=1e-6,
                    rope_parameters={"rope_theta": 100.0, "rope_type": "default"}, hidden_activation="gelu_pytorch_tanh")
    config = Gemma4Config(text_config=text, vision_config=vision_g, audio_config=None, tie_word_embeddings=False)
    config.architectures = ["Gemma4ForConditionalGeneration"]
    model = Gemma4ForConditionalGeneration(config).eval()
elif kind == "lfm2_vl":
    text = dict(model_type="lfm2", vocab_size=65536, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                num_key_value_heads=2, layer_types=["conv", "conv", "full_attention", "conv"], conv_L_cache=3, norm_eps=1e-5,
                rope_parameters={"rope_type": "default", "rope_theta": 1000000.0}, max_position_embeddings=2048, block_auto_adjust_ff_dim=False,
                tie_word_embeddings=True)
    vision_l = dict(model_type="siglip2_vision_model", hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                    patch_size=16, num_patches=16, hidden_act="gelu_pytorch_tanh", layer_norm_eps=1e-6, vision_use_head=False)
    config = Lfm2VlConfig(text_config=text, vision_config=vision_l, downsample_factor=2, projector_hidden_size=48, projector_bias=True,
                          projector_use_layernorm=True, image_token_id=396, tie_word_embeddings=True)
    config.architectures = ["Lfm2VlForConditionalGeneration"]
    model = Lfm2VlForConditionalGeneration(config).eval()
elif kind == "lfm3_vl":
    text = dict(model_type="lfm3", vocab_size=128000, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                num_key_value_heads=2, head_dim=16, layer_types=["conv", "full_attention", "conv", "sliding_attention"], conv_L_cache=7,
                conv_bias=False, norm_eps=1e-5, sliding_window=256, use_sandwich_norm=True, max_position_embeddings=4096,
                rope_parameters={"full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
                                 "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}},
                bos_token_id=124894, eos_token_id=124900, pad_token_id=124893, tie_word_embeddings=True)
    vision_l = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1, patch_size=16,
                    temporal_patch_size=2, spatial_merge_size=2, layer_types=["conv", "full_attention", "conv"], conv_kernel_size=3, norm_eps=1e-5,
                    rope_parameters={"rope_type": "axial", "rope_theta": 1000000.0})
    config = Lfm3VlConfig(text_config=text, vision_config=vision_l, projector_hidden_size=48, projector_bias=True, projector_hidden_act="gelu",
                          image_token_id=125030, video_token_id=125029, vision_start_token_id=125009, vision_end_token_id=125010,
                          tie_word_embeddings=True)
    config.architectures = ["Lfm3VlForConditionalGeneration"]
    model = Lfm3VlForConditionalGeneration(config).eval()
elif kind in ("internvl", "internvl_rms"):
    # The tokenizer has one id beyond the release's vocab_size 151674 (llama.cpp's converter asserts every id fits).
    text = dict(model_type="qwen2", vocab_size=151680, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2, rms_norm_eps=1e-6, rope_theta=1000000.0, max_position_embeddings=2048, tie_word_embeddings=True,
                architectures=["Qwen2ForCausalLM"])
    rms = kind == "internvl_rms"
    vision_i = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, image_size=[64, 64], patch_size=[8, 8],
                    hidden_act="gelu", layer_norm_eps=1e-6, attention_bias=not rms, norm_type="rms_norm" if rms else "layer_norm", use_qk_norm=rms,
                    layer_scale_init_value=0.1, use_mean_pooling=True)
    config = InternVLConfig(text_config=text, vision_config=vision_i, downsample_ratio=0.5, projector_hidden_act="gelu", image_seq_length=16,
                            image_token_id=151667, vision_feature_layer=-1, vision_feature_select_strategy="default", tie_word_embeddings=True)
    config.architectures = ["InternVLForConditionalGeneration"]
    model = InternVLForConditionalGeneration(config).eval()
else:
    text = dict(vocab_size=49280, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                rms_norm_eps=1e-5, rope_theta=100000.0, max_position_embeddings=2048, tie_word_embeddings=False, model_type="llama")
    config = Idefics3Config(text_config=text, vision_config=dict(vision, max_image_size={"longest_edge": 64}), scale_factor=2, image_token_id=49190,
                            tie_word_embeddings=False)
    config.architectures = ["Idefics3ForConditionalGeneration"]
    model = Idefics3ForConditionalGeneration(config).eval()

with torch.no_grad():
    for name, p in model.named_parameters():
        if kind == "lfm2_vl" and "conv.conv" in name:
            p.normal_(0, 0.3)
        elif kind == "lfm3_vl" and "spatial_conv" in name:
            p.normal_(0, 0.3)
        elif "lambda_" in name:
            # InternViT's layer scale: per-channel factors around 0.5, so that both residual branches matter.
            p.copy_(0.5 + torch.randn_like(p) * 0.2)
        elif kind == "gemma4" and (name.endswith("std_scale") or ("norm" in name and p.dim() == 1)):
            # Gemma 4's norms and the standardization scale multiply by the weight itself.
            p.copy_(1.0 + 0.2 * torch.randn_like(p))
        elif kind == "gemma4" and "position_embedding_table" in name:
            p.normal_(0, 0.5)
        elif kind == "gemma4" and "embed_tokens" in name:
            p.normal_(0, 0.5)
        elif kind == "gemma4" and p.dim() >= 2:
            p.normal_(0, 1.5 / p.shape[-1] ** 0.5)
        elif "cls_token" in name or "position_embeddings" in name:
            p.normal_(0, 0.5)
        elif "norm" in name and name.endswith("weight"):
            # Gemma's RMS norms store w with the scale 1 + w; SigLIP's LayerNorms the scale itself.
            p.copy_((torch.randn_like(p) * 0.1) + (0.0 if "language_model" in name and kind == "gemma3" else 1.0))
            if "soft_emb_norm" in name:
                p.copy_(torch.randn_like(p) * 0.1)
        elif name.endswith("bias"):
            p.normal_(0, 0.05)
        else:
            p.normal_(0, 0.08)

        if kind == "lfm3_vl" and "patch_embed" in name:
            # llama.cpp's converter stores the patchifier in f16: f16-exact values, so the GGUF and the checkpoint share one reference.
            p.copy_(p.half().float())

model.save_pretrained(out, safe_serialization=True)
if kind.startswith("internvl"):
    # transformers 5 writes the legacy names (vision_tower.*, language_model.model.*); llama.cpp's converter reads the current ones
    # (model.vision_tower.*, model.multi_modal_projector.*, model.language_model.*), which transformers loads as well.
    from safetensors.torch import load_file, save_file
    path = os.path.join(out, "model.safetensors")
    renamed = {}
    for k, v in load_file(path).items():
        if k.startswith("language_model.model."):
            k = "model.language_model." + k[len("language_model.model."):]
        elif k.startswith("language_model.lm_head."):
            k = "lm_head." + k[len("language_model.lm_head."):]
        elif k.startswith(("vision_tower.", "multi_modal_projector.")):
            k = "model." + k
        renamed[k] = v
    save_file(renamed, path, metadata={"format": "pt"})
    # transformers drops the sub-config architectures; llama.cpp's converter picks its InternVL classes by them.
    cfg = json.load(open(os.path.join(out, "config.json")))
    cfg["vision_config"]["architectures"] = ["InternVisionModel"]
    cfg["text_config"]["architectures"] = ["Qwen2ForCausalLM"]
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
if kind == "lfm3_vl":
    # transformers saves the release's tensor names (patchifier, q_layernorm, ...); llama.cpp's converter also reads the release's config keys.
    cfg = json.load(open(os.path.join(out, "config.json")))
    cfg.update(downsample_factor=2, projector_layer_norm_eps=1e-6)
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
if kind in ("gemma3", "lfm2_vl"):
    # The Hub's (transformers 4) tensor names, which llama.cpp's converter expects and transformers 5 still loads.
    from safetensors.torch import load_file, save_file
    path = os.path.join(out, "model.safetensors")
    tensors = load_file(path)
    tower = "vision_tower." if kind == "gemma3" else "model.vision_tower."
    save_file({(tower + "vision_model." + k[len(tower):] if k.startswith(tower) else k): v for k, v in tensors.items()}, path,
              metadata={"format": "pt"})
for f in os.listdir(tokenizer_dir):
    if f.endswith((".json", ".model", ".txt", ".jinja")) and f not in ("config.json", "model.safetensors.index.json", "generation_config.json"):
        shutil.copy(os.path.join(tokenizer_dir, f), os.path.join(out, f))

if kind == "lfm3_vl":
    # The Qwen2-VL image processor of transformers' lfm3_vl, scaled to the tiny tower: images of 4..64 tokens.
    pre = dict(image_processor_type="Qwen2VLImageProcessor", do_convert_rgb=True, do_normalize=True, do_rescale=True, do_resize=True,
               image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5], merge_size=2, patch_size=16, temporal_patch_size=2, resample=3,
               rescale_factor=1 / 255, size={"shortest_edge": 4 * 1024, "longest_edge": 64 * 1024})
    json.dump(pre, open(os.path.join(out, "preprocessor_config.json"), "w"), indent=2)
    json.dump({"image_processor": pre, "processor_class": "Lfm3VlProcessor"}, open(os.path.join(out, "processor_config.json"), "w"), indent=2)
    print("wrote", out)
    sys.exit(0)
if kind == "gemma4":
    # Gemma 4 keeps its image processor settings in processor_config.json; the tests bypass the resize.
    print("wrote", out)
    sys.exit(0)
pre = json.load(open(os.path.join(out, "preprocessor_config.json")))
proc = json.load(open(os.path.join(out, "processor_config.json"))) if os.path.exists(os.path.join(out, "processor_config.json")) else {}
if kind == "gemma3":
    pre.update(size={"height": 64, "width": 64}, image_seq_length=4)
    proc.update(image_seq_length=4)
elif kind == "gemma4":
    pass
elif kind == "lfm2_vl":
    # 128-pixel tiles of 8×8 patches (16 tokens each), images of 4..16 tokens.
    pre.update(tile_size=128, min_image_tokens=4, max_image_tokens=16, max_num_patches=64)
elif kind.startswith("internvl"):
    # 64-pixel tiles of 8×8 patches (16 tokens each); the model's dynamic tiling (up to 12 tiles plus the thumbnail).
    pre.update(size={"height": 64, "width": 64}, crop_to_patches=True, min_patches=1, max_patches=12)
    proc.update(image_seq_length=16)
else:
    pre.update(size={"longest_edge": 128}, max_image_size={"longest_edge": 64})
    proc.update(image_seq_len=16)
json.dump(pre, open(os.path.join(out, "preprocessor_config.json"), "w"), indent=2)
json.dump(proc, open(os.path.join(out, "processor_config.json"), "w"), indent=2)
print("wrote", out)
