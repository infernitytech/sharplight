"""
Builds tiny random Kimi vision-language checkpoints (issue #131) in the layouts of the published releases, float32, with the GPT-2 style
tokenizer of tiny-random-GPTNeoXForCausalLM (1024 tokens) plus the media tokens at 1024..1028 (vocabulary 1032):

  tiny-random-kimi-vl      Kimi-VL-A3B (KimiVLForConditionalGeneration, remote code): MoonViT (LayerNorm blocks, fused wqkv with bias, complex
                           2-D rope, learned 8×8 position grid resampled bicubically, final LayerNorm), the 2×2 patch merger and
                           multi_modal_projector (LayerNorm per patch, linear_1, exact GELU, linear_2); a DeepSeek-V3 text model (MLA, MoE).
  tiny-random-kimi-k25-vl  Kimi K2.5 (KimiK25ForConditionalGeneration; transformers' native kimi_k25 loads the original layout): the same tower
                           with mm_projector.{pre_norm,proj.0,proj.2}; the same DeepSeek-V3 text model.
  tiny-random-kimi-k31-vl  Kimi K3.1's tower only (KimiK31ForConditionalGeneration, no public modeling code): RMS norms, no biases, a wider
                           qkv (qkv_hidden_size 96 for hidden 64, head_dim 24), bilinear position grid and patchmergerv2 (proj.0, exact GELU,
                           proj.2, the RMS norm post_norm); text_config is the DeepSeek-V3 one (for the converter's projection width), there are
                           no text weights: convert it with --mmproj only and pair it with the K2.5 text GGUF.

The tower weights come from transformers' native Kimi_K25 model (seeded), written back in the original layout (fused wqkv with the complex
rope's row order, norm0 / norm1, mlp.fc0 / fc1, wo); the generator loads the K2.5 checkpoint again with transformers and checks that its
outputs are unchanged.

    python mk_tiny_kimi_vl.py <models/hf directory>
    python mk_tiny_kimi_vl.py <models/hf directory> --native   (issue #168)

--native loads tiny-random-kimi-k25-vl with transformers and writes its state dict as is to tiny-random-kimi-k25-vl-native: transformers'
native kimi_k25 names (model.vision_tower.layers.N.attn.{q,k,v}_proj with the q / k rows permuted by PermuteForRope, model.mm_projector.in_proj /
out_proj, fused experts), with the K2.5 checkpoint's config, tokenizer, preprocessor and reference_image.json (the same model).
--native also writes tiny-random-kimi-k31-vl-k25text: the K3.1 tower and projector of tiny-random-kimi-k31-vl with the K2.5 text model (config
kimi_k25 with K3.1's vision_config and preprocessor; the libmtmd reference-kimi-*.bin files of the K3.1 tower), the safetensors counterpart of
pairing the K3.1 mmproj with the K2.5 text GGUF.
"""
import json, os, shutil, sys
import torch
from safetensors.torch import save_file

root = os.path.expanduser(sys.argv[1])
tokenizer_dir = os.path.join(root, "tiny-random-GPTNeoXForCausalLM")
MEDIA = ["<|media_start|>", "<|media_content|>", "<|media_pad|>", "<|media_end|>", "<|media_begin|>"]
VOCAB = 1032
TEXT = dict(model_type="deepseek_v3", vocab_size=VOCAB, hidden_size=64, intermediate_size=96, moe_intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=4, q_lora_rank=48, kv_lora_rank=32, qk_nope_head_dim=16, qk_rope_head_dim=8, v_head_dim=16,
            n_routed_experts=4, num_experts_per_tok=2, n_group=1, topk_group=1, n_shared_experts=1, first_k_dense_replace=1,
            routed_scaling_factor=2.5, scoring_func="sigmoid", topk_method="noaux_tc", norm_topk_prob=True, max_position_embeddings=256, rope_theta=10000.0, bos_token_id=0, eos_token_id=0, tie_word_embeddings=False)
VISION = dict(patch_size=14, pos_emb_height=8, pos_emb_width=8, num_attention_heads=4, num_hidden_layers=2, hidden_size=64, intermediate_size=96)


def write_tokenizer(out):
    tok = json.load(open(os.path.join(tokenizer_dir, "tokenizer.json")))
    for i, t in enumerate(MEDIA):
        tok["added_tokens"].append(dict(id=1024 + i, content=t, single_word=False, lstrip=False, rstrip=False, normalized=False, special=True))
    json.dump(tok, open(os.path.join(out, "tokenizer.json"), "w"))
    json.dump(dict(tokenizer_class="PreTrainedTokenizerFast", bos_token="<|endoftext|>", eos_token="<|endoftext|>", unk_token="<|endoftext|>",
                   model_max_length=2048, added_tokens_decoder={str(1024 + i): dict(content=t, special=True, normalized=False, lstrip=False, rstrip=False,
                                                                                    single_word=False) for i, t in enumerate(MEDIA)}),
              open(os.path.join(out, "tokenizer_config.json"), "w"))


def original_layout(state, heads):
    """transformers' native kimi_k25 names → the published checkpoint's (fused wqkv with q / k rows back in the complex rope's order)."""
    out = {}
    def unpermute(t):
        # Inverse of PermuteForRope: per head [2, D/2] (rotate-half halves) → [D/2, 2] (complex pairs).
        d0 = t.shape[0]
        half = d0 // heads // 2
        return t.view(heads, 2, half, *t.shape[1:]).transpose(1, 2).reshape(t.shape)
    layers = {}
    for k, v in state.items():
        if k.startswith("model.language_model.") and k.endswith("mlp.experts.gate_up_proj"):
            # Fused experts [E, 2·I, H] (gate | up) → the published per-expert projections.
            base = "language_model.model." + k[len("model.language_model."):-len("gate_up_proj")]
            inter = v.shape[1] // 2
            for e in range(v.shape[0]):
                out[f"{base}{e}.gate_proj.weight"] = v[e, :inter]
                out[f"{base}{e}.up_proj.weight"] = v[e, inter:]
        elif k.startswith("model.language_model.") and k.endswith("mlp.experts.down_proj"):
            base = "language_model.model." + k[len("model.language_model."):-len("down_proj")]
            for e in range(v.shape[0]):
                out[f"{base}{e}.down_proj.weight"] = v[e]
        elif k.startswith("model.language_model."):
            out["language_model.model." + k[len("model.language_model."):]] = v
        elif k == "lm_head.weight":
            out["language_model.lm_head.weight"] = v
        elif k.startswith("model.vision_tower.layers."):
            rest = k[len("model.vision_tower.layers."):]
            il, name = rest.split(".", 1)
            if name.startswith(("attn.q_proj", "attn.k_proj", "attn.v_proj")):
                layers.setdefault(il, {})[name] = v
                continue
            name = {"norm1.weight": "norm0.weight", "norm1.bias": "norm0.bias", "norm2.weight": "norm1.weight", "norm2.bias": "norm1.bias",
                    "mlp.fc1.weight": "mlp.fc0.weight", "mlp.fc1.bias": "mlp.fc0.bias", "mlp.fc2.weight": "mlp.fc1.weight", "mlp.fc2.bias": "mlp.fc1.bias",
                    "attn.proj.weight": "wo.weight", "attn.proj.bias": "wo.bias"}[name]
            out[f"vision_tower.encoder.blocks.{il}.{name}"] = v
        elif k.startswith("model.vision_tower.final_layernorm."):
            out["vision_tower.encoder." + k[len("model.vision_tower."):]] = v
        elif k == "model.vision_tower.patch_embed.pos_emb.position_embeddings":
            out["vision_tower.patch_embed.pos_emb.weight"] = v
        elif k.startswith("model.vision_tower.patch_embed.proj."):
            out["vision_tower.patch_embed.proj." + k.rsplit(".", 1)[1]] = v
        elif k.startswith("model.mm_projector."):
            name = k[len("model.mm_projector."):].replace("in_proj.", "proj.0.").replace("out_proj.", "proj.2.")
            out["mm_projector." + name] = v
        elif "time_position_embeddings" in k:
            continue
        else:
            raise KeyError(k)
    for il, p in layers.items():
        for kind in ("weight", "bias"):
            out[f"vision_tower.encoder.blocks.{il}.wqkv.{kind}"] = torch.cat(
                [unpermute(p[f"attn.q_proj.{kind}"]), unpermute(p[f"attn.k_proj.{kind}"]), p[f"attn.v_proj.{kind}"]], dim=0)
    return {k: v.contiguous() for k, v in out.items()}


def native_model(seed):
    from transformers import Kimi_K25Config, Kimi_K25ForConditionalGeneration
    cfg = Kimi_K25Config(text_config=dict(TEXT), vision_config=dict(VISION, rope_parameters={"rope_type": "axial", "rope_theta": 10000.0}),
                         projection_hidden_size=VISION["hidden_size"], image_token_id=1026, tie_word_embeddings=False)
    torch.manual_seed(seed)
    model = Kimi_K25ForConditionalGeneration(cfg).eval()
    with torch.no_grad():
        # Visible weights: the default init leaves zero biases and unit norms.
        # Visible weights (the default init's 0.02 leaves flat logits): matrices of scale 0.15 in the text model, 0.1 in the tower, 0.05 for the
        # patch convolution, 0.08 in the projector; biases 0.1, norms 1 ± 0.1; the position grid keeps its unit scale.
        for name, p in model.named_parameters():
            if "position_embeddings" in name:
                continue
            if name.endswith("bias"):
                p.copy_(torch.randn_like(p) * 0.1)
            elif "norm" in name or "layernorm" in name:
                p.copy_(1 + torch.randn_like(p) * 0.1)
            elif "patch_embed" in name:
                p.copy_(torch.randn_like(p) * 0.05)
            elif "mm_projector" in name:
                p.copy_(torch.randn_like(p) * 0.08)
            elif "vision_tower" in name:
                p.copy_(torch.randn_like(p) * 0.1)
            else:
                p.copy_(torch.randn_like(p) * 0.15)
    return model


def vision_config_original(extra=None):
    v = dict(model_type="moonvit", patch_size=14, num_attention_heads=VISION["num_attention_heads"], num_hidden_layers=VISION["num_hidden_layers"],
             hidden_size=VISION["hidden_size"], intermediate_size=VISION["intermediate_size"], init_pos_emb_height=8, init_pos_emb_width=8,
             merge_kernel_size=[2, 2])
    v.update(extra or {})
    return v


def kimi_vl(model, out):
    os.makedirs(out, exist_ok=True)
    state = original_layout(model.state_dict(), VISION["num_attention_heads"])
    state = {("multi_modal_projector." + k[len("mm_projector."):].replace("proj.0.", "linear_1.").replace("proj.2.", "linear_2.")
              if k.startswith("mm_projector.") else k): v for k, v in state.items()}
    save_file(state, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    text = dict(TEXT)
    config = dict(architectures=["KimiVLForConditionalGeneration"], model_type="kimi_vl", vision_config=vision_config_original(), text_config=text,
                  media_placeholder_token_id=1026, vocab_size=VOCAB, tie_word_embeddings=False, ignore_index=-100, torch_dtype="float32")
    json.dump(config, open(os.path.join(out, "config.json"), "w"), indent=2)
    json.dump({"in_token_limit": 4096, "patch_size": 14, "num_pooled_tokens": 1024, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
               "pad_input": True}, open(os.path.join(out, "preprocessor_config.json"), "w"), indent=2)
    write_tokenizer(out)


def kimi_k25(model, out):
    from transformers import Kimi_K25ForConditionalGeneration
    os.makedirs(out, exist_ok=True)
    save_file(original_layout(model.state_dict(), VISION["num_attention_heads"]), os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    # Native keys (transformers) and the published ones (llama.cpp's converter reads vt_* / init_pos_emb_*).
    vision = dict(VISION, rope_parameters={"rope_type": "axial", "rope_theta": 10000.0}, merge_kernel_size=[2, 2], vt_hidden_size=VISION["hidden_size"],
                  vt_intermediate_size=VISION["intermediate_size"], vt_num_attention_heads=VISION["num_attention_heads"],
                  vt_num_hidden_layers=VISION["num_hidden_layers"], init_pos_emb_height=8, init_pos_emb_width=8, init_pos_emb_time=4,
                  mm_hidden_size=VISION["hidden_size"], mm_projector_type="patchmerger", projector_hidden_act="gelu", projector_ln_eps=1e-5,
                  text_hidden_size=TEXT["hidden_size"])
    config = dict(architectures=["KimiK25ForConditionalGeneration"], model_type="kimi_k25", vision_config=vision, text_config=dict(TEXT),
                  projection_hidden_size=VISION["hidden_size"], image_token_id=1026, media_placeholder_token_id=1026, tie_word_embeddings=False,
                  bos_token_id=0, eos_token_id=0, dtype="float32")
    json.dump(config, open(os.path.join(out, "config.json"), "w"), indent=2)
    json.dump({"media_proc_cfg": {"in_patch_limit": 16384, "patch_size": 14, "merge_kernel_size": 2, "patch_limit_on_one_side": 512,
                                  "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}},
              open(os.path.join(out, "preprocessor_config.json"), "w"), indent=2)
    write_tokenizer(out)
    # Round trip: the original layout must load back to the same model.
    back = Kimi_K25ForConditionalGeneration.from_pretrained(out, dtype=torch.float32).eval()
    ids = torch.tensor([[5, 7, 1026, 1026, 9]])
    pv = torch.randn(4 * 4, 3, 14, 14)
    grid = torch.tensor([[1, 4, 4]])
    with torch.no_grad():
        ids = torch.tensor([[5, 7] + [1026] * 4 + [9]])
        a = model(input_ids=ids, pixel_values=pv, image_grid_thw=grid).logits
        b = back(input_ids=ids, pixel_values=pv, image_grid_thw=grid).logits
    assert (a - b).abs().max() < 1e-5, (a - b).abs().max()
    print("kimi-k25 round trip ok")


def kimi_k31(out, seed=3):
    os.makedirs(out, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    H, Q, F, L = VISION["hidden_size"], 96, VISION["intermediate_size"], VISION["num_hidden_layers"]
    def r(*shape, s=0.1):
        return (torch.randn(*shape, generator=g) * s).contiguous()
    state = {"vision_tower.patch_embed.proj.weight": r(H, 3, 14, 14, s=0.05), "vision_tower.patch_embed.pos_emb.weight": r(8, 8, H, s=0.5),
             "vision_tower.encoder.final_layernorm.weight": 1 + r(H)}
    for il in range(L):
        p = f"vision_tower.encoder.blocks.{il}."
        state.update({p + "norm0.weight": 1 + r(H), p + "norm1.weight": 1 + r(H), p + "wqkv.weight": r(3 * Q, H, s=0.15), p + "wo.weight": r(H, Q, s=0.15),
                      p + "mlp.fc0.weight": r(F, H, s=0.15), p + "mlp.fc1.weight": r(H, F, s=0.15)})
    state.update({"mm_projector.proj.0.weight": r(4 * H, 4 * H, s=0.08), "mm_projector.proj.2.weight": r(TEXT["hidden_size"], 4 * H, s=0.08),
                  "mm_projector.post_norm.weight": 1 + r(TEXT["hidden_size"])})
    save_file(state, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    vision = dict(patch_size=14, init_pos_emb_height=8, init_pos_emb_width=8, init_pos_emb_time=4, merge_kernel_size=[2, 2], mm_hidden_size=H,
                  mm_projector_type="patchmergerv2", norm_type="rmsnorm", pos_emb_interpolation_mode="bilinear", qkv_hidden_size=Q, vt_hidden_size=H,
                  vt_intermediate_size=F, vt_num_attention_heads=VISION["num_attention_heads"], vt_num_hidden_layers=L, activation_func="gelu_pytorch_tanh",
                  attn_bias=False, linear_bias=False, patch_embed_proj_bias=False, projector_hidden_act="gelu", projector_ln_eps=1e-5,
                  text_hidden_size=TEXT["hidden_size"])
    config = dict(architectures=["KimiK31ForConditionalGeneration"], model_type="kimi_k31", vision_config=vision, text_config=dict(TEXT),
                  media_placeholder_token_id=1026, bos_token_id=0, eos_token_id=0, dtype="float32")
    json.dump(config, open(os.path.join(out, "config.json"), "w"), indent=2)
    json.dump({"media_proc_cfg": {"in_patch_limit": 65536, "patch_size": 14, "merge_kernel_size": 2, "patch_limit_on_one_side": 512,
                                  "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}},
              open(os.path.join(out, "preprocessor_config.json"), "w"), indent=2)
    write_tokenizer(out)


def kimi_k25_native(root):
    from transformers import Kimi_K25ForConditionalGeneration
    src, out = os.path.join(root, "tiny-random-kimi-k25-vl"), os.path.join(root, "tiny-random-kimi-k25-vl-native")
    os.makedirs(out, exist_ok=True)
    model = Kimi_K25ForConditionalGeneration.from_pretrained(src, dtype=torch.float32).eval()
    state = {k: v.contiguous() for k, v in model.state_dict().items() if "time_position_embeddings" not in k}
    assert "model.vision_tower.layers.0.attn.q_proj.weight" in state, sorted(state)[:20]
    save_file(state, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    for f in ("config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "reference_image.json"):
        shutil.copy(os.path.join(src, f), out)
    print("kimi-k25 native written")

    from safetensors.torch import load_file
    k31, out = os.path.join(root, "tiny-random-kimi-k31-vl"), os.path.join(root, "tiny-random-kimi-k31-vl-k25text")
    os.makedirs(out, exist_ok=True)
    text = {k: v for k, v in load_file(os.path.join(src, "model.safetensors")).items() if k.startswith("language_model.")}
    tower = load_file(os.path.join(k31, "model.safetensors"))
    save_file({**text, **tower}, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    config = json.load(open(os.path.join(src, "config.json")))
    config["vision_config"] = json.load(open(os.path.join(k31, "config.json")))["vision_config"]
    json.dump(config, open(os.path.join(out, "config.json"), "w"), indent=2)
    for f in ["preprocessor_config.json", "tokenizer.json", "tokenizer_config.json"] + [f for f in os.listdir(k31) if f.startswith("reference-kimi-")]:
        shutil.copy(os.path.join(k31, f), out)
    print("kimi-k31 tower with the k25 text model written")


if "--native" in sys.argv:
    kimi_k25_native(root)
    sys.exit(0)

model = native_model(0)
kimi_vl(model, os.path.join(root, "tiny-random-kimi-vl"))
kimi_k25(model, os.path.join(root, "tiny-random-kimi-k25-vl"))
kimi_k31(os.path.join(root, "tiny-random-kimi-k31-vl"))
print("written")
