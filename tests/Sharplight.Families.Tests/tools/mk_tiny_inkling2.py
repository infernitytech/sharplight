"""
Builds a tiny random Inkling 2 Mini checkpoint (Thinking Machines, transformers' inkling2_loop) for Sharplight.Families.Tests in the layout of the
published thinkingmachines/Inkling-2-Mini checkpoint (model_type inkling2_loop, the text model's config in text_config with the release's keys,
tensors below model.llm. as transformers' save_pretrained writes them back: fused interleaved expert gate/up projections, the padded unembedding,
the loop's message queries as two [2 * loop layers, hidden] tensors; float32, experts unquantized, no vision or MTP weights), with the GPT-2 style
tokenizer of tiny-random-GPTNeoXForCausalLM (vocabulary 1024), and writes its transformers reference (greedy ids, prompt logits in
reference_logits.json):

  tiny-random-inkling2   8 layers in attention-residual blocks of 2, sliding-window layers (window 8, one kv head) and full layers (two kv
                         heads, relative-bias extent 16) alternating; per-token attention sinks, gated outputs, q / k / relative-state L2
                         clips (thresholds 2 and 1, so some heads are clipped), the log-floor scaling (floor 8, passed by the prompt), static
                         short convolutions on the sliding layers' keys and values and per-token (dynamic) ones on the full layers', residual
                         convolutions of the attention and MLP outputs, MoE with 8 experts (top 2, sigmoid router with a selection bias,
                         route scale 2.5) and softcapped SwiGLU (caps 1.5 and 2), the loop over layers 2-5 run 3 times with message gates,
                         final logit softcap 10 and the unpadded vocabulary of 1000 tokens.

  tiny-random-inkling2-wide   (variant wide, #918) the loop model at hidden size 192: wide enough for llama.cpp's Inkling 2 DSpark drafter graph
                         (its rnn_hidden Markov head needs a hidden size of at least 130); mk_tiny_inkling2_dspark.py adds the drafter.

  tiny-random-inkling2-small   (variant small) Inkling-2-Small (transformers' inkling2, model_type inkling2): the same blocks without the
                         loop (8 layer passes).

  tiny-random-inkling2-small-vl   (variant small-vl) the full Inkling2ForConditionalGeneration: the text model of small (same config) plus a real vision
                         tower in the release's layout (model.visual.backbone.* / proj_in / proj_out): 2 layers of width 32 and 4 heads, patch 8,
                         merge 2 (one language model token per 16x16 pixel block), position grid 4x4, projector width 48, layer scales around
                         0.5. The tokenizer gets the image placeholder "<|unused_200054|>" as an added special token (the tiny vocabulary has no
                         free id, so it replaces the BPE token of id 999, the last id of the unpadded vocabulary, which llama.cpp keeps in its vocab) and
                         config.image_token_id points to it; preprocessor_config.json / processor_config.json as the release's (16x16 size).
                         (llama.cpp's mmproj converter keeps every vision tensor f32 with --outtype f32.) Its image reference
                         (reference_image.json) comes from hf_image_reference.py (inkling2 branch), see below.

The reference is transformers 5.24's Inkling2LoopForCausalLM (Inkling2ForCausalLM for small; eager attention, float32) loaded from the saved
checkpoint through transformers' conversion mapping (it agrees with the model it was saved from up to float rounding).

    python mk_tiny_inkling2.py <models/hf directory> [seed] [loop|wide|small|small-vl]   (wide: seed 3, the largest margin among 1-8)

The vision-language checkpoint, its image reference and its GGUF files (seed 2, the default of small-vl, has the largest greedy margin among 1-8):

    python mk_tiny_inkling2.py ~/models/hf 2 small-vl
    python hf_image_reference.py ~/models/hf/tiny-random-inkling2-small-vl 96 64 --new-tokens 16
    python convert_tiny_gguf.py <llama.cpp> ~/models/hf/tiny-random-inkling2-small-vl ~/models/gguf/tiny-random-inkling2-small-vl-f32.gguf
    python <llama.cpp>/convert_hf_to_gguf.py ~/models/hf/tiny-random-inkling2-small-vl --mmproj --outtype f32 \\
        --outfile ~/models/gguf/mmproj-tiny-random-inkling2-small-vl-f32.gguf
"""
import json, os, shutil, sys
import torch
from transformers import AutoTokenizer
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2ForCausalLM
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

root = os.path.expanduser(sys.argv[1])
VARIANT = sys.argv[3] if len(sys.argv) > 3 else "loop"
VL = VARIANT == "small-vl"
SMALL = VARIANT in ("small", "small-vl")
WIDE = VARIANT == "wide"
HIDDEN = 192 if WIDE else 64
IMAGE_TOKEN, IMAGE_TOKEN_ID = "<|unused_200054|>", 999
# The seeds with the largest greedy margin among 1-8.
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else (2 if VL else 3 if SMALL else 8)
out = os.path.join(root, "tiny-random-inkling2-small-vl" if VL else "tiny-random-inkling2-small" if SMALL else "tiny-random-inkling2-wide" if WIDE else "tiny-random-inkling2")
tokenizer_dir = os.path.join(root, "tiny-random-GPTNeoXForCausalLM")
PROMPT = "The capital of France is a city that, in the year 1900 and beyond, was known for many things such as art"
NEW_TOKENS = 24
LAYERS = 8
SLIDING = [i % 2 == 0 for i in range(LAYERS)]

# The release's keys (intermediate_size is the experts' width, loop_config the loop).
text = dict(
    model_type="inkling2_loop_text", vocab_size=1024, unpadded_vocab_size=1000, hidden_size=HIDDEN, num_hidden_layers=LAYERS, num_attention_heads=4,
    num_key_value_heads=2, head_dim=16, swa_num_attention_heads=4, swa_num_key_value_heads=1, swa_head_dim=16, sliding_window_size=8, d_rel=4,
    rel_extent=16, log_scaling_n_floor=8, log_scaling_alpha=0.3, rms_norm_eps=1e-6, use_value_norm_no_gamma=True, qk_l2_clip_threshold=2.0,
    rel_l2_clip_threshold=1.0, local_layer_ids=[i for i in range(LAYERS) if SLIDING[i]],
    layer_types=["hybrid_sliding" if s else "hybrid" for s in SLIDING], sconv_kernel_size=4, final_logit_softcapping=10.0,
    n_layers_per_attn_res_block=2, attn_res_normalize_values=True, n_routed_experts=8, num_experts_per_tok=2, n_shared_experts=0,
    intermediate_size=32, mlp_gate_softcap=1.5, mlp_up_softcap=2.0, route_scale=2.5, use_gate_bias=True, model_max_length=4096,
    bos_token_id=0, eos_token_id=0,
    loop_config=dict(core_start=2, core_end=6, num_passes=3, gate_rank=8, is_varloop=False),
)
if SMALL:
    del text["loop_config"]
    text["model_type"] = "inkling2_text"
TextConfig, CausalLM = (Inkling2TextConfig, Inkling2ForCausalLM) if SMALL else (Inkling2LoopTextConfig, Inkling2LoopForCausalLM)

vision = dict(model_type="inkling2_vision", hidden_size=32, num_hidden_layers=2, num_attention_heads=4, native_patch_size=8, adapter_merge_size=2,
              posemb_grid_size=4, projection_hidden_dim=48, projector_bias=False, mlp_ratio=2.0, layer_norm_eps=1e-5, temporal_patch_size=2,
              text_hidden_size=64, rope_parameters=dict(rope_type="axial", rope_theta=10000))
if VL:
    from transformers.models.inkling2.configuration_inkling2 import Inkling2Config
    from transformers.models.inkling2.modeling_inkling2 import Inkling2ForConditionalGeneration
    CausalLM = Inkling2ForConditionalGeneration
    config = Inkling2Config(text_config=text, vision_config=vision, image_token_id=IMAGE_TOKEN_ID)
    for sub in (config, config.text_config, config.vision_config):
        sub._attn_implementation = "eager"
else:
    config = TextConfig(**{k: v for k, v in text.items() if k != "model_type"})
    config._attn_implementation = "eager"
if not SMALL:
    assert (config.loop_layer_index_start, config.loop_layer_index_end, config.loop_num_passes) == (2, 6, 3)
torch.manual_seed(SEED)
model = CausalLM(config).eval()
with torch.no_grad():
    for n, p in model.named_parameters():
        if "vision_tower" in n:
            continue
        if n.endswith("norm.weight") or n.endswith(".scale"):
            p.copy_(1.0 + 0.3 * torch.randn_like(p))
        elif "conv1d" in n or "static_weight" in n:
            p.copy_(0.3 * torch.randn_like(p))
        elif n.endswith(".query"):
            p.copy_(2.0 * torch.randn_like(p))
        elif "relative_position_bias.proj" in n:
            p.copy_(0.5 * torch.randn_like(p))
        elif n.endswith("mlp.gate.weight"):
            p.copy_(0.5 * torch.randn_like(p))
        elif "embed_tokens.weight" in n or "lm_head" in n:
            p.copy_(0.5 * torch.randn_like(p))
        elif "experts" in n:
            p.copy_(0.3 * torch.randn_like(p))
        else:
            p.copy_(0.2 * torch.randn_like(p))
    for layer in (model.model.language_model if VL else model.model).layers:
        layer.mlp.gate.e_score_correction_bias.copy_(0.1 * torch.randn_like(layer.mlp.gate.e_score_correction_bias))
    # Damped so that the layer passes (20 with the loop) do not amplify rounding chaotically (batched decoding rounds differently from single sequences).
    for n, p in model.named_parameters():
        if not (n.endswith("norm.weight") or n.endswith(".scale")) and "vision_tower" not in n:
            # The wide variant keeps the activations of width 64 (products sum 3x as many terms).
            p.mul_(0.6 * (64 / HIDDEN) ** 0.5)
    if VL:
        # The vision tower is drawn after the text weights (the text draws are those of the same seed in the other variants' order).
        for n, p in model.model.vision_tower.named_parameters():
            if n.endswith((".lambda_1", ".lambda_2")):
                p.copy_(0.5 + 0.3 * torch.randn_like(p))
            elif n.endswith(("class_embedding", "cls_position_embedding", "position_embedding.weight")):
                p.copy_(0.5 * torch.randn_like(p))
            elif "layernorm" in n or "pre_layernorm" in n:
                p.copy_(1.0 + 0.3 * torch.randn_like(p) if n.endswith("weight") else 0.1 * torch.randn_like(p))
            elif n.endswith(".bias"):
                p.copy_(0.1 * torch.randn_like(p))
            else:
                p.copy_(0.2 * 0.6 * torch.randn_like(p))

os.makedirs(out, exist_ok=True)
model.save_pretrained(out)
for f in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]:
    shutil.copy(os.path.join(tokenizer_dir, f), out)
if VL:
    # The tiny vocabulary is full (1024 BPE tokens), so the placeholder replaces the token of id IMAGE_TOKEN_ID (no merge may build on it).
    path = os.path.join(out, "tokenizer.json")
    tok = json.load(open(path))
    vocab, merges = tok["model"]["vocab"], tok["model"]["merges"]
    old = next(t for t, i in vocab.items() if i == IMAGE_TOKEN_ID)
    parts = lambda m: m.split(" ") if isinstance(m, str) else list(m)
    assert not any(old in parts(m) for m in merges), "token %r is part of a merge" % old
    del vocab[old]
    vocab[IMAGE_TOKEN] = IMAGE_TOKEN_ID   # a hole in the vocabulary would make tokenizers renumber the added token
    tok["model"]["merges"] = [m for m in merges if "".join(parts(m)) != old]
    tok["added_tokens"].append(dict(id=IMAGE_TOKEN_ID, content=IMAGE_TOKEN, single_word=False, lstrip=False, rstrip=False, normalized=False, special=True))
    json.dump(tok, open(path, "w"), indent=2, ensure_ascii=False)
    path = os.path.join(out, "tokenizer_config.json")
    cfg = json.load(open(path))
    cfg["added_tokens_decoder"] = {**cfg.get("added_tokens_decoder", {}), str(IMAGE_TOKEN_ID): dict(
        content=IMAGE_TOKEN, lstrip=False, normalized=False, rstrip=False, single_word=False, special=True)}
    cfg["image_token"] = IMAGE_TOKEN
    json.dump(cfg, open(path, "w"), indent=2)
    json.dump({"image_processor": {"do_convert_rgb": True, "do_normalize": True, "do_rescale": True, "image_mean": [0.5, 0.5, 0.5],
                                   "image_processor_type": "Inkling2ImageProcessor", "image_std": [0.5, 0.5, 0.5],
                                   "rescale_factor": 0.00392156862745098, "size": {"height": 16, "width": 16}},
               "image_token": IMAGE_TOKEN, "processor_class": "Inkling2Processor"}, open(os.path.join(out, "processor_config.json"), "w"), indent=2)
# The vision tower is not part of the tiny model; its config only has to agree with the text width.
published = dict(architectures=["Inkling2ForConditionalGeneration" if SMALL else "Inkling2LoopForConditionalGeneration"],
                 model_type="inkling2" if SMALL else "inkling2_loop", eos_token_id=0, text_config=text,
                 vision_config=vision if VL else dict(model_type="inkling2_vision", text_hidden_size=HIDDEN), torch_dtype="float32")
if VL:
    published["image_token_id"] = IMAGE_TOKEN_ID
json.dump(published, open(os.path.join(out, "config.json"), "w"), indent=2)
for f in ["generation_config.json"]:
    if os.path.exists(os.path.join(out, f)):
        os.remove(os.path.join(out, f))

tokenizer = AutoTokenizer.from_pretrained(out)
if VL:
    assert tokenizer.convert_tokens_to_ids(IMAGE_TOKEN) == IMAGE_TOKEN_ID
    config = type(config).from_pretrained(out)   # the published config.json, as the reference loads it
    config._attn_implementation = "eager"
    for sub in (config.text_config, config.vision_config):
        sub._attn_implementation = "eager"
prompt_ids = tokenizer(PROMPT, return_tensors="pt").input_ids
check = CausalLM.from_pretrained(out, config=config, dtype=torch.float32).eval()
with torch.no_grad():
    # Equal up to float rounding (the reloaded weights are laid out differently); the reference is the reloaded model.
    assert torch.allclose(check(input_ids=prompt_ids).logits, model(input_ids=prompt_ids).logits, atol=1e-2)
if VL:
    with torch.no_grad():   # the vision tower reloads bit-equal up to rounding as well
        px, grid = torch.randn(6, 16, 16, 3), torch.tensor([[1, 2, 3]])
        assert torch.allclose(torch.cat(check.model.get_image_features(px, grid).pooler_output),
                              torch.cat(model.model.get_image_features(px, grid).pooler_output), atol=1e-4)
model = check

ids = prompt_ids
generated, margins, prompt_logits = [], [], None
with torch.no_grad():
    for _ in range(NEW_TOKENS):
        logits = model(input_ids=ids).logits[0, -1]
        assert logits.shape[0] == text["unpadded_vocab_size"]
        if prompt_logits is None:
            prompt_logits = logits.tolist()
        top = torch.topk(logits, 2)
        margins.append(float(top.values[0] - top.values[1]))
        generated.append(int(top.indices[0]))
        ids = torch.cat([ids, top.indices[:1].view(1, 1)], dim=1)
    # The same continuation decoded with the cache (one token at a time after the prompt) must agree.
    cached = model.generate(prompt_ids, max_new_tokens=NEW_TOKENS, do_sample=False)[0, prompt_ids.shape[1]:].tolist()
print("reference ids:", ",".join(map(str, generated)))
print("cached ids:   ", ",".join(map(str, cached)))
print("min margin: %.5f" % min(margins))
json.dump({"prompt": PROMPT, "prompt_ids": prompt_ids[0].tolist(), "logits": prompt_logits}, open(os.path.join(out, "reference_logits.json"), "w"))
print("wrote", out)
