#!/usr/bin/env python3
"""Tiny Mistral Large 4 target checkpoints (#877) in the forms mistralai/Mistral-Large-4-1T-A52B ships, plus llama.cpp's conversion and a transformers
reference.

The model is transformers' `MistralLarge4ForConditionalGeneration` (`mistral_large4`, text_config `mistral_large4_text`) with random weights: 8 latent
attention layers without query compression, NoPE layers 3 and 7 (`no_rope_layers`), layer 7 attending layer 3's latent cache (`kv_source_layers`, no
`kv_a_proj_with_mqa` of its own), shared indexer layers 3 and 6 (`indexer_types`), SSMax on the attention and indexer queries, LeRoPE (`rotary_emb.alpha`)
under YaRN without magnitude, a dense first layer, softmax experts with a shared expert, a final logit soft cap and a one-layer Pixtral tower with
Mistral 3's projector (RMS norm, 2x2 patch merger, linear -> GELU -> linear; #927). Block-FP8 weights (E4M3 + an f32 multiplier per 128 x 128 block, the release's `qscale_weight`) are quantized first, so every form
below holds the same values.

Folders in OUT_HF_DIR:
- tiny-random-mistral-large4-hf: config.json + model.safetensors in transformers' names (f32, the FP8 weights dequantized), what save_pretrained
  writes; reference.json beside it (greedy ids and last-position logits of transformers in float32, eager attention), processor_config.json
  (PixtralProcessor: longest edge 32, patch 4, merge 2) and the image references (#927): IMAGE.png and reference-IMAGE.{json,bin} for every
  image of IMAGES (.bin: the image rows the language model receives, [IMG_BREAK] rows included, int32 rows, int32 width, float32 values; .json:
  the expanded prompt ids, the greedy ids after it, the logits of the prompt's last row and of every greedy step, teacher-forced, and the gaps).
- tiny-random-mistral-large4: the release's layout: config.json (with quantization_config and `transformers_weights`), params.json and
  consolidated.safetensors (+ index) in Mistral's native names with FP8 weights, `qscale_weight` scales, the tower (`vision_encoder.*` with
  interleaved q / k rows, `pre_mm_projector_norm`, `patch_merger`, `vision_language_adapter`) and an `mtp_dspark.*` tensor; params.json has the
  release's `vision_encoder` block. transformers loads it (checked here against the hf folder's logits, with an image too, on an f32 copy).
and OUT_GGUF_DIR/tiny-random-mistral-large4-native-f32.gguf: llama.cpp's own `convert_hf_to_gguf.py --mistral-format --outtype f32` of the
consolidated folder (MistralLarge4Model; the tokenizer step, which needs mistral_common and tekken.json, writes a placeholder byte vocabulary) and
OUT_GGUF_DIR/mmproj-tiny-random-mistral-large4-native-f32.gguf, its `--mistral-format --mmproj` (PixtralModel) of the same folder.

Usage: mk_tiny_mistral_large4_hf.py [OUT_HF_DIR] [OUT_GGUF_DIR] [LLAMA_CPP_DIR]
       (defaults ~/models/hf, ~/models/gguf, ~/src/llama.cpp-b12774). Needs torch, transformers >= 5.25 (mistral_large4), safetensors, numpy,
       Pillow and the llama.cpp checkout (Mac mini: ~/venvs/diffusers; fedora-ws: ~/venvs/diffusers-cuda with ~/scratch/llama.cpp-up).
"""
import json
import os
import runpy
import shutil
import sys
import tempfile

import numpy as np
import torch

HOME = os.path.expanduser("~")
OUT_HF = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HOME, "models/hf")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HOME, "models/gguf")
LLAMA = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HOME, "src/llama.cpp-b12774")

from safetensors.torch import save_file  # noqa: E402
from transformers import MistralLarge4Config, MistralLarge4ForConditionalGeneration  # noqa: E402

SEED = int(os.environ.get("ML4_HF_SEED", 886))
HIDDEN, HEADS, NOPE, ROPE, VALUE, LATENT = 64, 4, 16, 16, 16, 32
LAYERS, FFN, EXPERTS, USED, EXPERT_FFN, VOCAB = 8, 96, 4, 2, 32, 512
INDEXER_HEADS, INDEXER_DIM, TOP_K = 16, 32, 6
ROPE_LAYERS = [1, 1, 1, 0, 1, 1, 1, 0]
KV_SOURCE = [0, 1, 2, 3, 4, 5, 6, 3]
INDEXER = ["full", "full", "full", "shared", "full", "full", "shared", "full"]
SOFTCAP, THETA, EPS = 8.0, 10000.0, 1e-5
YARN = {"original_max_position_embeddings": 64, "factor": 4, "beta": 32, "alpha": 1}
PROMPT = [1, 17, 233, 98, 411, 5, 77, 302, 150, 9, 488, 61, 200, 33]
NEW_TOKENS = 12
# The tower: hidden 32, 2 heads, patch 4, images up to 32 pixels a side, 2x2 merge. Tekken's special ids: [IMG] 10, [IMG_BREAK] 12, [IMG_END] 13.
V_HIDDEN, V_HEADS, V_FFN, PATCH, IMAGE_SIZE, MERGE = 32, 2, 64, 4, 32, 2
IMG, IMG_BREAK, IMG_END = 10, 12, 13
SPECIALS = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]",
            "[TOOL_CALLS]", "[IMG]", "<pad>", "[IMG_BREAK]", "[IMG_END]", "[PREFIX]", "[MIDDLE]"]
# name, width, height: one at a whole number of merge units, one the processor shrinks (48x30 -> 32x20 -> 32x24) and one with an odd unit count.
IMAGES = [("sine-32x24", 32, 24), ("cos-48x30", 48, 30), ("ramp-24x16", 24, 16)]
IMAGE_PROMPT = "<s>[INST][IMG]describe the image[/INST]"
# Native names of FP8 weights (the release keeps kv_b, kv_a, the indexer's wk / weights_proj, the router and the norms in bf16).
FP8 = (".attention.wq.weight", ".attention.wo.weight", ".attention.indexer.wq_b.weight", ".feed_forward.w1.weight", ".feed_forward.w2.weight",
       ".feed_forward.w3.weight", ".shared_experts.w1.weight", ".shared_experts.w2.weight", ".shared_experts.w3.weight", ".w1.weight", ".w2.weight",
       ".w3.weight")


def config():
    text = dict(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=FFN, moe_intermediate_size=EXPERT_FFN, num_hidden_layers=LAYERS,
                num_attention_heads=HEADS, num_key_value_heads=HEADS, n_shared_experts=1, n_routed_experts=EXPERTS, num_experts_per_tok=USED,
                kv_lora_rank=LATENT, qk_rope_head_dim=ROPE, qk_nope_head_dim=NOPE, v_head_dim=VALUE, n_group=1, topk_group=1,
                routed_scaling_factor=1.0, max_position_embeddings=4096, rms_norm_eps=EPS, index_topk=TOP_K, index_head_dim=INDEXER_DIM,
                index_n_heads=INDEXER_HEADS, first_k_dense_replace=1, indexer_types=INDEXER, no_rope_layers=ROPE_LAYERS,
                kv_source_layers=KV_SOURCE, final_logit_softcapping=SOFTCAP, tie_word_embeddings=False,
                rope_parameters={"rope_type": "yarn", "rope_theta": THETA, "factor": float(YARN["factor"]),
                                 "original_max_position_embeddings": YARN["original_max_position_embeddings"], "beta_fast": float(YARN["beta"]),
                                 "beta_slow": float(YARN["alpha"]), "attention_factor": 1.0})
    vision = dict(model_type="pixtral", hidden_size=V_HIDDEN, intermediate_size=V_FFN, num_hidden_layers=1, num_attention_heads=V_HEADS,
                  head_dim=V_HIDDEN // V_HEADS, patch_size=PATCH, image_size=IMAGE_SIZE, hidden_act="silu", rope_theta=10000.0)
    return MistralLarge4Config(text_config=text, vision_config=vision, image_token_index=IMG, spatial_merge_size=MERGE, tie_word_embeddings=False)


def randomize(model, rng):
    with torch.no_grad():
        for name, p in model.named_parameters():
            shape = tuple(p.shape)
            if name.endswith("rotary_emb.alpha"):
                v = 0.3 * rng.standard_normal(shape)
            elif name.endswith("softmax_scaling.scale"):
                v = 0.15 * rng.standard_normal(shape)
            elif name.endswith("softmax_scaling.bias"):
                v = 1.0 + 0.2 * rng.standard_normal(shape)
            elif p.ndim == 1 and name.endswith(".bias"):
                v = 0.1 * rng.standard_normal(shape)
            elif p.ndim == 1:
                v = 1.0 + 0.1 * rng.standard_normal(shape)
            else:
                v = rng.standard_normal(shape) / np.sqrt(shape[-1])
            p.copy_(torch.from_numpy(np.asarray(v, dtype=np.float32)))


# transformers name (text model below model.language_model.) -> native name, the inverse of conversion_mapping's mistral_large4(_text).
LAYER_NAMES = [
    ("self_attn.indexer.softmax_scaling.scale", "attention.indexer.ssmax_scaling.s"),
    ("self_attn.indexer.softmax_scaling.bias", "attention.indexer.ssmax_scaling.b"),
    ("self_attn.indexer.", "attention.indexer."),
    ("self_attn.softmax_scaling.scale", "attention.ssmax_scaling.s"),
    ("self_attn.softmax_scaling.bias", "attention.ssmax_scaling.b"),
    ("self_attn.q_proj.", "attention.wq."),
    ("self_attn.kv_a_proj_with_mqa.", "attention.wkv_a_with_mqa."),
    ("self_attn.kv_a_layernorm.", "attention.kv_a_norm."),
    ("self_attn.kv_b_proj.", "attention.wkv_b."),
    ("self_attn.o_proj.", "attention.wo."),
    ("input_layernorm.", "attention_norm."),
    ("post_attention_layernorm.", "ffn_norm."),
    ("mlp.gate_proj.", "feed_forward.w1."),
    ("mlp.down_proj.", "feed_forward.w2."),
    ("mlp.up_proj.", "feed_forward.w3."),
    ("mlp.shared_experts.gate_proj.", "shared_experts.w1."),
    ("mlp.shared_experts.down_proj.", "shared_experts.w2."),
    ("mlp.shared_experts.up_proj.", "shared_experts.w3."),
    ("mlp.gate.", "gate."),
]


# The tower: transformers name -> native name, the inverse of conversion_mapping's mistral_large4 (q / k rows permuted back to interleaved).
TOWER_LAYER = [("attention.q_proj.", "attention.wq."), ("attention.k_proj.", "attention.wk."), ("attention.v_proj.", "attention.wv."),
               ("attention.o_proj.", "attention.wo."), ("feed_forward.gate_proj.", "feed_forward.w1."), ("feed_forward.down_proj.", "feed_forward.w2."),
               ("feed_forward.up_proj.", "feed_forward.w3.")]
PROJECTOR = [("norm.", "pre_mm_projector_norm."), ("patch_merger.", "patch_merger."), ("linear_1.", "vision_language_adapter.w_in."),
             ("linear_2.", "vision_language_adapter.w_out.")]


NATIVE_TOWER = ("vision_encoder.", "pre_mm_projector_norm.", "patch_merger.", "vision_language_adapter.")


def interleave(w, heads):
    """llama.cpp's LlamaModel.permute: rotate-half rows (i, i + d/2) of every head become (2i, 2i + 1), the native layout."""
    return w.reshape(heads, 2, w.shape[0] // heads // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def tower_to_native(name, t):
    if name.startswith("model.vision_tower."):
        rest = name[len("model.vision_tower."):]
        for src, dst in TOWER_LAYER:
            if src in rest:
                if src in ("attention.q_proj.", "attention.k_proj."):
                    t = interleave(t, V_HEADS)
                rest = rest.replace(src, dst)
                break
        return "vision_encoder." + rest, t
    rest = name[len("model.multi_modal_projector."):]
    for src, dst in PROJECTOR:
        if rest.startswith(src):
            return dst + rest[len(src):], t
    raise KeyError(name)


def to_native(hf):
    out = {}
    for name, t in hf.items():
        if name.startswith(("model.vision_tower.", "model.multi_modal_projector.")):
            native, value = tower_to_native(name, t)
            out[native] = value
            continue
        if name == "model.language_model.embed_tokens.weight":
            out["tok_embeddings.weight"] = t
        elif name == "model.language_model.norm.weight":
            out["norm.weight"] = t
        elif name == "lm_head.weight":
            out["output.weight"] = t
        elif name == "model.language_model.rotary_emb.alpha":
            out["lerope.alpha"] = t
        else:
            prefix = "model.language_model.layers."
            assert name.startswith(prefix), name
            layer, suffix = name[len(prefix):].split(".", 1)
            if suffix == "mlp.experts.gate_up_proj":
                for e in range(EXPERTS):
                    out[f"layers.{layer}.experts.{e}.w1.weight"] = t[e, :EXPERT_FFN]
                    out[f"layers.{layer}.experts.{e}.w3.weight"] = t[e, EXPERT_FFN:]
                continue
            if suffix == "mlp.experts.down_proj":
                for e in range(EXPERTS):
                    out[f"layers.{layer}.experts.{e}.w2.weight"] = t[e]
                continue
            for src, dst in LAYER_NAMES:
                if suffix.startswith(src):
                    suffix = dst + suffix[len(src):]
                    break
            else:
                raise KeyError(name)
            out[f"layers.{layer}.{suffix}"] = t
    return {k: v.contiguous() for k, v in out.items()}


def quantize(native):
    """E4M3 codes with one f32 multiplier per 128 x 128 block (one block here); returns the stored tensors and the dequantized f32 values."""
    stored, values = {}, {}
    for name, t in native.items():
        if name.endswith(FP8) and t.ndim == 2 and not name.startswith(NATIVE_TOWER):   # the release keeps the tower in bf16
            rows, cols = t.shape
            br, bc = -(-rows // 128), -(-cols // 128)
            scale = torch.zeros(br, bc)
            for i in range(br):
                for j in range(bc):
                    scale[i, j] = t[i * 128:(i + 1) * 128, j * 128:(j + 1) * 128].abs().max() / 448.0
            full = scale.repeat_interleave(128, 0)[:rows].repeat_interleave(128, 1)[:, :cols]
            q = (t / full).to(torch.float8_e4m3fn)
            stored[name] = q
            stored[name.removesuffix("weight") + "qscale_weight"] = scale
            values[name] = q.float() * full
        else:
            stored[name] = t
            values[name] = t
    return stored, values


def from_native(values, hf):
    """The transformers state dict holding the dequantized values."""
    out = dict(hf)
    for name in hf:
        if name.startswith(("model.vision_tower.", "model.multi_modal_projector.")):
            continue   # not quantized
        native = to_native({name: hf[name]})
        if name.endswith("mlp.experts.gate_up_proj"):
            layer = name.split(".")[3]
            out[name] = torch.stack([torch.cat([values[f"layers.{layer}.experts.{e}.w1.weight"], values[f"layers.{layer}.experts.{e}.w3.weight"]])
                                     for e in range(EXPERTS)])
        elif name.endswith("mlp.experts.down_proj"):
            layer = name.split(".")[3]
            out[name] = torch.stack([values[f"layers.{layer}.experts.{e}.w2.weight"] for e in range(EXPERTS)])
        else:
            (native_name,) = native.keys()
            out[name] = values[native_name]
    return out


def params():
    # mistralai/Mistral-Large-4-1T-A52B's params.json, shrunk.
    def pattern(values):
        return ",".join(values)
    return {
        "dim": HIDDEN, "n_layers": LAYERS, "head_dim": NOPE + ROPE, "hidden_dim": FFN, "n_heads": HEADS, "n_kv_heads": HEADS, "rope_theta": THETA,
        "norm_eps": EPS, "vocab_size": VOCAB, "tied_embeddings": False, "max_position_embeddings": 4096, "ragged_attention": None,
        "nope": pattern("rope" if r else "nope" for r in ROPE_LAYERS), "softmax_tanh_gating": SOFTCAP, "llama_4_scaling": None, "q_lora_rank": None,
        "qk_rope_head_dim": ROPE, "qk_nope_head_dim": NOPE, "kv_lora_rank": LATENT, "v_head_dim": VALUE, "ssmax_scaling": True, "lerope": True,
        "dsa": {"topk": TOP_K, "n_heads": INDEXER_HEADS, "head_dim": INDEXER_DIM, "rope_head_dim": ROPE, "match_nope": True, "ssmax_scaling": True,
                "norm_eps": 1e-6, "sharing": pattern(INDEXER)},
        "quantization": {"qscheme_act": "BLOCK", "qformat_weight": "fp8_e4m3", "qdynamic_act": True, "qscheme_weight": "BLOCK",
                         "use_ue8m0_for_qscales": False, "block_size_out": 128, "block_size_in": 128, "quantize_kv_a": False},
        "yarn": {**YARN, "apply_scale": False},
        "kv_sharing": {"source_layers_str": ",".join(str(s) for s in KV_SOURCE)},
        "vision_encoder": {"hidden_size": V_HIDDEN, "num_channels": 3, "max_image_size": IMAGE_SIZE, "image_size": IMAGE_SIZE, "patch_size": PATCH, "rope_theta": 10000.0,
                           "intermediate_size": V_FFN, "num_hidden_layers": 1, "num_attention_heads": V_HEADS, "image_token_id": IMG,
                           "image_break_token_id": IMG_BREAK, "image_end_token_id": IMG_END, "adapter_bias": False, "spatial_merge_size": MERGE,
                           "add_pre_mm_projector_layer_norm": True, "mm_projector_id": "patch_merge"},
        "moe": {"expert_parallel": 1, "expert_model_parallel": 1, "route_every_n": 1, "first_k_dense_replace": 1, "num_experts": EXPERTS,
                "num_experts_per_tok": USED, "num_expert_groups": 1, "num_expert_groups_per_tok": 1, "routed_scale": 1.0,
                "expert_hidden_dim": EXPERT_FFN, "num_shared_experts": 1},
    }


def write_tokenizer(folder):
    """A byte-level BPE of VOCAB tokens (tekken's first 16 special tokens, the 256 bytes, then merges of byte pairs); the real tekken vocabulary is
    131k tokens."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from tokenizers.pre_tokenizers import ByteLevel
    chars = sorted(ByteLevel.alphabet(), key=lambda ch: ord(ch))
    vocab = {t: i for i, t in enumerate(SPECIALS)}
    for ch in chars:
        vocab[ch] = len(vocab)
    merges = []
    letters = ["\u0120" if ch == " " else ch for ch in "etaoinshrdlucmfwypvbgkjqxz "]   # byte-level space
    for a in letters:
        for b in letters:
            if len(vocab) >= VOCAB:
                break
            if a + b not in vocab:
                merges.append((a, b))
                vocab[a + b] = len(vocab)
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(SPECIALS)
    tok.save(os.path.join(folder, "tokenizer.json"))
    with open(os.path.join(folder, "tokenizer_config.json"), "w") as f:
        json.dump({"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "add_bos_token": True,
                   "tokenizer_class": "PreTrainedTokenizerFast"}, f, indent=2)


def greedy(model, prompt, n):
    ids = torch.tensor([prompt])
    out, logits = [], []
    with torch.no_grad():
        for _ in range(n):
            last = model(input_ids=ids).logits[0, -1].float()
            logits.append(last.tolist())
            top = int(last.argmax())
            out.append(top)
            ids = torch.cat([ids, torch.tensor([[top]])], dim=1)
    gaps = [float(np.sort(np.asarray(l))[-1] - np.sort(np.asarray(l))[-2]) for l in logits]
    return out, logits, gaps


def test_image(name, width, height):
    """A smooth RGB pattern (no sharp edges, so the resizing filters of the engines agree closely)."""
    from PIL import Image
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    if name.startswith("sine"):
        rgb = [np.sin(x / 5.0), np.cos(y / 4.0), np.sin((x + y) / 7.0)]
    elif name.startswith("cos"):
        rgb = [np.cos(x / 6.0 + y / 9.0), np.sin(y / 5.0), np.cos(x / 3.0)]
    else:
        rgb = [x / width * 2 - 1, y / height * 2 - 1, np.sin(x * y / 40.0)]
    pixels = np.stack([(127.5 + 120 * c) for c in rgb], axis=-1).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(pixels, "RGB")


def processor(tokenizer_dir):
    from transformers import PixtralImageProcessorPil, PixtralProcessor, PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir)
    images = PixtralImageProcessorPil(size={"longest_edge": IMAGE_SIZE}, patch_size={"height": PATCH, "width": PATCH})
    return PixtralProcessor(image_processor=images, tokenizer=tok, patch_size=PATCH, spatial_merge_size=MERGE)


def image_references(model, proc, folder):
    """Per image: the rows the language model receives and transformers' logits along its greedy ids, teacher-forced."""
    import struct
    embed = model.get_input_embeddings().weight
    smallest = []
    for name, width, height in IMAGES:
        image = test_image(name, width, height)
        image.save(os.path.join(folder, name + ".png"))
        inputs = proc(text=IMAGE_PROMPT, images=[image], return_tensors="pt", add_special_tokens=False)
        ids = inputs["input_ids"]
        pixel_values, image_sizes = inputs["pixel_values"].float(), inputs["image_sizes"]
        with torch.no_grad():
            features = model.model.get_image_features(pixel_values=pixel_values, image_sizes=image_sizes).pooler_output
            features = torch.cat(list(features)).reshape(-1, HIDDEN)
            rows, k = [], 0
            for t in ids[0].tolist():
                if t == IMG:
                    rows.append(features[k]); k += 1
                elif t == IMG_BREAK:
                    rows.append(embed[IMG_BREAK])
            assert k == features.shape[0]
            rows = torch.stack(rows).numpy().astype(np.float32)
            with open(os.path.join(folder, f"reference-{name}.bin"), "wb") as f:
                f.write(struct.pack("<ii", *rows.shape))
                f.write(rows.tobytes())

            seq, out, logits = ids, [], []
            for step in range(NEW_TOKENS):
                kw = dict(pixel_values=pixel_values, image_sizes=image_sizes)
                last = model(input_ids=seq, **kw).logits[0, -1].float()
                logits.append(last.tolist())
                top = int(last.argmax())
                out.append(top)
                seq = torch.cat([seq, torch.tensor([[top]])], dim=1)
        gaps = [float(np.sort(np.asarray(l))[-1] - np.sort(np.asarray(l))[-2]) for l in logits]
        smallest.append(min(gaps))
        resized = [int(image_sizes[0][1]), int(image_sizes[0][0])]
        with open(os.path.join(folder, f"reference-{name}.json"), "w") as f:
            json.dump({"prompt_text": IMAGE_PROMPT, "prompt_ids": ids[0].tolist(), "image_rows": int(rows.shape[0]), "resized": resized,
                       "ids": out, "logits": logits, "gaps": gaps}, f)
        print(f"image {name} ({width}x{height} -> {resized[0]}x{resized[1]}): {rows.shape[0]} rows, ids {out}, smallest gap {min(gaps):.4f}")
    return smallest


def image_logits(model, proc):
    name, width, height = IMAGES[1]
    inputs = proc(text=IMAGE_PROMPT, images=[test_image(name, width, height)], return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        return model(input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"].float(), image_sizes=inputs["image_sizes"]).logits


def write_config(model, folder, extra=None):
    model.config.save_pretrained(folder)
    if extra:
        path = os.path.join(folder, "config.json")
        with open(path) as f:
            c = json.load(f)
        c.update(extra)
        with open(path, "w") as f:
            json.dump(c, f, indent=2)


def convert(folder, outfile, mmproj=False):
    sys.path.insert(0, os.path.join(LLAMA, "gguf-py"))
    sys.path.insert(0, LLAMA)
    import conversion
    import conversion.base as base
    from conversion.mistral4 import MistralLarge4Model

    # No mistral_common / tekken.json here: a placeholder byte vocabulary (the comparison is of the weights and hyper-parameters).
    base._mistral_common_installed = True
    conversion._mistral_common_installed = True

    def set_vocab(self):
        w = self.gguf_writer
        w.add_tokenizer_model("gpt2")
        w.add_tokenizer_pre("default")
        w.add_token_list([f"<{i}>" for i in range(VOCAB)])
        w.add_token_types([1] * VOCAB)
        w.add_token_merges([])
        w.add_bos_token_id(1)
        w.add_eos_token_id(2)

    MistralLarge4Model.set_vocab = set_vocab
    sys.argv = ["convert_hf_to_gguf.py", folder, "--mistral-format", "--outtype", "f32", "--outfile", outfile] + (["--mmproj"] if mmproj else [])
    runpy.run_path(os.path.join(LLAMA, "convert_hf_to_gguf.py"), run_name="__main__")


def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = MistralLarge4ForConditionalGeneration(config()).float().eval()
    model.config._attn_implementation = "eager"
    model.config.get_text_config()._attn_implementation = "eager"
    randomize(model, rng)
    hf = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
    stored, values = quantize(to_native(hf))
    model.load_state_dict(from_native(values, hf))
    hf = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}

    # The transformers form.
    hf_dir = os.path.join(OUT_HF, "tiny-random-mistral-large4-hf")
    shutil.rmtree(hf_dir, ignore_errors=True)
    os.makedirs(hf_dir)
    write_config(model, hf_dir)
    save_file(hf, os.path.join(hf_dir, "model.safetensors"), metadata={"format": "pt"})
    write_tokenizer(hf_dir)
    ids, logits, gaps = greedy(model, PROMPT, NEW_TOKENS)
    with open(os.path.join(hf_dir, "reference.json"), "w") as f:
        json.dump({"prompt": PROMPT, "ids": ids, "logits": logits, "gaps": gaps}, f)
    print(f"wrote {hf_dir}: ids {ids}, smallest greedy gap {min(gaps):.4f}")
    proc = processor(hf_dir)
    proc.save_pretrained(hf_dir)
    image_references(model, proc, hf_dir)

    # The release's form: config.json + params.json + consolidated shards in native names, FP8 with qscale_weight.
    rel = os.path.join(OUT_HF, "tiny-random-mistral-large4")
    shutil.rmtree(rel, ignore_errors=True)
    os.makedirs(rel)
    quantization = {"activation_scheme": "dynamic", "quant_method": "fp8", "weight_block_size": [128, 128],
                    "modules_to_not_convert": ["model.vision_tower", "model.multi_modal_projector", "lm_head", "kv_b_proj", "indexer.wk",
                                               "indexer.weights_proj", "kv_a_proj_with_mqa"]}
    write_config(model, rel, {"quantization_config": quantization, "transformers_weights": "consolidated.safetensors.index.json"})
    with open(os.path.join(rel, "params.json"), "w") as f:
        json.dump(params(), f, indent=2)
    write_tokenizer(rel)
    shard = dict(stored)
    shard["mtp_dspark.backbone.final_norm.weight"] = torch.ones(HIDDEN)   # the drafter's tensors share the shards; the target skips them
    save_file(shard, os.path.join(rel, "consolidated.safetensors"))
    with open(os.path.join(rel, "consolidated.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": {k: "consolidated.safetensors" for k in sorted(shard)}}, f, indent=1)
    print(f"wrote {rel}")

    # transformers reads the consolidated names back into the same model (f32 copy: its FP8 path needs a GPU).
    with tempfile.TemporaryDirectory() as tmp:
        write_config(model, tmp, {"transformers_weights": "consolidated.safetensors.index.json"})
        save_file({k: v.contiguous() for k, v in values.items()}, os.path.join(tmp, "consolidated.safetensors"))
        with open(os.path.join(tmp, "consolidated.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {}, "weight_map": {k: "consolidated.safetensors" for k in values}}, f)
        loaded = MistralLarge4ForConditionalGeneration.from_pretrained(tmp, torch_dtype=torch.float32, attn_implementation="eager").eval()
        with torch.no_grad():
            a = model(input_ids=torch.tensor([PROMPT])).logits
            b = loaded(input_ids=torch.tensor([PROMPT])).logits
        diff = float((a - b).abs().max())
        image_diff = float((image_logits(model, proc) - image_logits(loaded, proc)).abs().max())
        print(f"native names reloaded by transformers: max logit difference {diff}, with an image {image_diff}")
        assert diff == 0.0 and image_diff == 0.0, "the native names do not load back into the same model"

    # llama.cpp's conversion of the consolidated folder (it reads params.json in --mistral-format mode).
    convert(rel, os.path.join(OUT, "tiny-random-mistral-large4-native-f32.gguf"))
    convert(rel, os.path.join(OUT, "mmproj-tiny-random-mistral-large4-native-f32.gguf"), mmproj=True)


main()
