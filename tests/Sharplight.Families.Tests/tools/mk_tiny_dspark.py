#!/usr/bin/env python3
"""Writes a tiny random Qwen3 target and a tiny random DSpark drafter for it (llama.cpp `dflash` GGUF with a Markov head, Inkling 2's form), plus the
drafter's reference drafts (#512).

Target: Qwen3, 6 layers, hidden 64, 4 heads / 2 KV heads of 16, MLP 128, tied embeddings, the Qwen3 tokenizer (default ~/models/hf/Qwen3-0.6B);
HF directory for the reference, converted to an f32 GGUF with llama.cpp's convert_hf_to_gguf.py for the engines.
Drafter (as ISTA-DASLab's dspark-Inkling-2-Mini): hidden 64 (it shares the target's token embedding and LM head), 2 layers of 4 heads / 2 KV
heads of 16, MLP 128, fusing the inputs of target layers 1, 3 and 5 without fc: per layer `ctx_mix` [3] → rms_norm · `ctx_norm` → `attn_k_ctx` /
`attn_v_ctx` (+ `attn_k_ctx_norm`) write the context rows; `token_embd_norm` normalizes the anchor's embedding, `mask_embd` [7] replaces the mask
token's; a sliding window on layer 0 (4096, longer than any test context); the gated Markov head of rank 8 (`markov_w1` / `markov_w2` + bias,
`joint_proj` + bias over [state, w1[prev], hidden, f_rnn], f_rnn = rms_norm(`markov_ctx_mix` · features of the last committed token) ·
`markov_ctx_norm`), final soft-cap 30, block 8, `sample_from_anchor` false, `has_markov_context` true.

The reference (<gguf>.reference.json) is a float64 numpy forward of llama.cpp's graph (src/models/dflash.cpp build_inject_ctx_mix / build_layers,
src/models/dspark.cpp build_dspark_markov_head with the rnn state, greedy; common/speculative.cpp's draft-dspark: f_rnn of position pos0 - 1);
flows and fields as in mk_tiny_dflash.py ("engine": the pending token is the target's greedy token after the prompt).

DSPARK_VARIANT=anchor (#558) writes tiny-random-dspark-anchor-f32.gguf instead: the same backbone with the DSpark head of deepseek-ai's
dspark_*_block7 / the speculators exports: `sample_from_anchor` true (the pending token's row drafts too, the chain starts there), the vanilla
Markov head (markov = w1[prev], no joint_proj / bias / soft-cap), a confidence head `conf_proj` [1, hidden + rank] + bias, and a reduced draft
vocabulary of 4096 tokens (`d2t` absolute target ids, the drafter's own `output.weight` and `markov_w2` over them; the target's greedy tokens
after both prompts are among them). Its reference adds "confidences" (per proposal, per draft).

DSPARK_VARIANT=mistral4 (#740) writes tiny-random-dspark-mistral4-f32.gguf: Mistral Large 4's DSpark backbone as llama.cpp's
conversion/mistral4.py writes it (src/models/dspark.cpp graph_mistral_large4): `fc` + `enc.output_norm` fuse the taps, 2 dense stages with
multi-head latent attention (4 heads, `attn_q` [4 * (16 nope + 16 rope)], `attn_kv_a_mqa` [32 latent + 16 rope], `attn_kv_a_norm`, `attn_k_b`,
`attn_v_b` with 16 value dims; one KV head, key_length 48 = kv_lora_rank + rope), interleaved (NORM) rope with YaRN (factor 4, original context
32, apply_scale: yarn_log_multiplier 0), a sliding window (4096; llama.cpp adds one), the anchor's raw token embedding and `mask_embd`,
`sample_from_anchor` true, the gated Markov head without the target-feature mix (`joint_proj` over [state, w1[prev], hidden]), no confidence head,
mask token 0, final soft-cap 8 on the logits before the (uncapped) Markov bias. Target and tokenizer as the other variants (reused).

Usage: mk_tiny_dspark.py [OUT_HF_DIR] [OUT_GGUF_DIR] [LLAMA_CPP_DIR] [TOKENIZER_DIR]
       (defaults ~/models/hf, ~/models/gguf, ~/scratch/llama.cpp-head, ~/models/hf/Qwen3-0.6B)
DSPARK_SEED (default 5) picks the drafter's weights. Needs numpy, torch, transformers and the llama.cpp checkout (convert_hf_to_gguf.py, gguf-py).
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np

HOME = os.path.expanduser("~")
OUT_HF = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HOME, "models/hf")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HOME, "models/gguf")
LLAMA = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HOME, "scratch/llama.cpp-head")
TOK = sys.argv[4] if len(sys.argv) > 4 else os.path.join(HOME, "models/hf/Qwen3-0.6B")
sys.path.insert(0, os.path.join(LLAMA, "gguf-py"))
import gguf  # noqa: E402

TARGET_DIR = os.path.join(OUT_HF, "tiny-random-qwen3-dspark-target")
TARGET_GGUF = os.path.join(OUT, "tiny-random-qwen3-dspark-target-f32.gguf")
VARIANT = os.environ.get("DSPARK_VARIANT", "")
ML4 = VARIANT == "mistral4"
ANCHOR = VARIANT == "anchor" or ML4   # Mistral Large 4's drafter samples from the anchor too
DRAFTER_GGUF = os.path.join(OUT, "tiny-random-dspark-mistral4-f32.gguf" if ML4
                            else "tiny-random-dspark-anchor-f32.gguf" if ANCHOR else "tiny-random-dspark-f32.gguf")
# Mistral Large 4 DSpark (DSPARK_VARIANT=mistral4): latent attention dimensions, YaRN, soft-cap.
LAT, NOPE, ROPE, VDIM = 32, 16, 16, 16
YARN_FACTOR, YARN_ORIG, YARN_BETA_FAST, YARN_BETA_SLOW = 4.0, 32, 32.0, 1.0
ML4_SOFTCAP = 8.0
T_HIDDEN, T_LAYERS, T_HEADS, T_KV, T_HD, T_FFN, VOCAB = 64, 6, 4, 2, 16, 128, 151936
HIDDEN, LAYERS, HEADS, KV, HD, FFN, RANK = 64, 2, 4, 2, 16, 128, 8
TAPS = [1, 3, 5]
BLOCK, DRAFTS, MASK = 8, 3, 151662
SLIDING, WINDOW = [1, 0], 4096
SOFTCAP = 30.0
EPS, THETA = 1e-6, 1000000.0
TEXTS = ["The quick brown fox jumps over the lazy dog because",
         "In a small village by the sea, the fishermen woke before dawn and"]
GENERATE = 24

rng = np.random.default_rng(int(os.environ.get("DSPARK_SEED", "5")))


def make_target():
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    if (ANCHOR or ML4) and os.path.exists(TARGET_GGUF) and os.path.exists(os.path.join(TARGET_DIR, "config.json")):
        # Reuse the target of the Inkling-form drafter (its reference depends on it).
        return Qwen3ForCausalLM.from_pretrained(TARGET_DIR, torch_dtype=torch.float32).eval()
    torch.manual_seed(int(os.environ.get("DSPARK_TARGET_SEED", "7")))
    config = Qwen3Config(vocab_size=VOCAB, hidden_size=T_HIDDEN, intermediate_size=T_FFN, num_hidden_layers=T_LAYERS,
                         num_attention_heads=T_HEADS, num_key_value_heads=T_KV, head_dim=T_HD, rms_norm_eps=EPS, rope_theta=THETA,
                         max_position_embeddings=4096, tie_word_embeddings=True, initializer_range=0.25, bos_token_id=151643,
                         eos_token_id=151645)
    model = Qwen3ForCausalLM(config).float().eval()
    os.makedirs(TARGET_DIR, exist_ok=True)
    model.save_pretrained(TARGET_DIR, safe_serialization=True)
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"):
        if os.path.exists(os.path.join(TOK, f)):
            shutil.copy(os.path.join(TOK, f), TARGET_DIR)
    subprocess.run([sys.executable, os.path.join(LLAMA, "convert_hf_to_gguf.py"), TARGET_DIR, "--outtype", "f32", "--outfile", TARGET_GGUF],
                   check=True, env={**os.environ, "PYTHONPATH": os.path.join(LLAMA, "gguf-py")})
    return model


def lin(out_features, in_features, scale=0.15):
    return (rng.standard_normal((out_features, in_features)) * scale).astype(np.float32)


def norm(size):
    return (1.0 + rng.standard_normal(size) * 0.1).astype(np.float32)


def make_weights(d2t=None):
    if ML4:
        w = {"fc.weight": lin(HIDDEN, len(TAPS) * T_HIDDEN, 0.1), "enc.output_norm.weight": norm(HIDDEN),
             "output_norm.weight": norm(HIDDEN),
             "mask_embd.weight": (rng.standard_normal((BLOCK - 1, HIDDEN)) * 1.0).astype(np.float32),
             "markov_w1.weight": (rng.standard_normal((VOCAB, RANK)) * 0.8).astype(np.float32),
             "markov_w2.weight": (rng.standard_normal((VOCAB, RANK)) * 0.5).astype(np.float32),
             "joint_proj.weight": lin(3 * RANK, HIDDEN + 2 * RANK, 0.2),
             "joint_proj.bias": (rng.standard_normal(3 * RANK) * 0.3).astype(np.float32)}
        for il in range(LAYERS):
            p = f"blk.{il}."
            w[p + "attn_norm.weight"] = norm(HIDDEN)
            w[p + "attn_q.weight"] = lin(HEADS * (NOPE + ROPE), HIDDEN)
            w[p + "attn_kv_a_mqa.weight"] = lin(LAT + ROPE, HIDDEN)
            w[p + "attn_kv_a_norm.weight"] = norm(LAT)
            w[p + "attn_k_b.weight"] = (rng.standard_normal((HEADS, LAT, NOPE)) * 0.25).astype(np.float32)   # ggml {nope, latent, heads}
            w[p + "attn_v_b.weight"] = (rng.standard_normal((HEADS, VDIM, LAT)) * 0.25).astype(np.float32)   # ggml {latent, v, heads}
            w[p + "attn_output.weight"] = lin(HIDDEN, HEADS * VDIM)
            w[p + "ffn_norm.weight"] = norm(HIDDEN)
            w[p + "ffn_gate.weight"] = lin(FFN, HIDDEN)
            w[p + "ffn_up.weight"] = lin(FFN, HIDDEN)
            w[p + "ffn_down.weight"] = lin(HIDDEN, FFN)
        return w
    if ANCHOR:
        w = {"output_norm.weight": norm(HIDDEN), "token_embd_norm.weight": norm(HIDDEN),
             "mask_embd.weight": (rng.standard_normal((BLOCK - 1, HIDDEN)) * 1.0).astype(np.float32),
             "output.weight": lin(len(d2t), HIDDEN, 0.25),
             "markov_w1.weight": (rng.standard_normal((VOCAB, RANK)) * 0.8).astype(np.float32),
             "markov_w2.weight": (rng.standard_normal((len(d2t), RANK)) * 0.5).astype(np.float32),
             "conf_proj.weight": lin(1, HIDDEN + RANK, 0.4),
             "conf_proj.bias": np.array([0.1], dtype=np.float32),
             "d2t": np.asarray(d2t, dtype=np.int64)}
        add_layers(w)
        return w
    w = {"output_norm.weight": norm(HIDDEN), "token_embd_norm.weight": norm(HIDDEN),
         "mask_embd.weight": (rng.standard_normal((BLOCK - 1, HIDDEN)) * 1.0).astype(np.float32),
         "markov_ctx_mix.weight": (rng.standard_normal(len(TAPS)) * 0.6).astype(np.float32),
         "markov_ctx_norm.weight": norm(HIDDEN),
         "markov_w1.weight": (rng.standard_normal((VOCAB, RANK)) * 0.8).astype(np.float32),
         "markov_w2.weight": (rng.standard_normal((VOCAB, RANK)) * 0.5).astype(np.float32),
         "markov_w2.bias": (rng.standard_normal(VOCAB) * 0.2).astype(np.float32),
         "joint_proj.weight": lin(3 * RANK, 2 * HIDDEN + 2 * RANK, 0.2),
         "joint_proj.bias": (rng.standard_normal(3 * RANK) * 0.3).astype(np.float32)}
    add_layers(w)
    return w


def add_layers(w):
    for il in range(LAYERS):
        p = f"blk.{il}."
        w[p + "ctx_mix.weight"] = (rng.standard_normal(len(TAPS)) * 0.6).astype(np.float32)
        w[p + "ctx_norm.weight"] = norm(HIDDEN)
        w[p + "attn_k_ctx.weight"] = lin(KV * HD, HIDDEN)
        w[p + "attn_v_ctx.weight"] = lin(KV * HD, HIDDEN)
        w[p + "attn_k_ctx_norm.weight"] = norm(HD)
        w[p + "attn_norm.weight"] = norm(HIDDEN)
        w[p + "attn_q.weight"] = lin(HEADS * HD, HIDDEN)
        w[p + "attn_k.weight"] = lin(KV * HD, HIDDEN)
        w[p + "attn_v.weight"] = lin(KV * HD, HIDDEN)
        w[p + "attn_output.weight"] = lin(HIDDEN, HEADS * HD)
        w[p + "attn_q_norm.weight"] = norm(HD)
        w[p + "attn_k_norm.weight"] = norm(HD)
        w[p + "ffn_norm.weight"] = norm(HIDDEN)
        w[p + "ffn_gate.weight"] = lin(FFN, HIDDEN)
        w[p + "ffn_up.weight"] = lin(FFN, HIDDEN)
        w[p + "ffn_down.weight"] = lin(HIDDEN, FFN)


def write_gguf(path, w):
    reader = gguf.GGUFReader(TARGET_GGUF)
    writer = gguf.GGUFWriter(path, "dflash")
    a = "dflash."
    if ML4:
        write_ml4_keys(writer, a)
    else:
        write_plain_keys(writer, a)
    for key, field in reader.fields.items():
        if not key.startswith("tokenizer."):
            continue
        kind = field.types[0]
        if kind == gguf.GGUFValueType.ARRAY:
            writer.add_key_value(key, field.contents(), kind, field.types[1])
        else:
            writer.add_key_value(key, field.contents(), kind)
    writer.add_uint32("tokenizer.ggml.mask_token_id", 0 if ML4 else MASK)
    for name, array in w.items():
        writer.add_tensor(name, array)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def write_ml4_keys(writer, a):
    # conversion/mistral4.py MistralLarge4DSparkModel.set_gguf_parameters (+ MistralModel.set_mistral_config's YaRN keys)
    writer.add_uint32(a + "block_count", LAYERS)
    writer.add_uint32(a + "context_length", 4096)
    writer.add_uint32(a + "embedding_length", HIDDEN)
    writer.add_uint32(a + "feed_forward_length", FFN)
    writer.add_uint32(a + "attention.head_count", HEADS)
    writer.add_uint32(a + "attention.head_count_kv", 1)
    writer.add_uint32(a + "attention.key_length", LAT + ROPE)
    writer.add_uint32(a + "attention.value_length", LAT)
    writer.add_uint32(a + "attention.key_length_mla", NOPE + ROPE)
    writer.add_uint32(a + "attention.value_length_mla", VDIM)
    writer.add_uint32(a + "attention.kv_lora_rank", LAT)
    writer.add_uint32(a + "rope.dimension_count", ROPE)
    writer.add_float32(a + "rope.freq_base", THETA)
    writer.add_float32(a + "attention.layer_norm_rms_epsilon", EPS)
    writer.add_string(a + "rope.scaling.type", "yarn")
    writer.add_float32(a + "rope.scaling.factor", YARN_FACTOR)
    writer.add_float32(a + "rope.scaling.yarn_beta_fast", YARN_BETA_FAST)
    writer.add_float32(a + "rope.scaling.yarn_beta_slow", YARN_BETA_SLOW)
    writer.add_float32(a + "rope.scaling.yarn_log_multiplier", 0.0)
    writer.add_uint32(a + "rope.scaling.original_context_length", YARN_ORIG)
    writer.add_uint32(a + "attention.sliding_window", WINDOW)
    writer.add_float32(a + "final_logit_softcapping", ML4_SOFTCAP)
    writer.add_uint32(a + "block_size", BLOCK)
    writer.add_array(a + "target_layers", TAPS)
    writer.add_bool(a + "sample_from_anchor", True)
    writer.add_bool(a + "has_confidence_head", False)


def write_plain_keys(writer, a):
    writer.add_uint32(a + "block_count", LAYERS)
    writer.add_uint32(a + "context_length", 4096)
    writer.add_uint32(a + "embedding_length", HIDDEN)
    writer.add_uint32(a + "feed_forward_length", FFN)
    writer.add_uint32(a + "attention.head_count", HEADS)
    writer.add_uint32(a + "attention.head_count_kv", KV)
    writer.add_uint32(a + "attention.key_length", HD)
    writer.add_uint32(a + "attention.value_length", HD)
    writer.add_uint32(a + "rope.dimension_count", HD)
    writer.add_float32(a + "rope.freq_base", THETA)
    writer.add_float32(a + "attention.layer_norm_rms_epsilon", EPS)
    writer.add_uint32(a + "attention.sliding_window", WINDOW)
    writer.add_array(a + "attention.sliding_window_pattern", [bool(s) for s in SLIDING])
    if not ANCHOR:
        writer.add_float32(a + "final_logit_softcapping", SOFTCAP)
    writer.add_uint32(a + "block_size", BLOCK)
    writer.add_array(a + "target_layers", TAPS)
    writer.add_bool(a + "sample_from_anchor", ANCHOR)
    writer.add_bool(a + "has_confidence_head", ANCHOR)
    writer.add_bool(a + "has_markov_context", not ANCHOR)


# --- numpy forward of llama.cpp's DSpark graph ---
def rms(x, weight=None):
    y = x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)
    return y if weight is None else y * weight


def rope(x, pos):  # x [..., H, D] at positions pos [...], neox pairs (i, i + D/2)
    freq = THETA ** (-np.arange(0, HD, 2, dtype=np.float64) / HD)
    ang = np.asarray(pos, dtype=np.float64)[..., None, None] * freq
    cos, sin = np.cos(ang), np.sin(ang)
    a, b = x[..., : HD // 2], x[..., HD // 2:]
    return np.concatenate([a * cos - b * sin, b * cos + a * sin], -1)


def silu(x):
    return x / (1 + np.exp(-x))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def mix(features, weights):  # features [n, taps * H] → Σ_i w[i] · features_i
    return sum(weights[i] * features[:, i * T_HIDDEN:(i + 1) * T_HIDDEN] for i in range(len(TAPS)))


class Drafter:
    def __init__(self, w, embed):
        self.w = {k: v.astype(np.float64) for k, v in w.items() if k != "d2t"}
        self.d2t = w.get("d2t")
        self.embed = embed
        self.confidences = []

    def propose(self, features, pending):
        """Drafts after `pending` at position len(features), the cache holding the features of positions 0..len(features)-1."""
        if ML4:
            return self.propose_ml4(features, pending)
        w = self.w
        n_ctx = len(features)
        masks = DRAFTS - 1 if ANCHOR else DRAFTS
        tokens = [pending] + [MASK] * masks
        pos = np.arange(n_ctx, n_ctx + len(tokens))
        x = np.concatenate([rms(self.embed[[pending]], w["token_embd_norm.weight"]), w["mask_embd.weight"][:masks]])
        for il in range(LAYERS):
            p = f"blk.{il}."
            c = rms(mix(features, w[p + "ctx_mix.weight"]), w[p + "ctx_norm.weight"])
            kc = rope(rms((c @ w[p + "attn_k_ctx.weight"].T).reshape(n_ctx, KV, HD), w[p + "attn_k_ctx_norm.weight"]), np.arange(n_ctx))
            vc = (c @ w[p + "attn_v_ctx.weight"].T).reshape(n_ctx, KV, HD)
            n = rms(x, w[p + "attn_norm.weight"])
            q = rope(rms((n @ w[p + "attn_q.weight"].T).reshape(-1, HEADS, HD), w[p + "attn_q_norm.weight"]), pos)
            k = rope(rms((n @ w[p + "attn_k.weight"].T).reshape(-1, KV, HD), w[p + "attn_k_norm.weight"]), pos)
            v = (n @ w[p + "attn_v.weight"].T).reshape(-1, KV, HD)
            K, V = np.concatenate([kc, k]), np.concatenate([vc, v])
            kpos = np.arange(len(K))
            out = np.zeros((len(tokens), HEADS, HD))
            # block-uniform mask: every block row sees the window of the anchor's position
            visible = (pos[0] - kpos < WINDOW) if SLIDING[il] else np.ones(len(K), dtype=bool)
            for t in range(len(tokens)):
                for h in range(HEADS):
                    s = K[visible, h // (HEADS // KV)] @ q[t, h] / np.sqrt(HD)
                    e = np.exp(s - s.max())
                    out[t, h] = (e / e.sum()) @ V[visible, h // (HEADS // KV)]
            o = out.reshape(len(tokens), -1) @ w[p + "attn_output.weight"].T
            h = o + x
            f = rms(h, w[p + "ffn_norm.weight"])
            m = (silu(f @ w[p + "ffn_gate.weight"].T) * (f @ w[p + "ffn_up.weight"].T)) @ w[p + "ffn_down.weight"].T
            x = m + h
        hidden = rms(x, w["output_norm.weight"])
        if ANCHOR:
            # build_dspark_markov_head without rnn state, i_draft_beg 0; argmax over the draft vocabulary (llama.cpp scatters it to the
            # target's with -inf elsewhere: the same token), the chain reads w1 at the drafted target token.
            base = hidden @ w["output.weight"].T
            prev = pending
            drafts, gaps, conf = [], [], []
            for i in range(len(tokens)):
                markov = w["markov_w1.weight"][prev]
                col = base[i] + w["markov_w2.weight"] @ markov
                conf.append(float(sigmoid(np.concatenate([hidden[i], markov]) @ w["conf_proj.weight"][0] + w["conf_proj.bias"][0])))
                prev = int(self.d2t[int(np.argmax(col))])
                drafts.append(prev)
                gaps.append(float(np.diff(np.sort(col)[-2:])[0]))
            self.confidences.append([round(c, 5) for c in conf])
            return drafts, min(gaps)
        base = hidden @ self.embed.T
        f_rnn = rms(mix(features[-1:], w["markov_ctx_mix.weight"]), w["markov_ctx_norm.weight"])[0]
        state = np.zeros(RANK)
        prev = pending
        drafts, gaps = [], []
        for i in range(1, len(tokens)):
            joint = np.concatenate([state, w["markov_w1.weight"][prev], hidden[i], f_rnn]) @ w["joint_proj.weight"].T + w["joint_proj.bias"]
            gate, cand, outp = sigmoid(joint[:RANK]), np.tanh(joint[RANK:2 * RANK]), np.tanh(joint[2 * RANK:])
            state = cand + gate * (state - cand)
            col = base[i] + w["markov_w2.weight"] @ outp + w["markov_w2.bias"]
            col = SOFTCAP * np.tanh(col / SOFTCAP)
            prev = int(np.argmax(col))
            drafts.append(prev)
            gaps.append(float(np.diff(np.sort(col)[-2:])[0]))
        return drafts, min(gaps)


def yarn_rope(x, pos):
    """ggml_rope_ext NORM mode (interleaved pairs) with YaRN as llama.cpp runs it: freq_scale 1/factor, ext_factor 1, beta fast / slow,
    n_ctx_orig; magnitude get_mscale(factor, 1) (yarn_log_multiplier 0: yarn_attn_factor times ggml's own 1 + 0.1 ln(factor))."""
    d = x.shape[-1]
    fs = 1.0 / YARN_FACTOR

    def corr_dim(n_rot):
        return d * np.log(YARN_ORIG / (n_rot * 2 * np.pi)) / (2 * np.log(THETA))

    low, high = max(0.0, np.floor(corr_dim(YARN_BETA_FAST))), min(d - 1.0, np.ceil(corr_dim(YARN_BETA_SLOW)))
    i0 = np.arange(0, d, 2, dtype=np.float64)
    y = (i0 / 2 - low) / max(0.001, high - low)
    ramp = 1 - np.minimum(1.0, np.maximum(0.0, y))          # ext_factor 1
    extrap = THETA ** (-i0 / d)
    freq = fs * extrap * (1 - ramp) + extrap * ramp
    mscale = 1.0 + 0.1 * np.log(YARN_FACTOR)
    ang = np.asarray(pos, dtype=np.float64)[..., None, None] * freq
    cos, sin = np.cos(ang) * mscale, np.sin(ang) * mscale
    a, b = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = a * cos - b * sin
    out[..., 1::2] = a * sin + b * cos
    return out


def ml4_propose(self, features, pending):
    """graph_mistral_large4: injection pass kv(target_norm(fc(features))), then the [anchor, mask_1, ...] block, non-causal, plus
    build_dspark_markov_head with the rnn head (no rnn state, i_draft_beg 0, greedy)."""
    w = self.w
    n_ctx = len(features)
    tokens = [pending] + [0] * (DRAFTS - 1)
    pos = np.arange(n_ctx, n_ctx + len(tokens))
    x = np.concatenate([self.embed[[pending]], w["mask_embd.weight"][:DRAFTS - 1]])
    g = rms(features @ w["fc.weight"].T, w["enc.output_norm.weight"])
    scale = 1 / np.sqrt(NOPE + ROPE)

    def kv(inp, positions, p):
        c = inp @ w[p + "attn_kv_a_mqa.weight"].T
        lat = rms(c[:, :LAT], w[p + "attn_kv_a_norm.weight"])
        kpe = yarn_rope(c[:, None, LAT:], positions)[:, 0]
        return np.concatenate([lat, kpe], -1), lat

    for il in range(LAYERS):
        p = f"blk.{il}."
        kc, vc = kv(g, np.arange(n_ctx), p)
        n = rms(x, w[p + "attn_norm.weight"])
        q = (n @ w[p + "attn_q.weight"].T).reshape(-1, HEADS, NOPE + ROPE)
        q_abs = np.einsum("hln,thn->thl", w[p + "attn_k_b.weight"], q[..., :NOPE])
        qq = np.concatenate([q_abs, yarn_rope(q[..., NOPE:], pos)], -1)
        kb, vb = kv(n, pos, p)
        K, V = np.concatenate([kc, kb]), np.concatenate([vc, vb])
        out = np.zeros((len(tokens), HEADS, VDIM))
        for t in range(len(tokens)):
            for h in range(HEADS):
                s = K @ qq[t, h] * scale
                e = np.exp(s - s.max())
                out[t, h] = w[p + "attn_v_b.weight"][h] @ ((e / e.sum()) @ V)
        o = out.reshape(len(tokens), -1) @ w[p + "attn_output.weight"].T
        hh = o + x
        f = rms(hh, w[p + "ffn_norm.weight"])
        m = (silu(f @ w[p + "ffn_gate.weight"].T) * (f @ w[p + "ffn_up.weight"].T)) @ w[p + "ffn_down.weight"].T
        x = m + hh
    hidden = rms(x, w["output_norm.weight"])
    base = hidden @ self.embed.T
    base = ML4_SOFTCAP * np.tanh(base / ML4_SOFTCAP)
    state = np.zeros(RANK)
    prev = pending
    drafts, gaps = [], []
    for i in range(len(tokens)):
        joint = np.concatenate([state, w["markov_w1.weight"][prev], hidden[i]]) @ w["joint_proj.weight"].T + w["joint_proj.bias"]
        gate, cand, outp = sigmoid(joint[:RANK]), np.tanh(joint[RANK:2 * RANK]), np.tanh(joint[2 * RANK:])
        state = cand + gate * (state - cand)
        col = base[i] + w["markov_w2.weight"] @ outp
        prev = int(np.argmax(col))
        drafts.append(prev)
        gaps.append(float(np.diff(np.sort(col)[-2:])[0]))
    return drafts, min(gaps)


Drafter.propose_ml4 = ml4_propose


def main():
    import torch
    from transformers import AutoTokenizer

    model = make_target()
    tok = AutoTokenizer.from_pretrained(TARGET_DIR)
    embed = model.model.embed_tokens.weight.detach().double().numpy()

    def target(tokens):
        with torch.no_grad():
            out = model(torch.tensor([tokens]), output_hidden_states=True)
        feats = np.concatenate([out.hidden_states[i][0].double().numpy() for i in TAPS], -1)
        return feats, out.logits[0].double().numpy().argmax(-1)

    d2t = None
    if ANCHOR and not ML4:
        # The reduced vocabulary: the prompts' tokens and the target's greedy continuations, filled up with random tokens.
        keep = set()
        for text in TEXTS:
            seq = tok(text)["input_ids"]
            keep.update(seq)
            with torch.no_grad():
                out = model.generate(torch.tensor([seq]), max_new_tokens=GENERATE + 16, do_sample=False)
            keep.update(int(t) for t in out[0])
        fill = np.random.default_rng(11).permutation(VOCAB)
        for t in fill:
            if len(keep) >= 4096:
                break
            keep.add(int(t))
        d2t = sorted(keep)
    w = make_weights(d2t)
    write_gguf(DRAFTER_GGUF, w)
    drafter = Drafter(w, embed)
    min_gap = np.inf
    reference = []
    for text in TEXTS:
        prompt = tok(text)["input_ids"]
        entry = {"prompt": prompt}
        for flow in ("engine", "llama"):
            if flow == "engine":
                committed = list(prompt)
                pending = int(target(committed)[1][-1])
            else:
                committed, pending = list(prompt[:-1]), prompt[-1]
            drafter.confidences = []
            output, proposals, gaps, lengths, drafted, accepted = [], [], [], [], 0, 0
            generated = 0 if flow == "llama" else 1
            if flow == "engine":
                output.append(pending)
            while generated < GENERATE:
                feats, _ = target(committed)
                drafts, gap = drafter.propose(feats, pending)
                min_gap = min(min_gap, gap)
                proposals.append(drafts)
                gaps.append(round(gap, 5))
                lengths.append(len(committed) + 1)
                _, greedy = target(committed + [pending] + drafts)
                tail = greedy[len(committed):]
                keep = 0
                while keep < len(drafts) and drafts[keep] == int(tail[keep]):
                    keep += 1
                drafted += len(drafts)
                accepted += keep
                committed += [pending] + drafts[:keep]
                pending = int(tail[keep])
                output += drafts[:keep] + [pending]
                generated += keep + 1
            entry[flow] = {"pending": int(output[0]) if flow == "engine" else prompt[-1], "first_drafts": proposals[0], "proposals": proposals,
                           "gaps": gaps, "context_lengths": lengths, "drafted": drafted, "accepted": accepted, "output": output}
            if ANCHOR and not ML4:
                entry[flow]["confidences"] = drafter.confidences
        reference.append(entry)
    with open(DRAFTER_GGUF + ".reference.json", "w") as f:
        json.dump(reference, f, indent=1)
    print(json.dumps([{"first": e["engine"]["first_drafts"], "acc": [e[fl]["accepted"] for fl in ("engine", "llama")],
                       "drafted": [e[fl]["drafted"] for fl in ("engine", "llama")]} for e in reference]))
    print(f"wrote {TARGET_GGUF}, {DRAFTER_GGUF}; minimum draft gap {min_gap:.4f}")


main()
