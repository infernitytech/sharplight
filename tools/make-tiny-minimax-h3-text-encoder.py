#!/usr/bin/env python3
"""Creates a tiny random MiniMax H3 text encoder (a Qwen3-VL language model cut after N layers) and transformers' reference states.

MiniMax H3 conditions on hidden_states[50] of Qwen3-VL-32B: the residual stream after the 50th decoder layer, before any final norm, for
the prompt tokenized verbatim (no chat template, no special tokens; diffusers' modular_pipelines/minimax_h3/encoders.py). The released
text-encoder files are the model cut to those 50 layers, without the final norm and the LM head, in transformers' tensor names
(model.layers.*, model.embed_tokens.weight, visual.*): ComfyUI's qwen3vl_32b_minimax_h3_bf16.safetensors and unsloth's
qwen3vl_32b_minimax_h3-Q2_K_M.gguf / -Q4_K_M.gguf, GGUF files without any key / value metadata whose matrices are K-quants
(Q2_K_M: Q2_K and Q5_K; Q4_K_M: Q4_K and Q6_K) and everything else BF16.

This tool builds a tiny Qwen3VLForConditionalGeneration with LAYERS decoder layers and Qwen3-VL's vocabulary (the bundled tokenizer emits
ids up to 151 935), cuts it after CUT layers in the released form and writes, to OUT (default ~/models/video/tiny-random-minimax-h3-te):

  text_encoders/qwen3vl_tiny_minimax_h3.safetensors       the released names (vision tower included); bf16, the matrices f32
  text_encoders/qwen3vl_tiny_minimax_h3-Q2_K_M.gguf       no metadata; q / o / gate / up Q2_K, k Q4_K, v Q6_K, down Q5_K, the rest BF16
  diffusion_models/minimax_h3_tiny_t2va.safetensors      a tiny pruned-less MiniMax H3 transformer whose text width is the encoder's
                                                          (from tools/make-tiny-minimax-h3.py; for loading the encoder as a companion)
  reference/index.json, reference/*.f32                   per prompt: its token ids and hidden_states[CUT] of the full (uncut) model

The matrices are random valid K-quant blocks; the model the reference runs holds their dequantized values (gguf-py's dequantize) and the
BF16-rounded vectors, so both files hold exactly the reference's weights. Requires torch, transformers (Qwen3-VL), safetensors and gguf;
the tokenizer comes from TOKENIZER (a folder with Qwen3-VL's tokenizer.json, default ~/models/hf/Qwen3-VL-32B-Instruct-tokenizer).
"""

import argparse
import importlib.util
import json
import os

import numpy as np
import torch

LAYERS, CUT = 3, 2
HIDDEN, INTERMEDIATE, HEADS, KV_HEADS, HEAD_DIM = 256, 512, 4, 2, 64
VOCAB = 151936
PROMPTS = [
    "A red fox runs through fresh snow at dawn, its breath steaming; soft wind and crunching footsteps.",
    "Close-up: a violinist's fingers on the strings, warm stage light. \"Bravo!\" shouts someone — 3 seconds of applause.",
]

# (gguf type name, block values, block bytes, offsets of the f16 d / dmin fields, generator of the remaining bytes)
QUANT_OF = {
    "self_attn.q_proj": "Q2_K",
    "self_attn.o_proj": "Q2_K",
    "mlp.gate_proj": "Q2_K",
    "mlp.up_proj": "Q2_K",
    "self_attn.k_proj": "Q4_K",
    "self_attn.v_proj": "Q6_K",
    "mlp.down_proj": "Q5_K",
}


def random_blocks(kind, rows, columns, rng):
    """Random valid K-quant blocks for a [rows, columns] matrix, with scales that keep the values around +-0.05."""
    blocks = rows * columns // 256
    if kind == "Q2_K":  # scales[16] qs[64] d dmin
        raw = rng.integers(0, 256, size=(blocks, 84), dtype=np.uint8)
        d, dmin = 1.5e-3, 2.5e-3
        raw[:, 80:82] = np.full(blocks, d, np.float16).view(np.uint8).reshape(blocks, 2)
        raw[:, 82:84] = np.full(blocks, dmin, np.float16).view(np.uint8).reshape(blocks, 2)
    elif kind == "Q4_K":  # d dmin scales[12] qs[128]
        raw = rng.integers(0, 256, size=(blocks, 144), dtype=np.uint8)
        raw[:, 0:2] = np.full(blocks, 1e-4, np.float16).view(np.uint8).reshape(blocks, 2)
        raw[:, 2:4] = np.full(blocks, 7.5e-4, np.float16).view(np.uint8).reshape(blocks, 2)
    elif kind == "Q5_K":  # d dmin scales[12] qh[32] qs[128]
        raw = rng.integers(0, 256, size=(blocks, 176), dtype=np.uint8)
        raw[:, 0:2] = np.full(blocks, 5e-5, np.float16).view(np.uint8).reshape(blocks, 2)
        raw[:, 2:4] = np.full(blocks, 7.75e-4, np.float16).view(np.uint8).reshape(blocks, 2)
    elif kind == "Q6_K":  # ql[128] qh[64] scales[16] (i8) d
        raw = rng.integers(0, 256, size=(blocks, 210), dtype=np.uint8)
        raw[:, 192:208] = rng.integers(-8, 9, size=(blocks, 16), dtype=np.int8).view(np.uint8)
        raw[:, 208:210] = np.full(blocks, 2e-4, np.float16).view(np.uint8).reshape(blocks, 2)
    else:
        raise ValueError(kind)
    return raw.reshape(rows, -1)


def bf16(tensor):
    return tensor.to(torch.bfloat16).to(torch.float32)


def released_name(key):
    """transformers 5 state-dict names -> the released files' names (model.layers.*, visual.*)."""
    if key.startswith("model.language_model."):
        return "model." + key[len("model.language_model."):]
    if key.startswith("model.visual."):
        return key[len("model."):]
    return key


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.expanduser("~/models/video/tiny-random-minimax-h3-te"))
    parser.add_argument("--tokenizer", default=os.path.expanduser("~/models/hf/Qwen3-VL-32B-Instruct-tokenizer"))
    args = parser.parse_args()

    import gguf
    from gguf import quants
    from safetensors.torch import save_file
    from transformers import AutoTokenizer, Qwen3VLConfig, Qwen3VLForConditionalGeneration

    torch.manual_seed(2338)
    rng = np.random.default_rng(2338)
    # M-RoPE sections scaled from Qwen3-VL's [24, 20, 20] (head dim 128) to the tiny head dim, as the importer infers them.
    half = HEAD_DIM // 2
    rest = half * 20 // 64
    config = Qwen3VLConfig(
        text_config=dict(hidden_size=HIDDEN, intermediate_size=INTERMEDIATE, num_hidden_layers=LAYERS, num_attention_heads=HEADS,
                         num_key_value_heads=KV_HEADS, head_dim=HEAD_DIM, vocab_size=VOCAB, rms_norm_eps=1e-6, rope_theta=5e6,
                         rope_scaling=dict(rope_type="default", mrope_section=[half - 2 * rest, rest, rest], mrope_interleaved=True)),
        vision_config=dict(depth=2, hidden_size=64, intermediate_size=128, num_heads=2, out_hidden_size=HIDDEN, deepstack_visual_indexes=[0],
                           num_position_embeddings=64))
    model = Qwen3VLForConditionalGeneration(config).eval()

    gguf_tensors = {}
    with torch.no_grad():
        for key, parameter in model.state_dict().items():
            name = released_name(key)
            kind = next((q for suffix, q in QUANT_OF.items() if name.startswith("model.layers.") and name.endswith(suffix + ".weight")), None)
            if kind is not None:
                rows, columns = parameter.shape
                raw = random_blocks(kind, rows, columns, rng)
                qtype = gguf.GGMLQuantizationType[kind]
                values = quants.dequantize(raw, qtype).reshape(rows, columns)
                parameter.copy_(torch.from_numpy(values.astype(np.float32)))
                gguf_tensors[name] = (raw, qtype, (rows, columns))
                continue
            if name.endswith("norm.weight") and parameter.ndim == 1:
                parameter.copy_(bf16(1.0 + 0.3 * torch.randn(parameter.shape)))
            elif parameter.ndim == 1:
                parameter.copy_(bf16(0.2 * torch.randn(parameter.shape)))
            elif name == "model.embed_tokens.weight":
                parameter.copy_(bf16(torch.randn(parameter.shape)))
            else:
                parameter.copy_(bf16(torch.randn(parameter.shape) / parameter[0].numel() ** 0.5))

    state = {}
    for key, value in model.state_dict().items():
        name = released_name(key)
        layer = name.split(".")[2] if name.startswith("model.layers.") else None
        if name.startswith("lm_head.") or name == "model.norm.weight" or (layer is not None and int(layer) >= CUT):
            continue
        state[name] = value.detach().to(torch.float32).contiguous()

    folder = os.path.join(args.out, "text_encoders")
    os.makedirs(folder, exist_ok=True)
    # The K-quant matrices in f32 (their values are not bf16-exact), everything else in bf16 as ComfyUI's file.
    save_file({name: value if name in gguf_tensors else value.to(torch.bfloat16) for name, value in state.items()},
              os.path.join(folder, "qwen3vl_tiny_minimax_h3.safetensors"))
    writer = gguf.GGUFWriter(os.path.join(folder, "qwen3vl_tiny_minimax_h3-Q2_K_M.gguf"), arch="")
    writer.kv_data[0].clear()  # the released files carry no metadata at all
    for name, value in state.items():
        if name in gguf_tensors:
            raw, qtype, shape = gguf_tensors[name]
            writer.add_tensor(name, raw, raw_shape=raw.shape, raw_dtype=qtype)
        else:
            array = value.numpy()
            if array.ndim == 5:
                # GGUF holds at most 4 dimensions: the patch embedding [out, in, t, h, w] merges its first two, as the released file.
                array = array.reshape(-1, *array.shape[2:])
            raw = torch.from_numpy(array).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
            writer.add_tensor(name, raw, raw_shape=array.shape, raw_dtype=gguf.GGMLQuantizationType.BF16)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    # A tiny MiniMax H3 transformer whose text width is the encoder's, for the companion load.
    spec = importlib.util.spec_from_file_location("tiny_h3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "make-tiny-minimax-h3.py"))
    tiny_h3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tiny_h3)
    from diffusers import MiniMaxH3Transformer3DModel

    transformer = MiniMaxH3Transformer3DModel(**{**tiny_h3.CONFIG, "text_dim": HIDDEN}).eval()
    tiny_h3.randomize(transformer, torch.Generator().manual_seed(2338))
    os.makedirs(os.path.join(args.out, "diffusion_models"), exist_ok=True)
    save_file(tiny_h3.original_state(transformer), os.path.join(args.out, "diffusion_models", "minimax_h3_tiny_t2va.safetensors"))

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    reference = tiny_h3.Reference(os.path.join(args.out, "reference"))
    cases = []
    with torch.no_grad():
        for i, prompt in enumerate(PROMPTS):
            ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            input_ids = torch.tensor([ids])
            outputs = model.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False, output_hidden_states=True)
            reference.add(f"hidden_{i}", outputs.hidden_states[CUT][0])
            cases.append(dict(prompt=prompt, tokens=ids))
    reference.save(dict(layers=LAYERS, cut=CUT, hidden=HIDDEN, cases=cases))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
