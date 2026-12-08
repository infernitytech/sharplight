#!/usr/bin/env python3
"""Creates a tiny random MiniMax H3 text encoder (a Qwen3-VL language model cut after N layers) and transformers' reference states.

MiniMax H3 conditions on hidden_states[50] of Qwen3-VL-32B: the residual stream after the 50th decoder layer, before any final norm, for
the prompt tokenized verbatim (no chat template, no special tokens; diffusers' modular_pipelines/minimax_h3/encoders.py). The released
text-encoder files are the model cut to those 50 layers, without the final norm and the LM head, in transformers' tensor names
(model.layers.*, model.embed_tokens.weight, visual.*): ComfyUI's qwen3vl_32b_minimax_h3_bf16.safetensors and unsloth's
qwen3vl_32b_minimax_h3-Q2_K_M.gguf / -Q4_K_M.gguf, GGUF files without any key / value metadata whose matrices are K-quants
(Q2_K_M: Q2_K and Q5_K; Q4_K_M: Q4_K and Q6_K) and everything else BF16.

This tool builds a tiny Qwen3VLForConditionalGeneration with LAYERS decoder layers and Qwen3-VL's vocabulary (the bundled tokenizer emits
ids up to 151 935) and a vision tower shaped like Qwen3-VL-32B's where the importer cannot read the shapes (27 blocks, 16 heads, DeepStack
mergers fed by blocks 8, 16 and 24; narrow), cuts it after CUT layers in the released form and writes, to OUT (default
~/models/video/tiny-random-minimax-h3-te):

  text_encoders/qwen3vl_tiny_minimax_h3.safetensors       the released names (vision tower included); bf16, the matrices f32
  text_encoders/qwen3vl_tiny_minimax_h3-Q2_K_M.gguf       no metadata; q / o / gate / up Q2_K, k Q4_K, v Q6_K, down Q5_K, the rest BF16
  diffusion_models/minimax_h3_tiny_t2va.safetensors      a tiny pruned-less MiniMax H3 transformer whose text width is the encoder's
                                                          (from tools/make-tiny-minimax-h3.py; for loading the encoder as a companion)
  reference/index.json, reference/*.f32                   per prompt: its token ids and hidden_states[CUT] of the full (uncut) model;
                                                          per picture case (keyframes / references presented before the prompt, as
                                                          diffusers' MiniMaxH3Ref2VATextEncoderStep._build_presentation tokenizes them):
                                                          the pictures (reference/*.rgb, 8-bit RGB), the token ids, modality tags,
                                                          mm_token_type_ids, M-RoPE positions (get_rope_index) and hidden_states[CUT];
                                                          per video case (#2367) the same for a reference video (reference/video_*.rgb,
                                                          [frames, height, width, 3] 8-bit RGB at 24 fps) sampled, processed and labelled by
                                                          diffusers' _gather_vision_features (Qwen3-VL's video processor) and _build_presentation

The matrices are random valid K-quant blocks; the model the reference runs holds their dequantized values (gguf-py's dequantize) and the
BF16-rounded vectors, so both files hold exactly the reference's weights. Requires torch, transformers (Qwen3-VL), safetensors and gguf;
the tokenizer and the image processor come from TOKENIZER (a folder with Qwen3-VL's tokenizer.json and preprocessor_config.json, default
~/models/hf/Qwen3-VL-32B-Instruct-tokenizer). CUT lies above the DeepStack layers (3): transformers records a decoder layer's output before its
DeepStack block is added, Sharplight the hidden state entering the next layer; they agree above them (Qwen3-VL-32B: 50 > 3).
"""

import argparse
import importlib.util
import json
import os

import numpy as np
import torch

LAYERS, CUT = 5, 4
HIDDEN, INTERMEDIATE, HEADS, KV_HEADS, HEAD_DIM = 256, 512, 4, 2, 64
VOCAB = 151936
PROMPTS = [
    "A red fox runs through fresh snow at dawn, its breath steaming; soft wind and crunching footsteps.",
    "Close-up: a violinist's fingers on the strings, warm stage light. \"Bravo!\" shouts someone — 3 seconds of applause.",
]
# Pictures (width, height): 256x320 is a whole number of 32-pixel merge units within Qwen3-VL's 65,536 ... 16,777,216 pixels (no resize);
# 200x150 is below the minimum and is enlarged (smart_resize, torchvision bicubic on uint8).
PICTURES = [(256, 320), (200, 150)]
# Presentation cases: (prompt index, references in request order: "image:<picture index>" or "audio").
PICTURE_CASES = [
    (0, ["image:0", "image:1"]),  # fl2va: a first and a last keyframe
    (1, ["audio", "image:1"]),  # ref2va: an audio clip (its label only), then a reference picture
]

# Reference videos (width, height, frames) at 24 fps (MiniMax H3's normalized rate): 25 frames sample to frames 0, 12, 24 at 2 fps, the
# last repeated to 4 (2 vision blocks, "<0.2 seconds>" / "<1.0 seconds>"); 150x100 is resized by Qwen3-VL's video smart_resize to 160x96.
VIDEOS = [(150, 100, 25)]
VIDEO_FPS = 24.0
# Video cases: (prompt index, references): "video:<i>" / "video+audio:<i>" (a video with a soundtrack) beside "image:<i>" / "audio".
VIDEO_CASES = [
    (1, ["image:1", "video+audio:0"]),
]
# Qwen3-VL's video processor (video_preprocessor_config.json of the Qwen3-VL releases; the 32B tokenizer folder has none).
VIDEO_PROCESSOR = dict(size={"shortest_edge": 4096, "longest_edge": 25165824}, patch_size=16, temporal_patch_size=2, merge_size=2,
                       image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5])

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


def present_pictures(model, tokenizer, tokenizer_folder, rng, reference):
    """The picture cases: diffusers' presentation, transformers' image processor and hidden_states[CUT] with mm_token_type_ids."""
    from types import SimpleNamespace

    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep
    from PIL import Image
    from transformers import AutoImageProcessor

    processor = AutoImageProcessor.from_pretrained(tokenizer_folder)
    pictures = []
    for i, (width, height) in enumerate(PICTURES):
        # Smooth random pictures (a coarse random grid, bilinear), so a resize sees image-like content rather than noise.
        coarse = Image.fromarray(rng.integers(0, 256, size=(height // 16 + 1, width // 16 + 1, 3), dtype=np.uint8))
        picture = np.asarray(coarse.resize((width, height), Image.Resampling.BILINEAR), dtype=np.uint8)
        picture.tofile(os.path.join(reference.folder, f"picture_{i}.rgb"))
        pictures.append(Image.fromarray(picture))
    image_pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    cases = []
    for c, (prompt_index, items) in enumerate(PICTURE_CASES):
        references, images = [], []
        for item in items:
            if item == "audio":
                references.append(SimpleNamespace(kind="audio", has_audio=True))
            else:
                references.append(SimpleNamespace(kind="image", has_audio=False))
                images.append(pictures[int(item.split(":")[1])])
        vision = processor(images=images, return_tensors="pt")
        merge = processor.merge_size ** 2
        counts = [int(grid.prod()) // merge for grid in vision["image_grid_thw"]]
        ids, tags = MiniMaxH3Ref2VATextEncoderStep._build_presentation(tokenizer, PROMPTS[prompt_index], references, counts, [], [])
        input_ids = torch.tensor([ids])
        # The processor's create_mm_token_type_ids: 1 on image pads, 0 elsewhere (no videos here).
        mm_token_type_ids = (input_ids == image_pad).long()
        positions, _ = model.model.get_rope_index(input_ids, mm_token_type_ids, image_grid_thw=vision["image_grid_thw"])
        outputs = model.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), mm_token_type_ids=mm_token_type_ids,
                              pixel_values=vision["pixel_values"], image_grid_thw=vision["image_grid_thw"], use_cache=False,
                              output_hidden_states=True)
        reference.add(f"picture_hidden_{c}", outputs.hidden_states[CUT][0])
        cases.append(dict(prompt=PROMPTS[prompt_index], references=items, tokens=ids, tags=tags,
                          mm_token_type_ids=mm_token_type_ids[0].tolist(), positions=positions[:, 0].T.tolist(),
                          grids=vision["image_grid_thw"].tolist()))
    return dict(sizes=[list(size) for size in PICTURES], cases=cases)


def present_videos(model, tokenizer, tokenizer_folder, rng, reference):
    """The video cases: diffusers' frame sampling, Qwen3-VL's video processor, presentation and hidden_states[CUT] with mm_token_type_ids."""
    from types import SimpleNamespace

    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep
    from PIL import Image
    from transformers import AutoImageProcessor, Qwen3VLVideoProcessor

    processor = SimpleNamespace(image_processor=AutoImageProcessor.from_pretrained(tokenizer_folder),
                                video_processor=Qwen3VLVideoProcessor(**VIDEO_PROCESSOR))
    videos = []
    for i, (width, height, count) in enumerate(VIDEOS):
        # Smooth random frames that drift over time (a blend of two coarse random grids), so the two frames of a pair differ.
        grids = [Image.fromarray(rng.integers(0, 256, size=(height // 16 + 1, width // 16 + 1, 3), dtype=np.uint8)) for _ in range(2)]
        a, b = (np.asarray(g.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32) for g in grids)
        frames = np.stack([np.rint(a + (b - a) * f / (count - 1)).astype(np.uint8) for f in range(count)])
        frames.tofile(os.path.join(reference.folder, f"video_{i}.rgb"))
        videos.append(frames)
    pictures = [np.fromfile(os.path.join(reference.folder, f"picture_{i}.rgb"), dtype=np.uint8).reshape(h, w, 3)
                for i, (w, h) in enumerate(PICTURES)]
    image_pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    video_pad = tokenizer.convert_tokens_to_ids("<|video_pad|>")
    step = MiniMaxH3Ref2VATextEncoderStep()
    cases = []
    for c, (prompt_index, items) in enumerate(VIDEO_CASES):
        references = []
        for item in items:
            kind, _, index = item.partition(":")
            if kind == "audio":
                references.append(SimpleNamespace(kind="audio", has_audio=True))
            elif kind == "image":
                references.append(SimpleNamespace(kind="image", has_audio=False, image=Image.fromarray(pictures[int(index)])))
            else:
                references.append(SimpleNamespace(kind="video", has_audio=kind == "video+audio", frames=videos[int(index)]))
        vision, image_counts, video_counts, timestamps = step._gather_vision_features(processor, references, VIDEO_FPS)
        ids, tags = MiniMaxH3Ref2VATextEncoderStep._build_presentation(tokenizer, PROMPTS[prompt_index], references, image_counts,
                                                                       video_counts, timestamps)
        input_ids = torch.tensor([ids])
        # The processor's create_mm_token_type_ids: 1 on image pads, 2 on video pads, 0 elsewhere.
        mm_token_type_ids = (input_ids == image_pad).long() + 2 * (input_ids == video_pad).long()
        positions, _ = model.model.get_rope_index(input_ids, mm_token_type_ids, image_grid_thw=vision.get("image_grid_thw"),
                                                  video_grid_thw=vision.get("video_grid_thw"))
        outputs = model.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), mm_token_type_ids=mm_token_type_ids,
                              use_cache=False, output_hidden_states=True, **vision)
        reference.add(f"video_hidden_{c}", outputs.hidden_states[CUT][0])
        cases.append(dict(prompt=PROMPTS[prompt_index], references=items, tokens=ids, tags=tags,
                          mm_token_type_ids=mm_token_type_ids[0].tolist(), positions=positions[:, 0].T.tolist(),
                          timestamps=timestamps, video_grids=vision["video_grid_thw"].tolist()))
    return dict(fps=VIDEO_FPS, sizes=[list(size) for size in VIDEOS], cases=cases)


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
        vision_config=dict(depth=27, hidden_size=128, intermediate_size=256, num_heads=16, out_hidden_size=HIDDEN,
                           deepstack_visual_indexes=[8, 16, 24], num_position_embeddings=64, patch_size=16, temporal_patch_size=2,
                           spatial_merge_size=2, hidden_act="gelu_pytorch_tanh"))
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
        picture_cases = present_pictures(model, tokenizer, args.tokenizer, rng, reference)
        video_cases = present_videos(model, tokenizer, args.tokenizer, rng, reference)
    reference.save(dict(layers=LAYERS, cut=CUT, hidden=HIDDEN, cases=cases, pictures=picture_cases, videos=video_cases))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
