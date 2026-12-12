#!/usr/bin/env python3
"""MiniMax H3's text encoder in transformers, step by step (#2557): the intermediates of one case of tools/minimax-h3-released-reference.py.

Runs the reference tool's text encoder (load_text_encoder: transformers' Qwen3-VL on the dequantized GGUF tensors, f32 compute) on one
case's presentation and writes to OUT (raw little-endian f32 + index.json): pixel_values [P, 1536] (Qwen3-VL's processor), vit_<b> (the
tower's block outputs) for --vit-blocks, tower_main [M, 5120] and tower_ds<k> [M, 5120] (the merger and the DeepStack mergers),
inputs_embeds [L, 5120], layer_<i> (decoder layer i's output, before DeepStack adds its block after layers 0-2) for --layers, ids.
The engine's tower rows, positions and states are compared against these per row (median-row and overall relative error).

cuDNN's TF32 (PyTorch's default for convolutions, used by the tower's patch embedding) stays off as in the reference tool: with it,
transformers itself moves a few rows of a 2048² picture's tower output by up to 20 % and grows a massive-activation row in the text
encoder (ref2va row 283: |x| 9,900 instead of 184). --tf32 turns it on to reproduce that.

Requires ~/venvs/diffusers and ~55 GB free on the GPU.
"""

import argparse
import importlib.util
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

TOOLS = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tools", default=TOOLS)
    parser.add_argument("--root", default=os.path.expanduser("~/models/video/MiniMax-H3"))
    parser.add_argument("--text-encoder", default="qwen3vl_32b_minimax_h3-Q4_K_M.gguf")
    parser.add_argument("--out", required=True)
    parser.add_argument("--tokenizer", default=os.path.expanduser("~/models/hf/Qwen3-VL-32B-Instruct-tokenizer"))
    parser.add_argument("--case", default="ref2va")
    parser.add_argument("--layers", default="0,1,2,3,4,5,6,7,8,9,14,19,24,29,34,39,44,49")
    parser.add_argument("--vit-blocks", default="0,8,16,24,26")
    parser.add_argument("--pixels", help="f32 file of pixel_values to use instead of the processor's (the engine's)")
    parser.add_argument("--attn", default="sdpa")
    parser.add_argument("--tf32", action="store_true", help="cuDNN TF32 on (PyTorch's default) instead of off")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = args.tf32
    sys.path.insert(0, args.tools)
    spec = importlib.util.spec_from_file_location("ref", os.path.join(args.tools, "minimax-h3-released-reference.py"))
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    os.makedirs(args.out, exist_ok=True)
    index = {}

    def save(name, tensor):
        array = tensor.detach().float().cpu().numpy() if torch.is_tensor(tensor) else np.asarray(tensor, dtype=np.float32)
        array.astype(np.float32).tofile(os.path.join(args.out, name + ".f32"))
        index[name] = list(array.shape)

    from transformers import AutoTokenizer

    folder = os.path.join(args.root, "diffusers", "text_encoder")
    from transformers import AutoImageProcessor, AutoVideoProcessor
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    processor = SimpleNamespace(image_processor=AutoImageProcessor.from_pretrained(args.tokenizer),
                                video_processor=AutoVideoProcessor.from_pretrained(args.tokenizer))
    case = ref.CASES[args.case]
    presented = []
    for key in case["keyframes"]:
        presented.append(SimpleNamespace(kind="image", has_audio=False, image=ref.picture(key, case["width"], case["height"])))
    for entry in case["references"]:
        if entry["kind"] == "image":
            presented.append(SimpleNamespace(kind="image", has_audio=False, image=ref.picture(entry["picture"], ref.REFERENCE_EDGE, ref.REFERENCE_EDGE)))
        else:
            presented.append(SimpleNamespace(kind="audio", has_audio=True))
    ids, tags, vision = ref.presentation(tokenizer, processor, case["prompt"], presented, with_vision=True)
    model = ref.load_text_encoder(os.path.join(args.root, "text_encoders", args.text_encoder), folder)
    model.config._attn_implementation = args.attn
    model.model.visual.config._attn_implementation = args.attn
    model.model.language_model.config._attn_implementation = args.attn
    input_ids = torch.tensor([ids], device=ref.DEVICE)
    vision = {k: v.to(ref.DEVICE) if torch.is_tensor(v) else v for k, v in vision.items()}
    vision["mm_token_type_ids"] = ((input_ids == tokenizer.convert_tokens_to_ids("<|image_pad|>")).long()
                                   + 2 * (input_ids == tokenizer.convert_tokens_to_ids("<|video_pad|>")).long())
    vision["pixel_values"] = vision["pixel_values"].float()
    if args.pixels:
        pixels = np.fromfile(args.pixels, dtype=np.float32).reshape(vision["pixel_values"].shape)
        vision["pixel_values"] = torch.from_numpy(pixels).to(ref.DEVICE)
    save("pixel_values", vision["pixel_values"])
    save("ids", torch.tensor(ids, dtype=torch.float32))
    index["grid_thw"] = vision["image_grid_thw"].tolist()

    handles = []
    visual = model.model.visual
    for b in [int(x) for x in args.vit_blocks.split(",") if x]:
        handles.append(visual.blocks[b].register_forward_hook(lambda m, a, o, b=b: save(f"vit_{b}", o[0] if isinstance(o, tuple) else o)))

    def tower_hook(module, a, output):
        save("tower_main", output.pooler_output)
        for k, feature in enumerate(output.deepstack_features):
            save(f"tower_ds{k}", feature)

    handles.append(visual.register_forward_hook(tower_hook))
    language = model.model.language_model
    handles.append(language.register_forward_pre_hook(lambda m, a, kw: save("inputs_embeds", kw["inputs_embeds"][0]) if kw.get("inputs_embeds") is not None else None, with_kwargs=True))
    for i in [int(x) for x in args.layers.split(",") if x]:
        handles.append(language.layers[i].register_forward_hook(lambda m, a, o, i=i: save(f"layer_{i}", (o[0] if isinstance(o, tuple) else o)[0])))
    with torch.no_grad():
        model.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False, **vision)
    for h in handles:
        h.remove()
    with open(os.path.join(args.out, "index.json"), "w") as f:
        json.dump(dict(tensors=index, tags=tags, rows=len(ids)), f)
    print("written", len(index), "tensors to", args.out)


if __name__ == "__main__":
    main()
