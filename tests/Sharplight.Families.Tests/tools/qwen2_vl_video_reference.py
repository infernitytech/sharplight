#!/usr/bin/env python3
"""Qwen2-VL / Qwen2.5-VL video references for Sharplight's video chat input (#1068).

  qwen2_vl_video_reference.py video-config <model dir> [--min-pixels P] [--max-pixels P]
      Writes <model dir>/video_preprocessor_config.json (Qwen2VLVideoProcessor; defaults 3136 / 50176 pixels, so the tiny cases keep small
      frames as they are and downscale large ones). tools/mk_tiny_qwen2_vl.py writes the same file; this adds it to checkpoints made before #1068.

  qwen2_vl_video_reference.py ref <model dir> <out dir> <case> --video-frames N [--video-fps F] [--video-size WxH] --question Q [--new N]
      Runs transformers' Qwen2VLForConditionalGeneration / Qwen2_5_VLForConditionalGeneration (CPU, float32) on one user turn: the question,
      then N synthetic frames (qwen25_omni_reference.video_frames, written to <case>.video.rgb) as one video at F frames per second (frames are
      not resampled), rendered by the model's own chat template when it has <|video_pad|> (a release), else the Qwen2-VL release chat template
      (the tiny checkpoints carry a text-only Qwen2.5 template); the template used is written to <out>/chat_template.jinja. Without
      video_preprocessor_config.json (the releases ship none) the video processor's own bounds 128·28² … 768·28² are passed explicitly, since
      transformers would resize the frames to preprocessor_config.json's image bounds. generate() runs plain greedy (repetition_penalty 1). Writes <out>/<case>.json (prompt text and ids, M-RoPE positions, the video grid, slice duration, greedy
      ids, per step the top-5 ids / log-probabilities and the top-2 logit margin). Positions and greedy ids follow Qwen's original get_rope_index
      (text after a video at its largest position + 1, as transformers 4.x and vLLM): where transformers 5's differs (original_positions), the
      ids come from an explicit-position greedy loop, and transformers' own positions / ids are kept as transformers_positions / _generated_ids., <case>.video.f32 (the tower's video rows)
      and <case>.video.resized.rgb (the processor's resized frames, recovered from its normalized patches).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from transformers import AutoConfig, AutoProcessor, Qwen2_5_VLForConditionalGeneration, Qwen2VLForConditionalGeneration

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen25_omni_reference import resized_frames, video_frames  # noqa: E402

# The video processor's own frame bounds (Qwen2VLVideoProcessor, qwen-vl-utils' VIDEO_MIN_PIXELS / VIDEO_MAX_PIXELS; VisionParameters.DefaultVideo*Pixels).
VIDEO_MIN_PIXELS = 128 * 28 * 28
VIDEO_MAX_PIXELS = 768 * 28 * 28

# The chat template of the Qwen2-VL / Qwen2.5-VL instruct releases (chat_template.json).
RELEASE_TEMPLATE = (
    "{% set image_count = namespace(value=0) %}{% set video_count = namespace(value=0) %}{% for message in messages %}"
    "{% if loop.first and message['role'] != 'system' %}<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n{% endif %}"
    "<|im_start|>{{ message['role'] }}\n{% if message['content'] is string %}{{ message['content'] }}<|im_end|>\n"
    "{% else %}{% for content in message['content'] %}"
    "{% if content['type'] == 'image' or 'image' in content or 'image_url' in content %}{% set image_count.value = image_count.value + 1 %}"
    "{% if add_vision_id %}Picture {{ image_count.value }}: {% endif %}<|vision_start|><|image_pad|><|vision_end|>"
    "{% elif content['type'] == 'video' or 'video' in content %}{% set video_count.value = video_count.value + 1 %}"
    "{% if add_vision_id %}Video {{ video_count.value }}: {% endif %}<|vision_start|><|video_pad|><|vision_end|>"
    "{% elif 'text' in content %}{{ content['text'] }}{% endif %}{% endfor %}<|im_end|>\n{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def original_positions(positions, ids, video_pad):
    """M-RoPE positions with the text after each video at the video's largest position + 1 (Qwen's original get_rope_index, transformers 4.x, vLLM).

    transformers 5's Qwen2-VL / Qwen2.5-VL get_rope_index moves on by max(h, w) / merge after a video, which is lower when the time positions
    reach further (Qwen2.5-VL slices of more than one position, or more slices than merged rows / columns): the following text then reuses positions.
    """
    pos = positions.clone()
    n = ids.shape[0]
    i = 0
    while i < n:
        if ids[i] != video_pad:
            i += 1
            continue
        j = i
        while j < n and ids[j] == video_pad:
            j += 1
        if j < n:
            shift = int(pos[:, i:j].max()) + 1 - int(pos[0, j])
            if shift > 0:
                pos[:, j:] += shift
        i = j
    return pos


def greedy(model, inputs, positions, new):
    """Greedy ids and per-step logits with explicit M-RoPE positions (the prompt's, then the next position on every axis per new token)."""
    ids = inputs["input_ids"]
    pos = positions.clone()
    out, logits = [], []
    extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask", "second_per_grid_ts")}
    for _ in range(new):
        o = model(input_ids=ids, position_ids=pos.unsqueeze(1), **extra)
        row = o.logits[0, -1]
        t = int(row.argmax())
        out.append(t)
        logits.append(row)
        ids = torch.cat([ids, torch.tensor([[t]])], 1)
        extra["mm_token_type_ids"] = torch.cat([extra["mm_token_type_ids"], torch.zeros((1, 1), dtype=extra["mm_token_type_ids"].dtype)], 1)
        # transformers decodes at the last position + 1 (rope_deltas), which with the original positions is the largest + 1.
        pos = torch.cat([pos, (pos[:, -1:].max() + 1).repeat(3, 1)], 1)
    return out, logits


def video_config(args):
    path = os.path.join(args.model, "video_preprocessor_config.json")
    with open(path, "w") as f:
        json.dump({"video_processor_type": "Qwen2VLVideoProcessor", "image_mean": [0.48145466, 0.4578275, 0.40821073],
                   "image_std": [0.26862954, 0.26130258, 0.27577711], "size": {"shortest_edge": args.min_pixels, "longest_edge": args.max_pixels},
                   "patch_size": 14, "temporal_patch_size": 2, "merge_size": 2, "do_sample_frames": False}, f, indent=2)
    print("wrote", path)


def reference(args):
    model_type = AutoConfig.from_pretrained(args.model).model_type
    cls = {"qwen2_vl": Qwen2VLForConditionalGeneration, "qwen2_5_vl": Qwen2_5_VLForConditionalGeneration}[model_type]
    processor = AutoProcessor.from_pretrained(args.model)
    videos_kwargs = {"fps": args.video_fps, "video_metadata": [{"fps": args.video_fps, "total_num_frames": args.video_frames}]}
    if os.path.exists(os.path.join(args.model, "video_preprocessor_config.json")):
        bounds = "video_preprocessor_config.json"
    else:
        # The releases ship no video processor config: transformers 5.25 would load the video processor from preprocessor_config.json and resize
        # video frames to the image bounds (3136 ... 12845056 pixels). Sharplight, qwen-vl-utils and vLLM keep the video processor's own bounds.
        videos_kwargs["size"] = {"shortest_edge": VIDEO_MIN_PIXELS, "longest_edge": VIDEO_MAX_PIXELS}
        bounds = f"video processor defaults {VIDEO_MIN_PIXELS} ... {VIDEO_MAX_PIXELS}"
    w, h = (int(v) for v in args.video_size.split("x"))
    frames = video_frames(args.video_frames, w, h)
    conversation = [{"role": "user", "content": [{"type": "text", "text": args.question}, {"type": "video", "video": "frames"}]}]
    # A release's own template (chat_template.json / .jinja) when it has the video placeholder, else the release template (the tiny checkpoints).
    own = processor.chat_template if isinstance(processor.chat_template, str) and "<|video_pad|>" in processor.chat_template else None
    template = own or RELEASE_TEMPLATE
    text = processor.apply_chat_template(conversation, chat_template=template, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=[text], videos=[frames], return_tensors="pt", padding=True, videos_kwargs=videos_kwargs)
    inputs.pop("video_metadata", None)
    model = cls.from_pretrained(args.model, dtype=torch.float32).eval()
    ids = inputs["input_ids"]
    with torch.no_grad():
        rows = model.model.get_video_features(inputs["pixel_values_videos"], inputs["video_grid_thw"])
        rows = getattr(rows, "pooler_output", rows)
        if isinstance(rows, (tuple, list)):
            rows = torch.cat(list(rows), 0)
        rope = {"input_ids": ids, "mm_token_type_ids": inputs["mm_token_type_ids"], "video_grid_thw": inputs["video_grid_thw"],
                "attention_mask": inputs.get("attention_mask")}
        if model_type == "qwen2_5_vl":
            rope["second_per_grid_ts"] = torch.as_tensor(inputs["second_per_grid_ts"])
        positions, _ = model.model.get_rope_index(**rope)
        # Plain greedy: the releases' generation_config.json sets repetition_penalty 1.05, which generate() would apply even without sampling.
        gen = model.generate(**inputs, max_new_tokens=args.new, do_sample=False, repetition_penalty=1.0, return_dict_in_generate=True, output_logits=True)
        hf_ids = gen.sequences[0, ids.shape[1]:].tolist()
        original = original_positions(positions[:, 0, :], ids[0], processor.tokenizer.convert_tokens_to_ids("<|video_pad|>"))
        # The explicit-position loop must reproduce generate() on transformers' own positions before it runs on the original ones.
        check_ids, _ = greedy(model, inputs, positions[:, 0, :], args.new)
        if check_ids != hf_ids:
            raise SystemExit(f"greedy loop {check_ids} differs from generate() {hf_ids}")
        new_ids, step_logits = greedy(model, inputs, original, args.new) if not torch.equal(original, positions[:, 0, :]) else (hf_ids, [l[0] for l in gen.logits])
    steps = []
    for logits in step_logits:
        row = logits.float()
        logp = torch.log_softmax(row, -1)
        top = torch.topk(row, 5)
        steps.append({"ids": top.indices.tolist(), "logprobs": [float(logp[i]) for i in top.indices], "margin": float(top.values[0] - top.values[1])})
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "chat_template.jinja"), "w") as f:
        f.write(template)
    frames.tofile(os.path.join(args.out, args.case + ".video.rgb"))
    grid = inputs["video_grid_thw"][0].tolist()
    resized = resized_frames(processor, inputs["pixel_values_videos"], grid)[:args.video_frames]
    resized.tofile(os.path.join(args.out, args.case + ".video.resized.rgb"))
    vrows = rows.float().numpy().astype(np.float32)
    vrows.tofile(os.path.join(args.out, args.case + ".video.f32"))
    spg = inputs.get("second_per_grid_ts")
    result = {
        "model_type": model_type,
        "question": args.question,
        "chat_template": "model" if own else "release (stored in the script)",
        "video_bounds": bounds,
        "prompt_text": text,
        "prompt_ids": ids[0].tolist(),
        "positions": original.tolist(),
        "transformers_positions": positions[:, 0, :].tolist(),
        "transformers_generated_ids": hf_ids,
        "video": {
            "frames": int(args.video_frames), "width": w, "height": h, "fps": float(args.video_fps), "grid_thw": grid, "rows": int(vrows.shape[0]),
            "second_per_grid": float(spg[0]) if spg is not None else None,
            "resized_width": int(resized.shape[2]), "resized_height": int(resized.shape[1]),
        },
        "generated_ids": new_ids,
        "answer": processor.tokenizer.decode(new_ids, skip_special_tokens=True),
        "steps": steps,
        "transformers": __import__("transformers").__version__,
        "torch": torch.__version__,
    }
    with open(os.path.join(args.out, args.case + ".json"), "w") as f:
        json.dump(result, f, indent=1)
    print("prompt", len(result["prompt_ids"]), "video", result["video"], "max position", max(max(p) for p in result["positions"]),
          "min margin", min(s["margin"] for s in steps))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("video-config")
    c.add_argument("model")
    c.add_argument("--min-pixels", type=int, default=3136)
    c.add_argument("--max-pixels", type=int, default=50176)
    r = sub.add_parser("ref")
    r.add_argument("model")
    r.add_argument("out")
    r.add_argument("case")
    r.add_argument("--video-frames", type=int, required=True)
    r.add_argument("--video-fps", type=float, default=2.0)
    r.add_argument("--video-size", default="112x84")
    r.add_argument("--question", required=True)
    r.add_argument("--new", type=int, default=16)
    a = ap.parse_args()
    if a.cmd == "video-config":
        video_config(a)
    else:
        torch.set_num_threads(int(os.environ.get("REF_THREADS", "6")))
        reference(a)


if __name__ == "__main__":
    sys.exit(main())
