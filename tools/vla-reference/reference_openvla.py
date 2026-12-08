"""Reference of an OpenVLA checkpoint (issue #29; openvla-v01's Vicuna prompt #1807): runs the checkpoint's own remote code (PrismaticProcessor + OpenVLAForActionPrediction,
predict_action with greedy decoding) on one image and writes <out>.pixels.f32 (the processor's planes), <out>.json (prompt ids, generated action tokens, normalized and un-normalized
actions, the first step's top logits, preprocessing sums) and <out>.f32 (the projector's output for the image, float32 [patches, hidden]).

Usage: python reference_openvla.py <model dir> <image> <out prefix> [--instruction TEXT] [--dataset KEY] [--dtype float32|bfloat16] [--device cpu|cuda]
"""
import argparse
import json

import sys
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("image")
ap.add_argument("out")
ap.add_argument("--instruction", default="pick up the remote")
ap.add_argument("--dataset", default="bridge_orig")
ap.add_argument("--dtype", default="float32")
ap.add_argument("--device", default="cpu")
ap.add_argument("--features-float32", action="store_true", help="also write <out>.fp32.f32: the projector rows with the vision side in float32 on float32 planes")
args = ap.parse_args()
dtype = getattr(torch, args.dtype)
if (Path(args.model) / "sharplight_tiny_vits").exists():
    # The tiny checkpoint of mk_tiny_openvla.py: its towers are tiny timm ViTs under the real ids.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from tiny_vits import tiny
    timm.create_model = tiny

processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
model = AutoModelForVision2Seq.from_pretrained(args.model, trust_remote_code=True, torch_dtype=dtype, low_cpu_mem_usage=True).to(args.device).eval()
image = Image.open(args.image).convert("RGB")
# The prompt of the language-model backbone (README of openvla-7b / openvla-v01-7b; prismatic's PurePromptBuilder / VicunaV15ChatPromptBuilder).
if json.loads((Path(args.model) / "config.json").read_text()).get("llm_backbone_id", "").startswith("vicuna"):
    prompt = ("A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the "
              f"user's questions. USER: What action should the robot take to {args.instruction}? ASSISTANT:")
else:
    prompt = f"In: What action should the robot take to {args.instruction}?\nOut:"
inputs = processor(prompt, image).to(args.device, dtype=dtype)

captured = {}
generate = model.generate


def capture(*a, **kw):
    ids = generate(*a, **kw)
    captured["ids"] = ids[0].tolist()
    captured["prompt"] = (a[0] if a else kw["input_ids"])[0].tolist()
    return ids


model.generate = capture
with torch.no_grad():
    actions = model.predict_action(**inputs, unnorm_key=args.dataset, do_sample=False)
    pixel = inputs["pixel_values"]
    features = model.projector(model.vision_backbone(pixel))[0].float().cpu().numpy()
    prompt_ids = torch.tensor([captured["prompt"]], device=args.device)
    logits = model(input_ids=prompt_ids, pixel_values=pixel).logits[0, -1].float().cpu()

dim = model.get_action_dim(args.dataset)
tokens = captured["ids"][-dim:]
discretized = np.clip(model.vocab_size - np.array(tokens) - 1, 0, model.bin_centers.shape[0] - 1)
top = torch.topk(logits, 10)
result = {
    "instruction": args.instruction,
    "dataset": args.dataset,
    "dtype": args.dtype,
    "device": args.device,
    "prompt_ids": captured["prompt"],
    "tokens": tokens,
    "normalized_actions": model.bin_centers[discretized].tolist(),
    "actions": [float(v) for v in actions],
    "top_logits": {"ids": top.indices.tolist(), "values": top.values.tolist()},
    "pixel_sums": [float(pixel[0, 3 * i:3 * i + 3].float().sum()) for i in range(pixel.shape[1] // 3)],
    "features_shape": list(features.shape),
}
features.astype(np.float32).tofile(args.out + ".f32")
if args.features_float32:
    # The towers and projector upcast (exact for bfloat16 weights) on the processor's float32 planes: the network's own numbers, free of bf16 activations.
    model.vision_backbone.float()
    model.projector.float()
    planes = processor(prompt, image)["pixel_values"].to(args.device, dtype=torch.float32)
    with torch.no_grad():
        model.projector(model.vision_backbone(planes))[0].float().cpu().numpy().astype(np.float32).tofile(args.out + ".fp32.f32")
pixel[0].float().cpu().numpy().astype(np.float32).tofile(args.out + ".pixels.f32")   # [3 · towers, H, W], the towers' planes in order
with open(args.out + ".json", "w") as f:
    json.dump(result, f, indent=1)
print(json.dumps({k: result[k] for k in ("tokens", "actions", "pixel_sums")}))
