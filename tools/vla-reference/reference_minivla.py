"""Reference of a MiniVLA checkpoint (issue #1911): runs openvla-mini's own code (load_vla on the Prismatic training checkpoint, OpenVLA.predict_action
with greedy decoding) on one or more images and writes <out>.json (prompt ids, action tokens, the normalized and un-normalized action predict_action
returns, for VQ models the whole decoded chunk, the first step's top logits), <out>.f32 (the projector's rows of the images, float32 [rows, hidden]) and
<out>.pixels.f32 (the towers' planes of the first image, [3 · towers, H, W]).

The model folder is a Prismatic run folder (config.json, dataset_statistics.json, checkpoints/step-*.pt; the newest step is used) with openvla-mini's
VQ-VAE in vq/<name>/ for the -vq- variants (Stanford-ILIAD/pretrain_vq; openvla-mini opens it relative to the working directory, so the script runs
from the model folder). Images are given oldest first (history2: the previous frame, then the current one; wrist: the third-person image, then the wrist).

Usage: python -I reference_minivla.py <run dir> <out prefix> --image IMG [--image IMG] [--instruction TEXT] [--dataset KEY] [--dtype float32|bfloat16]
       [--device cpu|cuda]
The checkpoints are float32 (openvla-mini's LIBERO evaluation casts them to bfloat16 on CUDA): the float32 run on the CPU is the precise reference,
the bfloat16 CUDA run the deployed one.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("out")
ap.add_argument("--image", action="append", required=True)
ap.add_argument("--instruction", default="pick up the black bowl on the left and put it in the tray")
ap.add_argument("--dataset", default=None)
ap.add_argument("--dtype", default="float32")
ap.add_argument("--device", default="cpu")
args = ap.parse_args()
model_dir = Path(args.model).resolve()
out = str(Path(args.out).resolve())

import minivla_stack  # noqa: E402

if (model_dir / "sharplight_tiny_minivla").exists():
    minivla_stack.use_tiny_towers()
    import tiny_minivla  # noqa: E402

    tiny_minivla.patch_qwen_config(model_dir)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers.generation.utils import GenerationMixin  # noqa: E402

checkpoint = sorted((model_dir / "checkpoints").glob("step-*.pt"))[-1]
run = json.loads((model_dir / "config.json").read_text())["vla"]
sequence = int(run.get("image_sequence_len", 1))
os.chdir(model_dir)  # VQ tokenizers open vq/<name> relative to the working directory
vla = minivla_stack.load_vla(str(checkpoint), load_for_training=False, image_sequence_len=sequence)
dtype = getattr(torch, args.dtype)
vla.vision_backbone.to(dtype=dtype)
vla.llm_backbone.to(dtype=dtype)
vla.to(dtype=dtype).to(args.device).eval()
if args.device == "cpu":
    vla.enable_mixed_precision_training = False

images = [Image.open(p).convert("RGB") for p in args.image]
image = images if len(images) > 1 else images[0]

captured = {}
generate = GenerationMixin.generate


def capture(self, *a, **kw):
    ids = generate(self, *a, **kw)
    captured["ids"] = ids[0].tolist()
    captured["prompt"] = kw["input_ids"][0].tolist()
    captured["pixel_values"] = kw["pixel_values"]
    return ids


GenerationMixin.generate = capture
tokenizer = vla.action_tokenizer
autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device == "cuda" and vla.enable_mixed_precision_training)
with torch.no_grad():
    actions = vla.predict_action(image, args.instruction, unnorm_key=args.dataset, do_sample=False)
    pixel = captured["pixel_values"]
with torch.no_grad(), autocast:
    features = vla.projector(vla.vision_backbone(pixel))[0].float().cpu().numpy()
    prompt_ids = torch.tensor([captured["prompt"]], device=args.device)
    logits = vla(input_ids=prompt_ids, pixel_values=pixel).logits[0, -1].float().cpu()

dim = vla.get_action_dim(args.dataset)
tokens = captured["ids"][-dim:]
stats = vla.get_action_stats(args.dataset)
low, high = np.array(stats["q01"]), np.array(stats["q99"])
mask = np.array(stats.get("mask", np.ones_like(low, dtype=bool)))
result = {
    "instruction": args.instruction,
    "dataset": args.dataset or next(iter(vla.norm_stats)),
    "images": [Path(p).name for p in args.image],
    "dtype": args.dtype,
    "device": args.device,
    "checkpoint": checkpoint.name,
    "action_tokenizer": run.get("action_tokenizer"),
    "tokenizer_len": int(tokenizer.tokenizer_len),
    "prompt_ids": captured["prompt"],
    "tokens": tokens,
    "actions": [float(v) for v in actions],
    "top_logits": {"ids": torch.topk(logits, 10).indices.tolist(), "values": torch.topk(logits, 10).values.tolist()},
    "features_shape": list(features.shape),
}
if isinstance(tokenizer, minivla_stack.VQActionTokenizer):
    # The whole chunk the codes decode to (predict_action returns its first step).
    codes = np.clip(tokenizer.tokenizer_len - 1 - np.array(tokens), 0, tokenizer.n_bins - 1)
    vq = tokenizer.vq_vae
    with torch.no_grad():
        latent = vq.draw_code_forward(torch.from_numpy(codes).reshape(-1, vq.vqvae_groups))
        chunk = vq.get_action_from_latent(latent)[0].float().numpy()
    result["codes"] = codes.tolist()
    result["normalized_chunk"] = chunk.tolist()
    result["chunk"] = np.where(mask, 0.5 * (chunk + 1) * (high - low) + low, chunk).tolist()
    result["normalized_actions"] = chunk[0].tolist()
else:
    result["normalized_actions"] = tokenizer.decode_token_ids_to_actions(np.array(tokens)).tolist()

features.astype(np.float32).tofile(out + ".f32")
first = pixel if isinstance(pixel, dict) else {"img": pixel}
planes = [v[0, 0] if v.ndim == 5 else v[0] for v in first.values()]
torch.cat(planes, 0).float().cpu().numpy().astype(np.float32).tofile(out + ".pixels.f32")
with open(out + ".json", "w") as f:
    json.dump(result, f, indent=1)
print(json.dumps({k: result[k] for k in ("tokens", "actions")}))
