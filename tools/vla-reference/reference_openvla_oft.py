"""Reference of an OpenVLA-OFT checkpoint (issues #1807, #1912): runs openvla-oft's own inference path (experiments/robot/openvla_utils.py `get_vla_action`
with the L1-regression action head and the proprio projector: PrismaticProcessor per camera, the pixel planes stacked, the state normalized with the
dataset's q01 / q99, `OpenVLAForActionPrediction.predict_action` with bidirectional attention, see oft_stack.py) on already center-cropped
224 x 224 images (oft_center_crop.py; the policy's own crop runs TensorFlow). Writes <out>.json (prompt ids, state, normalized state, normalized and
un-normalized action chunk), <out>.pixels.f32 (the planes, [6 · cameras, 224, 224]), <out>.image_rows.f32 (the projector's rows of all cameras,
[cameras · 256, hidden]) and <out>.hidden.f32 (the language model's rows the action head reads, [chunk · action dim, hidden]).

FiLM checkpoints (a vision_backbone--<step>_checkpoint.pt beside the shards, #1912) are wrapped as openvla_utils._apply_film_to_vla does: LoRA
(rank from the checkpoint, alpha min(rank, 16), gaussian init: the language model's adapters stay zero) over the whole model, the
FiLMedPrismaticVisionBackbone, then the checkpoint's vision backbone state (base weights, LoRA pairs, per-block FiLM scale / shift). A checkpoint
without a proprio_projector file runs without the state (--state may be empty).

Usage: python reference_openvla_oft.py <model dir> <out prefix> --image <cropped.png> [--image ...] --state v,v,... --instruction TEXT
       --dataset KEY [--dtype float32|bfloat16] [--device cpu|cuda]
Keep "libero" / "aloha" / "bridge" in the dataset key or the model path: openvla-oft picks its constants (chunk length, action and state width) from the
command line.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oft_stack  # noqa: E402  (before the model's remote code: stubs and the bidirectional attention)
from oft_stack import FiLMedPrismaticVisionBackbone, L1RegressionActionHead, ProprioProjector, constants, load_state  # noqa: E402
from transformers import AutoModelForVision2Seq, AutoProcessor  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("out")
ap.add_argument("--image", action="append", required=True)
ap.add_argument("--state", default="")
ap.add_argument("--instruction", required=True)
ap.add_argument("--dataset", required=True)
ap.add_argument("--dtype", default="float32")
ap.add_argument("--device", default="cpu")
args = ap.parse_args()
dtype = getattr(torch, args.dtype)
model_dir = Path(args.model)
if (model_dir / "sharplight_tiny_vits").exists():
    from tiny_vits import tiny
    timm.create_model = tiny

processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
vla = AutoModelForVision2Seq.from_pretrained(args.model, trust_remote_code=True, torch_dtype=dtype, low_cpu_mem_usage=True,
                                             attn_implementation="sdpa").to(args.device).eval()
film_files = glob.glob(str(model_dir / "vision_backbone--*_checkpoint.pt"))
use_film = bool(film_files)
if use_film:
    from peft import LoraConfig, get_peft_model

    film_state = load_state(film_files[0])
    rank = next(v.shape[0] for k, v in film_state.items() if k.endswith("lora_A.default.weight"))
    vla = get_peft_model(vla, LoraConfig(r=rank, lora_alpha=min(rank, 16), lora_dropout=0.0, target_modules="all-linear",
                                         init_lora_weights="gaussian"))
    vla.model.vision_backbone = FiLMedPrismaticVisionBackbone(vision_backbone=vla.vision_backbone, llm_dim=vla.llm_dim)
    vla.model.vision_backbone.load_state_dict(film_state)
    vla = vla.model
    vla.vision_backbone = vla.vision_backbone.to(dtype).to(args.device)
    vla.eval()
vla.vision_backbone.set_num_images_in_input(len(args.image))
stats_path = model_dir / "dataset_statistics.json"
if stats_path.exists():
    vla.norm_stats = json.loads(stats_path.read_text())

llm_dim = vla.llm_dim
action_head = L1RegressionActionHead(input_dim=llm_dim, hidden_dim=llm_dim, action_dim=constants.ACTION_DIM)
action_head.load_state_dict(load_state(glob.glob(str(model_dir / "action_head--*_checkpoint.pt"))[0]))
action_head = action_head.to(dtype).to(args.device).eval()
proprio_files = glob.glob(str(model_dir / "proprio_projector--*_checkpoint.pt"))
proprio_projector = None
if proprio_files:
    proprio_projector = ProprioProjector(llm_dim=llm_dim, proprio_dim=constants.PROPRIO_DIM)
    proprio_projector.load_state_dict(load_state(proprio_files[0]))
    proprio_projector = proprio_projector.to(dtype).to(args.device).eval()

images = [Image.open(p).convert("RGB") for p in args.image]
prompt = f"In: What action should the robot take to {args.instruction}?\nOut:"
inputs = processor(prompt, images[0]).to(args.device, dtype=dtype)
if len(images) > 1:
    extra = [processor(prompt, im).to(args.device, dtype=dtype)["pixel_values"] for im in images[1:]]
    inputs["pixel_values"] = torch.cat([inputs["pixel_values"]] + extra, dim=1)

# openvla_utils.normalize_proprio
state = np.array([float(v) for v in args.state.split(",") if v])
proprio = None
if proprio_projector is not None:
    stats = vla.norm_stats[args.dataset]["proprio"]
    if constants.ACTION_PROPRIO_NORMALIZATION_TYPE == constants.NormalizationType.BOUNDS:
        mask, high, low = stats.get("mask", np.ones_like(stats["min"], dtype=bool)), np.array(stats["max"]), np.array(stats["min"])
    else:
        mask, high, low = stats.get("mask", np.ones_like(stats["q01"], dtype=bool)), np.array(stats["q99"]), np.array(stats["q01"])
    proprio = np.clip(np.where(mask, 2 * (state - low) / (high - low + 1e-8) - 1, state), a_min=-1.0, a_max=1.0)

# The vision backbone's output inside predict_action (with FiLM it depends on the prompt).
captured = {}
vla.vision_backbone.register_forward_hook(lambda module, inputs, output: captured.setdefault("patches", output))

with torch.inference_mode():
    actions, hidden = vla.predict_action(**inputs, unnorm_key=args.dataset, do_sample=False, proprio=proprio, proprio_projector=proprio_projector,
                                         action_head=action_head, use_film=use_film)
    pixel = inputs["pixel_values"]
    rows = vla.projector(captured["patches"])[0]
    normalized = action_head.predict_action(hidden).reshape(constants.NUM_ACTIONS_CHUNK, constants.ACTION_DIM)

prompt_ids = processor.tokenizer(prompt)["input_ids"]
result = {
    "instruction": args.instruction,
    "dataset": args.dataset,
    "dtype": args.dtype,
    "device": args.device,
    "images": [Path(p).name for p in args.image],
    "prompt_ids": prompt_ids,
    "chunk": constants.NUM_ACTIONS_CHUNK,
    "action_dim": constants.ACTION_DIM,
    "film": use_film,
    "state": state.tolist(),
    "normalized_state": [] if proprio is None else proprio.tolist(),
    "normalized_actions": normalized.float().cpu().numpy().reshape(-1).tolist(),
    "actions": np.asarray(actions, dtype=np.float64).reshape(-1).tolist(),
}
pixel[0].float().cpu().numpy().astype(np.float32).tofile(args.out + ".pixels.f32")
rows.float().cpu().numpy().astype(np.float32).tofile(args.out + ".image_rows.f32")
hidden[0].float().cpu().numpy().astype(np.float32).tofile(args.out + ".hidden.f32")
with open(args.out + ".json", "w") as f:
    json.dump(result, f, indent=1)
print(json.dumps({k: result[k] for k in ("prompt_ids", "normalized_state")}))
print(np.asarray(actions))
