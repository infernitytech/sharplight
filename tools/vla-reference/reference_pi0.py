"""Runs a LeRobot pi0 checkpoint (issue #1805) with LeRobot's own code (PI0Policy.predict_action_chunk and the saved processor pipelines:
newline, PaliGemma tokenizer, MEAN_STD / MIN_MAX / QUANTILES normalization, resize-with-pad, un-normalization) on given camera images, a
state and an instruction, starting the flow from seeded Gaussian noise, and writes what tests/Sharplight.Vision.Tests/Pi0Tests.cs compares with:

  <out>.json         prompt tokens (padding dropped), normalized state, normalized and un-normalized actions [horizon, action dim]
  <out>.noise.f32    the initial noise [chunk, max action dim] (numpy default_rng(seed).standard_normal, float32)
  <out>.pixels.f32   the cameras' preprocessed planes, concatenated ([3, 224, 224] each, in [-1, 1])
  <out>.image0.f32   the first camera's language-model rows [256, width] (SigLIP + projector)

Usage: python -I reference_pi0.py <model dir> <out prefix> --image a.png [--image b.png ...] --state 0.1,0.2,... --instruction "..." \
           [--seed 0] [--device cpu|cuda] [--dtype float32|bfloat16]
The model folder needs the PaliGemma tokenizer files (tokenizer.json, tokenizer_config.json, ...; LeRobot would fetch the gated
google/paligemma-3b-pt-224). A folder with the `sharplight_tiny_pi0` marker is built with tiny_pi0.py's widths.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("model")
parser.add_argument("out")
parser.add_argument("--image", action="append", required=True)
parser.add_argument("--state", required=True)
parser.add_argument("--instruction", required=True)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--device", default="cpu")
parser.add_argument("--dtype", default="float32")
args = parser.parse_args()

model = Path(args.model)
if (model / "sharplight_tiny_pi0").exists():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import tiny_pi0

    tiny_pi0.patch()

from lerobot.configs import PreTrainedConfig  # noqa: E402
from lerobot.policies.pi0.modeling_pi0 import PI0Policy  # noqa: E402
from lerobot.policies.pi0.processor_pi0 import make_pi0_pre_post_processors  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
config = PreTrainedConfig.from_pretrained(model)
config.dtype = getattr(torch, args.dtype)
config.device = args.device
policy = PI0Policy.from_pretrained(model, config=config)
policy.eval()

# The processors as make_pi0_pre_post_processors builds them for training, with the checkpoint's dataset statistics (the normalizer's
# state file) and the tokenizer from the model folder (the saved pipelines name the Hub tokenizer, which LeRobot 0.7 resolves as a file).
pipeline = json.loads((model / "policy_preprocessor.json").read_text())
state_file = next(s["state_file"] for s in pipeline["steps"] if s["registry_name"] == "normalizer_processor")
dataset_stats = {}
for key, value in load_file(str(model / state_file)).items():
    feature, stat = key.rsplit(".", 1)
    dataset_stats.setdefault(feature, {})[stat] = value
config.text_tokenizer_name = str(model)
pre, post = make_pi0_pre_post_processors(config, dataset_stats=dataset_stats)

camera_keys = [k for k in config.image_features if "empty_camera" not in k]
if len(camera_keys) != len(args.image):
    raise SystemExit(f"the model has {len(camera_keys)} cameras ({camera_keys}), {len(args.image)} images given")
batch = {"task": args.instruction, "observation.state": torch.tensor([[float(v) for v in args.state.split(",")]], dtype=torch.float32)}
for key, path in zip(camera_keys, args.image, strict=True):
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    batch[key] = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255.0

with torch.no_grad():
    processed = pre(batch)
    mask = processed["observation.language.attention_mask"][0].bool()
    tokens = processed["observation.language.tokens"][0][mask].tolist()
    noise = np.random.default_rng(args.seed).standard_normal((1, config.chunk_size, config.max_action_dim)).astype(np.float32)
    normalized = policy.predict_action_chunk(processed, noise=torch.from_numpy(noise))
    actions = post(normalized)
    images, _ = policy._preprocess_images(processed)
    pixels = torch.cat([img[0].float().cpu().reshape(-1) for img in images[: len(camera_keys)]])
    rows = policy.model.paligemma_with_expert.embed_image(images[0])[0].float().cpu()

out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
noise[0].tofile(f"{out}.noise.f32")
pixels.numpy().astype(np.float32).tofile(f"{out}.pixels.f32")
rows.numpy().astype(np.float32).tofile(f"{out}.image0.f32")
result = {
    "instruction": args.instruction,
    "images": [Path(p).name for p in args.image],
    "state": [float(v) for v in args.state.split(",")],
    "seed": args.seed,
    "dtype": args.dtype,
    "device": args.device,
    "tokens": tokens,
    "normalized_state": processed["observation.state"][0].float().cpu().tolist(),
    "horizon": int(normalized.shape[1]),
    "dimension": int(normalized.shape[2]),
    "normalized_actions": normalized[0].float().cpu().reshape(-1).tolist(),
    "actions": actions[0].float().cpu().reshape(-1).tolist(),
}
Path(f"{out}.json").write_text(json.dumps(result, indent=1))
print("wrote", out, "tokens", len(tokens), "first action", result["actions"][: result["dimension"]])
