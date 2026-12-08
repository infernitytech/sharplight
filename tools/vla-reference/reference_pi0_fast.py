"""Runs a LeRobot pi0-FAST checkpoint (issue #1906) with LeRobot's own code (PI0FastPolicy.predict_action_chunk, greedy, with the KV cache, and
the processors make_pi0_fast_pre_post_processors builds: normalization, the state discretized into the prompt, PaliGemma tokenizer, resize-with-pad,
FAST detokenization, un-normalization) on given camera images, a state and an instruction, and writes what
tests/Sharplight.Vision.Tests/Pi0FastTests.cs compares with:

  <out>.json         prompt (the text LeRobot tokenizes), prompt tokens (padding dropped), generated tokens (up to and including the end marker "|"),
                     normalized state, normalized and un-normalized actions [horizon, action dim], and a FAST round trip: a smooth action chunk,
                     its PaliGemma token sequence as LeRobot's ActionTokenizerProcessorStep writes it (without the start token and padding) and
                     what PI0FastPolicy.detokenize_actions makes of it
  <out>.pixels.f32   the cameras' preprocessed planes, concatenated ([3, 224, 224] each, in [-1, 1])
  <out>.image0.f32   the first camera's language-model rows [256, width] (SigLIP + projector)

Usage: python -I reference_pi0_fast.py <model dir> <out prefix> --image a.png [--image b.png ...] --state 0.1,0.2,... --instruction "..." \
           [--device cpu|cuda] [--dtype float32|bfloat16] [--max-steps N] [--no-prefix-check]
The model folder needs the PaliGemma tokenizer files (tokenizer.json, ...; LeRobot would fetch the gated google/paligemma-3b-pt-224) and the
FAST action tokenizer the config names (action_tokenizer_name) in action_tokenizer/ (processor_config.json, tokenizer.json, ...) or in a folder named
like that repository inside or beside the model folder. A folder with
the `sharplight_tiny_pi0_fast` marker is built with tiny_pi0_fast.py's widths (and does not check the "Action: " prefix: random weights).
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
parser.add_argument("--device", default="cpu")
parser.add_argument("--dtype", default="float32")
parser.add_argument("--max-steps", type=int, default=0)
parser.add_argument("--no-prefix-check", action="store_true", help="do not assert that the generated tokens start with \"Action: \"")
args = parser.parse_args()

model = Path(args.model)
tiny = (model / "sharplight_tiny_pi0_fast").exists()
if tiny:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import tiny_pi0_fast

    tiny_pi0_fast.patch()

from lerobot.configs import PreTrainedConfig  # noqa: E402
from lerobot.lerobot_types import TransitionKey  # noqa: E402
from lerobot.policies.pi0_fast.modeling_pi0_fast import PI0FastPolicy  # noqa: E402
from lerobot.policies.pi0_fast.processor_pi0_fast import make_pi0_fast_pre_post_processors  # noqa: E402
from lerobot.processor import ActionTokenizerProcessorStep  # noqa: E402
from lerobot.utils.constants import ACTION_TOKEN_MASK, ACTION_TOKENS  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
config = PreTrainedConfig.from_pretrained(model)
config.dtype = getattr(torch, args.dtype)
config.device = args.device
config.text_tokenizer_name = str(model)
# The FAST tokenizer: action_tokenizer/ in the model folder, else a folder named like the configured repository inside or beside it (as Sharplight's importer looks).
fast_name = config.action_tokenizer_name.rstrip("/").split("/")[-1]
fast_dir = next((d for d in [model / "action_tokenizer", model / fast_name, model.parent / fast_name] if (d / "processor_config.json").exists()), None)
if fast_dir is None:
    raise SystemExit(f"the FAST tokenizer ({config.action_tokenizer_name}) is not in {model / 'action_tokenizer'}")
config.action_tokenizer_name = str(fast_dir)
if tiny or args.no_prefix_check:
    config.validate_action_token_prefix = False
if args.max_steps > 0:
    config.max_decoding_steps = args.max_steps
policy = PI0FastPolicy.from_pretrained(model, config=config)
policy.eval()

pipeline = json.loads((model / "policy_preprocessor.json").read_text())
state_file = next((s.get("state_file") for s in pipeline["steps"] if s["registry_name"] == "normalizer_processor"), None)
dataset_stats = {}
if state_file is not None and (model / state_file).exists():
    for key, value in load_file(str(model / state_file)).items():
        feature, stat = key.rsplit(".", 1)
        dataset_stats.setdefault(feature, {})[stat] = value
pre, post = make_pi0_fast_pre_post_processors(config, dataset_stats=dataset_stats or None)

camera_keys = [k for k in config.image_features if "empty_camera" not in k]
if len(camera_keys) != len(args.image):
    raise SystemExit(f"the model has {len(camera_keys)} cameras ({camera_keys}), {len(args.image)} images given")
state = [float(v) for v in args.state.split(",")]
batch = {"task": args.instruction, "observation.state": torch.tensor([state], dtype=torch.float32)}
for key, path in zip(camera_keys, args.image, strict=True):
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    batch[key] = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255.0

# The generated tokens: wrap the decoder's sampler to keep them.
generated = {}
sampler = policy.model.sample_actions_fast_kv_cache if config.use_kv_cache else policy.model.sample_actions_fast


def keep(*a, **k):
    t = sampler(*a, **k)
    generated["tokens"] = t[0].tolist()
    return t


if config.use_kv_cache:
    policy.model.sample_actions_fast_kv_cache = keep
else:
    policy.model.sample_actions_fast = keep

with torch.no_grad():
    processed = pre(batch)
    mask = processed["observation.language.attention_mask"][0].bool()
    tokens = processed["observation.language.tokens"][0][mask].tolist()
    normalized = policy.predict_action_chunk(processed)
    actions = post(normalized)
    images, _ = policy._preprocess_images(processed)
    pixels = torch.cat([img[0].float().cpu().reshape(-1) for img in images[: len(camera_keys)]])
    rows = policy.model.paligemma_with_expert.embed_image(images[0])[0].float().cpu()

# Generated tokens up to and including the end marker (greedy decoding stops there; the rest is zero-filled).
bar = policy._paligemma_tokenizer.convert_tokens_to_ids("|")
gen = generated["tokens"]
gen = gen[: gen.index(bar) + 1] if bar in gen else gen

# FAST round trip on a smooth chunk in the normalized range: LeRobot's training-side tokenization, then its detokenization.
horizon, dim = int(normalized.shape[1]), int(normalized.shape[2])
t = np.linspace(0, 1, horizon)[:, None]
chunk = (0.6 * np.sin(2 * np.pi * (t * (1 + np.arange(dim)[None, :] * 0.3) + 0.1 * np.arange(dim)[None, :])) - 0.2 + 0.05 * np.arange(dim)[None, :])
step = ActionTokenizerProcessorStep(action_tokenizer_name=config.action_tokenizer_name, max_action_tokens=config.max_action_tokens,
                                    fast_skip_tokens=config.fast_skip_tokens, paligemma_tokenizer_name=config.text_tokenizer_name)
tokenized = step({TransitionKey.ACTION: torch.tensor(chunk[None], dtype=torch.float32), TransitionKey.COMPLEMENTARY_DATA: {}})
comp = tokenized[TransitionKey.COMPLEMENTARY_DATA]
seq = comp[ACTION_TOKENS][0][comp[ACTION_TOKEN_MASK][0]].tolist()[1:]  # without the start token
round_trip = policy.detokenize_actions(torch.tensor(seq), action_horizon=horizon, action_dim=dim)

out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
pixels.numpy().astype(np.float32).tofile(f"{out}.pixels.f32")
rows.numpy().astype(np.float32).tofile(f"{out}.image0.f32")
result = {
    "instruction": args.instruction,
    "images": [Path(p).name for p in args.image],
    "state": state,
    "dtype": args.dtype,
    "device": args.device,
    "prompt": processed["task"][0] if isinstance(processed.get("task"), list) else None,
    "tokens": tokens,
    "generated": gen,
    "normalized_state": processed["observation.state"][0].float().cpu().tolist(),
    "horizon": horizon,
    "dimension": dim,
    "normalized_actions": normalized[0].float().cpu().reshape(-1).tolist(),
    "actions": actions[0].float().cpu().reshape(-1).tolist(),
    "fast_chunk": chunk.reshape(-1).tolist(),
    "fast_tokens": seq,
    "fast_actions": round_trip.float().cpu().reshape(-1).tolist(),
}
Path(f"{out}.json").write_text(json.dumps(result, indent=1))
print("wrote", out, "prompt tokens", len(tokens), "generated", len(gen), "first action", result["actions"][:dim])
