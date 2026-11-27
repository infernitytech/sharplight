"""Tower reference for a real Llama 4 mmproj (issue #130): transformers' Llama4VisionModel and Llama4MultiModalProjector in float32 on the mmproj's
own weights (the GGUF tensors mapped back to their Hugging Face names), fed by the release's Llama4ImageProcessor (torchvision, bfloat16 pixels).

Usage: python llama4_reference.py <config_dir> <image.png> <out.json> --mmproj <mmproj.gguf> [--gguf-py <llama.cpp>/gguf-py]

<config_dir> holds the release's config.json and preprocessor_config.json (e.g. unsloth/Llama-4-Scout-17B-16E-Instruct without the weights).
Writes the image embeddings of every view (tiles in raster order, then the global view; [tokens, text hidden] after the projector), the tile grid
("tile_rows", "tile_columns"; 0 for an untiled image) and "image_tokens". Needs torch, torchvision, transformers >= 5 and gguf (pip or the
llama.cpp checkout's gguf-py).
"""
import json
import sys

import numpy as np
import torch
from PIL import Image
from transformers import AutoConfig, AutoImageProcessor
from transformers.models.llama4.modeling_llama4 import Llama4MultiModalProjector, Llama4VisionModel

config_dir, png, out = sys.argv[1], sys.argv[2], sys.argv[3]
mmproj = sys.argv[sys.argv.index("--mmproj") + 1]
if "--gguf-py" in sys.argv:
    sys.path.insert(0, sys.argv[sys.argv.index("--gguf-py") + 1])
import gguf  # noqa: E402

config = AutoConfig.from_pretrained(config_dir)
vision = Llama4VisionModel(config.vision_config).eval()
projector = Llama4MultiModalProjector(config).eval()

# GGUF name -> Hugging Face name (vision_model.* / multi_modal_projector.*).
block = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_out": "self_attn.o_proj",
         "ln1": "input_layernorm", "ln2": "post_attention_layernorm", "attn_post_norm": "post_attention_layernorm",
         "ffn_up": "mlp.fc1", "ffn_down": "mlp.fc2"}
top = {"v.patch_embd.weight": "patch_embedding.linear.weight", "v.class_embd": "class_embedding",
       "v.position_embd.weight": "positional_embedding_vlm", "v.pre_ln.weight": "layernorm_pre.weight", "v.pre_ln.bias": "layernorm_pre.bias",
       "v.post_ln.weight": "layernorm_post.weight", "v.post_ln.bias": "layernorm_post.bias",
       "mm.model.mlp.1.weight": "vision_adapter.mlp.fc1.weight", "mm.model.mlp.2.weight": "vision_adapter.mlp.fc2.weight"}
state = {}
proj_state = {}
for t in gguf.GGUFReader(mmproj).tensors:
    data = torch.from_numpy(np.array(t.data, dtype=np.float32))
    if t.name == "mm.model.fc.weight":
        proj_state["linear_1.weight"] = data
        continue
    if t.name in top:
        name = top[t.name]
    else:
        _, _, il, module, kind = t.name.split(".")
        name = f"model.layers.{il}.{block[module]}.{kind}"
    state[name] = data

expected = vision.state_dict()
for k, v in state.items():
    state[k] = v.reshape(expected[k].shape)
missing = set(expected) - set(state)
if missing:
    raise SystemExit(f"weights missing from the mmproj: {sorted(missing)}")
vision.load_state_dict(state)
projector.load_state_dict(proj_state)

processor = AutoImageProcessor.from_pretrained(config_dir)
image = Image.open(png).convert("RGB")
inputs = processor(images=[image], return_tensors="pt")
pixel_values = inputs["pixel_values"].float()
rows, columns = (int(v) for v in inputs["aspect_ratios"].reshape(-1).tolist())
with torch.no_grad():
    features = vision(pixel_values).last_hidden_state
    embeddings = projector(features.reshape(-1, features.shape[-1]))

tiled = rows * columns > 1
result = {"width": image.width, "height": image.height, "tile_rows": rows if tiled else 0, "tile_columns": columns if tiled else 0,
          "views": int(pixel_values.shape[0]), "image_tokens": int(embeddings.shape[0]),
          "embeddings": [float(f"{v:.6g}") for v in embeddings.reshape(-1).tolist()]}
with open(out, "w") as f:
    json.dump(result, f)
print("views", result["views"], "grid", rows, columns, "tokens", result["image_tokens"], "rms", embeddings.pow(2).mean().sqrt().item())
