#!/usr/bin/env python3
"""Gemma 4 image embeddings from transformers for Gemma4HfVisionTests (#2136).

Runs the checkpoint's own image processor on a PNG and the image tower with its projection in float32 (the checkpoint's bf16 weights upcast):
gemma4 checkpoints (E2B / E4B / 26B-A4B / 31B) through Gemma4VisionModel + Gemma4MultimodalEmbedder, gemma4_unified ones (12B) through
Gemma4UnifiedVisionEmbedder. Only the tower's tensors are read, so the language model is never built.

    gemma4_hf_vision_reference.py <checkpoint dir> <image.png> <out prefix>

Writes <out prefix>.bin (int32 rows, int32 width, rows x width float32: the rows the language model receives) and <out prefix>.json
(image size after the processor, rows, width, the transformers version).
"""
import json
import struct
import sys
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open
from transformers import AutoConfig, AutoImageProcessor, __version__


def tower_tensors(directory: Path, prefixes):
    files = sorted(directory.glob("*.safetensors"))
    tensors = {}
    for f in files:
        with safe_open(str(f), "pt") as st:
            for k in st.keys():
                if any(k.startswith(p) for p in prefixes):
                    tensors[k] = st.get_tensor(k).float()
    return tensors


def main():
    directory, png, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    config = AutoConfig.from_pretrained(directory)
    processor = AutoImageProcessor.from_pretrained(directory)
    image = Image.open(png).convert("RGB")
    batch = processor(images=[image], return_tensors="pt")
    pixels = batch["pixel_values"].float()
    positions = batch["image_position_ids"]
    with torch.no_grad():
        if config.model_type == "gemma4_unified":
            from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedVisionEmbedder

            embedder = Gemma4UnifiedVisionEmbedder(config.vision_config, config.text_config).float().eval()
            tensors = tower_tensors(directory, ["model.vision_embedder.", "model.embed_vision."])
            state = {k[len("model.vision_embedder."):]: v for k, v in tensors.items() if k.startswith("model.vision_embedder.")}
            state["multimodal_embedder.embedding_projection.weight"] = tensors["model.embed_vision.embedding_projection.weight"]
            missing, unexpected = embedder.load_state_dict(state, strict=False)
            assert not unexpected and all("multimodal_embedder.embedding_pre_projection_norm" in m for m in missing), (missing, unexpected)
            rows = embedder(pixels, positions, return_dict=True).pooler_output
            valid = (positions != -1).all(dim=-1)
            rows = rows[valid]
        else:
            from transformers.models.gemma4.modeling_gemma4 import Gemma4MultimodalEmbedder, Gemma4VisionModel

            config.vision_config._attn_implementation = "eager"
            tower = Gemma4VisionModel(config.vision_config).float().eval()
            embedder = Gemma4MultimodalEmbedder(config.vision_config, config.text_config).float().eval()
            tensors = tower_tensors(directory, ["model.vision_tower.", "model.embed_vision."])
            tower_state = {k[len("model.vision_tower."):]: v for k, v in tensors.items() if k.startswith("model.vision_tower.")}
            missing, unexpected = tower.load_state_dict(tower_state, strict=False)
            assert not unexpected and not [m for m in missing if "inv_freq" not in m], (missing, unexpected)
            embedder.load_state_dict({"embedding_projection.weight": tensors["model.embed_vision.embedding_projection.weight"]})
            hidden = tower(pixel_values=pixels, pixel_position_ids=positions).last_hidden_state
            rows = embedder(hidden)
    rows = rows.reshape(-1, rows.shape[-1]).float().contiguous()
    with open(out + ".bin", "wb") as f:
        f.write(struct.pack("<ii", rows.shape[0], rows.shape[1]))
        f.write(rows.numpy().astype("<f4").tobytes())
    meta = {"width": image.width, "height": image.height, "rows": rows.shape[0], "dim": rows.shape[1], "transformers": __version__}
    Path(out + ".json").write_text(json.dumps(meta) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
