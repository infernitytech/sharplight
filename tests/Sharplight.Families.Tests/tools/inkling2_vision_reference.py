"""Image embeddings of an Inkling 2 vision tower from transformers (float32) on exactly the weights of an `inkling2v` mmproj GGUF.

Usage: python inkling2_vision_reference.py <llama.cpp checkout> <mmproj.gguf> <image> <out.bin>

Builds transformers 5.24's Inkling2VisionModel from the mmproj's hyper-parameters, loads the GGUF's tensors (f16 / bf16 widened to float32;
the patch convolution [H, 3, p, p] back to the linear map of (row, column, channel) patches), runs Inkling2ImageProcessor on the image (RGB,
padding to whole merge units with -1, no resize) and writes the merged-token embeddings as int32 rows, int32 width, rows x width float32 (the
format of mtmd_image_embeddings.c). Needs torchvision for the image processor.
"""
import struct
import sys

import numpy as np
import torch
from PIL import Image

llama, mmproj, image_path, out = sys.argv[1:5]
sys.path.insert(0, llama + "/gguf-py")
import gguf  # noqa: E402
from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig  # noqa: E402
from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor  # noqa: E402
from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel  # noqa: E402

reader = gguf.GGUFReader(mmproj)


def field(name):
    return reader.fields[name].contents()


tensors = {}
for t in reader.tensors:
    if t.tensor_type == gguf.GGMLQuantizationType.BF16:
        data = (np.frombuffer(np.ascontiguousarray(t.data).tobytes(), dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
        data = np.array(t.data).astype(np.float32)
    tensors[t.name] = torch.from_numpy(np.ascontiguousarray(data).reshape([int(d) for d in reversed(t.shape)]))

hidden = int(field("clip.vision.embedding_length"))
patch = int(field("clip.vision.patch_size"))
grid = int(round(tensors["v.position_embd.weight"].shape[0] ** 0.5))
config = Inkling2VisionConfig(
    hidden_size=hidden, intermediate_size=int(field("clip.vision.feed_forward_length")), num_hidden_layers=int(field("clip.vision.block_count")),
    num_attention_heads=int(field("clip.vision.attention.head_count")), patch_size=patch, spatial_merge_size=int(field("clip.vision.spatial_merge_size")),
    layer_norm_eps=float(field("clip.vision.attention.layer_norm_epsilon")), posemb_grid_size=grid,
    projection_hidden_dim=tensors["mm.1.weight"].shape[0], projector_bias="mm.1.bias" in tensors, text_hidden_size=tensors["mm.2.weight"].shape[0],
    rope_parameters={"rope_type": "axial", "rope_theta": 10000.0})
config._attn_implementation = "eager"
model = Inkling2VisionModel(config).eval()

state = {
    "embeddings.class_embedding": tensors["v.class_embd"],
    "embeddings.cls_position_embedding": tensors["v.class_position_embd.weight"],
    "embeddings.position_embedding.weight": tensors["v.position_embd.weight"],
    # The converter laid the linear (row, column, channel) map out as the convolution [H, C, p, p].
    "embeddings.patch_embedding.weight": tensors["v.patch_embd.weight"].permute(0, 2, 3, 1).reshape(hidden, -1),
    "pre_layernorm.weight": tensors["v.pre_ln.weight"], "pre_layernorm.bias": tensors["v.pre_ln.bias"],
    "merger.linear_1.weight": tensors["mm.1.weight"], "merger.linear_2.weight": tensors["mm.2.weight"],
}
layer = {"ln1": "layernorm_before", "ln2": "layernorm_after", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
         "attn_out": "self_attn.out_proj", "ffn_up": "mlp.fc1", "ffn_down": "mlp.fc2"}
for il in range(config.num_hidden_layers):
    for g, h in layer.items():
        for kind in ("weight", "bias"):
            state[f"layers.{il}.{h}.{kind}"] = tensors[f"v.blk.{il}.{g}.{kind}"]
    state[f"layers.{il}.lambda_1"] = tensors[f"v.blk.{il}.ls1.weight"]
    state[f"layers.{il}.lambda_2"] = tensors[f"v.blk.{il}.ls2.weight"]
for name in ("mm.1.bias", "mm.2.bias"):
    if name in tensors:
        state[name.replace("mm.1", "merger.linear_1").replace("mm.2", "merger.linear_2")] = tensors[name]
missing, unexpected = model.load_state_dict(state, strict=False)
assert not unexpected and all("inv_freq" in m for m in missing), (missing, unexpected)

size = patch * config.spatial_merge_size
processor = Inkling2ImageProcessor(size={"height": size, "width": size}, image_mean=list(field("clip.vision.image_mean")),
                                   image_std=list(field("clip.vision.image_std")))
inputs = processor(images=[Image.open(image_path).convert("RGB")], return_tensors="pt")
with torch.no_grad():
    embeddings = model(pixel_values=inputs["pixel_values"], image_grid_thw=inputs["image_grid_thw"]).pooler_output
rows, width = embeddings.shape
with open(out, "wb") as f:
    f.write(struct.pack("<ii", rows, width))
    f.write(embeddings.numpy().astype("<f4").tobytes())
print(f"{rows} rows x {width}, grid {inputs['image_grid_thw'].tolist()}")
