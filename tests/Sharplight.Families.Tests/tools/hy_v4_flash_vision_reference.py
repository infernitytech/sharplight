"""Image embeddings of Hy4-flash's tower (#481): transformers (hy_v4_vl vision tower, PR 50903) in f32 on the mmproj's f16-rounded weights or on the bf16 release; GELU exact or tanh
(gelu / gelu_pytorch_tanh). Writes int32 rows, int32 width, rows x width float32.

    python hy_v4_flash_vision_reference.py <dir with model.safetensors (vit.*), config.json, processor_config.json> <image> <gelu|gelu_pytorch_tanh> <f16|bf16> <out.bin>

transformers needs PR 50903 (3e41f9fa14, 5.25.0.dev0)."""
import sys, json, struct, torch, numpy as np
from PIL import Image
from safetensors.torch import load_file
from transformers.models.hy_v4_vl.configuration_hy_v4_vl import HYV4VLVisionConfig
from transformers.models.hy_v4_vl import modeling_hy_v4_vl as M
from transformers.models.hy_v4_vl.image_processing_pil_hy_v4_vl import HYV4VLImageProcessorPil as P
d, png, act, f16, out = sys.argv[1:6]
c = json.load(open(d + "/config.json"))["vision_config"]
keys = ("hidden_size intermediate_size interpolate_mode rms_norm_eps num_attention_heads num_channels num_hidden_layers out_hidden_size patch_size spatial_merge_size max_image_size").split()
cfg = HYV4VLVisionConfig(**{k: c[k] for k in keys}, hidden_act=act); cfg._attn_implementation = "sdpa"
cls = [getattr(M, n) for n in dir(M) if n.startswith("HYV4VLVision") and n.endswith("Model")][0]
m = cls(cfg).float().eval()
w = load_file(d + "/model.safetensors")
sd = m.state_dict()
def rename(k):
    k = k[4:]
    for a, b in (('input_layernorm','layer_norm1'),('post_attention_layernorm','layer_norm2'),('mlp.dense_h_to_4h','mlp.fc1'),('mlp.dense_4h_to_h','mlp.fc2'),('perceive.norm.','patch_merger.before_rms.'),('perceive.proj.0.','patch_merger.proj_conv.'),('perceive.proj.2.','patch_merger.proj_out.'),('perceive.image_newline','patch_merger.image_newline')):
        k = k.replace(a, b)
    return k
w = {rename(k): v.float() for k, v in w.items()}
if f16 == "f16":
    w = {k: (v.half().float() if v.ndim >= 2 and "position_embedding" not in k else v) for k, v in w.items()}
miss = set(sd) - set(w); extra = set(w) - set(sd)
print("missing", sorted(miss)[:12], len(miss), "extra", sorted(extra)[:12], len(extra))
m.load_state_dict({k: w[k] for k in w if k in sd}, strict=True)
p = P(**{k: v for k, v in json.load(open(d + "/processor_config.json"))["image_processor"].items() if k not in ("device", "image_processor_type")})
x = p(images=Image.open(png).convert("RGB"), return_tensors="pt")
print({k: tuple(v.shape) for k, v in x.items()}, x["image_grid_thw"].tolist())
with torch.no_grad():
    o = m(x["pixel_values"].float(), grid_thw=x["image_grid_thw"])
e = o.pooler_output.squeeze(0).float().numpy()
print(e.shape)
open(out, "wb").write(struct.pack("<ii", *e.shape) + e.astype("<f4").tobytes())
