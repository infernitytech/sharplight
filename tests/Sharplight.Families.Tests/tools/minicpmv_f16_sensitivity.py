"""How far MiniCPM-V 4.6 / 4.7's vision tower moves in transformers (float32, CPU) when the inputs of its Linear layers are rounded to f16.

Usage: python minicpmv_f16_sensitivity.py <MiniCPM-V-4.6 or 4.7 dir> <image.png> [<image.png> ...]

The engine's tensor-core GEMMs take 16-bit weights with f16 copies of the activations (as llama.cpp's GPU backends do), so on a GPU each
Linear input of the tower is rounded to f16. This applies the same rounding in transformers (a forward pre-hook on every nn.Linear of the
vision tower and the merger; the weights are the release's bf16 values, which f16 holds) and prints the relative rms of the image embeddings
against the unrounded float32 run, for all Linear layers and for the attention projections only, and with bf16 inputs (the release's own dtype) for scale (#260).
"""
import sys

import torch
import transformers
from PIL import Image
from transformers import AutoConfig, AutoImageProcessor, AutoProcessor

model_dir = sys.argv[1]
model = getattr(transformers, AutoConfig.from_pretrained(model_dir).architectures[0]).from_pretrained(model_dir, dtype=torch.float32).eval()
processor = AutoProcessor.from_pretrained(model_dir)
processor.image_processor = AutoImageProcessor.from_pretrained(model_dir, backend="pil")
text = "<|im_start|>user\n<|image_pad|>Describe this image.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
linears = [(name, m) for part in (model.model.vision_tower, model.model.merger) for name, m in part.named_modules() if isinstance(m, torch.nn.Linear)]


def embeddings(inputs, select, dtype=torch.float16):
    hooks = [m.register_forward_pre_hook(lambda _m, args: (args[0].to(dtype).float(),) + args[1:]) for name, m in linears if select(name)]
    try:
        with torch.no_grad():
            return torch.cat(list(model.model.get_image_features(inputs["pixel_values"][:1], inputs["target_sizes"]).pooler_output))
    finally:
        for h in hooks:
            h.remove()


def rel_rms(a, b):
    return float(torch.sqrt(((a - b) ** 2).sum() / (b ** 2).sum()))


for image_path in sys.argv[2:]:
    inputs = processor(text=[text], images=[Image.open(image_path).convert("RGB")], return_tensors="pt")
    ref = embeddings(inputs, lambda name: False)
    every = embeddings(inputs, lambda name: True)
    attn = embeddings(inputs, lambda name: "self_attn" in name)
    bf16 = embeddings(inputs, lambda name: True, torch.bfloat16)
    print(f"{image_path}: {ref.shape[0]} tokens; f16 inputs of every Linear: relative rms {rel_rms(every, ref):.2e}, max |diff| "
          f"{float((every - ref).abs().max()):.2e}; attention projections only: {rel_rms(attn, ref):.2e}; "
          f"bf16 inputs of every Linear: {rel_rms(bf16, ref):.2e}")
