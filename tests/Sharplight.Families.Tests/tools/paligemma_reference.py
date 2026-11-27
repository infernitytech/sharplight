"""Greedy reference of a real PaliGemma checkpoint on one image with transformers (fp32, CPU), as PaliGemmaProcessor prepares it.

Usage: python paligemma_reference.py <model_dir> <image.png> <prompt> <out.json> [--new-tokens N]

The image is resized with Pillow (bicubic, SiglipImageProcessor's resample 3) to preprocessor_config.json's size, rescaled by 1/255 and
normalized with its mean / std (done here directly: transformers 5's image processor needs torchvision). The prompt is the processor's:
the image tokens, <bos>, the prompt and "\\n", with token_type_ids 0 (one bidirectional prefix); the answer is decoded greedily.
Writes the greedy ids and text, the top-10 logits of the last prompt row and the pixel values' sum (a preprocessing check).
"""
import json
import sys

import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer, PaliGemmaForConditionalGeneration

model_dir, image_path, prompt, out = sys.argv[1:5]
new_tokens = int(sys.argv[sys.argv.index("--new-tokens") + 1]) if "--new-tokens" in sys.argv else 32
pre = json.load(open(f"{model_dir}/preprocessor_config.json"))
side = pre["size"]["height"]
image = Image.open(image_path).convert("RGB").resize((side, side), resample=pre.get("resample", 3))
pixels = np.asarray(image, dtype=np.float32) * pre.get("rescale_factor", 1 / 255)
pixels = (pixels - np.array(pre["image_mean"], dtype=np.float32)) / np.array(pre["image_std"], dtype=np.float32)
pixel_values = torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1)))[None]

tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = PaliGemmaForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32).eval()
image_tokens = pre.get("image_seq_length", (side // model.config.vision_config.patch_size) ** 2)
text_ids = tokenizer("<bos>" + prompt + "\n", add_special_tokens=False).input_ids
input_ids = torch.tensor([[model.config.image_token_index] * image_tokens + text_ids])
kwargs = dict(pixel_values=pixel_values, token_type_ids=torch.zeros_like(input_ids))
with torch.no_grad():
    logits = model(input_ids=input_ids, **kwargs).logits[0, -1]
    top = torch.topk(logits, 10)
    generated = model.generate(input_ids=input_ids, **kwargs, max_new_tokens=new_tokens, do_sample=False)[0, input_ids.shape[1]:].tolist()

result = {
    "prompt": prompt, "image_tokens": image_tokens, "pixel_sum": float(pixel_values.double().sum()),
    "top_ids": top.indices.tolist(), "top_logits": [round(v, 4) for v in top.values.tolist()],
    "greedy": generated, "text": tokenizer.decode(generated, skip_special_tokens=True),
}
with open(out, "w") as f:
    json.dump(result, f)
print(json.dumps({k: v for k, v in result.items() if k != "greedy"}))
