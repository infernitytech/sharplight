#!/usr/bin/env python3
"""Reference outputs of GOT-OCR 2.0 (transformers `got_ocr2`, CPU, float32, greedy) for the Sharplight tests.

Renders a synthetic document page at the processor's size (1024 x 1024, so no resize is involved) into `sharplight-sample.png` in the model
directory (or reads IMAGE), runs GotOcr2Processor's plain OCR prompt and its `format=True` prompt, and writes `sharplight-reference.json`
(prompt ids, pixel sample, the image features' sample, first-step top logits, generated ids and text per task) plus the projected image
features as raw little-endian float32 [256, 1024] (`sharplight-image-features.f32`).

Usage: got-ocr2-reference.py MODEL_DIR [IMAGE]
"""
import json
import os
import sys

import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor, GotOcr2ForConditionalGeneration

TITLE = "Quarterly Report 2026"
LINES = [
    "Sharplight reads printed text from document images.",
    "Invoice 2026-1118, total 1,234.50 EUR.",
    "The engine runs on CPU, CUDA, Vulkan and Metal.",
    "Contact: support desk, room 42.",
]
FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/dejavu-serif-fonts/DejaVuSerif.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
]
MAX_NEW_TOKENS = 160


def font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONTS:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    raise SystemExit("no TrueType font found; edit FONTS")


def render(path: str) -> None:
    image = Image.new("RGB", (1024, 1024), "white")
    draw = ImageDraw.Draw(image)
    draw.text((60, 70), TITLE, fill="black", font=font(56))
    body = font(34)
    for i, line in enumerate(LINES):
        draw.text((60, 200 + 70 * i), line, fill="black", font=body)
    image.save(path)


def main() -> None:
    model_dir = sys.argv[1]
    sample = os.path.join(model_dir, "sharplight-sample.png")
    if len(sys.argv) > 2:
        Image.open(sys.argv[2]).convert("RGB").save(sample)
    else:
        render(sample)
    image = Image.open(sample).convert("RGB")
    processor = AutoProcessor.from_pretrained(model_dir)
    model = GotOcr2ForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32).eval()
    tok = processor.tokenizer
    stop = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    result = {"tasks": {}}
    for name, fmt in [("text", False), ("format", True)]:
        inputs = processor(image, return_tensors="pt", format=fmt)
        with torch.no_grad():
            if name == "text":
                features = model.get_image_features(pixel_values=inputs["pixel_values"])
                features = features.pooler_output if hasattr(features, "pooler_output") else features
                features = features.reshape(-1, features.shape[-1]).float()
                features.numpy().astype("<f4").tofile(os.path.join(model_dir, "sharplight-image-features.f32"))
                first = model(**inputs).logits[0, -1]
                top = torch.topk(first, 10)
                result.update({
                    "prompt_ids": inputs["input_ids"][0].tolist(),
                    "pixel_sample": inputs["pixel_values"].flatten()[:16].tolist(),
                    "feature_shape": list(features.shape),
                    "feature_sample": features.flatten()[:16].tolist(),
                    "top_ids": top.indices.tolist(),
                    "top_logits": top.values.tolist(),
                })
            out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, eos_token_id=stop)
        new = out[0, inputs["input_ids"].shape[1]:].tolist()
        text = processor.decode(new, skip_special_tokens=True)
        result["tasks"][name] = {"prompt": processor.decode(inputs["input_ids"][0]), "token_ids": new, "text": text}
        print(name, repr(text), len(new))
    with open(os.path.join(model_dir, "sharplight-reference.json"), "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
