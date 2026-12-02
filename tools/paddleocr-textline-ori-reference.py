#!/usr/bin/env python3
"""References for PaddleOCR's text-line orientation classifiers (#806) from transformers' native pp_lcnet model.

    python tools/paddleocr-textline-ori-reference.py <cls dir>... <out dir>

<out dir> must hold the text lines tools/paddleocr-reference.py writes (sharplight-line-320.png, sharplight-line-640.png). Writes into it:
  sharplight-line-{320,640}-180.png   the lines turned upside down
  <cls name>.json                     per line image: the classifier's logits, softmax scores and label

Needs transformers >= 5.24 with torchvision (the Mac mini: ~/venvs/diffusers; 68a2a82ba96a: ~/venvs/internvl).
"""
import json
import os
import sys

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification


def main() -> None:
    *models, out = sys.argv[1:]
    images = {}
    for width in (320, 640):
        name = f"sharplight-line-{width}"
        image = Image.open(os.path.join(out, name + ".png")).convert("RGB")
        images[name] = image
        turned = image.rotate(180)
        turned.save(os.path.join(out, name + "-180.png"))
        images[name + "-180"] = turned

    for model_dir in models:
        model_name = os.path.basename(os.path.normpath(model_dir))
        model = AutoModelForImageClassification.from_pretrained(model_dir).eval()
        processor = AutoImageProcessor.from_pretrained(model_dir, backend="torchvision")
        reference = {}
        with torch.no_grad():
            for name, image in images.items():
                pixel_values = processor(images=image, return_tensors="pt")["pixel_values"]
                logits = model(pixel_values=pixel_values).last_hidden_state[0]
                scores = logits.softmax(-1)
                label = model.config.id2label[int(scores.argmax())]
                reference[name] = {
                    "input": list(pixel_values.shape),
                    "logits": [round(float(v), 6) for v in logits],
                    "scores": [round(float(v), 6) for v in scores],
                    "label": label,
                }
                print(model_name, name, label, reference[name]["scores"])
        json.dump(reference, open(os.path.join(out, f"{model_name}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
