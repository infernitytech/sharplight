#!/usr/bin/env python3
"""References for PP-OCRv5 / PP-OCRv6 text detection / recognition (#725, #859) from transformers' native pp_ocrv5_* / pp_ocrv6_* models.

    python tools/paddleocr-reference.py <det dir> <rec dir> <out dir>

Writes into <out dir>:
  sharplight-ocr-page.png        a synthetic page (640 x 448: multiples of 32, so the detector's resize is the identity)
  sharplight-line-320.png        a text line at 48 x 320 and
  sharplight-line-640.png        one at 48 x 640 (the recognizer's resize is the identity, no padding)
  <det name>.json                the detector's probability map (every 4th pixel of every 4th row) and post_process_object_detection's boxes
  <rec name>.json                per line: the argmax id and its probability per step, and the decoded text
  <det name>+<rec name>.json     the pipeline of the model card (detect, crop by quad, recognize as one batch): boxes, texts, scores

The PNGs are drawn with DejaVu Sans (a Linux font path); when they already exist in <out dir> they are read instead, so other hosts reuse
them (the Mac mini: ~/models/vision/ppocr-refs). Any recognizer pairs with any detector (PP-OCRv6 recognizers with the PP-OCRv5 mobile detector).

Needs transformers >= 5.24 with torchvision and opencv (68a2a82ba96a: ~/venvs/internvl); PP-OCRv6 needs transformers >= 5.25 (Mac mini: ~/venvs/diffusers).
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoImageProcessor, AutoModelForObjectDetection, AutoModelForTextRecognition

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def page() -> Image.Image:
    image = Image.new("RGB", (640, 448), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    lines = [
        ("Sharplight reads text", 34, (40, 30), (0, 0, 0)),
        ("Invoice No. 2026-0725", 26, (40, 110), (20, 20, 120)),
        ("Total: 1,234.56 EUR", 26, (40, 170), (0, 0, 0)),
        ("The quick brown fox jumps", 22, (40, 240), (60, 60, 60)),
        ("over the lazy dog.", 22, (330, 300), (0, 0, 0)),
    ]
    for text, size, origin, color in lines:
        draw.text(origin, text, font=ImageFont.truetype(FONT, size), fill=color)
    # A rotated line (about 8 degrees) in the lower left.
    tile = Image.new("RGBA", (300, 50), (255, 255, 255, 0))
    ImageDraw.Draw(tile).text((5, 5), "Rotated 42 line", font=ImageFont.truetype(FONT, 28), fill=(0, 0, 0, 255))
    tile = tile.rotate(8, expand=True, resample=Image.BICUBIC)
    image.paste(tile, (40, 340), tile)
    return image


def line(text: str, width: int) -> Image.Image:
    image = Image.new("RGB", (width, 48), (250, 250, 245))
    ImageDraw.Draw(image).text((6, 8), text, font=ImageFont.truetype(FONT, 28), fill=(10, 10, 10))
    return image


def crop(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """The model card's CropByQuadPoints (ocr_pipeline.py): the min-area rectangle, perspective-warped, rotated when tall."""
    import cv2

    rect = cv2.minAreaRect(quad.astype(np.int32))
    points = sorted(list(cv2.boxPoints(rect)), key=lambda x: x[0])
    a, d = (0, 1) if points[1][1] > points[0][1] else (1, 0)
    b, c = (2, 3) if points[3][1] > points[2][1] else (3, 2)
    box = np.array([points[a], points[b], points[c], points[d]], dtype=np.float32)
    width = int(max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[2] - box[3])))
    height = int(max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2])))
    target = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    warped = cv2.warpPerspective(img, cv2.getPerspectiveTransform(box, target), (width, height), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    return np.rot90(warped) if warped.shape[0] * 1.0 / warped.shape[1] >= 1.5 else warped


def main() -> None:
    det_dir, rec_dir, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(0)
    def existing(name, draw):
        path = os.path.join(out, name)
        if os.path.exists(path):
            return Image.open(path).convert("RGB")
        picture = draw()
        picture.save(path)
        return picture

    image = existing("sharplight-ocr-page.png", page)
    lines = {
        320: existing("sharplight-line-320.png", lambda: line("Hello 2026!", 320)),
        640: existing("sharplight-line-640.png", lambda: line("PaddleOCR in Sharplight, 98.6%", 640)),
    }

    det_name = os.path.basename(os.path.normpath(det_dir))
    rec_name = os.path.basename(os.path.normpath(rec_dir))
    det = AutoModelForObjectDetection.from_pretrained(det_dir).eval()
    det_processor = AutoImageProcessor.from_pretrained(det_dir, backend="torchvision", limit_side_len=64, limit_type="min")
    rec = AutoModelForTextRecognition.from_pretrained(rec_dir).eval()
    rec_processor = AutoImageProcessor.from_pretrained(rec_dir, backend="torchvision")

    with torch.no_grad():
        inputs = det_processor(images=image, return_tensors="pt")
        outputs = det(pixel_values=inputs["pixel_values"])
        probabilities = outputs.last_hidden_state[0, 0].numpy()
        results = det_processor.post_process_object_detection(outputs, target_sizes=inputs["target_sizes"])[0]
        boxes = results["boxes"].numpy().tolist()
        json.dump({
            "input": list(inputs["pixel_values"].shape),
            "stride": 4,
            "probabilities": probabilities[::4, ::4].round(6).tolist(),
            "boxes": boxes,
            "scores": [round(float(s), 6) for s in results["scores"]],
        }, open(os.path.join(out, f"{det_name}.json"), "w"))

        reference = {}
        for width, picture in lines.items():
            pixel_values = rec_processor(images=picture, return_tensors="pt")["pixel_values"]
            assert pixel_values.shape[-1] == width, pixel_values.shape
            probs = rec(pixel_values=pixel_values).last_hidden_state
            best, ids = probs[0].max(dim=-1)
            text = rec_processor.post_process_text_recognition(type("P", (), {"last_hidden_state": probs})())[0]
            reference[str(width)] = {"ids": ids.tolist(), "probabilities": [round(float(p), 6) for p in best], "text": text["text"], "score": text["score"]}
        json.dump(reference, open(os.path.join(out, f"{rec_name}.json"), "w"), ensure_ascii=False)

        crops = [crop(np.array(image), np.array(box)) for box in boxes]
        rec_inputs = rec_processor(images=crops, return_tensors="pt")
        texts = rec_processor.post_process_text_recognition(rec(pixel_values=rec_inputs["pixel_values"]))
        json.dump({
            "boxes": boxes,
            "texts": [t["text"] for t in texts],
            "scores": [round(float(t["score"]), 6) for t in texts],
        }, open(os.path.join(out, f"{det_name}+{rec_name}.json"), "w"), ensure_ascii=False, indent=1)
        for box, text in zip(boxes, texts):
            print(box, text)


if __name__ == "__main__":
    main()
