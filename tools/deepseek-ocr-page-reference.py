#!/usr/bin/env python3
"""Reference for DeepSeek-OCR on a whole page (#2137): the remote code of deepseek-ai/DeepSeek-OCR on the CPU in float32, greedy.

Runs infer()'s preprocessing (base_size 1024, image_size 640, crop_mode: dynamic tiles of 640 pixels plus the padded 1024-pixel global view)
and prompt layout (the "plain" conversation format: <bos> + the stripped user content, no roles) without infer()'s .cuda() calls, then
model.generate greedy (without infer()'s no_repeat_ngram_size). Writes the prompt length and the answer of each prompt as JSON, which
tests/Sharplight.Vision.Tests/DeepseekOcrPageTests.cs compares with the engine's chat layer.

Environment: Python 3.12, torch + torchvision (CPU), transformers==4.46.3, tokenizers==0.20.3, einops, addict, easydict, pillow.
  python3 -I tools/deepseek-ocr-page-reference.py ~/models/hf/DeepSeek-OCR \\
      tests/Sharplight.Vision.Tests/Fixtures/deepseek-ocr-page.png tests/Sharplight.Vision.Tests/Fixtures/deepseek-ocr-page.reference.json
"""
import json
import sys

import torch
from PIL import ImageOps
from transformers import AutoModel, AutoTokenizer

PROMPTS = {"image_first": "<image>\nFree OCR.", "text_first": "Free OCR.<image>"}
EOS = "<｜end▁of▁sentence｜>"


def main(model_dir, image_file, out_path, max_new_tokens=400):
    torch.Tensor.cuda = lambda self, *a, **k: self  # the remote code moves masks to the GPU unconditionally
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, use_safetensors=True, torch_dtype=torch.float32,
                                      _attn_implementation="eager").eval()
    mod = sys.modules[type(model).__module__]
    transform = mod.BasicImageTransform(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), normalize=True)
    base_size, image_size, image_token_id = 1024, 640, 128815
    result = {"source": "deepseek-ai/DeepSeek-OCR remote code (transformers 4.46.3, CPU, float32, greedy); tools/deepseek-ocr-page-reference.py"}
    for key, prompt in PROMPTS.items():
        conversation = [{"role": "<|User|>", "content": prompt, "images": [image_file]}, {"role": "<|Assistant|>", "content": ""}]
        text = mod.format_messages(conversations=conversation, sft_format="plain", system_prompt="")
        images = mod.load_pil_images(conversation)
        splits = text.split("<image>")
        ids, mask, views, crops, spatial = [], [], [], [], []
        for part, image in zip(splits, images):
            t = mod.text_encode(tok, part, bos=False, eos=False)
            ids += t
            mask += [False] * len(t)
            raw, ratio = ([], [1, 1]) if image.size[0] <= 640 and image.size[1] <= 640 else mod.dynamic_preprocess(image)
            views.append(transform(ImageOps.pad(image, (base_size, base_size), color=(127, 127, 127))))
            w, h = ratio
            spatial.append([w, h])
            if w > 1 or h > 1:
                crops += [transform(r) for r in raw]
            nq, nb = image_size // 16 // 4, base_size // 16 // 4
            rows = ([image_token_id] * nb + [image_token_id]) * nb + [image_token_id]
            if w > 1 or h > 1:
                rows += ([image_token_id] * (nq * w) + [image_token_id]) * (nq * h)
            ids += rows
            mask += [True] * len(rows)
        t = mod.text_encode(tok, splits[-1], bos=False, eos=False)
        ids = [0] + ids + t
        mask = [False] + mask + [False] * len(t)
        crop_tensor = torch.stack(crops) if crops else torch.zeros((1, 3, base_size, base_size))
        with torch.no_grad():
            out = model.generate(torch.LongTensor(ids).unsqueeze(0), images=[(crop_tensor, torch.stack(views))],
                                 images_seq_mask=torch.tensor(mask).unsqueeze(0), images_spatial_crop=torch.tensor(spatial), do_sample=False,
                                 eos_token_id=tok.eos_token_id, max_new_tokens=max_new_tokens, use_cache=True)
        answer = tok.decode(out[0, len(ids):].tolist())
        result[key] = {"prompt": prompt, "prompt_tokens": len(ids), "text": answer.removesuffix(EOS)}
        print(key, len(ids), repr(answer[:200]))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4], *(int(a) for a in sys.argv[4:5]))
