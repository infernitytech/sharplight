"""LFM3-VL reference on one image from the release's own transformers code (fp32, trust_remote_code: modeling_lfm3_vl.py and the
Lfm3VlImageProcessor, torchvision bicubic smart resize; needs torchvision): the tower + projector embeddings and the greedy continuation of the chat prompt
(the model's template with its defaults: the image, then the text, thinking on). Plain greedy (argmax of full forward passes, not
generation_config.json's repetition_penalty 1.1 and sampling). "steps" holds the top-10 logits of the prompt's last row and of every greedy step (one forward pass).

Usage: python lfm3vl_reference.py <model_dir> <image.png> <out.json> [--text "Describe this image."] [--new-tokens 64]

Writes the image grid, the embeddings [tokens, text hidden] (rounded to 6 digits), the prompt ids, the greedy ids / text and the steps' top logits
(Lfm3VlVisionTests). transformers' own lfm3 / lfm3_vl classes (5.24.1) are not used: past the sliding window (256 rows) their logits drift
from the release code by ~0.1, which llama.cpp and Sharplight follow exactly (a text-only prompt of 374 tokens agrees to 1e-3 with both).
"""
import json
import sys

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

args = [a for a in sys.argv[1:] if not a.startswith("--")]
model_dir, png, out = args[0], args[1], args[2]
prompt = sys.argv[sys.argv.index("--text") + 1] if "--text" in sys.argv else "Describe this image."
new_tokens = int(sys.argv[sys.argv.index("--new-tokens") + 1]) if "--new-tokens" in sys.argv else 64

processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.float32, trust_remote_code=True).eval()
image = Image.open(png).convert("RGB")
messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
inputs = processor(images=[image], text=[text], return_tensors="pt")
with torch.no_grad():
    embeddings = torch.cat(model.model.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"]).pooler_output)
    # Plain greedy by full forward passes: the release code's cached decode does not run under transformers 5.24 (its cache API changed).
    n = inputs["input_ids"].shape[1]
    ids = inputs["input_ids"]
    for _ in range(new_tokens):
        last = model(input_ids=ids, pixel_values=inputs["pixel_values"], image_grid_thw=inputs["image_grid_thw"]).logits[0, -1]
        ids = torch.cat([ids, last.argmax().view(1, 1)], 1)
    generated = ids[0, n:].tolist()
    logits = model(input_ids=ids, pixel_values=inputs["pixel_values"], image_grid_thw=inputs["image_grid_thw"]).logits[0, n - 1:]
    steps = [{"ids": t.indices.tolist(), "logits": [round(v, 4) for v in t.values.tolist()]} for t in (torch.topk(row, 10) for row in logits)]
    # The text model alone: the last row of a text-only chat prompt.
    plain = processor.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": prompt}]}], add_generation_prompt=True, tokenize=False)
    plain_ids = processor(text=[plain], return_tensors="pt")["input_ids"]
    top = torch.topk(model(input_ids=plain_ids).logits[0, -1], 10)
    text_only = {"prompt_ids": plain_ids[0].tolist(), "ids": top.indices.tolist(), "logits": [round(v, 4) for v in top.values.tolist()]}
    # A text-only prompt longer than the sliding window (256).
    long_text = "The history of the printing press is long. " * 40 + prompt
    plain = processor.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": long_text}]}], add_generation_prompt=True, tokenize=False)
    plain_ids = processor(text=[plain], return_tensors="pt")["input_ids"]
    top = torch.topk(model(input_ids=plain_ids).logits[0, -1], 10)
    text_long = {"prompt_ids": plain_ids[0].tolist(), "ids": top.indices.tolist(), "logits": [round(v, 4) for v in top.values.tolist()]}

result = {
    "grid": inputs["image_grid_thw"].tolist(), "prompt_ids": inputs["input_ids"][0].tolist(),
    "embeddings": [round(v, 6) for v in embeddings.reshape(-1).tolist()], "greedy": generated, "text": processor.tokenizer.decode(generated), "steps": steps, "text_only": text_only, "text_long": text_long,
}
with open(out, "w") as f:
    json.dump(result, f)
print(repr(text))
print(result["text"])
