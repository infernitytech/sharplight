"""Greedy reference of a real perceiver-resampler MiniCPM-V safetensors release (openbmb's remote code, float32 on CPU; #172).

Usage: python minicpmv_resampler_hf_reference.py <model_dir> <png> <out.json> [--new-tokens N]

Runs the release's own code (trust_remote_code), so run it sandboxed (env -i ... HF_HUB_OFFLINE=1) in a venv with the release's transformers
(4.51 with torch 2.6 CPU and torchvision works for 2.5 / 2.6 / 4.0 / 4.5). The prompt is the chat template with the remote chat()'s image
placeholder "(<image>./</image>)\nDescribe this image." expanded by the release's processor (MiniCPMVImageProcessor, PIL path, max_slice_nums 9),
which is what MiniCpmVResamplerTests renders with the image token. Greedy is argmax of plain forward passes (chat() would use beam search and a
repetition penalty). Writes the processor's input ids, the greedy ids, their text and each step's top-2 margin.
"""
import json
import sys

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor, AutoTokenizer

model_dir, png, out = sys.argv[1], sys.argv[2], sys.argv[3]
new_tokens = int(sys.argv[sys.argv.index("--new-tokens") + 1]) if "--new-tokens" in sys.argv else 48
model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, torch_dtype=torch.float32).eval()
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
image = Image.open(png).convert("RGB")
text = tokenizer.apply_chat_template([{"role": "user", "content": "(<image>./</image>)\nDescribe this image."}], tokenize=False, add_generation_prompt=True)
inputs = processor([text], [[image]], max_slice_nums=9, return_tensors="pt")

with torch.no_grad():
    ids = inputs["input_ids"][0].tolist()
    data = {"pixel_values": inputs["pixel_values"], "tgt_sizes": inputs["tgt_sizes"], "image_bound": inputs["image_bound"]}
    generated, margins = [], []
    for step in range(new_tokens):
        data["input_ids"] = torch.tensor([ids])
        embeds, _ = model.get_vllm_embedding(data)
        logits = model.llm(inputs_embeds=embeds).logits[0, -1]
        top = torch.topk(logits, 2)
        margins.append(round(float(top.values[0] - top.values[1]), 4))
        next_id = int(top.indices[0])
        generated.append(next_id)
        ids.append(next_id)
        print(step, next_id, repr(tokenizer.decode([next_id])), margins[-1], flush=True)

result = {
    "input_ids": inputs["input_ids"][0].tolist(), "greedy": generated, "greedy_margins": margins,
    "text": tokenizer.decode(generated, skip_special_tokens=True),
}
with open(out, "w") as f:
    json.dump(result, f)
print(json.dumps(result["text"]))
