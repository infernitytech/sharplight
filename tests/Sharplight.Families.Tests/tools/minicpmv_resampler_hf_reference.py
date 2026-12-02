"""Greedy reference of a real perceiver-resampler MiniCPM-V safetensors release (openbmb's remote code, float32 on CPU; #172).

Usage: python minicpmv_resampler_hf_reference.py <model_dir> <png> <out.json> [--new-tokens N] [--cache]

Runs the release's own code (trust_remote_code), so run it sandboxed (env -i ... HF_HUB_OFFLINE=1) in a venv with the release's transformers
(4.51 with torch 2.6 CPU and torchvision works for 2.5 / 2.6 / 4.0 / 4.5). The prompt is the chat template with the remote chat()'s image
placeholder "(<image>./</image>)\nDescribe this image." expanded by the release's processor (MiniCPMVImageProcessor, PIL path, max_slice_nums 9),
which is what MiniCpmVResamplerTests renders with the image token. Greedy is argmax of plain forward passes (chat() would use beam search and a
repetition penalty). Writes the processor's input ids, the greedy ids, their text and each step's top-2 margin. MiniCPM-o 2.6 (`minicpmo`, #773)
loads without its audio and TTS modules (init_audio / init_tts false), which a text + image prompt never runs.
"""
import inspect
import json
import os
import sys

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor, AutoTokenizer

model_dir, png, out = sys.argv[1], sys.argv[2], sys.argv[3]
new_tokens = int(sys.argv[sys.argv.index("--new-tokens") + 1]) if "--new-tokens" in sys.argv else 48
with open(os.path.join(model_dir, "config.json")) as f:
    omni = json.load(f).get("model_type") == "minicpmo"
extra = {"init_vision": True, "init_audio": False, "init_tts": False} if omni else {}
model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, torch_dtype=torch.float32, **extra).eval()
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
image = Image.open(png).convert("RGB")
text = tokenizer.apply_chat_template([{"role": "user", "content": "(<image>./</image>)\nDescribe this image."}], tokenize=False, add_generation_prompt=True)
if "max_slice_nums" in inspect.signature(processor.__call__).parameters:
    inputs = processor([text], [[image]], max_slice_nums=9, return_tensors="pt")
else:
    # MiniCPM-Llama3-V 2.5's processor: one text, a flat image list, max_slice_nums from preprocessor_config.json (9), as its chat() calls it.
    inputs = processor(text, [image], return_tensors="pt")

# --cache: decode on the text model's KV cache after one pass over the prompt (the plain default recomputes the whole sequence every step:
# ~2 min per step for an 8B model on the 896x448 prompt). Same ids on MiniCPM-V-4_5 448x448 as without it, margins within 2e-4 (#773).
cache = "--cache" in sys.argv
with torch.no_grad():
    ids = inputs["input_ids"][0].tolist()
    data = {"pixel_values": inputs["pixel_values"], "tgt_sizes": inputs["tgt_sizes"], "image_bound": inputs["image_bound"]}
    generated, margins = [], []
    past = None
    for step in range(new_tokens):
        if past is None or not cache:
            data["input_ids"] = torch.tensor([ids])
            embeds, _ = model.get_vllm_embedding(data)
            step_out = model.llm(inputs_embeds=embeds, use_cache=cache)
        else:
            # The releases' text configs have no scale_emb, so a generated token enters as its plain embedding (as in the remote generate()).
            step_out = model.llm(inputs_embeds=model.llm.get_input_embeddings()(torch.tensor([[ids[-1]]])), past_key_values=past, use_cache=True)
        past = step_out.past_key_values if cache else None
        logits = step_out.logits[0, -1]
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
