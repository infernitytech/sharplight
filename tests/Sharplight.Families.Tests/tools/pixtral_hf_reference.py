"""Image reference for real Pixtral-tower checkpoints in Hugging Face format (issue #206): LlavaForConditionalGeneration + pixtral
(mistral-community/pixtral-12b) and Mistral3ForConditionalGeneration (Ministral 3 / Mistral Small 3.x).

Usage: python pixtral_hf_reference.py <model_dir> <image.png> <out_prefix> [--new-tokens N] [--prompt TEXT]

Runs the processor's own preprocessing and prompt ("Describe this image." after the image, through the chat template) and the model with
float32 activations on the checkpoint's own (bf16) weights: every Linear multiplies by its weight upcast per call, the other parameters
(embeddings, norms, the patch convolution) are converted to float32. That is what the engine computes from a BF16 checkpoint, without holding
the whole model in float32 (pixtral-12b would need ~50 GB). Writes <out_prefix>.bin (the image rows the language model receives, [IMG_BREAK]
rows included, as int32 rows, int32 width and float32 values like mtmd_image_embeddings.c) and <out_prefix>.json (prompt text and ids, image
token count, the top-10 logits of the last prompt row and the greedy continuation with runner-ups and top-2 margins).
"""
import json
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from PIL import Image
from transformers import AutoConfig, AutoProcessor

model_dir, png, out = sys.argv[1], sys.argv[2], sys.argv[3]
new_tokens = int(sys.argv[sys.argv.index("--new-tokens") + 1]) if "--new-tokens" in sys.argv else 64
question = sys.argv[sys.argv.index("--prompt") + 1] if "--prompt" in sys.argv else "Describe this image."
torch.set_num_threads(int(__import__("os").environ.get("REF_THREADS", "16")))

config = AutoConfig.from_pretrained(model_dir)
model = getattr(transformers, config.architectures[0]).from_pretrained(model_dir, dtype=torch.bfloat16).eval()
with torch.no_grad():
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            continue
        for name, p in list(module.named_parameters(recurse=False)):
            p.data = p.data.float()


def linear(self, x):
    return F.linear(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))


torch.nn.Linear.forward = linear
processor = AutoProcessor.from_pretrained(model_dir)
image = Image.open(png).convert("RGB")
messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
inputs = processor(text=text, images=[image], return_tensors="pt")
input_ids = inputs["input_ids"]
pixel_values = inputs["pixel_values"].float()
image_sizes = inputs["image_sizes"]
tok = processor.tokenizer
img, brk, end = (tok.convert_tokens_to_ids(t) for t in ("[IMG]", "[IMG_BREAK]", "[IMG_END]"))

with torch.no_grad():
    kw = dict(pixel_values=pixel_values, image_sizes=image_sizes)
    if config.model_type == "llava":
        kw.update(vision_feature_layer=config.vision_feature_layer, vision_feature_select_strategy=config.vision_feature_select_strategy)
    features = model.model.get_image_features(**kw)
    features = features.pooler_output if hasattr(features, "pooler_output") else features
    features = torch.cat(list(features)) if isinstance(features, (list, tuple)) else features
    features = features.reshape(-1, config.text_config.hidden_size).float()
    # The rows in prompt order: [IMG] rows from the tower, [IMG_BREAK] rows the text embedding of that token (as the engine's tower emits them).
    ids = input_ids[0].tolist()
    embed = model.get_input_embeddings().weight
    rows, k = [], 0
    for t in ids:
        if t == img:
            rows.append(features[k]); k += 1
        elif t == brk:
            rows.append(embed[brk].float())
    assert k == features.shape[0], (k, features.shape)
    embeddings = torch.stack(rows).numpy().astype(np.float32)
    with open(out + ".bin", "wb") as f:
        f.write(struct.pack("<ii", *embeddings.shape))
        f.write(embeddings.tobytes())

    result = model(input_ids=input_ids, pixel_values=pixel_values, image_sizes=image_sizes, use_cache=True,
                   **({k_: v for k_, v in kw.items() if k_.startswith("vision_")}))
    logits, past = result.logits[0, -1], result.past_key_values
    top = torch.topk(logits, 10)
    greedy, runner_up, margins = [], [], []
    for step in range(new_tokens):
        t2 = torch.topk(logits, 2)
        nxt = int(t2.indices[0])
        greedy.append(nxt); runner_up.append(int(t2.indices[1])); margins.append(round(float(t2.values[0] - t2.values[1]), 5))
        print(step, nxt, repr(tok.decode([nxt])), margins[-1], flush=True)
        if nxt == tok.eos_token_id:
            break
        r = model(input_ids=torch.tensor([[nxt]]), past_key_values=past, use_cache=True)
        logits, past = r.logits[0, -1], r.past_key_values

json.dump(dict(prompt_text=text, prompt_ids=ids, image_tokens=len(rows), width=image.width, height=image.height,
               resized=[int(image_sizes[0][1]), int(image_sizes[0][0])], top_ids=top.indices.tolist(),
               top_logits=[round(float(v), 5) for v in top.values], greedy=greedy, greedy_runner_up=runner_up, greedy_margins=margins,
               greedy_text=tok.decode(greedy)), open(out + ".json", "w"), indent=1)
print("image rows", len(rows), "text", tok.decode(greedy))
