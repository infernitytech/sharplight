"""Writes tiny-random-clef-vl: tiny-random-clef with a Qwen3.5 vision tower, plus reference scores of records with images.

Usage: python mk_tiny_clef_vl.py <models/hf directory> <model repo directory>

The model repo directory holds joint_schema_model.py of cloudflare/clef-flash; its JointSchemaHead, ClefModel and encode_record (with the
processor, i.e. _encode_media) give the reference. The checkpoint has Clef-Flash's release layout: config.json / model.safetensors of a
Qwen3_5ForConditionalGeneration (the 4-layer text trunk of mk_tiny_clef.py, hidden 64, and a 2-layer vision tower: width 16, patch 4,
merge 2, deepstack_visual_indexes [], out_hidden_size 64), processor_config.json (Qwen2VLImageProcessor with small min / max pixels and
mean / std that are not 0.5, so a wrong normalization shows), joint_head_config.json and joint_head.safetensors, and the tokenizer of
Qwen3.5-0.8B (<models/hf>/Qwen3.5-0.8B). reference_scores.json holds, per record, the record (state, questions, image file names), the text
segments (Sharplight's DecisionPrompts layout: the media segment is the image markers and a newline), the token ids of the text part (the
image pad tokens once per image, as before the processor expands them), the full input ids (expanded), the image grids, the option ids and
the scores of the options. The
images are image_<record>_<n>.png beside it.
"""
import json
import os
import shutil
import sys

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import (AutoProcessor, AutoTokenizer, Qwen2VLImageProcessor, Qwen3_5Config, Qwen3_5ForConditionalGeneration,
                          Qwen3VLProcessor, Qwen3VLVideoProcessor)

root, repo = os.path.expanduser(sys.argv[1]), sys.argv[2]
sys.path.insert(0, repo)
from joint_schema_model import (IMAGE_PLACEHOLDER, QUESTION_TYPES, SYSTEM_PROMPT, ClefModel, JointSchemaHead,  # noqa: E402
                                collate_records, encode_record, question_options, render)

out = os.path.join(root, "tiny-random-clef-vl")
HEAD = {"hidden_size": 64, "width": 32, "routing_layers": 2, "layers": 2, "heads": 4, "feedforward": 48}
MEAN, STD = [0.5, 0.4, 0.3], [0.5, 0.6, 0.7]
MIN_PIXELS, MAX_PIXELS = 16 * 16, 48 * 48

if os.path.isdir(out):
    shutil.rmtree(out)
os.makedirs(out)
tokenizer_dir = os.path.join(root, "Qwen3.5-0.8B")
for f in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]:
    if os.path.exists(os.path.join(tokenizer_dir, f)):
        shutil.copy(os.path.join(tokenizer_dir, f), out)
tokenizer = AutoTokenizer.from_pretrained(out)

image_processor = Qwen2VLImageProcessor(
    do_resize=True, do_rescale=True, do_normalize=True, do_convert_rgb=True, image_mean=MEAN, image_std=STD, patch_size=4,
    temporal_patch_size=2, merge_size=2, resample=3, size={"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS})
video_processor = Qwen3VLVideoProcessor(
    image_mean=MEAN, image_std=STD, patch_size=4, temporal_patch_size=2, merge_size=2,
    size={"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS})
processor = Qwen3VLProcessor(image_processor=image_processor, tokenizer=tokenizer, video_processor=video_processor)
processor.save_pretrained(out)
processor = AutoProcessor.from_pretrained(out)

torch.manual_seed(0)
config = Qwen3_5Config(
    text_config=dict(
        vocab_size=248320, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"], full_attention_interval=4,
        linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4, linear_value_head_dim=16,
        max_position_embeddings=4096, rms_norm_eps=1e-6, tie_word_embeddings=False, attn_output_gate=True, eos_token_id=248044,
        rope_parameters={"mrope_interleaved": True, "mrope_section": [2, 1, 1], "rope_type": "default", "rope_theta": 10000000,
                         "partial_rotary_factor": 0.25}),
    vision_config=dict(depth=2, hidden_size=16, hidden_act="gelu_pytorch_tanh", intermediate_size=32, num_heads=2, in_channels=3,
                       patch_size=4, spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=64, num_position_embeddings=16,
                       deepstack_visual_indexes=[]),
    image_token_id=248056, video_token_id=248057, vision_start_token_id=248053, vision_end_token_id=248054, tie_word_embeddings=False)
config.dtype = torch.float32
backbone = Qwen3_5ForConditionalGeneration(config).float().eval()
head = JointSchemaHead(**HEAD).eval()
with torch.no_grad():
    for n, p in backbone.named_parameters():
        if "visual" in n:
            # LayerNorms around 1, the rest small; larger patch / merger weights so the image rows matter.
            p.copy_(1.0 + 0.1 * torch.randn_like(p) if "norm" in n and n.endswith("weight") else torch.randn_like(p) * 0.25)
        elif "norm" in n:
            p.copy_(0.1 * torch.randn_like(p))              # Qwen3.5 RMS norms scale by 1 + w
        elif n.endswith("A_log"):
            p.copy_(torch.log(torch.rand_like(p) * 4 + 1))
        else:
            p.copy_(torch.randn_like(p) * 0.08)
    for n, p in head.named_parameters():
        if p.dim() == 0:
            continue
        p.copy_(1.0 + 0.2 * torch.randn_like(p) if "norm" in n and n.endswith("weight") else torch.randn_like(p) * 0.15)
    head.prior_logit_scale.fill_(0.4)
    head.joint_logit_scale.fill_(1.2)
    head.residual_gate.fill_(-0.3)
backbone.save_pretrained(out, safe_serialization=True)
save_file({k: v.contiguous() for k, v in head.state_dict().items()}, os.path.join(out, "joint_head.safetensors"))
json.dump(HEAD, open(os.path.join(out, "joint_head_config.json"), "w"), indent=2)
model = ClefModel(backbone, head).eval()


def image(name, w, h, seed):
    """A smooth random RGB image (gradients plus noise), saved as PNG beside the reference."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    base = np.stack([x * 255 / max(w - 1, 1), y * 255 / max(h - 1, 1), (x + y) * 127 / max(w + h - 2, 1)], axis=-1)
    rgb = np.clip(base + rng.normal(0, 40, (h, w, 3)), 0, 255).astype(np.uint8)
    Image.fromarray(rgb, "RGB").save(os.path.join(out, name))
    return name


# Sizes on the 8-pixel grid (patch 4 · merge 2) inside the pixel bounds, so the processor does not resize: the reference checks the tower and
# the layout, not a resampling filter.
records = [
    {"id": "a", "state": {"ticket": "The app crashes when I open the camera.", "plan": "pro"},
     "images": [image("image_a_0.png", 40, 24, 1)],
     "questions": {"team": {"type": "choice", "instructions": "Which team should handle the ticket?",
                            "criteria": {"mobile": "Mobile apps", "billing": "Payments and invoices", "infra": "Servers and networking"}},
                   "urgent": {"type": "noul", "instructions": "Does the ticket need an answer today?"}}},
    {"id": "b", "state": "The photos show the delivered parcel.",
     "images": [image("image_b_0.png", 32, 32, 2), image("image_b_1.png", 24, 48, 3)],
     "questions": {"damage": {"type": "score", "instructions": "How damaged is the parcel?",
                              "criteria": ["none", "light", "heavy"]}}},
]


def segments(record):
    """Sharplight's Clef segments (DecisionPrompts.RenderClef): encode_record's pieces with the media markers as one segment."""
    seg = [{"text": f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:\n", "role": "text"},
           {"text": IMAGE_PLACEHOLDER * len(record["images"]) + "\n", "role": "media"},
           {"text": render(record["state"]), "role": "text"}, {"text": "\n\nSCHEMA FIELDS:\n", "role": "text"}]
    for index, (qid, q) in enumerate(record["questions"].items()):
        seg.append({"text": f"\nFIELD {index + 1}\nID: {qid}\nTYPE: {q['type']}\nINSTRUCTION: ", "role": "text"})
        seg.append({"text": render(q.get("instructions") or str(qid)), "role": "question", "kind": QUESTION_TYPES[q["type"]]})
        seg.append({"text": "\nALLOWED OPTIONS:\n", "role": "text"})
        for oi, (oid, description) in enumerate(question_options(q)):
            semantics = {"option_id": oid}
            if description is not None:
                semantics["description"] = description
            seg += [{"text": f"OPTION {oi + 1}: ", "role": "text"}, {"text": render(semantics), "role": "option"}, {"text": "\n", "role": "text"}]
        seg.append({"text": "END FIELD\n", "role": "text"})
    seg.append({"text": "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:", "role": "text"})
    return seg


prompts = []
for record in records:
    pil = [Image.open(os.path.join(out, name)).convert("RGB") for name in record["images"]]
    encoded = encode_record(tokenizer, {**record, "images": pil}, processor=processor)
    with torch.no_grad():
        logits = model(collate_records([encoded], 0, torch.device("cpu")))[0]
    seg = segments(record)
    ids = []
    for s in seg:
        ids += tokenizer(s["text"], add_special_tokens=False).input_ids
    # The text part: the expanded input ids with every image's run of pad tokens collapsed to one.
    full = list(encoded.input_ids)
    collapsed = [t for i, t in enumerate(full) if t != config.image_token_id or full[i - 1] != config.image_token_id]
    assert ids == collapsed, (ids, collapsed)
    grid = encoded.media["image_grid_thw"].tolist()
    scores = [float(v) for q in logits for v in q]
    prompts.append({"record": record, "segments": seg, "token_ids": ids, "input_ids": full, "image_grid_thw": grid, "scores": scores,
                    "options_per_question": [len(q.option_spans) for q in encoded.questions],
                    "option_ids": [list(q.option_ids) for q in encoded.questions]})
    print(record["id"], len(ids), "text tokens,", len(full), "input ids, grids", grid, "scores:", ",".join("%.5f" % s for s in scores))
json.dump({"prompts": prompts}, open(os.path.join(out, "reference_scores.json"), "w"), indent=1)
print("wrote", out)
