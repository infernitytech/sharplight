#!/usr/bin/env python3
"""Qwen2.5-Omni thinker references for Sharplight's chat audio input (#869).

  qwen25_omni_reference.py make-tiny <release dir> <out dir>
      Writes a tiny random Qwen2.5-Omni checkpoint in the release layout (thinker.* tensor names, config.json with thinker_config) with the release's
      tokenizer, chat template and preprocessor config (copied from <release dir>, e.g. Qwen/Qwen2.5-Omni-3B).

  qwen25_omni_reference.py ref <model dir> <out dir> <case> --wav W [--image P] --question Q [--new N] [--bf16]
      Runs transformers' Qwen2_5OmniThinkerForConditionalGeneration (CPU, float32 activations) on one user turn: the question text, then the image
      (optional), then the recording, as the processor's chat template renders them; writes <out>/<case>.json (question, prompt ids, M-RoPE positions
      from get_rope_index, audio rows, greedy ids and text, per step the top-5 ids / log-probabilities and the top-2 logit margin) and
      <out>/<case>.audio.f32 (the audio tower's rows, row-major f32). --bf16 keeps the language model's weights in bf16 and computes every module in
      float32 (weights upcast per call), which equals a float32 run on the bf16 checkpoint at about half the memory; the audio tower runs in float32 and
      the vision tower is dropped when no image is given.

Tested with transformers 5.25 + torch 2.15 CPU (Mac mini: ~/venvs/diffusers).
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import torch
from safetensors.torch import save_file

from transformers import Qwen2_5OmniProcessor
from transformers.models.qwen2_5_omni import configuration_qwen2_5_omni as cfgmod
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
    Qwen2_5OmniForConditionalGeneration,
    Qwen2_5OmniThinkerForConditionalGeneration,
)

COPY = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json",
        "chat_template.json", "preprocessor_config.json", "generation_config.json", "spk_dict.pt"]


def release_name(name):
    """transformers 5 module names → the release's tensor names."""
    for new, old in (("model.audio_tower.", "thinker.audio_tower."), ("model.visual.", "thinker.visual."),
                     ("model.language_model.", "thinker.model."), ("lm_head.", "thinker.lm_head.")):
        if name.startswith(new):
            return old + name[len(new):]
    raise ValueError(name)


def make_tiny(release, out):
    torch.manual_seed(int(os.environ.get("TINY_SEED", "869")))
    std = float(os.environ.get("TINY_WEIGHT_STD", "0.08"))
    os.makedirs(out, exist_ok=True)
    full = json.load(open(os.path.join(release, "config.json")))
    th = full["thinker_config"]
    text = dict(th["text_config"])
    text.update(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                rope_scaling={"mrope_section": [2, 3, 3], "rope_type": "default", "type": "default"})
    audio = dict(th["audio_config"])
    audio.update(d_model=32, encoder_attention_heads=2, encoder_ffn_dim=64, encoder_layers=2, num_hidden_layers=2, output_dim=64)
    vision = dict(th["vision_config"])
    vision.update(depth=2, embed_dim=32, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, fullatt_block_indexes=[1])
    th = dict(th)
    th.update(text_config=text, audio_config=audio, vision_config=vision)
    config = cfgmod.Qwen2_5OmniThinkerConfig(**th)
    model = Qwen2_5OmniThinkerForConditionalGeneration(config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight") or name.endswith("ln_q.weight") or name.endswith("ln_post.weight") or "layer_norm.weight" in name:
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(std * torch.randn_like(p))
    tensors = {release_name(k): v.contiguous() for k, v in model.state_dict().items()}
    save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    full["thinker_config"] = th
    full["enable_audio_output"] = False
    full["enable_talker"] = False
    json.dump(full, open(os.path.join(out, "config.json"), "w"), indent=2)
    for f in COPY:
        if os.path.exists(os.path.join(release, f)):
            shutil.copy(os.path.join(release, f), os.path.join(out, f))
    print("wrote", out, sum(v.numel() for v in tensors.values()), "parameters")


def upcast_per_call(module):
    """Leaf modules with bf16 parameters compute in float32: parameters upcast before the call, back to bf16 after (exact round trip)."""
    def pre(m, args):
        for p in m.parameters(recurse=False):
            p.data = p.data.float()
    def post(m, args, output):
        for p in m.parameters(recurse=False):
            p.data = p.data.to(torch.bfloat16)
        return output.float() if isinstance(output, torch.Tensor) and output.is_floating_point() else output
    for m in module.modules():
        if any(True for _ in m.parameters(recurse=False)):
            m.register_forward_pre_hook(pre)
            m.register_forward_hook(post)


def load_thinker(path, bf16, keep_vision):
    if bf16:
        full = Qwen2_5OmniForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16, enable_audio_output=False)
        thinker = full.thinker
        del full
        thinker.model.audio_tower.float()
        if not keep_vision:
            thinker.model.visual = None
        else:
            thinker.model.visual.float()
        upcast_per_call(thinker.model.language_model)
        upcast_per_call(thinker.lm_head)
    else:
        full = Qwen2_5OmniForConditionalGeneration.from_pretrained(path, dtype=torch.float32, enable_audio_output=False)
        thinker = full.thinker
        del full
    return thinker.eval()


def read_wav(path):
    """16-bit PCM WAV → mono float32 in [-1, 1) (as soundfile reads it) and the rate."""
    import wave
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2:
            raise SystemExit("give a 16-bit PCM WAV")
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        channels, rate = w.getnchannels(), w.getframerate()
    return data.reshape(-1, channels).mean(axis=1).astype(np.float32), rate


def reference(args):
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
    wav, rate = read_wav(args.wav)
    if rate != 16000:
        raise SystemExit("give a 16 kHz recording")
    content = [{"type": "text", "text": args.question}]
    images = None
    if args.image:
        from PIL import Image
        images = [Image.open(args.image).convert("RGB")]
        content.append({"type": "image", "image": args.image})
    content.append({"type": "audio", "audio": args.wav})
    conversation = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=[text], audio=[wav], images=images, return_tensors="pt", padding=True)
    thinker = load_thinker(args.model, args.bf16, keep_vision=images is not None)
    ids = inputs["input_ids"]
    with torch.no_grad():
        audio_rows = thinker.model.get_audio_features(inputs["input_features"], feature_attention_mask=inputs["feature_attention_mask"]).last_hidden_state
        audio_seqlens = inputs["feature_attention_mask"].sum(-1)
        positions, _ = thinker.model.get_rope_index(ids, inputs.get("image_grid_thw"), None, inputs.get("attention_mask"), False, audio_seqlens, None)
        gen = thinker.generate(**inputs, max_new_tokens=args.new, do_sample=False, return_dict_in_generate=True, output_logits=True)
    new_ids = gen.sequences[0, ids.shape[1]:].tolist()
    steps = []
    for logits in gen.logits:
        row = logits[0].float()
        logp = torch.log_softmax(row, -1)
        top = torch.topk(row, 5)
        steps.append({"ids": top.indices.tolist(), "logprobs": [float(logp[i]) for i in top.indices],
                      "margin": float(top.values[0] - top.values[1])})
    os.makedirs(args.out, exist_ok=True)
    rows = audio_rows.float().numpy().astype(np.float32)
    rows.tofile(os.path.join(args.out, args.case + ".audio.f32"))
    shutil.copy(args.wav, os.path.join(args.out, args.case + ".wav"))
    if args.image:
        shutil.copy(args.image, os.path.join(args.out, args.case + os.path.splitext(args.image)[1]))
    result = {
        "question": args.question,
        "image": os.path.basename(args.image) if args.image else None,
        "prompt_text": text,
        "prompt_ids": ids[0].tolist(),
        "positions": positions[:, 0, :].tolist(),
        "audio_rows": int(rows.shape[0]),
        "audio_width": int(rows.shape[1]),
        "audio_features_frames": int(audio_seqlens[0]),
        "generated_ids": new_ids,
        "answer": processor.tokenizer.decode(new_ids, skip_special_tokens=True),
        "steps": steps,
        "bf16_weights": bool(args.bf16),
        "transformers": __import__("transformers").__version__,
        "torch": torch.__version__,
    }
    json.dump(result, open(os.path.join(args.out, args.case + ".json"), "w"), indent=1)
    print(result["answer"])
    print("rows", rows.shape, "prompt", len(result["prompt_ids"]), "min margin", min(s["margin"] for s in steps))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("make-tiny")
    t.add_argument("release")
    t.add_argument("out")
    r = sub.add_parser("ref")
    r.add_argument("model")
    r.add_argument("out")
    r.add_argument("case")
    r.add_argument("--wav", required=True)
    r.add_argument("--image")
    r.add_argument("--question", required=True)
    r.add_argument("--new", type=int, default=24)
    r.add_argument("--bf16", action="store_true")
    a = ap.parse_args()
    if a.cmd == "make-tiny":
        make_tiny(a.release, a.out)
    else:
        torch.set_num_threads(int(os.environ.get("REF_THREADS", "6")))
        reference(a)


if __name__ == "__main__":
    sys.exit(main())
