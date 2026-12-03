#!/usr/bin/env python3
"""Qwen2.5-Omni token2wav references for Sharplight (#870): transformers' Qwen2_5OmniToken2WavModel (DiT flow-matching mel generator + BigVGAN).

  make_qwen25_omni_token2wav_reference.py make-tiny <tiny thinker dir> <out dir>
      Copies a tiny random Qwen2.5-Omni checkpoint (the thinker of tests/Sharplight.Families.Tests/tools/qwen25_omni_reference.py make-tiny,
      e.g. ~/models/hf/tiny-random-qwen2_5-omni) and adds a tiny random talker (talker.*) and token2wav (token2wav.*) with the release's layout,
      config.json with enable_audio_output, and a spk_dict.pt with random Chelsie / Ethan voices (x-vector, 400-frame reference mel).

  make_qwen25_omni_token2wav_reference.py ref <model dir> <out dir> [--codes N] [--seed S] [--speaker NAME] [--steps N]
      Runs transformers' token2wav (CPU, float32, as Qwen2_5OmniForConditionalGeneration.generate runs it: 10 RK4 steps, guidance 0.5,
      sway -1) on N random codes (seeded) in a speaker's voice and writes <out>/:
        codes.i32           the codes [N]
        noise.f32           the flow's starting noise [2N, 80] (torch.randn of DiT.sample)
        speaker.f32         the ECAPA-TDNN condition of the speaker's reference mel and of zeros [2, enc_dim]
        velocity0.f32       the DiT's first evaluation at t = 0 on the noise, conditional then unconditional rows [2, 2N, 80]
        mel.f32             the flow's mel [2N, 80] (time-major)
        audio.f32           BigVGAN's waveform of that mel [2N · 240]
        meta.json           sizes, speaker, time points, filter taps
Only the token2wav.* tensors are loaded (no thinker or talker), so the 3B / 7B references need ~2 GB.

  make_qwen25_omni_token2wav_reference.py talker <model dir> <out dir> <case> --question Q [--wav W] [--speaker NAME] [--new N] [--codes N] [--repetition-penalty P] [--bf16]
      The talker (#1028): Qwen2_5OmniForConditionalGeneration.generate with the release's speech system prompt on one user turn (the question, then the
      16 kHz recording when given): the thinker greedy (N new tokens at most), then the talker greedy (talker_do_sample=False, repetition penalty P
      (default 1.0; without a penalty the 3B's greedy codes fall into loops of one code and never end, so its references use generate's 1.05),
      suppress_tokens [codec_bos], eos codec_pad / codec_end, N codes at most). Its inputs are captured where generate hands them to talker.generate,
      so they are transformers' own. transformers 5.x drops the talker's all-ones attention mask inside generate, which skips get_rope_index and
      the codec_pad / codec_bos additions; the forward gets the mask back (the behavior of transformers 4.57 and Qwen's release). Writes <out>/<case>.json (question, thinker prompt ids and generated ids, answer, speaker and its text bos,
      the talker's input_text_ids, M-RoPE positions [3, P + 2] from talker.get_rope_index and rope delta, codes up to and excluding the first eos,
      per step the top-5 codes / logits and the top-2 margin) and
        <case>.prompt.f32   the talker's prompt rows before the codec_pad / codec_bos additions [P + 2, embedding_size]
                            (thinker hidden state after the final norm + thinker input embedding, audio / image rows zeroed; text bos; first reply row)
        <case>.reply.f32    the decode steps' reply rows [R, embedding_size] (reply rows 1.., text eos embedding, text pad embedding: the last one repeats)
      token2wav is not run. --bf16 keeps the thinker's language model and the talker in bf16 and computes in float32 (weights upcast per call), as
      tests/Sharplight.Families.Tests/tools/qwen25_omni_reference.py does: the 3B needs ~10 GB.

Tested with transformers 5.25 + torch 2.15 CPU (Mac mini: ~/venvs/diffusers).
"""
import argparse
import functools
import json
import os
import shutil
import sys

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from transformers.models.qwen2_5_omni import configuration_qwen2_5_omni as cfgmod
from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as modmod
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
    Qwen2_5OmniTalkerForConditionalGeneration,
    Qwen2_5OmniToken2WavModel,
)


def make_tiny(source, out):
    torch.manual_seed(int(os.environ.get("TINY_SEED", "870")))
    std = float(os.environ.get("TINY_WEIGHT_STD", "0.08"))
    if os.path.abspath(source) != os.path.abspath(out):
        shutil.copytree(source, out, dirs_exist_ok=True, ignore=shutil.ignore_patterns("reference"))
    full = json.load(open(os.path.join(source, "config.json")))
    thinker_hidden = full["thinker_config"]["text_config"]["hidden_size"]
    talker = dict(full["talker_config"])
    talker.update(embedding_size=thinker_hidden, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                  num_key_value_heads=1, head_dim=16, rope_scaling={"mrope_section": [2, 3, 3], "rope_type": "default", "type": "default"})
    t2w = json.loads(json.dumps(full["token2wav_config"]))
    dit = t2w["dit_config"]
    dit.update(dim=64, hidden_size=64, depth=4, num_hidden_layers=4, heads=2, num_attention_heads=2, head_dim=32, emb_dim=32,
               enc_channels=[32, 32, 32, 32, 96], enc_dim=16, enc_emb_dim=24, enc_attention_channels=8, enc_se_channels=8,
               look_ahead_layers=[2], look_backward_layers=[0, 3], block_size=24)
    big = t2w["bigvgan_config"]
    big.update(upsample_initial_channel=64)
    talker_model = Qwen2_5OmniTalkerForConditionalGeneration(cfgmod.Qwen2_5OmniTalkerConfig(**talker)).eval()
    t2w_model = Qwen2_5OmniToken2WavModel(cfgmod.Qwen2_5OmniToken2WavConfig(**t2w)).eval()
    tensors = load_file(os.path.join(source, "model.safetensors"))
    with torch.no_grad():
        for prefix, module in (("talker.", talker_model), ("token2wav.", t2w_model)):
            for name, p in module.named_parameters():
                if name.endswith("norm.weight"):
                    p.copy_(1.0 + 0.1 * torch.randn_like(p))
                elif name.endswith(".alpha") or name.endswith(".beta"):
                    p.copy_(0.2 * torch.randn_like(p))
                else:
                    p.copy_(std * torch.randn_like(p))
                tensors[prefix + name] = p.detach().clone().contiguous()
    save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    full["talker_config"] = talker
    full["token2wav_config"] = t2w
    full["enable_audio_output"] = True
    full["enable_talker"] = True
    json.dump(full, open(os.path.join(out, "config.json"), "w"), indent=2)
    speakers = {}
    for name, bos in (("Chelsie", 151872), ("Ethan", 151870)):
        speakers[name] = {
            "bos_token": bos,
            "cond": torch.randn(1, dit["enc_emb_dim"]),
            "ref_mel": torch.randn(1, 400, dit["mel_dim"]) * 2.0 - 6.0,
        }
    torch.save(speakers, os.path.join(out, "spk_dict.pt"))
    print("wrote", out)


def load_token2wav(path):
    full = json.load(open(os.path.join(path, "config.json")))
    config = cfgmod.Qwen2_5OmniToken2WavConfig(**full["token2wav_config"])
    config._attn_implementation = "sdpa"
    config.dit_config._attn_implementation = "sdpa"
    config.bigvgan_config._attn_implementation = "sdpa"
    model = Qwen2_5OmniToken2WavModel(config).eval().float()
    index = os.path.join(path, "model.safetensors.index.json")
    files = sorted(set(json.load(open(index))["weight_map"].values())) if os.path.exists(index) else ["model.safetensors"]
    state = {}
    for f in files:
        with safe_open(os.path.join(path, f), "pt") as s:
            for k in s.keys():
                if k.startswith("token2wav.") and not k.endswith("rotary_embed.inv_freq"):
                    state[k[len("token2wav."):]] = s.get_tensor(k).float()
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [m for m in missing if not m.endswith("inv_freq")]
    if missing or unexpected:
        raise SystemExit(f"missing {missing[:5]} unexpected {unexpected[:5]}")
    return model, full


def reference(args):
    torch.manual_seed(args.seed)
    model, full = load_token2wav(args.model)
    dit = model.code2wav_dit_model
    speakers = torch.load(os.path.join(args.model, "spk_dict.pt"), weights_only=True)
    voice = speakers[args.speaker]
    cond = voice["cond"].float()
    ref_mel = voice["ref_mel"].float()
    codes = torch.randint(0, 8192, (1, args.codes), generator=torch.Generator().manual_seed(args.seed))
    frames = args.codes * dit.repeats
    mel_dim = dit.mel_dim
    noise = torch.randn(1, frames, mel_dim, generator=torch.Generator().manual_seed(args.seed + 1))
    os.makedirs(args.out, exist_ok=True)

    def write(name, tensor, dtype=np.float32):
        np.ascontiguousarray(tensor.detach().cpu().numpy().astype(dtype)).tofile(os.path.join(args.out, name))

    with torch.no_grad():
        # The ECAPA condition of the reference mel and of the unconditional zeros.
        spk = dit.input_embed.spk_encoder
        speaker = torch.cat([spk(ref_mel), spk(torch.zeros_like(ref_mel))], dim=0)
        # The DiT's first guided evaluation (both halves of the CFG batch) at t = 0.
        conditioning = cond.unsqueeze(1).repeat(1, frames, 1)
        velocity0 = dit(hidden_states=noise, condition_vector=ref_mel, speaker_embedding=conditioning, quantized_code=codes,
                        time_step=torch.tensor(0.0), apply_cfg=True)
        # The whole flow with the reference's noise: DiT.sample draws it with torch.randn.
        original = torch.randn
        def fixed(*a, **k):
            if list(a[0]) == [1, frames, mel_dim]:
                return noise.clone()
            return original(*a, **k)
        torch.randn = fixed
        try:
            mel = dit.sample(cond, ref_mel, codes, num_steps=args.steps, guidance_scale=0.5, sway_coefficient=-1.0)
        finally:
            torch.randn = original
        audio = model.code2wav_bigvgan_model(mel)
    times = torch.linspace(0, 1, args.steps, dtype=torch.float32)
    times = times + -1.0 * (torch.cos(torch.pi / 2 * times) - 1 + times)
    up = modmod.kaiser_sinc_filter1d(0.25, 0.3, 12).reshape(-1)
    write("codes.i32", codes.reshape(-1), np.int32)
    write("noise.f32", noise.reshape(frames, mel_dim))
    write("speaker.f32", speaker)
    write("velocity0.f32", velocity0)
    write("mel.f32", mel[0].transpose(0, 1))
    write("audio.f32", audio.reshape(-1))
    meta = {"codes": args.codes, "frames": frames, "speaker": args.speaker, "steps": args.steps, "seed": args.seed,
            "times": times.tolist(), "kaiser12": up.tolist(), "samples": int(audio.numel()),
            "mel_rms": float(mel.pow(2).mean().sqrt()), "audio_rms": float(audio.pow(2).mean().sqrt())}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("times", "kaiser12")}))


SYSTEM_PROMPT = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, "
                 "as well as generating text and speech.")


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


def read_wav(path):
    import wave
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2 or w.getframerate() != 16000:
            raise SystemExit("give a 16 kHz 16-bit PCM WAV")
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        channels = w.getnchannels()
    return data.reshape(-1, channels).mean(axis=1).astype(np.float32)


class NoToken2Wav(torch.nn.Module):
    """Stands in for token2wav: generate's float() check passes and the codes are not vocoded."""
    def __init__(self):
        super().__init__()
        self.unused = torch.nn.Parameter(torch.zeros(1))
        self.dtype = torch.float32

    def forward(self, codes, **kwargs):
        return torch.zeros(1)


def talker_reference(args):
    from transformers import Qwen2_5OmniProcessor
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniForConditionalGeneration
    torch.set_num_threads(int(os.environ.get("REF_THREADS", "8")))
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
    content = [{"type": "text", "text": args.question}]
    wav = None
    if args.wav:
        wav = read_wav(args.wav)
        content.append({"type": "audio", "audio": args.wav})
    conversation = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}, {"role": "user", "content": content}]
    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=[text], audio=[wav] if wav is not None else None, return_tensors="pt", padding=True)
    dtype = torch.bfloat16 if args.bf16 else torch.float32
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(args.model, dtype=dtype, enable_audio_output=True).eval()
    model.thinker.model.visual = None
    model.token2wav = NoToken2Wav()
    if args.bf16:
        model.thinker.model.audio_tower.float()
        upcast_per_call(model.thinker.model.language_model)
        upcast_per_call(model.thinker.lm_head)
        upcast_per_call(model.thinker.model.embed_tokens if hasattr(model.thinker.model, "embed_tokens") else model.thinker.get_input_embeddings())
        upcast_per_call(model.talker)
    talker = model.talker
    captured = {}
    original = talker.generate

    def capture(**kw):
        captured["inputs_embeds"] = kw["inputs_embeds"].detach().float().clone()
        captured["thinker_reply_part"] = kw["thinker_reply_part"].detach().float().clone()
        captured["input_text_ids"] = kw["input_text_ids"].clone()
        captured["input_ids"] = kw["input_ids"].clone()
        positions, deltas = talker.get_rope_index(kw["input_text_ids"], kw.get("image_grid_thw"), kw.get("video_grid_thw"), kw.get("attention_mask"),
                                                  kw.get("use_audio_in_video", False), kw.get("audio_feature_lengths"), kw.get("video_second_per_grid"))
        captured["positions"] = positions[:, 0, :].clone()
        captured["rope_delta"] = int(deltas.reshape(-1)[0])
        result = original(**kw, return_dict_in_generate=True, output_logits=True)
        captured["result"] = result
        return result.sequences

    talker.generate = capture

    # transformers 5.x generate drops an all-ones attention mask (generation/utils.py "We can drop the mask altogether"), and the talker's forward then
    # skips get_rope_index and the codec_pad / codec_bos additions (sequential positions, no codec markers). transformers 4.57 (and Qwen's release code)
    # always passes the mask, so give the forward the all-ones mask back.
    forward = talker.forward

    @functools.wraps(forward)
    def with_mask(*a, **kw):
        if kw.get("attention_mask") is None:
            cache = kw.get("cache", kw.get("past_key_values"))
            seen = cache.get_seq_length() if cache is not None else 0
            rows = kw["inputs_embeds"].shape[1] if kw.get("inputs_embeds") is not None else kw["input_ids"].shape[1]
            kw["attention_mask"] = torch.ones((1, seen + rows), dtype=torch.long)
        return forward(*a, **kw)

    talker.forward = with_mask
    with torch.no_grad():
        sequences, _ = model.generate(**inputs, speaker=args.speaker, thinker_max_new_tokens=args.new, thinker_do_sample=False,
                                      talker_do_sample=False, talker_repetition_penalty=args.repetition_penalty, talker_max_new_tokens=args.codes)
    ids = inputs["input_ids"][0].tolist()
    generated = sequences[0, len(ids):].tolist()
    result = captured["result"]
    prompt_codes = captured["input_ids"].shape[1]
    all_codes = result.sequences[0, prompt_codes:].tolist()
    eos = {talker.codec_pad_token, talker.codec_eos_token}
    length = next((i for i, c in enumerate(all_codes) if c in eos), len(all_codes))
    steps = []
    for logits in result.logits:
        row = logits[0].float()
        top = torch.topk(row, 5)
        steps.append({"ids": top.indices.tolist(), "logits": top.values.tolist(), "margin": float(top.values[0] - top.values[1])})
    os.makedirs(args.out, exist_ok=True)
    captured["inputs_embeds"][0].numpy().astype(np.float32).tofile(os.path.join(args.out, args.case + ".prompt.f32"))
    captured["thinker_reply_part"][0].numpy().astype(np.float32).tofile(os.path.join(args.out, args.case + ".reply.f32"))
    speaker = model.speaker_map[args.speaker]
    meta = {
        "question": args.question,
        "wav": os.path.basename(args.wav) if args.wav else None,
        "speaker": args.speaker,
        "text_bos": int(speaker["bos_token"]),
        "prompt_text": text,
        "prompt_ids": ids,
        "generated_ids": generated,
        "answer": processor.tokenizer.decode(generated, skip_special_tokens=True),
        "input_text_ids": captured["input_text_ids"][0].tolist(),
        "positions": captured["positions"].tolist(),
        "rope_delta": captured["rope_delta"],
        "prompt_rows": int(captured["inputs_embeds"].shape[1]),
        "reply_rows": int(captured["thinker_reply_part"].shape[1]),
        "embedding_size": int(captured["inputs_embeds"].shape[2]),
        "codes": all_codes[:length],
        "generated_codes": all_codes,
        "steps": steps,
        "repetition_penalty": args.repetition_penalty,
        "bf16_weights": bool(args.bf16),
        "transformers": __import__("transformers").__version__,
        "torch": torch.__version__,
    }
    json.dump(meta, open(os.path.join(args.out, args.case + ".json"), "w"), indent=1)
    print(meta["answer"])
    print("prompt rows", meta["prompt_rows"], "reply rows", meta["reply_rows"], "codes", length, "of", len(all_codes),
          "min margin", min(s["margin"] for s in steps) if steps else None)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("make-tiny")
    t.add_argument("source")
    t.add_argument("out")
    r = sub.add_parser("ref")
    r.add_argument("model")
    r.add_argument("out")
    r.add_argument("--codes", type=int, default=60)
    r.add_argument("--seed", type=int, default=870)
    r.add_argument("--speaker", default="Chelsie")
    r.add_argument("--steps", type=int, default=10)
    k = sub.add_parser("talker")
    k.add_argument("model")
    k.add_argument("out")
    k.add_argument("case")
    k.add_argument("--question", required=True)
    k.add_argument("--wav")
    k.add_argument("--speaker", default="Chelsie")
    k.add_argument("--new", type=int, default=32)
    k.add_argument("--codes", type=int, default=4096)
    k.add_argument("--repetition-penalty", type=float, default=1.0)
    k.add_argument("--bf16", action="store_true")
    args = p.parse_args()
    if args.cmd == "make-tiny":
        make_tiny(args.source, args.out)
    elif args.cmd == "talker":
        talker_reference(args)
    else:
        reference(args)


if __name__ == "__main__":
    sys.exit(main())
