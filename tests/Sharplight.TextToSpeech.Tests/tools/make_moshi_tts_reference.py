"""Reference arrays of Kyutai's delayed-streams TTS (kyutai/tts-1.6b-en_fr, the tiny random model of tools/make-tiny-moshi-tts.py) for MoshiTtsTests.

Runs the `moshi` package (PyTorch, CPU, float32) as `TTSModel.simple_generate` does (run_tts.py's path): the folder's config.json builds the LM, Mimi and
the state machine (`tts_config`: audio delay, second text stream ahead; `from_checkpoint_info`'s initial padding 2 / max padding 8), the text becomes the
entries of `prepare_script(padding_between=1)`, the voice embedding and the CFG value (the `cfg` LUT: CFG distilled into a condition) become the condition
attributes, and `generate` samples (temperature from lm_gen_config, top-k 25 / 250) with torch.manual_seed(seed). Records:
  * condition_sum.f32 [dim] (the fuser's sum of the control and cfg conditions) and cross.f32 [rows, dim] (the cross-attention source, positions added);
  * per temporal step the 33 input tokens (lm_inputs.i32; the text muxed with the second stream, -1 = zero embedding), the text logits (lm_text_logits.f32),
    the output after out_norm (lm_hidden.f32) and the sampled text token with the state machine's next input token (lm_text_tokens.i32 [steps, 2]);
  * per step that ran the depformer: its index (depth_steps.i32), the 32 input tokens (depth_inputs.i32), the sampled tokens (depth_tokens.i32), and the logits
    of the first DEPTH_LOGIT_STEPS of them (depth_logits.f32 [n, 32, card]);
  * frames.i32 [frames, 33]: LMGen's re-aligned output frames (text and the 32 codebooks, -1 = zero), and audio.f32: simple_generate's 24 kHz output
    (streaming Mimi decode from frame delay_steps, two frames dropped, cut at the end step);
  * meta.json: text, voice, seed, cfg, delay steps, end step, transcript (word, step), the entries' tokens.

Usage (torch from any venv with torch CPU; the moshi package installed `--no-deps` as in CLAUDE.md's Moshi note; on the Mac mini `~/venvs/diffusers`):
  NO_TORCH_COMPILE=1 PYTHONPATH=~/venvs/moshi-pkgs ~/venvs/diffusers/bin/python make_moshi_tts_reference.py \
      ~/models/s2s/tiny-moshi-tts ~/models/s2s/tiny-moshi-tts/voices/tiny.safetensors ~/models/s2s/tiny-moshi-tts-ref [--text "..."] [--cfg 2.0] [--seed 0]
The real model (MoshiTtsTests with SHARPLIGHT_MOSHI_TTS / _REF): kyutai/tts-1.6b-en_fr with kyutai/tts-voices' files under its voices/, e.g.
      ~/models/s2s/tts-1.6b-en_fr ~/models/s2s/tts-1.6b-en_fr/voices/expresso/ex03-ex01_happy_001_channel1_334s.wav.1e68beda@240.safetensors \
      ~/models/s2s/tts-1.6b-en_fr-ref --voice-name expresso/ex03-ex01_happy_001_channel1_334s.wav
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

DEPTH_LOGIT_STEPS = 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("voice")
    ap.add_argument("out")
    ap.add_argument("--text", default="Hello world, this is a test of the speech: one two three.")
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--voice-name", default=None,
                    help="the voice's name in the engine (its path below the model's voices/ without .{sig}@{epoch}.safetensors; default: the file name without .safetensors)")
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    from moshi.models import loaders
    from moshi.models.tts import TTSModel

    folder = Path(args.model)
    raw = json.loads((folder / "config.json").read_text())
    lm_config = dict(raw)
    names = {k: lm_config.pop(k, None) for k in ("moshi_name", "mimi_name", "tokenizer_name", "lora_name", "mimi_config_name")}
    model_type = lm_config.pop("model_type", "tts")
    lm_gen_config = lm_config.pop("lm_gen_config", {})
    tts_config = lm_config.pop("tts_config", {})
    lm_config.pop("stt_config", None)
    lm_config.pop("model_id", None)
    info = loaders.CheckpointInfo(
        folder / names["moshi_name"], folder / names["mimi_name"], folder / names["tokenizer_name"], lm_config, raw, None, model_type, None,
        lm_gen_config=lm_gen_config, tts_config=tts_config)
    temp = lm_gen_config.get("temp", 0.6)
    tts = TTSModel.from_checkpoint_info(info, device="cpu", dtype=torch.float32, temp=temp, max_gen_length=args.max_steps)
    lm = tts.lm
    os.makedirs(args.out, exist_ok=True)

    inputs, hiddens, text_logits, conditions = [], [], [], {}
    forward_text = lm.forward_text

    def record_text(sequence, sum_condition=None, cross=None):
        if not conditions:
            conditions["sum"] = sum_condition[0, 0].float().clone()
            conditions["cross"] = cross[0].float().clone()
        inputs.append(sequence[0, :, 0].clone())
        out, logits = forward_text(sequence, sum_condition, cross)
        hiddens.append(out[0, 0].float().clone())
        text_logits.append(logits[0, 0, 0].float().clone())
        return out, logits

    lm.forward_text = record_text
    depth_inputs, depth_logits = [], []
    forward_depformer = lm.forward_depformer

    def record_depformer(cb_index, sequence, transformer_out):
        if cb_index == 0:
            depth_inputs.append([])
            depth_logits.append([])
        depth_inputs[-1].append(int(sequence[0, 0, 0]))
        logits = forward_depformer(cb_index, sequence, transformer_out)
        depth_logits[-1].append(logits[0, 0, 0].float().clone())
        return logits

    lm.forward_depformer = record_depformer
    depth_steps, depth_tokens = [], []
    from moshi.models.lm import LMGen
    depformer_step = LMGen.depformer_step

    def record_depth_step(self, text_token, transformer_out):
        depth_steps.append(len(inputs) - 1)
        tokens = depformer_step(self, text_token, transformer_out)
        depth_tokens.append(tokens[0].tolist())
        return tokens

    LMGen.depformer_step = record_depth_step

    entries = tts.prepare_script([args.text], padding_between=1)
    attributes = [tts.make_condition_attributes([Path(args.voice)], cfg_coef=args.cfg if tts.valid_cfg_conditionings else None)]
    torch.manual_seed(args.seed)
    with torch.no_grad():
        result = tts.generate([entries], attributes)
        frames = torch.stack([f[0, :, 0] for f in result.frames])  # [n, 33]
        with tts.mimi.streaming(1):
            pcms = []
            for frame in result.frames[tts.delay_steps:]:
                pcms.append(torch.clip(tts.mimi.decode(frame[:, 1:, :]), -1, 1))
    pcms = pcms[2:]
    end = result.end_steps[0]
    audio = torch.cat([p[0, 0] for p in pcms[:end]]) if end is not None else torch.cat([p[0, 0] for p in pcms])

    out = args.out
    conditions["sum"].numpy().astype("<f4").tofile(os.path.join(out, "condition_sum.f32"))
    conditions["cross"].numpy().astype("<f4").tofile(os.path.join(out, "cross.f32"))
    np.stack([t.numpy() for t in inputs]).astype("<i4").tofile(os.path.join(out, "lm_inputs.i32"))
    torch.stack(hiddens).numpy().astype("<f4").tofile(os.path.join(out, "lm_hidden.f32"))
    torch.stack(text_logits).numpy().astype("<f4").tofile(os.path.join(out, "lm_text_logits.f32"))
    np.array(result.logged_text_tokens[0], "<i4").tofile(os.path.join(out, "lm_text_tokens.i32"))
    np.array(depth_steps, "<i4").tofile(os.path.join(out, "depth_steps.i32"))
    np.array(depth_inputs, "<i4").tofile(os.path.join(out, "depth_inputs.i32"))
    np.array(depth_tokens, "<i4").tofile(os.path.join(out, "depth_tokens.i32"))
    torch.stack([torch.stack(l) for l in depth_logits[:DEPTH_LOGIT_STEPS]]).numpy().astype("<f4").tofile(os.path.join(out, "depth_logits.f32"))
    frames.numpy().astype("<i4").tofile(os.path.join(out, "frames.i32"))
    audio.numpy().astype("<f4").tofile(os.path.join(out, "audio.f32"))
    meta = {
        "text": args.text, "voice": os.path.basename(args.voice), "voice_name": args.voice_name or os.path.basename(args.voice).removesuffix(".safetensors"), "seed": args.seed, "cfg": args.cfg, "temperature": temp,
        "steps": len(inputs), "frames": int(frames.shape[0]), "delay_steps": tts.delay_steps, "end_step": end,
        "depth_runs": len(depth_steps), "depth_logit_steps": min(DEPTH_LOGIT_STEPS, len(depth_logits)),
        "dim": lm.dim, "text_card": lm.text_card, "card": lm.card, "cross_rows": int(conditions["cross"].shape[0]),
        "transcript": [[w, s] for w, s in result.all_transcripts[0]], "consumption_times": result.all_consumption_times[0],
        "entries": [{"text": e.text, "tokens": e.tokens, "padding": e.padding} for e in entries], "samples": int(audio.shape[0]),
    }
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("entries",)})[:3000], file=sys.stderr)


if __name__ == "__main__":
    main()
