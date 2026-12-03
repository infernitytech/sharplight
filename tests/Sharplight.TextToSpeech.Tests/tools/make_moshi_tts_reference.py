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

Real classifier-free guidance and audio prefixes (#1042): for a model without the `cfg` condition (kyutai/tts-0.75b-en-public, the tiny models of
make-tiny-moshi-tts.py's other variants) `--cfg` is `TTSModel.cfg_coef` (the doubled batch: conditioned + null conditions, the null branch's text zeroed,
the depformer's guided logits; 1 turns it off); `--prefix voice.wav` is the audio-prefix voice (`TTSModel.get_prefix`: Mimi codes of the recording less its
last two frames, forced into the audio streams with the text zeroed; the null branch masked until the prefix and the audio delay have passed), as
simple_generate passes it for models without `speaker_wavs`; voice `none` for such models. Then also: prefix_audio.f32 (the recording at 24 kHz as read),
prefix.i32 [1 + n_q, frames] (the prefix tokens), and with CFG the null branch's inputs / text logits / output (lm_inputs_null.i32, lm_text_logits_null.f32,
lm_hidden_null.f32) and conditions (condition_sum_null.f32, cross_null.f32); depth_logits.f32 then holds the guided logits. `--make-wav out.wav` writes the
deterministic test recording (2.4 s at 24 kHz) first. E.g.
      ~/models/s2s/tiny-moshi-tts-public none ~/models/s2s/tiny-moshi-tts-public-ref --prefix ~/models/s2s/tiny-moshi-tts-public/voice.wav --make-wav ... --cfg 2.0
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

DEPTH_LOGIT_STEPS = 6


def write_test_wav(path, rate=24000, seconds=2.4):
    """A deterministic 'voice': a vowel-like harmonic series on a gliding pitch with a syllable envelope and a little noise, 16-bit mono."""
    import wave
    t = np.arange(int(rate * seconds)) / rate
    pitch = 140 + 30 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(pitch) / rate
    signal = sum(np.sin(h * phase) / h for h in range(1, 12))
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 3.1 * t) ** 2
    rng = np.random.default_rng(0)
    signal = 0.25 * signal * envelope / np.abs(signal).max() + 0.01 * rng.standard_normal(t.shape)
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes())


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
    ap.add_argument("--prefix", default=None, help="a recording to use as the audio-prefix voice (models without speaker_wavs)")
    ap.add_argument("--make-wav", default=None, help="write the deterministic test recording to this path (then use it as --prefix)")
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
    tts = TTSModel.from_checkpoint_info(info, device="cpu", dtype=torch.float32, temp=temp, max_gen_length=args.max_steps, n_q=lm_config["n_q"])
    lm = tts.lm
    os.makedirs(args.out, exist_ok=True)
    real_cfg = not tts.valid_cfg_conditionings and args.cfg != 1.0
    if not tts.valid_cfg_conditionings:
        tts.cfg_coef = args.cfg
    if args.make_wav:
        write_test_wav(args.make_wav)

    inputs, hiddens, text_logits, conditions = [], [], [], {}
    null_inputs, null_hiddens, null_text_logits = [], [], []
    forward_text = lm.forward_text

    def record_text(sequence, sum_condition=None, cross=None):
        if not conditions:
            conditions["sum"] = None if sum_condition is None else sum_condition[:, 0].float().clone()
            conditions["cross"] = None if cross is None else cross.float().clone()
        inputs.append(sequence[0, :, 0].clone())
        out, logits = forward_text(sequence, sum_condition, cross)
        hiddens.append(out[0, 0].float().clone())
        text_logits.append(logits[0, 0, 0].float().clone())
        if real_cfg:
            null_inputs.append(sequence[1, :, 0].clone())
            null_hiddens.append(out[1, 0].float().clone())
            null_text_logits.append(logits[1, 0, 0].float().clone())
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
        if real_cfg:
            # LMGen.depformer_step's guided logits.
            depth_logits[-1].append((logits[1, 0, 0] + (logits[0, 0, 0] - logits[1, 0, 0]) * tts.cfg_coef).float().clone())
        else:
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
    if tts.multi_speaker:
        attributes = [tts.make_condition_attributes([Path(args.voice)], cfg_coef=args.cfg if tts.valid_cfg_conditionings else None)]
    else:
        attributes = []
    prefixes = None
    prefix_frames = 0
    if args.prefix:
        import sphn
        wav, _ = sphn.read(args.prefix, sample_rate=tts.mimi.sample_rate)
        wav[0].astype("<f4").tofile(os.path.join(args.out, "prefix_audio.f32"))
        prefix = tts.get_prefix(Path(args.prefix))
        prefix.cpu().numpy().astype("<i4").tofile(os.path.join(args.out, "prefix.i32"))
        prefixes = [prefix]
        prefix_frames = int(prefix.shape[-1])
    torch.manual_seed(args.seed)
    with torch.no_grad():
        result = tts.generate([entries], attributes, prefixes=prefixes)
        frames = torch.stack([f[0, :, 0] for f in result.frames])  # [n, 33]
        with tts.mimi.streaming(1):
            pcms = []
            for frame in result.frames[tts.delay_steps:]:
                pcms.append(torch.clip(tts.mimi.decode(frame[:, 1:, :]), -1, 1))
    pcms = pcms[2:]
    end = result.end_steps[0]
    audio = torch.cat([p[0, 0] for p in pcms[prefix_frames:end]])

    out = args.out
    for name, value in (("condition_sum", conditions["sum"]), ("cross", conditions["cross"])):
        if value is not None:
            value[0].numpy().astype("<f4").tofile(os.path.join(out, name + ".f32"))
            if real_cfg:
                value[1].numpy().astype("<f4").tofile(os.path.join(out, name + "_null.f32"))
    if real_cfg:
        np.stack([t.numpy() for t in null_inputs]).astype("<i4").tofile(os.path.join(out, "lm_inputs_null.i32"))
        torch.stack(null_hiddens).numpy().astype("<f4").tofile(os.path.join(out, "lm_hidden_null.f32"))
        torch.stack(null_text_logits).numpy().astype("<f4").tofile(os.path.join(out, "lm_text_logits_null.f32"))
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
        "real_cfg": real_cfg, "multi_speaker": tts.multi_speaker, "prefix_frames": prefix_frames, "streams": lm.num_codebooks, "dep_q": lm.dep_q,
        "text_card_out": lm.text_linear.out_features,
        "steps": len(inputs), "frames": int(frames.shape[0]), "delay_steps": tts.delay_steps, "end_step": end,
        "depth_runs": len(depth_steps), "depth_logit_steps": min(DEPTH_LOGIT_STEPS, len(depth_logits)),
        "dim": lm.dim, "text_card": lm.text_card, "card": lm.card, "cross_rows": 0 if conditions["cross"] is None else int(conditions["cross"].shape[1]),
        "transcript": [[w, s] for w, s in result.all_transcripts[0]], "consumption_times": result.all_consumption_times[0],
        "entries": [{"text": e.text, "tokens": e.tokens, "padding": e.padding} for e in entries], "samples": int(audio.shape[0]),
    }
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("entries",)})[:3000], file=sys.stderr)


if __name__ == "__main__":
    main()
