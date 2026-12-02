"""Reference arrays of Kyutai's delayed-streams STT models (kyutai/stt-1b-en_fr, kyutai/stt-2.6b-en) for MoshiSttTests (Sharplight.TextToSpeech.Tests).

Runs the `moshi` package (PyTorch, CPU, float32) as delayed-streams-modeling's scripts/stt_from_file_pytorch.py does: the folder's config.json
(`lm_kwargs`, `stt_config`) builds the LM (`dep_q = 0`: no depformer) and Mimi (32 codebooks); the clip gets `audio_silence_prefix_seconds` of
silence before it and `audio_delay_seconds` after it, Mimi encodes it frame by frame (streaming) and `LMGen` (greedy) steps once per frame. Records:
  * input.f32: the clip at 24 kHz (unpadded; the test transcribes it), padded.f32: the padded recording the model saw;
  * codes.i32 [32, frames] (whole padded recording at once) and stream_codes.i32 (the streaming encode);
  * per step the 33 input tokens (lm_inputs.i32), the text logits (lm_text_logits.f32), the temporal transformer's output after out_norm (lm_hidden.f32)
    and the generated text token (lm_text_tokens.i32);
  * meta.json: the text, and the words with their times as the script's tokens_to_timestamped_text gives them.

Usage (torch from any venv with torch CPU; the moshi package installed `--no-deps` as in CLAUDE.md's Moshi note; on the Mac mini `~/venvs/diffusers`):
  NO_TORCH_COMPILE=1 PYTHONPATH=~/venvs/moshi-pkgs ~/venvs/diffusers/bin/python make_moshi_stt_reference.py \
      ~/models/s2s/stt-1b-en_fr ~/models/audio/jfk.wav ~/models/s2s/stt-1b-en_fr-ref [--seconds 0]
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch


def load_wav(path, rate):
    import wave

    with wave.open(path, "rb") as w:
        n = w.getnframes()
        ch = w.getnchannels()
        width = w.getsampwidth()
        src_rate = w.getframerate()
        raw = w.readframes(n)
    if width != 2:
        raise SystemExit("16-bit PCM only")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    x = x.reshape(-1, ch).mean(axis=1)
    if src_rate != rate:
        # Linear interpolation is enough here: the tests read the resampled clip from this folder (input.f32).
        t = np.arange(int(len(x) * rate / src_rate)) * (src_rate / rate)
        x = np.interp(t, np.arange(len(x)), x).astype(np.float32)
    return x


def timestamped_words(tokens, sp, frame_rate, end_of_padding_id, padding_id, offset_seconds):
    """delayed-streams-modeling's tokens_to_timestamped_text: words between end-of-padding tokens, times = frame / rate - offset."""
    tokens = np.asarray(tokens)
    words = []

    def stamp(a, b):
        return max(0.0, a / frame_rate - offset_seconds), max(0.0, b / frame_rate - offset_seconds)

    def segment(start, end):
        ids = [int(t) for t in tokens[start:end] if t > padding_id]
        text = sp.decode(ids)
        inside = text.split()
        if not inside:
            return
        if len(inside) == 1:
            words.append((text, *stamp(start, end)))
            return
        for word in inside[:-1]:
            n = len(sp.encode(word))
            words.append((word, *stamp(start, start + n)))
            start += n
        words.append((inside[-1], *stamp(start, end)))

    bounds = np.where(tokens == end_of_padding_id)[0]
    if len(bounds) == 0:
        return []
    for i in range(len(bounds) - 1):
        segment(int(bounds[i]) + 1, int(bounds[i + 1]))
    last = int(bounds[-1]) + 1
    eos = np.where(tokens[last:] == sp.eos_id())[0]
    end = min(len(tokens), last + frame_rate) if len(eos) == 0 else last + int(eos[0])
    segment(last, int(end))
    return words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("wav")
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=0, help="cut the clip to this length (0: whole clip)")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    from moshi.models import loaders
    from moshi.models.lm import LMGen
    from sentencepiece import SentencePieceProcessor

    folder = Path(args.model)
    raw = json.loads((folder / "config.json").read_text())
    lm_config = dict(raw)
    names = {k: lm_config.pop(k, None) for k in ("moshi_name", "mimi_name", "tokenizer_name", "lora_name", "mimi_config_name")}
    model_type = lm_config.pop("model_type", "moshi")
    lm_config.pop("lm_gen_config", None)
    lm_config.pop("tts_config", None)
    stt_config = lm_config.pop("stt_config", {})
    lm_config.pop("model_id", None)
    info = loaders.CheckpointInfo(
        folder / (names["moshi_name"] or loaders.MOSHI_NAME), folder / (names["mimi_name"] or loaders.MIMI_NAME),
        folder / (names["tokenizer_name"] or loaders.TEXT_TOKENIZER_NAME), lm_config, raw, None, model_type, None, stt_config=stt_config)

    os.makedirs(args.out, exist_ok=True)
    mimi = info.get_mimi(device="cpu")
    rate = mimi.sample_rate
    frame = int(mimi.frame_size)
    frame_rate = mimi.frame_rate
    clip = load_wav(args.wav, rate)
    if args.seconds > 0:
        clip = clip[:int(args.seconds * rate)]
    clip.astype("<f4").tofile(os.path.join(args.out, "input.f32"))
    prefix_s = stt_config.get("audio_silence_prefix_seconds", 1.0)
    delay_s = stt_config.get("audio_delay_seconds", 5.0)
    padding_id = raw.get("text_padding_token_id", 3)
    n_prefix = math.ceil(prefix_s * frame_rate)
    n_suffix = math.ceil(delay_s * frame_rate)
    audio = clip
    if len(audio) % frame:
        audio = np.concatenate([audio, np.zeros(frame - len(audio) % frame, np.float32)])
    padded = np.concatenate([np.zeros(n_prefix * frame, np.float32), audio, np.zeros(n_suffix * frame, np.float32)])
    padded.astype("<f4").tofile(os.path.join(args.out, "padded.f32"))
    frames = len(padded) // frame

    x = torch.from_numpy(padded)[None, None]
    with torch.no_grad():
        codes = mimi.encode(x)  # [1, 32, T]
        stream = []
        with mimi.streaming(1):
            for i in range(frames):
                stream.append(mimi.encode(x[:, :, i * frame:(i + 1) * frame]))
        stream = torch.cat(stream, dim=2)
    codes[0].numpy().astype("<i4").tofile(os.path.join(args.out, "codes.i32"))
    stream[0].numpy().astype("<i4").tofile(os.path.join(args.out, "stream_codes.i32"))
    print("mimi: codes", tuple(codes.shape), "frames differing", int((stream != codes).any(dim=1).sum()), file=sys.stderr)

    lm = info.get_moshi(device="cpu", dtype=torch.float32)
    lm.eval()
    inputs, hiddens, text_logits = [], [], []
    forward_text = lm.forward_text

    def record_text(sequence, *rest, **kw):
        inputs.append(sequence[0, :, 0].clone())
        out, logits = forward_text(sequence, *rest, **kw)
        hiddens.append(out[0, 0].float().clone())
        text_logits.append(logits[0, 0, 0].float().clone())
        return out, logits

    lm.forward_text = record_text
    gen = LMGen(lm, use_sampling=False, temp=0.0, temp_text=0.0)
    tokens = []
    with torch.no_grad(), gen.streaming(1):
        for i in range(frames):
            out = gen.step(stream[:, :, i:i + 1])
            tokens.append(int(out[0, 0, 0]))
    steps = len(inputs)
    np.stack([t.numpy() for t in inputs]).astype("<i4").tofile(os.path.join(args.out, "lm_inputs.i32"))  # [steps, 33]
    torch.stack(hiddens).numpy().astype("<f4").tofile(os.path.join(args.out, "lm_hidden.f32"))  # [steps, dim]
    torch.stack(text_logits).numpy().astype("<f4").tofile(os.path.join(args.out, "lm_text_logits.f32"))  # [steps, text_card]
    np.array(tokens, "<i4").tofile(os.path.join(args.out, "lm_text_tokens.i32"))

    sp = SentencePieceProcessor(model_file=str(info.tokenizer))
    offset = int(n_prefix / frame_rate) + delay_s
    words = timestamped_words(tokens, sp, frame_rate, 0, padding_id, offset)
    # The top-2 margin of each step's text logits (near ties for the engine's comparison).
    margins = [float(torch.topk(l, 2).values[0] - torch.topk(l, 2).values[1]) for l in text_logits]
    meta = {
        "frames": frames, "steps": steps, "prefix_frames": n_prefix, "suffix_frames": n_suffix, "frame_samples": frame, "sample_rate": rate,
        "text_card": lm.text_card, "card": lm.card, "streams": lm.num_codebooks, "offset_seconds": offset,
        "text": sp.decode([t for t in tokens if t > padding_id]), "words": [{"text": w, "start": a, "end": b} for w, a, b in words],
        "min_margin": min(margins), "wav": os.path.basename(args.wav),
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta)[:3000], file=sys.stderr)


if __name__ == "__main__":
    main()
