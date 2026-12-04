"""Reference arrays of Kyutai's Moshi for MoshiTests (Sharplight.TextToSpeech.Tests).

Runs the `moshi` package (PyTorch, CPU, float32) on a speech clip:
  * Mimi (8 codebooks): the codes of the whole clip, the codes of a frame-by-frame streaming encode, the audio of decoding the codes, and the audio of
    a frame-by-frame streaming decode of the codes (stream_decoded.f32, #955);
  * the LM through `LMGen` with greedy selection (use_sampling=False): per step the 17 input tokens, the text logits, the temporal transformer's
    output (after out_norm), the generated text token, the depformer logits of the 8 audio codebooks and the generated codes.

Usage (68a2a82ba96a: torch from ~/venvs/diffusers-cuda, the moshi package and its small dependencies installed with
`uv pip install --target ~/venvs/moshi-pkgs --no-deps moshi sphn einops sentencepiece`):
  NO_TORCH_COMPILE=1 PYTHONPATH=~/venvs/moshi-pkgs ~/venvs/diffusers-cuda/bin/python make_moshi_reference.py \
      ~/models/s2s/moshiko-pytorch-bf16 ~/models/audio/jfk.wav ~/models/s2s/moshiko-ref [--frames 60]

Writes raw little-endian arrays plus meta.json into the output folder. With --mimi-only, only the Mimi arrays are written (the clip is read from the folder's
input.f32 when it exists, the wav argument is then ignored; meta.json and the LM arrays stay as they are), e.g. to add stream_decoded.f32 to an existing reference.
"""

import argparse
import json
import os
import sys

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("wav")
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, default=60, help="LM steps (frames of 80 ms) to record")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--mimi-only", action="store_true", help="write only the Mimi arrays (codes, stream codes, decode, streaming decode)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    from moshi.models import loaders
    from moshi.models.lm import LMGen

    os.makedirs(args.out, exist_ok=True)
    mimi = loaders.get_mimi(os.path.join(args.model, loaders.MIMI_NAME), device="cpu")
    mimi.set_num_codebooks(8)
    rate = mimi.sample_rate
    frame = int(mimi.frame_size)
    existing = os.path.join(args.out, "input.f32")
    if args.mimi_only and os.path.exists(existing):
        audio = np.fromfile(existing, dtype="<f4")
        args.frames = len(audio) // frame
    else:
        audio = load_wav(args.wav, rate)
    total = args.frames * frame
    if len(audio) < total:
        audio = np.concatenate([audio, np.zeros(total - len(audio), np.float32)])
    audio = audio[:total]
    audio.astype("<f4").tofile(os.path.join(args.out, "input.f32"))

    x = torch.from_numpy(audio)[None, None]
    with torch.no_grad():
        codes = mimi.encode(x)  # [1, 8, T]
        decoded = mimi.decode(codes)
        stream = []
        with mimi.streaming(1):
            for i in range(args.frames):
                stream.append(mimi.encode(x[:, :, i * frame:(i + 1) * frame]))
        stream = torch.cat(stream, dim=2)
        stream_decoded = []
        with mimi.streaming(1):
            for i in range(args.frames):
                stream_decoded.append(mimi.decode(codes[:, :, i:i + 1]))
        stream_decoded = torch.cat(stream_decoded, dim=2)
    codes_np = codes[0].numpy().astype("<i4")
    codes_np.tofile(os.path.join(args.out, "codes.i32"))
    stream[0].numpy().astype("<i4").tofile(os.path.join(args.out, "stream_codes.i32"))
    decoded[0, 0].numpy().astype("<f4").tofile(os.path.join(args.out, "decoded.f32"))
    stream_decoded[0, 0].numpy().astype("<f4").tofile(os.path.join(args.out, "stream_decoded.f32"))
    rel = float(((stream_decoded - decoded) ** 2).sum().sqrt() / (decoded ** 2).sum().sqrt())
    print("mimi: streaming decode vs whole decode relative RMS", rel, file=sys.stderr)
    if args.mimi_only:
        return
    print("mimi: codes", codes.shape, "streaming equal", bool((stream == codes).all()),
          "frames differing", int((stream != codes).any(dim=1).sum()), file=sys.stderr)

    overrides = {}
    if os.path.exists(os.path.join(args.model, "lm_kwargs.json")):  # tools/make-tiny-moshi.py's tiny model
        with open(os.path.join(args.model, "lm_kwargs.json")) as f:
            overrides = json.load(f)
    lm = loaders.get_moshi_lm(os.path.join(args.model, loaders.MOSHI_NAME), lm_kwargs=dict(loaders._lm_kwargs) | overrides,
                              device="cpu", dtype=torch.float32)
    lm.eval()
    inputs, hiddens, text_logits, dep_logits = [], [], [], []
    forward_text = lm.forward_text

    def record_text(sequence, *rest, **kw):
        inputs.append(sequence[0, :, 0].clone())
        out, logits = forward_text(sequence, *rest, **kw)
        hiddens.append(out[0, 0].float().clone())
        text_logits.append(logits[0, 0, 0].float().clone())
        return out, logits

    forward_depformer = lm.forward_depformer

    def record_depformer(index, sequence, transformer_out):
        logits = forward_depformer(index, sequence, transformer_out)
        dep_logits.append(logits[0, 0, 0].float().clone())
        return logits

    lm.forward_text = record_text
    lm.forward_depformer = record_depformer
    gen = LMGen(lm, use_sampling=False, temp=0.8, temp_text=0.7, top_k=250, top_k_text=25)
    outputs = []
    with torch.no_grad(), gen.streaming(1):
        for i in range(args.frames):
            out = gen.step(codes[:, :, i:i + 1])
            outputs.append(None if out is None else out[0, :, 0].clone())
            print(f"step {i} text {int(inputs[-1][0]) if i else -1}", file=sys.stderr, flush=True)

    steps = len(inputs)
    np.stack([t.numpy() for t in inputs]).astype("<i4").tofile(os.path.join(args.out, "lm_inputs.i32"))  # [steps, 17]
    torch.stack(hiddens).numpy().astype("<f4").tofile(os.path.join(args.out, "lm_hidden.f32"))  # [steps, 4096]
    torch.stack(text_logits).numpy().astype("<f4").tofile(os.path.join(args.out, "lm_text_logits.f32"))  # [steps, 32000]
    torch.stack(dep_logits).numpy().astype("<f4").tofile(os.path.join(args.out, "lm_depth_logits.f32"))  # [steps * 8, 2048]
    # The generated tokens of each step: text, then the 8 audio codebooks (undelayed as LMGen returns them, from step 1 on).
    gen_text = [int(t.argmax()) for t in text_logits]
    gen_audio = [int(l.argmax()) for l in dep_logits]
    np.array(gen_text, "<i4").tofile(os.path.join(args.out, "lm_text_tokens.i32"))
    np.array(gen_audio, "<i4").reshape(steps, 8).tofile(os.path.join(args.out, "lm_audio_tokens.i32"))
    returned = np.stack([o.numpy() if o is not None else np.full(9, -2) for o in outputs]).astype("<i4")
    returned.tofile(os.path.join(args.out, "lm_outputs.i32"))  # [steps, 9] LMGen.step's output (-2 before the first)
    from sentencepiece import SentencePieceProcessor

    sp = SentencePieceProcessor(model_file=os.path.join(args.model, loaders.TEXT_TOKENIZER_NAME))
    words = [sp.id_to_piece(t) for t in gen_text if t not in (0, 3)]
    meta = {
        "frames": args.frames, "steps": steps, "frame_samples": frame, "sample_rate": rate, "text_card": lm.text_card,
        "card": lm.card, "delays": list(lm.delays), "text": sp.decode([t for t in gen_text if t not in (0, 3) and t < lm.text_card]),
        "pieces": words, "wav": os.path.basename(args.wav),
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta)[:2000], file=sys.stderr)


if __name__ == "__main__":
    main()
