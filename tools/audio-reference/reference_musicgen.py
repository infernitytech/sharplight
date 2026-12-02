"""MusicGen reference (transformers MusicgenForConditionalGeneration, CPU, greedy with classifier-free guidance 3): prompt ids, T5 states, codes and audio.
Usage: reference_musicgen.py [musicgen-small|musicgen-medium|musicgen-large|musicgen-stereo-small|...] [prompt] (default small; the files of other models than small are
prefixed with the model name). A prompt other than the default is written to <prefix>_prompt.txt, which MusicGenTests uses: pick one whose greedy path has no
near-tie of the guided logits (stereo-small's default prompt has one of 4e-4 at frame 27, which float rounding flips). Stereo models: the codes are written in the decoder's order (left and right codebooks alternating), the audio interleaved by
channel (frame-major), as AudioBuffer holds it."""
import sys
import os
ROOT = os.path.expanduser("~/models/audio-models")
REFS = ROOT + "/refs"
os.makedirs(REFS, exist_ok=True)
NAME = sys.argv[1] if len(sys.argv) > 1 else 'musicgen-small'
PREFIX = 'musicgen' if NAME == 'musicgen-small' else NAME
import numpy as np, torch
from transformers import MusicgenForConditionalGeneration, AutoTokenizer
torch.set_num_threads(int(os.environ.get("THREADS", "4")))
m = MusicgenForConditionalGeneration.from_pretrained(ROOT + '/' + NAME, dtype=torch.float32).eval()
tok = AutoTokenizer.from_pretrained(ROOT + '/' + NAME)
prompt = sys.argv[2] if len(sys.argv) > 2 else "80s pop track with bassy drums and synth"
if len(sys.argv) > 2:
    open(REFS + '/' + PREFIX + '_prompt.txt', 'w').write(prompt)
t = tok([prompt], return_tensors='pt', padding=True)
t['input_ids'][0].numpy().astype('<i4').tofile(REFS + '/' + PREFIX + '_ids.i32')
steps = 60
with torch.no_grad():
    enc = m.text_encoder(**t).last_hidden_state
    enc[0].numpy().astype('<f4').tofile(REFS + '/' + PREFIX + '_t5.f32')
    captured = []
    original = m.audio_encoder.decode
    def capture(audio_codes, *a, **k):
        captured.append(audio_codes.clone())
        return original(audio_codes, *a, **k)
    m.audio_encoder.decode = capture
    out = m.generate(**t, do_sample=False, guidance_scale=3.0, max_new_tokens=steps)
    audio = out
    audio = audio.sequences if hasattr(audio, 'sequences') else audio
    print('audio', audio.shape)
    audio[0].T.contiguous().numpy().astype('<f4').tofile(REFS + '/' + PREFIX + '_audio.f32')
    # stereo: decode(left = codebooks 0, 2, ...) then decode(right = 1, 3, ...); interleave them back into the decoder's order
    codes = captured[0] if len(captured) == 1 else torch.stack(captured, dim=3).flatten(2, 3)
    print('codes', codes.shape)
    codes.reshape(-1, codes.shape[-1]).numpy().astype('<i4').tofile(REFS + '/' + PREFIX + '_codes.i32')
    print(codes.reshape(-1, codes.shape[-1])[:, :10])
