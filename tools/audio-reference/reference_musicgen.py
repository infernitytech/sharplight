"""MusicGen reference (transformers MusicgenForConditionalGeneration, CPU, greedy with classifier-free guidance 3): prompt ids, T5 states, codes and audio.
Usage: reference_musicgen.py [musicgen-small|musicgen-medium|musicgen-large|musicgen-stereo-small|...] [prompt] (default small; the files of other models than small are
prefixed with the model name). A prompt other than the default is written to <prefix>_prompt.txt, which MusicGenTests uses: pick one whose greedy path has no
near-tie of the guided logits (stereo-small's default prompt has one of 4e-4 at frame 27, which float rounding flips). Stereo models: the codes are written in the decoder's order (left and right codebooks alternating), the audio interleaved by
channel (frame-major), as AudioBuffer holds it.
Melody models (musicgen-melody, musicgen-stereo-melody*): conditioned on a fixed synthetic melody too (MELODY below: four 1 s tones with two harmonics at 32 kHz,
written to <prefix>_melody.f32), whose one-hot chroma is written to <prefix>_chroma.f32 [frames, 12]. MusicgenMelodyFeatureExtractor needs torchaudio, which has no
build for current torch: its spectrogram (torchaudio.transforms.Spectrogram, normalized, power 2, centered) is reproduced with torch.stft here.
Every run prints the smallest top-2 margins of the guided logits (near-ties flip greedy codes between engines)."""
import sys
import os
ROOT = os.path.expanduser("~/models/audio-models")
REFS = ROOT + "/refs"
os.makedirs(REFS, exist_ok=True)
NAME = sys.argv[1] if len(sys.argv) > 1 else 'musicgen-small'
PREFIX = 'musicgen' if NAME == 'musicgen-small' else NAME
import numpy as np, torch
from transformers import MusicgenForConditionalGeneration, MusicgenMelodyForConditionalGeneration, AutoTokenizer
torch.set_num_threads(int(os.environ.get("THREADS", "4")))
MELODY = 'melody' in NAME
m = (MusicgenMelodyForConditionalGeneration if MELODY else MusicgenForConditionalGeneration).from_pretrained(ROOT + '/' + NAME, dtype=torch.float32).eval()
tok = AutoTokenizer.from_pretrained(ROOT + '/' + NAME)
prompt = sys.argv[2] if len(sys.argv) > 2 else "80s pop track with bassy drums and synth"
if len(sys.argv) > 2:
    open(REFS + '/' + PREFIX + '_prompt.txt', 'w').write(prompt)
t = tok([prompt], return_tensors='pt', padding=True)
t['input_ids'][0].numpy().astype('<i4').tofile(REFS + '/' + PREFIX + '_ids.i32')
steps = 60
extra = {}
if MELODY:
    from transformers.audio_utils import chroma_filter_bank
    rate, n_fft, hop = 32000, 16384, 4096
    # A synthetic melody: C4, E4, G4, A3 for 1 s each (fundamental + 2 harmonics, short fades).
    melody = []
    for f0 in (261.63, 329.63, 392.00, 220.00):
        n = np.arange(rate)
        tone = sum(a * np.sin(2 * np.pi * f0 * h * n / rate) for h, a in ((1, 0.5), (2, 0.25), (3, 0.125)))
        fade = np.minimum(1, np.minimum(n, rate - 1 - n) / 320.0)
        melody.append(tone * fade)
    melody = np.concatenate(melody).astype(np.float32)
    melody.astype('<f4').tofile(REFS + '/' + PREFIX + '_melody.f32')
    # MusicgenMelodyFeatureExtractor._torch_extract_fbank_features with torchaudio's Spectrogram(normalized=True, power=2, center=True) spelled out.
    wav = torch.from_numpy(melody)[None]
    if wav.shape[-1] < n_fft:
        pad = n_fft - wav.shape[-1]
        wav = torch.nn.functional.pad(wav, (pad // 2, pad // 2 + pad % 2))
    window = torch.hann_window(n_fft)
    spec = torch.stft(wav, n_fft, hop, n_fft, window, center=True, pad_mode='reflect', normalized=False, onesided=True, return_complex=True)
    spec = (spec / window.pow(2.).sum().sqrt()).abs().pow(2)
    filters = torch.from_numpy(chroma_filter_bank(sampling_rate=rate, num_frequency_bins=n_fft, tuning=0, num_chroma=12)).float()
    raw = torch.einsum('cf, ...ft->...ct', filters, spec)
    norm = torch.nn.functional.normalize(raw, p=float('inf'), dim=-2, eps=1e-6).transpose(1, 2)
    idx = norm.argmax(-1, keepdim=True)
    chroma = torch.zeros_like(norm).scatter_(-1, idx, 1)
    srt = norm.sort(-1, descending=True).values
    print('chroma frames', chroma.shape[1], 'bins', idx[0, :, 0].tolist(), 'smallest chroma margin', float((srt[..., 0] - srt[..., 1]).min()))
    chroma[0].numpy().astype('<f4').tofile(REFS + '/' + PREFIX + '_chroma.f32')
    extra['input_features'] = chroma
with torch.no_grad():
    enc = m.text_encoder(**t).last_hidden_state
    enc[0].numpy().astype('<f4').tofile(REFS + '/' + PREFIX + '_t5.f32')
    captured = []
    original = m.audio_encoder.decode
    def capture(audio_codes, *a, **k):
        captured.append(audio_codes.clone())
        return original(audio_codes, *a, **k)
    m.audio_encoder.decode = capture
    out = m.generate(**t, **extra, do_sample=False, guidance_scale=3.0, max_new_tokens=steps, output_scores=True, return_dict_in_generate=True)
    audio = out.audio_values if hasattr(out, 'audio_values') else out.sequences
    k = m.decoder.num_codebooks
    channels = m.decoder.config.audio_channels
    gaps = []
    for step, scores in enumerate(out.scores):
        top = scores.float().topk(2, dim=-1).values
        for q in range(k):
            delay = q // channels
            if step >= delay and step < steps - (k // channels) + delay + 1:
                gaps.append((float(top[q, 0] - top[q, 1]), step - delay, q))
    print('smallest guided top-2 margins (gap, frame, codebook):', sorted(gaps)[:5])
    print('audio', audio.shape)
    audio[0].T.contiguous().numpy().astype('<f4').tofile(REFS + '/' + PREFIX + '_audio.f32')
    # stereo: decode(left = codebooks 0, 2, ...) then decode(right = 1, 3, ...); interleave them back into the decoder's order
    codes = captured[0] if len(captured) == 1 else torch.stack(captured, dim=3).flatten(2, 3)
    print('codes', codes.shape)
    codes.reshape(-1, codes.shape[-1]).numpy().astype('<i4').tofile(REFS + '/' + PREFIX + '_codes.i32')
    print(codes.reshape(-1, codes.shape[-1])[:, :10])
