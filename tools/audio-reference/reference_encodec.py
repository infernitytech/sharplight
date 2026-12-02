"""Reference tensors for the audio-model tests: run with the venv of the audio references (transformers, onnxruntime); writes into ~/models/audio-models/refs."""
import os
ROOT = os.path.expanduser("~/models/audio-models")
AUDIO = os.path.expanduser("~/models/audio")
REFS = ROOT + "/refs"
SILERO = os.environ.get("SILERO_VAD_PACKAGE", ROOT + "/silero-vad/silero_vad")
os.makedirs(REFS, exist_ok=True)
import numpy as np, soundfile as sf, torch, sys
from transformers import EncodecModel
torch.set_num_threads(4)
m = EncodecModel.from_pretrained(ROOT + '/encodec_24khz').eval()
a, sr = sf.read(AUDIO + '/jfk.wav', dtype='float32')
if a.ndim > 1: a = a.mean(1)
from scipy.signal import resample_poly
x = torch.from_numpy(resample_poly(a, 24000//__import__('math').gcd(24000,sr), sr//__import__('math').gcd(24000,sr)).astype('float32'))
n = (x.shape[0] // 320) * 320
x = x[:min(n, 320*750)]  # <= 10 s
x.numpy().astype('<f4').tofile(REFS + '/encodec_in.f32')
with torch.no_grad():
    for bw in (6.0, 24.0):
        out = m.encode(x[None, None, :], bandwidth=bw)
        codes = out.audio_codes[0, 0]  # [Q, T]
        print(bw, codes.shape)
        codes.numpy().astype('<i4').tofile(f'{REFS}/encodec_codes_{int(bw)}.i32')
        dec = m.decode(out.audio_codes, out.audio_scales)[0][0, 0]
        dec.numpy().astype('<f4').tofile(f'{REFS}/encodec_dec_{int(bw)}.f32')
        print(dec.shape, dec.abs().max())

# EnCodec 48 kHz (#864): stereo, 1 s chunks with 1 % overlap, per-chunk RMS scales. A synthetic stereo clip from jfk.wav (left: the speech; right: the
# speech 7 ms later and quieter plus a 440 Hz tone) of 5 strides + 40 frames, so the last chunk is a whole number of frames (12800 samples) and no
# convolution needs extra padding. Files: encodec48_in.f32 (interleaved [T, 2]), encodec48_codes_{bw}.i32 ([Q, frames] codebook-major, the chunks'
# frames concatenated, the last chunk's padding dropped), encodec48_scales_{bw}.f32 (one per chunk), encodec48_dec_{bw}.f32 (interleaved [T, 2]).
m48 = EncodecModel.from_pretrained(ROOT + '/encodec_48khz').eval()
stride48 = m48.config.chunk_stride
n48 = 5 * stride48 + 40 * 320
left = resample_poly(a, 48000 // __import__('math').gcd(48000, sr), sr // __import__('math').gcd(48000, sr)).astype('float32')
assert left.shape[0] >= n48 + 336
t = np.arange(n48) / 48000.0
stereo = np.stack([left[:n48], 0.6 * left[:n48][np.maximum(np.arange(n48) - 336, 0)] * (np.arange(n48) >= 336) + 0.05 * np.sin(2 * np.pi * 440 * t)], 1).astype('float32')
stereo.astype('<f4').tofile(REFS + '/encodec48_in.f32')
x48 = torch.from_numpy(stereo.T.copy())[None]  # [1, 2, T]
with torch.no_grad():
    for bw in (3.0, 6.0, 24.0):
        out = m48.encode(x48, bandwidth=bw)
        pad = out.last_frame_pad_length
        frames = [out.audio_codes[i, 0] for i in range(out.audio_codes.shape[0])]  # [Q, 150] each
        if pad > 0:
            frames[-1] = frames[-1][:, :-pad]
        codes = torch.cat(frames, 1)
        print('48k', bw, codes.shape, 'chunks', len(frames), 'pad', pad)
        codes.numpy().astype('<i4').tofile(f'{REFS}/encodec48_codes_{int(bw)}.i32')
        scales = torch.stack([s.reshape(()) for s in out.audio_scales]).numpy().astype('<f4')
        scales.tofile(f'{REFS}/encodec48_scales_{int(bw)}.f32')
        dec = m48.decode(out.audio_codes, out.audio_scales, last_frame_pad_length=pad)[0][0]  # [2, T]
        print(dec.shape, dec.abs().max(), scales)
        dec.numpy().T.astype('<f4').tofile(f'{REFS}/encodec48_dec_{int(bw)}.f32')

# Short 48 kHz clips (#864 review): one chunk of 3 frames (the frame-rate convolutions' reflect padding of 3 is not shorter than the signal, so
# _pad1d first extends it by zeros) and one of 4 frames. Files encodec48_short{frames}_{codes.i32,scales.f32,dec.f32}, input = the first samples of
# encodec48_in.f32, 6 kbps.
with torch.no_grad():
    for nf in (3, 4):
        xs = x48[..., : nf * 320]
        out = m48.encode(xs, bandwidth=6.0)
        assert out.audio_codes.shape[0] == 1 and out.last_frame_pad_length == 0, (out.audio_codes.shape, out.last_frame_pad_length)
        out.audio_codes[0, 0].numpy().astype('<i4').tofile(f'{REFS}/encodec48_short{nf}_codes.i32')
        torch.stack([s.reshape(()) for s in out.audio_scales]).numpy().astype('<f4').tofile(f'{REFS}/encodec48_short{nf}_scales.f32')
        dec = m48.decode(out.audio_codes, out.audio_scales)[0][0]
        print('48k short', nf, out.audio_codes.shape, dec.shape)
        dec.numpy().T.astype('<f4').tofile(f'{REFS}/encodec48_short{nf}_dec.f32')
