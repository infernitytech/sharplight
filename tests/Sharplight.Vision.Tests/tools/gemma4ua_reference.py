"""Float64 reference of the encoder-free Gemma 4 unified audio tower (mmproj audio projector type gemma4ua, issue #882) on the mmproj's own weights.

Follows llama.cpp's mtmd_audio_preprocessor_gemma4ua and mtmd_graph_gemma4ua (tools/mtmd/models/gemma4ua.cpp): the 16 kHz mono waveform cut into
640-sample frames (the last one zero-padded), each frame through a weightless RMS norm (eps 1e-6) and mm.a.input_projection: one row per frame.

Usage: python gemma4ua_reference.py <mmproj.gguf> <audio.wav> <out.bin>
The WAV must already be 16 kHz mono (16-bit PCM or float32). Writes int32 rows, int32 width, then rows x width float32 (the layout of
mtmd_image_embeddings.c). Needs numpy and the gguf package (PYTHONPATH=<llama.cpp>/gguf-py).
"""
import struct
import sys

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize


def read_wav(path):
    data = open(path, "rb").read()
    fmt = data.index(b"fmt ")
    tag, channels, rate = struct.unpack("<HHI", data[fmt + 8:fmt + 16])
    bits = struct.unpack("<H", data[fmt + 22:fmt + 24])[0]
    if channels != 1 or rate != 16000:
        raise SystemExit(f"{path}: {channels} channels at {rate} Hz; resample to 16 kHz mono first")
    at = data.index(b"data")
    size = struct.unpack("<I", data[at + 4:at + 8])[0]
    raw = data[at + 8:at + 8 + size]
    if tag == 3 and bits == 32:
        return np.frombuffer(raw, dtype="<f4").astype(np.float64)
    if tag == 1 and bits == 16:
        return np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    raise SystemExit(f"{path}: unsupported WAV format {tag} / {bits} bits")


def main():
    mmproj, wav, out = sys.argv[1:4]
    t = next(t for t in GGUFReader(mmproj).tensors if t.name == "mm.a.input_projection.weight")
    w = dequantize(t.data, t.tensor_type).reshape(-1, 640).astype(np.float64)   # [out, 640]
    x = read_wav(wav)
    rows = (len(x) + 639) // 640
    frames = np.zeros(rows * 640)
    frames[:len(x)] = x
    frames = frames.reshape(rows, 640)
    frames /= np.sqrt((frames * frames).mean(axis=1, keepdims=True) + 1e-6)
    emb = (frames @ w.T).astype(np.float32)
    with open(out, "wb") as f:
        f.write(struct.pack("<ii", rows, emb.shape[1]))
        f.write(emb.tobytes())
    print(f"{rows} rows x {emb.shape[1]}")


if __name__ == "__main__":
    main()
