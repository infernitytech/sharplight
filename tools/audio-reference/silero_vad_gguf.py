"""Writes Silero VAD as GGUF (#2873) in the schema of transcribe.cpp's published files (handy-computer/silero-vad-v6.2-gguf), which Sharplight's GGUF
importer reads (SileroVadGgufMapping): general.architecture "silero_vad", the geometry under stt.* keys, the 16 kHz weights as frontend.stft_basis
[2 * bins, n_fft], enc.{i}.conv.weight / .bias, lstm.*, head.weight [hidden] and head.bias, all f32. whisper.cpp ships Silero only in its legacy ggml
container (ggml-silero-v*.bin, which Sharplight reads too).

Usage: python tools/audio-reference/silero_vad_gguf.py <silero_vad*.onnx | ggml-silero-v*.bin> <out.gguf>
Needs onnx, numpy and gguf (pip install gguf). Any ONNX form of silero-vad 5.x / 6.x works (the 16 kHz op15 export or the 8 / 16 kHz export).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reference_silero_stream import read_ggml, tensors_16k  # noqa: E402

import gguf  # noqa: E402

NAMES = {"stft.forward_basis_buffer": "frontend.stft_basis", "decoder.rnn.weight_ih": "lstm.weight_ih", "decoder.rnn.weight_hh": "lstm.weight_hh",
         "decoder.rnn.bias_ih": "lstm.bias_ih", "decoder.rnn.bias_hh": "lstm.bias_hh", "decoder.decoder.2.weight": "head.weight",
         "decoder.decoder.2.bias": "head.bias"}


def gguf_tensors(weights):
    out = {}
    for name, value in weights.items():
        if name in NAMES:
            out[NAMES[name]] = value
        elif name.startswith("encoder.") and ".reparam_conv." in name:
            out[name.replace(".reparam_conv.", ".conv.").replace("encoder.", "enc.")] = value
    basis = out["frontend.stft_basis"]
    out["frontend.stft_basis"] = basis.reshape(basis.shape[0], basis.shape[-1])
    out["head.weight"] = out["head.weight"].reshape(-1)
    out["head.bias"] = out["head.bias"].reshape(1)
    return out


def main():
    source, target = sys.argv[1], sys.argv[2]
    tensors = gguf_tensors(read_ggml(source) if source.endswith(".bin") else tensors_16k(source))
    encoders = sorted(k for k in tensors if k.startswith("enc.") and k.endswith(".weight"))
    channels = [tensors[encoders[0]].shape[1]] + [tensors[k].shape[0] for k in encoders]
    writer = gguf.GGUFWriter(target, "silero_vad")
    writer.add_name(os.path.splitext(os.path.basename(source))[0])
    writer.add_file_type(0)
    writer.add_uint32("stt.frontend.sample_rate", 16000)
    writer.add_uint32("stt.frontend.n_fft", tensors["frontend.stft_basis"].shape[1])
    writer.add_uint32("stt.frontend.hop_length", tensors["frontend.stft_basis"].shape[1] // 2)
    writer.add_uint32("stt.vad.frame_samples", 512)
    writer.add_uint32("stt.silero_vad.context_samples", 64)
    writer.add_uint32("stt.silero_vad.reflect_pad", 64)
    writer.add_array("stt.silero_vad.encoder_channels", [int(c) for c in channels])
    writer.add_array("stt.silero_vad.encoder_strides", [1, 2, 2, 1][:len(encoders)])
    writer.add_uint32("stt.silero_vad.lstm_hidden", tensors["lstm.weight_hh"].shape[1])
    for name, value in tensors.items():
        writer.add_tensor(name, np.ascontiguousarray(value, np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(target, {k: v.shape for k, v in tensors.items()})


if __name__ == "__main__":
    main()
