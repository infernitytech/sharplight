"""Silero VAD streaming references for #2873: the reference streaming loop of silero-vad (OnnxWrapper: 512-sample frames, 64 context samples carried
from frame to frame, the LSTM state carried, the last frame zero-padded) over onnxruntime, for every Silero form the importer reads.

Run with a venv holding onnxruntime, onnx and numpy (python -I tools/audio-reference/reference_silero_stream.py). Expects in
~/models/audio-models/silero-vad/ (docs/notes/speech.md):
  silero_vad_16k_op15.onnx        silero-vad 6.3 wheel, the 16 kHz op15 export
  v6.3/silero_vad.onnx            silero-vad 6.3 wheel, the 8 / 16 kHz export (weights in If branches)
  v5.1.2/silero_vad.onnx          silero-vad 5.1.2 wheel, the 8 / 16 kHz export (weights in Constant nodes of If branches)
  ggml-silero-v5.1.2.bin, ggml-silero-v6.2.0.bin   whisper.cpp's converted models (huggingface.co/ggml-org/whisper-vad)
  silero-vad-v6.3.gguf            tools/audio-reference/silero_vad_gguf.py silero_vad_16k_op15.onnx silero-vad-v6.3.gguf (f32, so the op15 reference holds)
  silero-vad-v6.2-F32.gguf        transcribe.cpp's file (huggingface.co/handy-computer/silero-vad-v6.2-gguf)
Writes refs/silero_stream_<model>_<clip>.f32 (one probability per frame). The ggml and GGUF files have no ONNX graph: their weights (as stored, f16
convolutions in the ggml files) run in the 6.3 op15 graph instead, after the check that the op15 graph with the 5.1.2 export's own weights reproduces that export.
"""
import os
import struct
import sys
import wave

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

ROOT = os.path.expanduser("~/models/audio-models")
SILERO = ROOT + "/silero-vad"
AUDIO = os.path.expanduser("~/models/audio")
REFS = ROOT + "/refs"
CLIPS = ("jfk", "librispeech-1272-128104-0004")
OP15 = SILERO + "/silero_vad_16k_op15.onnx"


def stream(session, audio):
    names = [i.name for i in session.get_inputs()]
    state = np.zeros((2, 1, 128), np.float32)
    context = np.zeros((1, 64), np.float32)
    out = []
    for start in range(0, len(audio), 512):
        chunk = audio[start:start + 512]
        if len(chunk) < 512:
            chunk = np.pad(chunk, (0, 512 - len(chunk)))
        x = np.concatenate([context, chunk[None]], 1).astype(np.float32)
        feeds = {"input": x, "state": state, "sr": np.array(16000, np.int64)}
        p, state = session.run(None, {k: v for k, v in feeds.items() if k in names})
        context = x[:, -64:]
        out.append(float(np.asarray(p).reshape(-1)[0]))
    return np.array(out, np.float32)


def session(model):
    return ort.InferenceSession(model.SerializeToString() if isinstance(model, onnx.ModelProto) else model, providers=["CPUExecutionProvider"])


def tensors_16k(path):
    """The 16 kHz weights of any ONNX form by their Silero name (initializers and Constant nodes, in subgraphs too)."""
    found = {}

    def walk(graph):
        for t in graph.initializer:
            found[t.name] = numpy_helper.to_array(t)
        for n in graph.node:
            if n.op_type == "Constant" and n.attribute and n.attribute[0].name == "value":
                found[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
            for a in n.attribute:
                if a.g.node:
                    walk(a.g)

    walk(onnx.load(path).graph)
    basis = [k for k, v in found.items() if k.endswith("stft.forward_basis_buffer") and v.shape[-1] == 256]
    assert len(basis) == 1, basis
    prefix = basis[0][:-len("stft.forward_basis_buffer")]
    return {k[len(prefix):]: v for k, v in found.items() if k.startswith(prefix)}


def read_ggml(path):
    """whisper.cpp's Silero file (models/convert-silero-vad-to-ggml.py): magic, model type, version, sizes, then the tensors."""
    data = open(path, "rb").read()
    pos = 0

    def ints(n):
        nonlocal pos
        values = struct.unpack_from(f"<{n}i", data, pos)
        pos += 4 * n
        return values

    assert ints(1)[0] == 0x67676D6C
    (length,) = ints(1)
    assert data[pos:pos + length] == b"silero-16k"
    pos += length
    ints(3 + 2 + 1)
    ints(4 * 3 + 2 + 2)
    tensors = {}
    while pos < len(data):
        dims, name_length, ftype = ints(3)
        shape = list(ints(dims))[::-1]
        name = data[pos:pos + name_length].decode()
        pos += name_length
        dtype = np.float16 if ftype == 1 else np.float32
        count = int(np.prod(shape)) if shape else 1
        tensors[name.removeprefix("_model.")] = np.frombuffer(data, dtype, count, pos).reshape(shape).astype(np.float32)
        pos += count * np.dtype(dtype).itemsize
    return tensors


def read_gguf(path):
    """transcribe.cpp's Silero GGUF (SileroVadGgufMapping) by Silero name."""
    from gguf import GGUFReader
    names = {"frontend.stft_basis": "stft.forward_basis_buffer", "head.weight": "decoder.decoder.2.weight", "head.bias": "decoder.decoder.2.bias"}
    tensors = {}
    for t in GGUFReader(path).tensors:
        name = names.get(t.name) or t.name.replace("lstm.", "decoder.rnn.").replace("enc.", "encoder.").replace(".conv.", ".reparam_conv.")
        tensors[name] = np.array(t.data, np.float32).reshape([int(d) for d in reversed(t.shape)])
    return tensors


def op15_with(weights):
    """The op15 graph with its initializers replaced by <weights> (Silero names without the 'model.' prefix)."""
    model = onnx.load(OP15)
    for t in model.graph.initializer:
        name = t.name.removeprefix("model.")
        if name in weights:
            value = weights[name].reshape(tuple(t.dims)).astype(np.float32)
            t.CopyFrom(numpy_helper.from_array(value, t.name))
    return model


def read_wav(name):
    w = wave.open(f"{AUDIO}/{name}.wav")
    assert w.getframerate() == 16000 and w.getnchannels() == 1
    return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0


def main():
    os.makedirs(REFS, exist_ok=True)
    audio = {clip: read_wav(clip) for clip in CLIPS}
    # The op15 graph runs any Silero 16 kHz weights: with the 5.1.2 export's own weights it gives that export's probabilities.
    v5 = SILERO + "/v5.1.2/silero_vad.onnx"
    for clip in CLIPS:
        worst = np.abs(stream(session(v5), audio[clip]) - stream(session(op15_with(tensors_16k(v5))), audio[clip])).max()
        print(f"op15 graph with the v5.1.2 weights vs the v5.1.2 export, {clip}: {worst:.2e}")
        assert worst < 1e-5

    models = {
        "v6.3-op15": session(OP15),
        "v6.3": session(SILERO + "/v6.3/silero_vad.onnx"),
        "v5.1.2": session(v5),
        "ggml-v5.1.2": session(op15_with(read_ggml(SILERO + "/ggml-silero-v5.1.2.bin"))),
        "ggml-v6.2.0": session(op15_with(read_ggml(SILERO + "/ggml-silero-v6.2.0.bin"))),
        "gguf-v6.2": session(op15_with(read_gguf(SILERO + "/silero-vad-v6.2-F32.gguf"))),
    }
    for key, s in models.items():
        for clip in CLIPS:
            p = stream(s, audio[clip])
            p.astype("<f4").tofile(f"{REFS}/silero_stream_{key}_{clip}.f32")
            print(key, clip, len(p), f"mean {p.mean():.4f}")


if __name__ == "__main__":
    sys.exit(main())
