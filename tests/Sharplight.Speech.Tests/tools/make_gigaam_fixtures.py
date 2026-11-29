"""Writes the reference fixtures of the GigaAM-v4 and GigaAM-Multilingual-v2 (Zapformer encoder, RNN-T / CTC heads) tests.

Usage (in a venv with torch, transformers, omegaconf, sentencepiece and soundfile; CPU, offline):
    CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python make_gigaam_fixtures.py <checkpoint dir> <fixture.json> <wav>[@<language>] [...]

A language-conditioned checkpoint (GigaAM-Multilingual-v2) takes each recording's language tag after an `@` (`jfk.wav@en`, a mix such
as `@ru-en`, `@auto`; without one the release's default, `auto`); the tag is passed to the release's own encoder call (as its
`transcribe(..., language=...)` does) and stored in the entry as `language`. Fixture keys are the file names with the tag
(`jfk@en`), or the bare file name without one.

Per recording (keyed by the file name without extension) the fixture holds every 97th value of the log-mel features [frames, mels]
and of the encoder output [rows, hidden] (both time-major, the model's [batch, channels, time] tensors transposed), and for each
head (`e2e`, `raw`) the greedy ids, the encoder row of each emitted token and the decoded text. The model is loaded through
`AutoModel.from_pretrained(..., trust_remote_code=True)` in float32 and the whole recording is one window (full context, no
streaming): `model.model.prepare_wav` -> `preprocessor` -> `encoder` -> the remote code's own greedy decoding of each head.

No patching of the remote code is needed.
"""
import json
import os
import sys

import torch
from transformers import AutoModel

STRIDE = 97


def sample(tensor: torch.Tensor) -> dict:
    flat = tensor.flatten().double()
    return {"count": flat.numel(), "rows": tensor.shape[0], "stride": STRIDE, "values": [round(v, 6) for v in flat[::STRIDE].tolist()]}


def main(model_dir: str, out: str, wavs: list[str]) -> None:
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, torch_dtype=torch.float32).eval()
    core = model.model
    fixture = {}
    for item in wavs:
        wav, _, language = item.partition("@")
        with torch.inference_mode():
            audio, lengths = core.prepare_wav(wav)
            features, feature_lengths = core.preprocessor(audio, lengths)
            encoded, encoded_lengths = core(audio, lengths, language or None)
            entry = {"features": sample(features[0].T), "encoder": sample(encoded[0].T)}
            if language:
                entry["language"] = language
            for name, head in core.heads.items():
                text, ids, rows = core.decodings[name].decode(head, encoded, encoded_lengths)[0]
                entry[name] = {"ids": ids, "rows": rows, "text": text}
        key = os.path.splitext(os.path.basename(wav))[0]
        fixture[key + ("@" + language if language else "")] = entry
    with open(out, "w") as f:
        json.dump(fixture, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
