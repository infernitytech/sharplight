"""Writes the reference fixtures of the GigaAM-v3 (conformer encoder, one RNN-T / CTC head) tests.

Usage (in a venv with torch, torchaudio, transformers < 5, omegaconf, hydra-core, sentencepiece and soundfile; CPU, offline):
    CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python make_gigaam_v3_fixtures.py <checkpoint dir> <fixture.json> <wav> [<wav> ...]

The layout is that of make_gigaam_fixtures.py (GigaAM-v4): per recording (keyed by the file name without extension) every 97th value of the
log-mel features [frames, mels] and of the encoder output [rows, hidden] (time-major), and under `e2e` (the checkpoint's only head, whatever
its revision) the greedy ids, the encoder row of each emitted token and the decoded text. The model is loaded through
`AutoModel.from_pretrained(..., trust_remote_code=True)` in float32 (the checkpoint stores f16 weights; they are widened) and the whole
recording is one window: `model.model.prepare_wav` -> `preprocessor` -> `encoder`. v3's decodings return only the text, so the greedy loops
are repeated here step for step (`RNNTGreedyDecoding._greedy_decode`, `CTCGreedyDecoding.decode`) to keep the ids and rows; the script checks
that their text equals the remote code's own `decode`.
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


def rnnt_greedy(decoding, head, encoded: torch.Tensor, length: int):
    x = encoded[0].T.unsqueeze(1)  # [rows, 1, hidden]
    ids, rows = [], []
    state, last = None, None
    for t in range(length):
        f = x[t, :, :].unsqueeze(1)
        emitted = 0
        while emitted < decoding.max_symbols:
            g, hidden = head.decoder.predict(last, state)
            k = head.joint.joint(f, g)[0, 0, 0, :].argmax(0).item()
            if k == decoding.blank_id:
                break
            ids.append(int(k))
            rows.append(t)
            state = hidden
            last = torch.tensor([[k]])
            emitted += 1
    return ids, rows


def ctc_greedy(decoding, head, encoded: torch.Tensor, length: int):
    labels = head(encoder_output=encoded)[0, :length].argmax(dim=-1).tolist()
    ids, rows, previous = [], [], None
    for t, k in enumerate(labels):
        if k != decoding.blank_id and k != previous:
            ids.append(int(k))
            rows.append(t)
        previous = k
    return ids, rows


def main(model_dir: str, out: str, wavs: list[str]) -> None:
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, torch_dtype=torch.float32).eval()
    core = model.model
    ctc = type(core.decoding).__name__ == "CTCGreedyDecoding"
    fixture = {}
    for wav in wavs:
        with torch.inference_mode():
            audio, lengths = core.prepare_wav(wav)
            features, _ = core.preprocessor(audio, lengths)
            encoded, encoded_lengths = core(audio, lengths)
            length = int(encoded_lengths[0])
            ids, rows = (ctc_greedy if ctc else rnnt_greedy)(core.decoding, core.head, encoded, length)
            text = core.decoding.tokenizer.decode(ids)
            reference = core.decoding.decode(core.head, encoded, encoded_lengths)[0]
            assert text == reference, f"{wav}: repeated greedy loop gives {text!r}, the remote code {reference!r}"
            entry = {"features": sample(features[0].T), "encoder": sample(encoded[0].T), "e2e": {"ids": ids, "rows": rows, "text": text}}
        fixture[os.path.splitext(os.path.basename(wav))[0]] = entry
        print(os.path.basename(wav), text)
    with open(out, "w") as f:
        json.dump(fixture, f, ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
