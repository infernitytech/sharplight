"""Writes the Hugging Face transformers reference of the Whisper spoken-language identifier (#2877).

Usage (in a venv with torch, transformers and soundfile):
    python make_whisper_language_fixtures.py <checkpoint dir> <fixture.json> <wav>...

For each clip: the probabilities of the language tokens after the start token over the first 30 s window (the softmax over the language
tokens of the decoder step WhisperForConditionalGeneration.detect_language takes the argmax of), keyed by language code, and the language
detect_language picks.
"""
import json
import os
import sys

import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def main(model_dir: str, out: str, wavs: list[str]) -> None:
    processor = WhisperProcessor.from_pretrained(model_dir)
    model = WhisperForConditionalGeneration.from_pretrained(model_dir, torch_dtype=torch.float32).eval()
    config = model.generation_config
    lang_to_id = config.lang_to_id
    codes = [token[2:-2] for token in lang_to_id]
    ids = torch.tensor(list(lang_to_id.values()))
    fixture = {}
    for wav in wavs:
        audio, rate = sf.read(wav, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        assert rate == 16000, rate
        features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features
        with torch.no_grad():
            detected = model.detect_language(features)[0].item()
            start = torch.tensor([[config.decoder_start_token_id]])
            logits = model(input_features=features, decoder_input_ids=start).logits[0, -1]
        probabilities = torch.softmax(logits[ids].double(), dim=-1)
        assert ids[int(probabilities.argmax())].item() == detected, (wav, detected)
        name = os.path.splitext(os.path.basename(wav))[0]
        fixture[name] = {
            "language": codes[int(probabilities.argmax())],
            "probabilities": {code: round(p, 7) for code, p in zip(codes, probabilities.tolist())},
        }
        print(name, fixture[name]["language"], round(float(probabilities.max()), 4))
    with open(out, "w") as f:
        json.dump(fixture, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
