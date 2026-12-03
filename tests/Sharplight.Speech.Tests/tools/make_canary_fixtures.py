"""Writes the reference fixtures of the Canary tests: NeMo's prompt and greedy ids, transformers' encoder output.

Usage (in a venv with nemo_toolkit[asr] 3.0, transformers >= 5.25, torch and soundfile):
    python make_canary_fixtures.py <checkpoint dir> <model .nemo> <fixture.json> <wav> [<wav> ...]

Per recording (keyed by the file name without extension) the fixture holds every 97th value of the transformers encoder output
[rows, hidden] (the Hugging Face import's channel order), NeMo's decoder prompt (English, punctuation: the canary2 template, which starts
with the piece "▁" that transformers' `apply_transcription_request` leaves out, #1100) and NeMo's greedy ids (`EncDecMultiTaskModel.transcribe`,
prompt + text tokens + end of text) with their text. The prompt is captured from the decoder's embedding input. As a cross-check,
transformers' `generate` with NeMo's prompt as `decoder_input_ids` must give the same ids. The whole recording is one input.
"""
import json
import os
import sys

import soundfile as sf
import torch
from nemo.collections.asr.models import EncDecMultiTaskModel
from transformers import AutoProcessor, CanaryForConditionalGeneration

STRIDE = 97
END = 3  # <|endoftext|>


def sample(tensor: torch.Tensor) -> dict:
    flat = tensor.flatten().double()
    return {"count": flat.numel(), "rows": tensor.shape[0], "stride": STRIDE, "values": [round(v, 6) for v in flat[::STRIDE].tolist()]}


def main(model_dir: str, nemo_path: str, out: str, wavs: list[str]) -> None:
    processor = AutoProcessor.from_pretrained(model_dir)
    model = CanaryForConditionalGeneration.from_pretrained(model_dir, torch_dtype=torch.float32).eval()
    nemo = EncDecMultiTaskModel.restore_from(nemo_path, map_location="cpu").eval()
    prompts = []
    embedding = nemo.transf_decoder._embedding
    forward = embedding.forward

    def capture(input_ids, *args, **kwargs):  # NeMo calls forward() directly, so a module hook does not see it
        prompts.append(input_ids[0].tolist())
        return forward(input_ids, *args, **kwargs)

    embedding.forward = capture
    fixture = {}
    for wav in wavs:
        audio, rate = sf.read(wav, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        assert rate == 16000, rate
        prompts.clear()
        hypothesis = nemo.transcribe([wav], source_lang="en", target_lang="en", pnc="yes", batch_size=1, return_hypotheses=True)[0]
        nemo.eval()  # transcribe() leaves the modules in training mode
        prompt = prompts[0]
        text_ids = [int(t) for t in hypothesis.y_sequence]
        ids = prompt + [t for t in text_ids if t != END] + [END]

        inputs = processor.apply_transcription_request(audio, source_language="en")
        frames = int(inputs["attention_mask"].sum())
        with torch.no_grad():
            encoded = model.model.encoder(inputs["input_features"][:, :frames]).last_hidden_state[0]
            inputs["decoder_input_ids"] = torch.tensor([prompt])
            inputs.pop("decoder_attention_mask", None)
            # generate() puts decoder_start_token_id (7) first unless the prompt starts with it
            transformers_ids = model.generate(**inputs, decoder_start_token_id=prompt[0], max_new_tokens=256)[0].tolist()
        name = os.path.splitext(os.path.basename(wav))[0]
        if transformers_ids != ids:
            print(f"{name}: transformers with NeMo's prompt differs:\n  nemo         {ids}\n  transformers {transformers_ids}", file=sys.stderr)
        fixture[name] = {
            "encoder": sample(encoded),
            "prompt": prompt,
            "ids": ids,
            "text": hypothesis.text,
        }
        print(f"{name}: {prompt} {hypothesis.text}")
    with open(out, "w") as f:
        json.dump(fixture, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
