"""Word-timestamp references of the original Whisper (openai-whisper's timing.py) for WhisperWordTimestampTests.

Usage: python make_whisper_word_fixtures.py <models dir> <out dir> [model ...]   (models: whisper-tiny, whisper-tiny.en, whisper-base,
whisper-small; default all four)

Needs a venv with torch (CPU), transformers, soundfile and openai-whisper (68a2a82ba96a: ~/venvs/whisper). The tokens come from
transformers' greedy generate(return_timestamps=True) on the Hugging Face checkpoint in <models dir>/hf/<model> (the engine decodes
token for token like transformers; openai-whisper's own decoding rules differ slightly), cut into segments as openai-whisper's
transcribe does; the words come from openai-whisper's add_word_timestamps on its own checkpoint of the same weights. Clips (one window
each): jfk.wav and librispeech-1272-128104-0004.wav (only its first window's segments: the engine continues at the last word). Writes Fixtures/words.<model>.json and Fixtures/compression-ratios.json (zlib
compression ratios of a few texts, the reference's compression_ratio).
"""
import json
import os
import sys

import soundfile
import torch
import whisper
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
from whisper.timing import add_word_timestamps
from whisper.tokenizer import get_tokenizer
from whisper.utils import compression_ratio

torch.set_num_threads(8)
models_dir, out_dir = sys.argv[1], sys.argv[2]
names = sys.argv[3:] or ["whisper-tiny", "whisper-tiny.en", "whisper-base", "whisper-small"]
clips = {"jfk": "jfk", "librispeech": "librispeech-1272-128104-0004"}

for name in names:
    english = name.endswith(".en")
    language = None if english else "en"
    hf_dir = os.path.join(models_dir, "hf", name)
    processor = WhisperProcessor.from_pretrained(hf_dir)
    hf = WhisperForConditionalGeneration.from_pretrained(hf_dir, torch_dtype=torch.float32).eval()
    model = whisper.load_model(name.removeprefix("whisper-"), device="cpu")
    tokenizer = get_tokenizer(model.is_multilingual, num_languages=model.num_languages, language=language, task="transcribe")
    result = {}
    for clip, file in clips.items():
        audio, rate = soundfile.read(os.path.join(models_dir, "audio", file + ".wav"), dtype="float32")
        assert rate == 16000 and audio.ndim == 1 and len(audio) <= N_SAMPLES
        features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features
        kwargs = {} if english else {"language": "en", "task": "transcribe"}
        with torch.no_grad():
            ids = hf.generate(features, return_timestamps=True, **kwargs)[0].tolist()
        prompt = list(tokenizer.sot_sequence)
        # transformers 5 returns the generated tokens only, earlier versions the prompt too.
        generated = ids[len(prompt):] if ids[: len(prompt)] == prompt else ids
        tokens = [t for t in generated if t < tokenizer.eot or t >= tokenizer.timestamp_begin]
        # One window's decoding: transformers' short-form generate may run on past a timestamp that goes back (a new window in the
        # engine's and the reference's long-form loop); keep the tokens before it.
        last = -1
        for i, t in enumerate(tokens):
            if t >= tokenizer.timestamp_begin:
                if t < last:
                    tokens = tokens[:i]
                    break
                last = t

        # The features of the audio padded to 30 s, as transformers and the engine compute them (openai-whisper pads the log-mel of the
        # recording with zeros instead, which moves the attention a little).
        segment_size = len(audio) // 160
        mel_segment = log_mel_spectrogram(pad_or_trim(torch.from_numpy(audio)), model.dims.n_mels)[:, :N_FRAMES]
        begin = tokenizer.timestamp_begin
        stamps = [t >= begin for t in tokens]
        single_timestamp_ending = stamps[-2:] == [False, True]
        slices = [i + 1 for i in range(len(tokens) - 1) if stamps[i] and stamps[i + 1]]
        segments = []
        if slices:
            if single_timestamp_ending:
                slices.append(len(tokens))
            last = 0
            for current in slices:
                part = tokens[last:current]
                segments.append({"seek": 0, "start": (part[0] - begin) * 0.02, "end": (part[-1] - begin) * 0.02, "tokens": part,
                                 "text": tokenizer.decode([t for t in part if t < tokenizer.eot])})
                last = current
        else:
            times = [t for t in tokens if t >= begin]
            end = (times[-1] - begin) * 0.02 if times and times[-1] != begin else segment_size / 100
            segments.append({"seek": 0, "start": 0.0, "end": end, "tokens": tokens, "text": tokenizer.decode([t for t in tokens if t < tokenizer.eot])})
        add_word_timestamps(segments=segments, model=model, tokenizer=tokenizer, mel=mel_segment, num_frames=segment_size, last_speech_timestamp=0.0)
        result[clip] = [{"start": s["start"], "end": s["end"], "text": s["text"], "tokens": s["tokens"],
                         "words": [{"word": w["word"], "start": w["start"], "end": w["end"], "probability": w["probability"]} for w in s["words"]]}
                        for s in segments]
        print(name, clip, " ".join(f"{w['word']}[{w['start']:.2f}-{w['end']:.2f}]" for s in result[clip] for w in s["words"])[:240])
    with open(os.path.join(out_dir, f"words.{name}.json"), "w") as f:
        json.dump(result, f, ensure_ascii=False)

texts = ["And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.",
         "the the the the the the the the the the the the the the the the the the the the the the",
         "Grüße aus Köln! 日本語のテキスト。", "a"]
with open(os.path.join(out_dir, "compression-ratios.json"), "w") as f:
    json.dump([{"text": t, "ratio": compression_ratio(t)} for t in texts], f, ensure_ascii=False)
