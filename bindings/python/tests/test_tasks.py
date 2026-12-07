from __future__ import annotations

from array import array
from pathlib import Path
from typing import Iterator

import pytest

import sharplight
from conftest import MODELS, model_path


@pytest.fixture(scope="module")
def recognizer(engine: sharplight.Engine, device: str) -> Iterator[sharplight.Model]:
    path = model_path("SHARPLIGHT_TEST_SPEECH_MODEL", MODELS / "whisper-gguf" / "handy-computer" / "whisper-tiny-Q8_0.gguf")
    with engine.load_model(path, task="speech-recognition", device=device) as model:
        yield model


@pytest.fixture(scope="module")
def recording() -> Path:
    return model_path("SHARPLIGHT_TEST_SPEECH_WAV", MODELS / "audio" / "jfk.wav")


def test_transcribe_a_file(recognizer: sharplight.Model, recording: Path) -> None:
    result = recognizer.transcribe(recording, language="en")
    assert "country" in result.text.lower()
    assert result.segments and result.duration_ms > 1000
    assert recognizer.task_info.sample_rate == 16000


def test_transcribe_samples(recognizer: sharplight.Model, recording: Path) -> None:
    audio = sharplight.read_wav(recording)
    assert "country" in recognizer.transcribe(audio.samples, audio.sample_rate, audio.channels).text.lower()
    assert "country" in recognizer.transcribe(list(audio.samples), audio.sample_rate).text.lower()


def test_transcribe_numpy(recognizer: sharplight.Model, recording: Path) -> None:
    numpy = pytest.importorskip("numpy")
    audio = sharplight.read_wav(recording)
    samples = numpy.asarray(audio.samples, dtype=numpy.float64)  # converted to float32
    assert "country" in recognizer.transcribe(samples, audio.sample_rate).text.lower()


def test_embed(engine: sharplight.Engine, chat_model_path: Path, device: str) -> None:
    with engine.load_model(chat_model_path, task="text-embedding", device=device) as model:
        result = model.embed(["The cat sat on the mat.", "A cat was sitting on a mat.", "Stock markets fell sharply."])
        assert len(result) == 3 and result.dimensions == model.task_info.dimensions > 0
        assert len(result.data) == 3 * result.dimensions and all(c > 0 for c in result.token_counts)

        def cosine(a: list[float], b: list[float]) -> float:
            return sum(x * y for x, y in zip(a, b)) / (sum(x * x for x in a) * sum(y * y for y in b)) ** 0.5

        assert cosine(result[0], result[1]) > cosine(result[0], result[2])
        single = model.embed("The cat sat on the mat.")
        assert len(single) == 1 and abs(cosine(single[0], result[0]) - 1) < 1e-3
        with pytest.raises(sharplight.ModelUnsupportedError):
            model.chat("Hi")


def test_rerank(engine: sharplight.Engine, chat_model_path: Path, device: str) -> None:
    with engine.load_model(chat_model_path, task="text-reranking", device=device) as model:
        result = model.rerank("cats", ["The cat sat on the mat.", "Stock markets fell."])
        assert len(result.scores) == 2 and all(0 <= s <= 1 for s in result.scores)
        assert sorted(i for i, _ in result.ranked()) == [0, 1]


def test_speech_synthesis_round_trip(
    engine: sharplight.Engine, recognizer: sharplight.Model, device: str, tmp_path: Path
) -> None:
    path = model_path("SHARPLIGHT_TEST_TTS_MODEL", MODELS / "tts" / "pocket-tts-gguf" / "pocket-tts-english-f32.gguf")
    projector = model_path("SHARPLIGHT_TEST_TTS_PROJECTOR", path.parent / "mmproj-pocket-tts-english-f32.gguf")
    with engine.load_model(path, task="speech-synthesis", projector=projector, device=device) as model:
        chunks: list[sharplight.Audio] = []
        speech = model.synthesize_speech("Hello from Python.", on_audio=chunks.append)
        assert speech.audio.frames > 0 and speech.audio.sample_rate == model.task_info.sample_rate
        assert chunks and array("f", b"".join(c.samples.tobytes() for c in chunks)) == speech.audio.samples
        wav = tmp_path / "hello.wav"
        sharplight.write_wav(wav, speech.audio)
    assert "python" in recognizer.transcribe(wav).text.lower()
