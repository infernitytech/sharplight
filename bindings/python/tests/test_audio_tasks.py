"""Audio tasks (#2046): voice activity (and its stream, #2878), spoken-language identification (#2875), audio embeddings, separation, codecs, music and audio generation (see task_models.py)."""

from __future__ import annotations

import math
from array import array
from pathlib import Path

import pytest

import sharplight
from conftest import MODELS, model_path
from task_models import PYTHON_TESTS, task_model


@pytest.fixture(scope="module")
def recording() -> Path:
    return model_path("SHARPLIGHT_TEST_SPEECH_WAV", MODELS / "audio" / "jfk.wav")


def _tone(seconds: float = 1.0, rate: int = 16000) -> sharplight.Audio:
    return sharplight.Audio(array("f", (0.3 * math.sin(2 * math.pi * 440 * i / rate) for i in range(int(seconds * rate)))), rate, 1)


def test_detect_voice(engine: sharplight.Engine, device: str, recording: Path) -> None:
    with engine.load_model(task_model("VAD_MODEL", PYTHON_TESTS / "silero.slm"), task="voice-activity", device=device) as model:
        result = model.detect_voice(recording)
        assert len(result) >= 2 and result.duration_ms > 10000 and result.frame_ms > 0
        first = result.segments[0]
        assert 0 <= first.start_ms < first.end_ms and first.start_frame < first.end_frame and 0.5 <= first.probability <= 1
        assert len(result.probabilities) == pytest.approx(result.duration_ms / result.frame_ms, abs=2)
        audio = sharplight.read_wav(recording)
        same = model.detect_voice(audio.samples, audio.sample_rate, audio.channels)
        assert [s.start_frame for s in same] == [s.start_frame for s in result]
        unpadded = model.detect_voice(audio, speech_pad_ms=0)
        assert unpadded.segments[0].start_ms >= first.start_ms
        assert len(model.detect_voice(sharplight.Audio(array("f", bytes(4 * 16000)), 16000, 1))) == 0


_VAD_STREAM = MODELS / "audio-models" / "silero-vad" / "silero-vad-v6.3.gguf"  # artifact refs/silero-vad-issue-2873.tar.gz


def test_voice_activity_stream(engine: sharplight.Engine, device: str, recording: Path) -> None:
    # jfk.wav pushed in uneven pieces gives the whole-buffer detect_voice probabilities (#2878).
    with engine.load_model(task_model("VAD_STREAM_MODEL", _VAD_STREAM), task="voice-activity", device=device) as model:
        audio = sharplight.read_wav(recording)
        assert audio.channels == 1
        expected = list(model.detect_voice(audio).probabilities)
        assert len(expected) > 100
        with model.create_voice_activity_stream(audio.sample_rate) as stream:
            info = stream.info
            assert info.sample_rate == info.detector_sample_rate == audio.sample_rate and info.frame_samples > 0
            assert info.frame_ms == pytest.approx(info.frame_samples * 1000 / info.detector_sample_rate)
            samples = audio.samples
            pieces = [1, 300, 777, 4096, 5003]
            actual: list[float] = []
            position = i = 0
            while position < len(samples):
                count = min(pieces[i % len(pieces)], len(samples) - position)
                needed = stream.frame_count(count)
                piece = stream.push(samples[position : position + count])
                assert len(piece) == needed
                actual.extend(piece)
                position, i = position + count, i + 1
            last = stream.flush()
            assert len(last) <= 2
            actual.extend(last)
            assert actual == pytest.approx(expected, abs=1e-5)
            # Flush started over; reset() drops what was pushed: the same audio again gives the same probabilities.
            stream.push(samples[:1000])
            stream.reset()
            again = list(stream.push(samples)) + list(stream.flush())
            assert again == pytest.approx(expected, abs=1e-5)
            model.unload()
            with pytest.raises(sharplight.InvalidStateError):
                stream.push(samples[:512])
        assert stream.closed
        with pytest.raises(ValueError):
            stream.reset()


def test_codec_round_trip(engine: sharplight.Engine, device: str, recording: Path) -> None:
    with engine.load_model(task_model("CODEC_MODEL", PYTHON_TESTS / "encodec.slm"), task="audio-codec", device=device) as model:
        codes = model.encode_audio(recording, codebooks=4)
        assert codes.codebooks == 4 and codes.frames > 0 and codes.codebook_size > 0 and codes.sample_rate > 0
        assert len(codes.codes) == codes.codebooks * codes.frames
        decoded = model.decode_audio(codes)
        assert decoded.audio.sample_rate == codes.sample_rate and decoded.audio.frames > 0
        mine = sharplight.AudioCodes(array("i", codes.codes), codes.codebooks, codes.frames, codes.scales)
        assert bytes(model.decode_audio(mine).audio.samples) == bytes(decoded.audio.samples)
        with pytest.raises(ValueError):
            model.decode_audio(sharplight.AudioCodes(array("i", [1, 2, 3]), 2, 2))


def test_generate_audio(engine: sharplight.Engine, device: str) -> None:
    path = task_model("AUDIO_GENERATION_MODEL", PYTHON_TESTS / "stable-audio.slm")
    with engine.load_model(path, task="audio-generation", device=device) as model:
        progress: list[sharplight.AudioProgress] = []
        result = model.generate_audio("rain on a roof", duration_ms=500, steps=3, seed=5, on_progress=progress.append)
        assert result.seed == 5 and result.audio.frames > 0 and result.audio.sample_rate > 0
        assert progress and progress[-1].fraction == pytest.approx(1.0)
        again = model.generate_audio("rain on a roof", duration_ms=500, steps=3, seed=5)
        assert bytes(again.audio.samples) == bytes(result.audio.samples)

        def fail(_progress: sharplight.AudioProgress) -> None:
            raise LookupError("stop")

        with pytest.raises(LookupError):
            model.generate_audio("rain", duration_ms=500, steps=3, on_progress=fail)


def test_audio_embeddings(engine: sharplight.Engine, device: str) -> None:
    with engine.load_model(task_model("AUDIO_EMBED_MODEL"), task="audio-embedding", device=device) as model:
        tone = _tone(2.0, 48000)
        audio = model.embed_audio(tone, long_audio="average")
        texts = model.embed_audio_text(["a pure sine tone", "a dog barking"])
        assert len(audio) == 1 and len(texts) == 2 and audio.dimensions == texts.dimensions
        result = model.classify_audio(tone, ["a dog barking", "a beep"], top_k=2)
        assert len(result.labels) == 2 and abs(sum(label.score for label in result.labels) - 1) < 1e-3


_LANGUAGE_ID = MODELS / "audio-models" / "lang-id-voxlingua107-ecapa.slm"


def test_identify_language_checks_its_arguments(engine: sharplight.Engine) -> None:
    # Created, never loaded: the binding refuses these before the native call.
    model = engine.create_model(task_model("LANGUAGE_ID_MODEL", _LANGUAGE_ID), task="spoken-language-identification")
    with pytest.raises(TypeError):
        model.identify_language(_tone(), candidates=[42])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        model.identify_language([0.0] * 16)


def test_identify_language(engine: sharplight.Engine, device: str, recording: Path) -> None:
    path = task_model("LANGUAGE_ID_MODEL", _LANGUAGE_ID)
    french = model_path("SHARPLIGHT_TEST_FRENCH_WAV", MODELS / "audio" / "fleurs-fr-1913-cut.wav")
    with engine.load_model(path, task="spoken-language-identification", device=device) as model:
        result = model.identify_language(recording, top_k=3)
        assert result.language == "en" and len(result) == 3 and result.total_ms > 0
        assert result.languages[0].score > 0.5 and result.languages[0].score >= result.languages[1].score
        everything = model.identify_language(french)
        assert everything.language == "fr" and len(everything) > 100
        restricted = model.identify_language(recording, candidates=["de", "en-US"])
        assert [language.label for language in restricted] == ["en-US", "de"]
        assert sum(language.score for language in restricted) == pytest.approx(1, abs=1e-4)
        with pytest.raises(sharplight.InvalidArgumentError):
            model.identify_language(_tone(), candidates=["klingon"])


def test_separate_audio(engine: sharplight.Engine, device: str) -> None:
    with engine.load_model(task_model("SEPARATION_MODEL"), task="audio-separation", device=device) as model:
        progress: list[sharplight.AudioProgress] = []
        result = model.separate_audio(_tone(1.0, 44100), on_progress=progress.append)
        assert len(result) >= 2 and result[0].name and result[0].audio.frames > 0 and progress
        assert result[result[0].name] is result[0]


def test_generate_music(engine: sharplight.Engine, device: str) -> None:
    with engine.load_model(task_model("MUSIC_MODEL"), task="music-generation", device=device) as model:
        pieces: list[sharplight.Audio] = []
        result = model.generate_music("lo-fi beat", duration_ms=1000, seed=1, on_audio=pieces.append)
        assert result.audio.frames > 0 and pieces
