"""Live transcription, speech conversations and video chat parts (#2045). Each test skips when its model is missing."""

from __future__ import annotations

import threading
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
def recording() -> sharplight.Audio:
    return sharplight.read_wav(model_path("SHARPLIGHT_TEST_SPEECH_WAV", MODELS / "audio" / "jfk.wav"))


def test_live_transcription_with_a_callback(recognizer: sharplight.Model, recording: sharplight.Audio) -> None:
    updates: list[sharplight.TranscriptUpdate] = []
    with recognizer.transcribe_live(language="en", update_interval_ms=500, on_update=updates.append) as live:
        step = recording.sample_rate // 2  # half-second pushes, faster than real time
        for start in range(0, len(recording.samples), step):
            live.push(recording.samples[start : start + step], recording.sample_rate)
    assert live.finished and "country" in live.text.lower()
    # The input's end confirms everything: what follows the last final update is at most an empty partial text.
    assert any(u.final for u in updates) and live.text == live.final_text
    last_final = max(i for i, u in enumerate(updates) if u.final)
    assert all(u.text == "" for u in updates[last_final + 1 :])
    assert "".join(u.text for u in updates if u.final) == live.text
    assert all(u.end_ms >= u.start_ms and u.received_ms > 0 for u in updates)
    with pytest.raises(TypeError):
        iter(live)  # the updates went to the callback


def test_live_transcription_iterated(recognizer: sharplight.Model, recording: sharplight.Audio) -> None:
    live = recognizer.transcribe_live(language="en", partials=False)
    received: list[sharplight.TranscriptUpdate] = []
    consumer = threading.Thread(target=lambda: received.extend(live))
    consumer.start()
    live.push(recording)
    text = live.finish()
    consumer.join(timeout=60)
    assert not consumer.is_alive() and "country" in text.lower()
    assert received and all(u.kind == sharplight.TranscriptKind.FINAL for u in received)
    assert "".join(u.text for u in received) == text and live.poll() == []
    live.finish()  # nothing to do the second time
    with pytest.raises(ValueError):
        live.push(recording)


def test_live_transcription_callback_error_cancels(recognizer: sharplight.Model, recording: sharplight.Audio) -> None:
    def fail(update: sharplight.TranscriptUpdate) -> None:
        raise RuntimeError("stop here")

    live = recognizer.transcribe_live(language="en", on_update=fail, update_interval_ms=200)
    with pytest.raises(RuntimeError, match="stop here"):
        live.push(recording)
        live.finish()
    live.finish()
    # The model takes the next transcription: the failed one was released.
    with recognizer.transcribe_live(language="en") as again:
        again.push(recording)
    assert "country" in again.text.lower()


def test_live_transcription_cancelled(recognizer: sharplight.Model, recording: sharplight.Audio) -> None:
    with sharplight.Cancellation() as cancellation:
        live = recognizer.transcribe_live(language="en", cancellation=cancellation)
        live.push(recording)
        cancellation.cancel()
        with pytest.raises(sharplight.CancelledError):
            live.finish()


def test_video_chat_part(engine: sharplight.Engine, device: str) -> None:
    numpy = pytest.importorskip("numpy")
    path = model_path("SHARPLIGHT_TEST_VIDEO_CHAT_MODEL", MODELS / "slm" / "tiny-random-qwen2_5-omni.slm")
    with engine.load_model(path, device=device, context_length=2048) as model:
        frames = [numpy.full((56, 56, 3), 40 * i, numpy.uint8) for i in range(4)]
        plain = model.chat("Describe the video.", max_tokens=4, temperature=0)
        video = model.chat(
            [{"role": "user", "content": [{"type": "video", "frames": frames, "fps": 2.0}, {"type": "text", "text": "Describe the video."}]}],
            max_tokens=4,
            temperature=0,
        )
        assert video.prompt_tokens > plain.prompt_tokens + 8 and video.generated_tokens > 0
        dict_frames = [{"width": 56, "height": 56, "pixels": f.tobytes(), "format": "rgb"} for f in frames]
        same = model.chat(
            [{"role": "user", "content": [{"type": "video", "frames": dict_frames, "fps": 2.0}, {"type": "text", "text": "Describe the video."}]}],
            max_tokens=4,
            temperature=0,
        )
        assert same.prompt_tokens == video.prompt_tokens and same.text == video.text
        with pytest.raises(ValueError, match="fps"):
            model.chat([{"role": "user", "content": [{"type": "video", "frames": frames}]}])


def test_speech_conversation(engine: sharplight.Engine, device: str, recording: sharplight.Audio) -> None:
    # Default: the random-weight tiny Qwen2.5-Omni with its talker and token2wav (a chat model with its own voice; turn-based). Its
    # random reply does not end on its own, so each conversation is cancelled after a few audio chunks.
    path = model_path("SHARPLIGHT_TEST_SPEAKING_MODEL", MODELS / "slm" / "tiny-random-qwen2_5-omni-speech.slm")
    with engine.load_model(path, device=device, context_length=2048) as model:
        conversation = model.converse(seed=1)
        events: list[object] = []

        def consume() -> None:
            for event in conversation:
                events.append(event)
                if sum(isinstance(e, sharplight.Audio) for e in events) == 3:
                    conversation.cancel()

        consumer = threading.Thread(target=consume)
        consumer.start()
        conversation.push(recording)
        with pytest.raises(sharplight.CancelledError):
            conversation.finish()
        consumer.join(timeout=60)
        assert not consumer.is_alive()
        audio = [e for e in events if isinstance(e, sharplight.Audio)]
        texts = [e for e in events if isinstance(e, sharplight.ConversationText)]
        assert len(audio) >= 3 and texts and "".join(t.text for t in texts) == conversation.text
        assert all(a.sample_rate > 0 and a.frames > 0 for a in audio)
        assert [a.start_ms for a in audio] == sorted(a.start_ms for a in audio)

        # Callbacks, a cancellation of the caller's (cancelled from the callback) and samples instead of an Audio.
        chunks: list[sharplight.Audio] = []
        with sharplight.Cancellation() as cancellation:

            def on_audio(chunk: sharplight.Audio) -> None:
                chunks.append(chunk)
                if len(chunks) == 2:
                    cancellation.cancel()

            again = model.converse(seed=1, on_audio=on_audio, cancellation=cancellation)
            again.push(recording.samples, recording.sample_rate, recording.channels)
            with pytest.raises(sharplight.CancelledError):
                again.finish()
        assert [c.frames for c in chunks] == [a.frames for a in audio[:2]]  # same seed, same reply
        assert again.text.startswith(texts[0].text)
        with pytest.raises(TypeError):
            again.poll()


def test_speech_conversation_callback_error(engine: sharplight.Engine, device: str, recording: sharplight.Audio) -> None:
    path = model_path("SHARPLIGHT_TEST_SPEAKING_MODEL", MODELS / "slm" / "tiny-random-qwen2_5-omni-speech.slm")
    with engine.load_model(path, device=device, context_length=2048) as model:

        def fail(_text: sharplight.ConversationText) -> None:
            raise KeyError("from on_text")

        with pytest.raises(KeyError, match="from on_text"):  # finish() at the end of the block raises it
            with model.converse(on_text=fail) as conversation:
                conversation.push(recording)
        assert conversation.finished
        conversation.finish()  # released: nothing to do
