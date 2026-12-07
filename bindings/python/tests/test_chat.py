from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

import sharplight


def test_plan_fit(engine: sharplight.Engine, chat_model_path: Path) -> None:
    fit = engine.plan_fit(chat_model_path, device="cpu", context_length=512)
    assert fit.verdict == sharplight.FitVerdict.FITS and fit.loads_as_configured and fit.weight_bytes > 0
    assert fit.device_id == "cpu:0"


def test_load_reports_progress(engine: sharplight.Engine, chat_model_path: Path, device: str) -> None:
    reports: list[sharplight.Progress] = []
    with engine.load_model(chat_model_path, device=device, context_length=256, progress=reports.append) as model:
        assert model.loaded
        assert model.task_info.task == "chat"
        assert model.load_statistics.device_count >= 1
    assert reports and reports[-1].phase == sharplight.Phase.READY


def test_exception_in_progress_cancels_the_load(engine: sharplight.Engine, chat_model_path: Path, device: str) -> None:
    def fail(_: sharplight.Progress) -> None:
        raise KeyError("stop")

    model = engine.create_model(chat_model_path, device=device, context_length=256)
    with pytest.raises(KeyError):
        model.load(progress=fail)
    assert not model.loaded
    model.close()


def test_chat(chat_model: sharplight.Model) -> None:
    result = chat_model.chat(
        [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "What is the capital of France?"}],
        max_tokens=16,
        temperature=0,
    )
    assert result.text and result.generated_tokens > 0 and result.prompt_tokens > 0
    assert result.finish_reason in (sharplight.FinishReason.STOP, sharplight.FinishReason.LENGTH)
    again = chat_model.chat(
        [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "What is the capital of France?"}],
        max_tokens=16,
        temperature=0,
    )
    assert again.text == result.text


def test_on_text_pieces_make_the_text(chat_model: sharplight.Model) -> None:
    pieces: list[str] = []
    result = chat_model.chat("Count from one to five.", max_tokens=12, temperature=0, on_text=pieces.append)
    assert pieces and "".join(pieces) == result.text


def test_stream(chat_model: sharplight.Model) -> None:
    stream = chat_model.stream("Tell me about the sea.", max_tokens=12, temperature=0)
    pieces = list(stream)
    assert stream.result is not None and "".join(pieces) == stream.result.text and stream.result.generated_tokens == 12


def test_breaking_out_of_a_stream_cancels_it(chat_model: sharplight.Model) -> None:
    with chat_model.stream("Write a long story.", max_tokens=500, temperature=0) as stream:
        for _ in stream:
            break
    assert stream.result is None
    assert chat_model.info.active_requests == 0


def test_exception_in_on_text_is_raised(chat_model: sharplight.Model) -> None:
    def fail(_: str) -> None:
        raise RuntimeError("enough")

    with pytest.raises(RuntimeError, match="enough"):
        chat_model.chat("Write a long story.", max_tokens=500, on_text=fail)


def test_cancellation_from_another_thread(chat_model: sharplight.Model) -> None:
    with sharplight.Cancellation() as cancellation:
        started = threading.Event()
        timer = threading.Thread(target=lambda: (started.wait(30), cancellation.cancel()))
        timer.start()
        with pytest.raises(sharplight.CancelledError):
            chat_model.chat("Write a long story.", max_tokens=2000, cancellation=cancellation, on_text=lambda _: started.set())
        timer.join()


def test_json_schema(chat_model: sharplight.Model) -> None:
    schema = {
        "type": "object",
        "properties": {"city": {"type": "string"}, "population": {"type": "integer"}},
        "required": ["city", "population"],
    }
    result = chat_model.chat("Name a city.", json_schema=schema, max_tokens=64, temperature=0)
    if result.finish_reason == sharplight.FinishReason.STOP:
        value = json.loads(result.text)
        assert isinstance(value["city"], str) and isinstance(value["population"], int)
    else:
        assert result.text.startswith("{")


def test_stop_strings_and_seed(chat_model: sharplight.Model) -> None:
    first = chat_model.chat("Say something.", max_tokens=16, seed=7, temperature=0.8)
    second = chat_model.chat("Say something.", max_tokens=16, seed=7, temperature=0.8)
    assert first.text == second.text
    stopped = chat_model.chat("List: a, b, c, d", max_tokens=32, temperature=0, stop=[","])
    assert "," not in stopped.text


def test_concurrent_requests(chat_model: sharplight.Model) -> None:
    results: list[str] = []
    errors: list[BaseException] = []

    def ask(i: int) -> None:
        try:
            results.append(chat_model.chat(f"Number {i}:", max_tokens=8, temperature=0).text)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=ask, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(results) == 4


def test_request_on_an_unloaded_model_is_an_invalid_state(engine: sharplight.Engine, chat_model_path: Path) -> None:
    with engine.create_model(chat_model_path, device="cpu") as model:
        with pytest.raises(sharplight.InvalidStateError):
            model.chat("Hi")


def test_warm_up(chat_model: sharplight.Model) -> None:
    system = {"role": "system", "content": "You answer questions about geography. " * 8}
    warm = chat_model.warm_up([system])
    assert warm.text == "" and warm.prompt_tokens > 0
    # The open engine's sequential sessions may or may not reuse the prefix (the cross-request prefix cache is Sharplight Server's).
    result = chat_model.chat([system, "Where is Lyon?"], max_tokens=4, temperature=0)
    assert result.text
