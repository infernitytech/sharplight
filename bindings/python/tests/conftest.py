"""Fixtures of the library tests.

The library comes from SHARPLIGHT_LIBRARY (a C API package's lib/ folder or the file) or the installed wheel; without one every test
but the layout and WAV tests skips. Models (skipped when missing):

    SHARPLIGHT_TEST_CHAT_MODEL     a small GGUF chat model (default ~/models/gguf/SmolLM2-135M/SmolLM2-135M.Q8_0.gguf; CI: SmolLM2-135M-Instruct
                                   Q8_0); also used as a decoder embedder and reranker
    SHARPLIGHT_TEST_SPEECH_MODEL   a speech recognition GGUF (default ~/models/whisper-gguf/handy-computer/whisper-tiny-Q8_0.gguf)
    SHARPLIGHT_TEST_SPEECH_WAV     a recording of it (default ~/models/audio/jfk.wav; "country" must be in its transcript)
    SHARPLIGHT_TEST_TTS_MODEL      a speech synthesis GGUF and its projector in SHARPLIGHT_TEST_TTS_PROJECTOR (default pocket-tts english f32)
    SHARPLIGHT_TEST_COLBERT_MODEL  multi-vector embedding .slm (default ~/models/slm/answerai-colbert-small-v1.slm)
    SHARPLIGHT_TEST_SPLADE_MODEL   sparse embedding .slm (default ~/models/slm/granite-embedding-30m-sparse.slm)
    SHARPLIGHT_TEST_ZERO_SHOT_MODEL  NLI .slm (default ~/models/slm/nli-deberta-v3-xsmall.slm)
    SHARPLIGHT_TEST_NER_MODEL      token classification .slm with real labels (default ~/models/slm/bert-base-NER.slm, dslim/bert-base-NER)
    SHARPLIGHT_TEST_GLINER_MODEL   entity extraction .slm (default ~/models/slm/tiny-random-gliner.slm)
    SHARPLIGHT_TEST_DECISION_MODEL span scoring / decisions (default ~/models/gguf/tiny-random-vllm-decision2-f32.gguf)
    SHARPLIGHT_TEST_FORECAST_MODEL time series .slm (default ~/models/slm/chronos-bolt-tiny.slm)
    SHARPLIGHT_TEST_VIDEO_CHAT_MODEL  a chat model that takes video (default ~/models/slm/tiny-random-qwen2_5-omni.slm)
    SHARPLIGHT_TEST_SPEAKING_MODEL a chat model with its own voice (default ~/models/slm/tiny-random-qwen2_5-omni-speech.slm)
    SHARPLIGHT_TEST_DEVICE         the device of every model (default cpu)

The ~/models/slm defaults above are the artifact models/text-task-session-slm-issue-2104.tar.gz (extract into ~/models); the Rust tests
(bindings/rust/sharplight/tests) use the same variables and defaults.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

import sharplight
from sharplight import _native

MODELS = Path.home() / "models"


def model_path(variable: str, default: Path) -> Path:
    value = os.environ.get(variable)
    path = Path(value) if value else default
    if not path.exists():
        pytest.skip(f"{variable}: {path} is missing")
    return path


@pytest.fixture(scope="session")
def library() -> None:
    try:
        _native.load_library()
    except OSError as e:
        pytest.skip(f"no Sharplight library (set SHARPLIGHT_LIBRARY): {e}")


@pytest.fixture(scope="session")
def device() -> str:
    return os.environ.get("SHARPLIGHT_TEST_DEVICE", "cpu")


@pytest.fixture(scope="session")
def engine(library: None, tmp_path_factory: pytest.TempPathFactory) -> Iterator[sharplight.Engine]:
    root = os.environ.get("SHARPLIGHT_TEST_STORAGE") or tmp_path_factory.mktemp("storage")
    with sharplight.Engine(root) as engine:
        yield engine


@pytest.fixture(scope="session")
def chat_model_path() -> Path:
    return model_path("SHARPLIGHT_TEST_CHAT_MODEL", MODELS / "gguf" / "SmolLM2-135M" / "SmolLM2-135M.Q8_0.gguf")


@pytest.fixture(scope="session")
def chat_model(engine: sharplight.Engine, chat_model_path: Path, device: str) -> Iterator[sharplight.Model]:
    with engine.load_model(chat_model_path, device=device, context_length=512, slots=2) as model:
        yield model
