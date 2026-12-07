"""Multi-vector / sparse embeddings, zero-shot and token classification, entities, span scoring, typed decisions, time series and the
output allocator (#2045). Each test skips when its model is missing (SHARPLIGHT_TEST_* in conftest.py)."""

from __future__ import annotations

import math
import os
from array import array
from pathlib import Path
from typing import Iterator

import pytest

import sharplight
from conftest import MODELS, model_path


def _load(engine: sharplight.Engine, variable: str, default: Path, task: str, device: str) -> Iterator[sharplight.Model]:
    with engine.load_model(model_path(variable, default), task=task, device=device) as model:
        yield model


@pytest.fixture(scope="module")
def colbert(engine: sharplight.Engine, device: str) -> Iterator[sharplight.Model]:
    yield from _load(engine, "SHARPLIGHT_TEST_COLBERT_MODEL", MODELS / "slm" / "answerai-colbert-small-v1.slm", "multi-vector-embedding", device)


def test_embed_multi_vector(colbert: sharplight.Model) -> None:
    query = colbert.embed_multi_vector("where do cats sit?", query=True)
    documents = colbert.embed_multi_vector(["The cat sat on the mat.", "Stock markets fell sharply today."], document=True)
    assert len(query) == 1 and len(documents) == 2 and documents.dimensions == query.dimensions > 0
    assert documents.offsets[0] == 0 and documents.rows(0) > 0 and documents.rows(1) > 0
    assert len(documents.data) == documents.offsets[-1] * documents.dimensions == len(documents.token_ids) * documents.dimensions
    assert len(documents[1]) == documents.rows(1) and len(documents[1][0]) == documents.dimensions
    assert query.max_sim(0, documents, 0) > query.max_sim(0, documents, 1)


def test_embed_multi_vector_into_numpy(colbert: sharplight.Model) -> None:
    numpy = pytest.importorskip("numpy")
    texts = ["The cat sat on the mat.", "Stock markets fell."]
    copied = colbert.embed_multi_vector(texts, document=True)
    buffers: list[object] = []

    def allocate(count: int) -> object:
        buffers.append(numpy.empty(count, numpy.float32))
        return buffers[-1]

    placed = colbert.embed_multi_vector(texts, document=True, out=allocate)
    assert len(buffers) == 1 and isinstance(placed.data, memoryview)
    assert numpy.shares_memory(placed.to_numpy(), buffers[0])
    assert numpy.allclose(placed.to_numpy(), copied.to_numpy()) and placed.to_numpy(1).shape == (copied.rows(1), copied.dimensions)


def test_embed_sparse(engine: sharplight.Engine, device: str) -> None:
    for model in _load(engine, "SHARPLIGHT_TEST_SPLADE_MODEL", MODELS / "slm" / "granite-embedding-30m-sparse.slm", "sparse-embedding", device):
        result = model.embed_sparse(["cats sit on mats", "a cat on a mat", "stock markets fell"])
        assert len(result) == 3 and result.vocabulary_size > 1000
        for vector in result:
            assert len(vector) > 0 and list(vector.indices) == sorted(vector.indices) and vector.token_count > 0
            assert all(0 <= i < result.vocabulary_size for i in vector.indices) and all(w != 0 for w in vector.weights)
        assert result[0].dot(result[1]) > result[0].dot(result[2])
        assert all(len(v) <= 8 for v in model.embed_sparse(["cats sit on mats"], max_entries=8))


def test_classify_zero_shot(engine: sharplight.Engine, device: str) -> None:
    for model in _load(engine, "SHARPLIGHT_TEST_ZERO_SHOT_MODEL", MODELS / "slm" / "nli-deberta-v3-xsmall.slm", "zero-shot-classification", device):
        labels = ["technology", "sports", "politics"]
        result = model.classify_zero_shot(["The new phone has a great camera.", "The striker scored twice in the final."], labels)
        assert [t.label for t in result] == ["technology", "sports"]
        assert sorted(s.index for s in result[0].labels) == [0, 1, 2] and abs(sum(s.score for s in result[0].labels) - 1) < 1e-3
        multi = model.classify_zero_shot("The new phone has a great camera.", labels, multi_label=True, hypothesis_template="It is about {}.")
        assert len(multi[0].labels) == 3 and multi[0].label == "technology"


def test_classify_tokens(engine: sharplight.Engine, device: str) -> None:
    for model in _load(engine, "SHARPLIGHT_TEST_NER_MODEL", MODELS / "slm" / "bert-base-NER.slm", "token-classification", device):
        text = "Café owner Angela Merkel visited Paris."  # a non-ASCII character first: offsets are characters, not UTF-8 bytes
        entities = model.classify_tokens(text)[0]
        assert [(e.label, e.text) for e in entities] == [("PER", "Angela Merkel"), ("LOC", "Paris")]
        assert all(text[e.start : e.end] == e.text and 0 < e.score <= 1 for e in entities)
        tokens = model.classify_tokens(text, aggregation="none", ignore_labels=[])[0]
        assert len(tokens) >= len(text.split()) and all(e.token_index >= 0 for e in tokens)
        assert any(e.label == "O" for e in tokens) and any(e.label.startswith("B-") for e in tokens)


def test_extract_entities(engine: sharplight.Engine, device: str) -> None:
    # Default: the random-weight tiny GLiNER, so only the shape of the answer is checked.
    for model in _load(engine, "SHARPLIGHT_TEST_GLINER_MODEL", MODELS / "slm" / "tiny-random-gliner.slm", "entity-extraction", device):
        text = "Café Müller works at Apple in Cupertino."
        entities = model.extract_entities([text, "Nothing here."], ["person", "company"], threshold=0.01)
        assert len(entities) == 2 and entities[0].token_count > 0
        for e in entities[0]:
            assert e.label in ("person", "company") and text[e.start : e.end] == e.text and e.token_index == -1 and e.score > 0.01
        none = model.extract_entities(text, ["person"], threshold=0.999)
        assert len(none[0]) <= len(entities[0])


@pytest.fixture(scope="module")
def decision_model(engine: sharplight.Engine, device: str) -> Iterator[sharplight.Model]:
    yield from _load(engine, "SHARPLIGHT_TEST_DECISION_MODEL", MODELS / "gguf" / "tiny-random-vllm-decision2-f32.gguf", "span-scoring", device)


def test_score_spans(decision_model: sharplight.Model) -> None:
    result = decision_model.score_spans(
        [
            "Context:\nThe app crashes on start.\n\nQuestion:\nWhich team?\nOptions:",
            ("\n<option>\n", "text"),
            ("mobile\n</option>", "option"),
            {"text": "\n<option>\n"},
            {"text": "billing\n</option>", "role": sharplight.SegmentRole.OPTION},
            ("\n\nDecision:", "question", "choice"),
        ]
    )
    assert len(result.scores) == len(result.probabilities) == 2 and result.option_questions == (0, 0)
    assert abs(sum(result.probabilities) - 1) < 1e-4 and len(result.best_options) == 1 and result.token_count > 10
    assert result.best_options[0] == max(range(2), key=lambda i: result.scores[i])
    with pytest.raises(sharplight.InvalidArgumentError):
        decision_model.score_spans([("Question?", "question")])  # a question without options


def test_decide(decision_model: sharplight.Model) -> None:
    decisions = decision_model.decide(
        "Ticket: the app crashes on start.",
        [
            {"id": "team", "kind": "choice", "instructions": "Which team owns it?", "options": {"mobile": "The apps", "billing": "Invoices"}},
            {"id": "urgency", "kind": "score", "instructions": "How urgent is it?", "options": ["not urgent", "soon", "now"]},
            {"id": "bug", "kind": "binary", "instructions": "Is it a bug report?"},
        ],
    )
    assert [a.id for a in decisions] == ["team", "urgency", "bug"] and decisions.input_tokens > 0
    team, urgency, bug = decisions["team"], decisions["urgency"], decisions["bug"]
    assert team.kind == sharplight.QuestionKind.CHOICE and team.choice in ("mobile", "billing") and team.score is None
    assert set(team.probabilities) == {"mobile", "billing"} and abs(sum(team.probabilities.values()) - 1) < 1e-6
    assert urgency.choice is None and 0 <= urgency.score <= 2 and list(urgency.probabilities) == ["0", "1", "2"]
    assert bug.probability_true is not None and abs(bug.probability_true - bug.probabilities["true"]) < 1e-9
    as_json = decision_model.decide({"ticket": "the app crashes"}, [{"id": "bug", "kind": "binary", "instructions": "Is it a bug?"}], json=True)
    assert as_json["bug"].probability_true is not None
    with pytest.raises(sharplight.InvalidArgumentError, match="team"):
        decision_model.decide("x", [{"id": "team", "kind": "choice", "instructions": "Which?", "options": ["a", "a"]}])


def test_forecast(engine: sharplight.Engine, device: str) -> None:
    for model in _load(engine, "SHARPLIGHT_TEST_FORECAST_MODEL", MODELS / "slm" / "chronos-bolt-tiny.slm", "time-series", device):
        history = [math.sin(i / 4) for i in range(96)]
        result = model.forecast(history, horizon=12, quantile_levels=[0.1, 0.5, 0.9])
        assert len(result) == 1
        forecast = result[0]
        assert forecast.horizon == 12 and len(forecast.mean) == 12 and len(forecast.quantiles) == 3
        assert [round(q, 3) for q in forecast.quantile_levels] == [0.1, 0.5, 0.9]
        low, high = forecast.quantile(0.1), forecast.quantile(0.9)
        assert all(a <= b for a, b in zip(low, high))
        truth = [math.sin(i / 4) for i in range(96, 99)]
        assert all(abs(p - t) < 0.3 for p, t in zip(forecast.mean, truth))  # a sine is easy
        several = model.forecast([history, array("f", history[:50])], horizon=6)
        assert len(several) == 2 and all(f.horizon == 6 for f in several)


def test_embed_into_buffer(engine: sharplight.Engine, chat_model_path: Path, device: str) -> None:
    with engine.load_model(chat_model_path, task="text-embedding", device=device) as model:
        texts = ["The cat sat on the mat.", "Stock markets fell."]
        copied = model.embed(texts)
        buffer = array("f", bytes(4 * len(copied.data)))
        placed = model.embed(texts, out=buffer)
        assert isinstance(placed.data, memoryview) and placed.data.obj is not None
        assert list(buffer) == list(copied.data) and placed[1] == copied[1]
        with pytest.raises(ValueError, match="needs"):
            model.embed(texts, out=array("f", [0.0]))
        with pytest.raises(ValueError, match="read-only"):
            model.embed(texts, out=bytes(4 * len(copied.data)))


def test_synthesize_speech_into_buffer(engine: sharplight.Engine, device: str) -> None:
    numpy = pytest.importorskip("numpy")
    path = model_path("SHARPLIGHT_TEST_TTS_MODEL", MODELS / "tts" / "pocket-tts-gguf" / "pocket-tts-english-f32.gguf")
    projector = Path(os.environ.get("SHARPLIGHT_TEST_TTS_PROJECTOR") or path.parent / f"mmproj-{path.name}")
    with engine.load_model(path, task="speech-synthesis", projector=projector if projector.exists() else None, device=device) as model:
        copied = model.synthesize_speech("Hello there.", seed=7)
        buffers: list[object] = []

        def allocate(count: int) -> object:
            buffers.append(numpy.empty(count + 16, numpy.float32))  # larger is fine
            return buffers[-1]

        placed = model.synthesize_speech("Hello there.", seed=7, out=allocate)
        assert len(buffers) == 1 and isinstance(placed.audio.samples, memoryview)
        assert placed.audio.frames == copied.audio.frames > 0
        assert numpy.allclose(numpy.asarray(placed.audio.samples), numpy.asarray(copied.audio.samples), atol=1e-5)
        assert numpy.shares_memory(placed.audio.to_numpy(), buffers[0])
        with pytest.raises(ValueError, match="needs"):
            model.synthesize_speech("Hello there.", out=bytearray(8))
