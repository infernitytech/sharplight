"""Argument conversion of the #2045 bindings that needs no library: images, decision options, prompt segments."""

from __future__ import annotations

import pytest

from sharplight import QuestionKind, SegmentRole, _core, _engine, _native, _text_tasks


def test_image_from_dict_and_numpy() -> None:
    image, _ = _core._image({"width": 2, "height": 1, "pixels": bytes(8), "format": "rgba"})
    assert (image.width, image.height, image.format, image.stride) == (2, 1, 1, 8)
    with pytest.raises(ValueError, match="needs"):
        _core._image({"width": 4, "height": 4, "pixels": bytes(10)})
    numpy = pytest.importorskip("numpy")
    gray, _ = _core._image(numpy.zeros((3, 5), numpy.uint8))
    rgb, _ = _core._image(numpy.zeros((3, 5, 3), numpy.uint8))
    assert (gray.width, gray.height, gray.format) == (5, 3, 3) and rgb.format == 0
    with pytest.raises(TypeError, match="uint8"):
        _core._image(numpy.zeros((3, 5, 3), numpy.float32))


def test_decision_options() -> None:
    choice = _text_tasks._decision_options({"a": "first", "b": None}, QuestionKind.CHOICE, False)
    assert choice == [(b"a", b"first"), (b"b", None)]
    assert _text_tasks._decision_options(["low", "high"], QuestionKind.SCORE, False) == [(None, b"low"), (None, b"high")]
    assert _text_tasks._decision_options(["x", ("y", "why")], QuestionKind.CHOICE, False) == [(b"x", None), (b"y", b"why")]
    assert _text_tasks._decision_options([{"key": "k", "description": {"d": 1}}], QuestionKind.CHOICE, True) == [(b"k", b'{"d": 1}')]
    assert _text_tasks._decision_options({"k": "plain"}, QuestionKind.CHOICE, True) == [(b"k", b'"plain"')]
    with pytest.raises(TypeError, match="json=True"):
        _text_tasks._decision_options({"a": {"d": 1}}, QuestionKind.CHOICE, False)


def test_segments() -> None:
    assert _text_tasks._segment("plain") == ("plain", 0, 0)
    assert _text_tasks._segment(("q?", "question", "binary")) == ("q?", SegmentRole.QUESTION, QuestionKind.BINARY)
    assert _text_tasks._segment({"text": "o", "role": "option"}) == ("o", SegmentRole.OPTION, 0)
    with pytest.raises(ValueError, match="unknown SegmentRole"):
        _text_tasks._segment(("x", "answer"))


def test_image_part_budget() -> None:
    builder = _engine._ChatBuilder()
    assert builder.part({"type": "image", "data": b"png"}).image_tokens == 0
    assert builder.part({"type": "image", "data": b"png", "detail": "auto"}).image_tokens == 0
    assert builder.part({"type": "image", "data": b"png", "detail": "low"}).image_tokens == _native.IMAGE_DETAIL_LOW == 0xFFFFFFFE
    assert builder.part({"type": "image", "data": b"png", "detail": "high"}).image_tokens == _native.IMAGE_DETAIL_HIGH == 0xFFFFFFFF
    assert builder.part({"type": "image", "data": b"png", "max_tokens": 300}).image_tokens == 300
    assert builder.part({"type": "image", "data": b"png", "detail": "low", "max_tokens": 300}).image_tokens == 300  # max_tokens wins
    assert builder.part({"type": "audio", "data": b"wav", "detail": "low"}).image_tokens == 0  # only images have a budget
    with pytest.raises(ValueError, match="'detail'"):
        builder.part({"type": "image", "data": b"png", "detail": "medium"})
    for bad in (0, -1, 2**31, 1.5, True):
        with pytest.raises(ValueError, match="'max_tokens'"):
            builder.part({"type": "image", "data": b"png", "max_tokens": bad})


def test_model_options_image_tokens() -> None:
    options = _engine._model_options("model.gguf", None, None, 0, 0, 0, None, 0, None, False)
    assert (options.image_tokens, options.default_image_tokens) == (0, 0)
    options = _engine._model_options("model.gguf", None, None, 0, 0, 0, None, 0, None, False, image_tokens=2048, default_image_tokens=512)
    assert (options.image_tokens, options.default_image_tokens, options.struct_size) == (2048, 512, 80)
