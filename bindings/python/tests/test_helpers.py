"""Argument conversion of the #2045 bindings that needs no library: images, decision options, prompt segments."""

from __future__ import annotations

import pytest

from sharplight import QuestionKind, SegmentRole, _core, _text_tasks


def test_image_from_dict_and_numpy() -> None:
    image, keep = _core._image({"width": 2, "height": 1, "pixels": bytes(8), "format": "rgba"})
    assert (image.width, image.height, image.format, image.stride) == (2, 1, 1, 0) and len(keep.raw) == 8
    with pytest.raises(ValueError, match="needs"):
        _core._image({"width": 4, "height": 4, "pixels": bytes(10)})
    numpy = pytest.importorskip("numpy")
    gray, _ = _core._image(numpy.zeros((3, 5), numpy.uint8))
    rgb, _ = _core._image(numpy.zeros((3, 5, 3), numpy.uint8))
    assert (gray.width, gray.height, gray.format) == (5, 3, 3) and rgb.format == 0
    with pytest.raises(ValueError, match="uint8"):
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
