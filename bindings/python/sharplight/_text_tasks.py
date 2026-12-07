"""Text and retrieval tasks of :class:`Model` beyond plain embeddings: multi-vector and sparse embeddings, zero-shot and token
classification, entity extraction, span scoring, typed decisions and time series forecasting."""

from __future__ import annotations

import ctypes
import json
import math
from array import array
from collections.abc import Iterable, Mapping, Sequence
from ctypes import byref, c_char_p, c_float, c_void_p, sizeof
from typing import Any, Union

from . import _native as n
from ._core import (
    Cancellation,
    _call,
    _cancellation_handle,
    _copy_floats,
    _float_buffer,
    _free,
    _Guard,
    _images,
    _output,
    _result,
)
from ._types import (
    Aggregation,
    Classifications,
    DecisionAnswer,
    Decisions,
    Entity,
    EntityResults,
    Forecast,
    Forecasts,
    LabelScore,
    MultiVectorEmbeddings,
    QuestionKind,
    SegmentRole,
    SpanScores,
    SparseEmbeddings,
    SparseVector,
    TextClassification,
    TextEntities,
)

_EMBED_QUERY, _EMBED_DOCUMENT, _EMBED_NO_TRUNCATE = 1, 2, 4
_ZERO_SHOT_MULTI_LABEL, _ZERO_SHOT_NO_TRUNCATE = 1, 2
_ENTITIES_NESTED, _ENTITIES_MULTI_LABEL = 1, 2
_SPANS_NO_SPECIAL_TOKENS = 1
_DECISION_JSON, _DECISION_NO_SPECIAL_TOKENS = 1, 2
_DECISION_FORMATS = {"model": 0, "clef": 1, "decision2": 2}
_FORECAST_SEED, _FORECAST_AUTO_PATCH, _FORECAST_JOINT = 1, 2, 4

Segment = Union[str, Sequence[Any], Mapping[str, Any]]


def _texts(texts: str | Iterable[str]) -> list[str]:
    return [texts] if isinstance(texts, str) else list(texts)


def _embed_flags(query: bool, document: bool, truncate: bool) -> int:
    return (_EMBED_QUERY if query else 0) | (_EMBED_DOCUMENT if document else 0) | (0 if truncate else _EMBED_NO_TRUNCATE)


def _ints(pointer: Any, count: int) -> tuple[int, ...]:
    return tuple(pointer[:count]) if pointer and count else ()


def _floats(pointer: Any, count: int) -> tuple[float, ...]:
    return tuple(pointer[:count]) if pointer and count else ()


def _optional(value: float) -> float | None:
    return None if math.isnan(value) else value


def _enum(enum_type: Any, value: Any) -> int:
    """An enum member given as itself, its number or its name (case-insensitive)."""
    if isinstance(value, str):
        try:
            return int(enum_type[value.upper().replace("-", "_").replace("/", "_")])
        except KeyError:
            names = ", ".join(m.name.lower() for m in enum_type)
            raise ValueError(f"unknown {enum_type.__name__} {value!r} ({names})") from None
    return int(value)


def _classifications(pointer: c_void_p) -> Classifications:
    r = _result(pointer, n.ClassificationResult)
    texts = []
    for i in range(r.text_count):
        t = n.at(r.texts, r.text_size, i, n.TextClassification)
        labels = []
        for j in range(t.label_count):
            s = n.at(t.labels, t.label_size, j, n.LabelScore)
            labels.append(LabelScore(n.text(s.label) or "", s.score, s.logit, s.index))
        texts.append(TextClassification(tuple(labels), t.token_count))
    return Classifications(tuple(texts), r.total_ms)


def _entities(pointer: c_void_p, inputs: list[str]) -> EntityResults:
    r = _result(pointer, n.EntityResult)
    texts = []
    for i in range(r.text_count):
        t = n.at(r.texts, r.text_size, i, n.TextEntities)
        encoded = inputs[i].encode("utf-8")
        entities = []
        for j in range(t.entity_count):
            e = n.at(t.entities, t.entity_size, j, n.Entity)
            # The library's offsets are UTF-8 bytes of the input; Python strings index characters.
            start = len(encoded[: e.start].decode("utf-8", "ignore"))
            end = start + len(encoded[e.start : e.end].decode("utf-8", "ignore"))
            entities.append(Entity(n.text(e.label) or "", n.text(e.text) or "", start, end, e.score, e.token_index))
        texts.append(TextEntities(tuple(entities), t.token_count))
    return EntityResults(tuple(texts), r.total_ms)


def _segment(segment: Segment) -> tuple[str, int, int]:
    if isinstance(segment, str):
        return segment, 0, 0
    if isinstance(segment, Mapping):
        text, role, kind = segment["text"], segment.get("role", 0), segment.get("kind", 0)
    else:
        text, role, kind = (list(segment) + [0, 0])[:3]
    return text, _enum(SegmentRole, role), _enum(QuestionKind, kind)


def _json_value(value: Any, as_json: bool) -> bytes | None:
    if value is None:
        return None
    if as_json:
        value = json.dumps(value)  # a str becomes a JSON string
    elif not isinstance(value, str):
        raise TypeError(f"expected text, got {type(value).__name__} (pass json=True for JSON values)")
    return value.encode("utf-8")


def _decision_options(options: Any, kind: int, as_json: bool) -> list[tuple[bytes | None, bytes | None]]:
    """A question's options as (key, description) pairs from a mapping key -> description, or a list of keys (choice), descriptions
    (score levels), (key, description) pairs or {"key", "description"} mappings."""
    if not options:
        return []
    if isinstance(options, Mapping):
        return [(str(k).encode("utf-8"), _json_value(d, as_json)) for k, d in options.items()]
    pairs = []
    for option in options:
        if isinstance(option, Mapping):
            key, description = option.get("key"), option.get("description")
        elif isinstance(option, (tuple, list)):
            key, description = option[0], option[1] if len(option) > 1 else None
        elif kind == QuestionKind.SCORE:
            key, description = None, option  # score levels: their keys are ignored
        else:
            key, description = option, None
        pairs.append((None if key is None else str(key).encode("utf-8"), _json_value(description, as_json)))
    return pairs


class _TextTasks:
    """The text / retrieval task methods of :class:`Model` (a mixin; ``_live()`` is the model's handle)."""

    def _live(self) -> c_void_p:  # pragma: no cover - Model's
        raise NotImplementedError

    # ---- Multi-vector and sparse embeddings ---------------------------------------------------------------------------------------

    def embed_multi_vector(
        self,
        texts: str | Iterable[str],
        *,
        query: bool = False,
        document: bool = False,
        truncate: bool = True,
        out: Any = None,
        cancellation: Cancellation | None = None,
    ) -> MultiVectorEmbeddings:
        """Embeds texts as one vector per token on a late-interaction model (ColBERT; task ``"multi-vector-embedding"``). ``query`` /
        ``document`` choose ColBERT's query / document markers and lengths. Score with :meth:`MultiVectorEmbeddings.max_sim`. ``out``
        receives the vectors instead of a copy (as for :meth:`embed`)."""
        items = _texts(texts)
        strings = n.string_array(items)
        guard = _Guard(None)
        output = _output(out, guard)
        options = n.MultiVectorOptions()
        options.struct_size = sizeof(n.MultiVectorOptions)
        options.flags = _embed_flags(query, document, truncate)
        options.cancellation = _cancellation_handle(cancellation)
        if output is not None:
            options.output = c_void_p(ctypes.addressof(output.struct))
        pointer = c_void_p()
        guard.call(n.lib().sharplight_model_embed_multi_vector, self._live(), strings, len(items), byref(options), byref(pointer))
        try:
            r = _result(pointer, n.MultiVectorResult)
            offsets = _ints(r.offsets, r.count + 1) if r.offsets else (0,) * (r.count + 1)
            rows = offsets[-1]
            values = output.floats(r.vectors, rows * r.dimensions) if output else _copy_floats(r.vectors, rows * r.dimensions)
            return MultiVectorEmbeddings(
                values,
                r.dimensions,
                offsets,
                _ints(r.token_ids, rows),
                _ints(r.token_counts, r.count),
                r.total_tokens,
                r.total_ms,
            )
        finally:
            _free(pointer)

    def embed_sparse(
        self,
        texts: str | Iterable[str],
        *,
        query: bool = False,
        document: bool = False,
        truncate: bool = True,
        max_entries: int = 0,
        cancellation: Cancellation | None = None,
    ) -> SparseEmbeddings:
        """Embeds texts as sparse vocabulary-weight vectors on a learned-sparse model (SPLADE; task ``"sparse-embedding"``).
        ``max_entries`` keeps the n largest weights per text (0 = every non-zero weight). Score with :meth:`SparseVector.dot`."""
        items = _texts(texts)
        strings = n.string_array(items)
        options = n.SparseEmbeddingOptions()
        options.struct_size = sizeof(n.SparseEmbeddingOptions)
        options.flags = _embed_flags(query, document, truncate)
        options.cancellation = _cancellation_handle(cancellation)
        options.max_entries = max_entries
        pointer = c_void_p()
        _call(n.lib().sharplight_model_embed_sparse, self._live(), strings, len(items), byref(options), byref(pointer))
        try:
            r = _result(pointer, n.SparseEmbeddingResult)
            offsets = _ints(r.offsets, r.count + 1) if r.offsets else (0,) * (r.count + 1)
            counts = _ints(r.token_counts, r.count) or (0,) * r.count
            vectors = []
            for i in range(r.count):
                a, b = offsets[i], offsets[i + 1]
                indices = tuple(r.indices[a:b]) if b > a else ()
                weights = tuple(r.weights[a:b]) if b > a else ()
                vectors.append(SparseVector(indices, weights, counts[i]))
            return SparseEmbeddings(tuple(vectors), r.vocabulary_size, r.total_tokens, r.total_ms)
        finally:
            _free(pointer)

    # ---- Classification and entities ----------------------------------------------------------------------------------------------

    def classify_zero_shot(
        self,
        texts: str | Iterable[str],
        labels: Iterable[str],
        *,
        hypothesis_template: str | None = None,
        multi_label: bool = False,
        truncate: bool = True,
        cancellation: Cancellation | None = None,
    ) -> Classifications:
        """Classifies texts into candidate labels of your choosing on an NLI model (task ``"zero-shot-classification"``). Per text every
        label, best first (``LabelScore.index`` is its position in ``labels``). ``hypothesis_template``: ``"{}"`` stands for the label
        (default ``"This example is {}."``); ``multi_label`` scores each label on its own instead of a softmax over the labels."""
        items = _texts(texts)
        label_items = list(labels)
        strings, label_strings = n.string_array(items), n.string_array(label_items)
        options = n.ZeroShotOptions()
        options.struct_size = sizeof(n.ZeroShotOptions)
        options.flags = (_ZERO_SHOT_MULTI_LABEL if multi_label else 0) | (0 if truncate else _ZERO_SHOT_NO_TRUNCATE)
        options.hypothesis_template = n.encode(hypothesis_template)
        options.cancellation = _cancellation_handle(cancellation)
        pointer = c_void_p()
        _call(
            n.lib().sharplight_model_classify_zero_shot,
            self._live(),
            strings,
            len(items),
            label_strings,
            len(label_items),
            byref(options),
            byref(pointer),
        )
        try:
            return _classifications(pointer)
        finally:
            _free(pointer)

    def classify_tokens(
        self,
        texts: str | Iterable[str],
        *,
        aggregation: Aggregation | str | int = Aggregation.DEFAULT,
        ignore_labels: Iterable[str] | None = None,
        cancellation: Cancellation | None = None,
    ) -> EntityResults:
        """Tags the tokens of texts on a token classification model (NER, POS; task ``"token-classification"``). ``aggregation``
        (``"simple"`` by default, ``"none"``, ``"first"``, ``"average"``, ``"max"``) merges tokens into entities as transformers' pipeline
        does. ``ignore_labels`` are left out (default ``["O"]``; ``[]`` keeps everything)."""
        items = _texts(texts)
        strings = n.string_array(items)
        options = n.TokenClassificationOptions()
        options.struct_size = sizeof(n.TokenClassificationOptions)
        options.aggregation = _enum(Aggregation, aggregation)
        options.cancellation = _cancellation_handle(cancellation)
        ignore = None
        if ignore_labels is not None:
            ignore_items = list(ignore_labels)
            ignore = n.string_array(ignore_items) if ignore_items else (c_char_p * 1)()
            options.ignore_labels = ignore
            options.ignore_label_count = len(ignore_items)
        pointer = c_void_p()
        _call(n.lib().sharplight_model_classify_tokens, self._live(), strings, len(items), byref(options), byref(pointer))
        try:
            return _entities(pointer, items)
        finally:
            _free(pointer)

    def extract_entities(
        self,
        texts: str | Iterable[str],
        labels: Iterable[str],
        *,
        threshold: float = 0.0,
        nested: bool = False,
        multi_label: bool = False,
        cancellation: Cancellation | None = None,
    ) -> EntityResults:
        """Finds entities of the types you name (``["person", "company"]``) on an open-type entity model (GLiNER; task
        ``"entity-extraction"``). ``threshold``: spans whose probability is not above it are dropped (0 = 0.5); ``nested`` allows spans
        inside kept ones, ``multi_label`` one span with several types."""
        items = _texts(texts)
        label_items = list(labels)
        strings, label_strings = n.string_array(items), n.string_array(label_items)
        options = n.EntityOptions()
        options.struct_size = sizeof(n.EntityOptions)
        options.flags = (_ENTITIES_NESTED if nested else 0) | (_ENTITIES_MULTI_LABEL if multi_label else 0)
        options.cancellation = _cancellation_handle(cancellation)
        options.threshold = threshold
        pointer = c_void_p()
        _call(
            n.lib().sharplight_model_extract_entities,
            self._live(),
            strings,
            len(items),
            label_strings,
            len(label_items),
            byref(options),
            byref(pointer),
        )
        try:
            return _entities(pointer, items)
        finally:
            _free(pointer)

    # ---- Span scoring and typed decisions -----------------------------------------------------------------------------------------

    def score_spans(
        self,
        segments: Sequence[Segment],
        *,
        images: Sequence[Any] | None = None,
        special_tokens: bool = True,
        cancellation: Cancellation | None = None,
    ) -> SpanScores:
        """Scores the options of one prompt in one forward pass on a decision model (task ``"span-scoring"``). ``segments`` is the prompt
        in the model's format, each tokenized on its own: strings (plain text), ``(text, role[, kind])`` tuples or ``{"text", "role",
        "kind"}`` dicts, ``role`` ``"text"`` / ``"question"`` / ``"option"`` / ``"media"`` and a question's ``kind`` ``"choice"`` /
        ``"binary"`` / ``"score"``. An option belongs to the last question before it (or the first after it). ``images`` (numpy arrays,
        PIL images, ...) fill the ``"media"`` placeholders on models that score images. ``special_tokens=False`` keeps special-token text
        plain."""
        converted = [_segment(s) for s in segments]
        encoded = [text.encode("utf-8") for text, _, _ in converted]
        array_ = (n.PromptSegment * len(converted))(
            *(n.PromptSegment(b, role, kind) for b, (_, role, kind) in zip(encoded, converted))
        )
        image_array, image_count, keep = _images(images)
        options = n.SpanScoringOptions()
        options.struct_size = sizeof(n.SpanScoringOptions)
        options.flags = 0 if special_tokens else _SPANS_NO_SPECIAL_TOKENS
        options.cancellation = _cancellation_handle(cancellation)
        options.images = image_array
        options.image_count = image_count
        pointer = c_void_p()
        _call(n.lib().sharplight_model_score_spans, self._live(), array_, len(converted), byref(options), byref(pointer))
        del keep
        try:
            r = _result(pointer, n.SpanScoringResult)
            return SpanScores(
                _floats(r.scores, r.option_count),
                _floats(r.probabilities, r.option_count),
                _ints(r.option_questions, r.option_count),
                _ints(r.best_options, r.question_count),
                r.token_count,
                r.total_ms,
            )
        finally:
            _free(pointer)

    def decide(
        self,
        state: Any,
        questions: Sequence[Mapping[str, Any]],
        *,
        json: bool = False,
        format: str | int = "model",
        images: Sequence[Any] | None = None,
        special_tokens: bool = True,
        cancellation: Cancellation | None = None,
    ) -> Decisions:
        """Answers typed questions about ``state`` on a decision model (task ``"span-scoring"``; what the server serves at
        ``/v1/systemone``): the library writes the prompts in the model's format, scores and calibrates them. A question is a dict::

            {"id": "team", "kind": "choice", "instructions": "Which team owns the ticket?",
             "options": {"mobile": "The iOS and Android apps", "billing": "Invoices and payments"}}
            {"id": "urgency", "kind": "score", "instructions": "How urgent is it?", "options": ["not urgent", "soon", "now"]}
            {"id": "bug", "kind": "binary", "instructions": "Is it a bug report?"}

        ``options``: a dict key -> description, or a list of keys / ``(key, description)`` pairs / ``{"key", "description"}`` dicts; for
        score questions the levels' descriptions, lowest first (2 to 10). With ``json=True`` the state, instructions and descriptions are
        JSON values (each one is encoded with :func:`json.dumps`: dicts, lists, numbers, and strings as JSON strings). ``format``: ``"model"`` (from its
        head), ``"clef"`` or ``"decision2"``; ``images`` of the state for Clef with its vision tower. ``decisions["team"].choice``."""
        keep: list[Any] = []
        converted = []
        for question in questions:
            kind = _enum(QuestionKind, question.get("kind", QuestionKind.CHOICE))
            pairs = _decision_options(question.get("options"), kind, json)
            options_array = (n.DecisionOption * len(pairs))(*(n.DecisionOption(k, d) for k, d in pairs)) if pairs else None
            keep.append(options_array)
            converted.append(
                n.DecisionQuestion(
                    str(question["id"]).encode("utf-8"),
                    kind,
                    0,
                    _json_value(question.get("instructions"), json),
                    options_array,
                    len(pairs),
                )
            )
        array_ = (n.DecisionQuestion * len(converted))(*converted)
        image_array, image_count, image_keep = _images(images)
        options = n.DecisionOptions()
        options.struct_size = sizeof(n.DecisionOptions)
        options.flags = (_DECISION_JSON if json else 0) | (0 if special_tokens else _DECISION_NO_SPECIAL_TOKENS)
        options.format = _DECISION_FORMATS[format.lower()] if isinstance(format, str) else int(format)
        options.cancellation = _cancellation_handle(cancellation)
        options.images = image_array
        options.image_count = image_count
        pointer = c_void_p()
        _call(
            n.lib().sharplight_model_decide,
            self._live(),
            _json_value(state, json),
            array_,
            len(converted),
            byref(options),
            byref(pointer),
        )
        del keep, image_keep
        try:
            r = _result(pointer, n.DecisionResult)
            answers = []
            for i in range(r.answer_count):
                a = n.at(r.answers, r.answer_size, i, n.DecisionAnswer)
                keys = n.strings(a.option_keys, a.option_count)
                probabilities = dict(zip(keys, _floats(a.probabilities, a.option_count)))
                kind = QuestionKind(a.kind) if a.kind in QuestionKind._value2member_map_ else a.kind
                answers.append(
                    DecisionAnswer(
                        n.text(a.id) or "",
                        kind,
                        n.text(a.choice),
                        _optional(a.score),
                        _optional(a.confidence),
                        _optional(a.probability_true),
                        probabilities,
                    )
                )
            return Decisions(tuple(answers), r.input_tokens, r.total_ms)
        finally:
            _free(pointer)

    # ---- Time series --------------------------------------------------------------------------------------------------------------

    def forecast(
        self,
        series: Any,
        *,
        horizon: int = 0,
        quantile_levels: Sequence[float] | None = None,
        covariates: Sequence[Mapping[str, Any]] | None = None,
        joint: bool = False,
        samples: int = 0,
        temperature: float = 0.0,
        top_k: int = 0,
        seed: int | None = None,
        patch_size: int = 0,
        auto_patch: bool = False,
        cancellation: Cancellation | None = None,
    ) -> Forecasts:
        """Forecasts series on a time series model (Chronos, Chronos-Bolt, Chronos-2, TimesFM, Moirai; task ``"time-series"``).
        ``series`` is one series (a sequence of numbers, oldest first, NaN = missing) or several (a list of them, or a 2-D numpy array of
        rows); they need not be aligned. ``horizon``: steps to forecast (0 = the model's default); ``quantile_levels`` in (0, 1) (default:
        the model's own). ``joint=True`` or ``covariates`` (``{"name", "history", "future"}``: a related series aligned with the targets,
        ``future`` one value per step for known-future covariates) make the series one multivariate forecast (Chronos-2, Moirai).
        ``samples`` / ``temperature`` / ``top_k`` / ``seed``: sampling models (Chronos T5); ``patch_size`` / ``auto_patch``: Moirai 1.x."""
        if hasattr(series, "ndim") and hasattr(series, "tolist"):
            rows = [series] if series.ndim == 1 else list(series)
        else:
            rows = list(series)
            if rows and isinstance(rows[0], (int, float)):
                rows = [rows]
        keep: list[Any] = []
        c_series = []
        for row in rows:
            values, count = _float_buffer(row)
            keep.append(values)
            c_series.append(n.Series(values, count))
        series_array = (n.Series * len(c_series))(*c_series)
        options = n.ForecastOptions()
        options.struct_size = sizeof(n.ForecastOptions)
        flags = (_FORECAST_JOINT if joint else 0) | (_FORECAST_AUTO_PATCH if auto_patch else 0)
        if seed is not None:
            flags |= _FORECAST_SEED
            options.seed = seed
        options.flags = flags
        options.cancellation = _cancellation_handle(cancellation)
        if quantile_levels:
            levels = (c_float * len(quantile_levels))(*quantile_levels)
            keep.append(levels)
            options.quantile_levels = levels
            options.quantile_level_count = len(quantile_levels)
        if covariates:
            c_covariates = []
            for covariate in covariates:
                history, history_count = _float_buffer(covariate["history"])
                keep.append(history)
                future, future_count = (None, 0)
                if covariate.get("future") is not None:
                    future, future_count = _float_buffer(covariate["future"])
                    keep.append(future)
                c_covariates.append(n.Covariate(n.encode(covariate.get("name")), history, history_count, future, future_count))
            covariate_array = (n.Covariate * len(c_covariates))(*c_covariates)
            keep.append(covariate_array)
            options.covariates = covariate_array
            options.covariate_count = len(c_covariates)
        options.horizon = horizon
        options.samples = samples
        options.temperature = temperature
        options.top_k = top_k
        options.patch_size = patch_size
        pointer = c_void_p()
        _call(n.lib().sharplight_model_forecast, self._live(), series_array, len(c_series), byref(options), byref(pointer))
        del keep
        try:
            r = _result(pointer, n.ForecastResult)
            forecasts = []
            for i in range(r.count):
                f = n.at(r.forecasts, r.forecast_size, i, n.Forecast)
                h = f.horizon
                levels_out = _floats(f.quantile_levels, f.quantile_count)
                base = ctypes.cast(f.quantiles, c_void_p).value
                quantiles = tuple(_copy_floats(base + q * h * 4, h) if base else array("f") for q in range(f.quantile_count))
                forecasts.append(Forecast(_copy_floats(f.mean, h), levels_out, quantiles, h))
            return Forecasts(tuple(forecasts), r.total_ms)
        finally:
            _free(pointer)
