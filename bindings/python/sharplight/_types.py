"""Results of the API as plain Python objects (copied out of the C results, which are released right away)."""

from __future__ import annotations

import enum
from array import array
from dataclasses import dataclass, field
from typing import Any


class DeviceKind(enum.IntEnum):
    OTHER = 0
    CPU = 1
    INTEGRATED_GPU = 2
    DISCRETE_GPU = 3
    VIRTUAL_GPU = 4


class LogLevel(enum.IntEnum):
    TRACE = 1
    DEBUG = 2
    INFO = 3
    WARNING = 4
    ERROR = 5


class FitVerdict(enum.IntEnum):
    FITS = 0
    FITS_AFTER_UNLOADING = 1
    NEEDS_OFFLOAD = 2
    DOES_NOT_FIT = 3


class Phase(enum.IntEnum):
    READING = 1
    BUILDING = 2
    PLACING = 3
    KERNELS = 4
    DEVICE_STAGE = 5
    WEIGHTS = 6
    READY = 7


class ModelState(enum.IntEnum):
    UNLOADED = 0
    LOADING = 1
    LOADED = 2
    UNLOADING = 3
    FAILED = 4


class FinishReason(enum.IntEnum):
    STOP = 0
    LENGTH = 1
    TIMEOUT = 2
    TOOL_CALLS = 3


@dataclass(frozen=True)
class Device:
    """A device of the engine's providers (``Engine.devices``)."""

    id: str
    provider: str
    name: str
    kind: DeviceKind
    vendor: str
    driver: str
    uuid: str | None
    total_memory: int
    free_memory: int
    free_memory_is_exact: bool
    features: tuple[str, ...]
    #: Provider-specific details by name (#2395), e.g. the CPU device's ``native_cpu_library`` ("loaded" or why not); empty for a
    #: library older than the field. Informational: names and values may change between versions.
    capabilities: dict[str, str] = field(default_factory=dict, hash=False)


@dataclass(frozen=True)
class RestartRequired:
    restart_required: bool
    device_id: str | None
    reason: str | None
    device_count: int


@dataclass(frozen=True)
class Fit:
    """Whether a model fits (``Engine.plan_fit``)."""

    verdict: FitVerdict
    loads_as_configured: bool
    required_bytes: int
    available_bytes: int
    free_bytes: int
    total_bytes: int
    reserve_bytes: int
    weight_bytes: int
    kv_bytes: int
    activation_bytes: int
    cpu_share: float
    device_id: str | None
    device_name: str | None


@dataclass(frozen=True)
class Progress:
    """One load / precompile progress report. Phases overlap; each one's numbers rise to its total."""

    phase: Phase
    completed: int
    total: int
    cached: int
    device: str | None


@dataclass(frozen=True)
class PrecompileResult:
    device_count: int
    kernels: int
    kernels_compiled: int
    device_programs: int
    device_programs_reused: int
    device_code_bytes: int
    duration_ms: int
    kernels_ms: int
    device_stage_ms: int
    device_id: str | None


@dataclass(frozen=True)
class ModelInfo:
    state: ModelState
    resident_bytes: int
    estimated_bytes: int
    idle_ms: int
    path: str | None
    device_id: str | None
    error: str | None
    active_requests: int


@dataclass(frozen=True)
class LoadStatistics:
    device_count: int
    reading_ms: int
    building_ms: int
    placing_ms: int
    compiling_ms: int
    device_compiling_ms: int
    uploading_ms: int
    kernels: int
    kernels_from_cache: int
    pipelines: int
    pipelines_from_device_code: int
    rejected_device_code: int
    pipeline_ms: int
    model_artifact_entries: int


@dataclass(frozen=True)
class TaskInfo:
    """What a loaded model offers for its task (voices, labels, embedding dimensions, ...)."""

    task: str
    model_name: str
    architecture: str
    flags: int
    dimensions: int
    sample_rate: int
    channels: int
    max_sequence_length: int
    voices: tuple[str, ...]
    languages: tuple[str, ...]
    labels: tuple[str, ...]
    prompts: dict[str, str]
    guidance_scales: tuple[float, ...]


@dataclass(frozen=True)
class ToolCall:
    id: str | None
    name: str
    arguments: str
    """The arguments as a JSON object (text)."""


@dataclass(frozen=True)
class ChatResult:
    text: str
    finish_reason: FinishReason
    reasoning: str | None
    tool_calls: tuple[ToolCall, ...]
    prompt_tokens: int
    cached_tokens: int
    generated_tokens: int
    queue_ms: float
    prefill_ms: float
    decode_ms: float
    total_ms: float

    def __str__(self) -> str:
        return self.text


@dataclass(frozen=True)
class TranscriptionSegment:
    start_ms: float
    end_ms: float
    text: str
    language: str | None
    speaker: str | None


@dataclass(frozen=True)
class Transcription:
    text: str
    language: str | None
    segments: tuple[TranscriptionSegment, ...]
    duration_ms: float
    wait_ms: float
    total_ms: float

    def __str__(self) -> str:
        return self.text


@dataclass(frozen=True)
class Embeddings:
    """``count`` embeddings of ``dimensions`` floats each, in the order of the texts. ``data`` is one flat float32 array (buffer
    protocol: ``numpy.asarray(result.data)`` does not copy); ``result[i]`` is embedding i as a list."""

    data: Any
    """A float32 buffer: ``array("f")``, or a view of the ``out`` buffer the call wrote into."""
    dimensions: int
    token_counts: tuple[int, ...]
    total_tokens: int
    total_ms: float

    def __len__(self) -> int:
        return len(self.token_counts)

    def __getitem__(self, index: int) -> list[float]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self.data[index * self.dimensions : (index + 1) * self.dimensions].tolist()

    def tolist(self) -> list[list[float]]:
        return [self[i] for i in range(len(self))]

    def to_numpy(self) -> Any:
        """The embeddings as a ``(count, dimensions)`` float32 numpy array (a view of ``data``; needs numpy)."""
        import numpy

        return numpy.frombuffer(self.data, dtype=numpy.float32).reshape(len(self), self.dimensions)


@dataclass(frozen=True)
class Reranking:
    """One score per document, in the order of the documents (not sorted)."""

    scores: tuple[float, ...]
    logits: tuple[float, ...]
    token_counts: tuple[int, ...]
    total_tokens: int
    total_ms: float

    def ranked(self) -> list[tuple[int, float]]:
        """``(document index, score)``, most relevant first."""
        return sorted(enumerate(self.scores), key=lambda pair: -pair[1])


@dataclass(frozen=True)
class LabelScore:
    label: str
    score: float
    logit: float
    index: int


@dataclass(frozen=True)
class TextClassification:
    labels: tuple[LabelScore, ...]
    """Best first."""
    token_count: int

    @property
    def label(self) -> str | None:
        return self.labels[0].label if self.labels else None


@dataclass(frozen=True)
class Classifications:
    texts: tuple[TextClassification, ...]
    total_ms: float

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> TextClassification:
        return self.texts[index]


@dataclass(frozen=True)
class Audio:
    """Audio as interleaved float32 samples (-1..1): ``frames`` frames of ``channels`` samples at ``sample_rate`` Hz."""

    samples: Any
    """A float32 buffer: ``array('f')``, or a ``memoryview`` of the ``out`` buffer :meth:`Model.synthesize_speech` wrote into."""
    sample_rate: int
    channels: int
    start_ms: float = 0.0

    @property
    def frames(self) -> int:
        return len(self.samples) // max(self.channels, 1)

    @property
    def duration_ms(self) -> float:
        return 1000.0 * self.frames / self.sample_rate if self.sample_rate else 0.0

    def to_numpy(self) -> Any:
        """``(frames, channels)`` float32 numpy array (a view of ``samples``; needs numpy)."""
        import numpy

        return numpy.frombuffer(self.samples, dtype=numpy.float32).reshape(self.frames, self.channels)


@dataclass(frozen=True)
class Speech:
    audio: Audio
    voice: str | None
    duration_ms: float
    total_ms: float


# ---- Live transcription and speech conversations ---------------------------------------------------------------------------------


class TranscriptKind(enum.IntEnum):
    PARTIAL = 0
    """The whole unconfirmed text after the last final text; replaces the previous partial text."""
    FINAL = 1
    """Newly confirmed text; it never changes, the next final text follows it."""


@dataclass(frozen=True)
class TranscriptUpdate:
    """One update of a :class:`LiveTranscription`. The transcript so far is every final text followed by the latest partial text; texts
    keep the leading space that separates them from what precedes them."""

    kind: TranscriptKind
    text: str
    start_ms: float
    end_ms: float
    received_ms: float
    """The audio received when the update was made (its latency is ``received_ms - end_ms``)."""
    language: str | None

    @property
    def final(self) -> bool:
        return self.kind == TranscriptKind.FINAL


@dataclass(frozen=True)
class ConversationText:
    """A piece of the text the model speaks in a :class:`SpeechConversation`, ``time_ms`` from the start of the conversation."""

    text: str
    time_ms: float


# ---- Multi-vector and sparse embeddings ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MultiVectorEmbeddings:
    """One vector per token for each text (ColBERT). ``data`` holds every row of every text (``offsets[-1]`` rows of ``dimensions`` floats,
    row-major); the rows of text i are ``offsets[i] .. offsets[i + 1] - 1``. ``result[i]`` is text i's vectors as lists."""

    data: Any
    """A float32 buffer: ``array('f')``, or a view of the ``out`` buffer the call wrote into."""
    dimensions: int
    offsets: tuple[int, ...]
    token_ids: tuple[int, ...]
    """The token id of each row; -1 where the model does not report it."""
    token_counts: tuple[int, ...]
    total_tokens: int
    total_ms: float

    def __len__(self) -> int:
        return len(self.token_counts)

    def rows(self, index: int) -> int:
        return self.offsets[index + 1] - self.offsets[index]

    def __getitem__(self, index: int) -> list[list[float]]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        d = self.dimensions
        return [self.data[r * d : (r + 1) * d].tolist() for r in range(self.offsets[index], self.offsets[index + 1])]

    def to_numpy(self, index: int | None = None) -> Any:
        """Text ``index``'s vectors as a ``(rows, dimensions)`` float32 numpy array, or every row with ``index=None`` (views; needs numpy)."""
        import numpy

        all_rows = numpy.frombuffer(self.data, dtype=numpy.float32).reshape(-1, self.dimensions)
        if index is None:
            return all_rows
        return all_rows[self.offsets[index] : self.offsets[index + 1]]

    def max_sim(self, query: int, documents: MultiVectorEmbeddings, document: int) -> float:
        """ColBERT's MaxSim: per row of text ``query`` of this result the best dot product with any row of text ``document`` of
        ``documents``, summed."""
        d = self.dimensions
        q_rows = [self.data[r * d : (r + 1) * d] for r in range(self.offsets[query], self.offsets[query + 1])]
        d_rows = [documents.data[r * d : (r + 1) * d] for r in range(documents.offsets[document], documents.offsets[document + 1])]
        if not d_rows:
            return 0.0
        return float(sum(max(sum(a * b for a, b in zip(q, r)) for r in d_rows) for q in q_rows))


@dataclass(frozen=True)
class SparseVector:
    """A sparse vocabulary-weight vector (SPLADE): ``indices`` ascending, ``weights`` non-zero."""

    indices: tuple[int, ...]
    weights: tuple[float, ...]
    token_count: int

    def __len__(self) -> int:
        return len(self.indices)

    def as_dict(self) -> dict[int, float]:
        return dict(zip(self.indices, self.weights))

    def dot(self, other: SparseVector) -> float:
        """The dot product over the shared indices (SPLADE's score)."""
        weights = other.as_dict()
        return float(sum(w * weights[i] for i, w in zip(self.indices, self.weights) if i in weights))


@dataclass(frozen=True)
class SparseEmbeddings:
    vectors: tuple[SparseVector, ...]
    """One per text, in order."""
    vocabulary_size: int
    total_tokens: int
    total_ms: float

    def __len__(self) -> int:
        return len(self.vectors)

    def __getitem__(self, index: int) -> SparseVector:
        return self.vectors[index]


# ---- Entities ----------------------------------------------------------------------------------------------------------------------


class Aggregation(enum.IntEnum):
    """How token classification merges tokens into entities."""

    DEFAULT = 0
    NONE = 1
    """One entry per token, labelled with its tag (B-PER)."""
    SIMPLE = 2
    FIRST = 3
    AVERAGE = 4
    MAX = 5


@dataclass(frozen=True)
class Entity:
    """A labelled piece of an input text. ``start`` / ``end`` are character offsets into the Python string: ``text == input[start:end]``."""

    label: str
    text: str
    start: int
    end: int
    score: float
    token_index: int
    """Token classification: the position of the (first) token, special tokens not counted; -1 for entity extraction."""


@dataclass(frozen=True)
class TextEntities:
    entities: tuple[Entity, ...]
    """In text order."""
    token_count: int

    def __len__(self) -> int:
        return len(self.entities)

    def __getitem__(self, index: int) -> Entity:
        return self.entities[index]

    def __iter__(self) -> Any:
        return iter(self.entities)


@dataclass(frozen=True)
class EntityResults:
    texts: tuple[TextEntities, ...]
    """One per input text, in order."""
    total_ms: float

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> TextEntities:
        return self.texts[index]


# ---- Span scoring and typed decisions --------------------------------------------------------------------------------------------


class SegmentRole(enum.IntEnum):
    TEXT = 0
    QUESTION = 1
    OPTION = 2
    MEDIA = 3


class QuestionKind(enum.IntEnum):
    CHOICE = 0
    BINARY = 1
    SCORE = 2


@dataclass(frozen=True)
class SpanScores:
    """Per option (in prompt order) its raw ``scores``, ``probabilities`` (softmax over its question's options) and the question it belongs
    to; per question its best option (an index into the option tuples)."""

    scores: tuple[float, ...]
    probabilities: tuple[float, ...]
    option_questions: tuple[int, ...]
    best_options: tuple[int, ...]
    token_count: int
    total_ms: float


@dataclass(frozen=True)
class DecisionAnswer:
    """The answer to one question. Values that do not apply to the question's kind are None."""

    id: str
    kind: QuestionKind
    choice: str | None
    """Choice questions: the most probable key."""
    score: float | None
    """Score questions: the expected level (0 = the first level)."""
    confidence: float | None
    """Choice / score questions: 0 (no idea) to 1."""
    probability_true: float | None
    """Yes / no questions: the probability of "true"."""
    probabilities: dict[str, float]
    """Calibrated probabilities by option key in the model's order (score keys "0", "1", ...; yes / no keys "true", "false")."""


@dataclass(frozen=True)
class Decisions:
    answers: tuple[DecisionAnswer, ...]
    """One per question, in question order."""
    input_tokens: int
    total_ms: float

    def __len__(self) -> int:
        return len(self.answers)

    def __getitem__(self, key: int | str) -> DecisionAnswer:
        """An answer by position or by question id."""
        if isinstance(key, str):
            for answer in self.answers:
                if answer.id == key:
                    return answer
            raise KeyError(key)
        return self.answers[key]


# ---- Time series -------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Forecast:
    """The forecast of one series: ``mean`` (the point forecast; the median for quantile models) and one row of ``horizon`` values per
    quantile level."""

    mean: array
    quantile_levels: tuple[float, ...]
    quantiles: tuple[array, ...]
    horizon: int

    def quantile(self, level: float) -> array:
        """The forecast at ``level`` (one of :attr:`quantile_levels`, matched to 1e-4)."""
        for value, row in zip(self.quantile_levels, self.quantiles):
            if abs(value - level) < 1e-4:
                return row
        raise KeyError(f"no quantile level {level} (levels: {self.quantile_levels})")


@dataclass(frozen=True)
class Forecasts:
    forecasts: tuple[Forecast, ...]
    """One per series, in order."""
    total_ms: float

    def __len__(self) -> int:
        return len(self.forecasts)

    def __getitem__(self, index: int) -> Forecast:
        return self.forecasts[index]
