"""Results of the API as plain Python objects (copied out of the C results, which are released right away)."""

from __future__ import annotations

import enum
from array import array
from dataclasses import dataclass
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

    data: array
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

    samples: array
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
