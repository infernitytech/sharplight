"""Audio tasks of :class:`~sharplight.Model` (docs/c-api.md, "Audio tasks"): voice activity, audio embeddings and zero-shot tagging,
spoken-language identification, source separation, neural codecs, music and audio generation."""

from __future__ import annotations

import ctypes
import os
import weakref
from collections.abc import Callable, Iterable, Iterator
from ctypes import byref, c_float, c_int32, c_size_t, c_void_p, sizeof
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Union

from . import _core as _e
from . import _native as n
from ._generation import _cancellation_for
from ._images import Output
from ._types import Audio, Embeddings, LabelScore
from ._vision import _embeddings, _labels

if TYPE_CHECKING:
    from ._engine import Cancellation

_VAD_NO_PAD, _VAD_SPLIT_AT_LAST = 1, 2
_LONG_AUDIO = {"first": 0, "average": 1, "fusion": 2}
_AUDIO_EMBED_NO_NORMALIZE = 1
_SEPARATION_OVERLAP = 1
_MUSIC_SEED, _MUSIC_GREEDY = 1, 2
_AUDIO_GENERATION_SEED = 1

AudioInput = Union[Audio, str, "os.PathLike[str]", Any]
"""An :class:`Audio`, a WAV file's path, or float samples (-1..1, interleaved; numpy, ``array('f')``, lists) with ``sample_rate``."""


@dataclass(frozen=True)
class AudioProgress:
    step: int
    """Units done: denoising steps, generated code frames, separated segments (0 when the task reports only a fraction)."""
    total_steps: int
    """0 = unknown."""
    fraction: float
    elapsed_ms: float


@dataclass(frozen=True)
class AudioResult:
    """Audio a task produced (decoding, music and audio generation)."""

    audio: Audio
    duration_ms: float
    total_ms: float
    seed: int
    """Generation: the seed the noise or sampling was drawn from; else 0."""


@dataclass(frozen=True)
class VoiceSegment:
    start_ms: float
    end_ms: float
    start_frame: int
    """In frames of the input audio."""
    end_frame: int
    """The frame after the segment's last one."""
    probability: float
    """The mean speech probability of the segment's frames."""


@dataclass(frozen=True)
class VoiceActivity:
    segments: tuple[VoiceSegment, ...]
    """The stretches of speech, in time order."""
    probabilities: memoryview
    """The speech probability (float) of every model frame; frame i covers ``[i * frame_ms, (i + 1) * frame_ms)``."""
    frame_ms: float
    duration_ms: float
    total_ms: float

    def __len__(self) -> int:
        return len(self.segments)

    def __iter__(self) -> Iterator[VoiceSegment]:
        return iter(self.segments)


@dataclass(frozen=True)
class VoiceActivityStreamInfo:
    """The rates and frame length of a :class:`VoiceActivityStream`."""

    sample_rate: int
    """The rate of the mono audio the stream takes."""
    detector_sample_rate: int
    """The detector's own rate; ``frame_samples`` counts samples at this rate."""
    frame_samples: int
    """The detector's samples one probability covers."""
    frame_ms: float
    """The duration one probability covers: probability i covers ``[i * frame_ms, (i + 1) * frame_ms)`` from the start."""


class VoiceActivityStream:
    """A streaming voice activity analysis of one audio stream (:meth:`Model.create_voice_activity_stream`): mono audio pushed in pieces of
    any size as it arrives, the speech probabilities of the frames each piece completed coming back. The state carries over from frame to
    frame, so the probabilities equal those of :meth:`Model.detect_voice` on the same audio, whatever the piece sizes. One stream must not be
    used from two threads at once; several streams of one model may. Unloading the model invalidates it (:class:`InvalidStateError`).
    Release it with :meth:`close`, ``with``, or let the finalizer do it."""

    def __init__(self, model: Any, handle: c_void_p) -> None:
        self._model = model  # keeps the model (and its engine) alive
        self._handle = handle
        self._engine = model.engine
        # The engine releases what is left when it is destroyed: after Engine.close() the handle is not destroyed again.
        self._finalizer = weakref.finalize(self, _destroy_vad_stream, handle.value, self._engine)

    def _live(self) -> c_void_p:
        if not self._finalizer.alive or self._engine.closed:
            raise ValueError("the voice activity stream is closed")
        return self._handle

    @property
    def info(self) -> VoiceActivityStreamInfo:
        """The stream's rates and frame length."""
        raw = n.VadStreamInfo()
        raw.struct_size = sizeof(n.VadStreamInfo)
        _e._call(n.lib().sharplight_vad_stream_get_info, self._live(), byref(raw))
        return VoiceActivityStreamInfo(raw.sample_rate, raw.detector_sample_rate, raw.frame_samples, raw.frame_ms)

    def frame_count(self, samples: int) -> int:
        """How many probabilities pushing ``samples`` more samples returns now."""
        count = c_size_t()
        _e._call(n.lib().sharplight_vad_stream_frame_count, self._live(), samples, byref(count))
        return count.value

    def push(self, samples: Any) -> memoryview:
        """Analyzes the next piece of audio: mono float samples at the stream's rate (an ``array('f')``, numpy array, memoryview or
        sequence of numbers; any number, also none). Returns the probabilities of the frames it completed, in time order, as a float
        memoryview (the samples of an incomplete frame wait for the next call). After a failure call :meth:`reset`."""
        floats, count = _e._float_buffer(samples)
        handle = self._live()
        capacity = self.frame_count(count)
        out = (c_float * max(capacity, 1))()
        written = c_size_t()
        _e._call(n.lib().sharplight_vad_stream_push, handle, floats, count, out, capacity, byref(written))
        return memoryview(bytearray(out)[: written.value * 4]).cast("f")

    def flush(self) -> memoryview:
        """Ends the audio: completes the last, partial frame with zeros (as :meth:`Model.detect_voice` does at the end of a recording),
        returns its probability (none without a partial frame, up to 2 when resampling) and starts the stream over as :meth:`reset` does."""
        out = (c_float * 2)()
        written = c_size_t()
        _e._call(n.lib().sharplight_vad_stream_flush, self._live(), out, 2, byref(written))
        return memoryview(bytearray(out)[: written.value * 4]).cast("f")

    def reset(self) -> None:
        """Starts over: clears the detector's state, the context and the buffered samples (the next probability is frame 0 again)."""
        _e._call(n.lib().sharplight_vad_stream_reset, self._live())

    def close(self) -> None:
        self._finalizer()

    @property
    def closed(self) -> bool:
        return not self._finalizer.alive

    def __enter__(self) -> VoiceActivityStream:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _destroy_vad_stream(handle: int | None, engine: Any) -> None:
    if not engine.closed:
        n.lib().sharplight_vad_stream_destroy(handle, None)


@dataclass(frozen=True)
class AudioClassification:
    labels: tuple[LabelScore, ...]
    """Best first; ``index`` is the label's position in the call's labels, ``logit`` the scaled similarity."""
    total_ms: float

    @property
    def label(self) -> str | None:
        return self.labels[0].label if self.labels else None


@dataclass(frozen=True)
class LanguageIdentification:
    """The result of :meth:`identify_language`."""

    languages: tuple[LabelScore, ...]
    """Best first: ``label`` the language (an ISO 639 code such as ``"en"``, or the candidate's spelling), ``score`` its probability,
    ``index`` its position in the model's languages, ``logit`` the model's raw output."""
    total_ms: float

    @property
    def language(self) -> str | None:
        """The most likely language; None when there is none."""
        return self.languages[0].label if self.languages else None

    def __len__(self) -> int:
        return len(self.languages)

    def __iter__(self) -> Iterator[LabelScore]:
        return iter(self.languages)


@dataclass(frozen=True)
class Stem:
    name: str
    audio: Audio


@dataclass(frozen=True)
class Separation:
    stems: tuple[Stem, ...]
    """In the model's order (``drums``, ``bass``, ``other``, ``vocals``, ...)."""
    total_ms: float

    def __len__(self) -> int:
        return len(self.stems)

    def __iter__(self) -> Iterator[Stem]:
        return iter(self.stems)

    def __getitem__(self, key: int | str) -> Stem:
        if isinstance(key, str):
            for stem in self.stems:
                if stem.name == key:
                    return stem
            raise KeyError(key)
        return self.stems[key]


@dataclass(frozen=True)
class AudioCodes:
    """Discrete codes of a neural codec: ``codebooks`` x ``frames`` int32, codebook-major (``codes[codebook * frames + frame]``). Build one
    from your own codes with ``AudioCodes(codes, codebooks, frames)`` (or :meth:`from_numpy`) for :meth:`Model.decode_audio`."""

    codes: Any
    codebooks: int
    frames: int
    scales: tuple[float, ...] = ()
    """Normalizing codecs (EnCodec 48 kHz): one scale per chunk of the audio."""
    frame_rate: float = 0.0
    sample_rate: int = 0
    channels: int = 0
    codebook_count: int = 0
    """Codebooks the codec has."""
    codebook_size: int = 0
    total_ms: float = 0.0

    def to_numpy(self) -> Any:
        """``(codebooks, frames)`` int32 array (a view; needs numpy)."""
        import numpy

        return numpy.frombuffer(self.codes, dtype=numpy.int32).reshape(self.codebooks, self.frames)

    @staticmethod
    def from_numpy(codes: Any, scales: Iterable[float] = ()) -> AudioCodes:
        import numpy

        a = numpy.ascontiguousarray(codes, dtype=numpy.int32)
        if a.ndim != 2:
            raise ValueError("codes are a (codebooks, frames) array")
        return AudioCodes(a.reshape(-1), a.shape[0], a.shape[1], tuple(scales))


AudioProgressCallback = Callable[[AudioProgress], None]


def _audio_in(audio: AudioInput, sample_rate: int | None, channels: int) -> tuple[Any, int, int, int]:
    """Float samples (a ctypes array), frames, sample rate and channels of an audio argument."""
    if isinstance(audio, (str, os.PathLike)):
        from .audio import read_wav

        audio = read_wav(audio)
    if isinstance(audio, Audio):
        sample_rate, channels, audio = audio.sample_rate, audio.channels, audio.samples
    if not sample_rate:
        raise ValueError("sample_rate is required for raw samples")
    floats, count = _e._float_buffer(audio)
    channels = max(channels, 1)
    return floats, count // channels, sample_rate, channels


def _audio_progress(guard: Any, on_progress: AudioProgressCallback | None) -> Any:
    if on_progress is None:
        return n.AUDIO_PROGRESS_CALLBACK()
    sink = on_progress

    def report(_user: Any, p: Any) -> None:
        c = p.contents
        sink(AudioProgress(c.step, c.total_steps, c.fraction, c.elapsed_ms))

    return n.AUDIO_PROGRESS_CALLBACK(guard.wrap(report))


def _samples(output: Output, address: int | None, frames: int, channels: int) -> Any:
    return output.view(address, frames * channels * 4, "f")


def _audio_result(pointer: c_void_p, output: Output) -> AudioResult:
    r = _e._result(pointer, n.AudioResult)
    audio = Audio(_samples(output, r.samples, r.frames, r.channels), r.sample_rate, r.channels)
    return AudioResult(audio, r.duration_ms, r.total_ms, r.seed if _e._has(r, "seed") else 0)


def _long_audio(value: str | int) -> int:
    if isinstance(value, str):
        try:
            return _LONG_AUDIO[value]
        except KeyError:
            raise ValueError(f"long_audio is one of {sorted(_LONG_AUDIO)}") from None
    return int(value)


class _AudioTasks:
    """The audio task methods of :class:`~sharplight.Model`."""

    def _live(self) -> c_void_p:  # implemented by Model
        raise NotImplementedError

    def detect_voice(
        self,
        audio: AudioInput,
        sample_rate: int | None = None,
        channels: int = 1,
        *,
        threshold: float = 0.0,
        negative_threshold: float = 0.0,
        min_speech_ms: int = 0,
        max_speech_ms: int = 0,
        min_silence_ms: int = 0,
        speech_pad_ms: int | None = None,
        split_at_last: bool = False,
        cancellation: Cancellation | None = None,
    ) -> VoiceActivity:
        """Finds the speech in a recording on a voice activity model (task ``"voice-activity"``: Silero VAD). 0 = the default (threshold
        0.5, segments of 250 ms and more, 100 ms of silence ends one, 30 ms padding; ``speech_pad_ms=0`` pads nothing)."""
        floats, frames, rate, ch = _audio_in(audio, sample_rate, channels)
        options = n.VadOptions()
        options.struct_size = sizeof(n.VadOptions)
        options.flags = (_VAD_SPLIT_AT_LAST if split_at_last else 0) | (_VAD_NO_PAD if speech_pad_ms == 0 else 0)
        options.cancellation = _e._cancellation_handle(cancellation)
        options.threshold, options.negative_threshold = threshold, negative_threshold
        options.min_speech_ms, options.max_speech_ms, options.min_silence_ms = min_speech_ms, max_speech_ms, min_silence_ms
        options.speech_pad_ms = speech_pad_ms or 0
        pointer = c_void_p()
        _e._call(n.lib().sharplight_model_detect_voice, self._live(), floats, frames, rate, ch, byref(options), byref(pointer))
        try:
            r = _e._result(pointer, n.VadResult)
            segments = []
            for i in range(r.segment_count):
                s = n.at(r.segments, r.segment_size, i, n.VoiceSegment)
                segments.append(VoiceSegment(s.start_ms, s.end_ms, s.start_frame, s.end_frame, s.probability))
            probabilities: Any = memoryview(bytearray(ctypes.string_at(r.probabilities, r.probability_count * 4))).cast("f")
            return VoiceActivity(tuple(segments), probabilities, r.frame_ms, r.duration_ms, r.total_ms)
        finally:
            _e._free(pointer)

    def create_voice_activity_stream(self, sample_rate: int = 0) -> VoiceActivityStream:
        """Starts a streaming voice activity analysis on a voice activity model (task ``"voice-activity"``): mono audio at ``sample_rate``
        Hz (1000..768000; 0 = the detector's own rate; other rates are resampled on the fly) pushed in pieces of any size
        (:meth:`VoiceActivityStream.push`). The stream keeps this model alive."""
        handle = c_void_p()
        _e._call(n.lib().sharplight_vad_stream_create, self._live(), sample_rate, byref(handle))
        return VoiceActivityStream(self, handle)

    def embed_audio(
        self,
        audio: AudioInput,
        sample_rate: int | None = None,
        channels: int = 1,
        *,
        long_audio: str | int = "first",
        normalize: bool = True,
        cancellation: Cancellation | None = None,
    ) -> Embeddings:
        """Embeds a recording on an audio embedding model (task ``"audio-embedding"``: CLAP); one embedding. ``long_audio``: what a model of
        fixed-length clips does with longer audio (``"first"`` clip, ``"average"`` of every clip, ``"fusion"``)."""
        floats, frames, rate, ch = _audio_in(audio, sample_rate, channels)
        output = Output()
        options = n.AudioEmbeddingOptions()
        options.struct_size = sizeof(n.AudioEmbeddingOptions)
        options.flags = 0 if normalize else _AUDIO_EMBED_NO_NORMALIZE
        options.cancellation = _e._cancellation_handle(cancellation)
        options.long_audio = _long_audio(long_audio)
        options.output = output.pointer()
        pointer = c_void_p()
        _e._call(n.lib().sharplight_model_embed_audio, self._live(), floats, frames, rate, ch, byref(options), byref(pointer))
        try:
            return _embeddings(pointer, output)
        finally:
            _e._free(pointer)

    def embed_audio_text(
        self, texts: str | Iterable[str], *, normalize: bool = True, cancellation: Cancellation | None = None
    ) -> Embeddings:
        """Embeds captions ("the sound of a dog barking") into the audio embedding space of an audio embedding model, comparable with
        :meth:`embed_audio`'s vectors."""
        items = [texts] if isinstance(texts, str) else list(texts)
        output = Output()
        options = n.AudioEmbeddingOptions()
        options.struct_size = sizeof(n.AudioEmbeddingOptions)
        options.flags = 0 if normalize else _AUDIO_EMBED_NO_NORMALIZE
        options.cancellation = _e._cancellation_handle(cancellation)
        options.output = output.pointer()
        pointer = c_void_p()
        _e._call(n.lib().sharplight_model_embed_audio_text, self._live(), n.string_array(items), len(items), byref(options), byref(pointer))
        try:
            return _embeddings(pointer, output)
        finally:
            _e._free(pointer)

    def classify_audio(
        self,
        audio: AudioInput,
        labels: Iterable[str],
        sample_rate: int | None = None,
        channels: int = 1,
        *,
        top_k: int = 0,
        long_audio: str | int = "first",
        cancellation: Cancellation | None = None,
    ) -> AudioClassification:
        """Scores a recording against candidate labels ("a dog barking", ...) on an audio embedding model (zero-shot audio tagging; scores
        are the softmax over the labels). ``top_k``: the best k (0 = all)."""
        floats, frames, rate, ch = _audio_in(audio, sample_rate, channels)
        items = list(labels)
        options = n.AudioClassificationOptions()
        options.struct_size = sizeof(n.AudioClassificationOptions)
        options.cancellation = _e._cancellation_handle(cancellation)
        options.top_k = top_k
        options.long_audio = _long_audio(long_audio)
        pointer = c_void_p()
        _e._call(
            n.lib().sharplight_model_classify_audio,
            self._live(),
            floats,
            frames,
            rate,
            ch,
            n.string_array(items),
            len(items),
            byref(options),
            byref(pointer),
        )
        try:
            r = _e._result(pointer, n.AudioClassificationResult)
            return AudioClassification(_labels(r.labels, r.label_size, r.label_count), r.total_ms)
        finally:
            _e._free(pointer)

    def identify_language(
        self,
        audio: AudioInput,
        sample_rate: int | None = None,
        channels: int = 1,
        *,
        candidates: Iterable[str] | None = None,
        top_k: int = 0,
        cancellation: Cancellation | None = None,
    ) -> LanguageIdentification:
        """Identifies the spoken language of a recording on a spoken-language identification model (task
        ``"spoken-language-identification"``; up to the model's first 30 s are analyzed): the languages best first with their probabilities.
        ``candidates`` restricts the answer (ISO 639 codes, BCP-47 locales such as ``"en-US"`` or English names), reported in their
        spelling with the probabilities renormalized over them; unknown ones are left out, and none known is an
        :class:`InvalidArgumentError`. None or empty = every language of the model. ``top_k``: the best k (0 = all)."""
        floats, frames, rate, ch = _audio_in(audio, sample_rate, channels)
        items = [candidates] if isinstance(candidates, str) else list(candidates or ())
        names = n.string_array(items)
        options = n.LanguageIdOptions()
        options.struct_size = sizeof(n.LanguageIdOptions)
        options.cancellation = _e._cancellation_handle(cancellation)
        if items:
            options.candidates = ctypes.cast(names, n.c_char_pp)
        options.candidate_count = len(items)
        options.top_k = top_k
        pointer = c_void_p()
        _e._call(n.lib().sharplight_model_identify_language, self._live(), floats, frames, rate, ch, byref(options), byref(pointer))
        try:
            r = _e._result(pointer, n.AudioClassificationResult)
            return LanguageIdentification(_labels(r.labels, r.label_size, r.label_count), r.total_ms)
        finally:
            _e._free(pointer)

    def separate_audio(
        self,
        audio: AudioInput,
        sample_rate: int | None = None,
        channels: int = 1,
        *,
        overlap: float | None = None,
        on_progress: AudioProgressCallback | None = None,
        cancellation: Cancellation | None = None,
    ) -> Separation:
        """Separates a mixture into its stems on a separation model (task ``"audio-separation"``: Demucs), at the model's rate and
        channels. ``overlap``: the fraction of a segment shared with the next (default 0.25)."""
        floats, frames, rate, ch = _audio_in(audio, sample_rate, channels)
        with _cancellation_for(cancellation, on_progress is not None) as cancel:
            guard = _e._Guard(cancel)
            output = Output()
            options = n.SeparationOptions()
            options.struct_size = sizeof(n.SeparationOptions)
            if overlap is not None:
                options.flags = _SEPARATION_OVERLAP
                options.overlap = overlap
            options.cancellation = _e._cancellation_handle(cancel)
            callback = _audio_progress(guard, on_progress)
            options.on_progress = callback
            options.output = output.pointer()
            pointer = c_void_p()
            guard.call(n.lib().sharplight_model_separate_audio, self._live(), floats, frames, rate, ch, byref(options), byref(pointer))
        try:
            r = _e._result(pointer, n.SeparationResult)
            stems = []
            for i in range(r.stem_count):
                s = n.at(r.stems, r.stem_size, i, n.AudioStem)
                samples = _samples(output, s.samples, s.frames, s.channels)
                stems.append(Stem(n.text(s.name) or "", Audio(samples, s.sample_rate, s.channels)))
            return Separation(tuple(stems), r.total_ms)
        finally:
            _e._free(pointer)

    def encode_audio(
        self,
        audio: AudioInput,
        sample_rate: int | None = None,
        channels: int = 1,
        *,
        codebooks: int = 0,
        cancellation: Cancellation | None = None,
    ) -> AudioCodes:
        """Encodes a recording to discrete codes on a neural codec (task ``"audio-codec"``: EnCodec, DAC, Mimi, SNAC, ...). ``codebooks``:
        how many to keep (the bit rate; 0 = the codec's default)."""
        floats, frames, rate, ch = _audio_in(audio, sample_rate, channels)
        output = Output()
        options = n.AudioCodecOptions()
        options.struct_size = sizeof(n.AudioCodecOptions)
        options.cancellation = _e._cancellation_handle(cancellation)
        options.codebooks = codebooks
        options.output = output.pointer()
        pointer = c_void_p()
        _e._call(n.lib().sharplight_model_encode_audio, self._live(), floats, frames, rate, ch, byref(options), byref(pointer))
        try:
            r = _e._result(pointer, n.AudioCodes)
            codes = output.view(r.codes, r.codebooks * r.frames * 4, "i")
            scales = tuple(ctypes.cast(r.scales, ctypes.POINTER(c_float))[i] for i in range(r.scale_count)) if r.scales else ()
            return AudioCodes(
                codes, r.codebooks, r.frames, scales, r.frame_rate, r.sample_rate, r.channels, r.codebook_count, r.codebook_size, r.total_ms
            )
        finally:
            _e._free(pointer)

    def decode_audio(self, codes: AudioCodes, *, cancellation: Cancellation | None = None) -> AudioResult:
        """Decodes codes back to audio at the codec's rate and channels (fewer codebooks than the codec has: lower quality)."""
        view = memoryview(codes.codes)
        if view.nbytes != codes.codebooks * codes.frames * 4:
            raise ValueError(f"{view.nbytes} bytes of codes for {codes.codebooks} x {codes.frames} int32 codes")
        values = (c_int32 * (codes.codebooks * codes.frames)).from_buffer_copy(view.cast("B"))
        scales = (c_float * len(codes.scales))(*codes.scales)
        struct = n.AudioCodes()
        struct.struct_size = sizeof(n.AudioCodes)
        struct.codebooks = codes.codebooks
        struct.frames = codes.frames
        struct.codes = ctypes.addressof(values)
        if codes.scales:
            struct.scale_count = len(codes.scales)
            struct.scales = ctypes.addressof(scales)
        output = Output()
        options = n.AudioCodecOptions()
        options.struct_size = sizeof(n.AudioCodecOptions)
        options.cancellation = _e._cancellation_handle(cancellation)
        options.output = output.pointer()
        pointer = c_void_p()
        _e._call(n.lib().sharplight_model_decode_audio, self._live(), byref(struct), byref(options), byref(pointer))
        del values, scales
        try:
            return _audio_result(pointer, output)
        finally:
            _e._free(pointer)

    def generate_music(
        self,
        prompt: str,
        *,
        duration_ms: int = 0,
        seed: int | None = None,
        greedy: bool = False,
        guidance_scale: float = 0.0,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 0.0,
        melody: Audio | None = None,
        on_progress: AudioProgressCallback | None = None,
        on_audio: Callable[[Audio], None] | None = None,
        cancellation: Cancellation | None = None,
    ) -> AudioResult:
        """Generates music for ``prompt`` (genre, instruments, mood) on a music model (task ``"music-generation"``: MusicGen). 0 = the
        model's default (10 s). ``melody``: a reference melody (melody models). ``on_audio`` receives preview pieces while it generates."""
        with _cancellation_for(cancellation, on_progress is not None or on_audio is not None) as cancel:
            guard = _e._Guard(cancel)
            output = Output()
            options = n.MusicOptions()
            options.struct_size = sizeof(n.MusicOptions)
            flags = _MUSIC_GREEDY if greedy else 0
            if seed is not None:
                flags |= _MUSIC_SEED
                options.seed = seed
            options.flags = flags
            options.cancellation = _e._cancellation_handle(cancel)
            progress_callback = _audio_progress(guard, on_progress)
            options.on_progress = progress_callback
            audio_callback = n.AUDIO_CALLBACK()
            if on_audio is not None:
                sink = on_audio
                audio_callback = n.AUDIO_CALLBACK(guard.wrap(lambda _u, chunk: sink(_e._audio(chunk))))
            options.on_audio = audio_callback
            keep: Any = None
            if melody is not None:
                keep, count = _e._float_buffer(melody.samples)
                options.melody_samples = keep
                options.melody_frames = count // max(melody.channels, 1)
                options.melody_sample_rate = melody.sample_rate
                options.melody_channels = melody.channels
            options.duration_ms = duration_ms
            options.guidance_scale, options.temperature, options.top_k, options.top_p = guidance_scale, temperature, top_k, top_p
            options.output = output.pointer()
            pointer = c_void_p()
            guard.call(n.lib().sharplight_model_generate_music, self._live(), n.encode(prompt), byref(options), byref(pointer))
            del keep
        try:
            return _audio_result(pointer, output)
        finally:
            _e._free(pointer)

    def generate_audio(
        self,
        prompt: str,
        *,
        negative_prompt: str | None = None,
        lyrics: str | None = None,
        language: str | None = None,
        duration_ms: int = 0,
        steps: int = 0,
        seed: int | None = None,
        guidance_scale: float = 0.0,
        shift: float = 0.0,
        on_progress: AudioProgressCallback | None = None,
        cancellation: Cancellation | None = None,
    ) -> AudioResult:
        """Generates music or sound for ``prompt`` on an audio generation model (task ``"audio-generation"``: Stable Audio, ACE-Step).
        ``lyrics`` with the model's section tags (``[verse]``) for models that sing. 0 = the model's default (10 s)."""
        with _cancellation_for(cancellation, on_progress is not None) as cancel:
            guard = _e._Guard(cancel)
            output = Output()
            options = n.AudioGenerationOptions()
            options.struct_size = sizeof(n.AudioGenerationOptions)
            if seed is not None:
                options.flags = _AUDIO_GENERATION_SEED
                options.seed = seed
            options.cancellation = _e._cancellation_handle(cancel)
            callback = _audio_progress(guard, on_progress)
            options.on_progress = callback
            options.negative_prompt = n.encode(negative_prompt)
            options.lyrics = n.encode(lyrics)
            options.language = n.encode(language)
            options.duration_ms, options.steps = duration_ms, steps
            options.guidance_scale, options.shift = guidance_scale, shift
            options.output = output.pointer()
            pointer = c_void_p()
            guard.call(n.lib().sharplight_model_generate_audio, self._live(), n.encode(prompt), byref(options), byref(pointer))
        try:
            return _audio_result(pointer, output)
        finally:
            _e._free(pointer)

