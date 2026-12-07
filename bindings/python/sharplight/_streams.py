"""Live transcription and speech conversations: sessions that take audio as it arrives and deliver results on an engine thread."""

from __future__ import annotations

import queue
import threading
import weakref
from collections.abc import Callable, Iterator
from ctypes import byref, c_void_p, sizeof
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Union

from . import _native as n
from ._core import Cancellation, _audio, _call, _float_buffer, _Guard
from ._errors import SharplightError
from ._types import Audio, ConversationText, TranscriptKind, TranscriptUpdate

if TYPE_CHECKING:
    from ._engine import Model

_TRANSCRIBE_TRANSLATE = 1
_LIVE_NO_PARTIALS = 2
_CONVERSATION_SEED, _CONVERSATION_SAMPLING, _CONVERSATION_NO_LISTEN_AFTER = 1, 2, 4

_END = object()


def _finish_handle(finish: Any, handle: int | None, cancellation: Cancellation | None, _callbacks: Any) -> None:
    """Finalizer of a session nobody finished: stop it at once (cancel its own cancellation) and release it. ``_callbacks`` stay alive
    until then."""
    if cancellation is not None:
        try:
            cancellation.cancel()
        except Exception:  # noqa: BLE001
            pass
    finish(handle, None)
    if cancellation is not None:
        cancellation.close()


class _AudioSession:
    """What live transcriptions and conversations share: a handle released by ``finish``, pushes, a guard for the callbacks, the
    cancellation (the caller's, else an own one), and a queue of events for iteration when no callback was given."""

    _push_function = ""
    _finish_function = ""

    def __init__(self, model: Model, cancellation: Cancellation | None, queued: bool) -> None:
        self._model = model  # keeps the model (and its engine) alive while the session runs
        self._own_cancellation = cancellation is None
        self._cancellation = Cancellation() if cancellation is None else cancellation
        self._guard = _Guard(self._cancellation)
        # State the callbacks write: not self, so that a session nobody finished can be collected (its finalizer holds the callbacks).
        self._state = SimpleNamespace(queue=queue.Queue() if queued else None, final="", partial="", text="")
        self._queue: queue.Queue[Any] | None = self._state.queue
        self._lock = threading.Lock()
        self._finished = False
        self._released = False
        self._handle = c_void_p()
        self._finalizer: weakref.finalize | None = None

    def _start(self, function: Any, options: Any, callbacks: Any) -> None:
        library = n.lib()
        self._callbacks = callbacks  # alive until finish() returned
        self._guard.call(getattr(library, function), self._model._live(), byref(options), byref(self._handle))
        self._finalizer = weakref.finalize(
            self,
            _finish_handle,
            getattr(library, self._finish_function),
            self._handle.value,
            self._cancellation if self._own_cancellation else None,
            callbacks,
        )

    def push(self, audio: Audio | Any, sample_rate: int | None = None, channels: int = 1) -> None:
        """Pushes audio: an :class:`Audio`, or float samples (-1..1, interleaved ``channels``; numpy arrays, ``array('f')``, lists) at
        ``sample_rate`` Hz, any rate and channel count (converted to the model's; also changing between pushes). Returns at once: the audio
        is processed on the engine's threads. Push from one thread, or keep the order yourself."""
        if isinstance(audio, Audio):
            sample_rate, channels, audio = audio.sample_rate, audio.channels, audio.samples
        if not sample_rate:
            raise ValueError("sample_rate is required for raw samples")
        floats, count = _float_buffer(audio)
        with self._lock:
            if self._finished:
                raise ValueError("the session is finished")
            try:
                _call(getattr(n.lib(), self._push_function), self._handle, floats, count // max(channels, 1), sample_rate, channels)
            except SharplightError:
                if self._guard.error is not None:
                    raise self._guard.error from None
                raise

    def finish(self) -> None:
        """Ends the input, waits until the rest is delivered and releases the session. Raises the session's error (an exception of a
        callback, :class:`CancelledError` after a cancellation). Nothing to do when it is finished."""
        with self._lock:
            if self._finished:
                return
            self._finished = True
            assert self._finalizer is not None
            self._finalizer.detach()
            try:
                self._guard.call(getattr(n.lib(), self._finish_function), self._handle)
            finally:
                self._released = True
                if self._own_cancellation:
                    self._cancellation.close()
                if self._queue is not None:
                    self._queue.put(_END)

    def cancel(self) -> None:
        """Stops the session soon (cancels its cancellation: the one passed at the start, if any), also while :meth:`finish` waits (from
        a callback or another thread); :meth:`finish` then raises :class:`CancelledError`. Nothing to do once it is released."""
        if self._released:
            return
        try:
            self._cancellation.cancel()
        except SharplightError:  # released meanwhile (handles are never reused)
            pass

    @property
    def finished(self) -> bool:
        return self._finished

    def __enter__(self) -> Any:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is None:
            self.finish()
            return
        self.cancel()  # the body failed: stop at once, its exception wins
        try:
            self.finish()
        except BaseException:  # noqa: BLE001
            pass

    def _events(self) -> Iterator[Any]:
        if self._queue is None:
            raise TypeError("events go to the callbacks given at the start; iterate a session started without them")
        return self._generate()

    def _generate(self) -> Iterator[Any]:
        assert self._queue is not None
        while True:
            item = self._queue.get()
            if item is _END:
                self._queue.put(_END)  # later iterations end at once too
                return
            yield item

    def poll(self) -> list[Any]:
        """The events delivered since the last poll / iteration, without waiting (sessions started without callbacks)."""
        if self._queue is None:
            raise TypeError("events go to the callbacks given at the start")
        items: list[Any] = []
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                return items
            if item is _END:
                self._queue.put(_END)
                return items
            items.append(item)


class LiveTranscription(_AudioSession):
    """A live transcription (:meth:`Model.transcribe_live`): audio pushed as it arrives, text coming back while it runs.

    Updates go to ``on_update`` (on an engine thread; return quickly) or, without it, into the session: iterate it for the
    :class:`TranscriptUpdate` s (it ends once :meth:`finish` returned, so iterate on another thread than the one that pushes, or after
    finishing) or :meth:`poll` it. :attr:`text` is the transcript so far either way. As a context manager it finishes at the end of the
    block (cancels first when the block raised)::

        with model.transcribe_live(language="en") as live:
            for chunk in microphone():
                live.push(chunk, 16000)
        print(live.text)
    """

    _push_function = "sharplight_live_transcription_push"
    _finish_function = "sharplight_live_transcription_finish"

    def __init__(
        self,
        model: Model,
        *,
        language: str | None = None,
        prompt: str | None = None,
        translate: bool = False,
        partials: bool = True,
        update_interval_ms: int = 0,
        max_pending_audio_ms: int = 0,
        agreement_passes: int = 0,
        on_update: Callable[[TranscriptUpdate], None] | None = None,
        cancellation: Cancellation | None = None,
    ) -> None:
        super().__init__(model, cancellation, queued=on_update is None)
        state, sink = self._state, on_update

        def update(_user: Any, pointer: Any) -> None:
            u = pointer.contents
            kind = TranscriptKind(u.kind) if u.kind in TranscriptKind._value2member_map_ else u.kind
            item = TranscriptUpdate(
                kind, n.text(u.text) or "", u.start_ms, u.end_ms, u.received_ms, n.text(u.language)
            )
            if item.kind == TranscriptKind.FINAL:
                state.final += item.text
                state.partial = ""
            else:
                state.partial = item.text
            if sink is not None:
                sink(item)
            else:
                state.queue.put(item)

        callback = n.TRANSCRIPT_CALLBACK(self._guard.wrap(update))
        options = n.LiveTranscriptionOptions()
        options.struct_size = sizeof(n.LiveTranscriptionOptions)
        options.flags = (_TRANSCRIBE_TRANSLATE if translate else 0) | (0 if partials else _LIVE_NO_PARTIALS)
        options.language = n.encode(language)
        options.prompt = n.encode(prompt)
        options.cancellation = self._cancellation.handle
        options.on_update = callback
        options.update_interval_ms = update_interval_ms
        options.max_pending_audio_ms = max_pending_audio_ms
        options.agreement_passes = agreement_passes
        try:
            self._start("sharplight_live_transcription_start", options, callback)
        except BaseException:
            if self._own_cancellation:
                self._cancellation.close()
            raise

    def __iter__(self) -> Iterator[TranscriptUpdate]:
        return self._events()

    def finish(self) -> str:  # type: ignore[override]
        """Ends the input, waits for the last (final) updates and releases the transcription; returns the whole transcript."""
        super().finish()
        return self.text

    @property
    def text(self) -> str:
        """The transcript so far: every final text followed by the latest partial text."""
        return self._state.final + self._state.partial

    @property
    def final_text(self) -> str:
        """The confirmed part of the transcript (it never changes)."""
        return self._state.final

    def __enter__(self) -> LiveTranscription:
        return self


ConversationEvent = Union[ConversationText, Audio]


class SpeechConversation(_AudioSession):
    """A spoken conversation (:meth:`Model.converse`): the user's audio pushed as it arrives, the model's spoken reply and its text coming
    back. A speech-to-speech model (Moshi) listens and speaks at once; a chat model with its own voice (Qwen2.5-Omni, MiniCPM-o) takes the
    pushed audio as one user turn and replies after :meth:`finish` ended the input.

    The reply goes to ``on_text`` (:class:`ConversationText`) / ``on_audio`` (:class:`Audio` chunks, ``start_ms`` from the start of the
    conversation), on an engine thread; without either the session collects them: iterate it (on another thread than the one that pushes,
    or after :meth:`finish`) for :class:`ConversationText` and :class:`Audio` items in order, or :meth:`poll` it. :attr:`text` is the
    reply's text so far either way."""

    _push_function = "sharplight_speech_conversation_push"
    _finish_function = "sharplight_speech_conversation_finish"

    def __init__(
        self,
        model: Model,
        *,
        voice: str | None = None,
        seed: int | None = None,
        listen_after_ms: int = 0,
        listen_after: bool = True,
        chunk_frames: int = 0,
        audio_temperature: float | None = None,
        audio_top_k: int | None = None,
        audio_top_p: float | None = None,
        text_temperature: float | None = None,
        text_top_k: int | None = None,
        text_top_p: float | None = None,
        on_text: Callable[[ConversationText], None] | None = None,
        on_audio: Callable[[Audio], None] | None = None,
        cancellation: Cancellation | None = None,
    ) -> None:
        super().__init__(model, cancellation, queued=on_text is None and on_audio is None)
        state, text_sink, audio_sink = self._state, on_text, on_audio

        def text(_user: Any, piece: bytes | None, time_ms: float) -> None:
            item = ConversationText((piece or b"").decode("utf-8", "replace"), time_ms)
            state.text += item.text
            if text_sink is not None:
                text_sink(item)
            elif audio_sink is None:
                state.queue.put(item)

        def audio(_user: Any, chunk: Any) -> None:
            if audio_sink is not None:
                audio_sink(_audio(chunk))
            elif text_sink is None:
                state.queue.put(_audio(chunk))

        text_callback = n.CONVERSATION_TEXT_CALLBACK(self._guard.wrap(text))
        audio_callback = n.AUDIO_CALLBACK(self._guard.wrap(audio))
        options = n.SpeechConversationOptions()
        options.struct_size = sizeof(n.SpeechConversationOptions)
        flags = 0
        if seed is not None:
            flags |= _CONVERSATION_SEED
            options.seed = seed
        sampling = (audio_temperature, audio_top_k, audio_top_p, text_temperature, text_top_k, text_top_p)
        if any(v is not None for v in sampling):
            # One value set means all of them: the unset ones take Moshi's defaults (audio 0.8 / top-k 250, text 0.7 / top-k 25).
            flags |= _CONVERSATION_SAMPLING
            options.audio_temperature = 0.8 if audio_temperature is None else audio_temperature
            options.audio_top_k = 250 if audio_top_k is None else audio_top_k
            options.audio_top_p = 0.0 if audio_top_p is None else audio_top_p
            options.text_temperature = 0.7 if text_temperature is None else text_temperature
            options.text_top_k = 25 if text_top_k is None else text_top_k
            options.text_top_p = 0.0 if text_top_p is None else text_top_p
        if not listen_after:
            if listen_after_ms:
                raise ValueError("listen_after=False takes no listen_after_ms")
            flags |= _CONVERSATION_NO_LISTEN_AFTER
        options.flags = flags
        options.voice = n.encode(voice)
        options.cancellation = self._cancellation.handle
        options.on_text = text_callback
        options.on_audio = audio_callback
        options.listen_after_ms = listen_after_ms
        options.chunk_frames = chunk_frames
        try:
            self._start("sharplight_speech_conversation_start", options, (text_callback, audio_callback))
        except BaseException:
            if self._own_cancellation:
                self._cancellation.close()
            raise

    def __iter__(self) -> Iterator[ConversationEvent]:
        return self._events()

    @property
    def text(self) -> str:
        """The text the model has spoken so far."""
        return self._state.text

    def __enter__(self) -> SpeechConversation:
        return self
