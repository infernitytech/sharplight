"""Engine, Model and Cancellation: the Python face of the C API's handles."""

from __future__ import annotations

import ctypes
import logging
import os
import queue
import sys
import threading
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from ctypes import byref, c_void_p, cast, sizeof
from pathlib import Path
from typing import Any, Union

from . import _native as n
from ._audio_tasks import _AudioTasks
from ._core import (
    Cancellation,
    _audio,
    _call,
    _cancellation_handle,
    _copy_floats,
    _float_buffer,
    _free,
    _Guard,
    _has,
    _image,
    _json_text,
    _output,
    _result,
)
from ._generation import _GenerationTasks
from ._streams import LiveTranscription, SpeechConversation
from ._text_tasks import _classifications, _TextTasks
from ._types import (
    Audio,
    ChatResult,
    Classifications,
    ConversationText,
    Device,
    DeviceKind,
    Embeddings,
    FinishReason,
    Fit,
    FitVerdict,
    LoadStatistics,
    LogLevel,
    ModelInfo,
    ModelState,
    Phase,
    PrecompileResult,
    Progress,
    Reranking,
    RestartRequired,
    Speech,
    TaskInfo,
    ToolCall,
    Transcription,
    TranscriptionSegment,
    TranscriptUpdate,
)
from ._vision import _VisionTasks

_logger = logging.getLogger("sharplight")

Message = Union[str, Mapping[str, Any]]
Messages = Union[str, Sequence[Message]]
PathLike = Union[str, "os.PathLike[str]"]

_PART_TEXT, _PART_IMAGE, _PART_AUDIO, _PART_VIDEO = 1, 2, 3, 4
_VIDEO_NO_AUDIO = 1
_MODEL_CPU_OFFLOAD = 1
_PRECOMPILE_INTO_PACKAGE = 1
_CHAT_SEED, _CHAT_JSON_OBJECT, _CHAT_NO_SCHEMA_HINT, _CHAT_THINKING = 1, 2, 4, 8
_TOOL_STRICT = 1
_TOOL_CHOICES = {"auto": 0, "none": 1, "required": 2}
_TRANSCRIBE_TRANSLATE = 1
_EMBED_QUERY, _EMBED_DOCUMENT, _EMBED_NO_TRUNCATE = 1, 2, 4
_SPEECH_SEED = 1


def _default_storage_root() -> Path:
    env = os.environ.get("SHARPLIGHT_PYTHON_STORAGE")
    if env:
        return Path(env)
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "Sharplight" / "python"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "Sharplight" / "python"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "sharplight" / "python"


_PY_LEVELS = {1: 5, 2: logging.DEBUG, 3: logging.INFO, 4: logging.WARNING, 5: logging.ERROR}


def _level_of_logger() -> LogLevel:
    level = _logger.getEffectiveLevel()
    if level <= 5:
        return LogLevel.TRACE
    if level <= logging.DEBUG:
        return LogLevel.DEBUG
    if level <= logging.INFO:
        return LogLevel.INFO
    if level <= logging.WARNING:
        return LogLevel.WARNING
    return LogLevel.ERROR


def _progress_callback(guard: _Guard, progress: Callable[[Progress], None] | None) -> Any:
    if progress is None:
        return n.PROGRESS_CALLBACK()

    def report(_user: Any, p: Any) -> None:
        c = p.contents
        progress(Progress(Phase(c.phase) if c.phase in Phase._value2member_map_ else c.phase, c.completed, c.total, c.cached, n.text(c.device)))

    return n.PROGRESS_CALLBACK(guard.wrap(report))


def _model_options(
    path: PathLike,
    task: str | None,
    device: str | None,
    context_length: int,
    slots: int,
    kv_tokens: int,
    kv_type: str | None,
    batch_tokens: int,
    projector: PathLike | None,
    cpu_offload: bool,
    image_tokens: int = 0,
    default_image_tokens: int = 0,
) -> n.ModelOptions:
    options = n.ModelOptions()
    options.struct_size = sizeof(n.ModelOptions)
    options.flags = _MODEL_CPU_OFFLOAD if cpu_offload else 0
    options.path = n.encode(os.path.abspath(os.fspath(path)))
    options.task = n.encode(task)
    options.device = n.encode(device)
    options.kv_type = n.encode(kv_type)
    options.projector = n.encode(os.path.abspath(os.fspath(projector)) if projector is not None else None)
    options.kv_tokens = kv_tokens
    options.context_length = context_length
    options.slots = slots
    options.batch_tokens = batch_tokens
    options.image_tokens = image_tokens
    options.default_image_tokens = default_image_tokens
    return options


def _image_budget(detail: str | None, max_tokens: int | None) -> int:
    """``sharplight_chat_part.image_tokens`` of an image part's ``detail`` ("auto", "low", "high"; OpenAI's ``image_url.detail``) and
    ``max_tokens`` (the most tokens the image becomes), which wins when both are given."""
    if max_tokens is not None:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 0 < max_tokens <= 0x7FFFFFFF:
            raise ValueError(f"an image part's 'max_tokens' is a positive token count, not {max_tokens!r}")
        return max_tokens
    if detail is None or detail == "auto":
        return 0
    if detail == "low":
        return n.IMAGE_DETAIL_LOW
    if detail == "high":
        return n.IMAGE_DETAIL_HIGH
    raise ValueError(f"an image part's 'detail' is 'auto', 'low' or 'high', not {detail!r}")


class Engine:
    """A Sharplight engine: providers, devices and the models loaded through it.

    ``storage_root`` is the folder the engine writes compiled kernels to (shared by several engines and processes); by default a
    ``sharplight/python`` folder in the user's cache directory (``SHARPLIGHT_PYTHON_STORAGE`` overrides it). ``providers`` limits the
    execution providers (``"metal"``, ``"vulkan"``, ``"cuda"``, ``"cpu"``); all of them by default.

    Log messages go to the ``sharplight`` logger of :mod:`logging` (at the level that logger has when the engine is created, or
    ``log_level``), or to ``on_log(level, category, message)``. ``vulkan_library``, ``vulkan_devices``, ``device_memory_limit``,
    ``max_allocation`` and ``feature_toggles`` (``{"LOAD_TIMING": "1"}`` or ``["LOAD_TIMING=1"]``) are process-wide settings
    (docs/c-api.md, "Process-wide settings").
    """

    def __init__(
        self,
        storage_root: PathLike | None = None,
        *,
        providers: Sequence[str] | None = None,
        log_level: LogLevel | int | None = None,
        on_log: Callable[[LogLevel, str, str], None] | None = None,
        vulkan_library: PathLike | None = None,
        vulkan_devices: Sequence[int] | None = None,
        device_memory_limit: int = 0,
        max_allocation: int = 0,
        feature_toggles: Mapping[str, object] | Sequence[str] | None = None,
        library: PathLike | None = None,
    ) -> None:
        lib = n.load_library(library) if library is not None else n.lib()
        root = Path(storage_root) if storage_root is not None else _default_storage_root()
        root = root.expanduser().absolute()
        root.mkdir(parents=True, exist_ok=True)

        options = n.EngineOptions()
        options.struct_size = sizeof(n.EngineOptions)
        options.abi_version = n.ABI_VERSION
        options.storage_root = n.encode(root)
        keep: list[Any] = []
        if providers:
            array_ = n.string_array(list(providers))
            keep.append(array_)
            options.providers = array_
            options.provider_count = len(providers)
        options.log_level = int(log_level if log_level is not None else _level_of_logger())

        sink = on_log if on_log is not None else _log_to_logging

        def log(_user: Any, level: int, category: bytes | None, message: bytes | None) -> None:
            try:
                sink(LogLevel(level) if level in LogLevel._value2member_map_ else level, n.text(category) or "", n.text(message) or "")
            except BaseException:  # noqa: BLE001 - must not unwind into the library
                pass

        callback = n.LOG_CALLBACK(log)
        options.log_callback = callback
        if vulkan_library is not None:
            options.vulkan_library = n.encode(vulkan_library)
        if vulkan_devices:
            devices = (ctypes.c_uint32 * len(vulkan_devices))(*vulkan_devices)
            keep.append(devices)
            options.vulkan_devices = devices
            options.vulkan_device_count = len(vulkan_devices)
        options.device_memory_limit = device_memory_limit
        options.max_allocation = max_allocation
        if feature_toggles:
            if isinstance(feature_toggles, Mapping):
                toggles = [f"{k}={v}" for k, v in feature_toggles.items()]
            else:
                toggles = list(feature_toggles)
            toggle_array = n.string_array(toggles)
            keep.append(toggle_array)
            options.feature_toggles = toggle_array
            options.feature_toggle_count = len(toggles)

        handle = c_void_p()
        _call(lib.sharplight_engine_create, byref(options), byref(handle))
        self._handle = handle
        self._storage_root = root
        # The log callback lives until the engine is destroyed; the finalizer runs at interpreter exit at the latest, before Python
        # can no longer take callbacks.
        self._finalizer = weakref.finalize(self, _destroy_engine, handle.value, callback)

    @property
    def handle(self) -> c_void_p:
        return self._handle

    @property
    def storage_root(self) -> Path:
        return self._storage_root

    def close(self) -> None:
        """Cancels the engine's loads, waits for its running calls and destroys it with its models."""
        self._finalizer()

    @property
    def closed(self) -> bool:
        return not self._finalizer.alive

    def __enter__(self) -> Engine:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _live(self) -> c_void_p:
        if not self._finalizer.alive:
            raise ValueError("the engine is closed")
        return self._handle

    # ---- Devices ------------------------------------------------------------------------------------------------------------------

    @property
    def devices(self) -> list[Device]:
        """The devices of the available providers, GPUs first. Opens no device."""
        pointer = c_void_p()
        _call(n.lib().sharplight_engine_get_devices, self._live(), byref(pointer))
        try:
            devices = _result(pointer, n.DeviceList)
            return [_device(n.at(devices.devices, devices.device_size, i, n.Device)) for i in range(devices.count)]
        finally:
            _free(pointer)

    def select_device(self, selection: str | None = "auto") -> Device:
        """Resolves a device selection: ``"auto"``, ``"gpu"``, ``"cpu"``, a provider name, a GPU index or a device id."""
        pointer = c_void_p()
        _call(n.lib().sharplight_engine_select_device, self._live(), n.encode(selection), byref(pointer))
        try:
            return _device(_result(pointer, n.Device))
        finally:
            _free(pointer)

    def restart_required(self) -> RestartRequired:
        """After a :class:`DeviceLostError`: whether the device can be used again in this process (reload the model) or not (restart)."""
        pointer = c_void_p()
        _call(n.lib().sharplight_engine_get_restart_required, self._live(), byref(pointer))
        try:
            r = _result(pointer, n.RestartRequired)
            return RestartRequired(bool(r.restart_required), n.text(r.device_id), n.text(r.reason), r.device_count)
        finally:
            _free(pointer)

    # ---- Models -------------------------------------------------------------------------------------------------------------------

    def plan_fit(
        self,
        path: PathLike,
        *,
        task: str | None = None,
        device: str | None = None,
        context_length: int = 0,
        slots: int = 0,
        kv_tokens: int = 0,
        kv_type: str | None = None,
        batch_tokens: int = 0,
        projector: PathLike | None = None,
        cpu_offload: bool = False,
        image_tokens: int = 0,
        default_image_tokens: int = 0,
    ) -> Fit:
        """Whether a model with these options fits the device it would load on. Reads only the start of the file; loads nothing."""
        options = _model_options(
            path, task, device, context_length, slots, kv_tokens, kv_type, batch_tokens, projector, cpu_offload, image_tokens, default_image_tokens
        )
        pointer = c_void_p()
        _call(n.lib().sharplight_engine_plan_fit, self._live(), byref(options), byref(pointer))
        try:
            f = _result(pointer, n.Fit)
            return Fit(
                FitVerdict(f.verdict),
                bool(f.loads_as_configured),
                f.required_bytes,
                f.available_bytes,
                f.free_bytes,
                f.total_bytes,
                f.reserve_bytes,
                f.weight_bytes,
                f.kv_bytes,
                f.activation_bytes,
                f.cpu_share,
                n.text(f.device_id),
                n.text(f.device_name),
            )
        finally:
            _free(pointer)

    def precompile(
        self,
        path: PathLike,
        *,
        task: str | None = None,
        device: str | None = None,
        context_length: int = 0,
        slots: int = 0,
        kv_tokens: int = 0,
        kv_type: str | None = None,
        batch_tokens: int = 0,
        projector: PathLike | None = None,
        cpu_offload: bool = False,
        image_tokens: int = 0,
        default_image_tokens: int = 0,
        into_package: bool = False,
        progress: Callable[[Progress], None] | None = None,
        cancellation: Cancellation | None = None,
    ) -> PrecompileResult:
        """Compiles the model's kernels and device programs for the device it would load on and stores them, so later loads with the same
        options compile nothing. Uploads no weights."""
        model = _model_options(
            path, task, device, context_length, slots, kv_tokens, kv_type, batch_tokens, projector, cpu_offload, image_tokens, default_image_tokens
        )
        own = cancellation is None and progress is not None
        cancel = Cancellation() if own else cancellation
        try:
            guard = _Guard(cancel)
            options = n.PrecompileOptions()
            options.struct_size = sizeof(n.PrecompileOptions)
            options.flags = _PRECOMPILE_INTO_PACKAGE if into_package else 0
            callback = _progress_callback(guard, progress)
            options.progress = callback
            options.cancellation = _cancellation_handle(cancel)
            pointer = c_void_p()
            guard.call(n.lib().sharplight_engine_precompile, self._live(), byref(model), byref(options), byref(pointer))
        finally:
            if own and cancel is not None:
                cancel.close()
        try:
            r = _result(pointer, n.PrecompileResult)
            return PrecompileResult(
                r.device_count,
                r.kernels,
                r.kernels_compiled,
                r.device_programs,
                r.device_programs_reused,
                r.device_code_bytes,
                r.duration_ms,
                r.kernels_ms,
                r.device_stage_ms,
                n.text(r.device_id),
            )
        finally:
            _free(pointer)

    def create_model(
        self,
        path: PathLike,
        *,
        task: str | None = None,
        device: str | None = None,
        context_length: int = 0,
        slots: int = 0,
        kv_tokens: int = 0,
        kv_type: str | None = None,
        batch_tokens: int = 0,
        projector: PathLike | None = None,
        cpu_offload: bool = False,
        image_tokens: int = 0,
        default_image_tokens: int = 0,
    ) -> Model:
        """A model of this engine, not loaded yet (:meth:`Model.load`). ``task`` is ``"chat"`` (the default), ``"speech-recognition"``,
        ``"text-embedding"``, ``"text-reranking"``, ``"text-classification"``, ``"speech-synthesis"``, ``"speech-to-speech"``,
        ``"multi-vector-embedding"``, ``"sparse-embedding"``, ``"zero-shot-classification"``, ``"token-classification"``,
        ``"entity-extraction"``, ``"span-scoring"``, ``"time-series"`` or another task kind of the engine (docs/c-api.md, "Tasks"). ``device`` is a device selection (``"auto"`` by default).
        ``image_tokens`` (vision chat models) is the most tokens one image becomes, the bound the vision encoder is compiled for (0 = the
        model's own budget, at most 1,024); ``default_image_tokens`` the budget of image parts without ``detail`` / ``max_tokens`` (0 =
        the compiled bound)."""
        options = _model_options(
            path, task, device, context_length, slots, kv_tokens, kv_type, batch_tokens, projector, cpu_offload, image_tokens, default_image_tokens
        )
        handle = c_void_p()
        _call(n.lib().sharplight_model_create, self._live(), byref(options), byref(handle))
        return Model(self, handle)

    def load_model(
        self,
        path: PathLike,
        *,
        task: str | None = None,
        device: str | None = None,
        context_length: int = 0,
        slots: int = 0,
        kv_tokens: int = 0,
        kv_type: str | None = None,
        batch_tokens: int = 0,
        projector: PathLike | None = None,
        cpu_offload: bool = False,
        image_tokens: int = 0,
        default_image_tokens: int = 0,
        progress: Callable[[Progress], None] | None = None,
        cancellation: Cancellation | None = None,
    ) -> Model:
        """:meth:`create_model` and :meth:`Model.load` in one call."""
        model = self.create_model(
            path,
            task=task,
            device=device,
            context_length=context_length,
            slots=slots,
            kv_tokens=kv_tokens,
            kv_type=kv_type,
            batch_tokens=batch_tokens,
            projector=projector,
            cpu_offload=cpu_offload,
            image_tokens=image_tokens,
            default_image_tokens=default_image_tokens,
        )
        try:
            model.load(progress=progress, cancellation=cancellation)
        except BaseException:
            model.close()
            raise
        return model


def _log_to_logging(level: LogLevel | int, category: str, message: str) -> None:
    _logger.log(_PY_LEVELS.get(int(level), logging.INFO), "%s: %s", category, message)


def _destroy_engine(handle: int | None, _callback: Any) -> None:
    n.lib().sharplight_engine_destroy(handle, None)


def _device(d: n.Device) -> Device:
    return Device(
        id=n.text(d.id) or "",
        provider=n.text(d.provider) or "",
        name=n.text(d.name) or "",
        kind=DeviceKind(d.kind) if d.kind in DeviceKind._value2member_map_ else DeviceKind.OTHER,
        vendor=n.text(d.vendor) or "",
        driver=n.text(d.driver) or "",
        uuid=n.text(d.uuid),
        total_memory=d.total_memory,
        free_memory=d.free_memory,
        free_memory_is_exact=bool(d.free_memory_is_exact),
        features=tuple(n.strings(d.features, d.feature_count)),
        capabilities=(
            dict(zip(n.strings(d.capability_names, d.capability_count), n.strings(d.capability_values, d.capability_count)))
            if _has(d, "reserved")
            else {}
        ),
    )


class _ChatBuilder:
    """Builds a sharplight_chat_request from Python messages; keeps every C buffer alive until the call returned."""

    def __init__(self) -> None:
        self.keep: list[Any] = []

    def bytes(self, value: str | None) -> bytes | None:
        return None if value is None else value.encode("utf-8")

    def part(self, part: Mapping[str, Any] | str) -> n.ChatPart:
        p = n.ChatPart()
        if isinstance(part, str):
            part = {"type": "text", "text": part}
        kind = part.get("type", "text")
        if kind == "text":
            p.type = _PART_TEXT
            p.text = self.bytes(part["text"])
        elif kind in ("image", "audio"):
            p.type = _PART_IMAGE if kind == "image" else _PART_AUDIO
            p.format = self.bytes(part.get("format"))
            if kind == "image":
                p.image_tokens = _image_budget(part.get("detail"), part.get("max_tokens"))
            data = part.get("data")
            if data is None and part.get("path") is not None:
                data = Path(part["path"]).read_bytes()
            if data is not None:
                buffer = ctypes.create_string_buffer(bytes(data), len(data))
                self.keep.append(buffer)
                p.data = cast(buffer, c_void_p)
                p.data_size = len(data)
            elif kind == "audio" and part.get("samples") is not None:
                audio = part["samples"]
                if isinstance(audio, Audio):
                    rate, channels, audio = audio.sample_rate, audio.channels, audio.samples
                else:
                    rate, channels = int(part["sample_rate"]), int(part.get("channels", 1))
                floats, count = _float_buffer(audio)
                self.keep.append(floats)
                p.samples = floats
                p.channels = channels
                p.frames = count // max(channels, 1)
                p.sample_rate = rate
            else:
                raise ValueError(f"a {kind} part needs 'data' (the encoded file's bytes) or 'path'" + (" or 'samples'" if kind == "audio" else ""))
        elif kind == "video":
            self.video(p, part)
        else:
            raise ValueError(f"unknown chat part type {kind!r} (text, image, audio, video)")
        return p

    def video(self, p: n.ChatPart, part: Mapping[str, Any]) -> None:
        """A video part: ``frames`` (decoded images of one size in display order: numpy uint8 arrays, PIL images, dicts with width /
        height / pixels / format), ``fps`` (their rate), optionally its audio track as ``audio`` (an :class:`Audio`) or ``samples`` +
        ``sample_rate`` (+ ``channels``), and ``no_audio`` to keep the model from hearing it."""
        frames = part.get("frames")
        fps = part.get("fps", part.get("frames_per_second"))
        if not frames or not fps:
            raise ValueError("a video part needs 'frames' (decoded images) and 'fps'")
        converted = [_image(frame) for frame in frames]
        frame_array = (n.Image * len(converted))(*(c for c, _ in converted))
        video = n.ChatVideo(sizeof(n.ChatVideo), _VIDEO_NO_AUDIO if part.get("no_audio") else 0, frame_array, len(converted), float(fps))
        self.keep.extend([frame_array, video] + [k for _, k in converted])
        p.type = _PART_VIDEO
        p.data = cast(ctypes.pointer(video), c_void_p)
        p.data_size = 0
        audio = part.get("audio", part.get("samples"))
        if audio is not None:
            if isinstance(audio, Audio):
                rate, channels, audio = audio.sample_rate, audio.channels, audio.samples
            else:
                rate, channels = int(part["sample_rate"]), int(part.get("channels", 1))
            floats, count = _float_buffer(audio)
            self.keep.append(floats)
            p.samples = floats
            p.channels = channels
            p.frames = count // max(channels, 1)
            p.sample_rate = rate

    def message(self, message: Message) -> n.ChatMessage:
        m = n.ChatMessage()
        if isinstance(message, str):
            message = {"role": "user", "content": message}
        m.role = self.bytes(message.get("role", "user"))
        content = message.get("content")
        if isinstance(content, str) or content is None:
            m.content = self.bytes(content)
        else:
            parts = [self.part(p) for p in content]
            array_ = (n.ChatPart * len(parts))(*parts)
            self.keep.append(array_)
            m.parts = array_
            m.part_count = len(parts)
        calls = message.get("tool_calls")
        if calls:
            converted = []
            for call in calls:
                function = call.get("function", call)
                arguments = function.get("arguments", "{}")
                converted.append(n.ToolCall(self.bytes(call.get("id")), self.bytes(function["name"]), _json_text(arguments)))
            array_ = (n.ToolCall * len(converted))(*converted)
            self.keep.append(array_)
            m.tool_calls = array_
            m.tool_call_count = len(converted)
        m.tool_call_id = self.bytes(message.get("tool_call_id"))
        m.name = self.bytes(message.get("name"))
        m.reasoning = self.bytes(message.get("reasoning"))
        return m

    def request(self, messages: Messages, **kw: Any) -> n.ChatRequest:
        r = n.ChatRequest()
        r.struct_size = sizeof(n.ChatRequest)
        r.message_size = sizeof(n.ChatMessage)
        if isinstance(messages, str):
            messages = [messages]
        converted = [self.message(m) for m in messages]
        array_ = (n.ChatMessage * len(converted))(*converted)
        self.keep.append(array_)
        r.messages = array_
        r.message_count = len(converted)

        flags = 0
        temperature = kw.get("temperature")
        r.temperature = 1.0 if temperature is None else temperature
        r.top_p = kw.get("top_p") or 1.0
        r.top_k = kw.get("top_k") or 0
        r.min_p = kw.get("min_p") or 0.0
        r.repetition_penalty = kw.get("repetition_penalty") or 1.0
        r.presence_penalty = kw.get("presence_penalty") or 0.0
        r.frequency_penalty = kw.get("frequency_penalty") or 0.0
        r.max_tokens = kw.get("max_tokens") or 0
        timeout = kw.get("timeout")
        r.timeout_ms = int(timeout * 1000) if timeout else 0
        if kw.get("seed") is not None:
            flags |= _CHAT_SEED
            r.seed = kw["seed"]
        schema = kw.get("json_schema")
        r.json_schema = _json_text(schema)
        if kw.get("json_object"):
            flags |= _CHAT_JSON_OBJECT
        if kw.get("schema_hint") is False:
            flags |= _CHAT_NO_SCHEMA_HINT
        if kw.get("thinking"):
            flags |= _CHAT_THINKING
        r.flags = flags

        stop = kw.get("stop")
        if stop:
            stops = [stop] if isinstance(stop, str) else list(stop)
            stop_array = n.string_array(stops)
            self.keep.append(stop_array)
            r.stop = stop_array
            r.stop_count = len(stops)

        tools = kw.get("tools")
        if tools:
            converted_tools = []
            for tool in tools:
                function = tool.get("function", tool)
                converted_tools.append(
                    n.Tool(
                        self.bytes(function["name"]),
                        self.bytes(function.get("description")),
                        _json_text(function.get("parameters")),
                        _TOOL_STRICT if function.get("strict") else 0,
                        0,
                    )
                )
            tool_array = (n.Tool * len(converted_tools))(*converted_tools)
            self.keep.append(tool_array)
            r.tools = tool_array
            r.tool_count = len(converted_tools)
        choice = kw.get("tool_choice")
        if choice is not None:
            if isinstance(choice, Mapping):
                choice = choice.get("function", choice)["name"]
            if choice in _TOOL_CHOICES:
                r.tool_choice = _TOOL_CHOICES[choice]
            else:
                r.tool_choice = 3
                r.tool_choice_function = self.bytes(choice)

        bias = kw.get("logit_bias")
        if bias:
            items = [n.LogitBias(int(token), float(value)) for token, value in bias.items()]
            bias_array = (n.LogitBias * len(items))(*items)
            self.keep.append(bias_array)
            r.logit_bias = bias_array
            r.logit_bias_count = len(items)
        r.voice = self.bytes(kw.get("voice"))
        return r


def _chat_result(pointer: c_void_p) -> ChatResult:
    r = _result(pointer, n.ChatResult)
    calls: list[ToolCall] = []
    if _has(r, "tool_call_count") and r.tool_call_count and r.tool_call_size:
        for i in range(r.tool_call_count):
            c = n.at(r.tool_calls, r.tool_call_size, i, n.ToolCall)
            calls.append(ToolCall(n.text(c.id), n.text(c.name) or "", n.text(c.arguments) or "{}"))
    reason = FinishReason(r.finish_reason) if r.finish_reason in FinishReason._value2member_map_ else r.finish_reason
    return ChatResult(
        text=n.text(r.text) or "",
        finish_reason=reason,
        reasoning=n.text(r.reasoning),
        tool_calls=tuple(calls),
        prompt_tokens=r.prompt_tokens,
        cached_tokens=r.cached_tokens,
        generated_tokens=r.generated_tokens,
        queue_ms=r.queue_ms,
        prefill_ms=r.prefill_ms,
        decode_ms=r.decode_ms,
        total_ms=r.total_ms,
    )


class ChatStream:
    """The pieces of a streamed chat answer (:meth:`Model.stream`), as they are generated. Iterate it for the text pieces; afterwards
    :attr:`result` holds the :class:`ChatResult`. Leaving the loop early (``break``, an exception, :meth:`close`) cancels the request."""

    _END = object()

    def __init__(self, model: Model, messages: Messages, kw: dict[str, Any]) -> None:
        self._queue: queue.Queue[Any] = queue.Queue()
        self._cancellation = Cancellation()
        self._user_cancellation: Cancellation | None = kw.pop("cancellation", None)
        self._result: ChatResult | None = None
        self._error: BaseException | None = None
        self._closed = False

        def run() -> None:
            try:
                self._result = model.chat(messages, on_text=self._queue.put, cancellation=self._cancellation, **kw)
            except BaseException as e:  # noqa: BLE001 - raised on the consumer's thread
                self._error = e
            finally:
                self._queue.put(ChatStream._END)

        self._thread = threading.Thread(target=run, name="sharplight-chat", daemon=True)
        self._thread.start()

    def __iter__(self) -> Iterator[str]:
        return self

    def __next__(self) -> str:
        while True:
            if self._closed:
                raise StopIteration
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                if self._user_cancellation is not None and self._user_cancellation.cancelled:
                    self._cancellation.cancel()
                continue
            if item is ChatStream._END:
                self._finish()
                if self._error is not None:
                    error, self._error = self._error, None
                    raise error
                raise StopIteration
            return item

    def _finish(self) -> None:
        self._closed = True
        self._thread.join()
        self._cancellation.close()

    @property
    def result(self) -> ChatResult | None:
        """The whole answer once the stream is exhausted; None before, and when it was cancelled."""
        return self._result

    @property
    def text(self) -> str:
        return self._result.text if self._result is not None else ""

    def close(self) -> None:
        """Cancels the request if it still runs and waits for it."""
        if self._closed:
            return
        self._cancellation.cancel()
        self._finish()

    def __enter__(self) -> ChatStream:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            if not self._closed:
                self._cancellation.cancel()
        except Exception:  # noqa: BLE001
            pass


class Model(_TextTasks, _VisionTasks, _GenerationTasks, _AudioTasks):
    """A model of an :class:`Engine` (``Engine.create_model`` / ``Engine.load_model``). Thread-safe: any number of threads may send
    requests at once (a chat model runs ``slots`` of them at a time, one independent session each, and queues the rest)."""

    def __init__(self, engine: Engine, handle: c_void_p) -> None:
        self._engine = engine  # keeps the engine alive while the model is used
        self._handle = handle
        self._finalizer = weakref.finalize(self, _destroy_model, handle.value)

    @property
    def engine(self) -> Engine:
        return self._engine

    def _live(self) -> c_void_p:
        if not self._finalizer.alive or self._engine.closed:
            raise ValueError("the model is closed")
        return self._handle

    def close(self) -> None:
        """Unloads (cutting requests off) and releases the model."""
        if self._engine.closed:
            self._finalizer.detach()
            return
        self._finalizer()

    def __enter__(self) -> Model:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---- Lifecycle ----------------------------------------------------------------------------------------------------------------

    def load(self, *, progress: Callable[[Progress], None] | None = None, cancellation: Cancellation | None = None) -> None:
        """Loads the model (reads, compiles, uploads). Blocks until it is loaded; nothing to do when it is. ``progress`` gets
        :class:`Progress` reports on the engine's threads; an exception it raises cancels the load and is raised here."""
        own = cancellation is None and progress is not None
        cancel = Cancellation() if own else cancellation
        try:
            guard = _Guard(cancel)
            options = n.LoadOptions()
            options.struct_size = sizeof(n.LoadOptions)
            callback = _progress_callback(guard, progress)
            options.progress = callback
            options.cancellation = _cancellation_handle(cancel)
            guard.call(n.lib().sharplight_model_load, self._live(), byref(options))
        finally:
            if own and cancel is not None:
                cancel.close()

    def unload(self, drain_ms: int = 0) -> None:
        """Unloads the model and returns its device memory; running requests get ``drain_ms`` to finish."""
        _call(n.lib().sharplight_model_unload, self._live(), drain_ms)

    @property
    def info(self) -> ModelInfo:
        pointer = c_void_p()
        _call(n.lib().sharplight_model_get_info, self._live(), byref(pointer))
        try:
            i = _result(pointer, n.ModelInfo)
            return ModelInfo(
                ModelState(i.state),
                i.resident_bytes,
                i.estimated_bytes,
                i.idle_ms,
                n.text(i.path),
                n.text(i.device_id),
                n.text(i.error),
                i.active_requests,
            )
        finally:
            _free(pointer)

    @property
    def loaded(self) -> bool:
        return self.info.state == ModelState.LOADED

    @property
    def load_statistics(self) -> LoadStatistics:
        pointer = c_void_p()
        _call(n.lib().sharplight_model_get_load_statistics, self._live(), byref(pointer))
        try:
            s = _result(pointer, n.LoadStatistics)
            return LoadStatistics(*(getattr(s, f) for f, _ in n.LoadStatistics._fields_[1:]))
        finally:
            _free(pointer)

    @property
    def task_info(self) -> TaskInfo:
        """What the loaded model offers for its task: TTS voices, classifier labels, embedding dimensions, sample rates, ..."""
        pointer = c_void_p()
        _call(n.lib().sharplight_model_get_task_info, self._live(), byref(pointer))
        try:
            t = _result(pointer, n.TaskInfo)
            names = n.strings(t.prompt_names, t.prompt_count)
            prompts = n.strings(t.prompts, t.prompt_count)
            scales = tuple(t.guidance_scales[i] for i in range(t.guidance_scale_count)) if t.guidance_scale_count else ()
            return TaskInfo(
                task=n.text(t.task) or "",
                model_name=n.text(t.model_name) or "",
                architecture=n.text(t.architecture) or "",
                flags=t.flags,
                dimensions=t.dimensions,
                sample_rate=t.sample_rate,
                channels=t.channels,
                max_sequence_length=t.max_sequence_length,
                voices=tuple(n.strings(t.voices, t.voice_count)),
                languages=tuple(n.strings(t.languages, t.language_count)),
                labels=tuple(n.strings(t.labels, t.label_count)),
                prompts=dict(zip(names, prompts)),
                guidance_scales=scales,
            )
        finally:
            _free(pointer)

    # ---- Chat ---------------------------------------------------------------------------------------------------------------------

    def chat(
        self,
        messages: Messages,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        repetition_penalty: float | None = None,
        presence_penalty: float | None = None,
        frequency_penalty: float | None = None,
        seed: int | None = None,
        stop: str | Sequence[str] | None = None,
        json_schema: Mapping[str, Any] | str | None = None,
        json_object: bool = False,
        schema_hint: bool = True,
        thinking: bool = False,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
        logit_bias: Mapping[int, float] | None = None,
        timeout: float | None = None,
        on_text: Callable[[str], None] | None = None,
        on_audio: Callable[[Audio], None] | None = None,
        voice: str | None = None,
        cancellation: Cancellation | None = None,
    ) -> ChatResult:
        """Answers a conversation on the loaded chat model. ``messages`` is a string (one user message) or a list of messages: strings or
        dicts with ``role`` and ``content`` (text, or a list of parts ``{"type": "text", "text": ...}``, ``{"type": "image", "data":
        <PNG/JPEG bytes>}`` / ``"path"``, optionally with ``"detail"`` (``"auto"``, ``"low"``, ``"high"``) or ``"max_tokens"`` (the most tokens the
        image becomes; wins over ``detail``), ``{"type": "audio", "data": <WAV bytes>}`` or ``"samples"`` with ``"sample_rate"``), plus
        ``tool_calls`` / ``tool_call_id`` / ``name`` / ``reasoning`` where they apply (OpenAI's shapes are accepted).

        Sampling: ``temperature`` (default 1.0, 0 = greedy), ``top_p``, ``top_k``, ``min_p``, penalties, ``seed``; ``max_tokens`` (default
        1024), ``stop`` strings, ``timeout`` in seconds. ``json_schema`` (a dict or JSON text) constrains the answer to the schema,
        ``json_object`` to any JSON object; ``thinking`` lets a reasoning model think (``ChatResult.reasoning``). ``tools`` are
        functions the model may call (``{"name", "description", "parameters", "strict"}`` or OpenAI's ``{"type": "function", "function":
        {...}}``), ``tool_choice`` ``"auto"`` / ``"none"`` / ``"required"`` / a tool's name. ``on_text`` receives the text pieces as they
        come (on this thread), ``on_audio`` the spoken answer of a model with its own voice. Blocks until the answer is complete; the
        GIL is released meanwhile."""
        own = cancellation is None and (on_text is not None or on_audio is not None)
        cancel = Cancellation() if own else cancellation
        try:
            guard = _Guard(cancel)
            builder = _ChatBuilder()
            request = builder.request(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                seed=seed,
                stop=stop,
                json_schema=json_schema,
                json_object=json_object,
                schema_hint=schema_hint,
                thinking=thinking,
                tools=tools,
                tool_choice=tool_choice,
                logit_bias=logit_bias,
                timeout=timeout,
                voice=voice,
            )
            request.cancellation = _cancellation_handle(cancel)
            if on_text is not None:
                text_sink = on_text
                text_callback = n.TEXT_CALLBACK(guard.wrap(lambda _u, piece: text_sink(piece.decode("utf-8", "replace"))))
                request.on_text = text_callback
            if on_audio is not None:
                audio_sink = on_audio
                audio_callback = n.AUDIO_CALLBACK(guard.wrap(lambda _u, chunk: audio_sink(_audio(chunk))))
                request.on_audio = audio_callback
            pointer = c_void_p()
            guard.call(n.lib().sharplight_model_chat, self._live(), byref(request), byref(pointer))
        finally:
            if own and cancel is not None:
                cancel.close()
        try:
            return _chat_result(pointer)
        finally:
            _free(pointer)

    def stream(self, messages: Messages, **kwargs: Any) -> ChatStream:
        """:meth:`chat` as an iterator of text pieces::

            for piece in model.stream("Tell me a story"):
                print(piece, end="", flush=True)

        Takes the keyword arguments of :meth:`chat` (except ``on_text``). Breaking out of the loop cancels the request."""
        if "on_text" in kwargs:
            raise TypeError("stream() yields the text pieces; use chat(on_text=...) for a callback")
        return ChatStream(self, messages, kwargs)

    def warm_up(
        self,
        messages: Messages,
        *,
        json_schema: Mapping[str, Any] | str | None = None,
        json_object: bool = False,
        thinking: bool = False,
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> ChatResult:
        """Prefills the shared prompt prefix of requests that start with these messages (a system prompt, with the schema's
        instruction) so later :meth:`chat` calls reuse it (their ``cached_tokens``)."""
        builder = _ChatBuilder()
        request = builder.request(messages, json_schema=json_schema, json_object=json_object, thinking=thinking, tools=tools)
        pointer = c_void_p()
        _call(n.lib().sharplight_model_warm_up, self._live(), byref(request), byref(pointer))
        try:
            return _chat_result(pointer)
        finally:
            _free(pointer)

    # ---- Speech recognition -------------------------------------------------------------------------------------------------------

    def transcribe(
        self,
        audio: Audio | PathLike | Any,
        sample_rate: int | None = None,
        channels: int = 1,
        *,
        language: str | None = None,
        prompt: str | None = None,
        translate: bool = False,
        cancellation: Cancellation | None = None,
    ) -> Transcription:
        """Transcribes a whole recording on a speech recognition model (task ``"speech-recognition"``). ``audio`` is an :class:`Audio`, a
        WAV file's path, or float samples (-1..1, interleaved ``channels``; numpy arrays, ``array('f')``, lists) at ``sample_rate`` Hz."""
        if isinstance(audio, (str, os.PathLike)):
            from .audio import read_wav

            audio = read_wav(audio)
        if isinstance(audio, Audio):
            sample_rate, channels, audio = audio.sample_rate, audio.channels, audio.samples
        if not sample_rate:
            raise ValueError("sample_rate is required for raw samples")
        floats, count = _float_buffer(audio)
        options = n.TranscriptionOptions()
        options.struct_size = sizeof(n.TranscriptionOptions)
        options.flags = _TRANSCRIBE_TRANSLATE if translate else 0
        options.language = n.encode(language)
        options.prompt = n.encode(prompt)
        options.cancellation = _cancellation_handle(cancellation)
        pointer = c_void_p()
        _call(
            n.lib().sharplight_model_transcribe,
            self._live(),
            floats,
            count // max(channels, 1),
            sample_rate,
            channels,
            byref(options),
            byref(pointer),
        )
        try:
            r = _result(pointer, n.TranscriptionResult)
            segments = []
            for i in range(r.segment_count):
                s = n.at(r.segments, r.segment_size, i, n.TranscriptionSegment)
                segments.append(TranscriptionSegment(s.start_ms, s.end_ms, n.text(s.text) or "", n.text(s.language), n.text(s.speaker)))
            return Transcription(n.text(r.text) or "", n.text(r.language), tuple(segments), r.duration_ms, r.wait_ms, r.total_ms)
        finally:
            _free(pointer)

    def transcribe_live(
        self,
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
    ) -> LiveTranscription:
        """Starts a live transcription on a speech recognition model: push audio as it arrives (:meth:`LiveTranscription.push`), get
        :class:`TranscriptUpdate` s while it runs (``on_update`` on an engine thread, else by iterating the session), :meth:`~LiveTranscription.finish`
        it (or use it as a context manager). A model runs one transcription at a time. ``partials=False``: only final updates;
        ``update_interval_ms`` (default 1000): how much new audio triggers an update; ``max_pending_audio_ms`` (default 24000): the longest
        unconfirmed audio; ``agreement_passes`` (default 2): decodes that must agree on a word to confirm it."""
        return LiveTranscription(
            self,
            language=language,
            prompt=prompt,
            translate=translate,
            partials=partials,
            update_interval_ms=update_interval_ms,
            max_pending_audio_ms=max_pending_audio_ms,
            agreement_passes=agreement_passes,
            on_update=on_update,
            cancellation=cancellation,
        )

    # ---- Speech conversations -----------------------------------------------------------------------------------------------------

    def converse(
        self,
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
    ) -> SpeechConversation:
        """Starts a spoken conversation on a speech-to-speech model (task ``"speech-to-speech"``: Moshi, full-duplex) or a chat model with
        its own voice (Qwen2.5-Omni, MiniCPM-o; turn-based: the pushed audio is one user turn, the reply follows :meth:`~SpeechConversation.finish`).
        The reply's text goes to ``on_text``, its audio to ``on_audio`` (engine thread), or without either into the session for
        iteration. ``voice``: one of the model's voices. ``listen_after_ms`` (default 5000): how long a full-duplex model keeps listening
        after the input ended (``listen_after=False``: stop at once); ``chunk_frames``: Moshi codec frames per chunk (80 ms each, default
        4). Sampling: setting any of ``audio_*`` / ``text_*`` replaces the model's own settings (unset ones take Moshi's: audio 0.8 / top-k
        250, text 0.7 / top-k 25)."""
        return SpeechConversation(
            self,
            voice=voice,
            seed=seed,
            listen_after_ms=listen_after_ms,
            listen_after=listen_after,
            chunk_frames=chunk_frames,
            audio_temperature=audio_temperature,
            audio_top_k=audio_top_k,
            audio_top_p=audio_top_p,
            text_temperature=text_temperature,
            text_top_k=text_top_k,
            text_top_p=text_top_p,
            on_text=on_text,
            on_audio=on_audio,
            cancellation=cancellation,
        )

    # ---- Text tasks ---------------------------------------------------------------------------------------------------------------

    def embed(
        self,
        texts: str | Iterable[str],
        *,
        query: bool = False,
        document: bool = False,
        prompt: str | None = None,
        dimensions: int = 0,
        truncate: bool = True,
        out: Any = None,
        cancellation: Cancellation | None = None,
    ) -> Embeddings:
        """Embeds texts on a text embedding model (task ``"text-embedding"``). ``query`` / ``document`` choose the model's query or
        document prompt (retrieval models), ``prompt`` one of its prompts by name (``task_info.prompts``); ``dimensions`` keeps the first
        n dimensions (Matryoshka models). ``truncate=False`` makes a too-long text an error.

        ``out`` lets the engine write the embeddings straight into your memory instead of a copy (docs/c-api.md "Output buffers"): a
        writable, C-contiguous buffer of at least ``count * dimensions`` float32 values (a numpy float32 array, ``array('f')``, ...), or a
        callable that gets that number and returns one (``lambda n: numpy.empty(n, numpy.float32)``). ``Embeddings.data`` is then a
        ``memoryview`` of it."""
        items = [texts] if isinstance(texts, str) else list(texts)
        strings = n.string_array(items)
        options = n.EmbeddingOptions()
        options.struct_size = sizeof(n.EmbeddingOptions)
        options.flags = (_EMBED_QUERY if query else 0) | (_EMBED_DOCUMENT if document else 0) | (0 if truncate else _EMBED_NO_TRUNCATE)
        options.prompt = n.encode(prompt)
        options.cancellation = _cancellation_handle(cancellation)
        options.dimensions = dimensions
        guard = _Guard(None)
        output = _output(out, guard)
        if output is not None:
            options.output = ctypes.addressof(output.struct)
        pointer = c_void_p()
        guard.call(n.lib().sharplight_model_embed, self._live(), strings, len(items), byref(options), byref(pointer))
        try:
            r = _result(pointer, n.EmbeddingResult)
            count = r.count * r.dimensions
            data = output.floats(r.embeddings, count) if output is not None else _copy_floats(r.embeddings, count)
            counts = tuple(r.token_counts[i] for i in range(r.count)) if r.token_counts else (0,) * r.count
            return Embeddings(data, r.dimensions, counts, r.total_tokens, r.total_ms)
        finally:
            _free(pointer)

    def rerank(
        self,
        query: str,
        documents: Iterable[str],
        *,
        instruction: str | None = None,
        truncate: bool = True,
        cancellation: Cancellation | None = None,
    ) -> Reranking:
        """Scores how relevant each document is to ``query`` on a reranking model (task ``"text-reranking"``); scores 0..1, in the order
        of the documents (``Reranking.ranked()`` sorts them)."""
        items = list(documents)
        strings = n.string_array(items)
        options = n.RerankOptions()
        options.struct_size = sizeof(n.RerankOptions)
        options.flags = 0 if truncate else 1
        options.instruction = n.encode(instruction)
        options.cancellation = _cancellation_handle(cancellation)
        pointer = c_void_p()
        _call(n.lib().sharplight_model_rerank, self._live(), n.encode(query), strings, len(items), byref(options), byref(pointer))
        try:
            r = _result(pointer, n.RerankResult)
            count = r.count
            return Reranking(
                tuple(r.scores[i] for i in range(count)) if r.scores else (),
                tuple(r.logits[i] for i in range(count)) if r.logits else (),
                tuple(r.token_counts[i] for i in range(count)) if r.token_counts else (),
                r.total_tokens,
                r.total_ms,
            )
        finally:
            _free(pointer)

    def classify_text(
        self,
        texts: str | Iterable[str],
        pairs: Iterable[str] | None = None,
        *,
        top_k: int = 0,
        truncate: bool = True,
        cancellation: Cancellation | None = None,
    ) -> Classifications:
        """Classifies texts on a text classification model (task ``"text-classification"``: sentiment, topic, NLI, ...). ``pairs`` makes
        text i and pairs[i] one input (sentence-pair models). ``top_k`` keeps the best k labels per text (0 = all)."""
        items = [texts] if isinstance(texts, str) else list(texts)
        strings = n.string_array(items)
        pair_strings = None
        if pairs is not None:
            pair_items = list(pairs)
            if len(pair_items) != len(items):
                raise ValueError("pairs must have one entry per text")
            pair_strings = n.string_array(pair_items)
        options = n.ClassificationOptions()
        options.struct_size = sizeof(n.ClassificationOptions)
        options.flags = 0 if truncate else 1
        options.cancellation = _cancellation_handle(cancellation)
        options.top_k = top_k
        pointer = c_void_p()
        _call(n.lib().sharplight_model_classify_text, self._live(), strings, pair_strings, len(items), byref(options), byref(pointer))
        try:
            return _classifications(pointer)
        finally:
            _free(pointer)

    # ---- Speech synthesis ---------------------------------------------------------------------------------------------------------

    def synthesize_speech(
        self,
        text: str,
        *,
        voice: str | None = None,
        language: str | None = None,
        instructions: str | None = None,
        speed: float = 0.0,
        seed: int | None = None,
        reference: Audio | None = None,
        reference_text: str | None = None,
        on_audio: Callable[[Audio], None] | None = None,
        out: Any = None,
        cancellation: Cancellation | None = None,
    ) -> Speech:
        """Speaks ``text`` on a speech synthesis model (task ``"speech-synthesis"``). ``voice`` is one of ``task_info.voices``;
        ``reference`` is a recording whose voice to clone (models that clone voices; ``reference_text``: what is said in it). ``on_audio``
        receives the audio piece by piece as it is generated (on this thread).

        ``out`` lets the engine write the samples straight into your memory instead of a copy: a callable that gets the number of float32
        values (frames x channels; known only once the speech is generated) and returns a writable buffer of at least that size
        (``lambda n: numpy.empty(n, numpy.float32)``), or such a buffer that is big enough. ``Speech.audio.samples`` is then a
        ``memoryview`` of it."""
        own = cancellation is None and on_audio is not None
        cancel = Cancellation() if own else cancellation
        try:
            guard = _Guard(cancel)
            options = n.SpeechOptions()
            options.struct_size = sizeof(n.SpeechOptions)
            options.voice = n.encode(voice)
            options.language = n.encode(language)
            options.instructions = n.encode(instructions)
            options.cancellation = _cancellation_handle(cancel)
            options.speed = speed
            if seed is not None:
                options.flags |= _SPEECH_SEED
                options.seed = seed
            keep: Any = None
            if reference is not None:
                keep, count = _float_buffer(reference.samples)
                options.voice_samples = keep
                options.voice_frames = count // max(reference.channels, 1)
                options.voice_sample_rate = reference.sample_rate
                options.voice_channels = reference.channels
                options.voice_text = n.encode(reference_text)
            if on_audio is not None:
                sink = on_audio
                callback = n.AUDIO_CALLBACK(guard.wrap(lambda _u, chunk: sink(_audio(chunk))))
                options.on_audio = callback
            output = _output(out, guard)
            if output is not None:
                options.output = ctypes.addressof(output.struct)
            pointer = c_void_p()
            guard.call(n.lib().sharplight_model_synthesize_speech, self._live(), n.encode(text), byref(options), byref(pointer))
            del keep
        finally:
            if own and cancel is not None:
                cancel.close()
        try:
            r = _result(pointer, n.SpeechResult)
            count = r.frames * r.channels if r.samples else 0
            samples = output.floats(r.samples, count) if output is not None else _copy_floats(r.samples, count)
            return Speech(Audio(samples, r.sample_rate, r.channels), n.text(r.voice), r.duration_ms, r.total_ms)
        finally:
            _free(pointer)


def _destroy_model(handle: int | None) -> None:
    n.lib().sharplight_model_destroy(handle, None)
