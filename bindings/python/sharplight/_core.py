"""Helpers shared by the modules that call the library: status checks, result access, callbacks, cancellation, sample buffers."""

from __future__ import annotations

import ctypes
import json
import weakref
from array import array
from collections.abc import Callable
from ctypes import byref, c_char_p, c_float, c_void_p, cast, sizeof
from typing import Any

from . import _native as n
from ._errors import SharplightError, check
from ._types import Audio


def _call(function: Any, *args: Any) -> None:
    error = c_char_p()
    status = function(*args, byref(error))
    check(status, error)


def _free(pointer: c_void_p | int | None) -> None:
    if pointer:
        n.lib().sharplight_free(pointer)


def _result(pointer: c_void_p, struct: type[n._Struct]) -> Any:
    return cast(pointer, ctypes.POINTER(struct)).contents


def _has(result: n._Struct, name: str) -> bool:
    """Whether a result struct of the library has the field ``name`` (read only fields below struct_size)."""
    field = getattr(type(result), name)
    return result.struct_size >= field.offset + field.size


class _Guard:
    """Runs user callbacks from the library's threads: the first exception is kept, cancels the call (a callback must not unwind into
    the library) and is raised once the call has returned."""

    def __init__(self, cancellation: Cancellation | None) -> None:
        self.cancellation = cancellation
        self.error: BaseException | None = None

    def wrap(self, function: Callable[..., None]) -> Callable[..., None]:
        def run(*args: Any) -> None:
            if self.error is not None:
                return
            try:
                function(*args)
            except BaseException as e:  # noqa: BLE001 - re-raised after the call
                self.error = e
                if self.cancellation is not None:
                    self.cancellation.cancel()

        return run

    def call(self, function: Any, *args: Any) -> None:
        try:
            _call(function, *args)
        except SharplightError:
            if self.error is None:
                raise
        if self.error is not None:
            raise self.error


class Cancellation:
    """Cancels the loads, precompiles and requests it is passed to (any number of them), from any thread. Calls it was passed to raise
    :class:`CancelledError`; calls after :meth:`cancel` fail at once."""

    def __init__(self) -> None:
        handle = c_void_p()
        _call(n.lib().sharplight_cancellation_create, byref(handle))
        self._handle = handle
        self._finalizer = weakref.finalize(self, _destroy_cancellation, handle.value)
        self._cancelled = False

    @property
    def handle(self) -> c_void_p:
        return self._handle

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def cancel(self) -> None:
        self._cancelled = True
        _call(n.lib().sharplight_cancellation_cancel, self._handle)

    def close(self) -> None:
        self._finalizer()

    def __enter__(self) -> Cancellation:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _destroy_cancellation(handle: int | None) -> None:
    n.lib().sharplight_cancellation_destroy(handle, None)


def _cancellation_handle(cancellation: Cancellation | None) -> c_void_p | None:
    return cancellation.handle if cancellation is not None else None


def _float_buffer(samples: Any) -> tuple[Any, int]:
    """Float32 samples as a ctypes array (copied) and their count, from an array('f'), numpy array, memoryview or sequence of numbers."""
    if hasattr(samples, "astype") and hasattr(samples, "ravel"):  # numpy without importing it
        samples = samples.astype("float32", copy=False).ravel()
    try:
        view = memoryview(samples)
    except TypeError:
        view = None
    if view is not None and view.format == "f" and view.c_contiguous:
        count = view.nbytes // 4
        return (c_float * count).from_buffer_copy(view), count
    values = array("f", samples if view is None else view.tolist())
    count = len(values)
    return (c_float * count).from_buffer_copy(values) if count else (c_float * 0)(), count


def _json_text(value: Any) -> bytes | None:
    if value is None:
        return None
    return (value if isinstance(value, str) else json.dumps(value)).encode("utf-8")


def _audio(chunk: Any) -> Audio:
    c = chunk.contents
    samples = array("f")
    count = c.frames * c.channels
    if count:
        samples.frombytes(ctypes.string_at(c.samples, count * 4))
    return Audio(samples, c.sample_rate, c.channels, c.start_ms)


class _Output:
    """A ``sharplight_output_allocator`` that places a result's large float array in the caller's ``out``: a writable buffer (numpy
    float32 array, ``array('f')``, ``bytearray``, ...) big enough for the result, or a callable that gets the number of float32 values and
    returns such a buffer (``lambda n: numpy.empty(n, numpy.float32)``). An error (too small, read-only) goes to the guard: the call fails
    and raises it."""

    def __init__(self, out: Any, guard: _Guard) -> None:
        self.out = out
        self.guard = guard
        self.views: list[tuple[int, memoryview]] = []
        self.callback = n.ALLOCATE_CALLBACK(self._allocate)
        self.struct = n.OutputAllocator(sizeof(n.OutputAllocator), 0, self.callback, None)

    def _allocate(self, _user: Any, size: int, alignment: int) -> int | None:
        if self.guard.error is not None:
            return None
        try:
            if callable(self.out):
                target = self.out((size + 3) // 4)
            elif self.views:
                raise ValueError("out already holds an array of this result; pass a callable to place several")
            else:
                target = self.out
            view = memoryview(target)
            if view.readonly:
                raise ValueError("out is read-only")
            if not view.c_contiguous:
                raise ValueError("out must be C-contiguous")
            view = view.cast("B")
            if view.nbytes < size:
                raise ValueError(f"out holds {view.nbytes} bytes; the result needs {size} ({size // 4} float32 values)")
            address = ctypes.addressof((ctypes.c_char * view.nbytes).from_buffer(view))
            if alignment > 1 and address % alignment:
                raise ValueError(f"out is not aligned to {alignment} bytes")
            self.views.append((address, view[:size]))
            return address
        except BaseException as e:  # noqa: BLE001 - raised by the call through the guard
            self.guard.error = e
            return None

    def floats(self, pointer: Any, count: int) -> Any:
        """The ``count`` float32 values the result's ``pointer`` points to: a view of ``out`` when the allocator placed them there, else a
        copy (``array('f')``)."""
        address = ctypes.cast(pointer, c_void_p).value if pointer else None
        for placed, view in self.views:
            if placed == address:
                return view[: count * 4].cast("f")
        return _copy_floats(pointer, count)


def _copy_floats(pointer: Any, count: int) -> array:
    values = array("f")
    if pointer and count:
        values.frombytes(ctypes.string_at(pointer, count * 4))
    return values


def _output(out: Any, guard: _Guard) -> _Output | None:
    return _Output(out, guard) if out is not None else None


_PIXEL_FORMATS = {"rgb": 0, "rgb8": 0, "rgba": 1, "rgba8": 1, "bgra": 2, "bgra8": 2, "gray": 3, "gray8": 3, "l": 3}
_CHANNELS_OF_FORMAT = {0: 3, 1: 4, 2: 4, 3: 1}


def _image(value: Any) -> tuple[n.Image, Any]:
    """A ``sharplight_image`` and the buffer it points to (keep it alive during the call) from a numpy ``(height, width[, channels])``
    uint8 array (1 = gray, 3 = RGB, 4 = RGBA), a PIL image, a mapping / object with ``width``, ``height``, ``pixels`` and optionally
    ``format`` (``"rgb"``, ``"rgba"``, ``"bgra"``, ``"gray"`` or the SHARPLIGHT_PIXEL_* number) and ``stride``."""
    if hasattr(value, "mode") and hasattr(value, "tobytes") and hasattr(value, "size"):  # PIL without importing it
        if value.mode not in ("RGB", "RGBA", "L"):
            value = value.convert("RGB")
        width, height = value.size
        pixels, fmt, stride = value.tobytes(), {"RGB": 0, "RGBA": 1, "L": 3}[value.mode], 0
    elif hasattr(value, "shape") and hasattr(value, "dtype"):  # numpy without importing it
        shape = tuple(value.shape)
        if str(value.dtype) != "uint8" or len(shape) not in (2, 3) or (len(shape) == 3 and shape[2] not in (1, 3, 4)):
            raise ValueError(f"an image array must be uint8 (height, width[, 1 / 3 / 4]), got {value.dtype} {shape}")
        height, width = shape[0], shape[1]
        channels = shape[2] if len(shape) == 3 else 1
        fmt, stride = {1: 3, 3: 0, 4: 1}[channels], 0
        pixels = value.tobytes()  # C order
    else:
        get: Callable[..., Any] = value.get if isinstance(value, dict) else lambda k, d=None: getattr(value, k, d)
        width, height, pixels = int(get("width")), int(get("height")), get("pixels")
        given = get("format", 0)
        fmt = _PIXEL_FORMATS[given.lower()] if isinstance(given, str) else int(given or 0)
        stride = int(get("stride", 0) or 0)
        if pixels is None:
            raise ValueError("an image needs pixels")
        pixels = bytes(pixels)
    needed = (stride or width * _CHANNELS_OF_FORMAT[fmt]) * (height - 1) + width * _CHANNELS_OF_FORMAT[fmt]
    if len(pixels) < needed:
        raise ValueError(f"the image's pixels are {len(pixels)} bytes, {width} x {height} needs {needed}")
    buffer = ctypes.create_string_buffer(pixels, len(pixels))
    image = n.Image(sizeof(n.Image), width, height, stride, fmt, 0, cast(buffer, c_void_p))
    return image, buffer


def _images(values: Any) -> tuple[Any, int, list[Any]]:
    """A C array of images (or None), its count and the buffers to keep alive."""
    if not values:
        return None, 0, []
    converted = [_image(v) for v in values]
    array_ = (n.Image * len(converted))(*(c for c, _ in converted))
    return array_, len(converted), [array_] + [k for _, k in converted]
