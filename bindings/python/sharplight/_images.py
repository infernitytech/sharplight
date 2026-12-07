"""Images in and out of the C API (``sharplight_image``) and the output allocator that places large result arrays in Python buffers."""

from __future__ import annotations

import ctypes
import enum
import os
from collections.abc import Mapping
from ctypes import c_ubyte, c_void_p, sizeof
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

from . import _native as n


class PixelFormat(enum.IntEnum):
    """Pixel formats of :class:`Image`: 8 bits per channel, interleaved."""

    RGB8 = 0
    RGBA8 = 1
    BGRA8 = 2
    GRAY8 = 3

    @property
    def channels(self) -> int:
        return _CHANNELS[self]


_CHANNELS = {PixelFormat.RGB8: 3, PixelFormat.RGBA8: 4, PixelFormat.BGRA8: 4, PixelFormat.GRAY8: 1}
_PIL_MODES = {  # format: (Pillow mode, raw mode of its pixels)
    PixelFormat.RGB8: ("RGB", "RGB"),
    PixelFormat.RGBA8: ("RGBA", "RGBA"),
    PixelFormat.BGRA8: ("RGBA", "BGRA"),
    PixelFormat.GRAY8: ("L", "L"),
}


@dataclass(frozen=True)
class Image:
    """An 8-bit image, top row first: ``height`` rows of ``stride`` bytes (``width`` pixels of ``format.channels`` bytes each, then
    padding). ``pixels`` is any buffer (bytes, bytearray, memoryview, a numpy array); results hold a buffer of their own (no copy when the
    library wrote straight into it). Build one from raw bytes with ``Image(width, height, pixels)``, from numpy with :meth:`from_numpy`,
    from Pillow with :meth:`from_pil`, from a file with :meth:`open`."""

    width: int
    height: int
    pixels: Any
    format: PixelFormat = PixelFormat.RGB8
    stride: int = 0
    """Bytes from one row to the next; 0 = ``width * format.channels``."""

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"image size {self.width}x{self.height}")
        object.__setattr__(self, "format", PixelFormat(self.format))
        row = self.width * self.format.channels
        stride = self.stride or row
        if stride < row:
            raise ValueError(f"stride {stride} < {row} bytes per row")
        object.__setattr__(self, "stride", stride)
        size = memoryview(self.pixels).nbytes
        if size < stride * (self.height - 1) + row:
            needed = stride * (self.height - 1) + row
            raise ValueError(
                f"a {self.width}x{self.height} {self.format.name} image with stride {stride} needs {needed} bytes of pixels, got {size}"
            )

    @property
    def channels(self) -> int:
        return self.format.channels

    @property
    def size(self) -> tuple[int, int]:
        """``(width, height)``."""
        return self.width, self.height

    def tobytes(self) -> bytes:
        """The pixels tightly packed (stride = width * channels)."""
        view = memoryview(self.pixels).cast("B")
        row = self.width * self.channels
        if self.stride == row:
            return bytes(view[: row * self.height])
        return b"".join(bytes(view[y * self.stride : y * self.stride + row]) for y in range(self.height))

    def to_numpy(self) -> Any:
        """``(height, width, channels)`` uint8 array (``(height, width)`` for GRAY8), a view of ``pixels`` when they are writable or
        tightly packed (needs numpy)."""
        import numpy

        flat = numpy.frombuffer(self.pixels, dtype=numpy.uint8)
        row = self.width * self.channels
        rows = numpy.lib.stride_tricks.as_strided(flat, shape=(self.height, row), strides=(self.stride, 1))
        if self.format == PixelFormat.GRAY8:
            return rows
        return rows.reshape(self.height, self.width, self.channels)

    def to_pil(self) -> Any:
        """A Pillow image (``RGB``, ``RGBA`` or ``L``; needs Pillow)."""
        from PIL import Image as PILImage

        mode, raw = _PIL_MODES[self.format]
        return PILImage.frombuffer(mode, (self.width, self.height), bytes(self.pixels), "raw", raw, self.stride, 1)

    def save(self, path: str | os.PathLike[str]) -> None:
        """Writes the image: ``.ppm`` / ``.pgm`` without any package (RGB / gray), every other format through Pillow."""
        suffix = Path(path).suffix.lower()
        if suffix in (".ppm", ".pgm"):
            gray = suffix == ".pgm"
            image = self.convert(PixelFormat.GRAY8 if gray else PixelFormat.RGB8)
            header = f"{'P5' if gray else 'P6'}\n{image.width} {image.height}\n255\n".encode("ascii")
            Path(path).write_bytes(header + image.tobytes())
            return
        self.to_pil().save(path)

    def convert(self, format: PixelFormat) -> Image:
        """The image in another pixel format (alpha is dropped / set to 255; gray is the mean of R, G and B)."""
        format = PixelFormat(format)
        if format == self.format:
            return self
        data = self.tobytes()
        count = self.width * self.height
        if self.format == PixelFormat.GRAY8:
            rgb = bytes(b for v in data for b in (v, v, v))
        elif self.format == PixelFormat.RGB8:
            rgb = data
        elif self.format == PixelFormat.RGBA8:
            rgb = bytes(b for i in range(count) for b in data[4 * i : 4 * i + 3])
        else:
            rgb = bytes(b for i in range(count) for b in (data[4 * i + 2], data[4 * i + 1], data[4 * i]))
        if format == PixelFormat.RGB8:
            out = rgb
        elif format == PixelFormat.GRAY8:
            out = bytes((rgb[3 * i] + rgb[3 * i + 1] + rgb[3 * i + 2]) // 3 for i in range(count))
        elif format == PixelFormat.RGBA8:
            out = bytes(b for i in range(count) for b in (*rgb[3 * i : 3 * i + 3], 255))
        else:
            out = bytes(b for i in range(count) for b in (rgb[3 * i + 2], rgb[3 * i + 1], rgb[3 * i], 255))
        return Image(self.width, self.height, out, format)

    @staticmethod
    def from_numpy(array: Any) -> Image:
        """From a uint8 array of shape ``(height, width)`` (gray) or ``(height, width, channels)`` with 1, 3 (RGB) or 4 (RGBA) channels.
        Contiguous rows are used without a copy (the image keeps the array)."""
        import numpy

        a = numpy.asarray(array)
        if a.dtype != numpy.uint8:
            raise TypeError(f"images are uint8 arrays, not {a.dtype}")
        if a.ndim == 3 and a.shape[2] == 1:
            a = a[:, :, 0]
        if a.ndim == 2:
            format = PixelFormat.GRAY8
        elif a.ndim == 3 and a.shape[2] in (3, 4):
            format = PixelFormat.RGB8 if a.shape[2] == 3 else PixelFormat.RGBA8
        else:
            raise ValueError(f"image arrays are (height, width) or (height, width, 1 | 3 | 4), not {a.shape}")
        inner_contiguous = a.strides[1] == a.itemsize * (1 if a.ndim == 2 else a.shape[2]) and (a.ndim == 2 or a.strides[2] == 1)
        if not inner_contiguous or a.strides[0] <= 0:
            a = numpy.ascontiguousarray(a)
        if a.strides[0] == a.shape[1] * format.channels:
            return Image(a.shape[1], a.shape[0], a.reshape(-1), format)
        # Padded rows (a crop of a wider array): pass the rows with their stride.
        base = numpy.lib.stride_tricks.as_strided(a, shape=(a.strides[0] * (a.shape[0] - 1) + a.shape[1] * format.channels,), strides=(1,))
        return Image(a.shape[1], a.shape[0], base, format, a.strides[0])

    @staticmethod
    def from_pil(image: Any) -> Image:
        """From a Pillow image (``RGB``, ``RGBA`` and ``L`` as they are, other modes converted to RGB)."""
        mode = image.mode
        if mode not in ("RGB", "RGBA", "L"):
            image, mode = image.convert("RGB"), "RGB"
        format = {"RGB": PixelFormat.RGB8, "RGBA": PixelFormat.RGBA8, "L": PixelFormat.GRAY8}[mode]
        return Image(image.width, image.height, image.tobytes(), format)

    @staticmethod
    def open(path: str | os.PathLike[str]) -> Image:
        """Reads an image file: binary PPM / PGM (P6 / P5, 8 bits) without any package, every other format through Pillow."""
        data = Path(path).read_bytes()
        if data[:2] in (b"P5", b"P6"):
            return _read_pnm(data)
        from PIL import Image as PILImage

        with PILImage.open(path) as image:
            image.load()
            return Image.from_pil(image)


def _read_pnm(data: bytes) -> Image:
    fields: list[bytes] = []
    i = 2
    while len(fields) < 3:
        while data[i : i + 1].isspace():
            i += 1
        if data[i : i + 1] == b"#":
            while data[i : i + 1] not in (b"\n", b""):
                i += 1
            continue
        start = i
        while not data[i : i + 1].isspace():
            i += 1
        fields.append(data[start:i])
    width, height, maximum = (int(f) for f in fields)
    if maximum != 255:
        raise ValueError("only 8-bit PPM / PGM files are supported")
    gray = data[:2] == b"P5"
    channels = 1 if gray else 3
    pixels = data[i + 1 : i + 1 + width * height * channels]
    return Image(width, height, pixels, PixelFormat.GRAY8 if gray else PixelFormat.RGB8)


ImageInput = Union[Image, str, "os.PathLike[str]", Mapping[str, Any], Any]
"""What image arguments accept: an :class:`Image`, a file path, a numpy array, a Pillow image or a dict with ``width``, ``height``,
``pixels`` and optionally ``format`` / ``stride``."""


def to_image(value: ImageInput) -> Image:
    if isinstance(value, Image):
        return value
    if isinstance(value, (str, os.PathLike)):
        return Image.open(value)
    if isinstance(value, Mapping):
        return _from_fields(value.get, value)
    if hasattr(value, "__array_interface__") and hasattr(value, "dtype"):
        return Image.from_numpy(value)
    if hasattr(value, "mode") and hasattr(value, "tobytes") and hasattr(value, "width"):
        return Image.from_pil(value)
    if hasattr(value, "width") and hasattr(value, "height") and hasattr(value, "pixels"):
        return _from_fields(lambda key, default=None: getattr(value, key, default), value)
    raise TypeError(f"not an image: {type(value).__name__} (pass a sharplight.Image, a path, a numpy array or a Pillow image)")


_FORMAT_NAMES = {"rgb": 0, "rgb8": 0, "rgba": 1, "rgba8": 1, "bgra": 2, "bgra8": 2, "gray": 3, "gray8": 3, "l": 3}


def _from_fields(get: Any, value: Any) -> Image:
    """An image from a mapping / object with ``width``, ``height``, ``pixels`` and optionally ``format`` (a :class:`PixelFormat`, its
    number or name: ``"rgb"``, ``"rgba"``, ``"bgra"``, ``"gray"``) and ``stride``."""
    if get("pixels") is None:
        raise ValueError("an image needs pixels")
    given = get("format", 0)
    format = PixelFormat(_FORMAT_NAMES[given.lower()] if isinstance(given, str) else int(given or 0))
    return Image(int(get("width")), int(get("height")), get("pixels"), format, int(get("stride", 0) or 0))


def image_struct(value: ImageInput) -> tuple[n.Image, Any]:
    """The C struct of an image argument and what keeps its pixels alive during the call (the library copies them)."""
    image = to_image(value)
    struct = n.Image()
    struct.struct_size = sizeof(n.Image)
    struct.width = image.width
    struct.height = image.height
    struct.stride = image.stride
    struct.format = int(image.format)
    pixels = image.pixels
    if isinstance(pixels, bytes):
        keep: Any = pixels
        struct.pixels = ctypes.cast(ctypes.c_char_p(pixels), c_void_p).value
        return struct, (image, keep)
    view = memoryview(pixels)
    if not view.c_contiguous:
        keep = (c_ubyte * view.nbytes).from_buffer_copy(view.tobytes())
    elif view.readonly:
        if hasattr(pixels, "__array_interface__"):
            keep = pixels
            struct.pixels = pixels.__array_interface__["data"][0]
            return struct, (image, keep)
        keep = (c_ubyte * view.nbytes).from_buffer_copy(view)
    else:
        keep = (c_ubyte * view.nbytes).from_buffer(view.cast("B"))
    struct.pixels = ctypes.addressof(keep)
    return struct, (image, keep)


# ---- Output buffers ---------------------------------------------------------------------------------------------------------------


class Output:
    """A ``sharplight_output_allocator`` for one call: every large result array goes into a ``bytearray`` of its own, which the Python
    result then holds as a memoryview (no copy, no ``sharplight_free`` involved). Arrays the library did not place through it are copied
    out of the result (:meth:`view`)."""

    def __init__(self) -> None:
        self._buffers: dict[int, tuple[bytearray, int, int]] = {}
        self._callback = n.ALLOCATE_CALLBACK(self._allocate)
        self.struct = n.OutputAllocator()
        self.struct.struct_size = sizeof(n.OutputAllocator)
        self.struct.allocate = self._callback

    def pointer(self) -> Any:
        return ctypes.pointer(self.struct)

    def _allocate(self, _user: Any, size: int, alignment: int) -> int | None:
        try:
            alignment = max(alignment, 1)
            buffer = bytearray(size + alignment)
            base = ctypes.addressof((c_ubyte * len(buffer)).from_buffer(buffer))
            offset = (-base) % alignment
            address = base + offset
            self._buffers[address] = (buffer, offset, size)
            return address
        except BaseException:  # noqa: BLE001 - must not unwind into the library; NULL fails the call with out of memory
            return None

    def view(self, address: int | None, nbytes: int, format: str = "B") -> Any:
        """``nbytes`` at ``address`` of a result as a memoryview of ``format`` items: the Python buffer the library wrote into, or a
        copy of the result's memory."""
        if not address or nbytes <= 0:
            return memoryview(bytearray()).cast(format) if format != "B" else memoryview(b"")  # type: ignore[call-overload]
        placed = self._buffers.get(address)
        if placed is not None and placed[2] >= nbytes:
            buffer, offset, _ = placed
            view = memoryview(buffer)[offset : offset + nbytes]
        else:
            view = memoryview(bytearray(ctypes.string_at(address, nbytes)))
        return view.cast(format) if format != "B" else view  # type: ignore[call-overload]

    def image(self, struct: n.Image) -> Image | None:
        """An image of a result (its pixels as :meth:`view`); None when it has no pixels."""
        if not struct.pixels or struct.width <= 0 or struct.height <= 0:
            return None
        format = PixelFormat(struct.format)
        row = struct.width * format.channels
        stride = struct.stride or row
        pixels = self.view(struct.pixels, stride * (struct.height - 1) + row)
        return Image(struct.width, struct.height, pixels, format, stride)


def copied_image(struct: n.Image) -> Image:
    """An image valid during a callback only, copied (previews)."""
    format = PixelFormat(struct.format)
    row = struct.width * format.channels
    stride = struct.stride or row
    data = ctypes.string_at(struct.pixels, stride * (struct.height - 1) + row)
    return Image(struct.width, struct.height, data, format, stride)
