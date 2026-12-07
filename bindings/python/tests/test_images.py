"""sharplight.Image and the output allocator; no library needed."""

from __future__ import annotations

import ctypes
from pathlib import Path

import pytest

import sharplight
from sharplight import PixelFormat, _images, _native


def _gradient(width: int = 5, height: int = 3) -> sharplight.Image:
    pixels = bytes((x * 40) % 256 if c == 0 else (y * 80 if c == 1 else 7) for y in range(height) for x in range(width) for c in range(3))
    return sharplight.Image(width, height, pixels)


def test_image_checks_its_buffer() -> None:
    with pytest.raises(ValueError):
        sharplight.Image(4, 4, bytes(47))
    with pytest.raises(ValueError):
        sharplight.Image(4, 4, bytes(64), PixelFormat.RGBA8, stride=8)
    image = sharplight.Image(2, 2, bytes(10), PixelFormat.GRAY8, stride=8)  # the last row needs only width bytes
    assert image.stride == 8 and image.tobytes() == bytes(4)


def test_ppm_round_trip_and_conversions(tmp_path: Path) -> None:
    image = _gradient()
    image.save(tmp_path / "a.ppm")
    back = sharplight.Image.open(tmp_path / "a.ppm")
    assert back.size == (5, 3) and back.tobytes() == image.tobytes()
    rgba = image.convert(PixelFormat.RGBA8)
    bgra = image.convert(PixelFormat.BGRA8)
    assert rgba.tobytes()[:4] == bytes((0, 0, 7, 255)) and bgra.tobytes()[4:8] == bytes((7, 0, 40, 255))
    assert bgra.convert(PixelFormat.RGB8).tobytes() == image.tobytes()
    gray = image.convert(PixelFormat.GRAY8)
    gray.save(tmp_path / "a.pgm")
    assert sharplight.Image.open(tmp_path / "a.pgm").tobytes() == gray.tobytes()


def test_image_struct_of_bytes_and_padded_rows() -> None:
    padded = bytes(range(2 * 10 - 4))  # 2 rows of 2 RGB pixels with a stride of 10
    struct, keep = _images.image_struct(sharplight.Image(2, 2, padded, stride=10))
    assert (struct.width, struct.height, struct.stride, struct.format) == (2, 2, 10, 0)
    assert ctypes.string_at(struct.pixels, 16) == padded
    struct, keep = _images.image_struct({"width": 1, "height": 1, "pixels": bytearray(b"\x01\x02\x03\x04"), "format": PixelFormat.BGRA8})
    assert struct.format == 2 and ctypes.string_at(struct.pixels, 4) == b"\x01\x02\x03\x04"
    with pytest.raises(TypeError):
        _images.image_struct(42)


def test_numpy_images() -> None:
    numpy = pytest.importorskip("numpy")
    array = numpy.arange(4 * 6 * 3, dtype=numpy.uint8).reshape(4, 6, 3)
    image = sharplight.Image.from_numpy(array)
    assert (image.size, image.format) == ((6, 4), PixelFormat.RGB8)
    assert (image.to_numpy() == array).all()
    crop = array[1:3, 2:5]  # rows of the wider array: passed with their stride, no copy
    cropped = sharplight.Image.from_numpy(crop)
    assert cropped.stride == 18 and (cropped.to_numpy() == crop).all()
    struct, keep = _images.image_struct(crop)
    assert ctypes.string_at(struct.pixels, 9) == crop[0].tobytes()
    gray = sharplight.Image.from_numpy(numpy.zeros((3, 2, 1), numpy.uint8))
    assert gray.format == PixelFormat.GRAY8 and gray.to_numpy().shape == (3, 2)
    readonly = numpy.frombuffer(bytes(range(12)), numpy.uint8).reshape(2, 2, 3)
    struct, keep = _images.image_struct(readonly)
    assert ctypes.string_at(struct.pixels, 12) == bytes(range(12))
    with pytest.raises(TypeError):
        sharplight.Image.from_numpy(numpy.zeros((2, 2, 3), numpy.float32))


def test_pil_images(tmp_path: Path) -> None:
    pil = pytest.importorskip("PIL.Image")
    image = _gradient()
    converted = image.to_pil()
    assert converted.mode == "RGB" and converted.size == (5, 3)
    assert sharplight.Image.from_pil(converted).tobytes() == image.tobytes()
    image.save(tmp_path / "a.png")
    assert sharplight.Image.open(tmp_path / "a.png").tobytes() == image.tobytes()
    bgra = image.convert(PixelFormat.BGRA8).to_pil()
    assert bgra.mode == "RGBA" and bgra.getpixel((1, 0)) == (40, 0, 7, 255)
    assert _images.to_image(pil.new("P", (2, 2))).format == PixelFormat.RGB8


def test_output_allocator_places_arrays_in_python_buffers() -> None:
    output = _images.Output()
    allocate = output.struct.allocate
    address = allocate(None, 64, 8)
    assert address and address % 8 == 0
    ctypes.memmove(address, bytes(range(64)), 64)
    view = output.view(address, 64)
    assert bytes(view) == bytes(range(64)) and isinstance(view.obj, bytearray)
    floats = output.view(address, 16, "f")
    assert len(floats) == 4
    other = (ctypes.c_ubyte * 4)(1, 2, 3, 4)  # memory the allocator did not hand out: copied
    assert bytes(output.view(ctypes.addressof(other), 4)) == b"\x01\x02\x03\x04"
    assert len(output.view(None, 0, "f")) == 0
    assert ctypes.sizeof(_native.OutputAllocator) == output.struct.struct_size
