"""WAV files to and from :class:`~sharplight.Audio` (16-bit / 24-bit / 32-bit PCM and 32-bit float), with the standard library only."""

from __future__ import annotations

import os
import struct
import sys
from array import array
from typing import Union

from ._types import Audio

PathLike = Union[str, "os.PathLike[str]"]


def read_wav(path: PathLike) -> Audio:
    """Reads a WAV file (PCM 8 / 16 / 24 / 32-bit or IEEE float 32-bit, any channel count) as float samples -1..1."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"{path}: not a WAV file")
    offset = 12
    fmt = None
    payload = None
    while offset + 8 <= len(data):
        chunk_id, size = data[offset : offset + 4], struct.unpack_from("<I", data, offset + 4)[0]
        body = data[offset + 8 : offset + 8 + size]
        if chunk_id == b"fmt ":
            fmt = struct.unpack_from("<HHIIHH", body)
            if fmt[0] == 0xFFFE and len(body) >= 26:  # WAVE_FORMAT_EXTENSIBLE: the sub-format's first two bytes
                fmt = (struct.unpack_from("<H", body, 24)[0],) + fmt[1:]
        elif chunk_id == b"data":
            payload = body
        offset += 8 + size + (size & 1)
    if fmt is None or payload is None:
        raise ValueError(f"{path}: WAV file without fmt or data chunk")
    format_tag, channels, rate, _, _, bits = fmt
    samples = array("f")
    if format_tag == 3 and bits == 32:
        samples.frombytes(payload[: len(payload) // 4 * 4])
        if sys.byteorder == "big":
            samples.byteswap()
    elif format_tag == 1 and bits in (8, 16, 32):
        code = {8: "B", 16: "h", 32: "i"}[bits]
        ints = array(code)
        ints.frombytes(payload[: len(payload) // ints.itemsize * ints.itemsize])
        if sys.byteorder == "big":
            ints.byteswap()
        if bits == 8:
            samples = array("f", ((v - 128) / 128.0 for v in ints))
        else:
            scale = 1.0 / (1 << (bits - 1))
            samples = array("f", (v * scale for v in ints))
    elif format_tag == 1 and bits == 24:
        count = len(payload) // 3
        scale = 1.0 / (1 << 23)
        samples = array("f", (int.from_bytes(payload[3 * i : 3 * i + 3], "little", signed=True) * scale for i in range(count)))
    else:
        raise ValueError(f"{path}: unsupported WAV encoding (format {format_tag}, {bits} bits)")
    return Audio(samples, rate, channels)


def write_wav(path: PathLike, audio: Audio) -> None:
    """Writes audio as a 16-bit PCM WAV file."""
    ints = array("h", (max(-32768, min(32767, round(v * 32767.0))) for v in audio.samples))
    if sys.byteorder == "big":
        ints.byteswap()
    payload = ints.tobytes()
    channels = max(audio.channels, 1)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(payload),
        b"WAVE",
        b"fmt ",
        16,
        1,
        channels,
        audio.sample_rate,
        audio.sample_rate * channels * 2,
        channels * 2,
        16,
        b"data",
        len(payload),
    )
    with open(path, "wb") as f:
        f.write(header + payload)
