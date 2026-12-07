from __future__ import annotations

import math
from array import array
from pathlib import Path

import sharplight


def test_wav_round_trip(tmp_path: Path) -> None:
    samples = array("f", (0.5 * math.sin(i / 10) for i in range(2000)))
    path = tmp_path / "tone.wav"
    sharplight.write_wav(path, sharplight.Audio(samples, 8000, 2))
    audio = sharplight.read_wav(path)
    assert (audio.sample_rate, audio.channels, audio.frames) == (8000, 2, 1000)
    assert max(abs(a - b) for a, b in zip(audio.samples, samples)) < 1e-4
