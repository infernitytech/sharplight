"""Model paths of the vision, generation and audio task tests (#2046).

Each model comes from ``SHARPLIGHT_TEST_<NAME>``, else from the C API smoke test's ``SHARPLIGHT_SMOKE_<NAME>`` (tools/c-api-check/run.sh),
else a default under ``~/models``; a missing model skips its tests. Models load as ``.slm`` (or GGUF): convert Hugging Face folders with
``sharplight-convert convert <folder> <out.slm>`` (samples/Sharplight.Convert). The tiny / small defaults of ``~/models/python-tests`` are
the artifact ``models/python-task-models-issue-2046.tar.gz`` (extract into ``~/models``):

    IMAGE_MODEL             tiny-flux.slm         tiny-random-flux dev (image generation)
    VIDEO_MODEL             cogvideo.slm          tiny-random CogVideoX 1.5 (video generation)
    VIDEO_I2V_MODEL         cogvideo-i2v.slm      tiny-random CogVideoX 1.5 I2V (image-to-video)
    AUDIO_GENERATION_MODEL  stable-audio.slm      tiny-random Stable Audio (audio generation)
    VAD_MODEL               silero.slm            Silero VAD 16 kHz (voice activity)
    VAD_STREAM_MODEL        (~/models/audio-models/silero-vad/silero-vad-v6.3.gguf, artifact refs/silero-vad-issue-2873.tar.gz) the stream test
    CODEC_MODEL             encodec.slm           facebook/encodec_24khz (audio codec)

Vision defaults are the real small models of ``~/models/vision/slm`` (resnet-18, siglip-base-patch16-224, rtdetr-r18vd,
depth-anything-v2-small, sam2.1-hiera-tiny, segformer-b0-ade-512, pp-ocrv5-mobile, real-esrgan-x4plus; all but the last two are the
artifact ``models/vision-slm-issue-2105.tar.gz``). Without a default (only through
the variables): ENHANCE_MODEL, MESH_MODEL, AUDIO_EMBED_MODEL, SEPARATION_MODEL, MUSIC_MODEL.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

MODELS = Path.home() / "models"
PYTHON_TESTS = MODELS / "python-tests"
VISION = MODELS / "vision" / "slm"


def task_model(name: str, default: Path | None = None) -> Path:
    for variable in (f"SHARPLIGHT_TEST_{name}", f"SHARPLIGHT_SMOKE_{name}"):
        value = os.environ.get(variable)
        if value:
            path = Path(value).expanduser()
            if not path.exists():
                pytest.skip(f"{variable}: {path} is missing")
            return path
    if default is None or not default.exists():
        pytest.skip(f"SHARPLIGHT_TEST_{name} is not set" + (f" and {default} is missing" if default else ""))
    return default
