"""Image / video / 3D generation and video enhancement (#2046) on tiny models (see task_models.py); skipped without them."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

import sharplight
from task_models import PYTHON_TESTS, task_model


@pytest.fixture(scope="module")
def generator(engine: sharplight.Engine, device: str) -> Iterator[sharplight.Model]:
    path = task_model("IMAGE_MODEL", PYTHON_TESTS / "tiny-flux.slm")
    with engine.load_model(path, task="image-generation", device=device) as model:
        yield model


def test_generate_image(generator: sharplight.Model) -> None:
    info = generator.image_generation_info
    assert info.width > 0 and info.steps > 0 and info.sampler
    assert info.size_multiple > 0 and 64 % info.size_multiple == 0  # the 64-pixel runs below are multiples of it
    progress: list[sharplight.GenerationProgress] = []
    result = generator.generate_image(
        "a cat", width=64, height=64, steps=2, count=2, seed=7, preview_interval=1, on_progress=progress.append
    )
    assert len(result) == 2 and result.seed == 7
    assert all(i.size == (64, 64) and i.format == sharplight.PixelFormat.RGB8 for i in result)
    assert any(p.phase == sharplight.GenerationPhase.DENOISING and p.total_steps > 0 for p in progress)
    assert any(p.previews for p in progress) and progress[-1].fraction > 0
    again = generator.generate_image("a cat", width=64, height=64, steps=2, count=1, seed=7)
    assert again.image.tobytes() == result.image.tobytes()


def test_image_to_image(generator: sharplight.Model) -> None:
    source = sharplight.Image(64, 64, bytes(range(256)) * 48)
    result = generator.generate_image("a cat", image=source, strength=0.5, steps=2, seed=1)
    assert result.image.size == (64, 64)


def test_generation_callback_errors_and_cancellation(generator: sharplight.Model) -> None:
    def fail(_progress: sharplight.GenerationProgress) -> None:
        raise LookupError("stop here")

    with pytest.raises(LookupError, match="stop here"):
        generator.generate_image("a cat", width=64, height=64, steps=2, on_progress=fail)
    with sharplight.Cancellation() as cancellation:
        cancellation.cancel()
        with pytest.raises(sharplight.CancelledError):
            generator.generate_image("a cat", width=64, height=64, steps=2, cancellation=cancellation)
    with sharplight.Cancellation() as cancellation:

        def cancel(_progress: sharplight.GenerationProgress) -> None:
            cancellation.cancel()

        with pytest.raises(sharplight.CancelledError):
            generator.generate_image("a cat", width=64, height=64, steps=2, on_progress=cancel, cancellation=cancellation)


def test_generate_video(engine: sharplight.Engine, device: str) -> None:
    with engine.load_model(task_model("VIDEO_MODEL", PYTHON_TESTS / "cogvideo.slm"), task="video-generation", device=device) as model:
        info = model.video_generation_info
        assert info.size_multiple > 0 and info.frame_step > 0
        progress: list[sharplight.GenerationProgress] = []
        size = 2 * info.size_multiple
        video = model.generate_video(
            "a cat", width=size, height=size, frames=1 + info.frame_step, steps=2, seed=3, on_progress=progress.append
        )
        assert len(video) > 0 and video.frames[0].size == (size, size) and video.seed == 3 and video.frames_per_second > 0
        phases = {p.phase for p in progress}
        assert sharplight.GenerationPhase.DENOISING in phases and sharplight.GenerationPhase.DECODING in phases
        numpy = pytest.importorskip("numpy")
        assert video.to_numpy().shape == (len(video), size, size, 3) and video.to_numpy().dtype == numpy.uint8


def test_image_to_video(engine: sharplight.Engine, device: str) -> None:
    path = task_model("VIDEO_I2V_MODEL", PYTHON_TESTS / "cogvideo-i2v.slm")
    with engine.load_model(path, task="video-generation", device=device) as model:
        info = model.video_generation_info
        assert info.takes_image
        first = sharplight.Image(64, 64, bytes(128 for _ in range(64 * 64 * 3)))
        video = model.generate_video("a cat", image=first, frames=1 + info.frame_step, steps=2, seed=1)
        assert len(video) > 0


def test_enhance_video(engine: sharplight.Engine, device: str) -> None:
    with engine.load_model(task_model("ENHANCE_MODEL"), task="video-enhancement", device=device) as model:
        info = model.video_enhancement_info
        frame = sharplight.Image(32, 32, bytes(range(256)) * 12)
        progress: list[sharplight.GenerationProgress] = []
        video = model.enhance_video([frame, frame], scale=2, seed=1, on_progress=progress.append)
        assert len(video) >= 1 and video.frames[0].size == (64, 64) and progress
        assert info.size_multiple > 0


def test_generate_mesh(engine: sharplight.Engine, device: str, tmp_path: Path) -> None:
    with engine.load_model(task_model("MESH_MODEL"), task="3d-generation", device=device) as model:
        info = model.mesh_generation_info
        progress: list[sharplight.GenerationProgress] = []
        photo = sharplight.Image(64, 64, bytes(200 if 16 <= (i // 3) % 64 < 48 else 30 for i in range(64 * 64 * 3)))
        views = photo if info.takes_images else ()
        prompt = None if info.takes_images else "a cube"
        mesh = model.generate_mesh(views, prompt=prompt, seed=1, resolution=64, on_progress=progress.append)
        assert mesh.vertex_count > 0 and len(mesh.positions) == 3 * mesh.vertex_count
        if not mesh.point_cloud:
            assert len(mesh.indices) == 3 * mesh.triangle_count and mesh.glb and mesh.glb[:4] == b"glTF"
            mesh.save_glb(tmp_path / "mesh.glb")
        assert progress and all(0 <= p.fraction <= 1 for p in progress)
