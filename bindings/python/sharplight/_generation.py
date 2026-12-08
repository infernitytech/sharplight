"""Image, video and 3D generation and video enhancement of :class:`~sharplight.Model` (docs/c-api.md, "Image generation", "Video
generation", "Video enhancement", "3D generation", "Generation progress")."""

from __future__ import annotations

import contextlib
import ctypes
import enum
import os
from collections.abc import Callable, Iterator, Sequence
from ctypes import byref, c_void_p, sizeof
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Union

from . import _core as _e
from . import _native as n
from ._images import Image, ImageInput, Output, copied_image, image_struct
from ._types import Audio

if TYPE_CHECKING:
    from ._engine import Cancellation

_GENERATE_SEED, _TINY_AUTOENCODER = 1, 2
_VIDEO_DYNAMIC_GUIDANCE, _VIDEO_NO_DYNAMIC_GUIDANCE, _VIDEO_TILED_DECODE, _VIDEO_NO_TILED_DECODE = 4, 8, 16, 32
_MESH_REMOVE_BACKGROUND, _MESH_KEEP_BACKGROUND, _MESH_GLB = 2, 4, 8
_MESH_POINT_CLOUD = 1


class GenerationPhase(enum.IntEnum):
    DENOISING = 0
    CONDITIONING = 1
    DECODING = 2
    ENCODING = 3
    RESTORING = 4
    WORKING = 5


class ColorCorrection(enum.IntEnum):
    DEFAULT = 0
    NONE = 1
    WAVELET = 2
    ADAIN = 3


class Side(enum.IntEnum):
    """Which side of the object a 3D generation view shows."""

    UNKNOWN = 0
    FRONT = 1
    LEFT = 2
    BACK = 3
    RIGHT = 4


@dataclass(frozen=True)
class GenerationProgress:
    """One progress report of an image, video or 3D generation."""

    phase: GenerationPhase | int
    step: int
    total_steps: int
    """0 = unknown."""
    fraction: float
    previews: tuple[Image, ...]
    """Low-resolution RGB previews (``preview_interval``; a video preview has several frames); usually empty."""


@dataclass(frozen=True)
class ImageControl:
    """A control condition (ControlNet) of :meth:`Model.generate_image`."""

    image: ImageInput | None = None
    """The condition image; None = the request's ``image`` (inpainting ControlNets)."""
    mode: int | None = None
    """Union ControlNets: one of ``image_generation_info.control_modes``."""
    scale: float = 0.0
    """Conditioning scale; 0 = 1."""
    start: float = 0.0
    end: float = 0.0
    """Fraction of the steps where the control ends; 0 = 1."""
    encoding: int = 0
    """Latent ControlNets: 0 = signed (2x - 1), 1 = half byte range."""


@dataclass(frozen=True)
class ImageGenerationInfo:
    flags: int
    width: int
    height: int
    steps: int
    guidance_scale: float
    image_guidance_scale: float
    aesthetic_score: float
    max_reference_images: int
    control_nets: int
    sampler: str | None
    control_modes: tuple[int, ...]
    size_multiple: int = 0
    """What a requested width / height must be a multiple of (64 SD 1.5 / 2.x, 32 SDXL, 16 FLUX / SD3 / ...); 0 = not known."""

    @property
    def guidance(self) -> bool:
        return bool(self.flags & 1)

    @property
    def image_guidance(self) -> bool:
        return bool(self.flags & 2)

    @property
    def tiny_autoencoder(self) -> bool:
        return bool(self.flags & 8)

    @property
    def control(self) -> bool:
        return bool(self.flags & 16)


@dataclass(frozen=True)
class GeneratedImages:
    images: tuple[Image, ...]
    """RGB8, tightly packed."""
    seed: int
    """The seed of the first image (image i used seed + i)."""
    total_ms: float

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> Image:
        return self.images[index]

    def __iter__(self) -> Iterator[Image]:
        return iter(self.images)

    @property
    def image(self) -> Image:
        return self.images[0]


@dataclass(frozen=True)
class Video:
    """A generated or enhanced video: RGB8 frames of one size, and the sound track of models that make one."""

    frames: tuple[Image, ...]
    frames_per_second: float
    seed: int
    total_ms: float
    audio: Audio | None = None

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> Image:
        return self.frames[index]

    def __iter__(self) -> Iterator[Image]:
        return iter(self.frames)

    def to_numpy(self) -> Any:
        """``(frames, height, width, 3)`` uint8 array (a copy; needs numpy)."""
        import numpy

        return numpy.stack([f.to_numpy() for f in self.frames])


@dataclass(frozen=True)
class VideoGenerationInfo:
    flags: int
    width: int
    height: int
    frames: int
    steps: int
    frames_per_second: float
    guidance_scale: float
    size_multiple: int
    frame_step: int
    sampler: str | None
    negative_prompt: str | None

    @property
    def takes_image(self) -> bool:
        return bool(self.flags & 1)

    @property
    def requires_image(self) -> bool:
        return bool(self.flags & 2)

    @property
    def takes_last_image(self) -> bool:
        return bool(self.flags & 4)


@dataclass(frozen=True)
class VideoEnhancementInfo:
    color_correction: ColorCorrection | int
    scale: float
    frames_per_batch: int
    size_multiple: int
    frame_multiple: int


@dataclass(frozen=True)
class MeshView:
    """One input view of :meth:`Model.generate_mesh`."""

    image: ImageInput
    side: Side | int = Side.UNKNOWN
    foreground: ImageInput | None = None
    """The object's mask (255 = object; GRAY8 or the alpha of RGBA8 / BGRA8); None = the model removes the background itself."""


@dataclass(frozen=True)
class Mesh:
    """A generated 3D object: ``positions`` / ``normals`` (float32 x, y, z per vertex), ``colors`` (uint8 r, g, b per vertex),
    ``indices`` (int32, three per counter-clockwise triangle; empty for a point cloud), and the binary glTF when asked for."""

    vertex_count: int
    triangle_count: int
    positions: memoryview
    normals: memoryview | None
    colors: memoryview | None
    indices: memoryview
    glb: bytes | None
    point_cloud: bool
    seed: int
    total_ms: float

    def save_glb(self, path: str | os.PathLike[str]) -> None:
        if self.glb is None:
            raise ValueError("the mesh was generated without glb=True")
        Path(path).write_bytes(self.glb)

    def to_numpy(self) -> tuple[Any, Any]:
        """``(positions (vertices, 3) float32, indices (triangles, 3) int32)`` views (needs numpy)."""
        import numpy

        positions = numpy.frombuffer(self.positions, dtype=numpy.float32).reshape(self.vertex_count, 3)
        indices = numpy.frombuffer(self.indices, dtype=numpy.int32).reshape(self.triangle_count, 3)
        return positions, indices


@dataclass(frozen=True)
class MeshGenerationInfo:
    flags: int
    max_images: int
    steps: int
    guidance_scale: float
    resolution: int

    @property
    def point_cloud(self) -> bool:
        return bool(self.flags & 1)

    @property
    def takes_images(self) -> bool:
        return bool(self.flags & 2)

    @property
    def takes_prompt(self) -> bool:
        return bool(self.flags & 4)


ProgressCallback = Callable[[GenerationProgress], None]
VideoInput = Union[Video, ImageInput, Sequence[ImageInput]]


@contextlib.contextmanager
def _cancellation_for(cancellation: Cancellation | None, callbacks: bool) -> Iterator[Cancellation | None]:
    """The request's cancellation: the caller's, or (with callbacks, whose exceptions cancel the call) an own one."""
    if cancellation is not None or not callbacks:
        yield cancellation
        return
    own = _e.Cancellation()
    try:
        yield own
    finally:
        own.close()


def _generation_callback(guard: Any, on_progress: ProgressCallback | None) -> Any:
    if on_progress is None:
        return n.GENERATION_CALLBACK()
    sink = on_progress

    def report(_user: Any, p: Any) -> None:
        c = p.contents
        previews = []
        if c.previews:
            for i in range(c.preview_count):
                previews.append(copied_image(n.at(c.previews, c.preview_size, i, n.Image)))  # type: ignore[arg-type]
        phase = GenerationPhase(c.phase) if c.phase in GenerationPhase._value2member_map_ else c.phase
        sink(GenerationProgress(phase, c.step, c.total_steps, c.fraction, tuple(previews)))

    return n.GENERATION_CALLBACK(guard.wrap(report))


def _video(pointer: c_void_p, output: Output) -> Video:
    r = _e._result(pointer, n.VideoResult)
    frames = []
    for i in range(r.frame_count):
        frame = output.image(n.at(r.frames, r.frame_size, i, n.Image))  # type: ignore[arg-type]
        if frame is not None:
            frames.append(frame)
    audio = None
    if r.audio_samples and r.audio_frames:
        samples = output.view(r.audio_samples, r.audio_frames * r.audio_channels * 4, "f")
        audio = Audio(samples, r.audio_sample_rate, r.audio_channels)  # type: ignore[arg-type]
    return Video(tuple(frames), r.frames_per_second, r.seed, r.total_ms, audio)


def _image_array(images: Sequence[ImageInput]) -> tuple[Any, Any]:
    """A C array of sharplight_image (by value) and what keeps the pixels alive."""
    structs = [image_struct(i) for i in images]
    array = (n.Image * len(structs))(*(s for s, _ in structs))
    return array, structs


def _optional_image(value: ImageInput | None) -> tuple[Any, Any]:
    if value is None:
        return None, None
    struct, keep = image_struct(value)
    return ctypes.pointer(struct), (struct, keep)


class _GenerationTasks:
    """The generation methods of :class:`~sharplight.Model`."""

    def _live(self) -> c_void_p:  # implemented by Model
        raise NotImplementedError

    # ---- Image generation ---------------------------------------------------------------------------------------------------------

    @property
    def image_generation_info(self) -> ImageGenerationInfo:
        """The defaults and capabilities of a loaded image generation model (task ``"image-generation"``)."""
        pointer = c_void_p()
        _e._call(n.lib().sharplight_model_get_image_generation_info, self._live(), byref(pointer))
        try:
            r = _e._result(pointer, n.ImageGenerationInfo)
            modes = tuple(r.control_modes[i] for i in range(r.control_mode_count)) if r.control_modes else ()
            return ImageGenerationInfo(
                r.flags,
                r.width,
                r.height,
                r.steps,
                r.guidance_scale,
                r.image_guidance_scale,
                r.aesthetic_score,
                r.max_reference_images,
                r.control_nets,
                n.text(r.sampler),
                modes,
                r.size_multiple if _e._has(r, "size_multiple") else 0,
            )
        finally:
            _e._free(pointer)

    def generate_image(
        self,
        prompt: str,
        *,
        negative_prompt: str | None = None,
        width: int = 0,
        height: int = 0,
        steps: int = 0,
        count: int = 0,
        seed: int | None = None,
        guidance_scale: float = 0.0,
        sampler: str | None = None,
        image: ImageInput | None = None,
        mask: ImageInput | None = None,
        strength: float = 0.0,
        reference_images: Sequence[ImageInput] = (),
        controls: Sequence[ImageControl] = (),
        image_guidance_scale: float = 0.0,
        aesthetic_score: float = 0.0,
        negative_aesthetic_score: float = 0.0,
        refiner_start: float = 0.0,
        tiny_autoencoder: bool = False,
        preview_interval: int = 0,
        on_progress: ProgressCallback | None = None,
        cancellation: Cancellation | None = None,
    ) -> GeneratedImages:
        """Generates ``count`` images (default 1) from ``prompt`` on an image generation model (task ``"image-generation"``: Stable
        Diffusion, SDXL, SD3, FLUX, ...). 0 / None = the model's default (:attr:`image_generation_info`). ``image`` (+ ``strength``):
        image-to-image, + ``mask`` (white = regenerate): inpainting, or the image to edit (instruction editing models). ``on_progress``
        receives :class:`GenerationProgress` on this thread, with previews every ``preview_interval`` steps."""
        with _cancellation_for(cancellation, on_progress is not None) as cancel:
            guard = _e._Guard(cancel)
            output = Output()
            options = n.ImageGenerationOptions()
            options.struct_size = sizeof(n.ImageGenerationOptions)
            options.flags = _TINY_AUTOENCODER if tiny_autoencoder else 0
            if seed is not None:
                options.flags |= _GENERATE_SEED
                options.seed = seed
            options.negative_prompt = n.encode(negative_prompt)
            options.sampler = n.encode(sampler)
            options.cancellation = _e._cancellation_handle(cancel)
            options.width, options.height, options.steps, options.count = width, height, steps, count
            options.preview_interval = preview_interval
            options.guidance_scale = guidance_scale
            options.image_guidance_scale = image_guidance_scale
            options.strength = strength
            options.aesthetic_score = aesthetic_score
            options.negative_aesthetic_score = negative_aesthetic_score
            options.refiner_start = refiner_start
            image_p, keep_image = _optional_image(image)
            mask_p, keep_mask = _optional_image(mask)
            options.image = image_p
            options.mask = mask_p
            keep_refs = None
            if reference_images:
                refs, keep_refs = _image_array(list(reference_images))
                options.reference_images = refs
                options.reference_image_count = len(refs)
            control_array = (n.ImageControl * len(controls))()
            keep_controls = []
            for i, control in enumerate(controls):
                c = control_array[i]
                c.struct_size = sizeof(n.ImageControl)
                c.mode = 0 if control.mode is None else control.mode + 1
                c.scale, c.start, c.end, c.encoding = control.scale, control.start, control.end, control.encoding
                if control.image is not None:
                    pointer_, keep = _optional_image(control.image)
                    c.image = pointer_
                    keep_controls.append(keep)
            if controls:
                options.controls = control_array
                options.control_count = len(controls)
            callback = _generation_callback(guard, on_progress)
            options.on_progress = callback
            options.output = output.pointer()
            pointer = c_void_p()
            guard.call(n.lib().sharplight_model_generate_image, self._live(), n.encode(prompt), byref(options), byref(pointer))
            del keep_image, keep_mask, keep_refs, keep_controls
        try:
            r = _e._result(pointer, n.ImageGenerationResult)
            images = []
            for i in range(r.image_count):
                generated = output.image(n.at(r.images, r.image_size, i, n.Image))  # type: ignore[arg-type]
                if generated is not None:
                    images.append(generated)
            return GeneratedImages(tuple(images), r.seed, r.total_ms)
        finally:
            _e._free(pointer)

    # ---- Video generation and enhancement -----------------------------------------------------------------------------------------

    @property
    def video_generation_info(self) -> VideoGenerationInfo:
        """The defaults and capabilities of a loaded video generation model (task ``"video-generation"``)."""
        pointer = c_void_p()
        _e._call(n.lib().sharplight_model_get_video_generation_info, self._live(), byref(pointer))
        try:
            r = _e._result(pointer, n.VideoGenerationInfo)
            return VideoGenerationInfo(
                r.flags,
                r.width,
                r.height,
                r.frames,
                r.steps,
                r.frames_per_second,
                r.guidance_scale,
                r.size_multiple,
                r.frame_step,
                n.text(r.sampler),
                n.text(r.negative_prompt),
            )
        finally:
            _e._free(pointer)

    def generate_video(
        self,
        prompt: str,
        *,
        negative_prompt: str | None = None,
        width: int = 0,
        height: int = 0,
        frames: int = 0,
        steps: int = 0,
        frames_per_second: float = 0.0,
        seed: int | None = None,
        guidance_scale: float = 0.0,
        guidance_scale_2: float = 0.0,
        sampler: str | None = None,
        image: ImageInput | None = None,
        last_image: ImageInput | None = None,
        dynamic_guidance: bool | None = None,
        tiled_decode: bool | None = None,
        preview_interval: int = 0,
        on_progress: ProgressCallback | None = None,
        cancellation: Cancellation | None = None,
    ) -> Video:
        """Generates a video from ``prompt`` on a video generation model (task ``"video-generation"``: CogVideoX, Wan, LTX-Video, Mochi,
        HunyuanVideo, ...). ``image`` / ``last_image``: first / last frame (image-to-video models). 0 / None = the model's default
        (:attr:`video_generation_info`)."""
        with _cancellation_for(cancellation, on_progress is not None) as cancel:
            guard = _e._Guard(cancel)
            output = Output()
            options = n.VideoGenerationOptions()
            options.struct_size = sizeof(n.VideoGenerationOptions)
            flags = 0
            if seed is not None:
                flags |= _GENERATE_SEED
                options.seed = seed
            if dynamic_guidance is not None:
                flags |= _VIDEO_DYNAMIC_GUIDANCE if dynamic_guidance else _VIDEO_NO_DYNAMIC_GUIDANCE
            if tiled_decode is not None:
                flags |= _VIDEO_TILED_DECODE if tiled_decode else _VIDEO_NO_TILED_DECODE
            options.flags = flags
            options.negative_prompt = n.encode(negative_prompt)
            options.sampler = n.encode(sampler)
            image_p, keep_image = _optional_image(image)
            last_p, keep_last = _optional_image(last_image)
            options.image = image_p
            options.last_image = last_p
            options.cancellation = _e._cancellation_handle(cancel)
            options.frames_per_second = frames_per_second
            options.width, options.height, options.frames, options.steps = width, height, frames, steps
            options.preview_interval = preview_interval
            options.guidance_scale = guidance_scale
            options.guidance_scale_2 = guidance_scale_2
            callback = _generation_callback(guard, on_progress)
            options.on_progress = callback
            options.output = output.pointer()
            pointer = c_void_p()
            guard.call(n.lib().sharplight_model_generate_video, self._live(), n.encode(prompt), byref(options), byref(pointer))
            del keep_image, keep_last
        try:
            return _video(pointer, output)
        finally:
            _e._free(pointer)

    @property
    def video_enhancement_info(self) -> VideoEnhancementInfo:
        """The defaults of a loaded video enhancement model (task ``"video-enhancement"``)."""
        pointer = c_void_p()
        _e._call(n.lib().sharplight_model_get_video_enhancement_info, self._live(), byref(pointer))
        try:
            r = _e._result(pointer, n.VideoEnhancementInfo)
            correction: ColorCorrection | int = r.color_correction
            if correction in ColorCorrection._value2member_map_:
                correction = ColorCorrection(correction)
            return VideoEnhancementInfo(correction, r.scale, r.frames_per_batch, r.size_multiple, r.frame_multiple)
        finally:
            _e._free(pointer)

    def enhance_video(
        self,
        frames: VideoInput,
        *,
        width: int = 0,
        height: int = 0,
        scale: float = 0.0,
        frames_per_second: float = 0.0,
        frames_per_batch: int = 0,
        color_correction: ColorCorrection | int = ColorCorrection.DEFAULT,
        seed: int | None = None,
        on_progress: ProgressCallback | None = None,
        cancellation: Cancellation | None = None,
    ) -> Video:
        """Restores and upscales a video (a :class:`Video`, a list of frames of one size) or one image on a video enhancement model (task
        ``"video-enhancement"``: SeedVR2). Output size: ``width`` / ``height`` (one of them keeps the aspect ratio), else input size *
        ``scale`` (0 = the model's default)."""
        if isinstance(frames, Video):
            items: list[ImageInput] = list(frames.frames)
            frames_per_second = frames_per_second or frames.frames_per_second
        elif isinstance(frames, (list, tuple)):
            items = list(frames)
        else:
            items = [frames]
        if not items:
            raise ValueError("no frames")
        with _cancellation_for(cancellation, on_progress is not None) as cancel:
            guard = _e._Guard(cancel)
            output = Output()
            array, keep = _image_array(items)
            options = n.VideoEnhancementOptions()
            options.struct_size = sizeof(n.VideoEnhancementOptions)
            if seed is not None:
                options.flags = _GENERATE_SEED
                options.seed = seed
            options.cancellation = _e._cancellation_handle(cancel)
            options.frames_per_second = frames_per_second
            options.width, options.height, options.scale = width, height, scale
            options.frames_per_batch = frames_per_batch
            options.color_correction = int(color_correction)
            callback = _generation_callback(guard, on_progress)
            options.on_progress = callback
            options.output = output.pointer()
            pointer = c_void_p()
            guard.call(n.lib().sharplight_model_enhance_video, self._live(), array, len(items), byref(options), byref(pointer))
            del keep
        try:
            return _video(pointer, output)
        finally:
            _e._free(pointer)

    # ---- 3D generation ------------------------------------------------------------------------------------------------------------

    @property
    def mesh_generation_info(self) -> MeshGenerationInfo:
        """The defaults and capabilities of a loaded 3D generation model (task ``"3d-generation"``)."""
        pointer = c_void_p()
        _e._call(n.lib().sharplight_model_get_mesh_generation_info, self._live(), byref(pointer))
        try:
            r = _e._result(pointer, n.MeshGenerationInfo)
            return MeshGenerationInfo(r.flags, r.max_images, r.steps, r.guidance_scale, r.resolution)
        finally:
            _e._free(pointer)

    def generate_mesh(
        self,
        views: ImageInput | MeshView | Sequence[ImageInput | MeshView] = (),
        *,
        prompt: str | None = None,
        glb: bool = True,
        remove_background: bool | None = None,
        resolution: int = 0,
        steps: int = 0,
        guidance_scale: float = 0.0,
        foreground_ratio: float = 0.0,
        seed: int | None = None,
        on_progress: ProgressCallback | None = None,
        cancellation: Cancellation | None = None,
    ) -> Mesh:
        """Generates a 3D object from photos (one image, :class:`MeshView` s, or a list of them; none for text-to-3D models with
        ``prompt``) on a 3D generation model (task ``"3d-generation"``: TripoSR, Hunyuan3D, ...). ``glb=True`` also returns the mesh as
        binary glTF bytes (:meth:`Mesh.save_glb`)."""
        if isinstance(views, (list, tuple)):
            items: list[Any] = list(views)
        elif isinstance(views, MeshView) or views is not None:
            items = [views]
        else:
            items = []
        with _cancellation_for(cancellation, on_progress is not None) as cancel:
            guard = _e._Guard(cancel)
            output = Output()
            view_array = (n.MeshView * len(items))()
            keep: list[Any] = []
            for i, view in enumerate(items):
                if not isinstance(view, MeshView):
                    view = MeshView(view)
                v = view_array[i]
                v.struct_size = sizeof(n.MeshView)
                v.side = int(view.side)
                image_p, keep_image = _optional_image(view.image)
                fg_p, keep_fg = _optional_image(view.foreground)
                v.image = image_p
                v.foreground = fg_p
                keep += [keep_image, keep_fg]
            options = n.MeshGenerationOptions()
            options.struct_size = sizeof(n.MeshGenerationOptions)
            flags = _MESH_GLB if glb else 0
            if seed is not None:
                flags |= _GENERATE_SEED
                options.seed = seed
            if remove_background is not None:
                flags |= _MESH_REMOVE_BACKGROUND if remove_background else _MESH_KEEP_BACKGROUND
            options.flags = flags
            options.prompt = n.encode(prompt)
            options.cancellation = _e._cancellation_handle(cancel)
            options.resolution, options.steps = resolution, steps
            options.guidance_scale, options.foreground_ratio = guidance_scale, foreground_ratio
            callback = _generation_callback(guard, on_progress)
            options.on_progress = callback
            options.output = output.pointer()
            pointer = c_void_p()
            guard.call(
                n.lib().sharplight_model_generate_mesh,
                self._live(),
                view_array if items else None,
                len(items),
                byref(options),
                byref(pointer),
            )
            del keep
        try:
            r = _e._result(pointer, n.MeshResult)
            vertices, triangles = r.vertex_count, r.triangle_count
            return Mesh(
                vertices,
                triangles,
                output.view(r.positions, vertices * 12, "f"),
                output.view(r.normals, vertices * 12, "f") if r.normals else None,
                output.view(r.colors, vertices * 3) if r.colors else None,
                output.view(r.indices, triangles * 12, "i"),
                ctypes.string_at(r.glb, r.glb_size) if r.glb and r.glb_size else None,
                bool(r.flags & _MESH_POINT_CLOUD),
                r.seed,
                r.total_ms,
            )
        finally:
            _e._free(pointer)
