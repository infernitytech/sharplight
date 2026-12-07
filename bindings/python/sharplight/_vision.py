"""Vision tasks of :class:`~sharplight.Model` (docs/c-api.md, "Vision"): classification, embeddings, detection, depth, segmentation, OCR
and upscaling."""

from __future__ import annotations

import ctypes
import weakref
from collections.abc import Iterable, Sequence
from ctypes import byref, c_int32, c_void_p, sizeof
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from . import _engine as _e
from . import _native as n
from ._images import Image, ImageInput, Output, PixelFormat, image_struct
from ._types import Embeddings, LabelScore

if TYPE_CHECKING:
    from ._engine import Cancellation

_SCORE_THRESHOLD, _NO_NORMALIZE, _NO_MASKS, _CLASS_AGNOSTIC_NMS, _MODEL_SIZE, _LOGITS, _SINGLE_MASK = 1, 2, 4, 8, 16, 32, 64
_SEGMENT_BOX = 1
_REGION_BOX, _REGION_CONFIDENCE = 1, 2


@dataclass(frozen=True)
class ImageClassification:
    labels: tuple[LabelScore, ...]
    """Best first; ``index`` is the label's index in the model's labels, or the candidate's index (zero-shot)."""
    total_ms: float

    @property
    def label(self) -> str | None:
        return self.labels[0].label if self.labels else None


@dataclass(frozen=True)
class DetectedObject:
    label: str
    class_index: int
    score: float
    x: float
    """The box in pixels of the input image: left edge."""
    y: float
    width: float
    height: float
    reading_order: int
    """Document layout models: the region's place in reading order; -1 = none."""
    mask: Image | None
    """The instance mask (GRAY8, 255 inside, input image size), models that predict one."""

    @property
    def box(self) -> tuple[float, float, float, float]:
        """``(left, top, right, bottom)``."""
        return self.x, self.y, self.x + self.width, self.y + self.height


@dataclass(frozen=True)
class Detections:
    objects: tuple[DetectedObject, ...]
    """Best first."""
    total_ms: float

    def __len__(self) -> int:
        return len(self.objects)

    def __getitem__(self, index: int) -> DetectedObject:
        return self.objects[index]


@dataclass(frozen=True)
class DepthMap:
    """``width * height`` float values, row-major: relative depth / disparity (larger = nearer) or metric depth in meters."""

    width: int
    height: int
    values: memoryview
    min: float
    max: float
    total_ms: float

    def to_numpy(self) -> Any:
        """``(height, width)`` float32 array (a view of ``values``; needs numpy)."""
        import numpy

        return numpy.frombuffer(self.values, dtype=numpy.float32).reshape(self.height, self.width)

    def to_image(self) -> Image:
        """The map scaled to a GRAY8 image (min = black, max = white)."""
        span = (self.max - self.min) or 1.0
        data = bytes(max(0, min(255, int((v - self.min) * 255.0 / span + 0.5))) for v in self.values)
        return Image(self.width, self.height, data, PixelFormat.GRAY8)


@dataclass(frozen=True)
class SegmentMask:
    score: float
    """The model's predicted IoU of the mask, 0..1."""
    area: int
    mask: Image
    """GRAY8 at the input image's size: 255 inside the object, 0 outside."""


@dataclass(frozen=True)
class Segmentation:
    masks: tuple[SegmentMask, ...]
    """Best (highest score) first."""
    object_score: float
    """The model's logit that the prompt hits an object at all (above 0: likely)."""
    total_ms: float

    @property
    def mask(self) -> Image | None:
        return self.masks[0].mask if self.masks else None


@dataclass(frozen=True)
class SemanticSegmentation:
    width: int
    height: int
    classes: memoryview
    """``width * height`` class indices (int32), row-major."""
    class_names: tuple[str | None, ...]
    class_count: int
    logits: memoryview | None
    """With ``logits=True``: ``class_count * logits_height * logits_width`` class scores at the model's output size, class-major."""
    logits_width: int
    logits_height: int
    alpha: memoryview | None
    """Matting models (BiRefNet, RMBG): the foreground probability of every pixel, ``width * height``."""
    total_ms: float

    def to_numpy(self) -> Any:
        """The class map as a ``(height, width)`` int32 array (a view; needs numpy)."""
        import numpy

        return numpy.frombuffer(self.classes, dtype=numpy.int32).reshape(self.height, self.width)

    def logits_numpy(self) -> Any:
        import numpy

        if self.logits is None:
            return None
        return numpy.frombuffer(self.logits, dtype=numpy.float32).reshape(self.class_count, self.logits_height, self.logits_width)

    def alpha_numpy(self) -> Any:
        import numpy

        if self.alpha is None:
            return None
        return numpy.frombuffer(self.alpha, dtype=numpy.float32).reshape(self.height, self.width)


@dataclass(frozen=True)
class TextRegion:
    text: str
    box: tuple[float, float, float, float] | None
    """``(x, y, width, height)`` in pixels of the input image, when the model locates its text."""
    confidence: float | None


@dataclass(frozen=True)
class TextRecognition:
    text: str
    """All text, in reading order."""
    regions: tuple[TextRegion, ...]
    total_ms: float

    def __str__(self) -> str:
        return self.text


@dataclass(frozen=True)
class Upscaled:
    image: Image
    scale: int
    total_ms: float


def _vision_options(
    cancellation: Cancellation | None, output: Output | None = None, flags: int = 0, **fields: Any
) -> n.VisionOptions:
    options = n.VisionOptions()
    options.struct_size = sizeof(n.VisionOptions)
    options.flags = flags
    options.cancellation = _e._cancellation_handle(cancellation)
    for name, value in fields.items():
        setattr(options, name, value)
    if output is not None:
        options.output = output.pointer()
    return options


def _embeddings(pointer: c_void_p, output: Output) -> Embeddings:
    r = _e._result(pointer, n.EmbeddingResult)
    data = output.view(ctypes.cast(r.embeddings, c_void_p).value, r.count * r.dimensions * 4, "f")
    counts = tuple(r.token_counts[i] for i in range(r.count)) if r.token_counts else (0,) * r.count
    return Embeddings(data, r.dimensions, counts, r.total_tokens, r.total_ms)  # type: ignore[arg-type]


def _labels(base: int | None, stride: int, count: int) -> tuple[LabelScore, ...]:
    labels = []
    for i in range(count):
        s = n.at(base, stride, i, n.LabelScore)
        labels.append(LabelScore(n.text(s.label) or "", s.score, s.logit, s.index))
    return tuple(labels)


def _prompt(points: Iterable[Sequence[float]], box: Sequence[float] | None) -> tuple[n.SegmentPrompt, Any]:
    items = list(points)
    array = (n.SegmentPoint * len(items))()
    for i, point in enumerate(items):
        if len(point) not in (2, 3):
            raise ValueError("points are (x, y) or (x, y, positive)")
        array[i].x = point[0]
        array[i].y = point[1]
        array[i].positive = 1 if len(point) == 2 or point[2] else 0
    prompt = n.SegmentPrompt()
    prompt.struct_size = sizeof(n.SegmentPrompt)
    if items:
        prompt.points = array
        prompt.point_count = len(items)
    if box is not None:
        if len(box) != 4:
            raise ValueError("box is (left, top, right, bottom)")
        prompt.flags = _SEGMENT_BOX
        prompt.box_x1, prompt.box_y1, prompt.box_x2, prompt.box_y2 = (float(v) for v in box)
    if not items and box is None:
        raise ValueError("a segmentation prompt needs points or a box")
    return prompt, array


def _segmentation(pointer: c_void_p, output: Output) -> Segmentation:
    r = _e._result(pointer, n.SegmentationResult)
    masks = []
    for i in range(r.mask_count):
        m = n.at(r.masks, r.mask_size, i, n.SegmentMask)
        image = output.image(m.mask)
        if image is not None:
            masks.append(SegmentMask(m.score, m.area, image))
    return Segmentation(tuple(masks), r.object_score, r.total_ms)


class EncodedImage:
    """An image encoded once by a promptable segmentation model (:meth:`Model.encode_image`), segmented by any number of prompts (clicks)
    cheaply. Holds host memory (a few MB for SAM 2), not the model: unloading the model invalidates it. Release it with :meth:`close`,
    ``with``, or let the finalizer do it."""

    def __init__(self, model: Any, handle: c_void_p) -> None:
        self._model = model  # keeps the model (and its engine) alive
        self._handle = handle
        self._engine = model.engine
        # The engine releases what is left when it is destroyed: after Engine.close() the handle is not destroyed again.
        self._finalizer = weakref.finalize(self, _destroy_encoded, handle.value, self._engine)

    def _live(self) -> c_void_p:
        if not self._finalizer.alive or self._engine.closed:
            raise ValueError("the encoded image is closed")
        return self._handle

    @property
    def size(self) -> tuple[int, int]:
        """``(width, height)`` of the encoded image (the prompt's coordinate space)."""
        width, height = c_int32(), c_int32()
        _e._call(n.lib().sharplight_segmentation_image_size, self._live(), byref(width), byref(height))
        return width.value, height.value

    def segment(
        self,
        points: Iterable[Sequence[float]] = (),
        box: Sequence[float] | None = None,
        *,
        single_mask: bool = False,
        cancellation: Cancellation | None = None,
    ) -> Segmentation:
        """Segments the object the prompt points at: ``points`` as ``(x, y)`` (on the object) or ``(x, y, positive)``, ``box`` as
        ``(left, top, right, bottom)``, in pixels of the image."""
        prompt, keep = _prompt(points, box)
        output = Output()
        options = _vision_options(cancellation, output, _SINGLE_MASK if single_mask else 0)
        pointer = c_void_p()
        _e._call(n.lib().sharplight_segmentation_image_segment, self._live(), byref(prompt), byref(options), byref(pointer))
        del keep
        try:
            return _segmentation(pointer, output)
        finally:
            _e._free(pointer)

    def close(self) -> None:
        self._finalizer()

    def __enter__(self) -> EncodedImage:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _destroy_encoded(handle: int | None, engine: Any) -> None:
    if not engine.closed:
        n.lib().sharplight_segmentation_image_destroy(handle, None)


class _VisionTasks:
    """The vision methods of :class:`~sharplight.Model`."""

    def _live(self) -> c_void_p:  # implemented by Model
        raise NotImplementedError

    def classify_image(
        self,
        image: ImageInput,
        candidates: Iterable[str] | None = None,
        *,
        top_k: int = 0,
        cancellation: Cancellation | None = None,
    ) -> ImageClassification:
        """Classifies an image: over the model's labels on an image classification model (task ``"image-classification"``), or zero-shot
        over ``candidates`` ("a photo of a cat", ...) on an image embedding model with a text side (task ``"image-embedding"``: CLIP,
        SigLIP). ``top_k``: the best k labels (0 = 5, -1 = all)."""
        struct, keep = image_struct(image)
        items = list(candidates) if candidates is not None else []
        strings = n.string_array(items) if items else None
        options = _vision_options(cancellation, top_k=top_k)
        pointer = c_void_p()
        _e._call(n.lib().sharplight_model_classify_image, self._live(), byref(struct), strings, len(items), byref(options), byref(pointer))
        del keep
        try:
            r = _e._result(pointer, n.ImageClassificationResult)
            return ImageClassification(_labels(r.labels, r.label_size, r.label_count), r.total_ms)
        finally:
            _e._free(pointer)

    def embed_images(
        self, images: ImageInput | Sequence[ImageInput], *, normalize: bool = True, cancellation: Cancellation | None = None
    ) -> Embeddings:
        """Embeds images on an image embedding model (task ``"image-embedding"``: CLIP, SigLIP, DINOv2, ...); one image or a list / tuple
        of them. Unit length unless ``normalize=False``."""
        items = list(images) if isinstance(images, (list, tuple)) else [images]
        structs = [image_struct(i) for i in items]
        pointers = (ctypes.POINTER(n.Image) * len(items))(*(ctypes.pointer(s) for s, _ in structs))
        output = Output()
        options = _vision_options(cancellation, output, 0 if normalize else _NO_NORMALIZE)
        pointer = c_void_p()
        _e._call(n.lib().sharplight_model_embed_images, self._live(), pointers, len(items), byref(options), byref(pointer))
        del structs
        try:
            return _embeddings(pointer, output)
        finally:
            _e._free(pointer)

    def embed_image_texts(
        self, texts: str | Iterable[str], *, normalize: bool = True, cancellation: Cancellation | None = None
    ) -> Embeddings:
        """Embeds texts with the text side of an image embedding model (CLIP, SigLIP) in the space of its image embeddings (text-to-image
        search: compare by dot product)."""
        items = [texts] if isinstance(texts, str) else list(texts)
        output = Output()
        options = _vision_options(cancellation, output, 0 if normalize else _NO_NORMALIZE)
        pointer = c_void_p()
        strings = n.string_array(items)
        _e._call(n.lib().sharplight_model_embed_image_texts, self._live(), strings, len(items), byref(options), byref(pointer))
        try:
            return _embeddings(pointer, output)
        finally:
            _e._free(pointer)

    def detect_objects(
        self,
        image: ImageInput,
        *,
        score_threshold: float | None = None,
        max_detections: int = 0,
        nms_iou: float = 0.0,
        masks: bool = True,
        class_agnostic_nms: bool = False,
        cancellation: Cancellation | None = None,
    ) -> Detections:
        """Finds the objects in an image on an object detection model (task ``"object-detection"``: DETR, RT-DETR, YOLOS, layout
        detectors). Defaults: scores of 0.5 and up, at most 100 objects (``max_detections`` -1 = no limit), masks when the model predicts
        them."""
        struct, keep = image_struct(image)
        flags = (_SCORE_THRESHOLD if score_threshold is not None else 0) | (0 if masks else _NO_MASKS)
        flags |= _CLASS_AGNOSTIC_NMS if class_agnostic_nms else 0
        output = Output()
        options = _vision_options(
            cancellation, output, flags, score_threshold=score_threshold or 0.0, max_detections=max_detections, nms_iou=nms_iou
        )
        pointer = c_void_p()
        _e._call(n.lib().sharplight_model_detect_objects, self._live(), byref(struct), byref(options), byref(pointer))
        del keep
        try:
            r = _e._result(pointer, n.DetectionResult)
            objects = []
            for i in range(r.object_count):
                o = n.at(r.objects, r.object_size, i, n.DetectedObject)
                objects.append(
                    DetectedObject(
                        n.text(o.label) or "", o.class_index, o.score, o.x, o.y, o.width, o.height, o.reading_order, output.image(o.mask)
                    )
                )
            return Detections(tuple(objects), r.total_ms)
        finally:
            _e._free(pointer)

    def estimate_depth(self, image: ImageInput, *, model_size: bool = False, cancellation: Cancellation | None = None) -> DepthMap:
        """Estimates the depth of every pixel on a depth estimation model (task ``"depth-estimation"``: Depth Anything, DPT); the map has
        the image's size, or the model's output size with ``model_size=True``."""
        struct, keep = image_struct(image)
        output = Output()
        options = _vision_options(cancellation, output, _MODEL_SIZE if model_size else 0)
        pointer = c_void_p()
        _e._call(n.lib().sharplight_model_estimate_depth, self._live(), byref(struct), byref(options), byref(pointer))
        del keep
        try:
            r = _e._result(pointer, n.DepthResult)
            values = output.view(r.values, r.width * r.height * 4, "f")
            return DepthMap(r.width, r.height, values, r.min, r.max, r.total_ms)
        finally:
            _e._free(pointer)

    def segment_image(
        self,
        image: ImageInput,
        points: Iterable[Sequence[float]] = (),
        box: Sequence[float] | None = None,
        *,
        single_mask: bool = False,
        cancellation: Cancellation | None = None,
    ) -> Segmentation:
        """Segments the object a prompt points at on a promptable segmentation model (task ``"image-segmentation"``: SAM 2): ``points`` as
        ``(x, y)`` or ``(x, y, positive)``, ``box`` as ``(left, top, right, bottom)`` in pixels. Several candidate masks unless
        ``single_mask``. To prompt one image several times, :meth:`encode_image` it once."""
        struct, keep = image_struct(image)
        prompt, keep_points = _prompt(points, box)
        output = Output()
        options = _vision_options(cancellation, output, _SINGLE_MASK if single_mask else 0)
        pointer = c_void_p()
        _e._call(n.lib().sharplight_model_segment_image, self._live(), byref(struct), byref(prompt), byref(options), byref(pointer))
        del keep, keep_points
        try:
            return _segmentation(pointer, output)
        finally:
            _e._free(pointer)

    def encode_image(self, image: ImageInput, *, cancellation: Cancellation | None = None) -> EncodedImage:
        """Runs the expensive image stage of a promptable segmentation model once; :meth:`EncodedImage.segment` then answers prompts
        cheaply."""
        struct, keep = image_struct(image)
        options = _vision_options(cancellation)
        handle = c_void_p()
        _e._call(n.lib().sharplight_model_encode_image, self._live(), byref(struct), byref(options), byref(handle))
        del keep
        return EncodedImage(self, handle)

    def segment_semantic(
        self, image: ImageInput, *, model_size: bool = False, logits: bool = False, cancellation: Cancellation | None = None
    ) -> SemanticSegmentation:
        """Labels every pixel with a class on a semantic segmentation model (task ``"image-segmentation-semantic"``: SegFormer,
        Mask2Former / OneFormer, matting models). ``logits=True`` also returns the class scores."""
        struct, keep = image_struct(image)
        output = Output()
        options = _vision_options(cancellation, output, (_MODEL_SIZE if model_size else 0) | (_LOGITS if logits else 0))
        pointer = c_void_p()
        _e._call(n.lib().sharplight_model_segment_semantic, self._live(), byref(struct), byref(options), byref(pointer))
        del keep
        try:
            r = _e._result(pointer, n.SemanticResult)
            pixels = r.width * r.height
            names: tuple[str | None, ...] = ()
            if r.class_names:
                names = tuple(n.text(r.class_names[i]) for i in range(r.class_count))
            logit_view = None
            if r.logits:
                logit_view = output.view(r.logits, r.class_count * r.logits_width * r.logits_height * 4, "f")
            alpha = output.view(r.alpha, pixels * 4, "f") if r.alpha else None
            return SemanticSegmentation(
                r.width,
                r.height,
                output.view(r.classes, pixels * 4, "i"),
                names,
                r.class_count,
                logit_view,
                r.logits_width,
                r.logits_height,
                alpha,
                r.total_ms,
            )
        finally:
            _e._free(pointer)

    def recognize_text(
        self,
        image: ImageInput,
        *,
        mode: str | None = None,
        input: str | None = None,
        max_tokens: int = 0,
        cancellation: Cancellation | None = None,
    ) -> TextRecognition:
        """Reads the text in an image on an OCR model (task ``"ocr"``: PaddleOCR, TrOCR, Florence-2, GOT-OCR, ...). ``mode`` is one of the
        model's modes (``"ocr"``, ``"table"``, ...), ``input`` the mode's text input (a question, a region)."""
        struct, keep = image_struct(image)
        options = _vision_options(cancellation, mode=n.encode(mode), input=n.encode(input), max_tokens=max_tokens)
        pointer = c_void_p()
        _e._call(n.lib().sharplight_model_recognize_text, self._live(), byref(struct), byref(options), byref(pointer))
        del keep
        try:
            r = _e._result(pointer, n.TextRecognitionResult)
            regions = []
            for i in range(r.region_count):
                t = n.at(r.regions, r.region_size, i, n.TextRegion)
                box = (t.x, t.y, t.width, t.height) if t.flags & _REGION_BOX else None
                confidence = t.confidence if t.flags & _REGION_CONFIDENCE else None
                regions.append(TextRegion(n.text(t.text) or "", box, confidence))
            return TextRecognition(n.text(r.text) or "", tuple(regions), r.total_ms)
        finally:
            _e._free(pointer)

    def upscale_image(
        self, image: ImageInput, *, tile_size: int = 0, tile_padding: int = 0, cancellation: Cancellation | None = None
    ) -> Upscaled:
        """Upscales an image on an upscaling model (task ``"image-upscaling"``: Real-ESRGAN, SwinIR, Swin2SR). ``tile_size`` bounds memory
        (input pixels per tile edge; 0 = 192), ``tile_padding`` is the overlap (0 = 16, -1 = none)."""
        struct, keep = image_struct(image)
        output = Output()
        options = _vision_options(cancellation, output, tile_size=tile_size, tile_padding=tile_padding)
        pointer = c_void_p()
        _e._call(n.lib().sharplight_model_upscale_image, self._live(), byref(struct), byref(options), byref(pointer))
        del keep
        try:
            r = _e._result(pointer, n.UpscaleResult)
            upscaled = output.image(r.image)
            if upscaled is None:
                raise RuntimeError("the upscaling result has no image")
            return Upscaled(upscaled, r.scale, r.total_ms)
        finally:
            _e._free(pointer)
