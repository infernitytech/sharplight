"""Vision tasks (#2046) on the small models of ~/models/vision/slm (see task_models.py); each test skips without its model."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

import sharplight
from task_models import VISION, task_model


def _picture() -> sharplight.Image:
    """320x240: a red 120x120 square on a blue-green gradient."""
    width, height = 320, 240
    rows = []
    for y in range(height):
        row = bytearray()
        for x in range(width):
            row += bytes((200, 40, 40 + x // 2)) if 100 <= x < 220 and 60 <= y < 180 else bytes((0, y // 2, x // 2))
        rows.append(bytes(row))
    return sharplight.Image(width, height, b"".join(rows))


PICTURE = _picture()


def _load(engine: sharplight.Engine, device: str, name: str, file: str, task: str) -> Iterator[sharplight.Model]:
    with engine.load_model(task_model(name, VISION / file), task=task, device=device) as model:
        yield model


@pytest.fixture(scope="module")
def classifier(engine: sharplight.Engine, device: str) -> Iterator[sharplight.Model]:
    yield from _load(engine, device, "IMAGE_CLASSIFY_MODEL", "resnet-18.slm", "image-classification")


@pytest.fixture(scope="module")
def image_embedder(engine: sharplight.Engine, device: str) -> Iterator[sharplight.Model]:
    yield from _load(engine, device, "IMAGE_EMBED_MODEL", "siglip-base-patch16-224.slm", "image-embedding")


def test_classify_image(classifier: sharplight.Model) -> None:
    result = classifier.classify_image(PICTURE, top_k=3)
    assert len(result.labels) == 3 and result.label
    assert result.labels[0].score >= result.labels[1].score >= result.labels[2].score
    assert len(classifier.classify_image(PICTURE, top_k=-1).labels) > 100


def test_classify_numpy_and_pil(classifier: sharplight.Model) -> None:
    numpy = pytest.importorskip("numpy")
    expected = classifier.classify_image(PICTURE, top_k=1).labels[0]
    array = PICTURE.to_numpy()
    assert classifier.classify_image(array, top_k=1).labels[0].index == expected.index
    rgba = numpy.concatenate([array, numpy.full(array.shape[:2] + (1,), 255, numpy.uint8)], axis=2)
    assert classifier.classify_image(rgba, top_k=1).labels[0].index == expected.index
    pytest.importorskip("PIL")
    assert classifier.classify_image(PICTURE.to_pil(), top_k=1).labels[0].index == expected.index


def test_image_embeddings_and_zero_shot(image_embedder: sharplight.Model) -> None:
    images = image_embedder.embed_images([PICTURE, PICTURE.convert(sharplight.PixelFormat.BGRA8)])
    texts = image_embedder.embed_image_texts(["a red square", "a photo of a dog"])
    assert len(images) == 2 and images.dimensions == texts.dimensions > 0
    norm = sum(v * v for v in images[0]) ** 0.5
    assert abs(norm - 1) < 1e-3
    assert max(abs(a - b) for a, b in zip(images[0], images[1])) < 1e-3  # BGRA is the same picture
    raw = image_embedder.embed_images(PICTURE, normalize=False)
    assert len(raw) == 1 and abs(sum(v * v for v in raw[0]) ** 0.5 - 1) > 1e-3
    result = image_embedder.classify_image(PICTURE, ["a photo of a dog", "a red square"])
    assert result.label == "a red square" and result.labels[0].index == 1


def test_detect_objects(engine: sharplight.Engine, device: str) -> None:
    for model in _load(engine, device, "DETECT_MODEL", "rtdetr-r18vd.slm", "object-detection"):
        result = model.detect_objects(PICTURE, score_threshold=0.1, max_detections=5)
        assert 0 < len(result) <= 5
        best = result[0]
        assert best.label and 0.1 <= best.score <= 1 and best.width > 0 and best.box[2] <= 320.5
        assert all(o.score >= 0.1 for o in result.objects)


def test_estimate_depth(engine: sharplight.Engine, device: str) -> None:
    for model in _load(engine, device, "DEPTH_MODEL", "depth-anything-v2-small.slm", "depth-estimation"):
        depth = model.estimate_depth(PICTURE)
        assert (depth.width, depth.height) == (320, 240) and len(depth.values) == 320 * 240
        assert depth.min < depth.max and depth.min <= depth.values[0] <= depth.max
        assert depth.to_image().size == (320, 240)
        small = model.estimate_depth(PICTURE, model_size=True)
        assert len(small.values) == small.width * small.height


def test_segment_image(engine: sharplight.Engine, device: str) -> None:
    for model in _load(engine, device, "SEGMENT_MODEL", "sam2.1-hiera-tiny.slm", "image-segmentation"):
        result = model.segment_image(PICTURE, [(160, 120)])
        assert len(result.masks) > 1 and result.masks[0].score >= result.masks[-1].score
        best = result.masks[0]
        assert best.mask.size == (320, 240) and best.mask.format == sharplight.PixelFormat.GRAY8
        assert abs(best.area - 120 * 120) < 120 * 120 * 0.1  # the red square
        assert sum(1 for v in best.mask.tobytes() if v) == best.area
        with model.encode_image(PICTURE) as encoded:
            assert encoded.size == (320, 240)
            one = encoded.segment([(160, 120)], single_mask=True)
            assert len(one.masks) == 1 and abs(one.masks[0].area - 120 * 120) < 120 * 120 * 0.1
            boxed = encoded.segment(box=(100, 60, 220, 180), single_mask=True)
            assert abs(boxed.masks[0].area - 120 * 120) < 120 * 120 * 0.1
        with pytest.raises(ValueError):
            encoded.segment([(1, 1)])
        with pytest.raises(ValueError):
            model.segment_image(PICTURE)


def test_segment_semantic(engine: sharplight.Engine, device: str) -> None:
    for model in _load(engine, device, "SEMANTIC_MODEL", "segformer-b0-ade-512.slm", "image-segmentation-semantic"):
        result = model.segment_semantic(PICTURE, logits=True)
        assert (result.width, result.height) == (320, 240) and len(result.classes) == 320 * 240
        assert result.class_count > 1 and len(result.class_names) == result.class_count
        assert all(0 <= c < result.class_count for c in result.classes[:: 97])
        assert result.logits is not None and len(result.logits) == result.class_count * result.logits_width * result.logits_height


def test_recognize_text(engine: sharplight.Engine, device: str) -> None:
    for model in _load(engine, device, "OCR_MODEL", "pp-ocrv5-mobile.slm", "ocr"):
        pil = pytest.importorskip("PIL.Image")
        from PIL import ImageDraw, ImageFont

        canvas = pil.new("RGB", (480, 96), "white")
        try:
            font = ImageFont.load_default(size=48)
        except TypeError:  # Pillow < 10.1
            pytest.skip("Pillow without scalable default font")
        ImageDraw.Draw(canvas).text((16, 16), "HELLO 2046", fill="black", font=font)
        result = model.recognize_text(canvas)
        expect = __import__("os").environ.get("SHARPLIGHT_SMOKE_OCR_EXPECT", "2046")
        assert expect in result.text.replace(" ", "")
        assert result.regions and result.regions[0].box is not None


def test_upscale_image(engine: sharplight.Engine, device: str) -> None:
    for model in _load(engine, device, "UPSCALE_MODEL", "real-esrgan-x4plus.slm", "image-upscaling"):
        small = sharplight.Image(48, 32, PICTURE.tobytes()[: 48 * 32 * 3])
        result = model.upscale_image(small)
        assert result.scale > 1 and result.image.size == (48 * result.scale, 32 * result.scale)
        assert len(result.image.tobytes()) == 48 * 32 * 3 * result.scale**2


def test_wrong_task(classifier: sharplight.Model) -> None:
    with pytest.raises(sharplight.ModelUnsupportedError):
        classifier.estimate_depth(PICTURE)


def test_encoded_image_outlives_its_engine(library: None, tmp_path: Path, device: str) -> None:
    path = task_model("SEGMENT_MODEL", VISION / "sam2.1-hiera-tiny.slm")
    engine = sharplight.Engine(tmp_path)
    model = engine.load_model(path, task="image-segmentation", device=device)
    encoded = model.encode_image(PICTURE)
    engine.close()  # releases the encoding; closing it afterwards must not touch the freed handle
    with pytest.raises(ValueError):
        encoded.segment([(160, 120)])
    encoded.close()
    model.close()
