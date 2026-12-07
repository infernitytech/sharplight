"""Sharplight for Python: bindings to the Sharplight inference engine's C API (the NativeAOT library ``Sharplight.Native``).

    import sharplight

    with sharplight.Engine() as engine:
        model = engine.load_model("SmolLM2-135M-Instruct-Q8_0.gguf", device="cpu")
        print(model.chat("What is the capital of France?").text)
        for piece in model.stream("Tell me a story"):
            print(piece, end="", flush=True)

No .NET runtime is needed: the platform wheels bundle the native library. See README.md and docs/python.md.
"""

from __future__ import annotations

from . import _native
from ._engine import Cancellation, ChatStream, Engine, Model
from ._audio_tasks import (
    AudioClassification,
    AudioCodes,
    AudioProgress,
    AudioResult,
    Separation,
    Stem,
    VoiceActivity,
    VoiceSegment,
)
from ._generation import (
    ColorCorrection,
    GeneratedImages,
    GenerationPhase,
    GenerationProgress,
    ImageControl,
    ImageGenerationInfo,
    Mesh,
    MeshGenerationInfo,
    MeshView,
    Side,
    Video,
    VideoEnhancementInfo,
    VideoGenerationInfo,
)
from ._images import (
    Image,
    PixelFormat,
)
from ._errors import (
    AbiMismatchError,
    CancelledError,
    DeviceLostError,
    FileError,
    InternalError,
    InvalidArgumentError,
    InvalidStateError,
    ModelUnsupportedError,
    OutOfMemoryError,
    SharplightError,
)
from ._types import (
    Audio,
    ChatResult,
    Classifications,
    Device,
    DeviceKind,
    Embeddings,
    FinishReason,
    Fit,
    FitVerdict,
    LabelScore,
    LoadStatistics,
    LogLevel,
    ModelInfo,
    ModelState,
    Phase,
    PrecompileResult,
    Progress,
    Reranking,
    RestartRequired,
    Speech,
    TaskInfo,
    TextClassification,
    ToolCall,
    Transcription,
    TranscriptionSegment,
)
from ._vision import (
    DepthMap,
    DetectedObject,
    Detections,
    EncodedImage,
    ImageClassification,
    SegmentMask,
    Segmentation,
    SemanticSegmentation,
    TextRecognition,
    TextRegion,
    Upscaled,
)
from .audio import read_wav, write_wav

__version__ = "0.0.0.dev0"  # replaced by tools/build_wheel.py with the engine's version

ABI_VERSION = _native.ABI_VERSION


def load_library(path: str | None = None) -> None:
    """Loads the native library from ``path`` (the file or its folder) instead of the bundled one / ``SHARPLIGHT_LIBRARY``. Optional:
    the first call that needs the library loads it. Must come before that."""
    _native.load_library(path)


def library_version() -> str:
    """The engine library's version with its commit, e.g. ``0.6.12-alpha+a1b2c3d4e5``."""
    return _native.text(_native.lib().sharplight_version()) or ""


def abi_version() -> int:
    """The C API ABI of the loaded library (checked against :data:`ABI_VERSION` when it is loaded)."""
    return int(_native.lib().sharplight_abi_version())


__all__ = [
    "ABI_VERSION",
    "AbiMismatchError",
    "Audio",
    "AudioClassification",
    "AudioCodes",
    "AudioProgress",
    "AudioResult",
    "Cancellation",
    "CancelledError",
    "ChatResult",
    "ChatStream",
    "Classifications",
    "ColorCorrection",
    "DepthMap",
    "DetectedObject",
    "Detections",
    "Device",
    "DeviceKind",
    "DeviceLostError",
    "Embeddings",
    "EncodedImage",
    "Engine",
    "FileError",
    "FinishReason",
    "Fit",
    "FitVerdict",
    "GeneratedImages",
    "GenerationPhase",
    "GenerationProgress",
    "Image",
    "ImageClassification",
    "ImageControl",
    "ImageGenerationInfo",
    "InternalError",
    "InvalidArgumentError",
    "InvalidStateError",
    "LabelScore",
    "LoadStatistics",
    "LogLevel",
    "Mesh",
    "MeshGenerationInfo",
    "MeshView",
    "Model",
    "ModelInfo",
    "ModelState",
    "ModelUnsupportedError",
    "OutOfMemoryError",
    "Phase",
    "PixelFormat",
    "PrecompileResult",
    "Progress",
    "Reranking",
    "RestartRequired",
    "SegmentMask",
    "Segmentation",
    "SemanticSegmentation",
    "Separation",
    "SharplightError",
    "Side",
    "Speech",
    "Stem",
    "TaskInfo",
    "TextClassification",
    "TextRecognition",
    "TextRegion",
    "ToolCall",
    "Transcription",
    "TranscriptionSegment",
    "Upscaled",
    "Video",
    "VideoEnhancementInfo",
    "VideoGenerationInfo",
    "VoiceActivity",
    "VoiceSegment",
    "abi_version",
    "library_version",
    "load_library",
    "read_wav",
    "write_wav",
]
