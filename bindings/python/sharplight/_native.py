"""ctypes declarations of the Sharplight C API (src/Sharplight.Native/include/sharplight.h, ABI 2).

Only this module knows the C layout. Every struct here names its C type in ``_c_name_``: tests/test_layout.py compiles the header and
compares each struct's size and field offsets with these classes, so a header change that is not mirrored here fails the tests.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
import threading
from ctypes import (
    CFUNCTYPE,
    POINTER,
    Structure,
    c_char_p,
    c_double,
    c_float,
    c_int32,
    c_int64,
    c_size_t,
    c_uint32,
    c_uint64,
    c_void_p,
)
from pathlib import Path

ABI_VERSION = 2

c_status = c_int32
c_char_pp = POINTER(c_char_p)


class _Struct(Structure):
    """A C API struct. ``_c_name_`` is its C name (layout test)."""

    _c_name_ = ""


# ---- Callbacks --------------------------------------------------------------------------------------------------------------------

LOG_CALLBACK = CFUNCTYPE(None, c_void_p, c_int32, c_char_p, c_char_p)


class Progress(_Struct):
    _c_name_ = "sharplight_progress"
    _fields_ = [
        ("struct_size", c_uint32),
        ("phase", c_int32),
        ("completed", c_uint64),
        ("total", c_uint64),
        ("cached", c_uint64),
        ("device", c_char_p),
    ]


PROGRESS_CALLBACK = CFUNCTYPE(None, c_void_p, POINTER(Progress))
TEXT_CALLBACK = CFUNCTYPE(None, c_void_p, c_char_p)


class AudioChunk(_Struct):
    _c_name_ = "sharplight_audio_chunk"
    _fields_ = [
        ("struct_size", c_uint32),
        ("channels", c_uint32),
        ("frames", c_size_t),
        ("start_ms", c_double),
        ("samples", POINTER(c_float)),
        ("sample_rate", c_uint32),
        ("reserved", c_uint32),
    ]


AUDIO_CALLBACK = CFUNCTYPE(None, c_void_p, POINTER(AudioChunk))

# ---- Engine and devices -------------------------------------------------------------------------------------------------------------


class EngineOptions(_Struct):
    _c_name_ = "sharplight_engine_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("abi_version", c_uint32),
        ("storage_root", c_char_p),
        ("providers", c_char_pp),
        ("provider_count", c_size_t),
        ("log_callback", LOG_CALLBACK),
        ("log_user_data", c_void_p),
        ("vulkan_library", c_char_p),
        ("vulkan_devices", POINTER(c_uint32)),
        ("vulkan_device_count", c_size_t),
        ("device_memory_limit", c_uint64),
        ("max_allocation", c_uint64),
        ("feature_toggles", c_char_pp),
        ("feature_toggle_count", c_size_t),
        ("log_level", c_int32),
        ("reserved", c_uint32),
    ]


class Device(_Struct):
    _c_name_ = "sharplight_device"
    _fields_ = [
        ("struct_size", c_uint32),
        ("kind", c_int32),
        ("id", c_char_p),
        ("provider", c_char_p),
        ("name", c_char_p),
        ("vendor", c_char_p),
        ("driver", c_char_p),
        ("uuid", c_char_p),
        ("total_memory", c_uint64),
        ("free_memory", c_uint64),
        ("free_memory_is_exact", c_int32),
        ("feature_count", c_uint32),
        ("features", c_char_pp),
        ("capability_names", c_char_pp),
        ("capability_values", c_char_pp),
        ("capability_count", c_uint32),
        ("reserved", c_uint32),
    ]


class DeviceList(_Struct):
    _c_name_ = "sharplight_device_list"
    _fields_ = [
        ("struct_size", c_uint32),
        ("device_size", c_uint32),
        ("count", c_size_t),
        ("devices", c_void_p),
    ]


class RestartRequired(_Struct):
    _c_name_ = "sharplight_restart_required"
    _fields_ = [
        ("struct_size", c_uint32),
        ("restart_required", c_int32),
        ("device_id", c_char_p),
        ("reason", c_char_p),
        ("device_count", c_uint32),
        ("reserved", c_uint32),
    ]


# ---- Models -------------------------------------------------------------------------------------------------------------------------


class ModelOptions(_Struct):
    _c_name_ = "sharplight_model_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("path", c_char_p),
        ("task", c_char_p),
        ("device", c_char_p),
        ("kv_type", c_char_p),
        ("projector", c_char_p),
        ("kv_tokens", c_int64),
        ("context_length", c_int32),
        ("slots", c_int32),
        ("batch_tokens", c_int32),
        ("image_tokens", c_int32),
        ("default_image_tokens", c_int32),
        ("reserved", c_uint32),
    ]


class Fit(_Struct):
    _c_name_ = "sharplight_fit"
    _fields_ = [
        ("struct_size", c_uint32),
        ("verdict", c_int32),
        ("required_bytes", c_uint64),
        ("available_bytes", c_uint64),
        ("free_bytes", c_uint64),
        ("total_bytes", c_uint64),
        ("reserve_bytes", c_uint64),
        ("weight_bytes", c_uint64),
        ("kv_bytes", c_uint64),
        ("activation_bytes", c_uint64),
        ("cpu_share", c_double),
        ("device_id", c_char_p),
        ("device_name", c_char_p),
        ("loads_as_configured", c_int32),
        ("reserved", c_uint32),
    ]


class LoadOptions(_Struct):
    _c_name_ = "sharplight_load_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("progress", PROGRESS_CALLBACK),
        ("progress_user_data", c_void_p),
        ("cancellation", c_void_p),
    ]


class PrecompileOptions(_Struct):
    _c_name_ = "sharplight_precompile_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("progress", PROGRESS_CALLBACK),
        ("progress_user_data", c_void_p),
        ("cancellation", c_void_p),
    ]


class PrecompileResult(_Struct):
    _c_name_ = "sharplight_precompile_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("device_count", c_uint32),
        ("kernels", c_uint64),
        ("kernels_compiled", c_uint64),
        ("device_programs", c_uint64),
        ("device_programs_reused", c_int64),
        ("device_code_bytes", c_uint64),
        ("duration_ms", c_uint64),
        ("kernels_ms", c_uint64),
        ("device_stage_ms", c_uint64),
        ("device_id", c_char_p),
    ]


class ModelInfo(_Struct):
    _c_name_ = "sharplight_model_info"
    _fields_ = [
        ("struct_size", c_uint32),
        ("state", c_int32),
        ("resident_bytes", c_uint64),
        ("estimated_bytes", c_uint64),
        ("idle_ms", c_uint64),
        ("path", c_char_p),
        ("device_id", c_char_p),
        ("error", c_char_p),
        ("active_requests", c_int32),
        ("reserved", c_uint32),
    ]


class LoadStatistics(_Struct):
    _c_name_ = "sharplight_load_statistics"
    _fields_ = [
        ("struct_size", c_uint32),
        ("device_count", c_uint32),
        ("reading_ms", c_uint64),
        ("building_ms", c_uint64),
        ("placing_ms", c_uint64),
        ("compiling_ms", c_uint64),
        ("device_compiling_ms", c_uint64),
        ("uploading_ms", c_uint64),
        ("kernels", c_uint64),
        ("kernels_from_cache", c_uint64),
        ("pipelines", c_uint64),
        ("pipelines_from_device_code", c_uint64),
        ("rejected_device_code", c_uint64),
        ("pipeline_ms", c_uint64),
        ("model_artifact_entries", c_uint64),
    ]


class TaskInfo(_Struct):
    _c_name_ = "sharplight_task_info"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("task", c_char_p),
        ("model_name", c_char_p),
        ("architecture", c_char_p),
        ("dimensions", c_int32),
        ("sample_rate", c_int32),
        ("channels", c_int32),
        ("max_sequence_length", c_int32),
        ("voice_count", c_size_t),
        ("voices", c_char_pp),
        ("language_count", c_size_t),
        ("languages", c_char_pp),
        ("label_count", c_size_t),
        ("labels", c_char_pp),
        ("prompt_count", c_size_t),
        ("prompt_names", c_char_pp),
        ("prompts", c_char_pp),
        ("guidance_scale_count", c_size_t),
        ("guidance_scales", POINTER(c_float)),
    ]


# ---- Chat ---------------------------------------------------------------------------------------------------------------------------


# Detail levels of ChatPart.image_tokens (SHARPLIGHT_IMAGE_DETAIL_*); 0 is "auto", other values a token count.
IMAGE_DETAIL_LOW = 0xFFFFFFFE
IMAGE_DETAIL_HIGH = 0xFFFFFFFF


class ChatPart(_Struct):
    _c_name_ = "sharplight_chat_part"
    _fields_ = [
        ("type", c_uint32),
        ("channels", c_uint32),
        ("text", c_char_p),
        ("data", c_void_p),
        ("data_size", c_size_t),
        ("format", c_char_p),
        ("samples", POINTER(c_float)),
        ("frames", c_size_t),
        ("sample_rate", c_uint32),
        ("image_tokens", c_uint32),
    ]


class ToolCall(_Struct):
    _c_name_ = "sharplight_tool_call"
    _fields_ = [
        ("id", c_char_p),
        ("name", c_char_p),
        ("arguments", c_char_p),
    ]


class ChatMessage(_Struct):
    _c_name_ = "sharplight_chat_message"
    _fields_ = [
        ("role", c_char_p),
        ("content", c_char_p),
        ("parts", POINTER(ChatPart)),
        ("part_count", c_size_t),
        ("tool_calls", POINTER(ToolCall)),
        ("tool_call_count", c_size_t),
        ("tool_call_id", c_char_p),
        ("name", c_char_p),
        ("reasoning", c_char_p),
    ]


class Tool(_Struct):
    _c_name_ = "sharplight_tool"
    _fields_ = [
        ("name", c_char_p),
        ("description", c_char_p),
        ("parameters", c_char_p),
        ("flags", c_uint32),
        ("reserved", c_uint32),
    ]


class LogitBias(_Struct):
    _c_name_ = "sharplight_logit_bias"
    _fields_ = [
        ("token", c_int32),
        ("bias", c_float),
    ]


class ChatRequest(_Struct):
    _c_name_ = "sharplight_chat_request"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("messages", POINTER(ChatMessage)),
        ("message_count", c_size_t),
        ("json_schema", c_char_p),
        ("seed", c_uint64),
        ("cancellation", c_void_p),
        ("on_text", TEXT_CALLBACK),
        ("user_data", c_void_p),
        ("max_tokens", c_int32),
        ("temperature", c_float),
        ("top_p", c_float),
        ("top_k", c_int32),
        ("min_p", c_float),
        ("repetition_penalty", c_float),
        ("timeout_ms", c_uint32),
        ("message_size", c_uint32),
        ("tools", POINTER(Tool)),
        ("tool_count", c_size_t),
        ("tool_choice", c_uint32),
        ("stop_count", c_uint32),
        ("tool_choice_function", c_char_p),
        ("stop", c_char_pp),
        ("presence_penalty", c_float),
        ("frequency_penalty", c_float),
        ("logit_bias", POINTER(LogitBias)),
        ("logit_bias_count", c_size_t),
        ("on_audio", AUDIO_CALLBACK),
        ("voice", c_char_p),
    ]


class ChatResult(_Struct):
    _c_name_ = "sharplight_chat_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("finish_reason", c_int32),
        ("queue_ms", c_double),
        ("prefill_ms", c_double),
        ("decode_ms", c_double),
        ("total_ms", c_double),
        ("text", c_char_p),
        ("reasoning", c_char_p),
        ("prompt_tokens", c_uint32),
        ("cached_tokens", c_uint32),
        ("generated_tokens", c_uint32),
        ("tool_call_size", c_uint32),
        ("tool_calls", c_void_p),
        ("tool_call_count", c_size_t),
    ]


# ---- Transcription ------------------------------------------------------------------------------------------------------------------


class TranscriptionOptions(_Struct):
    _c_name_ = "sharplight_transcription_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("language", c_char_p),
        ("prompt", c_char_p),
        ("cancellation", c_void_p),
    ]


class TranscriptionSegment(_Struct):
    _c_name_ = "sharplight_transcription_segment"
    _fields_ = [
        ("struct_size", c_uint32),
        ("reserved", c_uint32),
        ("start_ms", c_double),
        ("end_ms", c_double),
        ("text", c_char_p),
        ("language", c_char_p),
        ("speaker", c_char_p),
    ]


class TranscriptionResult(_Struct):
    _c_name_ = "sharplight_transcription_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("segment_size", c_uint32),
        ("segment_count", c_size_t),
        ("duration_ms", c_double),
        ("wait_ms", c_double),
        ("total_ms", c_double),
        ("text", c_char_p),
        ("language", c_char_p),
        ("segments", c_void_p),
    ]


# ---- Embeddings, reranking, text classification ------------------------------------------------------------------------------------


class EmbeddingOptions(_Struct):
    _c_name_ = "sharplight_embedding_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("prompt", c_char_p),
        ("cancellation", c_void_p),
        ("dimensions", c_int32),
        ("reserved", c_uint32),
        ("output", c_void_p),
    ]


class EmbeddingResult(_Struct):
    _c_name_ = "sharplight_embedding_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("dimensions", c_uint32),
        ("count", c_size_t),
        ("total_tokens", c_uint64),
        ("total_ms", c_double),
        ("embeddings", POINTER(c_float)),
        ("token_counts", POINTER(c_int32)),
    ]


class RerankOptions(_Struct):
    _c_name_ = "sharplight_rerank_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("instruction", c_char_p),
        ("cancellation", c_void_p),
    ]


class RerankResult(_Struct):
    _c_name_ = "sharplight_rerank_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("reserved", c_uint32),
        ("count", c_size_t),
        ("total_tokens", c_uint64),
        ("total_ms", c_double),
        ("scores", POINTER(c_float)),
        ("logits", POINTER(c_float)),
        ("token_counts", POINTER(c_int32)),
    ]


class ClassificationOptions(_Struct):
    _c_name_ = "sharplight_classification_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("cancellation", c_void_p),
        ("top_k", c_int32),
        ("reserved", c_uint32),
    ]


class LabelScore(_Struct):
    _c_name_ = "sharplight_label_score"
    _fields_ = [
        ("struct_size", c_uint32),
        ("index", c_int32),
        ("score", c_float),
        ("logit", c_float),
        ("label", c_char_p),
    ]


class TextClassification(_Struct):
    _c_name_ = "sharplight_text_classification"
    _fields_ = [
        ("struct_size", c_uint32),
        ("label_size", c_uint32),
        ("label_count", c_size_t),
        ("labels", c_void_p),
        ("token_count", c_int32),
        ("reserved", c_uint32),
    ]


class ClassificationResult(_Struct):
    _c_name_ = "sharplight_classification_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("text_size", c_uint32),
        ("text_count", c_size_t),
        ("total_ms", c_double),
        ("texts", c_void_p),
    ]


# ---- Images, generation, audio tasks, vision (#2046) -------------------------------------------------------------------------------

ALLOCATE_CALLBACK = CFUNCTYPE(c_void_p, c_void_p, c_size_t, c_size_t)


class OutputAllocator(_Struct):
    _c_name_ = "sharplight_output_allocator"
    _fields_ = [
        ("struct_size", c_uint32),
        ("reserved", c_uint32),
        ("allocate", ALLOCATE_CALLBACK),
        ("user_data", c_void_p),
    ]


class Image(_Struct):
    _c_name_ = "sharplight_image"
    _fields_ = [
        ("struct_size", c_uint32),
        ("width", c_int32),
        ("height", c_int32),
        ("stride", c_int32),
        ("format", c_int32),
        ("reserved", c_uint32),
        ("pixels", c_void_p),
    ]


class GenerationProgress(_Struct):
    _c_name_ = "sharplight_generation_progress"
    _fields_ = [
        ("struct_size", c_uint32),
        ("phase", c_int32),
        ("step", c_int32),
        ("total_steps", c_int32),
        ("fraction", c_double),
        ("preview_count", c_size_t),
        ("preview_size", c_uint32),
        ("reserved", c_uint32),
        ("previews", c_void_p),
    ]


GENERATION_CALLBACK = CFUNCTYPE(None, c_void_p, POINTER(GenerationProgress))


class ImageControl(_Struct):
    _c_name_ = "sharplight_image_control"
    _fields_ = [
        ("struct_size", c_uint32),
        ("mode", c_int32),
        ("scale", c_float),
        ("start", c_float),
        ("end", c_float),
        ("encoding", c_uint32),
        ("image", POINTER(Image)),
    ]


class ImageGenerationOptions(_Struct):
    _c_name_ = "sharplight_image_generation_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("negative_prompt", c_char_p),
        ("sampler", c_char_p),
        ("image", POINTER(Image)),
        ("mask", POINTER(Image)),
        ("reference_images", POINTER(Image)),
        ("reference_image_count", c_size_t),
        ("controls", POINTER(ImageControl)),
        ("control_count", c_size_t),
        ("cancellation", c_void_p),
        ("on_progress", GENERATION_CALLBACK),
        ("user_data", c_void_p),
        ("seed", c_uint64),
        ("width", c_int32),
        ("height", c_int32),
        ("steps", c_int32),
        ("count", c_int32),
        ("preview_interval", c_int32),
        ("guidance_scale", c_float),
        ("image_guidance_scale", c_float),
        ("strength", c_float),
        ("aesthetic_score", c_float),
        ("negative_aesthetic_score", c_float),
        ("refiner_start", c_float),
        ("reserved", c_uint32),
        ("output", POINTER(OutputAllocator)),
    ]


class ImageGenerationResult(_Struct):
    _c_name_ = "sharplight_image_generation_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("image_size", c_uint32),
        ("image_count", c_size_t),
        ("seed", c_uint64),
        ("total_ms", c_double),
        ("images", c_void_p),
    ]


class ImageGenerationInfo(_Struct):
    _c_name_ = "sharplight_image_generation_info"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("width", c_int32),
        ("height", c_int32),
        ("steps", c_int32),
        ("guidance_scale", c_float),
        ("image_guidance_scale", c_float),
        ("aesthetic_score", c_float),
        ("max_reference_images", c_int32),
        ("control_nets", c_int32),
        ("sampler", c_char_p),
        ("control_mode_count", c_size_t),
        ("control_modes", POINTER(c_int32)),
        ("size_multiple", c_int32),
        ("reserved", c_uint32),
    ]


class VideoGenerationOptions(_Struct):
    _c_name_ = "sharplight_video_generation_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("negative_prompt", c_char_p),
        ("sampler", c_char_p),
        ("image", POINTER(Image)),
        ("last_image", POINTER(Image)),
        ("cancellation", c_void_p),
        ("on_progress", GENERATION_CALLBACK),
        ("user_data", c_void_p),
        ("seed", c_uint64),
        ("frames_per_second", c_double),
        ("width", c_int32),
        ("height", c_int32),
        ("frames", c_int32),
        ("steps", c_int32),
        ("preview_interval", c_int32),
        ("guidance_scale", c_float),
        ("guidance_scale_2", c_float),
        ("reserved", c_uint32),
        ("output", POINTER(OutputAllocator)),
    ]


class VideoResult(_Struct):
    _c_name_ = "sharplight_video_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("frame_size", c_uint32),
        ("frame_count", c_size_t),
        ("frames_per_second", c_double),
        ("seed", c_uint64),
        ("total_ms", c_double),
        ("frames", c_void_p),
        ("audio_samples", c_void_p),
        ("audio_frames", c_size_t),
        ("audio_sample_rate", c_uint32),
        ("audio_channels", c_uint32),
    ]


class VideoGenerationInfo(_Struct):
    _c_name_ = "sharplight_video_generation_info"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("width", c_int32),
        ("height", c_int32),
        ("frames", c_int32),
        ("steps", c_int32),
        ("frames_per_second", c_double),
        ("guidance_scale", c_float),
        ("size_multiple", c_int32),
        ("frame_step", c_int32),
        ("reserved", c_uint32),
        ("sampler", c_char_p),
        ("negative_prompt", c_char_p),
    ]


class VideoEnhancementOptions(_Struct):
    _c_name_ = "sharplight_video_enhancement_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("cancellation", c_void_p),
        ("on_progress", GENERATION_CALLBACK),
        ("user_data", c_void_p),
        ("seed", c_uint64),
        ("frames_per_second", c_double),
        ("width", c_int32),
        ("height", c_int32),
        ("scale", c_float),
        ("frames_per_batch", c_int32),
        ("color_correction", c_int32),
        ("reserved", c_uint32),
        ("output", POINTER(OutputAllocator)),
    ]


class VideoEnhancementInfo(_Struct):
    _c_name_ = "sharplight_video_enhancement_info"
    _fields_ = [
        ("struct_size", c_uint32),
        ("color_correction", c_int32),
        ("scale", c_float),
        ("frames_per_batch", c_int32),
        ("size_multiple", c_int32),
        ("frame_multiple", c_int32),
    ]


class MeshView(_Struct):
    _c_name_ = "sharplight_mesh_view"
    _fields_ = [
        ("struct_size", c_uint32),
        ("side", c_int32),
        ("image", POINTER(Image)),
        ("foreground", POINTER(Image)),
    ]


class MeshGenerationOptions(_Struct):
    _c_name_ = "sharplight_mesh_generation_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("prompt", c_char_p),
        ("cancellation", c_void_p),
        ("on_progress", GENERATION_CALLBACK),
        ("user_data", c_void_p),
        ("seed", c_uint64),
        ("resolution", c_int32),
        ("steps", c_int32),
        ("guidance_scale", c_float),
        ("foreground_ratio", c_float),
        ("output", POINTER(OutputAllocator)),
    ]


class MeshResult(_Struct):
    _c_name_ = "sharplight_mesh_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("vertex_count", c_size_t),
        ("triangle_count", c_size_t),
        ("seed", c_uint64),
        ("total_ms", c_double),
        ("positions", c_void_p),
        ("normals", c_void_p),
        ("colors", c_void_p),
        ("indices", c_void_p),
        ("glb", c_void_p),
        ("glb_size", c_size_t),
    ]


class MeshGenerationInfo(_Struct):
    _c_name_ = "sharplight_mesh_generation_info"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("max_images", c_int32),
        ("steps", c_int32),
        ("guidance_scale", c_float),
        ("resolution", c_int32),
    ]


class AudioProgress(_Struct):
    _c_name_ = "sharplight_audio_progress"
    _fields_ = [
        ("struct_size", c_uint32),
        ("reserved", c_uint32),
        ("step", c_uint64),
        ("total_steps", c_uint64),
        ("fraction", c_double),
        ("elapsed_ms", c_double),
    ]


AUDIO_PROGRESS_CALLBACK = CFUNCTYPE(None, c_void_p, POINTER(AudioProgress))


class AudioResult(_Struct):
    _c_name_ = "sharplight_audio_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("channels", c_uint32),
        ("frames", c_size_t),
        ("duration_ms", c_double),
        ("total_ms", c_double),
        ("samples", c_void_p),
        ("sample_rate", c_uint32),
        ("reserved", c_uint32),
        ("seed", c_uint64),
    ]


class VadOptions(_Struct):
    _c_name_ = "sharplight_vad_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("cancellation", c_void_p),
        ("threshold", c_float),
        ("negative_threshold", c_float),
        ("min_speech_ms", c_uint32),
        ("max_speech_ms", c_uint32),
        ("min_silence_ms", c_uint32),
        ("speech_pad_ms", c_uint32),
    ]


class VoiceSegment(_Struct):
    _c_name_ = "sharplight_voice_segment"
    _fields_ = [
        ("struct_size", c_uint32),
        ("probability", c_float),
        ("start_ms", c_double),
        ("end_ms", c_double),
        ("start_frame", c_uint64),
        ("end_frame", c_uint64),
    ]


class VadResult(_Struct):
    _c_name_ = "sharplight_vad_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("segment_size", c_uint32),
        ("segment_count", c_size_t),
        ("segments", c_void_p),
        ("probability_count", c_size_t),
        ("probabilities", c_void_p),
        ("frame_ms", c_double),
        ("duration_ms", c_double),
        ("total_ms", c_double),
    ]


class VadStreamInfo(_Struct):
    _c_name_ = "sharplight_vad_stream_info"
    _fields_ = [
        ("struct_size", c_uint32),
        ("sample_rate", c_uint32),
        ("detector_sample_rate", c_uint32),
        ("frame_samples", c_uint32),
        ("frame_ms", c_double),
    ]


class AudioEmbeddingOptions(_Struct):
    _c_name_ = "sharplight_audio_embedding_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("cancellation", c_void_p),
        ("long_audio", c_int32),
        ("reserved", c_uint32),
        ("output", POINTER(OutputAllocator)),
    ]


class AudioClassificationOptions(_Struct):
    _c_name_ = "sharplight_audio_classification_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("cancellation", c_void_p),
        ("top_k", c_int32),
        ("long_audio", c_int32),
    ]


class AudioClassificationResult(_Struct):
    _c_name_ = "sharplight_audio_classification_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("label_size", c_uint32),
        ("label_count", c_size_t),
        ("labels", c_void_p),
        ("total_ms", c_double),
    ]


class LanguageIdOptions(_Struct):
    _c_name_ = "sharplight_language_id_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("cancellation", c_void_p),
        ("candidates", c_char_pp),
        ("candidate_count", c_size_t),
        ("top_k", c_int32),
        ("reserved", c_uint32),
    ]


class SeparationOptions(_Struct):
    _c_name_ = "sharplight_separation_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("cancellation", c_void_p),
        ("on_progress", AUDIO_PROGRESS_CALLBACK),
        ("user_data", c_void_p),
        ("overlap", c_float),
        ("reserved", c_uint32),
        ("output", POINTER(OutputAllocator)),
    ]


class AudioStem(_Struct):
    _c_name_ = "sharplight_audio_stem"
    _fields_ = [
        ("struct_size", c_uint32),
        ("channels", c_uint32),
        ("frames", c_size_t),
        ("name", c_char_p),
        ("samples", c_void_p),
        ("sample_rate", c_uint32),
        ("reserved", c_uint32),
    ]


class SeparationResult(_Struct):
    _c_name_ = "sharplight_separation_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("stem_size", c_uint32),
        ("stem_count", c_size_t),
        ("stems", c_void_p),
        ("total_ms", c_double),
    ]


class AudioCodecOptions(_Struct):
    _c_name_ = "sharplight_audio_codec_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("cancellation", c_void_p),
        ("codebooks", c_int32),
        ("reserved", c_uint32),
        ("output", POINTER(OutputAllocator)),
    ]


class AudioCodes(_Struct):
    _c_name_ = "sharplight_audio_codes"
    _fields_ = [
        ("struct_size", c_uint32),
        ("codebooks", c_uint32),
        ("frames", c_size_t),
        ("codes", c_void_p),
        ("scale_count", c_size_t),
        ("scales", c_void_p),
        ("frame_rate", c_double),
        ("total_ms", c_double),
        ("sample_rate", c_uint32),
        ("channels", c_uint32),
        ("codebook_count", c_uint32),
        ("codebook_size", c_uint32),
    ]


class MusicOptions(_Struct):
    _c_name_ = "sharplight_music_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("cancellation", c_void_p),
        ("on_progress", AUDIO_PROGRESS_CALLBACK),
        ("on_audio", AUDIO_CALLBACK),
        ("user_data", c_void_p),
        ("melody_samples", POINTER(c_float)),
        ("melody_frames", c_size_t),
        ("seed", c_uint64),
        ("melody_sample_rate", c_uint32),
        ("melody_channels", c_uint32),
        ("duration_ms", c_uint32),
        ("guidance_scale", c_float),
        ("temperature", c_float),
        ("top_k", c_int32),
        ("top_p", c_float),
        ("reserved", c_uint32),
        ("output", POINTER(OutputAllocator)),
    ]


class AudioGenerationOptions(_Struct):
    _c_name_ = "sharplight_audio_generation_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("cancellation", c_void_p),
        ("on_progress", AUDIO_PROGRESS_CALLBACK),
        ("user_data", c_void_p),
        ("negative_prompt", c_char_p),
        ("lyrics", c_char_p),
        ("language", c_char_p),
        ("seed", c_uint64),
        ("duration_ms", c_uint32),
        ("steps", c_int32),
        ("guidance_scale", c_float),
        ("shift", c_float),
        ("output", POINTER(OutputAllocator)),
    ]


class VisionOptions(_Struct):
    _c_name_ = "sharplight_vision_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("cancellation", c_void_p),
        ("mode", c_char_p),
        ("input", c_char_p),
        ("top_k", c_int32),
        ("max_detections", c_int32),
        ("score_threshold", c_float),
        ("nms_iou", c_float),
        ("max_tokens", c_int32),
        ("tile_size", c_int32),
        ("tile_padding", c_int32),
        ("reserved", c_uint32),
        ("output", POINTER(OutputAllocator)),
    ]


class ImageClassificationResult(_Struct):
    _c_name_ = "sharplight_image_classification_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("label_size", c_uint32),
        ("label_count", c_size_t),
        ("total_ms", c_double),
        ("labels", c_void_p),
    ]


class DetectedObject(_Struct):
    _c_name_ = "sharplight_detected_object"
    _fields_ = [
        ("struct_size", c_uint32),
        ("class_index", c_int32),
        ("score", c_float),
        ("x", c_float),
        ("y", c_float),
        ("width", c_float),
        ("height", c_float),
        ("reading_order", c_int32),
        ("label", c_char_p),
        ("mask", Image),
    ]


class DetectionResult(_Struct):
    _c_name_ = "sharplight_detection_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("object_size", c_uint32),
        ("object_count", c_size_t),
        ("total_ms", c_double),
        ("objects", c_void_p),
    ]


class DepthResult(_Struct):
    _c_name_ = "sharplight_depth_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("width", c_int32),
        ("height", c_int32),
        ("min", c_float),
        ("max", c_float),
        ("reserved", c_uint32),
        ("total_ms", c_double),
        ("values", c_void_p),
    ]


class SegmentPoint(_Struct):
    _c_name_ = "sharplight_segment_point"
    _fields_ = [
        ("x", c_float),
        ("y", c_float),
        ("positive", c_int32),
        ("reserved", c_uint32),
    ]


class SegmentPrompt(_Struct):
    _c_name_ = "sharplight_segment_prompt"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("points", POINTER(SegmentPoint)),
        ("point_count", c_size_t),
        ("box_x1", c_float),
        ("box_y1", c_float),
        ("box_x2", c_float),
        ("box_y2", c_float),
    ]


class SegmentMask(_Struct):
    _c_name_ = "sharplight_segment_mask"
    _fields_ = [
        ("struct_size", c_uint32),
        ("score", c_float),
        ("area", c_uint64),
        ("mask", Image),
    ]


class SegmentationResult(_Struct):
    _c_name_ = "sharplight_segmentation_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("mask_size", c_uint32),
        ("mask_count", c_size_t),
        ("total_ms", c_double),
        ("object_score", c_float),
        ("reserved", c_uint32),
        ("masks", c_void_p),
    ]


class SemanticResult(_Struct):
    _c_name_ = "sharplight_semantic_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("width", c_int32),
        ("height", c_int32),
        ("class_count", c_int32),
        ("total_ms", c_double),
        ("classes", c_void_p),
        ("class_names", c_char_pp),
        ("logits", c_void_p),
        ("logits_width", c_int32),
        ("logits_height", c_int32),
        ("alpha", c_void_p),
    ]


class TextRegion(_Struct):
    _c_name_ = "sharplight_text_region"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("x", c_float),
        ("y", c_float),
        ("width", c_float),
        ("height", c_float),
        ("confidence", c_float),
        ("reserved", c_uint32),
        ("text", c_char_p),
    ]


class TextRecognitionResult(_Struct):
    _c_name_ = "sharplight_text_recognition_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("region_size", c_uint32),
        ("region_count", c_size_t),
        ("total_ms", c_double),
        ("text", c_char_p),
        ("regions", c_void_p),
    ]


class UpscaleResult(_Struct):
    _c_name_ = "sharplight_upscale_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("scale", c_int32),
        ("total_ms", c_double),
        ("image", Image),
    ]


# ---- Speech synthesis ---------------------------------------------------------------------------------------------------------------


class SpeechOptions(_Struct):
    _c_name_ = "sharplight_speech_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("voice", c_char_p),
        ("language", c_char_p),
        ("instructions", c_char_p),
        ("cancellation", c_void_p),
        ("on_audio", AUDIO_CALLBACK),
        ("user_data", c_void_p),
        ("voice_samples", POINTER(c_float)),
        ("voice_frames", c_size_t),
        ("voice_text", c_char_p),
        ("seed", c_uint64),
        ("voice_sample_rate", c_uint32),
        ("voice_channels", c_uint32),
        ("speed", c_float),
        ("reserved", c_uint32),
        ("output", c_void_p),
    ]


class SpeechResult(_Struct):
    _c_name_ = "sharplight_speech_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("channels", c_uint32),
        ("frames", c_size_t),
        ("duration_ms", c_double),
        ("total_ms", c_double),
        ("voice", c_char_p),
        ("samples", POINTER(c_float)),
        ("sample_rate", c_uint32),
        ("reserved", c_uint32),
    ]


# ---- Video chat frames (sharplight_image is defined with the image tasks above) ----------------------------------------------------


class ChatVideo(_Struct):
    _c_name_ = "sharplight_chat_video"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("frames", POINTER(Image)),
        ("frame_count", c_size_t),
        ("frames_per_second", c_double),
    ]


# ---- Live transcription -------------------------------------------------------------------------------------------------------------


class TranscriptUpdate(_Struct):
    _c_name_ = "sharplight_transcript_update"
    _fields_ = [
        ("struct_size", c_uint32),
        ("kind", c_int32),
        ("start_ms", c_double),
        ("end_ms", c_double),
        ("received_ms", c_double),
        ("text", c_char_p),
        ("language", c_char_p),
    ]


TRANSCRIPT_CALLBACK = CFUNCTYPE(None, c_void_p, POINTER(TranscriptUpdate))


class LiveTranscriptionOptions(_Struct):
    _c_name_ = "sharplight_live_transcription_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("language", c_char_p),
        ("prompt", c_char_p),
        ("cancellation", c_void_p),
        ("on_update", TRANSCRIPT_CALLBACK),
        ("user_data", c_void_p),
        ("update_interval_ms", c_uint32),
        ("max_pending_audio_ms", c_uint32),
        ("agreement_passes", c_int32),
        ("reserved", c_uint32),
    ]


# ---- Speech conversations -----------------------------------------------------------------------------------------------------------

CONVERSATION_TEXT_CALLBACK = CFUNCTYPE(None, c_void_p, c_char_p, c_double)


class SpeechConversationOptions(_Struct):
    _c_name_ = "sharplight_speech_conversation_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("voice", c_char_p),
        ("cancellation", c_void_p),
        ("on_text", CONVERSATION_TEXT_CALLBACK),
        ("on_audio", AUDIO_CALLBACK),
        ("user_data", c_void_p),
        ("seed", c_uint64),
        ("listen_after_ms", c_uint32),
        ("chunk_frames", c_uint32),
        ("audio_temperature", c_float),
        ("audio_top_k", c_int32),
        ("audio_top_p", c_float),
        ("text_temperature", c_float),
        ("text_top_k", c_int32),
        ("text_top_p", c_float),
    ]


# ---- Multi-vector and sparse embeddings ---------------------------------------------------------------------------------------------


class MultiVectorOptions(_Struct):
    _c_name_ = "sharplight_multi_vector_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("cancellation", c_void_p),
        ("output", c_void_p),
    ]


class MultiVectorResult(_Struct):
    _c_name_ = "sharplight_multi_vector_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("dimensions", c_uint32),
        ("count", c_size_t),
        ("total_tokens", c_uint64),
        ("total_ms", c_double),
        ("offsets", POINTER(c_size_t)),
        ("vectors", POINTER(c_float)),
        ("token_ids", POINTER(c_int32)),
        ("token_counts", POINTER(c_int32)),
    ]


class SparseEmbeddingOptions(_Struct):
    _c_name_ = "sharplight_sparse_embedding_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("cancellation", c_void_p),
        ("max_entries", c_int32),
        ("reserved", c_uint32),
    ]


class SparseEmbeddingResult(_Struct):
    _c_name_ = "sharplight_sparse_embedding_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("vocabulary_size", c_uint32),
        ("count", c_size_t),
        ("total_tokens", c_uint64),
        ("total_ms", c_double),
        ("offsets", POINTER(c_size_t)),
        ("indices", POINTER(c_int32)),
        ("weights", POINTER(c_float)),
        ("token_counts", POINTER(c_int32)),
    ]


# ---- Zero-shot classification, token classification, entities ---------------------------------------------------------------------


class ZeroShotOptions(_Struct):
    _c_name_ = "sharplight_zero_shot_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("hypothesis_template", c_char_p),
        ("cancellation", c_void_p),
    ]


class Entity(_Struct):
    _c_name_ = "sharplight_entity"
    _fields_ = [
        ("struct_size", c_uint32),
        ("token_index", c_int32),
        ("start", c_size_t),
        ("end", c_size_t),
        ("score", c_float),
        ("reserved", c_uint32),
        ("label", c_char_p),
        ("text", c_char_p),
    ]


class TextEntities(_Struct):
    _c_name_ = "sharplight_text_entities"
    _fields_ = [
        ("struct_size", c_uint32),
        ("entity_size", c_uint32),
        ("entity_count", c_size_t),
        ("entities", c_void_p),
        ("token_count", c_int32),
        ("reserved", c_uint32),
    ]


class EntityResult(_Struct):
    _c_name_ = "sharplight_entity_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("text_size", c_uint32),
        ("text_count", c_size_t),
        ("total_ms", c_double),
        ("texts", c_void_p),
    ]


class TokenClassificationOptions(_Struct):
    _c_name_ = "sharplight_token_classification_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("aggregation", c_uint32),
        ("cancellation", c_void_p),
        ("ignore_labels", c_char_pp),
        ("ignore_label_count", c_size_t),
    ]


class EntityOptions(_Struct):
    _c_name_ = "sharplight_entity_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("cancellation", c_void_p),
        ("threshold", c_float),
        ("reserved", c_uint32),
    ]


# ---- Span scoring and typed decisions -----------------------------------------------------------------------------------------------


class PromptSegment(_Struct):
    _c_name_ = "sharplight_prompt_segment"
    _fields_ = [
        ("text", c_char_p),
        ("role", c_uint32),
        ("kind", c_uint32),
    ]


class SpanScoringOptions(_Struct):
    _c_name_ = "sharplight_span_scoring_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("cancellation", c_void_p),
        ("images", POINTER(Image)),
        ("image_count", c_size_t),
    ]


class SpanScoringResult(_Struct):
    _c_name_ = "sharplight_span_scoring_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("question_count", c_uint32),
        ("option_count", c_size_t),
        ("total_ms", c_double),
        ("scores", POINTER(c_float)),
        ("probabilities", POINTER(c_float)),
        ("option_questions", POINTER(c_int32)),
        ("best_options", POINTER(c_int32)),
        ("token_count", c_int32),
        ("reserved", c_uint32),
    ]


class DecisionOption(_Struct):
    _c_name_ = "sharplight_decision_option"
    _fields_ = [
        ("key", c_char_p),
        ("description", c_char_p),
    ]


class DecisionQuestion(_Struct):
    _c_name_ = "sharplight_decision_question"
    _fields_ = [
        ("id", c_char_p),
        ("kind", c_uint32),
        ("reserved", c_uint32),
        ("instructions", c_char_p),
        ("options", POINTER(DecisionOption)),
        ("option_count", c_size_t),
    ]


class DecisionOptions(_Struct):
    _c_name_ = "sharplight_decision_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("format", c_uint32),
        ("reserved", c_uint32),
        ("cancellation", c_void_p),
        ("images", POINTER(Image)),
        ("image_count", c_size_t),
    ]


class DecisionAnswer(_Struct):
    _c_name_ = "sharplight_decision_answer"
    _fields_ = [
        ("struct_size", c_uint32),
        ("kind", c_uint32),
        ("id", c_char_p),
        ("choice", c_char_p),
        ("score", c_double),
        ("confidence", c_double),
        ("probability_true", c_double),
        ("option_count", c_size_t),
        ("option_keys", c_char_pp),
        ("probabilities", POINTER(c_double)),
    ]


class DecisionResult(_Struct):
    _c_name_ = "sharplight_decision_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("answer_size", c_uint32),
        ("answer_count", c_size_t),
        ("total_ms", c_double),
        ("answers", c_void_p),
        ("input_tokens", c_int32),
        ("reserved", c_uint32),
    ]


# ---- Time series --------------------------------------------------------------------------------------------------------------------


class Series(_Struct):
    _c_name_ = "sharplight_series"
    _fields_ = [
        ("values", POINTER(c_float)),
        ("length", c_size_t),
    ]


class Covariate(_Struct):
    _c_name_ = "sharplight_covariate"
    _fields_ = [
        ("name", c_char_p),
        ("history", POINTER(c_float)),
        ("history_length", c_size_t),
        ("future", POINTER(c_float)),
        ("future_length", c_size_t),
    ]


class ForecastOptions(_Struct):
    _c_name_ = "sharplight_forecast_options"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("cancellation", c_void_p),
        ("quantile_levels", POINTER(c_float)),
        ("quantile_level_count", c_size_t),
        ("covariates", POINTER(Covariate)),
        ("covariate_count", c_size_t),
        ("seed", c_uint64),
        ("horizon", c_int32),
        ("samples", c_int32),
        ("temperature", c_float),
        ("top_k", c_int32),
        ("patch_size", c_int32),
        ("reserved", c_uint32),
    ]


class Forecast(_Struct):
    _c_name_ = "sharplight_forecast"
    _fields_ = [
        ("struct_size", c_uint32),
        ("horizon", c_uint32),
        ("quantile_count", c_size_t),
        ("quantile_levels", POINTER(c_float)),
        ("quantiles", POINTER(c_float)),
        ("mean", POINTER(c_float)),
    ]


class ForecastResult(_Struct):
    _c_name_ = "sharplight_forecast_result"
    _fields_ = [
        ("struct_size", c_uint32),
        ("forecast_size", c_uint32),
        ("count", c_size_t),
        ("total_ms", c_double),
        ("forecasts", c_void_p),
    ]


STRUCTS: tuple[type[_Struct], ...] = tuple(
    cls for cls in list(globals().values()) if isinstance(cls, type) and issubclass(cls, _Struct) and cls is not _Struct
)

# ---- Functions ----------------------------------------------------------------------------------------------------------------------

_E = c_char_pp  # char **error, last argument of every function returning a status
_P = c_void_p  # handles and results are opaque pointers here; results are cast to their struct where read

_FUNCTIONS: dict[str, tuple[object, list[object]]] = {
    "sharplight_abi_version": (c_uint32, []),
    "sharplight_version": (c_char_p, []),
    "sharplight_status_name": (c_char_p, [c_status]),
    "sharplight_free": (None, [c_void_p]),
    "sharplight_engine_create": (c_status, [POINTER(EngineOptions), POINTER(_P), _E]),
    "sharplight_engine_destroy": (c_status, [_P, _E]),
    "sharplight_engine_get_devices": (c_status, [_P, POINTER(_P), _E]),
    "sharplight_engine_select_device": (c_status, [_P, c_char_p, POINTER(_P), _E]),
    "sharplight_engine_get_restart_required": (c_status, [_P, POINTER(_P), _E]),
    "sharplight_engine_plan_fit": (c_status, [_P, POINTER(ModelOptions), POINTER(_P), _E]),
    "sharplight_engine_precompile": (c_status, [_P, POINTER(ModelOptions), POINTER(PrecompileOptions), POINTER(_P), _E]),
    "sharplight_model_create": (c_status, [_P, POINTER(ModelOptions), POINTER(_P), _E]),
    "sharplight_model_load": (c_status, [_P, POINTER(LoadOptions), _E]),
    "sharplight_model_unload": (c_status, [_P, c_uint32, _E]),
    "sharplight_model_get_info": (c_status, [_P, POINTER(_P), _E]),
    "sharplight_model_get_load_statistics": (c_status, [_P, POINTER(_P), _E]),
    "sharplight_model_get_task_info": (c_status, [_P, POINTER(_P), _E]),
    "sharplight_model_destroy": (c_status, [_P, _E]),
    "sharplight_cancellation_create": (c_status, [POINTER(_P), _E]),
    "sharplight_cancellation_cancel": (c_status, [_P, _E]),
    "sharplight_cancellation_destroy": (c_status, [_P, _E]),
    "sharplight_model_chat": (c_status, [_P, POINTER(ChatRequest), POINTER(_P), _E]),
    "sharplight_model_warm_up": (c_status, [_P, POINTER(ChatRequest), POINTER(_P), _E]),
    "sharplight_model_transcribe": (
        c_status,
        [_P, POINTER(c_float), c_size_t, c_uint32, c_uint32, POINTER(TranscriptionOptions), POINTER(_P), _E],
    ),
    "sharplight_model_embed": (c_status, [_P, c_char_pp, c_size_t, POINTER(EmbeddingOptions), POINTER(_P), _E]),
    "sharplight_model_rerank": (c_status, [_P, c_char_p, c_char_pp, c_size_t, POINTER(RerankOptions), POINTER(_P), _E]),
    "sharplight_model_classify_text": (
        c_status,
        [_P, c_char_pp, c_char_pp, c_size_t, POINTER(ClassificationOptions), POINTER(_P), _E],
    ),
    "sharplight_model_synthesize_speech": (c_status, [_P, c_char_p, POINTER(SpeechOptions), POINTER(_P), _E]),
    "sharplight_live_transcription_start": (c_status, [_P, POINTER(LiveTranscriptionOptions), POINTER(_P), _E]),
    "sharplight_live_transcription_push": (c_status, [_P, POINTER(c_float), c_size_t, c_uint32, c_uint32, _E]),
    "sharplight_live_transcription_finish": (c_status, [_P, _E]),
    "sharplight_speech_conversation_start": (c_status, [_P, POINTER(SpeechConversationOptions), POINTER(_P), _E]),
    "sharplight_speech_conversation_push": (c_status, [_P, POINTER(c_float), c_size_t, c_uint32, c_uint32, _E]),
    "sharplight_speech_conversation_finish": (c_status, [_P, _E]),
    "sharplight_model_embed_multi_vector": (c_status, [_P, c_char_pp, c_size_t, POINTER(MultiVectorOptions), POINTER(_P), _E]),
    "sharplight_model_embed_sparse": (c_status, [_P, c_char_pp, c_size_t, POINTER(SparseEmbeddingOptions), POINTER(_P), _E]),
    "sharplight_model_classify_zero_shot": (
        c_status,
        [_P, c_char_pp, c_size_t, c_char_pp, c_size_t, POINTER(ZeroShotOptions), POINTER(_P), _E],
    ),
    "sharplight_model_classify_tokens": (c_status, [_P, c_char_pp, c_size_t, POINTER(TokenClassificationOptions), POINTER(_P), _E]),
    "sharplight_model_extract_entities": (
        c_status,
        [_P, c_char_pp, c_size_t, c_char_pp, c_size_t, POINTER(EntityOptions), POINTER(_P), _E],
    ),
    "sharplight_model_score_spans": (c_status, [_P, POINTER(PromptSegment), c_size_t, POINTER(SpanScoringOptions), POINTER(_P), _E]),
    "sharplight_model_decide": (
        c_status,
        [_P, c_char_p, POINTER(DecisionQuestion), c_size_t, POINTER(DecisionOptions), POINTER(_P), _E],
    ),
    "sharplight_model_forecast": (c_status, [_P, POINTER(Series), c_size_t, POINTER(ForecastOptions), POINTER(_P), _E]),
}

# Images, generation, audio tasks and vision (#2046).
_I = POINTER(Image)
_AUDIO_IN = [c_void_p, c_size_t, c_uint32, c_uint32]  # samples, frames, sample_rate, channels
_FUNCTIONS.update(
    {
        "sharplight_model_get_image_generation_info": (c_status, [_P, POINTER(_P), _E]),
        "sharplight_model_generate_image": (c_status, [_P, c_char_p, POINTER(ImageGenerationOptions), POINTER(_P), _E]),
        "sharplight_model_get_video_generation_info": (c_status, [_P, POINTER(_P), _E]),
        "sharplight_model_generate_video": (c_status, [_P, c_char_p, POINTER(VideoGenerationOptions), POINTER(_P), _E]),
        "sharplight_model_get_video_enhancement_info": (c_status, [_P, POINTER(_P), _E]),
        "sharplight_model_enhance_video": (c_status, [_P, _I, c_size_t, POINTER(VideoEnhancementOptions), POINTER(_P), _E]),
        "sharplight_model_get_mesh_generation_info": (c_status, [_P, POINTER(_P), _E]),
        "sharplight_model_generate_mesh": (
            c_status,
            [_P, POINTER(MeshView), c_size_t, POINTER(MeshGenerationOptions), POINTER(_P), _E],
        ),
        "sharplight_model_detect_voice": (c_status, [_P, *_AUDIO_IN, POINTER(VadOptions), POINTER(_P), _E]),
        "sharplight_vad_stream_create": (c_status, [_P, c_uint32, POINTER(_P), _E]),
        "sharplight_vad_stream_get_info": (c_status, [_P, POINTER(VadStreamInfo), _E]),
        "sharplight_vad_stream_frame_count": (c_status, [_P, c_size_t, POINTER(c_size_t), _E]),
        "sharplight_vad_stream_push": (c_status, [_P, POINTER(c_float), c_size_t, POINTER(c_float), c_size_t, POINTER(c_size_t), _E]),
        "sharplight_vad_stream_flush": (c_status, [_P, POINTER(c_float), c_size_t, POINTER(c_size_t), _E]),
        "sharplight_vad_stream_reset": (c_status, [_P, _E]),
        "sharplight_vad_stream_destroy": (c_status, [_P, _E]),
        "sharplight_model_embed_audio": (c_status, [_P, *_AUDIO_IN, POINTER(AudioEmbeddingOptions), POINTER(_P), _E]),
        "sharplight_model_embed_audio_text": (c_status, [_P, c_char_pp, c_size_t, POINTER(AudioEmbeddingOptions), POINTER(_P), _E]),
        "sharplight_model_classify_audio": (
            c_status,
            [_P, *_AUDIO_IN, c_char_pp, c_size_t, POINTER(AudioClassificationOptions), POINTER(_P), _E],
        ),
        "sharplight_model_identify_language": (c_status, [_P, *_AUDIO_IN, POINTER(LanguageIdOptions), POINTER(_P), _E]),
        "sharplight_model_separate_audio": (c_status, [_P, *_AUDIO_IN, POINTER(SeparationOptions), POINTER(_P), _E]),
        "sharplight_model_encode_audio": (c_status, [_P, *_AUDIO_IN, POINTER(AudioCodecOptions), POINTER(_P), _E]),
        "sharplight_model_decode_audio": (c_status, [_P, POINTER(AudioCodes), POINTER(AudioCodecOptions), POINTER(_P), _E]),
        "sharplight_model_generate_music": (c_status, [_P, c_char_p, POINTER(MusicOptions), POINTER(_P), _E]),
        "sharplight_model_generate_audio": (c_status, [_P, c_char_p, POINTER(AudioGenerationOptions), POINTER(_P), _E]),
        "sharplight_model_classify_image": (
            c_status,
            [_P, _I, c_char_pp, c_size_t, POINTER(VisionOptions), POINTER(_P), _E],
        ),
        "sharplight_model_embed_images": (c_status, [_P, POINTER(_I), c_size_t, POINTER(VisionOptions), POINTER(_P), _E]),
        "sharplight_model_embed_image_texts": (c_status, [_P, c_char_pp, c_size_t, POINTER(VisionOptions), POINTER(_P), _E]),
        "sharplight_model_detect_objects": (c_status, [_P, _I, POINTER(VisionOptions), POINTER(_P), _E]),
        "sharplight_model_estimate_depth": (c_status, [_P, _I, POINTER(VisionOptions), POINTER(_P), _E]),
        "sharplight_model_segment_image": (c_status, [_P, _I, POINTER(SegmentPrompt), POINTER(VisionOptions), POINTER(_P), _E]),
        "sharplight_model_encode_image": (c_status, [_P, _I, POINTER(VisionOptions), POINTER(_P), _E]),
        "sharplight_segmentation_image_segment": (
            c_status,
            [_P, POINTER(SegmentPrompt), POINTER(VisionOptions), POINTER(_P), _E],
        ),
        "sharplight_segmentation_image_size": (c_status, [_P, POINTER(c_int32), POINTER(c_int32), _E]),
        "sharplight_segmentation_image_destroy": (c_status, [_P, _E]),
        "sharplight_model_segment_semantic": (c_status, [_P, _I, POINTER(VisionOptions), POINTER(_P), _E]),
        "sharplight_model_recognize_text": (c_status, [_P, _I, POINTER(VisionOptions), POINTER(_P), _E]),
        "sharplight_model_upscale_image": (c_status, [_P, _I, POINTER(VisionOptions), POINTER(_P), _E]),
    }
)

# ---- Library ------------------------------------------------------------------------------------------------------------------------

_lock = threading.Lock()
_library: ctypes.CDLL | None = None


def _file_name() -> str:
    if sys.platform == "win32":
        return "Sharplight.Native.dll"
    if sys.platform == "darwin":
        return "libSharplight.Native.dylib"
    return "libSharplight.Native.so"


def _candidates(explicit: str | os.PathLike[str] | None) -> list[str]:
    name = _file_name()
    found: list[str] = []

    def add(path: str | os.PathLike[str]) -> None:
        p = Path(path)
        found.append(str(p / name) if p.is_dir() else str(p))

    if explicit is not None:
        add(explicit)
        return found
    env = os.environ.get("SHARPLIGHT_LIBRARY")
    if env:
        add(env)
        return found
    bundled = Path(__file__).resolve().parent / "_lib" / name
    if bundled.exists():
        found.append(str(bundled))
    system = ctypes.util.find_library("Sharplight.Native")
    if system:
        found.append(system)
    found.append(name)  # the loader's own search (LD_LIBRARY_PATH, PATH, DYLD_LIBRARY_PATH)
    return found


def load_library(path: str | os.PathLike[str] | None = None) -> ctypes.CDLL:
    """Loads the C API library once per process: ``path`` (a file or its folder), else ``SHARPLIGHT_LIBRARY``, else the copy bundled with
    the wheel (``sharplight/_lib``), else the system's search path. Later calls return the loaded library (it cannot be unloaded); a
    different ``path`` after the first load is an error."""
    global _library
    with _lock:
        if _library is not None:
            if path is not None and Path(_library._name).resolve() != Path(_candidates(path)[0]).resolve():
                raise RuntimeError(f"the Sharplight library is already loaded from {_library._name}")
            return _library
        errors: list[str] = []
        for candidate in _candidates(path):
            try:
                if sys.platform == "win32" and os.path.isabs(candidate):
                    os.add_dll_directory(os.path.dirname(candidate))  # Slang and NVRTC next to the library
                library = ctypes.CDLL(candidate)
            except OSError as e:
                errors.append(f"{candidate}: {e}")
                continue
            _declare(library)
            abi = library.sharplight_abi_version()
            if abi != ABI_VERSION:
                raise RuntimeError(
                    f"{candidate} implements C API ABI {abi}, this sharplight package needs ABI {ABI_VERSION}: "
                    "install the matching package version"
                )
            _library = library
            return library
        raise OSError(
            "the Sharplight C API library was not found. Install a platform wheel of sharplight, or set SHARPLIGHT_LIBRARY to "
            "libSharplight.Native (or its folder) from a C API package. Tried:\n  " + "\n  ".join(errors)
        )


def _declare(library: ctypes.CDLL) -> None:
    for name, (restype, argtypes) in _FUNCTIONS.items():
        function = getattr(library, name)
        function.restype = restype
        function.argtypes = argtypes


def lib() -> ctypes.CDLL:
    return _library if _library is not None else load_library()


def text(value: bytes | None) -> str | None:
    return None if value is None else value.decode("utf-8")


def strings(array: object, count: int) -> list[str]:
    if not array or count == 0:
        return []
    return [value.decode("utf-8") for value in array[:count]]  # type: ignore[index]


def encode(value: str | os.PathLike[str] | None) -> bytes | None:
    if value is None:
        return None
    return os.fspath(value).encode("utf-8")


def string_array(values: list[str] | tuple[str, ...]) -> ctypes.Array[c_char_p]:
    array = (c_char_p * len(values))()
    for i, value in enumerate(values):
        if not isinstance(value, str):
            raise TypeError(f"expected str, got {type(value).__name__}")
        array[i] = value.encode("utf-8")
    return array


def at(base: int | None, stride: int, index: int, struct: type[_Struct]) -> _Struct:
    """Element ``index`` of a C array walked by its stride (the library may append fields to the element type)."""
    assert base
    return struct.from_address(base + index * stride)
