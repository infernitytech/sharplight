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
        ("reserved", c_uint32),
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


# ---- Images (video chat frames, decision images) ------------------------------------------------------------------------------------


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


class ChatVideo(_Struct):
    _c_name_ = "sharplight_chat_video"
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("frames", POINTER(Image)),
        ("frame_count", c_size_t),
        ("frames_per_second", c_double),
    ]


# ---- Output buffers -----------------------------------------------------------------------------------------------------------------

ALLOCATE_CALLBACK = CFUNCTYPE(c_void_p, c_void_p, c_size_t, c_size_t)


class OutputAllocator(_Struct):
    _c_name_ = "sharplight_output_allocator"
    _fields_ = [
        ("struct_size", c_uint32),
        ("reserved", c_uint32),
        ("allocate", ALLOCATE_CALLBACK),
        ("user_data", c_void_p),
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
