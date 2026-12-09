//! The parts of include/sharplight.h this sample uses, field for field (`#[repr(C)]`). Structs only grow at their end, so a host built
//! against an older header keeps working with a newer library (docs/c-api.md "Versions").
#![allow(non_camel_case_types, dead_code)]

use std::os::raw::{c_char, c_void};

pub const SHARPLIGHT_ABI_VERSION: u32 = 2;

pub type sharplight_status = i32;
pub const SHARPLIGHT_OK: sharplight_status = 0;
pub const SHARPLIGHT_ERROR_INVALID_STATE: sharplight_status = 3;
pub const SHARPLIGHT_ERROR_DEVICE_LOST: sharplight_status = 7;
pub const SHARPLIGHT_ERROR_CANCELLED: sharplight_status = 8;

pub type sharplight_log_level = i32;
pub const SHARPLIGHT_LOG_INFO: sharplight_log_level = 3;

pub const SHARPLIGHT_PHASE_KERNELS: i32 = 4;
pub const SHARPLIGHT_PHASE_WEIGHTS: i32 = 6;
pub const SHARPLIGHT_PHASE_READY: i32 = 7;

#[repr(C)]
pub struct sharplight_engine {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct sharplight_model {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct sharplight_cancellation {
    _opaque: [u8; 0],
}

pub type sharplight_log_callback =
    Option<unsafe extern "C" fn(user_data: *mut c_void, level: sharplight_log_level, category: *const c_char, message: *const c_char)>;

#[repr(C)]
pub struct sharplight_engine_options {
    pub struct_size: u32,
    pub abi_version: u32,
    pub storage_root: *const c_char,
    pub providers: *const *const c_char,
    pub provider_count: usize,
    pub log_callback: sharplight_log_callback,
    pub log_user_data: *mut c_void,
    /// Process-wide device settings; NULL / 0 = unchanged.
    pub vulkan_library: *const c_char,
    pub vulkan_devices: *const u32,
    pub vulkan_device_count: usize,
    pub device_memory_limit: u64,
    pub max_allocation: u64,
    pub feature_toggles: *const *const c_char,
    pub feature_toggle_count: usize,
    pub log_level: sharplight_log_level,
    pub reserved: u32,
}

pub const SHARPLIGHT_MODEL_CPU_OFFLOAD: u32 = 1;

#[repr(C)]
pub struct sharplight_model_options {
    pub struct_size: u32,
    pub flags: u32,
    pub path: *const c_char,
    /// NULL or "chat" = a chat model; "speech-recognition" = a speech recognizer.
    pub task: *const c_char,
    pub device: *const c_char,
    pub kv_type: *const c_char,
    pub projector: *const c_char,
    pub kv_tokens: i64,
    pub context_length: i32,
    pub slots: i32,
    pub batch_tokens: i32,
    pub image_tokens: i32,
    pub default_image_tokens: i32,
    pub reserved: u32,
}

#[repr(C)]
pub struct sharplight_progress {
    pub struct_size: u32,
    pub phase: i32,
    pub completed: u64,
    pub total: u64,
    pub cached: u64,
    pub device: *const c_char,
}

pub type sharplight_progress_callback = Option<unsafe extern "C" fn(user_data: *mut c_void, progress: *const sharplight_progress)>;

#[repr(C)]
pub struct sharplight_load_options {
    pub struct_size: u32,
    pub flags: u32,
    pub progress: sharplight_progress_callback,
    pub progress_user_data: *mut c_void,
    pub cancellation: *mut sharplight_cancellation,
}

#[repr(C)]
pub struct sharplight_chat_part {
    pub type_: u32,
    pub channels: u32,
    pub text: *const c_char,
    pub data: *const c_void,
    pub data_size: usize,
    pub format: *const c_char,
    pub samples: *const f32,
    pub frames: usize,
    pub sample_rate: u32,
    pub reserved: u32,
}

#[repr(C)]
pub struct sharplight_tool_call {
    pub id: *const c_char,
    pub name: *const c_char,
    pub arguments: *const c_char,
}

#[repr(C)]
pub struct sharplight_chat_message {
    pub role: *const c_char,
    pub content: *const c_char,
    pub parts: *const sharplight_chat_part,
    pub part_count: usize,
    pub tool_calls: *const sharplight_tool_call,
    pub tool_call_count: usize,
    pub tool_call_id: *const c_char,
    pub name: *const c_char,
    pub reasoning: *const c_char,
}

impl sharplight_chat_message {
    /// A text message (the other fields NULL / 0).
    pub fn text(role: *const c_char, content: *const c_char) -> Self {
        sharplight_chat_message {
            role,
            content,
            parts: std::ptr::null(),
            part_count: 0,
            tool_calls: std::ptr::null(),
            tool_call_count: 0,
            tool_call_id: std::ptr::null(),
            name: std::ptr::null(),
            reasoning: std::ptr::null(),
        }
    }
}

#[repr(C)]
pub struct sharplight_tool {
    pub name: *const c_char,
    pub description: *const c_char,
    pub parameters: *const c_char,
    pub flags: u32,
    pub reserved: u32,
}

#[repr(C)]
pub struct sharplight_logit_bias {
    pub token: i32,
    pub bias: f32,
}

#[repr(C)]
pub struct sharplight_audio_chunk {
    pub struct_size: u32,
    pub channels: u32,
    pub frames: usize,
    pub start_ms: f64,
    pub samples: *const f32,
    pub sample_rate: u32,
    pub reserved: u32,
}

pub type sharplight_audio_callback = Option<unsafe extern "C" fn(user_data: *mut c_void, chunk: *const sharplight_audio_chunk)>;

pub type sharplight_text_callback = Option<unsafe extern "C" fn(user_data: *mut c_void, text: *const c_char)>;

#[repr(C)]
pub struct sharplight_chat_request {
    pub struct_size: u32,
    pub flags: u32,
    pub messages: *const sharplight_chat_message,
    pub message_count: usize,
    pub json_schema: *const c_char,
    pub seed: u64,
    pub cancellation: *mut sharplight_cancellation,
    pub on_text: sharplight_text_callback,
    pub user_data: *mut c_void,
    pub max_tokens: i32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub timeout_ms: u32,
    pub message_size: u32,
    pub tools: *const sharplight_tool,
    pub tool_count: usize,
    pub tool_choice: u32,
    pub stop_count: u32,
    pub tool_choice_function: *const c_char,
    pub stop: *const *const c_char,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub logit_bias: *const sharplight_logit_bias,
    pub logit_bias_count: usize,
    /// A spoken answer in the model's own voice (#1500); None = text only.
    pub on_audio: sharplight_audio_callback,
    pub voice: *const c_char,
}

#[repr(C)]
pub struct sharplight_chat_result {
    pub struct_size: u32,
    pub finish_reason: i32,
    pub queue_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
    pub text: *const c_char,
    pub reasoning: *const c_char,
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    pub generated_tokens: u32,
    pub tool_call_size: u32,
    pub tool_calls: *const sharplight_tool_call,
    pub tool_call_count: usize,
}

#[repr(C)]
pub struct sharplight_restart_required {
    pub struct_size: u32,
    pub restart_required: i32,
    pub device_id: *const c_char,
    pub reason: *const c_char,
    pub device_count: u32,
    pub reserved: u32,
}

#[repr(C)]
pub struct sharplight_live_transcription {
    _opaque: [u8; 0],
}

pub type sharplight_transcript_kind = i32;
pub const SHARPLIGHT_TRANSCRIPT_PARTIAL: sharplight_transcript_kind = 0;
pub const SHARPLIGHT_TRANSCRIPT_FINAL: sharplight_transcript_kind = 1;

#[repr(C)]
pub struct sharplight_transcript_update {
    pub struct_size: u32,
    pub kind: sharplight_transcript_kind,
    pub start_ms: f64,
    pub end_ms: f64,
    pub received_ms: f64,
    pub text: *const c_char,
    pub language: *const c_char,
}

pub type sharplight_transcript_callback = Option<unsafe extern "C" fn(user_data: *mut c_void, update: *const sharplight_transcript_update)>;

/// Live flags besides SHARPLIGHT_TRANSCRIBE_TRANSLATE.
pub const SHARPLIGHT_LIVE_NO_PARTIALS: u32 = 2;

#[repr(C)]
pub struct sharplight_live_transcription_options {
    pub struct_size: u32,
    pub flags: u32,
    pub language: *const c_char,
    pub prompt: *const c_char,
    pub cancellation: *mut sharplight_cancellation,
    pub on_update: sharplight_transcript_callback,
    pub user_data: *mut c_void,
    pub update_interval_ms: u32,
    pub max_pending_audio_ms: u32,
    pub agreement_passes: i32,
    pub reserved: u32,
}

pub const SHARPLIGHT_TRANSCRIBE_TRANSLATE: u32 = 1;

#[repr(C)]
pub struct sharplight_transcription_options {
    pub struct_size: u32,
    pub flags: u32,
    pub language: *const c_char,
    pub prompt: *const c_char,
    pub cancellation: *mut sharplight_cancellation,
}

#[repr(C)]
pub struct sharplight_transcription_segment {
    pub struct_size: u32,
    pub reserved: u32,
    pub start_ms: f64,
    pub end_ms: f64,
    pub text: *const c_char,
    pub language: *const c_char,
    pub speaker: *const c_char,
}

#[repr(C)]
pub struct sharplight_transcription_result {
    pub struct_size: u32,
    pub segment_size: u32,
    pub segment_count: usize,
    pub duration_ms: f64,
    pub wait_ms: f64,
    pub total_ms: f64,
    pub text: *const c_char,
    pub language: *const c_char,
    pub segments: *const sharplight_transcription_segment,
}

/// `sharplight_transcription_segment_at`: segments are `segment_size` bytes apart (newer libraries may make them longer).
///
/// # Safety
/// `result` is a live result and `index < segment_count`.
pub unsafe fn sharplight_transcription_segment_at(result: *const sharplight_transcription_result, index: usize) -> *const sharplight_transcription_segment {
    (*result).segments.cast::<u8>().add(index * (*result).segment_size as usize).cast()
}

/// `sharplight_output_allocator` (#1518, docs/c-api.md "Output buffers"): the large arrays of a result go into memory it returns.
pub type sharplight_allocate_callback = Option<unsafe extern "C" fn(user_data: *mut c_void, size: usize, alignment: usize) -> *mut c_void>;

#[repr(C)]
pub struct sharplight_output_allocator {
    pub struct_size: u32,
    pub reserved: u32,
    pub allocate: sharplight_allocate_callback,
    pub user_data: *mut c_void,
}

pub const SHARPLIGHT_EMBED_QUERY: u32 = 1;

#[repr(C)]
pub struct sharplight_embedding_options {
    pub struct_size: u32,
    pub flags: u32,
    pub prompt: *const c_char,
    pub cancellation: *mut sharplight_cancellation,
    pub dimensions: i32,
    pub reserved: u32,
    pub output: *const sharplight_output_allocator,
}

/// The result of `sharplight_model_embed`; one `sharplight_free` releases it (but not `embeddings` when an output allocator placed them).
#[repr(C)]
pub struct sharplight_embedding_result {
    pub struct_size: u32,
    pub dimensions: u32,
    pub count: usize,
    pub total_tokens: u64,
    pub total_ms: f64,
    pub embeddings: *const f32,
    pub token_counts: *const i32,
}

extern "C" {
    pub fn sharplight_abi_version() -> u32;
    pub fn sharplight_version() -> *const c_char;
    pub fn sharplight_status_name(status: sharplight_status) -> *const c_char;
    pub fn sharplight_free(pointer: *mut c_void);
    pub fn sharplight_engine_create(
        options: *const sharplight_engine_options,
        engine: *mut *mut sharplight_engine,
        error: *mut *mut c_char,
    ) -> sharplight_status;
    pub fn sharplight_engine_destroy(engine: *mut sharplight_engine, error: *mut *mut c_char) -> sharplight_status;
    pub fn sharplight_engine_get_restart_required(
        engine: *mut sharplight_engine,
        result: *mut *mut sharplight_restart_required,
        error: *mut *mut c_char,
    ) -> sharplight_status;
    pub fn sharplight_model_create(
        engine: *mut sharplight_engine,
        options: *const sharplight_model_options,
        model: *mut *mut sharplight_model,
        error: *mut *mut c_char,
    ) -> sharplight_status;
    pub fn sharplight_model_load(
        model: *mut sharplight_model,
        options: *const sharplight_load_options,
        error: *mut *mut c_char,
    ) -> sharplight_status;
    pub fn sharplight_model_unload(model: *mut sharplight_model, drain_ms: u32, error: *mut *mut c_char) -> sharplight_status;
    pub fn sharplight_model_destroy(model: *mut sharplight_model, error: *mut *mut c_char) -> sharplight_status;
    pub fn sharplight_cancellation_create(cancellation: *mut *mut sharplight_cancellation, error: *mut *mut c_char) -> sharplight_status;
    pub fn sharplight_cancellation_cancel(cancellation: *mut sharplight_cancellation, error: *mut *mut c_char) -> sharplight_status;
    pub fn sharplight_cancellation_destroy(cancellation: *mut sharplight_cancellation, error: *mut *mut c_char) -> sharplight_status;
    pub fn sharplight_model_chat(
        model: *mut sharplight_model,
        request: *const sharplight_chat_request,
        result: *mut *mut sharplight_chat_result,
        error: *mut *mut c_char,
    ) -> sharplight_status;
    pub fn sharplight_model_transcribe(
        model: *mut sharplight_model,
        samples: *const f32,
        frames: usize,
        sample_rate: u32,
        channels: u32,
        options: *const sharplight_transcription_options,
        result: *mut *mut sharplight_transcription_result,
        error: *mut *mut c_char,
    ) -> sharplight_status;
    pub fn sharplight_live_transcription_start(
        model: *mut sharplight_model,
        options: *const sharplight_live_transcription_options,
        live: *mut *mut sharplight_live_transcription,
        error: *mut *mut c_char,
    ) -> sharplight_status;
    pub fn sharplight_live_transcription_push(
        live: *mut sharplight_live_transcription,
        samples: *const f32,
        frames: usize,
        sample_rate: u32,
        channels: u32,
        error: *mut *mut c_char,
    ) -> sharplight_status;
    pub fn sharplight_live_transcription_finish(live: *mut sharplight_live_transcription, error: *mut *mut c_char) -> sharplight_status;
    pub fn sharplight_model_embed(
        model: *mut sharplight_model,
        texts: *const *const c_char,
        count: usize,
        options: *const sharplight_embedding_options,
        result: *mut *mut sharplight_embedding_result,
        error: *mut *mut c_char,
    ) -> sharplight_status;
}
