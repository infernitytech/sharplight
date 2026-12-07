// The C API (sharplight.h) through koffi: the library lookup, the ABI check, the struct layouts and the functions. Everything above this
// file works with plain JS values; this file is the only one that knows the header.
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import process from 'node:process';
import koffi from 'koffi';

import { SharplightError } from './errors.js';

/** The ABI these bindings are written for (SHARPLIGHT_ABI_VERSION of sharplight.h). */
export const ABI_VERSION = 2;

// The C API's work (model loads, kernel compilation in the .NET runtime) runs on the stack koffi switches to for a call: give it room.
// 16 MiB is koffi's maximum; the memory is reserved per running call and only touched pages are committed (Linux, macOS).
koffi.config({ ...koffi.config(), sync_stack_size: 16 << 20, async_stack_size: 16 << 20 });

const LIBRARY_NAMES = { win32: 'Sharplight.Native.dll', darwin: 'libSharplight.Native.dylib' };
const LIBRARY_NAME = LIBRARY_NAMES[process.platform] ?? 'libSharplight.Native.so';

/**
 * The npm package with this platform's library (#2119, tools/build-packages.js): an optional dependency of `sharplight` that npm installs
 * only where its `os` / `cpu` (and on Linux `libc`: glibc) match. Its `lib/` folder is the C API package's.
 */
export const PLATFORM_PACKAGE = `@sharplight/native-${process.platform}-${process.arch}`;

// ---- Types ----------------------------------------------------------------------------------------------------------------------

const engineHandle = koffi.opaque('sharplight_engine');
const modelHandle = koffi.opaque('sharplight_model');
const cancellationHandle = koffi.opaque('sharplight_cancellation');

export const LogCallback = koffi.proto('void sharplight_log_callback(void *user_data, int32_t level, const char *category, const char *message)');
export const ProgressCallback = koffi.proto('void sharplight_progress_callback(void *user_data, void *progress)');
export const TextCallback = koffi.proto('void sharplight_text_callback(void *user_data, const char *text)');
export const AudioCallback = koffi.proto('void sharplight_audio_callback(void *user_data, void *chunk)');

// Pointers inside argument structs are plain `void *` / `const char *` fields: the code that builds an argument encodes its arrays into
// memory of its own (Arena below), so koffi copies no nested data and nothing moves while an asynchronous call runs.
export const EngineOptions = koffi.struct('sharplight_engine_options', {
  struct_size: 'uint32_t',
  abi_version: 'uint32_t',
  storage_root: 'void *',
  providers: 'void *',
  provider_count: 'size_t',
  log_callback: 'void *',
  log_user_data: 'void *',
  vulkan_library: 'void *',
  vulkan_devices: 'void *',
  vulkan_device_count: 'size_t',
  device_memory_limit: 'uint64_t',
  max_allocation: 'uint64_t',
  feature_toggles: 'void *',
  feature_toggle_count: 'size_t',
  log_level: 'int32_t',
  reserved: 'uint32_t',
});

export const Device = koffi.struct('sharplight_device', {
  struct_size: 'uint32_t',
  kind: 'int32_t',
  id: 'const char *',
  provider: 'const char *',
  name: 'const char *',
  vendor: 'const char *',
  driver: 'const char *',
  uuid: 'const char *',
  total_memory: 'uint64_t',
  free_memory: 'uint64_t',
  free_memory_is_exact: 'int32_t',
  feature_count: 'uint32_t',
  features: 'void *',
});

export const DeviceList = koffi.struct('sharplight_device_list', {
  struct_size: 'uint32_t',
  device_size: 'uint32_t',
  count: 'size_t',
  devices: 'void *',
});

export const RestartRequired = koffi.struct('sharplight_restart_required', {
  struct_size: 'uint32_t',
  restart_required: 'int32_t',
  device_id: 'const char *',
  reason: 'const char *',
  device_count: 'uint32_t',
  reserved: 'uint32_t',
});

export const ModelOptions = koffi.struct('sharplight_model_options', {
  struct_size: 'uint32_t',
  flags: 'uint32_t',
  path: 'void *',
  task: 'void *',
  device: 'void *',
  kv_type: 'void *',
  projector: 'void *',
  kv_tokens: 'int64_t',
  context_length: 'int32_t',
  slots: 'int32_t',
  batch_tokens: 'int32_t',
  reserved: 'uint32_t',
});

export const Fit = koffi.struct('sharplight_fit', {
  struct_size: 'uint32_t',
  verdict: 'int32_t',
  required_bytes: 'uint64_t',
  available_bytes: 'uint64_t',
  free_bytes: 'uint64_t',
  total_bytes: 'uint64_t',
  reserve_bytes: 'uint64_t',
  weight_bytes: 'uint64_t',
  kv_bytes: 'uint64_t',
  activation_bytes: 'uint64_t',
  cpu_share: 'double',
  device_id: 'const char *',
  device_name: 'const char *',
  loads_as_configured: 'int32_t',
  reserved: 'uint32_t',
});

export const Progress = koffi.struct('sharplight_progress', {
  struct_size: 'uint32_t',
  phase: 'int32_t',
  completed: 'uint64_t',
  total: 'uint64_t',
  cached: 'uint64_t',
  device: 'const char *',
});

export const LoadOptions = koffi.struct('sharplight_load_options', {
  struct_size: 'uint32_t',
  flags: 'uint32_t',
  progress: 'void *',
  progress_user_data: 'void *',
  cancellation: 'void *',
});

export const PrecompileOptions = koffi.struct('sharplight_precompile_options', {
  struct_size: 'uint32_t',
  flags: 'uint32_t',
  progress: 'void *',
  progress_user_data: 'void *',
  cancellation: 'void *',
});

export const PrecompileResult = koffi.struct('sharplight_precompile_result', {
  struct_size: 'uint32_t',
  device_count: 'uint32_t',
  kernels: 'uint64_t',
  kernels_compiled: 'uint64_t',
  device_programs: 'uint64_t',
  device_programs_reused: 'int64_t',
  device_code_bytes: 'uint64_t',
  duration_ms: 'uint64_t',
  kernels_ms: 'uint64_t',
  device_stage_ms: 'uint64_t',
  device_id: 'const char *',
});

export const ModelInfo = koffi.struct('sharplight_model_info', {
  struct_size: 'uint32_t',
  state: 'int32_t',
  resident_bytes: 'uint64_t',
  estimated_bytes: 'uint64_t',
  idle_ms: 'uint64_t',
  path: 'const char *',
  device_id: 'const char *',
  error: 'const char *',
  active_requests: 'int32_t',
  reserved: 'uint32_t',
});

export const LoadStatistics = koffi.struct('sharplight_load_statistics', {
  struct_size: 'uint32_t',
  device_count: 'uint32_t',
  reading_ms: 'uint64_t',
  building_ms: 'uint64_t',
  placing_ms: 'uint64_t',
  compiling_ms: 'uint64_t',
  device_compiling_ms: 'uint64_t',
  uploading_ms: 'uint64_t',
  kernels: 'uint64_t',
  kernels_from_cache: 'uint64_t',
  pipelines: 'uint64_t',
  pipelines_from_device_code: 'uint64_t',
  rejected_device_code: 'uint64_t',
  pipeline_ms: 'uint64_t',
  model_artifact_entries: 'uint64_t',
});

export const TaskInfo = koffi.struct('sharplight_task_info', {
  struct_size: 'uint32_t',
  flags: 'uint32_t',
  task: 'const char *',
  model_name: 'const char *',
  architecture: 'const char *',
  dimensions: 'int32_t',
  sample_rate: 'int32_t',
  channels: 'int32_t',
  max_sequence_length: 'int32_t',
  voice_count: 'size_t',
  voices: 'void *',
  language_count: 'size_t',
  languages: 'void *',
  label_count: 'size_t',
  labels: 'void *',
  prompt_count: 'size_t',
  prompt_names: 'void *',
  prompts: 'void *',
  guidance_scale_count: 'size_t',
  guidance_scales: 'void *',
});

export const AudioChunk = koffi.struct('sharplight_audio_chunk', {
  struct_size: 'uint32_t',
  channels: 'uint32_t',
  frames: 'size_t',
  start_ms: 'double',
  samples: 'void *',
  sample_rate: 'uint32_t',
  reserved: 'uint32_t',
});

export const ChatPart = koffi.struct('sharplight_chat_part', {
  type: 'uint32_t',
  channels: 'uint32_t',
  text: 'void *',
  data: 'void *',
  data_size: 'size_t',
  format: 'void *',
  samples: 'void *',
  frames: 'size_t',
  sample_rate: 'uint32_t',
  reserved: 'uint32_t',
});

export const ToolCall = koffi.struct('sharplight_tool_call', {
  id: 'const char *',
  name: 'const char *',
  arguments: 'const char *',
});

// The argument form of a tool call (pointers this side encoded).
export const ToolCallArgument = koffi.struct('sharplight_tool_call_argument', {
  id: 'void *',
  name: 'void *',
  arguments: 'void *',
});

export const ChatMessage = koffi.struct('sharplight_chat_message', {
  role: 'void *',
  content: 'void *',
  parts: 'void *',
  part_count: 'size_t',
  tool_calls: 'void *',
  tool_call_count: 'size_t',
  tool_call_id: 'void *',
  name: 'void *',
  reasoning: 'void *',
});

export const Tool = koffi.struct('sharplight_tool', {
  name: 'void *',
  description: 'void *',
  parameters: 'void *',
  flags: 'uint32_t',
  reserved: 'uint32_t',
});

export const LogitBias = koffi.struct('sharplight_logit_bias', {
  token: 'int32_t',
  bias: 'float',
});

export const ChatRequest = koffi.struct('sharplight_chat_request', {
  struct_size: 'uint32_t',
  flags: 'uint32_t',
  messages: 'void *',
  message_count: 'size_t',
  json_schema: 'void *',
  seed: 'uint64_t',
  cancellation: 'void *',
  on_text: 'void *',
  user_data: 'void *',
  max_tokens: 'int32_t',
  temperature: 'float',
  top_p: 'float',
  top_k: 'int32_t',
  min_p: 'float',
  repetition_penalty: 'float',
  timeout_ms: 'uint32_t',
  message_size: 'uint32_t',
  tools: 'void *',
  tool_count: 'size_t',
  tool_choice: 'uint32_t',
  stop_count: 'uint32_t',
  tool_choice_function: 'void *',
  stop: 'void *',
  presence_penalty: 'float',
  frequency_penalty: 'float',
  logit_bias: 'void *',
  logit_bias_count: 'size_t',
  on_audio: 'void *',
  voice: 'void *',
});

export const ChatResult = koffi.struct('sharplight_chat_result', {
  struct_size: 'uint32_t',
  finish_reason: 'int32_t',
  queue_ms: 'double',
  prefill_ms: 'double',
  decode_ms: 'double',
  total_ms: 'double',
  text: 'const char *',
  reasoning: 'const char *',
  prompt_tokens: 'uint32_t',
  cached_tokens: 'uint32_t',
  generated_tokens: 'uint32_t',
  tool_call_size: 'uint32_t',
  tool_calls: 'void *',
  tool_call_count: 'size_t',
});

export const TranscriptionOptions = koffi.struct('sharplight_transcription_options', {
  struct_size: 'uint32_t',
  flags: 'uint32_t',
  language: 'void *',
  prompt: 'void *',
  cancellation: 'void *',
});

export const TranscriptionSegment = koffi.struct('sharplight_transcription_segment', {
  struct_size: 'uint32_t',
  reserved: 'uint32_t',
  start_ms: 'double',
  end_ms: 'double',
  text: 'const char *',
  language: 'const char *',
  speaker: 'const char *',
});

export const TranscriptionResult = koffi.struct('sharplight_transcription_result', {
  struct_size: 'uint32_t',
  segment_size: 'uint32_t',
  segment_count: 'size_t',
  duration_ms: 'double',
  wait_ms: 'double',
  total_ms: 'double',
  text: 'const char *',
  language: 'const char *',
  segments: 'void *',
});

export const EmbeddingOptions = koffi.struct('sharplight_embedding_options', {
  struct_size: 'uint32_t',
  flags: 'uint32_t',
  prompt: 'void *',
  cancellation: 'void *',
  dimensions: 'int32_t',
  reserved: 'uint32_t',
  output: 'void *',
});

export const EmbeddingResult = koffi.struct('sharplight_embedding_result', {
  struct_size: 'uint32_t',
  dimensions: 'uint32_t',
  count: 'size_t',
  total_tokens: 'uint64_t',
  total_ms: 'double',
  embeddings: 'void *',
  token_counts: 'void *',
});

export const RerankOptions = koffi.struct('sharplight_rerank_options', {
  struct_size: 'uint32_t',
  flags: 'uint32_t',
  instruction: 'void *',
  cancellation: 'void *',
});

export const RerankResult = koffi.struct('sharplight_rerank_result', {
  struct_size: 'uint32_t',
  reserved: 'uint32_t',
  count: 'size_t',
  total_tokens: 'uint64_t',
  total_ms: 'double',
  scores: 'void *',
  logits: 'void *',
  token_counts: 'void *',
});

export const ClassificationOptions = koffi.struct('sharplight_classification_options', {
  struct_size: 'uint32_t',
  flags: 'uint32_t',
  cancellation: 'void *',
  top_k: 'int32_t',
  reserved: 'uint32_t',
});

export const LabelScore = koffi.struct('sharplight_label_score', {
  struct_size: 'uint32_t',
  index: 'int32_t',
  score: 'float',
  logit: 'float',
  label: 'const char *',
});

export const TextClassification = koffi.struct('sharplight_text_classification', {
  struct_size: 'uint32_t',
  label_size: 'uint32_t',
  label_count: 'size_t',
  labels: 'void *',
  token_count: 'int32_t',
  reserved: 'uint32_t',
});

export const ClassificationResult = koffi.struct('sharplight_classification_result', {
  struct_size: 'uint32_t',
  text_size: 'uint32_t',
  text_count: 'size_t',
  total_ms: 'double',
  texts: 'void *',
});

export const SpeechOptions = koffi.struct('sharplight_speech_options', {
  struct_size: 'uint32_t',
  flags: 'uint32_t',
  voice: 'void *',
  language: 'void *',
  instructions: 'void *',
  cancellation: 'void *',
  on_audio: 'void *',
  user_data: 'void *',
  voice_samples: 'void *',
  voice_frames: 'size_t',
  voice_text: 'void *',
  seed: 'uint64_t',
  voice_sample_rate: 'uint32_t',
  voice_channels: 'uint32_t',
  speed: 'float',
  reserved: 'uint32_t',
  output: 'void *',
});

export const SpeechResult = koffi.struct('sharplight_speech_result', {
  struct_size: 'uint32_t',
  channels: 'uint32_t',
  frames: 'size_t',
  duration_ms: 'double',
  total_ms: 'double',
  voice: 'const char *',
  samples: 'void *',
  sample_rate: 'uint32_t',
  reserved: 'uint32_t',
});

/** Every struct of this file by its C name (the struct-size test compares them with sizeof in C). */
export const STRUCTS = {
  sharplight_engine_options: EngineOptions,
  sharplight_device: Device,
  sharplight_device_list: DeviceList,
  sharplight_restart_required: RestartRequired,
  sharplight_model_options: ModelOptions,
  sharplight_fit: Fit,
  sharplight_progress: Progress,
  sharplight_load_options: LoadOptions,
  sharplight_precompile_options: PrecompileOptions,
  sharplight_precompile_result: PrecompileResult,
  sharplight_model_info: ModelInfo,
  sharplight_load_statistics: LoadStatistics,
  sharplight_task_info: TaskInfo,
  sharplight_audio_chunk: AudioChunk,
  sharplight_chat_part: ChatPart,
  sharplight_tool_call: ToolCall,
  sharplight_chat_message: ChatMessage,
  sharplight_tool: Tool,
  sharplight_logit_bias: LogitBias,
  sharplight_chat_request: ChatRequest,
  sharplight_chat_result: ChatResult,
  sharplight_transcription_options: TranscriptionOptions,
  sharplight_transcription_segment: TranscriptionSegment,
  sharplight_transcription_result: TranscriptionResult,
  sharplight_embedding_options: EmbeddingOptions,
  sharplight_embedding_result: EmbeddingResult,
  sharplight_rerank_options: RerankOptions,
  sharplight_rerank_result: RerankResult,
  sharplight_classification_options: ClassificationOptions,
  sharplight_label_score: LabelScore,
  sharplight_text_classification: TextClassification,
  sharplight_classification_result: ClassificationResult,
  sharplight_speech_options: SpeechOptions,
  sharplight_speech_result: SpeechResult,
};

// ---- Functions ------------------------------------------------------------------------------------------------------------------

const PROTOTYPES = {
  sharplight_abi_version: 'uint32_t sharplight_abi_version()',
  sharplight_version: 'const char *sharplight_version()',
  sharplight_status_name: 'const char *sharplight_status_name(int32_t status)',
  sharplight_free: 'void sharplight_free(void *pointer)',
  sharplight_engine_create: 'int32_t sharplight_engine_create(void *options, _Out_ void **engine, _Out_ void **error)',
  sharplight_engine_destroy: 'int32_t sharplight_engine_destroy(void *engine, _Out_ void **error)',
  sharplight_engine_get_devices: 'int32_t sharplight_engine_get_devices(void *engine, _Out_ void **devices, _Out_ void **error)',
  sharplight_engine_select_device: 'int32_t sharplight_engine_select_device(void *engine, void *selection, _Out_ void **device, _Out_ void **error)',
  sharplight_engine_get_restart_required: 'int32_t sharplight_engine_get_restart_required(void *engine, _Out_ void **result, _Out_ void **error)',
  sharplight_engine_plan_fit: 'int32_t sharplight_engine_plan_fit(void *engine, void *options, _Out_ void **fit, _Out_ void **error)',
  sharplight_engine_precompile:
    'int32_t sharplight_engine_precompile(void *engine, void *model, void *options, _Out_ void **result, _Out_ void **error)',
  sharplight_model_create: 'int32_t sharplight_model_create(void *engine, void *options, _Out_ void **model, _Out_ void **error)',
  sharplight_model_load: 'int32_t sharplight_model_load(void *model, void *options, _Out_ void **error)',
  sharplight_model_unload: 'int32_t sharplight_model_unload(void *model, uint32_t drain_ms, _Out_ void **error)',
  sharplight_model_get_info: 'int32_t sharplight_model_get_info(void *model, _Out_ void **info, _Out_ void **error)',
  sharplight_model_get_load_statistics: 'int32_t sharplight_model_get_load_statistics(void *model, _Out_ void **statistics, _Out_ void **error)',
  sharplight_model_get_task_info: 'int32_t sharplight_model_get_task_info(void *model, _Out_ void **info, _Out_ void **error)',
  sharplight_model_destroy: 'int32_t sharplight_model_destroy(void *model, _Out_ void **error)',
  sharplight_cancellation_create: 'int32_t sharplight_cancellation_create(_Out_ void **cancellation, _Out_ void **error)',
  sharplight_cancellation_cancel: 'int32_t sharplight_cancellation_cancel(void *cancellation, _Out_ void **error)',
  sharplight_cancellation_destroy: 'int32_t sharplight_cancellation_destroy(void *cancellation, _Out_ void **error)',
  sharplight_model_chat: 'int32_t sharplight_model_chat(void *model, void *request, _Out_ void **result, _Out_ void **error)',
  sharplight_model_warm_up: 'int32_t sharplight_model_warm_up(void *model, void *prefix, _Out_ void **result, _Out_ void **error)',
  sharplight_model_transcribe:
    'int32_t sharplight_model_transcribe(void *model, void *samples, size_t frames, uint32_t sample_rate, uint32_t channels, void *options, _Out_ void **result, _Out_ void **error)',
  sharplight_model_embed:
    'int32_t sharplight_model_embed(void *model, void *texts, size_t count, void *options, _Out_ void **result, _Out_ void **error)',
  sharplight_model_rerank:
    'int32_t sharplight_model_rerank(void *model, void *query, void *documents, size_t count, void *options, _Out_ void **result, _Out_ void **error)',
  sharplight_model_classify_text:
    'int32_t sharplight_model_classify_text(void *model, void *texts, void *pairs, size_t count, void *options, _Out_ void **result, _Out_ void **error)',
  sharplight_model_synthesize_speech:
    'int32_t sharplight_model_synthesize_speech(void *model, void *text, void *options, _Out_ void **result, _Out_ void **error)',
};

/** Functions of the C API this package does not call yet (they are present in an ABI 2 library: the load checks them too). */
const OTHER_FUNCTIONS = [
  'sharplight_live_transcription_start',
  'sharplight_live_transcription_push',
  'sharplight_live_transcription_finish',
  'sharplight_speech_conversation_start',
  'sharplight_speech_conversation_push',
  'sharplight_speech_conversation_finish',
  'sharplight_model_generate_image',
  'sharplight_model_embed_multi_vector',
  'sharplight_model_embed_sparse',
  'sharplight_model_classify_zero_shot',
  'sharplight_model_classify_tokens',
  'sharplight_model_extract_entities',
  'sharplight_model_score_spans',
  'sharplight_model_decide',
];

let loaded = null;
let requestedPath = null;

/**
 * Names the library (the file or its folder) before the first call that needs it. Later calls fail once it is loaded from elsewhere
 * (the C API cannot be unloaded).
 */
export function loadLibrary(file) {
  const resolved = resolveCandidate(path.resolve(String(file)));
  if (loaded !== null) {
    if (loaded.path !== resolved) {
      throw new SharplightError('invalid_state', `the library is loaded from ${loaded.path} already`);
    }
    return loaded.path;
  }
  requestedPath = resolved;
  return api().path;
}

function resolveCandidate(candidate) {
  try {
    if (fs.statSync(candidate).isDirectory()) {
      return path.join(candidate, LIBRARY_NAME);
    }
  } catch {
    // Not there: the load reports it.
  }
  return candidate;
}

function candidates() {
  if (requestedPath !== null) {
    return [requestedPath];
  }
  const list = [];
  const fromEnvironment = process.env.SHARPLIGHT_LIBRARY;
  if (fromEnvironment) {
    return [resolveCandidate(path.resolve(fromEnvironment))];
  }
  const nextToExecutable = path.join(path.dirname(process.execPath), LIBRARY_NAME);
  if (fs.existsSync(nextToExecutable)) {
    list.push(nextToExecutable);
  }
  const nextToScript = process.argv[1] ? path.join(path.dirname(path.resolve(process.argv[1])), LIBRARY_NAME) : null;
  if (nextToScript && fs.existsSync(nextToScript)) {
    list.push(nextToScript);
  }
  const fromPackage = platformPackageLibrary();
  if (fromPackage !== null) {
    list.push(fromPackage);
  }
  list.push(LIBRARY_NAME); // the system's search path
  return list;
}

/** The library of PLATFORM_PACKAGE when it is installed, else null (createRequire resolves it on Node.js, Bun and Deno alike). */
export function platformPackageLibrary() {
  let manifest;
  try {
    manifest = createRequire(import.meta.url).resolve(`${PLATFORM_PACKAGE}/package.json`);
  } catch {
    return null;
  }
  const library = path.join(path.dirname(manifest), 'lib', LIBRARY_NAME);
  return fs.existsSync(library) ? library : null;
}

/** The path the library was loaded from, or null before the first call that needed it. */
export function libraryPath() {
  return loaded === null ? null : loaded.path;
}

/** The loaded library: `{ path, fn }` with every function of PROTOTYPES in `fn`. Loads it on first use. */
export function api() {
  if (loaded !== null) {
    return loaded;
  }
  const errors = [];
  for (const candidate of candidates()) {
    let library;
    try {
      library = koffi.load(candidate);
    } catch (error) {
      errors.push(`${candidate}: ${error.message}`);
      continue;
    }
    const fn = {};
    for (const [name, prototype] of Object.entries(PROTOTYPES)) {
      try {
        fn[name] = library.func(prototype);
      } catch (error) {
        throw new SharplightError('abi_mismatch', `${candidate} has no ${name} (${error.message}): not a Sharplight C API library`);
      }
    }
    const abi = fn.sharplight_abi_version();
    if (abi !== ABI_VERSION) {
      throw new SharplightError('abi_mismatch', `${candidate} has ABI ${abi}; these bindings need ABI ${ABI_VERSION}`);
    }
    for (const name of OTHER_FUNCTIONS) {
      try {
        library.func(`void ${name}()`);
      } catch {
        throw new SharplightError('abi_mismatch', `${candidate} has no ${name}: not an ABI ${ABI_VERSION} Sharplight library`);
      }
    }
    loaded = { path: candidate, fn };
    return loaded;
  }
  throw new SharplightError(
    'file',
    `the Sharplight library (${LIBRARY_NAME}) was not found; install ${PLATFORM_PACKAGE} (an optional dependency of sharplight), ` +
      `set SHARPLIGHT_LIBRARY to it or its folder, or call loadLibrary() ` +
      `(docs: bindings/node/README.md, "The library"). Tried: ${errors.join('; ')}`,
  );
}

/** Whether the library can be loaded (tests skip without it). */
export function libraryAvailable() {
  try {
    api();
    return true;
  } catch {
    return false;
  }
}

// ---- Calls and results ----------------------------------------------------------------------------------------------------------

const STATUS_NAMES = [
  'ok',
  'invalid_argument',
  'abi_mismatch',
  'invalid_state',
  'file',
  'model_unsupported',
  'out_of_memory',
  'device_lost',
  'cancelled',
  'internal',
];

/** The name of a status number ("invalid_argument", ...). */
export function statusName(status) {
  return STATUS_NAMES[status] ?? 'internal';
}

function takeError(fn, status, errorOut) {
  const pointer = errorOut[0];
  let message = statusName(status);
  if (pointer) {
    message = koffi.decode(pointer, 'char', -1) || message;
    fn.sharplight_free(pointer);
  }
  return new SharplightError(statusName(status), message);
}

/**
 * Calls `name` synchronously with `args` followed by the out parameters (`outs` of them, then the error); returns the out values or
 * throws a SharplightError. Only for calls that return at once (no callbacks, no waiting for other threads).
 */
export function callSync(name, args, outs = 0) {
  const { fn } = api();
  const out = Array.from({ length: outs }, () => [null]);
  const error = [null];
  const status = fn[name](...args, ...out, error);
  if (status !== 0) {
    throw takeError(fn, status, error);
  }
  return out.map((value) => value[0]);
}

/**
 * Calls `name` on a worker thread (koffi's asynchronous call): the event loop keeps running, so callbacks of the call (they come on
 * that thread and are relayed to the main thread) can run. Resolves to the out values.
 */
export function callAsync(name, args, outs = 0) {
  const { fn } = api();
  const out = Array.from({ length: outs }, () => [null]);
  const error = [null];
  return new Promise((resolve, reject) => {
    fn[name].async(...args, ...out, error, (failure, status) => {
      if (failure) {
        reject(failure);
      } else if (status !== 0) {
        reject(takeError(fn, status, error));
      } else {
        resolve(out.map((value) => value[0]));
      }
    });
  });
}

/** Releases what the API returned. */
export function free(pointer) {
  if (pointer) {
    api().fn.sharplight_free(pointer);
  }
}

/** The library's version with its commit, e.g. "0.6.0-alpha+a1b2c3d4e5". */
export function version() {
  return api().fn.sharplight_version();
}

/** The library's ABI version. */
export function abiVersion() {
  return api().fn.sharplight_abi_version();
}

/**
 * Reads a result struct at `pointer`: every field the library wrote (below its struct_size; a field beyond it, from an older library,
 * reads as undefined). `size` is the struct size to honour when the struct has no struct_size of its own (array elements: the stride).
 */
export function read(pointer, type, size = undefined) {
  const limit = size ?? koffi.decode(pointer, 'uint32_t');
  const value = {};
  for (const [name, member] of Object.entries(type.members)) {
    if (member.offset + member.type.size <= limit) {
      value[name] = koffi.decode(pointer, member.offset, member.type);
    }
  }
  return value;
}

/** Element `index` of a strided array. */
export function at(base, stride, index) {
  return base + BigInt(stride) * BigInt(index);
}

/** `count` C strings of a `const char *const *` array. */
export function strings(pointer, count) {
  const n = Number(count ?? 0);
  if (!pointer || n === 0) {
    return [];
  }
  return koffi.decode(pointer, 'const char *', n);
}

/** A copy of `count` values of a numeric array as the typed array `Type` (Float32Array, Int32Array, ...). */
export function copyArray(pointer, count, Type) {
  const n = Number(count ?? 0);
  if (!pointer || n === 0) {
    return new Type(0);
  }
  return new Type(koffi.view(pointer, n * Type.BYTES_PER_ELEMENT).slice(0));
}

/** A number from a uint64 field (exact below 2^53, which every byte count and millisecond is). */
export function num(value) {
  return typeof value === 'bigint' ? Number(value) : (value ?? 0);
}

/**
 * Memory for one call's arguments: strings, arrays and structs encoded into zeroed Node buffers (their memory never moves) that stay
 * reachable until the call returned and `release()` ran; the callbacks registered for the call are unregistered then.
 */
export class Arena {
  #buffers = [];
  #callbacks = [];

  /** The address of `bytes` of new zeroed memory. */
  alloc(bytes) {
    const buffer = Buffer.alloc(Math.max(8, bytes));
    this.#buffers.push(buffer);
    return koffi.address(buffer);
  }

  #buffer(bytes) {
    const buffer = Buffer.alloc(Math.max(8, bytes));
    this.#buffers.push(buffer);
    return buffer;
  }

  /** A NUL-terminated UTF-8 copy of `text`; null for null / undefined. A string with a NUL is an invalid argument. */
  str(text, what = 'a string') {
    if (text === null || text === undefined) {
      return null;
    }
    const value = String(text);
    if (value.includes('\0')) {
      throw new SharplightError('invalid_argument', `${what} contains a NUL character`);
    }
    const bytes = Buffer.byteLength(value, 'utf8');
    const buffer = this.#buffer(bytes + 1);
    buffer.write(value, 0, 'utf8');
    return koffi.address(buffer);
  }

  /** A `const char *const *` array of `list`; null for an empty list. */
  strs(list, what = 'a string') {
    if (!list || list.length === 0) {
      return null;
    }
    const buffer = this.#buffer(8 * list.length);
    list.forEach((item, index) => buffer.writeBigUInt64LE(this.str(item, what) ?? 0n, 8 * index));
    return koffi.address(buffer);
  }

  /** A copy of a typed array or Buffer (bytes as they are); null for none or an empty one. */
  bytes(view) {
    if (!view || view.byteLength === 0) {
      return null;
    }
    const buffer = this.#buffer(view.byteLength);
    buffer.set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
    return koffi.address(buffer);
  }

  /** A struct `type` with `value` (missing fields 0 / NULL) at a new address. */
  struct(type, value) {
    const pointer = this.alloc(type.size);
    koffi.encode(pointer, type, withDefaults(type, value));
    return pointer;
  }

  /** An array of structs `type` with `values`; null for none. */
  structs(type, values) {
    if (!values || values.length === 0) {
      return null;
    }
    const pointer = this.alloc(type.size * values.length);
    values.forEach((value, index) => koffi.encode(pointer, index * type.size, type, withDefaults(type, value)));
    return pointer;
  }

  /** Registers `callback` as a C function pointer of `proto` until release. */
  callback(callback, proto) {
    const pointer = koffi.register(callback, koffi.pointer(proto));
    this.#callbacks.push(pointer);
    return pointer;
  }

  /** Frees the memory and unregisters the callbacks. Call it only once the C call has returned. */
  release() {
    for (const pointer of this.#callbacks) {
      koffi.unregister(pointer);
    }
    this.#callbacks = [];
    this.#buffers = [];
  }
}

function withDefaults(type, value) {
  const full = {};
  for (const [name, member] of Object.entries(type.members)) {
    const given = value[name];
    if (given !== undefined && given !== null) {
      full[name] = given;
    } else {
      full[name] = member.type.primitive === 'Pointer' || member.type.primitive === 'String' ? null : isBig(member.type) ? 0n : 0;
    }
  }
  return full;
}

function isBig(type) {
  return type.size === 8 && (type.name.includes('64') || type.name === 'size_t');
}

export { koffi };
