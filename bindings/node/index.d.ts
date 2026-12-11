/// <reference types="node" />
// Types of the `sharplight` package (bindings/node). The guide is README.md; docs/c-api.md is the contract of every call.

/** A C API status name. */
export type Status =
  | 'invalid_argument'
  | 'abi_mismatch'
  | 'invalid_state'
  | 'file'
  | 'model_unsupported'
  | 'out_of_memory'
  | 'device_lost'
  | 'cancelled'
  | 'internal';

/** A failed call; `name` is "AbortError" for status "cancelled". */
export class SharplightError extends Error {
  constructor(status: Status, message: string, options?: ErrorOptions);
  readonly status: Status;
}

/** The ABI these bindings are written for. */
export const ABI_VERSION: number;
/** The loaded library's ABI version (loads the library). */
export function abiVersion(): number;
/** The library's version with its commit, e.g. "0.6.0-alpha+a1b2c3d4e5" (loads the library). */
export function version(): string;
/** Names the library file or its folder; call it before anything else. Returns the path it loaded. */
export function loadLibrary(path: string): string;
/** Whether the library can be found and loaded. */
export function libraryAvailable(): boolean;
/** The path the library was loaded from; null before the first call that loaded it. */
export function libraryPath(): string | null;
/** The npm package with this platform's library, e.g. "@sharplight/native-linux-x64" (an optional dependency of sharplight). */
export const PLATFORM_PACKAGE: string;
/** `sharplight/node` in the user's cache folder, or SHARPLIGHT_NODE_STORAGE. */
export function defaultStorageRoot(): string;

export type LogLevel = 'trace' | 'debug' | 'info' | 'warning' | 'error';
export type DeviceKind = 'other' | 'cpu' | 'integrated_gpu' | 'discrete_gpu' | 'virtual_gpu';
export type FitVerdict = 'fits' | 'fits_after_unloading' | 'needs_offload' | 'does_not_fit';
export type Phase = 'reading' | 'building' | 'placing' | 'kernels' | 'device_stage' | 'weights' | 'ready';
export type ModelState = 'unloaded' | 'loading' | 'loaded' | 'unloading' | 'failed';
export type FinishReason = 'stop' | 'length' | 'timeout' | 'tool_calls';

export interface EngineOptions {
  /** Folder for configuration and compiled kernels (created when missing); default defaultStorageRoot(). */
  storageRoot?: string;
  /** Providers to register, in order ("cuda", "vulkan", "metal", "cpu"); default all. */
  providers?: string[];
  /** The lowest level reported; default "info". */
  logLevel?: LogLevel;
  /** Receives log messages instead of stderr, on the main thread, until the engine is closed. */
  onLog?: (level: LogLevel, category: string, message: string) => void;
  /** Process-wide: the Vulkan library to load (macOS, Android). */
  vulkanLibrary?: string;
  /** Process-wide: Vulkan enumeration indices of the devices to list. */
  vulkanDevices?: number[];
  /** Process-wide: bytes each device may hold; 0 = all. */
  deviceMemoryLimit?: number | bigint;
  /** Process-wide: the largest single device allocation in bytes; 0 = the driver's. */
  maxAllocation?: number | bigint;
  /** Process-wide feature toggles, "NAME=VALUE" each. */
  featureToggles?: string[];
}

export interface Device {
  id: string;
  provider: string;
  name: string;
  kind: DeviceKind;
  vendor: string;
  driver: string;
  uuid: string | null;
  totalMemory: number;
  freeMemory: number;
  freeMemoryIsExact: boolean;
  features: string[];
  /** Provider-specific details by name (#2395), e.g. the CPU device's `native_cpu_library` ("loaded" or why not); {} with an older library. */
  capabilities: Record<string, string>;
}

export interface RestartRequired {
  restartRequired: boolean;
  deviceId: string | null;
  reason: string | null;
  deviceCount: number;
}

export interface ModelOptions {
  /** The model file (.gguf, .slm). */
  path: string;
  /** "chat" (default), "speech-recognition", "text-embedding", "text-reranking", "text-classification", "speech-synthesis", ... */
  task?: string;
  /** A device selection; default "auto". */
  device?: string;
  /** KV cache type ("f16", "bf16", "q8_0", ...); default the model's. */
  kvType?: string;
  /** Vision projector / speech model file next to the model; default the one found next to it. */
  projector?: string;
  /** KV budget of a batching engine (the open sequential engine ignores it); 0 = every slot's full context. */
  kvTokens?: number;
  /** Tokens per sequence; 0 = 4096. */
  contextLength?: number;
  /** Concurrent requests (independent sessions, the rest queued; fixed at load); 0 = 1. */
  slots?: number;
  /** Prompt tokens per step; 0 = automatic. */
  batchTokens?: number;
  /**
   * Vision chat models: the most tokens one image becomes, the bound the vision encoder is compiled for (fixed at load); 0 = the model's
   * own budget (at most 1,024).
   */
  imageTokens?: number;
  /** Vision chat models: the budget of image parts without `detail` / `maxTokens`, within the bound; 0 = the bound. */
  defaultImageTokens?: number;
  /** Layers that do not fit the device run on the CPU. */
  cpuOffload?: boolean;
}

export interface Progress {
  phase: Phase;
  completed: number;
  total: number;
  cached: number;
  device: string | null;
}

export interface LoadOptions {
  onProgress?: (progress: Progress) => void;
  signal?: AbortSignal;
}

export interface PrecompileOptions extends LoadOptions {
  /** Store into the model's .slm package instead of the engine's artifact store. */
  intoPackage?: boolean;
}

export interface Fit {
  verdict: FitVerdict;
  requiredBytes: number;
  availableBytes: number;
  freeBytes: number;
  totalBytes: number;
  reserveBytes: number;
  weightBytes: number;
  kvBytes: number;
  activationBytes: number;
  cpuShare: number;
  deviceId: string | null;
  deviceName: string | null;
  loadsAsConfigured: boolean;
}

export interface PrecompileResult {
  deviceCount: number;
  kernels: number;
  kernelsCompiled: number;
  devicePrograms: number;
  /** -1 = unknown (the driver keeps its own cache). */
  deviceProgramsReused: number;
  deviceCodeBytes: number;
  durationMs: number;
  kernelsMs: number;
  deviceStageMs: number;
  deviceId: string | null;
}

export class Engine {
  private constructor();
  static create(options?: EngineOptions): Promise<Engine>;
  devices(): Promise<Device[]>;
  selectDevice(selection?: string): Promise<Device>;
  restartRequired(): Promise<RestartRequired>;
  planFit(options: string | ModelOptions): Promise<Fit>;
  precompile(options: string | ModelOptions, precompile?: PrecompileOptions): Promise<PrecompileResult>;
  createModel(options: string | ModelOptions): Promise<Model>;
  loadModel(options: string | (ModelOptions & LoadOptions)): Promise<Model>;
  close(): Promise<void>;
  [Symbol.asyncDispose](): Promise<void>;
}

export interface ModelInfo {
  state: ModelState;
  residentBytes: number;
  estimatedBytes: number;
  idleMs: number;
  path: string | null;
  deviceId: string | null;
  error: string | null;
  activeRequests: number;
}

export interface LoadStatistics {
  deviceCount: number;
  readingMs: number;
  buildingMs: number;
  placingMs: number;
  compilingMs: number;
  deviceCompilingMs: number;
  uploadingMs: number;
  kernels: number;
  kernelsFromCache: number;
  pipelines: number;
  pipelinesFromDeviceCode: number;
  rejectedDeviceCode: number;
  pipelineMs: number;
  modelArtifactEntries: number;
}

export interface TaskInfo {
  task: string;
  modelName: string;
  architecture: string;
  dimensions: number;
  sampleRate: number;
  channels: number;
  maxSequenceLength: number;
  voices: string[];
  languages: string[];
  labels: string[];
  /** Text embedding: prompt name → the text it prepends. */
  prompts: Record<string, string>;
  guidanceScales: number[];
  detectsLanguage: boolean;
  requiresLanguage: boolean;
  translates: boolean;
  scoresImages: boolean;
}

/** Interleaved float samples (-1..1). */
export interface Audio {
  samples: Float32Array;
  sampleRate: number;
  channels: number;
}

export type Part =
  | string
  | { type: 'text'; text: string }
  /**
   * `detail`: the image's token budget level ('auto', the default: the model's; 'low': a quick look, 256 tokens; 'high': the model's
   * bound). `maxTokens`: the most tokens the image becomes (larger images are scaled down); wins over `detail`.
   */
  | {
      type: 'image';
      data?: Uint8Array | ArrayBuffer | string;
      path?: string;
      format?: string;
      detail?: 'auto' | 'low' | 'high';
      maxTokens?: number;
    }
  | { type: 'audio'; data?: Uint8Array | ArrayBuffer | string; path?: string; format?: string }
  | { type: 'audio'; samples: Float32Array | number[]; sampleRate: number; channels?: number }
  /**
   * Decoded frames of one size in display order, sampled the way the model expects them (Qwen2.5-VL / Omni: 2 per second), at `fps`;
   * optionally the audio track (heard by models that take audio in video unless `noAudio`).
   */
  | { type: 'video'; frames: Image[]; fps: number; audio?: AudioInput; noAudio?: boolean };

export interface ToolCall {
  id: string;
  name: string;
  /** A JSON object (a string as the model wrote it; an object is serialized when replayed). */
  arguments: string;
}

export interface Message {
  role: 'system' | 'user' | 'assistant' | 'tool' | (string & {});
  content?: string | Part[] | null;
  toolCalls?: Array<{ id?: string; name: string; arguments?: string | object }>;
  toolCallId?: string;
  name?: string;
  reasoning?: string;
}

export interface Tool {
  name: string;
  description?: string;
  /** JSON schema of the arguments (an object or its JSON text). */
  parameters?: object | string;
  /** Enforce the call syntax and parameters even when the model may answer instead. */
  strict?: boolean;
}

export interface AudioChunk {
  samples: Float32Array;
  channels: number;
  sampleRate: number;
  frames: number;
  startMs: number;
}

export interface ChatOptions {
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  minP?: number;
  repetitionPenalty?: number;
  presencePenalty?: number;
  frequencyPenalty?: number;
  /** Reproducible sampling. */
  seed?: number | bigint;
  stop?: string | string[];
  timeoutMs?: number;
  /** A JSON schema the answer must match (an object or its JSON text). */
  jsonSchema?: object | string;
  /** Without jsonSchema: any JSON object. */
  jsonObject?: boolean;
  /** false: do not append the JSON instruction to the system prompt. */
  schemaHint?: boolean;
  /** Let a reasoning model think; its reasoning goes to `reasoning`. */
  thinking?: boolean;
  tools?: Tool[];
  toolChoice?: 'auto' | 'none' | 'required' | { name: string };
  /** token id → bias, or a list of { token, bias }. */
  logitBias?: Record<number, number> | Array<{ token: number; bias: number }>;
  onText?: (piece: string) => void;
  /** A spoken answer in the model's own voice (MiniCPM-o, Qwen2.5-Omni). */
  onAudio?: (chunk: AudioChunk) => void;
  voice?: string;
  signal?: AbortSignal;
}

export interface ChatResult {
  text: string;
  reasoning: string | null;
  finishReason: FinishReason;
  promptTokens: number;
  cachedTokens: number;
  generatedTokens: number;
  queueMs: number;
  prefillMs: number;
  decodeMs: number;
  totalMs: number;
  toolCalls: ToolCall[];
}

/** A streamed answer: iterate the pieces; `result` is the whole answer. Leaving the loop early cancels the request. */
export class ChatStream implements AsyncIterable<string> {
  private constructor();
  readonly result: Promise<ChatResult>;
  cancel(): void;
  [Symbol.asyncIterator](): AsyncIterator<string>;
}

export interface TranscriptionOptions {
  /** ISO 639-1; default detected. */
  language?: string;
  prompt?: string;
  /** Translate into English (models that can). */
  translate?: boolean;
  signal?: AbortSignal;
}

export interface TranscriptionSegment {
  startMs: number;
  endMs: number;
  text: string;
  language: string | null;
  speaker: string | null;
}

export interface TranscriptionResult {
  text: string;
  language: string | null;
  durationMs: number;
  waitMs: number;
  totalMs: number;
  segments: TranscriptionSegment[];
}

export interface EmbeddingOptions {
  query?: boolean;
  document?: boolean;
  /** One of the model's prompt names (taskInfo().prompts). */
  prompt?: string;
  /** Keep the first n dimensions (Matryoshka models). */
  dimensions?: number;
  /** false: a text longer than the model's sequence length is an error. Default true. */
  truncate?: boolean;
  /** Where the values go (count * dimensions float32); the embeddings are then views of it. */
  output?: OutputTarget;
  signal?: AbortSignal;
}

export interface EmbeddingResult {
  dimensions: number;
  /** One per text, views of one buffer. */
  embeddings: Float32Array[];
  tokenCounts: number[];
  totalTokens: number;
  totalMs: number;
}

export interface RerankOptions {
  instruction?: string;
  truncate?: boolean;
  signal?: AbortSignal;
}

export interface RerankResult {
  /** 0..1 per document, in the order of the documents. */
  scores: number[];
  logits: number[];
  tokenCounts: number[];
  /** Document indices, most relevant first. */
  ranking: number[];
  totalTokens: number;
  totalMs: number;
}

export interface ClassificationOptions {
  /** Sentence-pair models: text i and pairs[i] are one input. */
  pairs?: string[];
  /** The best k labels per text; 0 = all. */
  topK?: number;
  truncate?: boolean;
  signal?: AbortSignal;
}

export interface LabelScore {
  label: string;
  index: number;
  score: number;
  logit: number;
}

export interface ClassificationResult {
  texts: Array<{ labels: LabelScore[]; tokenCount: number }>;
  totalMs: number;
}

export interface SpeechOptions {
  voice?: string;
  language?: string;
  instructions?: string;
  /** 0.25..4; default 1. */
  speed?: number;
  seed?: number | bigint;
  /** A recording to clone the voice of, and optionally what is said in it. */
  reference?: Audio & { text?: string };
  onAudio?: (chunk: AudioChunk) => void;
  /** Where the samples go (frames * channels float32); `samples` is then a view of it. */
  output?: OutputTarget;
  signal?: AbortSignal;
}

export interface SpeechResult extends Audio {
  frames: number;
  durationMs: number;
  totalMs: number;
  voice: string | null;
}

/** Pixel formats of images: 8 bits per channel, interleaved (bytes per pixel 3, 4, 4, 1). */
export type PixelFormat = 'rgb' | 'rgba' | 'bgra' | 'gray';

/** An image, top row first: `height` rows of `stride` bytes (0 / missing = width * bytes per pixel). */
export interface Image {
  width: number;
  height: number;
  /** Default "rgb". Canvas ImageData is { width, height, data } in "rgba". */
  format?: PixelFormat;
  stride?: number;
  pixels: Uint8Array | Uint8ClampedArray | Buffer | ArrayBuffer;
}

/** An image of a result (pixels a view of the memory the engine wrote, or a copy). */
export interface ResultImage {
  width: number;
  height: number;
  format: PixelFormat;
  stride: number;
  pixels: Uint8Array;
}

/**
 * Output buffers (docs/c-api.md, "Output buffers"): where the result's large array(s) go. A typed array / Buffer / ArrayBuffer takes
 * one array (it must be large enough and aligned); a function gets each array's byte size and alignment and returns the memory for it.
 * The result's arrays are then views of that memory.
 */
export type OutputTarget = ArrayBufferView | ArrayBuffer | ((bytes: number, alignment: number) => ArrayBufferView | ArrayBuffer);

/** Audio arguments: interleaved float samples with their rate (channels default 1); readWav gives one. */
export interface AudioInput {
  samples: Float32Array | number[];
  sampleRate: number;
  channels?: number;
}

export interface LiveTranscriptionOptions {
  /** ISO 639-1; default detected. */
  language?: string;
  /** Words or spelling to prefer (models with prompts, e.g. Whisper). */
  prompt?: string;
  /** Translate into English (models that can). */
  translate?: boolean;
  /** false: only final updates. Default true. */
  partials?: boolean;
  /** New audio that triggers the next update, 100..30000 ms; default 1000. */
  updateIntervalMs?: number;
  /** The longest unconfirmed audio decoded at once, 1000..600000 ms; default 24000. */
  maxPendingAudioMs?: number;
  /** Consecutive decodes that must agree on a word to confirm it, 1..10; default 2. */
  agreementPasses?: number;
  /** Receives the updates (main thread; the engine waits for it, so return quickly). An exception cancels the session; finish() rejects with it. */
  onUpdate?: (update: TranscriptUpdate) => void;
  /** Cancels the session (finish() then rejects with status "cancelled"). */
  signal?: AbortSignal;
}

/** One update: the transcript so far is every final text followed by the latest partial text. */
export interface TranscriptUpdate {
  /** "final": newly confirmed text, never changes; "partial": the whole unconfirmed text after the last final text. */
  kind: 'partial' | 'final';
  /** Keeps the leading space that separates it from what precedes it; a partial text may be "". */
  text: string;
  startMs: number;
  endMs: number;
  /** The audio received when the update was made (latency: receivedMs - endMs). */
  receivedMs: number;
  language: string | null;
}

/** Shared by live transcriptions and conversations. */
declare class AudioSession<Event> implements AsyncIterable<Event> {
  protected constructor();
  /** Pushes audio (any rate and channel count); resolves once the engine took its copy. Pushes run in order, also without awaiting each. */
  push(audio: AudioInput): Promise<void>;
  /** Stops the session soon; finish() then rejects with status "cancelled". */
  cancel(): void;
  /** Whether finish() was called. */
  readonly finished: boolean;
  /** The events delivered and not iterated yet (sessions without callbacks). */
  poll(): Event[];
  /** The events of a session started without callbacks; ends once finish() returned. */
  [Symbol.asyncIterator](): AsyncIterator<Event>;
  [Symbol.asyncDispose](): Promise<void>;
}

/** A live transcription: audio pushed as it arrives, text coming back while it runs. */
export class LiveTranscription extends AudioSession<TranscriptUpdate> {
  /** Ends the input, waits for the last (final) updates and releases the session; resolves to the whole transcript. */
  finish(): Promise<string>;
  /** Every final text followed by the latest partial text. */
  readonly text: string;
  /** The confirmed part of the transcript. */
  readonly finalText: string;
}

export interface ConversationOptions {
  /** One of the model's voices (Qwen2.5-Omni: "Chelsie", "Ethan"). */
  voice?: string;
  /** Reproducible sampling. */
  seed?: number | bigint;
  /** Full-duplex models: how long to keep listening to silence after the input ended, up to 600000 ms; default 5000. */
  listenAfterMs?: number;
  /** false: stop when the input ends. */
  listenAfter?: boolean;
  /** Full-duplex models: codec frames per audio chunk (Moshi: 80 ms each), 1..1000; default 4. */
  chunkFrames?: number;
  /** Sampling (any of them set: all apply, the unset ones at Moshi's defaults audio 0.8 / 250, text 0.7 / 25); else the model's own. */
  audioTemperature?: number;
  audioTopK?: number;
  audioTopP?: number;
  textTemperature?: number;
  textTopK?: number;
  textTopP?: number;
  /** The reply's text pieces (main thread; return quickly). An exception cancels the session; finish() rejects with it. */
  onText?: (text: ConversationText) => void;
  /** The reply's audio (startMs from the start of the conversation). */
  onAudio?: (chunk: AudioChunk) => void;
  signal?: AbortSignal;
}

export interface ConversationText {
  type: 'text';
  /** With its leading space when it starts a word. */
  text: string;
  /** From the start of the conversation. */
  timeMs: number;
}

export type ConversationEvent = ConversationText | ({ type: 'audio' } & AudioChunk);

/** A spoken conversation: the user's audio pushed as it arrives, the model's spoken reply and its text coming back. */
export class SpeechConversation extends AudioSession<ConversationEvent> {
  /** Ends the input, waits until the reply is delivered and releases the session. */
  finish(): Promise<void>;
  /** The text the model has spoken so far. */
  readonly text: string;
}

export interface MultiVectorOptions {
  /** ColBERT's query markers and lengths. */
  query?: boolean;
  /** ColBERT's document markers and lengths. */
  document?: boolean;
  truncate?: boolean;
  /** Where the vectors go (the result's `vectors` then views that memory). */
  output?: OutputTarget;
  signal?: AbortSignal;
}

export interface MultiVectorText {
  /** Vectors (one per token). */
  rows: number;
  /** `rows * dimensions` floats, row-major (a view of the result's `vectors`). */
  vectors: Float32Array;
  /** The token id of each row, -1 where the model does not report it. */
  tokenIds: Int32Array;
  tokenCount: number;
}

export interface MultiVectorResult {
  dimensions: number;
  count: number;
  /** `count + 1` row offsets: text i is rows offsets[i] .. offsets[i + 1] - 1 of `vectors`. */
  offsets: number[];
  /** Every row, row-major: `offsets[count] * dimensions` floats. */
  vectors: Float32Array;
  tokenIds: Int32Array;
  tokenCounts: number[];
  texts: MultiVectorText[];
  totalTokens: number;
  totalMs: number;
}

export interface SparseEmbeddingOptions {
  query?: boolean;
  document?: boolean;
  truncate?: boolean;
  /** Keep the n largest weights per text; 0 = every non-zero weight. */
  maxEntries?: number;
  signal?: AbortSignal;
}

export interface SparseVector {
  /** Vocabulary ids, ascending. */
  indices: Int32Array;
  /** The non-zero weights of `indices`. */
  weights: Float32Array;
  tokenCount: number;
}

export interface SparseEmbeddingResult {
  /** The range of the indices. */
  vocabularySize: number;
  vectors: SparseVector[];
  totalTokens: number;
  totalMs: number;
}

export interface ZeroShotOptions {
  /** "{}" stands for the label; default "This example is {}.". */
  hypothesisTemplate?: string;
  /** Score each label on its own instead of a softmax over the labels. */
  multiLabel?: boolean;
  truncate?: boolean;
  signal?: AbortSignal;
}

export type Aggregation = 'default' | 'none' | 'simple' | 'first' | 'average' | 'max';

export interface TokenClassificationOptions {
  /** Default 'simple'; 'none' gives one entry per token with its tag (B-PER). */
  aggregation?: Aggregation;
  /** Labels left out of the result; default ['O'], [] keeps everything. */
  ignoreLabels?: string[];
  signal?: AbortSignal;
}

export interface EntityOptions {
  /** Spans whose probability is not above it are dropped, 0..1; 0 = 0.5. */
  threshold?: number;
  /** A span may lie inside a kept one. */
  nested?: boolean;
  /** One span may be kept with several types. */
  multiLabel?: boolean;
  signal?: AbortSignal;
}

export interface Entity {
  label: string;
  /** The covered text: `input.slice(start, end)`. */
  text: string;
  /** UTF-16 offsets into the input string. */
  start: number;
  end: number;
  score: number;
  /** Token classification: the position of the (first) token; -1 for entity extraction. */
  tokenIndex: number;
}

export interface EntityResult {
  /** One per input text, in order. */
  texts: Array<{ entities: Entity[]; tokenCount: number }>;
  totalMs: number;
}

export type SegmentRole = 'text' | 'question' | 'option' | 'media';
export type QuestionKind = 'choice' | 'binary' | 'score';

/** A prompt piece: plain text, `[text, role?, kind?]` or `{ text, role?, kind? }`. */
export type PromptSegment =
  string | [text: string, role?: SegmentRole, kind?: QuestionKind] | { text: string; role?: SegmentRole; kind?: QuestionKind };

export interface SpanScoringOptions {
  /** Fill the 'media' placeholders (models that score images). */
  images?: Image[];
  /** false keeps special-token text plain. Default true. */
  specialTokens?: boolean;
  signal?: AbortSignal;
}

export interface SpanScoringResult {
  /** Raw scores (logits) per option, in prompt order. */
  scores: number[];
  /** Softmax of the scores over the options of each question. */
  probabilities: number[];
  /** The question (0-based) each option belongs to. */
  optionQuestions: number[];
  /** The best option of each question (an index into the option arrays). */
  bestOptions: number[];
  tokenCount: number;
  totalMs: number;
}

export type DecisionOptionSpec = string | [key: string, description?: unknown] | { key?: string; description?: unknown };

export interface DecisionQuestion {
  id: string;
  /** Default 'choice'. */
  kind?: QuestionKind;
  /** Required; text, or a JSON value with `json: true`. */
  instructions: unknown;
  /** An object key → description, or an array of keys / `[key, description]` / `{ key, description }` (score: level descriptions, lowest first). */
  options?: Record<string, unknown> | DecisionOptionSpec[];
}

export interface DecideOptions {
  /** State, instructions and descriptions are JSON values (encoded with JSON.stringify). */
  json?: boolean;
  /** The prompt format: the model's own by default. */
  format?: 'model' | 'clef' | 'decision2';
  images?: Image[];
  specialTokens?: boolean;
  signal?: AbortSignal;
}

export interface DecisionAnswer {
  id: string;
  kind: QuestionKind;
  /** Choice: the most probable key. */
  choice: string | null;
  /** Score: the expected level (0 = the first level). */
  score: number | null;
  /** Choice / score: 0 (no idea) to 1. */
  confidence: number | null;
  /** Yes / no: the probability of "true". */
  probabilityTrue: number | null;
  /** The option keys in the model's order. */
  optionKeys: string[];
  /** Calibrated probability by option key (yes / no keys "true" / "false", score keys "0", "1", ...). */
  probabilities: Record<string, number>;
}

export interface DecisionResult {
  /** One per question, in order. */
  answers: DecisionAnswer[];
  inputTokens: number;
  totalMs: number;
}

/** A related series of a joint forecast (Chronos-2, Moirai). */
export interface Covariate {
  name?: string;
  /** As long as the series' histories, aligned with them; NaN = missing. */
  history: ArrayLike<number>;
  /** One value per forecast step for a known-future covariate. */
  future?: ArrayLike<number>;
}

export interface ForecastOptions {
  /** Steps to forecast; 0 = the model's default. */
  horizon?: number;
  /** Levels in (0, 1); default the model's own. */
  quantileLevels?: number[];
  covariates?: Covariate[];
  /** The series are the targets of one multivariate forecast. */
  joint?: boolean;
  samples?: number;
  temperature?: number;
  topK?: number;
  /** Makes sampling models reproducible. */
  seed?: number | bigint;
  patchSize?: number;
  autoPatch?: boolean;
  signal?: AbortSignal;
}

export interface Forecast {
  horizon: number;
  /** The point forecast (the median for quantile models). */
  mean: Float32Array;
  /** Ascending. */
  quantileLevels: Float32Array;
  /** One array of `horizon` values per level. */
  quantiles: Float32Array[];
}

export interface ForecastResult {
  /** One per series, in order. */
  forecasts: Forecast[];
  totalMs: number;
}

/** Progress of a long audio request (separation, generation). */
export interface AudioProgress {
  /** Units done: denoising steps, generated code frames, separated segments (0 when only a fraction is reported). */
  step: number;
  /** 0 = unknown. */
  totalSteps: number;
  fraction: number;
  elapsedMs: number;
}

export type LongAudio = 'first' | 'average' | 'fusion';

/** Audio a task produced; `samples` is a view of the output memory when the call placed it there. */
export interface AudioResult extends Audio {
  frames: number;
  durationMs: number;
  totalMs: number;
  /** Generation: the seed the noise or sampling was drawn from; else 0 (a bigint above 2^53). */
  seed: number | bigint;
}

export interface VoiceActivityOptions {
  /** A frame is speech at this probability or more; 0 = 0.5. */
  threshold?: number;
  negativeThreshold?: number;
  /** Shorter segments are dropped; 0 = 250. */
  minSpeechMs?: number;
  /** Longer segments are split; 0 = unlimited. */
  maxSpeechMs?: number;
  /** Silence this long ends a segment; 0 = 100. */
  minSilenceMs?: number;
  /** Padding around segments; unset = 30, 0 = none. */
  speechPadMs?: number;
  /** Split an overlong segment at its last silence instead of its longest one. */
  splitAtLast?: boolean;
  signal?: AbortSignal;
}

export interface VoiceSegment {
  startMs: number;
  endMs: number;
  /** In frames of the input audio. */
  startFrame: number;
  /** The frame after the segment's last one. */
  endFrame: number;
  /** The mean speech probability of the segment's frames. */
  probability: number;
}

export interface VoiceActivity {
  /** The stretches of speech, in time order. */
  segments: VoiceSegment[];
  /** The speech probability of every model frame; frame i covers [i * frameMs, (i + 1) * frameMs). */
  probabilities: Float32Array;
  frameMs: number;
  durationMs: number;
  totalMs: number;
}

export interface AudioEmbeddingOptions {
  /** What a model of fixed-length clips does with longer audio (embedAudio only); default 'first'. */
  longAudio?: LongAudio;
  /** Scale to unit length (default true). */
  normalize?: boolean;
  /** Where the embeddings go (one array). */
  output?: OutputTarget;
  signal?: AbortSignal;
}

export interface AudioClassificationOptions {
  /** The best k labels; 0 = all. */
  topK?: number;
  longAudio?: LongAudio;
  signal?: AbortSignal;
}

export interface AudioClassification {
  /** Best first; `index` is the label's position in the call's labels, `logit` the scaled similarity. */
  labels: LabelScore[];
  totalMs: number;
}

export interface LanguageIdOptions {
  /**
   * The languages the answer may be (ISO 639 codes, BCP-47 locales such as "en-US" or English names), reported in this spelling with the
   * probabilities renormalized over them; unknown ones are left out. Unset or empty = every language of the model.
   */
  candidates?: string | string[];
  /** The best k languages; 0 = all. */
  topK?: number;
  signal?: AbortSignal;
}

export interface LanguageIdentification {
  /** Best first: `label` the language (ISO 639 code, or the candidate's spelling), `score` its probability, `index` its position in the model's languages. */
  languages: LabelScore[];
  /** The most likely language; null when there is none. */
  language: string | null;
  totalMs: number;
}

export interface SeparationOptions {
  /** The fraction of a segment shared with the next, 0..<1 (default 0.25). */
  overlap?: number;
  onProgress?: (progress: AudioProgress) => void;
  /** Where the stems' samples go (a function places one array per stem). */
  output?: OutputTarget;
  signal?: AbortSignal;
}

export interface Stem extends Audio {
  name: string;
  frames: number;
}

export interface Separation {
  /** In the model's order ("drums", "bass", "other", "vocals", ...). */
  stems: Stem[];
  totalMs: number;
}

/** Discrete codes of a codec: one code per codebook per frame, codebook-major (`codes[codebook * frames + frame]`). */
export interface AudioCodes {
  codes: Int32Array | number[];
  codebooks: number;
  frames: number;
  /** Normalizing codecs (EnCodec 48 kHz): one scale per chunk of the audio. */
  scales?: Float32Array | number[];
}

/** What encodeAudio returns: the codes and the codec's shape. */
export interface EncodedAudio extends AudioCodes {
  codes: Int32Array;
  scales: Float32Array;
  frameRate: number;
  sampleRate: number;
  channels: number;
  /** Codebooks the codec has. */
  codebookCount: number;
  codebookSize: number;
  totalMs: number;
}

export interface EncodeAudioOptions {
  /** Codebooks to keep (the bit rate); 0 = the codec's default. */
  codebooks?: number;
  output?: OutputTarget;
  signal?: AbortSignal;
}

export interface DecodeAudioOptions {
  /** Where the decoded samples go (one array). */
  output?: OutputTarget;
  signal?: AbortSignal;
}

export interface MusicOptions {
  /** 0 = 10 s (or the model's longest when shorter). */
  durationMs?: number;
  /** Reproducible sampling. */
  seed?: number | bigint;
  greedy?: boolean;
  guidanceScale?: number;
  temperature?: number;
  /** 0 = the model's default; -1 = every code. */
  topK?: number;
  topP?: number;
  /** A reference melody (melody models). */
  melody?: AudioInput;
  onProgress?: (progress: AudioProgress) => void;
  /** Preview pieces while it generates (they differ slightly from the result at the window borders). */
  onAudio?: (chunk: AudioChunk) => void;
  output?: OutputTarget;
  signal?: AbortSignal;
}

export interface AudioGenerationOptions {
  negativePrompt?: string;
  /** Song lyrics with the model's section tags ("[verse]"). */
  lyrics?: string;
  language?: string;
  durationMs?: number;
  /** Denoising steps; 0 = the model's default. */
  steps?: number;
  seed?: number | bigint;
  guidanceScale?: number;
  shift?: number;
  onProgress?: (progress: AudioProgress) => void;
  output?: OutputTarget;
  signal?: AbortSignal;
}

/** Options shared by the vision calls. */
export interface VisionCallOptions {
  /** Where the large arrays of the result go (docs/c-api.md, "Output buffers"); default: ArrayBuffers of their own. */
  output?: OutputTarget;
  signal?: AbortSignal;
}

export interface ImageClassificationOptions extends VisionCallOptions {
  /** Zero-shot: candidate labels on an image embedding model with a text side (CLIP, SigLIP); `index` is then the candidate's. */
  candidates?: string[];
  /** The best k labels; 0 = 5, -1 = every label. */
  topK?: number;
}

export interface ImageClassification {
  /** Best first. */
  labels: LabelScore[];
  /** The best label; null without labels. */
  label: string | null;
  totalMs: number;
}

export interface ImageEmbeddingOptions extends VisionCallOptions {
  /** false: the raw vectors, not unit length. Default true. */
  normalize?: boolean;
}

export interface ImageDetectionOptions extends VisionCallOptions {
  /** The lowest score kept (0..1); default 0.5. */
  scoreThreshold?: number;
  /** At most this many objects, best first; 0 = 100, -1 = no limit. */
  maxDetections?: number;
  /** Non-maximum suppression IoU threshold (0..1); 0 = the model's default. */
  nmsIou?: number;
  /** false: no instance masks. Default true. */
  masks?: boolean;
  classAgnosticNms?: boolean;
}

export interface DetectedObject {
  label: string;
  classIndex: number;
  score: number;
  /** The box in pixels of the input image. */
  x: number;
  y: number;
  width: number;
  height: number;
  /** [left, top, right, bottom]. */
  box: [number, number, number, number];
  /** Document layout models: the place in reading order; -1 = none. */
  readingOrder: number;
  /** The instance mask (gray, 255 inside, input image size), models that predict one. */
  mask: ResultImage | null;
}

export interface Detections {
  /** Best first. */
  objects: DetectedObject[];
  totalMs: number;
}

export interface DepthOptions extends VisionCallOptions {
  /** The map at the model's output size, not the image's. */
  modelSize?: boolean;
}

export interface DepthMap {
  width: number;
  height: number;
  /** width * height values, row-major: relative depth / disparity (larger = nearer) or metric depth in meters. */
  values: Float32Array;
  min: number;
  max: number;
  totalMs: number;
}

/** A segmentation prompt: points and / or a box (at least one), in pixels of the image. */
export interface SegmentPrompt {
  /** `[x, y]` (on the object), `[x, y, positive]` or `{ x, y, positive? }`; positive false = background. */
  points?: Array<[number, number] | [number, number, boolean | number] | { x: number; y: number; positive?: boolean }>;
  /** [left, top, right, bottom]. */
  box?: [number, number, number, number] | number[];
}

export interface SegmentationOptions extends VisionCallOptions {
  /** One mask instead of several candidates. */
  singleMask?: boolean;
}

export interface SegmentMask {
  /** The model's predicted IoU of the mask, 0..1. */
  score: number;
  /** Pixels inside the object. */
  area: number;
  /** Gray at the input image's size: 255 inside the object, 0 outside. */
  mask: ResultImage;
}

export interface Segmentation {
  /** Best (highest score) first. */
  masks: SegmentMask[];
  /** The model's logit that the prompt hits an object at all (above 0: likely). */
  objectScore: number;
  totalMs: number;
}

export interface SemanticOptions extends VisionCallOptions {
  /** The map at the model's output size, not the image's. */
  modelSize?: boolean;
  /** Also the class scores. */
  logits?: boolean;
}

export interface SemanticSegmentation {
  width: number;
  height: number;
  /** width * height class indices, row-major. */
  classes: Int32Array;
  /** classCount names by index (null for classes without one); empty when the model has none. */
  classNames: Array<string | null>;
  classCount: number;
  /** With `logits`: classCount * logitsHeight * logitsWidth scores, class-major. */
  logits: Float32Array | null;
  logitsWidth: number;
  logitsHeight: number;
  /** Matting models: the foreground probability of every pixel (width * height). */
  alpha: Float32Array | null;
  totalMs: number;
}

export interface TextRecognitionOptions extends VisionCallOptions {
  /** One of the model's modes (e.g. "ocr", "table"). */
  mode?: string;
  /** The mode's text input (a question, a region). */
  input?: string;
  /** Most tokens of generated text per image or region; 0 = 128. */
  maxTokens?: number;
}

export interface TextRegion {
  text: string;
  /** In pixels of the input image, when the model locates its text. */
  box: { x: number; y: number; width: number; height: number } | null;
  /** 0..1 when the model reports one. */
  confidence: number | null;
}

export interface TextRecognition {
  /** All text, in reading order. */
  text: string;
  regions: TextRegion[];
  totalMs: number;
}

export interface UpscaleOptions extends VisionCallOptions {
  /** Tile edge in input pixels (bounds memory); 0 = 192. */
  tileSize?: number;
  /** Overlap around each tile; 0 = 16, -1 = none. */
  tilePadding?: number;
}

export interface UpscaledImage {
  /** RGB, `scale` times the input's width and height. */
  image: ResultImage;
  scale: number;
  totalMs: number;
}

/**
 * An image encoded once by a promptable segmentation model (`model.encodeImage()`), segmented by any number of prompts cheaply. Holds
 * host memory, not the model: unloading the model invalidates it.
 */
export interface VoiceActivityStreamInfo {
  /** The rate of the mono audio the stream takes. */
  sampleRate: number;
  /** The detector's own rate; `frameSamples` counts samples at this rate. */
  detectorSampleRate: number;
  /** The detector's samples one probability covers. */
  frameSamples: number;
  /** The duration one probability covers: probability i covers [i * frameMs, (i + 1) * frameMs) from the start. */
  frameMs: number;
}

/**
 * A streaming voice activity analysis of one audio stream (`model.createVoiceActivityStream()`): mono audio pushed in pieces of any size,
 * the speech probabilities of the frames each piece completed coming back; they equal `detectVoice()`'s on the same audio. Calls run in
 * the order they were made. Unloading the model invalidates it. `close()` releases it (also `await using`).
 */
export class VoiceActivityStream {
  private constructor();
  info(): Promise<VoiceActivityStreamInfo>;
  /** How many probabilities pushing `samples` more samples returns now. */
  frameCount(samples: number): Promise<number>;
  /** The probabilities of the frames the piece completed, in time order. */
  push(samples: Float32Array | ArrayLike<number>): Promise<Float32Array>;
  /** Completes the last, partial frame with zeros: its probability (0-2 values); then starts over as `reset()`. */
  flush(): Promise<Float32Array>;
  reset(): Promise<void>;
  close(): Promise<void>;
  [Symbol.asyncDispose](): Promise<void>;
}

export class EncodedImage {
  private constructor();
  /** The encoded image's size in pixels (the prompt's coordinate space). */
  size(): Promise<{ width: number; height: number }>;
  segment(prompt: SegmentPrompt, options?: SegmentationOptions): Promise<Segmentation>;
  /** Releases the encoding; closing again is a no-op. */
  close(): Promise<void>;
  [Symbol.asyncDispose](): Promise<void>;
}

export type GenerationPhase = 'denoising' | 'conditioning' | 'decoding' | 'encoding' | 'restoring' | 'working';

/** One progress report of a generation. Previews are RGB images (copies), only with `previewInterval`. */
export interface GenerationProgress {
  phase: GenerationPhase;
  step: number;
  /** 0 = unknown. */
  totalSteps: number;
  fraction: number;
  previews: ResultImage[];
}

/** Options every generation call takes. */
export interface GenerationOptions {
  seed?: number | bigint;
  /** Called on the thread that awaits the call; exceptions are ignored. */
  onProgress?: (progress: GenerationProgress) => void;
  /** Where the large arrays of the result go (docs/c-api.md, "Output buffers"). */
  output?: OutputTarget;
  signal?: AbortSignal;
}

/** A control condition (ControlNet) of an image generation. */
export interface ImageControl {
  /** Omitted = the request's image (inpainting ControlNets). */
  image?: Image;
  /** One of `ImageGenerationInfo.controlModes` (union ControlNets). */
  mode?: number;
  scale?: number;
  start?: number;
  end?: number;
  encoding?: 'signed' | 'half_byte_range';
}

export interface ImageGenerationOptions extends GenerationOptions {
  negativePrompt?: string;
  sampler?: string;
  width?: number;
  height?: number;
  steps?: number;
  count?: number;
  guidanceScale?: number;
  /** Image-to-image (with `strength`), inpainting (with `mask`: white = regenerate) or the image to edit. */
  image?: Image;
  mask?: Image;
  strength?: number;
  referenceImages?: Image[];
  controls?: ImageControl[];
  imageGuidanceScale?: number;
  aestheticScore?: number;
  negativeAestheticScore?: number;
  refinerStart?: number;
  tinyAutoencoder?: boolean;
  previewInterval?: number;
}

export interface ImageGenerationInfo {
  flags: number;
  width: number;
  height: number;
  steps: number;
  guidanceScale: number;
  imageGuidanceScale: number;
  aestheticScore: number;
  maxReferenceImages: number;
  controlNets: number;
  sampler: string | null;
  controlModes: number[];
  /** What a requested width / height must be a multiple of (64 SD 1.5 / 2.x, 32 SDXL, 16 FLUX / SD3 / ...); 0 = not known. */
  sizeMultiple: number;
  guidance: boolean;
  imageGuidance: boolean;
  aestheticScoreSupported: boolean;
  tinyAutoencoder: boolean;
  control: boolean;
  inpaintingControl: boolean;
  controlEncoding: boolean;
}

export interface GeneratedImages {
  /** RGB8, tightly packed. */
  images: ResultImage[];
  /** The seed of the first image (image i used seed + i). */
  seed: number;
  totalMs: number;
}

export interface VideoGenerationOptions extends GenerationOptions {
  negativePrompt?: string;
  sampler?: string;
  /** Image-to-video: the first frame. */
  image?: Image;
  lastImage?: Image;
  width?: number;
  height?: number;
  frames?: number;
  steps?: number;
  framesPerSecond?: number;
  guidanceScale?: number;
  guidanceScale2?: number;
  /** true = force on, false = force off, omitted = the model's default. */
  dynamicGuidance?: boolean;
  tiledDecode?: boolean;
  previewInterval?: number;
}

export interface VideoGenerationInfo {
  flags: number;
  width: number;
  height: number;
  frames: number;
  steps: number;
  framesPerSecond: number;
  guidanceScale: number;
  sizeMultiple: number;
  frameStep: number;
  sampler: string | null;
  negativePrompt: string | null;
  takesImage: boolean;
  requiresImage: boolean;
  takesLastImage: boolean;
  dynamicGuidance: boolean;
}

/** A generated or enhanced video: RGB8 frames of one size, and the sound track of models that make one. */
export interface Video {
  frames: ResultImage[];
  framesPerSecond: number;
  seed: number;
  totalMs: number;
  audio: { samples: Float32Array; sampleRate: number; channels: number } | null;
}

export type ColorCorrection = 'default' | 'none' | 'wavelet' | 'adain';

export interface VideoEnhancementOptions extends GenerationOptions {
  width?: number;
  height?: number;
  scale?: number;
  framesPerSecond?: number;
  framesPerBatch?: number;
  colorCorrection?: ColorCorrection;
}

export interface VideoEnhancementInfo {
  colorCorrection: ColorCorrection;
  scale: number;
  framesPerBatch: number;
  sizeMultiple: number;
  frameMultiple: number;
}

export type MeshSide = 'unknown' | 'front' | 'left' | 'back' | 'right';

/** One input view of a 3D generation. */
export interface MeshView {
  image: Image;
  side?: MeshSide;
  /** The object's mask (255 = object; gray, or the alpha of rgba / bgra); omitted = the model removes the background. */
  foreground?: Image;
}

export interface MeshGenerationOptions extends GenerationOptions {
  prompt?: string;
  resolution?: number;
  steps?: number;
  guidanceScale?: number;
  foregroundRatio?: number;
  /** true = force the background removal on, false = off. */
  removeBackground?: boolean;
  /** Also make the binary glTF (`glb`). */
  glb?: boolean;
}

export interface MeshGenerationInfo {
  flags: number;
  maxImages: number;
  steps: number;
  guidanceScale: number;
  resolution: number;
  pointCloud: boolean;
  takesImages: boolean;
  takesPrompt: boolean;
  colors: boolean;
  diffusion: boolean;
}

/** A generated 3D object: float32 x, y, z per vertex, uint8 r, g, b colours, int32 triangle indices (empty for a point cloud). */
export interface Mesh {
  vertexCount: number;
  triangleCount: number;
  pointCloud: boolean;
  positions: Float32Array;
  normals: Float32Array | null;
  colors: Uint8Array | null;
  indices: Int32Array;
  /** The mesh as a .glb file, with `glb: true`. */
  glb: Uint8Array | null;
  seed: number;
  totalMs: number;
}

export class Model {
  private constructor();
  readonly engine: Engine;
  readonly task: string;
  load(options?: LoadOptions): Promise<void>;
  unload(drainMs?: number): Promise<void>;
  info(): Promise<ModelInfo>;
  loadStatistics(): Promise<LoadStatistics>;
  taskInfo(): Promise<TaskInfo>;
  chat(messages: string | Array<string | Message>, options?: ChatOptions): Promise<ChatResult>;
  stream(messages: string | Array<string | Message>, options?: ChatOptions): ChatStream;
  warmUp(messages: Array<string | Message>, options?: ChatOptions): Promise<ChatResult>;
  transcribe(
    audio: Audio | { samples: Float32Array | number[]; sampleRate: number; channels?: number },
    options?: TranscriptionOptions,
  ): Promise<TranscriptionResult>;
  embed(texts: string | string[], options?: EmbeddingOptions): Promise<EmbeddingResult>;
  rerank(query: string, documents: string[], options?: RerankOptions): Promise<RerankResult>;
  classifyText(texts: string | string[], options?: ClassificationOptions): Promise<ClassificationResult>;
  synthesizeSpeech(text: string, options?: SpeechOptions): Promise<SpeechResult>;
  /** A live transcription (task "speech-recognition"); one at a time per model. */
  transcribeLive(options?: LiveTranscriptionOptions): Promise<LiveTranscription>;
  /** A spoken conversation (speech-to-speech models, chat models with their own voice); one at a time per model. */
  converse(options?: ConversationOptions): Promise<SpeechConversation>;
  embedMultiVector(texts: string | string[], options?: MultiVectorOptions): Promise<MultiVectorResult>;
  embedSparse(texts: string | string[], options?: SparseEmbeddingOptions): Promise<SparseEmbeddingResult>;
  classifyZeroShot(texts: string | string[], labels: string[], options?: ZeroShotOptions): Promise<ClassificationResult>;
  classifyTokens(texts: string | string[], options?: TokenClassificationOptions): Promise<EntityResult>;
  extractEntities(texts: string | string[], labels: string[], options?: EntityOptions): Promise<EntityResult>;
  scoreSpans(segments: PromptSegment[], options?: SpanScoringOptions): Promise<SpanScoringResult>;
  decide(state: unknown, questions: DecisionQuestion[], options?: DecideOptions): Promise<DecisionResult>;
  forecast(series: ArrayLike<number> | Array<ArrayLike<number>>, options?: ForecastOptions): Promise<ForecastResult>;
  detectVoice(audio: AudioInput, options?: VoiceActivityOptions): Promise<VoiceActivity>;
  createVoiceActivityStream(sampleRate?: number): Promise<VoiceActivityStream>;
  embedAudio(audio: AudioInput, options?: AudioEmbeddingOptions): Promise<EmbeddingResult>;
  embedAudioText(texts: string | string[], options?: Omit<AudioEmbeddingOptions, 'longAudio'>): Promise<EmbeddingResult>;
  classifyAudio(audio: AudioInput, labels: string | string[], options?: AudioClassificationOptions): Promise<AudioClassification>;
  identifyLanguage(audio: AudioInput, options?: LanguageIdOptions): Promise<LanguageIdentification>;
  separateAudio(audio: AudioInput, options?: SeparationOptions): Promise<Separation>;
  encodeAudio(audio: AudioInput, options?: EncodeAudioOptions): Promise<EncodedAudio>;
  decodeAudio(codes: AudioCodes, options?: DecodeAudioOptions): Promise<AudioResult>;
  generateMusic(prompt: string, options?: MusicOptions): Promise<AudioResult>;
  generateAudio(prompt: string, options?: AudioGenerationOptions): Promise<AudioResult>;
  /** Classifies an image (task "image-classification"; zero-shot over `candidates` on an "image-embedding" model). */
  classifyImage(image: Image, options?: ImageClassificationOptions): Promise<ImageClassification>;
  /** Embeds one image or a list of them (task "image-embedding"). */
  embedImages(images: Image | Image[], options?: ImageEmbeddingOptions): Promise<EmbeddingResult>;
  /** Embeds texts into the space of the image embeddings. */
  embedImageTexts(texts: string | string[], options?: ImageEmbeddingOptions): Promise<EmbeddingResult>;
  detectObjects(image: Image, options?: ImageDetectionOptions): Promise<Detections>;
  estimateDepth(image: Image, options?: DepthOptions): Promise<DepthMap>;
  /** Segments the object a prompt points at (task "image-segmentation": SAM 2). */
  segmentImage(image: Image, options?: SegmentPrompt & SegmentationOptions): Promise<Segmentation>;
  /** Encodes an image once for many prompts; close the result. */
  encodeImage(image: Image, options?: { signal?: AbortSignal }): Promise<EncodedImage>;
  segmentSemantic(image: Image, options?: SemanticOptions): Promise<SemanticSegmentation>;
  recognizeText(image: Image, options?: TextRecognitionOptions): Promise<TextRecognition>;
  upscaleImage(image: Image, options?: UpscaleOptions): Promise<UpscaledImage>;
  imageGenerationInfo(): Promise<ImageGenerationInfo>;
  generateImage(prompt: string, options?: ImageGenerationOptions): Promise<GeneratedImages>;
  videoGenerationInfo(): Promise<VideoGenerationInfo>;
  generateVideo(prompt: string, options?: VideoGenerationOptions): Promise<Video>;
  videoEnhancementInfo(): Promise<VideoEnhancementInfo>;
  enhanceVideo(frames: Image | Image[] | { frames: Image[] }, options?: VideoEnhancementOptions): Promise<Video>;
  meshGenerationInfo(): Promise<MeshGenerationInfo>;
  generateMesh(views?: Image | MeshView | Array<Image | MeshView>, options?: MeshGenerationOptions): Promise<Mesh>;
  close(): Promise<void>;
  [Symbol.asyncDispose](): Promise<void>;
}

export function readWav(path: string): Promise<Audio>;
export function parseWav(bytes: Uint8Array | ArrayBuffer): Audio;
export function encodeWav(audio: Audio, options?: { float?: boolean }): Buffer;
export function writeWav(path: string, audio: Audio, options?: { float?: boolean }): Promise<void>;
