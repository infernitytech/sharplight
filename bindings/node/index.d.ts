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
  /** Tokens of the KV pool all slots share; 0 = every slot's full context. */
  kvTokens?: number;
  /** Tokens per sequence; 0 = 4096. */
  contextLength?: number;
  /** Sequences served at once; 0 = 4. */
  slots?: number;
  /** Prompt tokens per step; 0 = automatic. */
  batchTokens?: number;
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
  | { type: 'image'; data?: Uint8Array | ArrayBuffer | string; path?: string; format?: string }
  | { type: 'audio'; data?: Uint8Array | ArrayBuffer | string; path?: string; format?: string }
  | { type: 'audio'; samples: Float32Array | number[]; sampleRate: number; channels?: number };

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
  signal?: AbortSignal;
}

export interface SpeechResult extends Audio {
  frames: number;
  durationMs: number;
  totalMs: number;
  voice: string | null;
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
  transcribe(audio: Audio | { samples: Float32Array | number[]; sampleRate: number; channels?: number }, options?: TranscriptionOptions): Promise<TranscriptionResult>;
  embed(texts: string | string[], options?: EmbeddingOptions): Promise<EmbeddingResult>;
  rerank(query: string, documents: string[], options?: RerankOptions): Promise<RerankResult>;
  classifyText(texts: string | string[], options?: ClassificationOptions): Promise<ClassificationResult>;
  synthesizeSpeech(text: string, options?: SpeechOptions): Promise<SpeechResult>;
  close(): Promise<void>;
  [Symbol.asyncDispose](): Promise<void>;
}

export function readWav(path: string): Promise<Audio>;
export function parseWav(bytes: Uint8Array | ArrayBuffer): Audio;
export function encodeWav(audio: Audio, options?: { float?: boolean }): Buffer;
export function writeWav(path: string, audio: Audio, options?: { float?: boolean }): Promise<void>;
