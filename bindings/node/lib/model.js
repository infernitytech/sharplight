// Models: options, load, info, chat and the tasks (docs/c-api.md, "Models").
import * as native from './native.js';
import { withCancellation } from './cancel.js';
import { SharplightError } from './errors.js';
import { ChatStream, chatRequest, readChatResult } from './chat.js';
import * as tasks from './tasks.js';

const PHASES = ['', 'reading', 'building', 'placing', 'kernels', 'device_stage', 'weights', 'ready'];
const STATES = ['unloaded', 'loading', 'loaded', 'unloading', 'failed'];

/** The `sharplight_model_options` of a path or an options object, in `arena`. */
export function modelOptions(arena, options) {
  const o = typeof options === 'string' ? { path: options } : (options ?? {});
  if (!o.path) {
    throw new SharplightError('invalid_argument', 'the model options need a path');
  }
  return arena.struct(native.ModelOptions, {
    struct_size: native.ModelOptions.size,
    flags: o.cpuOffload ? 1 : 0,
    path: arena.str(String(o.path), 'the path'),
    task: arena.str(o.task, 'the task'),
    device: arena.str(o.device, 'the device'),
    kv_type: arena.str(o.kvType, 'the KV type'),
    projector: arena.str(o.projector, 'the projector'),
    kv_tokens: BigInt(o.kvTokens ?? 0),
    context_length: o.contextLength ?? 0,
    slots: o.slots ?? 0,
    batch_tokens: o.batchTokens ?? 0,
  });
}

/** A registered progress callback calling `onProgress` with plain objects; null without one. */
export function progressCallback(arena, onProgress) {
  if (!onProgress) {
    return null;
  }
  return arena.callback((_user, pointer) => {
    const raw = native.read(pointer, native.Progress);
    try {
      onProgress({
        phase: PHASES[raw.phase] ?? 'reading',
        completed: native.num(raw.completed),
        total: native.num(raw.total),
        cached: native.num(raw.cached),
        device: raw.device ?? null,
      });
    } catch {
      // A throwing progress handler must not reach the engine.
    }
  }, native.ProgressCallback);
}

/**
 * A model of an engine (`sharplight_model`): its file and load settings, loaded or not. Any number of requests may run on it at once.
 * `close()` releases it (also `await using`); closing the engine closes its models.
 */
export class Model {
  #engine;
  #handle;
  #task;

  /** @hideconstructor */
  constructor(engine, handle, task) {
    this.#engine = engine;
    this.#handle = handle;
    this.#task = task;
  }

  /** The engine of the model. */
  get engine() {
    return this.#engine;
  }

  /** The task the model was created with ("chat", "speech-recognition", ...). */
  get task() {
    return this.#task;
  }

  /** @internal */
  get handle() {
    if (this.#handle === null) {
      throw new SharplightError('invalid_state', 'the model is closed');
    }
    this.#engine.handle; // throws once the engine is closed
    return this.#handle;
  }

  /** @internal The engine destroys the model. */
  detach() {
    this.#handle = null;
  }

  /**
   * Loads the model: reads the weights, compiles (from stored code where there is some) and uploads. Nothing to do when it is loaded.
   * @param {import('../index.js').LoadOptions} [options]
   */
  async load(options = {}) {
    const arena = new native.Arena();
    try {
      await withCancellation(options.signal, async (cancellation) => {
        const raw = arena.struct(native.LoadOptions, {
          struct_size: native.LoadOptions.size,
          progress: progressCallback(arena, options.onProgress),
          cancellation,
        });
        await native.callAsync('sharplight_model_load', [this.handle, raw]);
      });
    } finally {
      arena.release();
    }
  }

  /** Unloads the model; running requests may take up to `drainMs` milliseconds, then they are cut off. */
  async unload(drainMs = 0) {
    await native.callAsync('sharplight_model_unload', [this.handle, drainMs]);
  }

  /** The model's state and memory. */
  async info() {
    const [info] = await native.callAsync('sharplight_model_get_info', [this.handle], 1);
    try {
      const raw = native.read(info, native.ModelInfo);
      return {
        state: STATES[raw.state] ?? 'failed',
        residentBytes: native.num(raw.resident_bytes),
        estimatedBytes: native.num(raw.estimated_bytes),
        idleMs: native.num(raw.idle_ms),
        path: raw.path ?? null,
        deviceId: raw.device_id ?? null,
        error: raw.error ?? null,
        activeRequests: raw.active_requests ?? 0,
      };
    } finally {
      native.free(info);
    }
  }

  /** How the loaded model was loaded and compiled. */
  async loadStatistics() {
    const [statistics] = await native.callAsync('sharplight_model_get_load_statistics', [this.handle], 1);
    try {
      const raw = native.read(statistics, native.LoadStatistics);
      return {
        deviceCount: raw.device_count ?? 0,
        readingMs: native.num(raw.reading_ms),
        buildingMs: native.num(raw.building_ms),
        placingMs: native.num(raw.placing_ms),
        compilingMs: native.num(raw.compiling_ms),
        deviceCompilingMs: native.num(raw.device_compiling_ms),
        uploadingMs: native.num(raw.uploading_ms),
        kernels: native.num(raw.kernels),
        kernelsFromCache: native.num(raw.kernels_from_cache),
        pipelines: native.num(raw.pipelines),
        pipelinesFromDeviceCode: native.num(raw.pipelines_from_device_code),
        rejectedDeviceCode: native.num(raw.rejected_device_code),
        pipelineMs: native.num(raw.pipeline_ms),
        modelArtifactEntries: native.num(raw.model_artifact_entries),
      };
    } finally {
      native.free(statistics);
    }
  }

  /** What the loaded model offers for its task: voices, languages, labels, embedding dimensions, sample rate, ... */
  async taskInfo() {
    const [info] = await native.callAsync('sharplight_model_get_task_info', [this.handle], 1);
    try {
      const raw = native.read(info, native.TaskInfo);
      const flags = raw.flags ?? 0;
      const promptNames = native.strings(raw.prompt_names, raw.prompt_count);
      const promptTexts = native.strings(raw.prompts, raw.prompt_count);
      return {
        task: raw.task ?? '',
        modelName: raw.model_name ?? '',
        architecture: raw.architecture ?? '',
        dimensions: raw.dimensions ?? 0,
        sampleRate: raw.sample_rate ?? 0,
        channels: raw.channels ?? 0,
        maxSequenceLength: raw.max_sequence_length ?? 0,
        voices: native.strings(raw.voices, raw.voice_count),
        languages: native.strings(raw.languages, raw.language_count),
        labels: native.strings(raw.labels, raw.label_count),
        prompts: Object.fromEntries(promptNames.map((name, i) => [name, promptTexts[i]])),
        guidanceScales: Array.from(native.copyArray(raw.guidance_scales, raw.guidance_scale_count, Float32Array)),
        detectsLanguage: (flags & 1) !== 0,
        requiresLanguage: (flags & 2) !== 0,
        translates: (flags & 4) !== 0,
        scoresImages: (flags & 8) !== 0,
      };
    } finally {
      native.free(info);
    }
  }

  /**
   * Answers a chat request on the loaded model.
   * @param {string | Array<string | import('../index.js').Message>} messages one user message, or the conversation
   * @param {import('../index.js').ChatOptions} [options]
   */
  async chat(messages, options = {}) {
    return this.#chat('sharplight_model_chat', messages, options);
  }

  /**
   * Prefills the prompt prefix that requests starting with these messages share into the prefix cache, without an answer.
   * @param {Array<string | import('../index.js').Message>} messages
   * @param {import('../index.js').ChatOptions} [options] the json schema / object and thinking settings the later requests use
   */
  async warmUp(messages, options = {}) {
    return this.#chat('sharplight_model_warm_up', messages, { ...options, onText: undefined, onAudio: undefined });
  }

  /** @internal */
  async chatWith(messages, options, onCancel) {
    return this.#chat('sharplight_model_chat', messages, options, onCancel);
  }

  async #chat(name, messages, options, onCancel = undefined) {
    const arena = new native.Arena();
    try {
      const handle = this.handle;
      return await withCancellation(
        options.signal,
        async (cancellation) => {
          const request = await chatRequest(arena, messages, options, cancellation);
          const [result] = await native.callAsync(name, [handle, request], 1);
          try {
            return readChatResult(result);
          } finally {
            native.free(result);
          }
        },
        { always: onCancel !== undefined, onCancel },
      );
    } finally {
      arena.release();
    }
  }

  /**
   * Streams the answer: an async iterable of text pieces; `stream.result` resolves to the whole result. Leaving the loop early
   * (break, return, throw) cancels the request.
   * @param {string | Array<string | import('../index.js').Message>} messages
   * @param {import('../index.js').ChatOptions} [options]
   */
  stream(messages, options = {}) {
    return new ChatStream(this, messages, options);
  }

  /** Transcribes a recording (task "speech-recognition"). */
  async transcribe(audio, options = {}) {
    return tasks.transcribe(this.handle, audio, options);
  }

  /** Embeds texts (task "text-embedding"). */
  async embed(texts, options = {}) {
    return tasks.embed(this.handle, texts, options);
  }

  /** Scores documents against a query (task "text-reranking"). */
  async rerank(query, documents, options = {}) {
    return tasks.rerank(this.handle, query, documents, options);
  }

  /** Classifies texts (task "text-classification"). */
  async classifyText(texts, options = {}) {
    return tasks.classifyText(this.handle, texts, options);
  }

  /** Speaks a text (task "speech-synthesis"). */
  async synthesizeSpeech(text, options = {}) {
    return tasks.synthesizeSpeech(this.handle, text, options);
  }

  /** Unloads (cutting requests off) and releases the model. Later calls fail; closing again is a no-op. */
  async close() {
    const handle = this.#handle;
    if (handle === null) {
      return;
    }
    this.#handle = null;
    this.#engine.forget(this);
    await native.callAsync('sharplight_model_destroy', [handle]);
  }

  async [Symbol.asyncDispose]() {
    await this.close();
  }
}
