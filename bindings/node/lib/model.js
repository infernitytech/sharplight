// Models: options, load, info, chat and the tasks (docs/c-api.md, "Models").
import * as native from './native.js';
import { withCancellation } from './cancel.js';
import { SharplightError } from './errors.js';
import { ChatStream, chatRequest, readChatResult } from './chat.js';
import * as tasks from './tasks.js';
import { LiveTranscription, SpeechConversation } from './sessions.js';
import * as generation from './generation.js';
import * as audioTasks from './audio-tasks.js';
import * as vision from './vision.js';
import * as textTasks from './text-tasks.js';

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
    image_tokens: o.imageTokens ?? 0,
    default_image_tokens: o.defaultImageTokens ?? 0,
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
  #sessions = new Set();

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
    for (const session of this.#sessions) {
      session.detach();
    }
  }

  /** @internal The engine's destroy returned: the sessions it destroyed with the model can release their memory. */
  releaseDetached() {
    for (const session of [...this.#sessions]) {
      session.releaseDetached();
    }
  }

  /** @internal A running live transcription / conversation of the model (finished before the model is destroyed). */
  track(session) {
    this.#sessions.add(session);
  }

  /** @internal */
  untrack(session) {
    this.#sessions.delete(session);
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
   * Prefills the prompt prefix that requests starting with these messages share into an idle session's context, without an answer.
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

  /**
   * Starts a live transcription (task "speech-recognition"): push audio as it arrives, text comes back while it runs. One at a time
   * per model.
   * @param {import('../index.js').LiveTranscriptionOptions} [options]
   */
  async transcribeLive(options = {}) {
    return LiveTranscription.start(this, options);
  }

  /**
   * Starts a spoken conversation (a speech-to-speech model, or a chat model with its own voice): push the user's audio, the reply's
   * text and audio come back. One at a time per model.
   * @param {import('../index.js').ConversationOptions} [options]
   */
  async converse(options = {}) {
    return SpeechConversation.start(this, options);
  }

  /** Embeds texts as one vector per token (task "multi-vector-embedding", ColBERT). */
  async embedMultiVector(texts, options = {}) {
    return textTasks.embedMultiVector(this.handle, texts, options);
  }

  /** Embeds texts as sparse vocabulary-weight vectors (task "sparse-embedding", SPLADE). */
  async embedSparse(texts, options = {}) {
    return textTasks.embedSparse(this.handle, texts, options);
  }

  /** Classifies texts into candidate labels of your choosing (task "zero-shot-classification"). */
  async classifyZeroShot(texts, labels, options = {}) {
    return textTasks.classifyZeroShot(this.handle, texts, labels, options);
  }

  /** Tags the tokens of texts: NER, POS (task "token-classification"). */
  async classifyTokens(texts, options = {}) {
    return textTasks.classifyTokens(this.handle, texts, options);
  }

  /** Finds entities of the types you name (task "entity-extraction", GLiNER). */
  async extractEntities(texts, labels, options = {}) {
    return textTasks.extractEntities(this.handle, texts, labels, options);
  }

  /** Scores the options of one prompt in one forward pass (task "span-scoring"). */
  async scoreSpans(segments, options = {}) {
    return textTasks.scoreSpans(this.handle, segments, options);
  }

  /** Answers typed questions about a state (task "span-scoring"). */
  async decide(state, questions, options = {}) {
    return textTasks.decide(this.handle, state, questions, options);
  }

  /** Forecasts time series (task "time-series"). */
  async forecast(series, options = {}) {
    return textTasks.forecast(this.handle, series, options);
  }

  /** Finds the speech in a recording (task "voice-activity"). */
  async detectVoice(audio, options = {}) {
    return audioTasks.detectVoice(this.handle, audio, options);
  }

  /**
   * Starts a streaming voice activity analysis (task "voice-activity"): mono audio at `sampleRate` Hz (1000..768000; 0 = the detector's
   * own rate; other rates are resampled on the fly) pushed in pieces of any size. The stream keeps this model alive.
   */
  async createVoiceActivityStream(sampleRate = 0) {
    return new audioTasks.VoiceActivityStream(this, await audioTasks.createVoiceActivityStream(this.handle, sampleRate));
  }

  /** Embeds a recording (task "audio-embedding"). */
  async embedAudio(audio, options = {}) {
    return audioTasks.embedAudio(this.handle, audio, options);
  }

  /** Embeds captions into the audio embedding space (task "audio-embedding"). */
  async embedAudioText(texts, options = {}) {
    return audioTasks.embedAudioText(this.handle, texts, options);
  }

  /** Scores a recording against candidate labels (task "audio-embedding"). */
  async classifyAudio(audio, labels, options = {}) {
    return audioTasks.classifyAudio(this.handle, audio, labels, options);
  }

  /** Identifies the spoken language of a recording (task "spoken-language-identification"). */
  async identifyLanguage(audio, options = {}) {
    return audioTasks.identifyLanguage(this.handle, audio, options);
  }

  /** Separates a mixture into stems (task "audio-separation"). */
  async separateAudio(audio, options = {}) {
    return audioTasks.separateAudio(this.handle, audio, options);
  }

  /** Encodes a recording to discrete codes (task "audio-codec"). */
  async encodeAudio(audio, options = {}) {
    return audioTasks.encodeAudio(this.handle, audio, options);
  }

  /** Decodes codes back to audio (task "audio-codec"). */
  async decodeAudio(codes, options = {}) {
    return audioTasks.decodeAudio(this.handle, codes, options);
  }

  /** Generates music for a prompt (task "music-generation"). */
  async generateMusic(prompt, options = {}) {
    return audioTasks.generateMusic(this.handle, prompt, options);
  }

  /** Generates music or sound for a prompt (task "audio-generation"). */
  async generateAudio(prompt, options = {}) {
    return audioTasks.generateAudio(this.handle, prompt, options);
  }

  /** Classifies an image (task "image-classification"; zero-shot over `candidates` on an "image-embedding" model). */
  async classifyImage(image, options = {}) {
    return vision.classifyImage(this.handle, image, options);
  }

  /** Embeds one image or a list of them (task "image-embedding"). */
  async embedImages(images, options = {}) {
    return vision.embedImages(this.handle, images, options);
  }

  /** Embeds texts into the space of the image embeddings (task "image-embedding" with a text side). */
  async embedImageTexts(texts, options = {}) {
    return vision.embedImageTexts(this.handle, texts, options);
  }

  /** Finds the objects of an image (task "object-detection"). */
  async detectObjects(image, options = {}) {
    return vision.detectObjects(this.handle, image, options);
  }

  /** Estimates the depth of every pixel (task "depth-estimation"). */
  async estimateDepth(image, options = {}) {
    return vision.estimateDepth(this.handle, image, options);
  }

  /** Segments the object a prompt (`options.points`, `options.box`) points at (task "image-segmentation": SAM 2). */
  async segmentImage(image, options = {}) {
    return vision.segmentImage(this.handle, image, options);
  }

  /** Encodes an image once for many prompts (task "image-segmentation"); close the result. */
  async encodeImage(image, options = {}) {
    return new vision.EncodedImage(this, await vision.encodeImage(this.handle, image, options));
  }

  /** Labels every pixel with a class (task "image-segmentation-semantic"). */
  async segmentSemantic(image, options = {}) {
    return vision.segmentSemantic(this.handle, image, options);
  }

  /** Reads the text of an image (task "ocr"). */
  async recognizeText(image, options = {}) {
    return vision.recognizeText(this.handle, image, options);
  }

  /** Upscales an image (task "image-upscaling"). */
  async upscaleImage(image, options = {}) {
    return vision.upscaleImage(this.handle, image, options);
  }

  /** The defaults and capabilities of an image generation model (task "image-generation"). */
  async imageGenerationInfo() {
    return generation.imageGenerationInfo(this.handle);
  }

  /** Generates images (task "image-generation"): `{ images, seed, totalMs }`. */
  async generateImage(prompt, options = {}) {
    return generation.generateImage(this.handle, prompt, options);
  }

  /** The defaults and capabilities of a video generation model (task "video-generation"). */
  async videoGenerationInfo() {
    return generation.videoGenerationInfo(this.handle);
  }

  /** Generates a video (task "video-generation"): `{ frames, framesPerSecond, seed, totalMs, audio }`. */
  async generateVideo(prompt, options = {}) {
    return generation.generateVideo(this.handle, prompt, options);
  }

  /** The defaults and capabilities of a video enhancement model (task "video-enhancement"). */
  async videoEnhancementInfo() {
    return generation.videoEnhancementInfo(this.handle);
  }

  /** Restores and upscales a video or an image (task "video-enhancement"): a video like generateVideo's. */
  async enhanceVideo(frames, options = {}) {
    return generation.enhanceVideo(this.handle, frames, options);
  }

  /** The defaults and capabilities of a 3D generation model (task "3d-generation"). */
  async meshGenerationInfo() {
    return generation.meshGenerationInfo(this.handle);
  }

  /** Generates a 3D object from views (task "3d-generation"): `{ vertexCount, triangleCount, positions, indices, glb, ... }`. */
  async generateMesh(views, options = {}) {
    return generation.generateMesh(this.handle, views, options);
  }

  /** Unloads (cutting requests off) and releases the model. Later calls fail; closing again is a no-op. */
  async close() {
    const handle = this.#handle;
    if (handle === null) {
      return;
    }
    this.#handle = null;
    this.#engine.forget(this);
    // Sessions first: cancelled and finished (their handles must not outlive the model's).
    for (const session of [...this.#sessions]) {
      session.cancel();
      await session.finish().catch(() => {});
    }
    await native.callAsync('sharplight_model_destroy', [handle]);
  }

  async [Symbol.asyncDispose]() {
    await this.close();
  }
}
