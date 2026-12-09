// Chat requests and results (docs/c-api.md, "Chat requests").
import fs from 'node:fs/promises';

import * as native from './native.js';
import { SharplightError } from './errors.js';
import { imageArray } from './images.js';
import { audioInput } from './audio.js';

const FINISH_REASONS = ['stop', 'length', 'timeout', 'tool_calls'];
const TOOL_CHOICES = { auto: 0, none: 1, required: 2 };
const PART_TEXT = 1;
const PART_IMAGE = 2;
const PART_AUDIO = 3;
const PART_VIDEO = 4;
const VIDEO_NO_AUDIO = 1;

const CHAT_SEED = 1;
const CHAT_JSON_OBJECT = 2;
const CHAT_NO_SCHEMA_HINT = 4;
const CHAT_THINKING = 8;

function invalid(message) {
  return new SharplightError('invalid_argument', message);
}

function asMessages(messages) {
  if (typeof messages === 'string') {
    return [{ role: 'user', content: messages }];
  }
  if (!Array.isArray(messages) || messages.length === 0) {
    throw invalid('a chat request needs at least one message');
  }
  return messages.map((message) => (typeof message === 'string' ? { role: 'user', content: message } : message));
}

function asJson(value, what) {
  if (value === null || value === undefined) {
    return null;
  }
  if (typeof value === 'string') {
    return value;
  }
  try {
    return JSON.stringify(value);
  } catch (error) {
    throw invalid(`${what} is not JSON: ${error.message}`);
  }
}

function bytesOf(data) {
  if (typeof data === 'string') {
    return Buffer.from(data, 'base64');
  }
  if (data instanceof ArrayBuffer) {
    return new Uint8Array(data);
  }
  return data;
}

/**
 * `sharplight_chat_part.image_tokens` of an image part: `maxTokens` (the most tokens the image becomes) wins over `detail` ('auto', 'low',
 * 'high'; OpenAI's `image_url.detail`).
 */
export function imageBudget(part) {
  if (part.maxTokens !== undefined && part.maxTokens !== null) {
    if (!Number.isInteger(part.maxTokens) || part.maxTokens < 1 || part.maxTokens > 0x7fffffff) {
      throw invalid(`an image part's maxTokens is a positive token count, not ${part.maxTokens}`);
    }
    return part.maxTokens;
  }
  switch (part.detail ?? 'auto') {
    case 'auto':
      return 0;
    case 'low':
      return native.IMAGE_DETAIL_LOW;
    case 'high':
      return native.IMAGE_DETAIL_HIGH;
    default:
      throw invalid(`an image part's detail is "auto", "low" or "high", not ${part.detail}`);
  }
}

async function encodePart(arena, part) {
  if (typeof part === 'string') {
    return { type: PART_TEXT, text: arena.str(part, 'a text part') };
  }
  switch (part.type) {
    case 'text':
      return { type: PART_TEXT, text: arena.str(part.text ?? '', 'a text part') };
    case 'image': {
      const bytes = part.path ? await fs.readFile(part.path) : bytesOf(part.data);
      if (!bytes || bytes.byteLength === 0) {
        throw invalid('an image part needs `data` (the encoded file) or `path`');
      }
      return {
        type: PART_IMAGE,
        data: arena.bytes(bytes),
        data_size: bytes.byteLength,
        format: arena.str(part.format),
        image_tokens: imageBudget(part),
      };
    }
    case 'audio': {
      if (part.samples) {
        const samples = part.samples instanceof Float32Array ? part.samples : Float32Array.from(part.samples);
        const channels = part.channels ?? 1;
        if (!part.sampleRate) {
          throw invalid('an audio part with samples needs its sampleRate');
        }
        return {
          type: PART_AUDIO,
          channels,
          samples: arena.bytes(samples),
          frames: Math.floor(samples.length / channels),
          sample_rate: part.sampleRate,
        };
      }
      const bytes = part.path ? await fs.readFile(part.path) : bytesOf(part.data);
      if (!bytes || bytes.byteLength === 0) {
        throw invalid('an audio part needs `data` (the encoded file), `path` or `samples`');
      }
      return { type: PART_AUDIO, data: arena.bytes(bytes), data_size: bytes.byteLength, format: arena.str(part.format) };
    }
    case 'video': {
      // Decoded frames (sampled the way the model expects them, e.g. 2 per second for Qwen2.5-VL / Omni) and optionally the audio track.
      const frames = Array.from(part.frames ?? []);
      if (frames.length === 0) {
        throw invalid('a video part needs `frames` (decoded images of one size)');
      }
      if (!(part.fps > 0)) {
        throw invalid('a video part needs `fps` (> 0), the rate of its frames');
      }
      const video = arena.struct(native.ChatVideo, {
        struct_size: native.ChatVideo.size,
        flags: part.noAudio ? VIDEO_NO_AUDIO : 0,
        frames: imageArray(arena, frames, 'video frame'),
        frame_count: frames.length,
        frames_per_second: part.fps,
      });
      const track = part.audio ? audioInput(part.audio, "the video's audio track") : null;
      return {
        type: PART_VIDEO,
        data: video,
        channels: track?.channels ?? 0,
        samples: track ? arena.bytes(track.samples) : null,
        frames: track?.frames ?? 0,
        sample_rate: track?.sampleRate ?? 0,
      };
    }
    default:
      throw invalid(`unknown part type ${part.type}; "text", "image", "audio" or "video"`);
  }
}

async function encodeMessage(arena, message) {
  if (!message.role) {
    throw invalid('a message needs a role');
  }
  let content = null;
  let parts = null;
  let partCount = 0;
  if (Array.isArray(message.content)) {
    const encoded = [];
    for (const part of message.content) {
      encoded.push(await encodePart(arena, part));
    }
    parts = arena.structs(native.ChatPart, encoded);
    partCount = encoded.length;
  } else if (message.content !== null && message.content !== undefined) {
    content = arena.str(message.content, 'a message');
  }
  const calls = message.toolCalls ?? [];
  return {
    role: arena.str(message.role, 'a role'),
    content,
    parts,
    part_count: partCount,
    tool_calls: arena.structs(
      native.ToolCallArgument,
      calls.map((call) => ({
        id: arena.str(call.id ?? ''),
        name: arena.str(call.name, 'a tool name'),
        arguments: arena.str(asJson(call.arguments ?? {}, 'tool call arguments')),
      })),
    ),
    tool_call_count: calls.length,
    tool_call_id: arena.str(message.toolCallId),
    name: arena.str(message.name),
    reasoning: arena.str(message.reasoning),
  };
}

function logitBias(arena, bias) {
  if (!bias) {
    return { pointer: null, count: 0 };
  }
  const entries = Array.isArray(bias)
    ? bias.map((entry) => ({ token: entry.token, bias: entry.bias }))
    : Object.entries(bias).map(([token, value]) => ({ token: Number(token), bias: value }));
  return { pointer: arena.structs(native.LogitBias, entries), count: entries.length };
}

/** A registered audio callback delivering chunks as `{ samples, channels, sampleRate, frames, startMs }`; null without `onAudio`. */
export function audioCallback(arena, onAudio) {
  if (!onAudio) {
    return null;
  }
  return arena.callback((_user, pointer) => {
    const raw = native.read(pointer, native.AudioChunk);
    const frames = native.num(raw.frames);
    try {
      onAudio({
        samples: native.copyArray(raw.samples, frames * raw.channels, Float32Array),
        channels: raw.channels,
        sampleRate: raw.sample_rate ?? 0,
        frames,
        startMs: raw.start_ms,
      });
    } catch {
      // A throwing handler must not reach the engine.
    }
  }, native.AudioCallback);
}

/** The `sharplight_chat_request` of `messages` and `options`, in `arena`. */
export async function chatRequest(arena, messages, options, cancellation) {
  const list = asMessages(messages);
  const encoded = [];
  for (const message of list) {
    encoded.push(await encodeMessage(arena, message));
  }
  let flags = 0;
  if (options.seed !== undefined && options.seed !== null) {
    flags |= CHAT_SEED;
  }
  if (options.jsonObject) {
    flags |= CHAT_JSON_OBJECT;
  }
  if (options.schemaHint === false) {
    flags |= CHAT_NO_SCHEMA_HINT;
  }
  if (options.thinking) {
    flags |= CHAT_THINKING;
  }
  const tools = options.tools ?? [];
  let toolChoice = 0;
  let toolChoiceFunction = null;
  if (typeof options.toolChoice === 'object' && options.toolChoice !== null) {
    toolChoice = 3;
    toolChoiceFunction = arena.str(options.toolChoice.name, 'the tool choice');
  } else if (options.toolChoice !== undefined) {
    toolChoice = TOOL_CHOICES[options.toolChoice];
    if (toolChoice === undefined) {
      throw invalid(`unknown tool choice ${options.toolChoice}; "auto", "none", "required" or { name }`);
    }
  }
  const stop = options.stop === undefined || options.stop === null ? [] : [].concat(options.stop);
  const bias = logitBias(arena, options.logitBias);
  let onText = null;
  if (options.onText) {
    const handler = options.onText;
    onText = arena.callback((_user, text) => {
      try {
        handler(text ?? '');
      } catch {
        // A throwing handler must not reach the engine.
      }
    }, native.TextCallback);
  }
  return arena.struct(native.ChatRequest, {
    struct_size: native.ChatRequest.size,
    flags,
    messages: arena.structs(native.ChatMessage, encoded),
    message_count: encoded.length,
    json_schema: arena.str(asJson(options.jsonSchema, 'the JSON schema')),
    seed: BigInt(options.seed ?? 0),
    cancellation,
    on_text: onText,
    max_tokens: options.maxTokens ?? 0,
    temperature: options.temperature ?? 1,
    top_p: options.topP ?? 1,
    top_k: options.topK ?? 0,
    min_p: options.minP ?? 0,
    repetition_penalty: options.repetitionPenalty ?? 1,
    timeout_ms: options.timeoutMs ?? 0,
    message_size: native.ChatMessage.size,
    tools: arena.structs(
      native.Tool,
      tools.map((tool) => ({
        name: arena.str(tool.name, 'a tool name'),
        description: arena.str(tool.description),
        parameters: arena.str(asJson(tool.parameters, 'tool parameters')),
        flags: tool.strict ? 1 : 0,
      })),
    ),
    tool_count: tools.length,
    tool_choice: toolChoice,
    stop_count: stop.length,
    tool_choice_function: toolChoiceFunction,
    stop: arena.strs(stop, 'a stop string'),
    presence_penalty: options.presencePenalty ?? 0,
    frequency_penalty: options.frequencyPenalty ?? 0,
    logit_bias: bias.pointer,
    logit_bias_count: bias.count,
    on_audio: audioCallback(arena, options.onAudio),
    voice: arena.str(options.voice),
  });
}

/** The plain-object form of a `sharplight_chat_result`. */
export function readChatResult(pointer) {
  const raw = native.read(pointer, native.ChatResult);
  const toolCalls = [];
  const count = native.num(raw.tool_call_count);
  for (let i = 0; i < count && raw.tool_call_size; i++) {
    const call = native.read(native.at(raw.tool_calls, raw.tool_call_size, i), native.ToolCall, raw.tool_call_size);
    toolCalls.push({ id: call.id ?? '', name: call.name ?? '', arguments: call.arguments ?? '{}' });
  }
  return {
    text: raw.text ?? '',
    reasoning: raw.reasoning ?? null,
    finishReason: FINISH_REASONS[raw.finish_reason] ?? 'stop',
    promptTokens: raw.prompt_tokens ?? 0,
    cachedTokens: raw.cached_tokens ?? 0,
    generatedTokens: raw.generated_tokens ?? 0,
    queueMs: raw.queue_ms,
    prefillMs: raw.prefill_ms,
    decodeMs: raw.decode_ms,
    totalMs: raw.total_ms,
    toolCalls,
  };
}

/**
 * A streamed answer: `for await (const piece of stream)` gives the text pieces as they are generated; `stream.result` resolves to the
 * whole result (or rejects with the request's error). Leaving the loop early cancels the request.
 */
export class ChatStream {
  #pieces = [];
  #wake = null;
  #done = false;
  #error = null;
  #cancel = null;
  #cancelled = false;

  constructor(model, messages, options) {
    const onText = options.onText;
    this.result = model
      .chatWith(
        messages,
        {
          ...options,
          onText: (piece) => {
            this.#pieces.push(piece);
            onText?.(piece);
            this.#notify();
          },
        },
        (cancel) => {
          this.#cancel = cancel;
          if (cancel && this.#cancelled) {
            cancel();
          }
        },
      )
      .finally(() => {
        this.#done = true;
        this.#notify();
      });
    this.result.catch((error) => {
      this.#error = error;
    });
  }

  #notify() {
    const wake = this.#wake;
    this.#wake = null;
    wake?.();
  }

  /** Cancels the request (the result rejects with status "cancelled"). */
  cancel() {
    this.#cancelled = true;
    this.#cancel?.();
  }

  async *[Symbol.asyncIterator]() {
    try {
      for (;;) {
        if (this.#pieces.length > 0) {
          yield this.#pieces.shift();
          continue;
        }
        if (this.#done) {
          // Let the result's rejection handler run first.
          await this.result.catch(() => {});
          if (this.#error) {
            throw this.#error;
          }
          return;
        }
        await new Promise((resolve) => {
          this.#wake = resolve;
        });
      }
    } finally {
      if (!this.#done) {
        this.cancel();
        await this.result.catch(() => {});
      }
    }
  }
}
