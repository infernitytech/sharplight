// Live transcription and speech conversations (docs/c-api.md, the sections of the same names): sessions that take audio as it arrives
// and deliver results through callbacks on an engine thread (koffi relays them to the main thread; the engine thread waits).
import * as native from './native.js';
import { SharplightError } from './errors.js';
import { audioArgs } from './audio.js';

const TRANSCRIBE_TRANSLATE = 1;
const LIVE_NO_PARTIALS = 2;
const CONVERSATION_SEED = 1;
const CONVERSATION_SAMPLING = 2;
const CONVERSATION_NO_LISTEN_AFTER = 4;
const KINDS = ['partial', 'final'];
const END = Symbol('end');

function invalid(message) {
  return new SharplightError('invalid_argument', message);
}

/**
 * What live transcriptions and conversations share: the handle (released by finish), the arena holding the options and the callbacks
 * for the session's whole lifetime (not one call: the callbacks come until finish returned), an own cancellation (the `signal` option
 * cancels it), pushes in order, and a queue of events for iteration when no callback was given.
 */
class AudioSession {
  #model;
  #handle = null;
  #arena = new native.Arena();
  #cancellation = null;
  #signal = null;
  #abort = null;
  #chain = Promise.resolve();
  #finishing = null;
  #released = false;
  #queue = null;
  #waiters = [];
  /** The error of a callback (it cancels the session; finish rejects with it). */
  #error = null;

  /** @hideconstructor */
  constructor(model, queued, signal) {
    this.#model = model;
    this.#queue = queued ? [] : null;
    this.#signal = signal ?? null;
  }

  /** @internal Starts the session: `options(arena, cancellation)` gives the options struct. */
  async start(startName, options) {
    if (this.#signal?.aborted) {
      throw new SharplightError('cancelled', 'the operation was aborted', { cause: this.#signal.reason });
    }
    [this.#cancellation] = native.callSync('sharplight_cancellation_create', [], 1);
    try {
      const raw = options(this.#arena, this.#cancellation);
      const [handle] = await native.callAsync(startName, [this.#model.handle, raw], 1);
      this.#handle = handle;
    } catch (error) {
      this.#release();
      throw error;
    }
    this.#model.track(this);
    if (this.#signal) {
      this.#abort = () => this.cancel();
      this.#signal.addEventListener('abort', this.#abort, { once: true });
    }
  }

  /** @internal Runs a callback body: an exception is kept, cancels the session and is finish()'s error; it never reaches the engine. */
  guard(body) {
    if (this.#error !== null) {
      return;
    }
    try {
      body();
    } catch (error) {
      this.#error = error;
      this.cancel();
    }
  }

  /** @internal Hands an event to the iterator (sessions without callbacks). */
  emit(event) {
    if (this.#queue === null) {
      return;
    }
    const waiter = this.#waiters.shift();
    if (waiter) {
      waiter(event);
    } else {
      this.#queue.push(event);
    }
  }

  /** The name of the push / finish functions. */
  get pushName() {
    throw new Error('abstract');
  }

  get finishName() {
    throw new Error('abstract');
  }

  /**
   * Pushes audio (`{ samples, sampleRate, channels = 1 }`, interleaved floats; any rate and channel count, also changing between
   * pushes). Resolves once the engine took a copy (at once: the audio is processed on the engine's threads). Pushes run in the order
   * they were made, also without awaiting each.
   * @param {import('../index.js').AudioInput} audio
   */
  push(audio) {
    if (this.#finishing !== null) {
      return Promise.reject(new SharplightError('invalid_state', 'the session is finished'));
    }
    const arena = new native.Arena();
    let args;
    try {
      args = audioArgs(arena, audio);
    } catch (error) {
      return Promise.reject(error);
    }
    const pushed = this.#chain.then(async () => {
      try {
        if (this.#released) {
          throw new SharplightError('invalid_state', 'the session is finished');
        }
        await native.callAsync(this.pushName, [this.#handle, ...args]);
      } catch (error) {
        throw this.#error ?? error;
      } finally {
        arena.release();
      }
    });
    this.#chain = pushed.catch(() => {});
    return pushed;
  }

  /**
   * Ends the input, waits until the rest is delivered and releases the session. Rejects with the session's error (an exception of a
   * callback; status "cancelled" after cancel() or the signal). Finishing again returns the first finish's outcome.
   */
  finish() {
    this.#finishing ??= this.#chain.then(async () => {
      try {
        if (!this.#released) {
          await native.callAsync(this.finishName, [this.#handle]);
        }
      } catch (error) {
        throw this.#error ?? error;
      } finally {
        this.#release();
      }
      if (this.#error !== null) {
        throw this.#error;
      }
    });
    return this.#finishing;
  }

  /**
   * Stops the session soon (also while finish() waits, e.g. from a callback); finish() then rejects with status "cancelled". Nothing to
   * do once it is released.
   */
  cancel() {
    if (this.#cancellation !== null && !this.#released) {
      try {
        native.callSync('sharplight_cancellation_cancel', [this.#cancellation]);
      } catch {
        // Nothing to report: finish reports.
      }
    }
  }

  /** Whether finish() was called. */
  get finished() {
    return this.#finishing !== null;
  }

  /** @internal The engine destroyed the session with itself (the handle is stale): mark it released without a finish call. */
  detach() {
    this.#released = true;
    this.#finishing ??= Promise.reject(new SharplightError('invalid_state', 'the engine was closed'));
    this.#finishing.catch(() => {});
  }

  /** @internal After the engine's destroy returned: no callback comes any more, the memory can go. */
  releaseDetached() {
    this.#release();
  }

  #release() {
    this.#released = true;
    this.#model.untrack(this);
    this.#signal?.removeEventListener('abort', this.#abort);
    if (this.#cancellation !== null) {
      native.callSync('sharplight_cancellation_destroy', [this.#cancellation]);
      this.#cancellation = null;
    }
    this.#arena.release();
    if (this.#queue !== null) {
      for (const waiter of this.#waiters.splice(0)) {
        waiter(END);
      }
      this.#queue.push(END);
    }
  }

  /**
   * The events of a session started without callbacks, in order; the iteration ends once finish() returned (iterate in another async
   * function than the one that pushes and finishes, or after finishing).
   */
  async *[Symbol.asyncIterator]() {
    if (this.#queue === null) {
      throw new TypeError('the events go to the callbacks given at the start; iterate a session started without them');
    }
    for (;;) {
      const event = this.#queue.length > 0 ? this.#queue.shift() : await new Promise((resolve) => this.#waiters.push(resolve));
      if (event === END) {
        this.#queue.unshift(END); // later iterations end at once too
        return;
      }
      yield event;
    }
  }

  /** The events delivered and not iterated yet, without waiting (sessions without callbacks). */
  poll() {
    if (this.#queue === null) {
      throw new TypeError('the events go to the callbacks given at the start');
    }
    const events = [];
    while (this.#queue.length > 0 && this.#queue[0] !== END) {
      events.push(this.#queue.shift());
    }
    return events;
  }

  /** `await using`: finishes; when finishing fails the error is thrown. */
  async [Symbol.asyncDispose]() {
    await this.finish();
  }
}

/**
 * A live transcription (`model.transcribeLive()`): audio pushed as it arrives, text coming back while it runs. Updates go to `onUpdate`
 * or, without it, into the session: `for await (const update of live)`.
 */
export class LiveTranscription extends AudioSession {
  #final = '';
  #partial = '';

  get pushName() {
    return 'sharplight_live_transcription_push';
  }

  get finishName() {
    return 'sharplight_live_transcription_finish';
  }

  /** @internal */
  static async start(model, options = {}) {
    const onUpdate = options.onUpdate ?? null;
    const live = new LiveTranscription(model, onUpdate === null, options.signal);
    const callback = (_user, pointer) => {
      const raw = native.read(pointer, native.TranscriptUpdate);
      const update = {
        kind: KINDS[raw.kind] ?? 'partial',
        text: raw.text ?? '',
        startMs: raw.start_ms,
        endMs: raw.end_ms,
        receivedMs: raw.received_ms,
        language: raw.language ?? null,
      };
      if (update.kind === 'final') {
        live.#final += update.text;
        live.#partial = '';
      } else {
        live.#partial = update.text;
      }
      if (onUpdate !== null) {
        live.guard(() => onUpdate(update));
      } else {
        live.emit(update);
      }
    };
    await live.start('sharplight_live_transcription_start', (arena, cancellation) =>
      arena.struct(native.LiveTranscriptionOptions, {
        struct_size: native.LiveTranscriptionOptions.size,
        flags: (options.translate ? TRANSCRIBE_TRANSLATE : 0) | (options.partials === false ? LIVE_NO_PARTIALS : 0),
        language: arena.str(options.language, 'the language'),
        prompt: arena.str(options.prompt, 'the prompt'),
        cancellation,
        on_update: arena.callback(callback, native.TranscriptCallback),
        update_interval_ms: options.updateIntervalMs ?? 0,
        max_pending_audio_ms: options.maxPendingAudioMs ?? 0,
        agreement_passes: options.agreementPasses ?? 0,
      }),
    );
    return live;
  }

  /** Ends the input, waits for the last (final) updates and releases the transcription; resolves to the whole transcript. */
  async finish() {
    await super.finish();
    return this.text;
  }

  /** The transcript so far: every final text followed by the latest partial text. */
  get text() {
    return this.#final + this.#partial;
  }

  /** The confirmed part of the transcript (it never changes). */
  get finalText() {
    return this.#final;
  }
}

/**
 * A spoken conversation (`model.converse()`): the user's audio pushed as it arrives, the model's spoken reply and its text coming back.
 * A speech-to-speech model (Moshi) listens and speaks at once; a chat model with its own voice (Qwen2.5-Omni, MiniCPM-o) takes the
 * pushed audio as one user turn and replies after finish() ended the input. The reply goes to `onText` / `onAudio`, or without either
 * into the session: `for await (const event of conversation)` gives `{ type: 'text', text, timeMs }` and `{ type: 'audio', ...chunk }`.
 */
export class SpeechConversation extends AudioSession {
  #text = '';

  get pushName() {
    return 'sharplight_speech_conversation_push';
  }

  get finishName() {
    return 'sharplight_speech_conversation_finish';
  }

  /** @internal */
  static async start(model, options = {}) {
    const onText = options.onText ?? null;
    const onAudio = options.onAudio ?? null;
    const queued = onText === null && onAudio === null;
    const conversation = new SpeechConversation(model, queued, options.signal);
    let flags = 0;
    if (options.seed !== undefined && options.seed !== null) {
      flags |= CONVERSATION_SEED;
    }
    const sampling = ['audioTemperature', 'audioTopK', 'audioTopP', 'textTemperature', 'textTopK', 'textTopP'];
    const sampled = sampling.some((name) => options[name] !== undefined && options[name] !== null);
    if (sampled) {
      // One value set means all of them: the unset ones take Moshi's defaults (audio 0.8 / top-k 250, text 0.7 / top-k 25).
      flags |= CONVERSATION_SAMPLING;
    }
    if (options.listenAfter === false) {
      if (options.listenAfterMs) {
        throw invalid('listenAfter: false takes no listenAfterMs');
      }
      flags |= CONVERSATION_NO_LISTEN_AFTER;
    }
    const text = (_user, piece, timeMs) => {
      const event = { type: 'text', text: piece ?? '', timeMs };
      conversation.#text += event.text;
      if (onText !== null) {
        conversation.guard(() => onText(event));
      } else if (queued) {
        conversation.emit(event);
      }
    };
    const audio = (_user, pointer) => {
      if (onAudio === null && !queued) {
        return;
      }
      const raw = native.read(pointer, native.AudioChunk);
      const frames = native.num(raw.frames);
      const chunk = {
        samples: native.copyArray(raw.samples, frames * raw.channels, Float32Array),
        channels: raw.channels,
        sampleRate: raw.sample_rate ?? 0,
        frames,
        startMs: raw.start_ms,
      };
      if (onAudio !== null) {
        conversation.guard(() => onAudio(chunk));
      } else {
        conversation.emit({ type: 'audio', ...chunk });
      }
    };
    await conversation.start('sharplight_speech_conversation_start', (arena, cancellation) =>
      arena.struct(native.SpeechConversationOptions, {
        struct_size: native.SpeechConversationOptions.size,
        flags,
        voice: arena.str(options.voice, 'the voice'),
        cancellation,
        on_text: arena.callback(text, native.ConversationTextCallback),
        on_audio: arena.callback(audio, native.AudioCallback),
        seed: BigInt(options.seed ?? 0),
        listen_after_ms: options.listenAfterMs ?? 0,
        chunk_frames: options.chunkFrames ?? 0,
        audio_temperature: sampled ? (options.audioTemperature ?? 0.8) : 0,
        audio_top_k: sampled ? (options.audioTopK ?? 250) : 0,
        audio_top_p: sampled ? (options.audioTopP ?? 0) : 0,
        text_temperature: sampled ? (options.textTemperature ?? 0.7) : 0,
        text_top_k: sampled ? (options.textTopK ?? 25) : 0,
        text_top_p: sampled ? (options.textTopP ?? 0) : 0,
      }),
    );
    return conversation;
  }

  /** The text the model has spoken so far. */
  get text() {
    return this.#text;
  }
}
