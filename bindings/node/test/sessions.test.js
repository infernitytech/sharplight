// Live transcription, speech conversations, video chat parts and output buffers of embeddings / speech (#2118). Models (each test skips
// without its files; defaults as the Python / Rust tests'):
//   SHARPLIGHT_TEST_SPEECH_MODEL, SHARPLIGHT_TEST_SPEECH_WAV   whisper-tiny Q8_0 and jfk.wav ("country" in its transcript)
//   SHARPLIGHT_TEST_SPEAKING_MODEL   a chat model with its own voice (default ~/models/slm/tiny-random-qwen2_5-omni-speech.slm)
//   SHARPLIGHT_TEST_VIDEO_CHAT_MODEL a chat model that takes video (default ~/models/slm/tiny-random-qwen2_5-omni.slm)
//   SHARPLIGHT_TEST_CHAT_MODEL       the decoder embedder (default SmolLM2-135M Q8_0)
//   SHARPLIGHT_TEST_TTS_MODEL / _PROJECTOR  pocket-tts
import assert from 'node:assert/strict';
import path from 'node:path';
import { after, before, describe, test } from 'node:test';

import { LiveTranscription, SpeechConversation, readWav } from '../index.js';
import { createEngine, loadModel, modelPath, models, rejectsWith, skipWithout } from './helpers.js';

const speechPath = modelPath('SPEECH_MODEL', path.join(models, 'whisper-gguf/handy-computer/whisper-tiny-Q8_0.gguf'));
const speechWav = modelPath('SPEECH_WAV', path.join(models, 'audio/jfk.wav'));
const speakingPath = modelPath('SPEAKING_MODEL', path.join(models, 'slm/tiny-random-qwen2_5-omni-speech.slm'));
const videoChatPath = modelPath('VIDEO_CHAT_MODEL', path.join(models, 'slm/tiny-random-qwen2_5-omni.slm'));
const chatPath = modelPath('CHAT_MODEL', path.join(models, 'gguf/SmolLM2-135M/SmolLM2-135M.Q8_0.gguf'));
const ttsPath = modelPath('TTS_MODEL', path.join(models, 'tts/pocket-tts-gguf/pocket-tts-english-f32.gguf'));
const ttsProjector = ttsPath ? modelPath('TTS_PROJECTOR', path.join(path.dirname(ttsPath), 'mmproj-pocket-tts-english-f32.gguf')) : null;

/** `audio` in pieces of `seconds`. */
function pieces(audio, seconds) {
  const step = Math.round(audio.sampleRate * seconds) * audio.channels;
  const list = [];
  for (let start = 0; start < audio.samples.length; start += step) {
    list.push({ samples: audio.samples.subarray(start, start + step), sampleRate: audio.sampleRate, channels: audio.channels });
  }
  return list;
}

describe('live transcription', { skip: skipWithout(speechPath, speechWav) }, () => {
  let engine;
  let recognizer;
  let recording;

  before(async () => {
    engine = await createEngine();
    recognizer = await loadModel(engine, speechPath, 'speech-recognition');
    recording = await readWav(speechWav);
  });

  after(async () => {
    await engine?.close();
  });

  test('with a callback: final and partial updates, the transcript', async () => {
    const updates = [];
    const live = await recognizer.transcribeLive({ language: 'en', updateIntervalMs: 500, onUpdate: (u) => updates.push(u) });
    assert.ok(live instanceof LiveTranscription);
    // Half-second pushes, faster than real time and without awaiting each: they run in order.
    await Promise.all(pieces(recording, 0.5).map((piece) => live.push(piece)));
    const text = await live.finish();
    assert.ok(live.finished);
    assert.match(text.toLowerCase(), /country/);
    // The input's end confirms everything: what follows the last final update is at most an empty partial text.
    assert.equal(text, live.finalText);
    assert.ok(updates.some((u) => u.kind === 'final'));
    const lastFinal = updates.findLastIndex((u) => u.kind === 'final');
    assert.ok(updates.slice(lastFinal + 1).every((u) => u.text === ''));
    assert.equal(
      updates
        .filter((u) => u.kind === 'final')
        .map((u) => u.text)
        .join(''),
      text,
    );
    assert.ok(updates.every((u) => u.endMs >= u.startMs && u.receivedMs > 0));
    assert.throws(() => live.poll(), TypeError); // the updates went to the callback
    assert.equal(await live.finish(), text); // finishing again: the same outcome
    await rejectsWith(live.push(recording), 'invalid_state');
  });

  test('iterated: final updates only', async () => {
    const live = await recognizer.transcribeLive({ language: 'en', partials: false });
    const received = [];
    const consumer = (async () => {
      for await (const update of live) {
        received.push(update);
      }
    })();
    await live.push(recording);
    const text = await live.finish();
    await consumer;
    assert.match(text.toLowerCase(), /country/);
    assert.ok(received.length > 0 && received.every((u) => u.kind === 'final'));
    assert.equal(received.map((u) => u.text).join(''), text);
    assert.deepEqual(live.poll(), []);
    for await (const update of live) {
      assert.fail(`no update after the end: ${update.text}`);
    }
  });

  test('a throwing callback cancels; finish rejects with its error; the model takes the next one', async () => {
    const live = await recognizer.transcribeLive({
      language: 'en',
      updateIntervalMs: 200,
      onUpdate: () => {
        throw new RangeError('stop here');
      },
    });
    await live.push(recording).catch(() => {});
    await assert.rejects(live.finish(), /stop here/);
    // A second start while one runs is invalid_state; after the finish the model is free again.
    const again = await recognizer.transcribeLive({ language: 'en' });
    await rejectsWith(recognizer.transcribeLive({ language: 'en' }), 'invalid_state');
    await again.push(recording);
    assert.match((await again.finish()).toLowerCase(), /country/);
  });

  test('cancelled through the signal or cancel()', async () => {
    const controller = new AbortController();
    const live = await recognizer.transcribeLive({ language: 'en', signal: controller.signal });
    await live.push(recording);
    controller.abort();
    await rejectsWith(live.finish(), 'cancelled');

    const other = await recognizer.transcribeLive({ language: 'en' });
    await other.push(recording);
    other.cancel();
    await rejectsWith(other.finish(), 'cancelled');
    await rejectsWith(recognizer.transcribeLive({ signal: AbortSignal.abort() }), 'cancelled');
  });

  test('invalid arguments', async () => {
    const live = await recognizer.transcribeLive({ language: 'en' });
    await rejectsWith(live.push({ samples: new Float32Array(10) }), 'invalid_argument');
    await live.finish();
    await rejectsWith(recognizer.transcribeLive({ language: 'e\0n' }), 'invalid_argument');
  });
});

describe('model close and engine close end the sessions', { skip: skipWithout(speechPath, speechWav) }, () => {
  test('closing the model finishes its live transcription; closing the engine releases one', async () => {
    const engine = await createEngine();
    try {
      const recording = await readWav(speechWav);
      const model = await loadModel(engine, speechPath, 'speech-recognition');
      const live = await model.transcribeLive({ language: 'en' });
      await live.push(recording);
      await model.close();
      assert.ok(live.finished);
      await rejectsWith(live.push(recording), 'invalid_state');

      const second = await loadModel(engine, speechPath, 'speech-recognition');
      const running = await second.transcribeLive({ language: 'en' });
      await running.push(recording);
      await engine.close();
      await rejectsWith(running.finish(), 'invalid_state');
    } finally {
      await engine.close();
    }
  });
});

describe('speech conversations', { skip: skipWithout(speakingPath, speechWav) }, () => {
  let engine;
  let model;
  let recording;

  before(async () => {
    engine = await createEngine();
    // The random-weight tiny Qwen2.5-Omni with its talker and token2wav (a chat model with its own voice; turn-based). Its random reply
    // does not end on its own, so each conversation is cancelled after a few audio chunks.
    model = await loadModel(engine, speakingPath, undefined, { contextLength: 2048 });
    recording = await readWav(speechWav);
  });

  after(async () => {
    await engine?.close();
  });

  test('iterated: text and audio events in order', async () => {
    const conversation = await model.converse({ seed: 1 });
    assert.ok(conversation instanceof SpeechConversation);
    const events = [];
    const consumer = (async () => {
      for await (const event of conversation) {
        events.push(event);
        if (events.filter((e) => e.type === 'audio').length === 3) {
          conversation.cancel();
        }
      }
    })();
    await conversation.push(recording);
    await rejectsWith(conversation.finish(), 'cancelled');
    await consumer;
    const audio = events.filter((e) => e.type === 'audio');
    const texts = events.filter((e) => e.type === 'text');
    assert.ok(audio.length >= 3 && texts.length > 0);
    assert.equal(texts.map((t) => t.text).join(''), conversation.text);
    assert.ok(audio.every((a) => a.sampleRate > 0 && a.frames > 0 && a.samples.length === a.frames * a.channels));
    assert.deepEqual(
      audio.map((a) => a.startMs),
      audio.map((a) => a.startMs).sort((a, b) => a - b),
    );
  });

  test('callbacks, the signal aborted from one', async () => {
    const controller = new AbortController();
    const chunks = [];
    const conversation = await model.converse({
      seed: 1,
      signal: controller.signal,
      onAudio: (chunk) => {
        chunks.push(chunk);
        if (chunks.length === 2) {
          controller.abort();
        }
      },
    });
    await conversation.push({ samples: Array.from(recording.samples.subarray(0, 16000)), sampleRate: recording.sampleRate });
    await rejectsWith(conversation.finish(), 'cancelled');
    assert.ok(chunks.length >= 2);
    assert.throws(() => conversation.poll(), TypeError);
  });

  test('a throwing callback is the error of finish', async () => {
    const conversation = await model.converse({
      onText: () => {
        throw new SyntaxError('from onText');
      },
    });
    await conversation.push(recording);
    await assert.rejects(conversation.finish(), SyntaxError);
    await assert.rejects(conversation.finish(), SyntaxError); // finished: the same outcome
    await rejectsWith(model.converse({ listenAfter: false, listenAfterMs: 10 }), 'invalid_argument');
  });
});

describe('video chat parts', { skip: skipWithout(videoChatPath) }, () => {
  test('frames as images; fps is required', async () => {
    const engine = await createEngine();
    try {
      const model = await loadModel(engine, videoChatPath, undefined, { contextLength: 2048 });
      const frames = Array.from({ length: 4 }, (_, i) => ({ width: 56, height: 56, pixels: new Uint8Array(56 * 56 * 3).fill(40 * i) }));
      const plain = await model.chat('Describe the video.', { maxTokens: 4, temperature: 0 });
      const ask = (content) => model.chat([{ role: 'user', content }], { maxTokens: 4, temperature: 0 });
      const video = await ask([{ type: 'video', frames, fps: 2 }, 'Describe the video.']);
      assert.ok(video.promptTokens > plain.promptTokens + 8 && video.generatedTokens > 0);
      // The same frames as RGBA give the same prompt.
      const rgba = frames.map((frame) => {
        const pixels = new Uint8Array(56 * 56 * 4);
        for (let i = 0; i < 56 * 56; i++) {
          pixels.set(frame.pixels.subarray(3 * i, 3 * i + 3), 4 * i);
          pixels[4 * i + 3] = 255;
        }
        return { width: 56, height: 56, format: 'rgba', pixels };
      });
      const same = await ask([{ type: 'video', frames: rgba, fps: 2 }, 'Describe the video.']);
      assert.equal(same.promptTokens, video.promptTokens);
      assert.equal(same.text, video.text);
      await rejectsWith(ask([{ type: 'video', frames }]), 'invalid_argument');
      await rejectsWith(
        ask([{ type: 'video', frames: [{ width: 56, height: 56, pixels: new Uint8Array(10) }], fps: 2 }]),
        'invalid_argument',
      );
    } finally {
      await engine.close();
    }
  });
});

describe('output buffers', () => {
  test('embeddings into a caller array or a function', { skip: skipWithout(chatPath) }, async () => {
    const engine = await createEngine();
    try {
      const model = await loadModel(engine, chatPath, 'text-embedding', { contextLength: 512 });
      const plain = await model.embed(['hello', 'world']);
      const target = new Float32Array(2 * plain.dimensions + 8);
      const placed = await model.embed(['hello', 'world'], { output: target });
      assert.equal(placed.embeddings[1].buffer, target.buffer);
      assert.deepEqual(Array.from(target.subarray(plain.dimensions, 2 * plain.dimensions)), Array.from(plain.embeddings[1]));
      const sizes = [];
      const viaFunction = await model.embed('hello', { output: (bytes) => (sizes.push(bytes), new ArrayBuffer(bytes)) });
      assert.deepEqual(sizes, [plain.dimensions * 4]);
      assert.deepEqual(Array.from(viaFunction.embeddings[0]), Array.from(plain.embeddings[0]));
      await rejectsWith(model.embed(['hello', 'world'], { output: new Float32Array(3) }), 'invalid_argument');
      await assert.rejects(
        model.embed('hello', {
          output: () => {
            throw new EvalError('no memory here');
          },
        }),
        EvalError,
      );
    } finally {
      await engine.close();
    }
  });

  test('speech into a function', { skip: skipWithout(ttsPath, ttsProjector) }, async () => {
    const engine = await createEngine();
    try {
      const model = await loadModel(engine, ttsPath, 'speech-synthesis', { projector: ttsProjector });
      let given = null;
      const speech = await model.synthesizeSpeech('Hello there.', { seed: 1, output: (bytes) => (given = new Float32Array(bytes / 4)) });
      assert.ok(speech.frames > 0);
      assert.equal(speech.samples.buffer, given.buffer);
    } finally {
      await engine.close();
    }
  });
});
