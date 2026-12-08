// Tests against the library (SHARPLIGHT_LIBRARY or the system's search path) and small models; each skips without what it needs.
//   SHARPLIGHT_TEST_CHAT_MODEL        a small GGUF chat model (default ~/models/gguf/SmolLM2-135M/SmolLM2-135M.Q8_0.gguf); also the
//                                     decoder embedder and reranker
//   SHARPLIGHT_TEST_SPEECH_MODEL      a speech recognition GGUF (default ~/models/whisper-gguf/handy-computer/whisper-tiny-Q8_0.gguf)
//   SHARPLIGHT_TEST_SPEECH_WAV        a recording of it (default ~/models/audio/jfk.wav; "country" must be in its transcript)
//   SHARPLIGHT_TEST_TTS_MODEL         a speech synthesis GGUF, its projector in SHARPLIGHT_TEST_TTS_PROJECTOR (default pocket-tts english f32)
//   SHARPLIGHT_TEST_CLASSIFIER_MODEL  a text classification .slm (no default: skips without it)
//   SHARPLIGHT_TEST_DEVICE            the device of every model (default cpu)
//   SHARPLIGHT_TEST_STORAGE           the engine's storage root (default: a folder in the temp folder)
//   SHARPLIGHT_TEST_PLATFORM_PACKAGE  1: the library must come from the installed @sharplight/native-* package (tools/ci-test.sh)
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { after, before, describe, test } from 'node:test';

import { ABI_VERSION, Engine, SharplightError, abiVersion, libraryAvailable, libraryPath, readWav, version } from '../index.js';
import { platformPackageLibrary } from '../lib/native.js';

const available = libraryAvailable();
const skipLibrary = !available && 'the Sharplight library was not found (SHARPLIGHT_LIBRARY)';
const device = process.env.SHARPLIGHT_TEST_DEVICE || 'cpu';
const storage = process.env.SHARPLIGHT_TEST_STORAGE || path.join(os.tmpdir(), 'sharplight-node-tests');
const home = os.homedir();

function modelPath(variable, fallback) {
  const value = process.env[variable] || fallback;
  return value && fs.existsSync(value) ? value : null;
}

const chatPath = modelPath('SHARPLIGHT_TEST_CHAT_MODEL', path.join(home, 'models/gguf/SmolLM2-135M/SmolLM2-135M.Q8_0.gguf'));
const speechPath = modelPath('SHARPLIGHT_TEST_SPEECH_MODEL', path.join(home, 'models/whisper-gguf/handy-computer/whisper-tiny-Q8_0.gguf'));
const speechWav = modelPath('SHARPLIGHT_TEST_SPEECH_WAV', path.join(home, 'models/audio/jfk.wav'));
const ttsPath = modelPath('SHARPLIGHT_TEST_TTS_MODEL', path.join(home, 'models/tts/pocket-tts-gguf/pocket-tts-english-f32.gguf'));
const ttsProjector = ttsPath
  ? modelPath('SHARPLIGHT_TEST_TTS_PROJECTOR', path.join(path.dirname(ttsPath), 'mmproj-pocket-tts-english-f32.gguf'))
  : null;
const classifierPath = modelPath('SHARPLIGHT_TEST_CLASSIFIER_MODEL', null);

function skipWithout(...paths) {
  if (!available) {
    return skipLibrary;
  }
  return paths.every(Boolean) ? false : 'model files missing';
}

async function rejectsWith(promise, status) {
  await assert.rejects(promise, (error) => {
    assert.ok(error instanceof SharplightError, `${error}`);
    assert.equal(error.status, status, error.message);
    assert.ok(error.message.length > 0);
    return true;
  });
}

const cosine = (a, b) => {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / Math.sqrt(na * nb);
};

describe('engine', { skip: skipLibrary }, () => {
  let engine;
  before(async () => {
    engine = await Engine.create({ storageRoot: storage, logLevel: 'warning' });
  });
  after(async () => {
    await engine?.close();
  });

  test('versions', () => {
    assert.equal(abiVersion(), ABI_VERSION);
    assert.ok(version().length > 0);
    assert.ok(libraryPath());
  });

  test('the library comes from the platform package', { skip: process.env.SHARPLIGHT_TEST_PLATFORM_PACKAGE !== '1' && 'SHARPLIGHT_TEST_PLATFORM_PACKAGE is not 1' }, () => {
    const expected = platformPackageLibrary();
    assert.ok(expected, 'the platform package is not installed');
    assert.equal(libraryPath(), expected);
  });

  test('devices list the CPU', async () => {
    const devices = await engine.devices();
    const cpu = devices.find((d) => d.provider === 'cpu');
    assert.ok(cpu, JSON.stringify(devices));
    assert.equal(cpu.kind, 'cpu');
    assert.ok(cpu.id.startsWith('cpu'));
    assert.ok(cpu.totalMemory > 0);
    assert.ok(Number(cpu.capabilities.threads) > 0, JSON.stringify(cpu.capabilities)); // #2395
    assert.equal((await engine.selectDevice('cpu')).id, cpu.id);
  });

  test('an unknown device is an invalid argument', async () => {
    await rejectsWith(engine.selectDevice('no-such-device'), 'invalid_argument');
  });

  test('an unknown provider is refused', async () => {
    await rejectsWith(Engine.create({ storageRoot: storage, providers: ['no-such-provider'] }), 'invalid_argument');
  });

  test('a missing model is a file error', async () => {
    await assert.rejects(
      engine.loadModel({ path: path.join(storage, 'missing.gguf'), device }),
      (error) => error.status === 'file' && error.message.includes('missing.gguf'),
    );
  });

  test('no restart required', async () => {
    assert.equal((await engine.restartRequired()).restartRequired, false);
  });

  test('a string with a NUL is an invalid argument', async () => {
    await rejectsWith(engine.selectDevice('cpu\0'), 'invalid_argument');
  });

  test('the log callback receives messages', async () => {
    const lines = [];
    const logged = await Engine.create({ storageRoot: storage, logLevel: 'debug', onLog: (level, category, message) => lines.push([level, category, message]) });
    try {
      await logged.devices();
    } finally {
      await logged.close();
    }
    assert.ok(lines.length > 0);
    assert.ok(lines.every(([level]) => ['trace', 'debug', 'info', 'warning', 'error'].includes(level)));
  });
});

describe('chat', { skip: skipWithout(chatPath) }, () => {
  let engine;
  let model;
  before(async () => {
    engine = await Engine.create({ storageRoot: storage, logLevel: 'warning' });
    model = await engine.loadModel({ path: chatPath, device, contextLength: 1024, slots: 4 });
  });
  after(async () => {
    await engine?.close();
  });

  test('plan-fit', async () => {
    const fit = await engine.planFit({ path: chatPath, device });
    assert.ok(fit.requiredBytes > 0 && fit.weightBytes > 0);
    assert.ok(fit.deviceId.startsWith(device.split(':')[0]));
    assert.ok(['fits', 'fits_after_unloading', 'needs_offload', 'does_not_fit'].includes(fit.verdict));
  });

  test('a load reports progress and statistics', async () => {
    const second = await engine.createModel({ path: chatPath, device, contextLength: 512, slots: 1 });
    try {
      assert.equal((await second.info()).state, 'unloaded');
      await rejectsWith(second.chat('Hi'), 'invalid_state');
      const phases = [];
      await second.load({ onProgress: (progress) => phases.push(progress.phase) });
      assert.equal(phases.at(-1), 'ready');
      const info = await second.info();
      assert.equal(info.state, 'loaded');
      assert.ok(info.deviceId.startsWith(device.split(':')[0]));
      assert.ok((await second.loadStatistics()).deviceCount >= 1);
      assert.equal((await second.taskInfo()).task, 'chat');
      await second.unload();
      assert.equal((await second.info()).state, 'unloaded');
    } finally {
      await second.close();
    }
    await rejectsWith(second.info(), 'invalid_state');
  });

  test('a throwing progress handler does not stop the load', async () => {
    const third = await engine.loadModel({
      path: chatPath,
      device,
      contextLength: 512,
      slots: 1,
      onProgress: () => {
        throw new Error('boom');
      },
    });
    assert.equal((await third.info()).state, 'loaded');
    await third.close();
  });

  test('a cancelled load', async () => {
    const fourth = await engine.createModel({ path: chatPath, device, contextLength: 512, slots: 1 });
    try {
      const controller = new AbortController();
      controller.abort(new Error('not now'));
      await rejectsWith(fourth.load({ signal: controller.signal }), 'cancelled');
      const cancelling = new AbortController();
      const load = fourth.load({ signal: cancelling.signal, onProgress: () => cancelling.abort() });
      await assert.rejects(load, (error) => error.status === 'cancelled' && error.name === 'AbortError');
    } finally {
      await fourth.close();
    }
  });

  test('chat', async () => {
    const result = await model.chat('What is the capital of France?', { maxTokens: 16, temperature: 0 });
    assert.ok(result.text.length > 0);
    assert.ok(result.promptTokens > 0 && result.generatedTokens > 0 && result.generatedTokens <= 16);
    assert.ok(['stop', 'length'].includes(result.finishReason));
    assert.ok(result.totalMs > 0);
    assert.deepEqual(result.toolCalls, []);
  });

  test('onText pieces make the text', async () => {
    let pieces = '';
    const result = await model.chat([{ role: 'system', content: 'You are terse.' }, 'Say hello.'], {
      maxTokens: 16,
      temperature: 0,
      onText: (piece) => {
        pieces += piece;
      },
    });
    assert.equal(pieces, result.text);
  });

  test('stream', async () => {
    const stream = model.stream('Tell me a story.', { maxTokens: 24, temperature: 0 });
    let text = '';
    for await (const piece of stream) {
      text += piece;
    }
    const result = await stream.result;
    assert.equal(result.text, text);
    assert.ok(result.generatedTokens > 0);
  });

  test('leaving a stream early cancels it', async () => {
    const stream = model.stream('Count from one to one hundred.', { maxTokens: 200, temperature: 0 });
    let first = null;
    for await (const piece of stream) {
      first = piece;
      break;
    }
    assert.ok(first !== null);
    await rejectsWith(stream.result, 'cancelled');
    assert.ok((await model.chat('Hi', { maxTokens: 4 })).text !== undefined);
  });

  test('a throwing onText handler does not stop the request', async () => {
    const result = await model.chat('Hi', {
      maxTokens: 4,
      onText: () => {
        throw new Error('boom');
      },
    });
    assert.ok(result.generatedTokens > 0);
  });

  test('cancellation from the callback and before the call', async () => {
    const controller = new AbortController();
    await rejectsWith(model.chat('Count to a hundred.', { maxTokens: 100, signal: controller.signal, onText: () => controller.abort() }), 'cancelled');
    await rejectsWith(model.chat('Hi', { signal: AbortSignal.abort() }), 'cancelled');
  });

  test('JSON schema', async () => {
    const schema = { type: 'object', properties: { city: { type: 'string' }, population: { type: 'integer' } }, required: ['city', 'population'] };
    const result = await model.chat('Name a city.', { jsonSchema: schema, maxTokens: 64, temperature: 0 });
    assert.ok(result.text.trimStart().startsWith('{'), result.text);
    if (result.finishReason === 'stop') {
      const value = JSON.parse(result.text);
      assert.equal(typeof value.city, 'string');
      assert.equal(typeof value.population, 'number');
    }
  });

  test('stop strings and seed', async () => {
    const options = { maxTokens: 16, seed: 7, temperature: 0.8 };
    assert.equal((await model.chat('Say something.', options)).text, (await model.chat('Say something.', options)).text);
    const stopped = await model.chat('List: a, b, c, d', { maxTokens: 32, temperature: 0, stop: ',' });
    assert.ok(!stopped.text.includes(','), stopped.text);
  });

  test('tools, a replayed call and its result', async () => {
    const weather = {
      name: 'weather',
      description: 'The weather in a city',
      parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
    };
    const result = await model.chat("What's the weather in Paris?", { tools: [weather], toolChoice: 'required', maxTokens: 48, temperature: 0 });
    if (result.finishReason === 'tool_calls') {
      assert.equal(result.toolCalls[0].name, 'weather');
      assert.ok(result.toolCalls[0].arguments.startsWith('{'));
    }
    const replay = await model.chat(
      [
        { role: 'user', content: "What's the weather in Paris?" },
        { role: 'assistant', content: null, toolCalls: [{ id: 'call_1', name: 'weather', arguments: { city: 'Paris' } }] },
        { role: 'tool', toolCallId: 'call_1', content: '{"temperature": 21}' },
      ],
      { tools: [weather], maxTokens: 8, temperature: 0 },
    );
    assert.ok(replay.promptTokens > 0);
  });

  test('message parts and logit bias', async () => {
    const result = await model.chat([{ role: 'user', content: [{ type: 'text', text: 'Say' }, ' hello.'] }], {
      maxTokens: 4,
      logitBias: { 0: -100 },
      presencePenalty: 0.5,
    });
    assert.ok(result.promptTokens > 0);
  });

  test('concurrent requests', async () => {
    const results = await Promise.all([0, 1, 2, 3].map((i) => model.chat(`Number ${i}:`, { maxTokens: 8, temperature: 0 })));
    assert.equal(results.length, 4);
    results.forEach((result) => assert.ok(result.generatedTokens > 0));
  });

  test('warm-up', async () => {
    const system = { role: 'system', content: 'You are a helpful assistant who answers in one short sentence.' };
    const warm = await model.warmUp([system]);
    assert.equal(warm.text, '');
    assert.ok(warm.promptTokens > 0);
    assert.ok((await model.chat([system, 'Hi'], { maxTokens: 4 })).text !== undefined);
  });

  test('a closed model is an invalid state', async () => {
    const fifth = await engine.loadModel({ path: chatPath, device, contextLength: 512, slots: 1 });
    await fifth.close();
    await fifth.close();
    await rejectsWith(fifth.chat('Hi'), 'invalid_state');
  });
});

describe('text tasks', { skip: skipWithout(chatPath) }, () => {
  let engine;
  before(async () => {
    engine = await Engine.create({ storageRoot: storage, logLevel: 'warning' });
  });
  after(async () => {
    await engine?.close();
  });

  test('embed', async () => {
    const model = await engine.loadModel({ path: chatPath, task: 'text-embedding', device });
    const result = await model.embed(['The cat sat on the mat.', 'A cat was sitting on a mat.', 'Stock markets fell sharply.']);
    assert.equal(result.embeddings.length, 3);
    assert.equal(result.dimensions, (await model.taskInfo()).dimensions);
    assert.ok(result.tokenCounts.every((count) => count > 0));
    const [a, b, c] = result.embeddings;
    assert.ok(cosine(a, b) > cosine(a, c));
    await rejectsWith(model.chat('Hi'), 'model_unsupported');
    await rejectsWith(model.embed([]), 'invalid_argument');
    await model.close();
  });

  test('rerank', async () => {
    const model = await engine.loadModel({ path: chatPath, task: 'text-reranking', device });
    const result = await model.rerank('cats', ['The cat sat on the mat.', 'Stock markets fell.']);
    assert.equal(result.scores.length, 2);
    assert.ok(result.scores.every((score) => score >= 0 && score <= 1));
    assert.equal(result.ranking.length, 2);
    await model.close();
  });

  test('classify text', { skip: skipWithout(classifierPath) }, async () => {
    const model = await engine.loadModel({ path: classifierPath, task: 'text-classification', device });
    const labels = (await model.taskInfo()).labels;
    const result = await model.classifyText(['I love it.', 'I hate it.'], { topK: 1 });
    assert.equal(result.texts.length, 2);
    assert.ok(labels.includes(result.texts[0].labels[0].label));
    await model.close();
  });
});

describe('speech', () => {
  let engine;
  before(async () => {
    if (available) {
      engine = await Engine.create({ storageRoot: storage, logLevel: 'warning' });
    }
  });
  after(async () => {
    await engine?.close();
  });

  test('transcribe', { skip: skipWithout(speechPath, speechWav) }, async () => {
    const model = await engine.loadModel({ path: speechPath, task: 'speech-recognition', device });
    const result = await model.transcribe(await readWav(speechWav), { language: 'en' });
    assert.ok(result.text.toLowerCase().includes('country'), result.text);
    assert.ok(result.segments.length > 0 && result.durationMs > 1000);
    assert.equal((await model.taskInfo()).sampleRate, 16000);
    await model.close();
  });

  test('synthesize speech', { skip: skipWithout(ttsPath, ttsProjector) }, async () => {
    const model = await engine.loadModel({ path: ttsPath, projector: ttsProjector, task: 'speech-synthesis', device });
    const voices = (await model.taskInfo()).voices;
    let frames = 0;
    const speech = await model.synthesizeSpeech('Hello there.', {
      voice: voices[0],
      onAudio: (chunk) => {
        frames += chunk.frames;
      },
    });
    assert.ok(frames > 0);
    assert.equal(frames, speech.frames);
    assert.ok(speech.sampleRate > 0 && speech.frames > 1000);
    assert.equal(speech.samples.length, speech.frames * speech.channels);
    await model.close();
  });
});
