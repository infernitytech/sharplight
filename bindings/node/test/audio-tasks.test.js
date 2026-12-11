// Audio tasks (#2118, mirroring bindings/python/tests/test_audio_tasks.py): voice activity, codecs, audio generation, and (with their
// SHARPLIGHT_TEST_* model variables) audio embeddings, separation and music generation. Each test skips without what it needs.
//   SHARPLIGHT_TEST_VAD_MODEL, _CODEC_MODEL, _AUDIO_GENERATION_MODEL   default ~/models/python-tests/{silero,encodec,stable-audio}.slm
//   SHARPLIGHT_TEST_VAD_STREAM_MODEL   default ~/models/audio-models/silero-vad/silero-vad-v6.3.gguf (artifact refs/silero-vad-issue-2873.tar.gz)
//   SHARPLIGHT_TEST_AUDIO_EMBED_MODEL, _SEPARATION_MODEL, _MUSIC_MODEL no default
//   SHARPLIGHT_TEST_LANGUAGE_ID_MODEL   default ~/models/audio-models/lang-id-voxlingua107-ecapa.slm (artifact
//                                      models/lang-id-voxlingua107-ecapa.tar.gz, converted with sharplight-convert convert)
import assert from 'node:assert/strict';
import path from 'node:path';
import { after, before, describe, test } from 'node:test';

import { readWav } from '../index.js';
import { identifyLanguage } from '../lib/audio-tasks.js';
import { createEngine, loadModel, models, modelPath, rejectsWith, skipWithout, tone } from './helpers.js';

const pythonTests = path.join(models, 'python-tests');
const recordingPath = modelPath('SPEECH_WAV', path.join(models, 'audio', 'jfk.wav'));
const vadPath = modelPath('VAD_MODEL', path.join(pythonTests, 'silero.slm'));
const codecPath = modelPath('CODEC_MODEL', path.join(pythonTests, 'encodec.slm'));
const generationPath = modelPath('AUDIO_GENERATION_MODEL', path.join(pythonTests, 'stable-audio.slm'));
const embedPath = modelPath('AUDIO_EMBED_MODEL', null);
const separationPath = modelPath('SEPARATION_MODEL', null);
const musicPath = modelPath('MUSIC_MODEL', null);
const vadStreamPath = modelPath('VAD_STREAM_MODEL', path.join(models, 'audio-models', 'silero-vad', 'silero-vad-v6.3.gguf'));
const languageIdPath = modelPath('LANGUAGE_ID_MODEL', path.join(models, 'audio-models', 'lang-id-voxlingua107-ecapa.slm'));
const frenchPath = modelPath('FRENCH_WAV', path.join(models, 'audio', 'fleurs-fr-1913-cut.wav'));

describe('audio tasks', { skip: skipWithout() }, () => {
  let engine;
  before(async () => {
    engine = await createEngine();
  });
  after(async () => {
    await engine?.close();
  });

  test('detectVoice finds the speech of a recording', { skip: skipWithout(vadPath, recordingPath) }, async () => {
    const model = await loadModel(engine, vadPath, 'voice-activity');
    const audio = await readWav(recordingPath);
    const result = await model.detectVoice(audio);
    assert.ok(result.segments.length >= 2 && result.durationMs > 10000 && result.frameMs > 0);
    const first = result.segments[0];
    assert.ok(first.startMs >= 0 && first.startMs < first.endMs && first.startFrame < first.endFrame);
    assert.ok(first.probability >= 0.5 && first.probability <= 1);
    assert.ok(result.probabilities instanceof Float32Array);
    assert.ok(Math.abs(result.probabilities.length - result.durationMs / result.frameMs) <= 2);

    const same = await model.detectVoice({ samples: Array.from(audio.samples), sampleRate: audio.sampleRate, channels: audio.channels });
    assert.deepEqual(
      same.segments.map((s) => s.startFrame),
      result.segments.map((s) => s.startFrame),
    );
    const unpadded = await model.detectVoice(audio, { speechPadMs: 0 });
    assert.ok(unpadded.segments[0].startMs >= first.startMs);
    const silence = await model.detectVoice({ samples: new Float32Array(16000), sampleRate: 16000 });
    assert.equal(silence.segments.length, 0);
  });

  const streamCase = { skip: skipWithout(vadStreamPath, recordingPath) };
  test('a voice activity stream fed in uneven pieces gives the detectVoice probabilities', streamCase, async () => {
    const model = await loadModel(engine, vadStreamPath, 'voice-activity');
    const audio = await readWav(recordingPath);
    assert.equal(audio.channels, 1);
    const expected = (await model.detectVoice(audio)).probabilities;
    assert.ok(expected.length > 100);
    const stream = await model.createVoiceActivityStream(audio.sampleRate);
    const info = await stream.info();
    assert.ok(info.sampleRate === audio.sampleRate && info.detectorSampleRate === audio.sampleRate && info.frameSamples > 0);
    assert.ok(Math.abs(info.frameMs - (info.frameSamples * 1000) / info.detectorSampleRate) < 1e-6);
    const pieces = [1, 300, 777, 4096, 5003];
    const actual = [];
    for (let position = 0, i = 0; position < audio.samples.length; i++) {
      const count = Math.min(pieces[i % pieces.length], audio.samples.length - position);
      const needed = await stream.frameCount(count);
      const piece = await stream.push(audio.samples.subarray(position, position + count));
      assert.ok(piece instanceof Float32Array && piece.length === needed);
      actual.push(...piece);
      position += count;
    }
    const last = await stream.flush();
    assert.ok(last.length <= 2);
    actual.push(...last);
    assert.equal(actual.length, expected.length);
    actual.forEach((p, i) => assert.ok(Math.abs(p - expected[i]) < 1e-5, `probability ${i}: ${p} instead of ${expected[i]}`));
    // Flush started over; reset() drops what was pushed. Calls made without awaiting run in order.
    const dropped = stream.push(audio.samples.subarray(0, 1000));
    const reset = stream.reset();
    const again = stream.push(Array.from(audio.samples));
    const tail = stream.flush();
    await Promise.all([dropped, reset]);
    const repeated = [...(await again), ...(await tail)];
    assert.equal(repeated.length, expected.length);
    assert.ok(Math.abs(repeated.at(-1) - expected.at(-1)) < 1e-5);
    await model.unload();
    await rejectsWith(stream.push(audio.samples.subarray(0, 512)), 'invalid_state');
    await stream.close();
    await stream.close();
    await rejectsWith(stream.reset(), 'invalid_state');
  });

  test('encodeAudio and decodeAudio round trip', { skip: skipWithout(codecPath, recordingPath) }, async () => {
    const model = await loadModel(engine, codecPath, 'audio-codec');
    const audio = await readWav(recordingPath);
    const codes = await model.encodeAudio(audio, { codebooks: 4 });
    assert.ok(codes.codebooks === 4 && codes.frames > 0 && codes.codebookSize > 0 && codes.sampleRate > 0);
    assert.ok(codes.codes instanceof Int32Array);
    assert.equal(codes.codes.length, codes.codebooks * codes.frames);
    const decoded = await model.decodeAudio(codes);
    assert.ok(decoded.sampleRate === codes.sampleRate && decoded.frames > 0);
    assert.equal(decoded.samples.length, decoded.frames * decoded.channels);

    const mine = { codes: Array.from(codes.codes), codebooks: codes.codebooks, frames: codes.frames, scales: codes.scales };
    const again = await model.decodeAudio(mine);
    const bytes = (a) => Buffer.from(a.samples.buffer, a.samples.byteOffset, a.samples.byteLength);
    assert.deepEqual(bytes(again), bytes(decoded));

    // The output option: the samples land in the caller's memory.
    const target = new Float32Array(decoded.samples.length + 1024);
    const placed = await model.decodeAudio(codes, { output: target });
    assert.equal(placed.samples.buffer, target.buffer);
    assert.deepEqual(placed.samples, decoded.samples);
    await rejectsWith(model.decodeAudio(codes, { output: new Float32Array(16) }), 'invalid_argument');
  });

  test('decodeAudio and the audio arguments reject invalid arguments', { skip: skipWithout(codecPath) }, async () => {
    const model = await loadModel(engine, codecPath, 'audio-codec');
    await rejectsWith(model.decodeAudio({ codes: [1, 2, 3], codebooks: 2, frames: 2 }), 'invalid_argument');
    await rejectsWith(model.decodeAudio(null), 'invalid_argument');
    await rejectsWith(model.encodeAudio({ samples: new Float32Array(100) }), 'invalid_argument');
    await rejectsWith(model.encodeAudio(null), 'invalid_argument');
  });

  test('tasks refuse a model of another task and a closed model', { skip: skipWithout(codecPath) }, async () => {
    const model = await loadModel(engine, codecPath, 'audio-codec');
    await model.load();
    await assert.rejects(model.detectVoice(tone(1)), (error) => error.name === 'SharplightError' && error.status !== undefined);
    await model.close();
    await rejectsWith(model.encodeAudio(tone(1)), 'invalid_state');
  });

  test('identifyLanguage checks its arguments', async () => {
    await rejectsWith(identifyLanguage(null, tone(1), {}), 'invalid_argument');
    await rejectsWith(identifyLanguage(null, tone(1), { candidates: [42] }), 'invalid_argument');
  });

  test('identifyLanguage ranks the spoken languages', { skip: skipWithout(languageIdPath, recordingPath, frenchPath) }, async () => {
    const model = await loadModel(engine, languageIdPath, 'spoken-language-identification');
    const result = await model.identifyLanguage(await readWav(recordingPath), { topK: 3 });
    assert.equal(result.language, 'en');
    assert.equal(result.languages.length, 3);
    assert.ok(result.languages[0].score > 0.5 && result.languages[0].score >= result.languages[1].score && result.totalMs > 0);
    const french = await model.identifyLanguage(await readWav(frenchPath));
    assert.equal(french.language, 'fr');
    assert.ok(french.languages.length > 100);
    const restricted = await model.identifyLanguage(await readWav(recordingPath), { candidates: ['de', 'en-US'] });
    assert.deepEqual(
      restricted.languages.map((l) => l.label),
      ['en-US', 'de'],
    );
    assert.ok(Math.abs(restricted.languages[0].score + restricted.languages[1].score - 1) < 1e-4);
    await rejectsWith(model.identifyLanguage(tone(1), { candidates: ['klingon'] }), 'invalid_argument');
  });

  test('generateAudio is reproducible and reports progress', { skip: skipWithout(generationPath) }, async () => {
    const model = await loadModel(engine, generationPath, 'audio-generation');
    const progress = [];
    const result = await model.generateAudio('rain on a roof', { durationMs: 500, steps: 3, seed: 5, onProgress: (p) => progress.push(p) });
    assert.ok(result.seed === 5 && result.frames > 0 && result.sampleRate > 0 && result.samples instanceof Float32Array);
    assert.ok(progress.length > 0 && Math.abs(progress.at(-1).fraction - 1) < 1e-6);
    const again = await model.generateAudio('rain on a roof', { durationMs: 500, steps: 3, seed: 5 });
    assert.deepEqual(again.samples, result.samples);

    // A handler that throws does not reach the engine.
    const thrown = await model.generateAudio('rain', {
      durationMs: 500,
      steps: 3,
      onProgress: () => {
        throw new Error('stop');
      },
    });
    assert.ok(thrown.frames > 0);

    // output: a function places the array.
    let asked = 0;
    const placed = await model.generateAudio('rain on a roof', {
      durationMs: 500,
      steps: 3,
      seed: 5,
      output: (bytes) => {
        asked = bytes;
        return new Float32Array(bytes / 4);
      },
    });
    assert.equal(asked, result.samples.byteLength);
    assert.deepEqual(placed.samples, result.samples);
  });

  test('generateAudio can be cancelled', { skip: skipWithout(generationPath) }, async () => {
    const model = await loadModel(engine, generationPath, 'audio-generation');
    const controller = new AbortController();
    const onProgress = () => controller.abort();
    const call = model.generateAudio('rain', { durationMs: 500, steps: 50, signal: controller.signal, onProgress });
    await assert.rejects(call, (error) => error.name === 'AbortError' && error.status === 'cancelled');
    await rejectsWith(model.generateAudio('rain', { signal: AbortSignal.abort() }), 'cancelled');
  });

  test('audio embeddings and classification', { skip: skipWithout(embedPath) }, async () => {
    const model = await loadModel(engine, embedPath, 'audio-embedding');
    const sine = tone(2, 440, 48000);
    const audio = await model.embedAudio(sine, { longAudio: 'average' });
    const texts = await model.embedAudioText(['a pure sine tone', 'a dog barking']);
    assert.ok(audio.embeddings.length === 1 && texts.embeddings.length === 2 && audio.dimensions === texts.dimensions);
    const result = await model.classifyAudio(sine, ['a dog barking', 'a beep'], { topK: 2 });
    assert.equal(result.labels.length, 2);
    assert.ok(Math.abs(result.labels.reduce((sum, label) => sum + label.score, 0) - 1) < 1e-3);
    const target = new Float32Array(audio.dimensions);
    const placed = await model.embedAudio(sine, { longAudio: 'average', output: target });
    assert.equal(placed.embeddings[0].buffer, target.buffer);
    await rejectsWith(model.embedAudio(sine, { longAudio: 'bogus' }), 'invalid_argument');
  });

  test('separateAudio returns the stems and reports progress', { skip: skipWithout(separationPath) }, async () => {
    const model = await loadModel(engine, separationPath, 'audio-separation');
    const progress = [];
    const result = await model.separateAudio(tone(1, 440, 44100), { onProgress: (p) => progress.push(p) });
    assert.ok(result.stems.length >= 2 && result.stems[0].name && result.stems[0].frames > 0 && progress.length > 0);
    assert.equal(result.stems[0].samples.length, result.stems[0].frames * result.stems[0].channels);
  });

  test('generateMusic streams preview pieces', { skip: skipWithout(musicPath) }, async () => {
    const model = await loadModel(engine, musicPath, 'music-generation');
    const pieces = [];
    const result = await model.generateMusic('lo-fi beat', { durationMs: 1000, seed: 1, onAudio: (chunk) => pieces.push(chunk) });
    assert.ok(result.frames > 0 && pieces.length > 0);
  });
});
