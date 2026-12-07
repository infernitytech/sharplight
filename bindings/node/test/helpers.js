// Shared by the task / session test files (#2118): the library, the device, model paths and assertions. Each test skips without what it
// needs. Model defaults equal the Python and Rust tests' (bindings/python/tests/conftest.py, task_models.py): the artifacts
// models/text-task-session-slm-issue-2104.tar.gz (~/models/slm), models/python-task-models-issue-2046.tar.gz (~/models/python-tests) and
// models/vision-slm-issue-2105.tar.gz (~/models/vision/slm), extracted into ~/models.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

import { Engine, SharplightError, libraryAvailable } from '../index.js';

export const available = libraryAvailable();
export const device = process.env.SHARPLIGHT_TEST_DEVICE || 'cpu';
export const storage = process.env.SHARPLIGHT_TEST_STORAGE || path.join(os.tmpdir(), 'sharplight-node-tests');
export const models = path.join(os.homedir(), 'models');

/** The path of `SHARPLIGHT_TEST_<name>` (also `SHARPLIGHT_SMOKE_<name>`), else `fallback`; null when the file is missing. */
export function modelPath(name, fallback) {
  const value = process.env[`SHARPLIGHT_TEST_${name}`] || process.env[`SHARPLIGHT_SMOKE_${name}`] || fallback;
  return value && fs.existsSync(value) ? value : null;
}

/** The `skip` option of a test needing the library and `paths`. */
export function skipWithout(...paths) {
  if (!available) {
    return 'the Sharplight library was not found (SHARPLIGHT_LIBRARY)';
  }
  return paths.every(Boolean) ? false : 'model files missing';
}

/** An engine on the CPU (unless SHARPLIGHT_TEST_DEVICE names another device's provider) with warnings only. */
export async function createEngine() {
  return Engine.create({ storageRoot: storage, logLevel: 'warning' });
}

/** Loads `file` for `task` on the test device. */
export async function loadModel(engine, file, task = undefined, extra = {}) {
  return engine.loadModel({ path: file, task, device, ...extra });
}

export async function rejectsWith(promise, status) {
  await assert.rejects(promise, (error) => {
    assert.ok(error instanceof SharplightError, `${error}`);
    assert.equal(error.status, status, error.message);
    return true;
  });
}

/** A test image: `width` x `height` RGB with a gradient. */
export function gradientImage(width = 64, height = 48) {
  const pixels = new Uint8Array(width * height * 3);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 3;
      pixels[i] = (x * 255) / width;
      pixels[i + 1] = (y * 255) / height;
      pixels[i + 2] = 128;
    }
  }
  return { width, height, format: 'rgb', pixels };
}

/** A sine tone: `seconds` of `hz` at `sampleRate`, mono. */
export function tone(seconds = 1, hz = 440, sampleRate = 16000) {
  const samples = new Float32Array(Math.round(seconds * sampleRate));
  for (let i = 0; i < samples.length; i++) {
    samples[i] = 0.3 * Math.sin((2 * Math.PI * hz * i) / sampleRate);
  }
  return { samples, sampleRate, channels: 1 };
}
