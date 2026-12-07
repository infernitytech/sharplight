// `bun build --compile` of examples/chat.js (#2123): the executable must embed koffi's native module (lib/koffi-addon-bun.js) and run
// from a folder holding only it and the Sharplight library (lookup step 3: the executable's folder), without a node_modules.
//   SHARPLIGHT_TEST_BUN         the bun executable (default: `bun` on PATH); skips without Bun
//   SHARPLIGHT_TEST_CHAT_MODEL  the model (default ~/models/gguf/SmolLM2-135M/SmolLM2-135M.Q8_0.gguf, as test/library.test.js)
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { libraryPath } from '../index.js';
import { device, modelPath, skipWithout } from './helpers.js';

const packageDir = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const bun = process.env.SHARPLIGHT_TEST_BUN || 'bun';
const bunVersion = spawnSync(bun, ['--version'], { encoding: 'utf8' });
const chatPath = modelPath('CHAT_MODEL', path.join(os.homedir(), 'models/gguf/SmolLM2-135M/SmolLM2-135M.Q8_0.gguf'));
const skip = bunVersion.status !== 0 ? 'Bun not found (SHARPLIGHT_TEST_BUN)' : skipWithout(chatPath);

test('bun build --compile examples/chat.js runs without node_modules', { skip, timeout: 600_000 }, () => {
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'sharplight-bun-compile-'));
  try {
    const executable = path.join(folder, process.platform === 'win32' ? 'chat.exe' : 'chat');
    const build = spawnSync(bun, ['build', '--compile', 'examples/chat.js', '--outfile', executable], { cwd: packageDir, encoding: 'utf8' });
    assert.equal(build.status, 0, `bun build failed:\n${build.stdout}\n${build.stderr}`);

    const library = libraryPath();
    fs.copyFileSync(library, path.join(folder, path.basename(library)));
    const env = { ...process.env };
    delete env.SHARPLIGHT_LIBRARY;
    const run = spawnSync(executable, [chatPath, device], { cwd: folder, env, encoding: 'utf8', timeout: 540_000 });
    assert.equal(run.status, 0, `the executable failed:\n${run.stdout}\n${run.stderr}`);
    assert.match(run.stdout, /\d+ tokens, [\d.]+ tokens\/s/);
    assert.match(run.stdout, /city/);
  } finally {
    fs.rmSync(folder, { recursive: true, force: true });
  }
});
