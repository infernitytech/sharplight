// The npm packages of tools/build-packages.js (#2119): names / os / cpu against the lookup in lib/native.js, and the platform package built
// from a fake C API package (needs npm for `npm pack`; skips without it).
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import process from 'node:process';
import { test } from 'node:test';
import zlib from 'node:zlib';

import { PLATFORM_PACKAGE } from '../index.js';
import { PLATFORMS, buildMain, buildPlatform, platformPackageName } from '../tools/build-packages.js';

function hasNpm() {
  try {
    execFileSync('npm', ['--version'], { stdio: 'ignore', shell: process.platform === 'win32' });
    return true;
  } catch {
    return false;
  }
}

// The entries of a .tgz (ustar, as npm pack writes it): name → content. No `tar` process (Git Bash's GNU tar reads C:\ as a host).
function untar(tgz) {
  const data = zlib.gunzipSync(fs.readFileSync(tgz));
  const entries = new Map();
  for (let offset = 0; offset + 512 <= data.length; ) {
    const header = data.subarray(offset, offset + 512);
    if (header.every((b) => b === 0)) {
      break;
    }
    const text = (start, length) => header.subarray(start, start + length).toString('utf8').replace(/\0.*$/s, '');
    const prefix = text(345, 155);
    const name = (prefix ? `${prefix}/` : '') + text(0, 100);
    const size = parseInt(text(124, 12).trim() || '0', 8);
    if (text(156, 1) === '0' || text(156, 1) === '') {
      entries.set(name, data.subarray(offset + 512, offset + 512 + size).toString('utf8'));
    }
    offset += 512 + Math.ceil(size / 512) * 512;
  }
  return entries;
}

const tarList = (tgz) => [...untar(tgz).keys()].sort();
const tarRead = (tgz, file) => untar(tgz).get(file);

test('the platform packages are the ones lib/native.js looks for', () => {
  const names = Object.keys(PLATFORMS).map(platformPackageName);
  assert.deepEqual(names, [
    '@sharplight/native-linux-x64',
    '@sharplight/native-linux-arm64',
    '@sharplight/native-darwin-arm64',
    '@sharplight/native-win32-x64',
    '@sharplight/native-win32-arm64',
  ]);
  for (const platform of Object.values(PLATFORMS)) {
    assert.equal(platformPackageName(Object.keys(PLATFORMS).find((rid) => PLATFORMS[rid] === platform)), `@sharplight/native-${platform.os}-${platform.cpu}`);
  }
  if (['linux', 'darwin', 'win32'].includes(process.platform) && ['x64', 'arm64'].includes(process.arch) && !(process.platform === 'darwin' && process.arch === 'x64')) {
    assert.ok(names.includes(PLATFORM_PACKAGE), PLATFORM_PACKAGE);
  }
  assert.throws(() => platformPackageName('linux-bionic-arm64'), /no npm package/);
});

test('platform and main packages from a C API package', { skip: !hasNpm() && 'no npm' }, () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'sharplight-node-packages-'));
  try {
    const source = path.join(dir, 'sharplight-c-0.6.0-alpha.7-linux-x64');
    fs.mkdirSync(path.join(source, 'lib', 'cmake', 'Sharplight'), { recursive: true });
    fs.mkdirSync(path.join(source, 'licenses'));
    fs.writeFileSync(path.join(source, 'VERSION'), '0.6.0-alpha.7 linux-x64\n');
    fs.writeFileSync(path.join(source, 'lib', 'libSharplight.Native.so'), 'library');
    fs.writeFileSync(path.join(source, 'lib', 'libslang-compiler.so'), 'slang');
    fs.writeFileSync(path.join(source, 'lib', 'cmake', 'Sharplight', 'SharplightConfig.cmake'), '');
    fs.writeFileSync(path.join(source, 'LICENSE'), 'MIT');
    fs.writeFileSync(path.join(source, 'THIRD-PARTY-NOTICES.md'), 'notices');
    fs.writeFileSync(path.join(source, 'licenses', 'LICENSE-NVIDIA-CUDA.txt'), 'eula');
    const out = path.join(dir, 'out');

    const platform = buildPlatform(source, out);
    assert.equal(path.basename(platform), 'sharplight-native-linux-x64-0.6.0-alpha.7.tgz');
    assert.deepEqual(tarList(platform), [
      'package/LICENSE',
      'package/README.md',
      'package/THIRD-PARTY-NOTICES.md',
      'package/lib/libSharplight.Native.so',
      'package/lib/libslang-compiler.so',
      'package/licenses/LICENSE-NVIDIA-CUDA.txt',
      'package/package.json',
    ]);
    const manifest = JSON.parse(tarRead(platform, 'package/package.json'));
    assert.equal(manifest.name, '@sharplight/native-linux-x64');
    assert.equal(manifest.version, '0.6.0-alpha.7');
    assert.deepEqual([manifest.os, manifest.cpu, manifest.libc], [['linux'], ['x64'], ['glibc']]);
    assert.match(manifest.license, /LicenseRef-NVIDIA-CUDA/);

    const main = buildMain('0.6.0-alpha.7', out);
    assert.equal(path.basename(main), 'sharplight-0.6.0-alpha.7.tgz');
    const files = tarList(main);
    for (const file of ['package/index.js', 'package/index.d.ts', 'package/lib/native.js', 'package/LICENSE', 'package/README.md']) {
      assert.ok(files.includes(file), `${file} in ${files}`);
    }
    assert.ok(!files.some((file) => file.startsWith('package/test/') || file.startsWith('package/tools/')), `${files}`);
    const mainManifest = JSON.parse(tarRead(main, 'package/package.json'));
    assert.equal(mainManifest.version, '0.6.0-alpha.7');
    assert.deepEqual(Object.keys(mainManifest.optionalDependencies), Object.keys(PLATFORMS).map(platformPackageName));
    assert.ok(Object.values(mainManifest.optionalDependencies).every((v) => v === '0.6.0-alpha.7'));
    assert.equal(mainManifest.scripts, undefined);
    assert.throws(() => buildMain('0.6', out), /not semver/);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
