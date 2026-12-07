import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';

import { encodeWav, parseWav, readWav, writeWav } from '../index.js';

test('16-bit and float WAV files round-trip', async () => {
  const audio = { samples: Float32Array.from([0, 0.5, -0.5, 1]), sampleRate: 16000, channels: 2 };
  for (const float of [false, true]) {
    const file = path.join(os.tmpdir(), `sharplight-node-wav-${process.pid}-${float}.wav`);
    await writeWav(file, audio, { float });
    const back = await readWav(file);
    await fs.rm(file);
    assert.equal(back.sampleRate, 16000);
    assert.equal(back.channels, 2);
    assert.equal(back.samples.length, 4);
    back.samples.forEach((value, i) => assert.ok(Math.abs(value - audio.samples[i]) < 1e-4, `${value} vs ${audio.samples[i]}`));
  }
});

test('8, 24 and 32-bit PCM and WAVE_FORMAT_EXTENSIBLE', () => {
  const header = (tag, bits, data, extensible = false) => {
    const fmtSize = extensible ? 40 : 16;
    const out = Buffer.alloc(12 + 8 + fmtSize + 8 + data.length);
    out.write('RIFF', 0, 'latin1');
    out.writeUInt32LE(out.length - 8, 4);
    out.write('WAVE', 8, 'latin1');
    out.write('fmt ', 12, 'latin1');
    out.writeUInt32LE(fmtSize, 16);
    out.writeUInt16LE(extensible ? 0xfffe : tag, 20);
    out.writeUInt16LE(1, 22);
    out.writeUInt32LE(8000, 24);
    out.writeUInt16LE(bits, 34);
    if (extensible) {
      out.writeUInt16LE(tag, 20 + 24);
    }
    out.write('data', 20 + fmtSize, 'latin1');
    out.writeUInt32LE(data.length, 24 + fmtSize);
    data.copy(out, 28 + fmtSize);
    return out;
  };
  assert.deepEqual(Array.from(parseWav(header(1, 8, Buffer.from([0, 128, 192]))).samples), [-1, 0, 0.5]);
  const pcm24 = Buffer.from([0x00, 0x00, 0x40, 0x00, 0x00, 0xc0]); // 0.5, -0.5
  assert.deepEqual(Array.from(parseWav(header(1, 24, pcm24)).samples), [0.5, -0.5]);
  const pcm32 = Buffer.alloc(4);
  pcm32.writeInt32LE(-1073741824);
  assert.deepEqual(Array.from(parseWav(header(1, 32, pcm32, true)).samples), [-0.5]);
  assert.throws(() => parseWav(Buffer.from('not a wav file at all')), /RIFF/);
});

test('encodeWav clamps 16-bit samples', () => {
  const back = parseWav(encodeWav({ samples: Float32Array.from([2, -2]), sampleRate: 8000, channels: 1 }));
  assert.ok(back.samples[0] > 0.99 && back.samples[1] < -0.99);
});
