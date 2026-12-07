// WAV files ↔ { samples, sampleRate, channels } (interleaved float samples, -1..1). Plain JS: no library needed.
import fs from 'node:fs/promises';

/** Reads a WAV file: PCM 8 / 16 / 24 / 32-bit or 32 / 64-bit float, also WAVE_FORMAT_EXTENSIBLE. */
export async function readWav(file) {
  return parseWav(await fs.readFile(file));
}

/** Parses the bytes of a WAV file (a Buffer, Uint8Array or ArrayBuffer). */
export function parseWav(input) {
  const bytes = input instanceof ArrayBuffer ? new Uint8Array(input) : input;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const tag4 = (offset) => String.fromCharCode(bytes[offset], bytes[offset + 1], bytes[offset + 2], bytes[offset + 3]);
  if (bytes.length < 12 || tag4(0) !== 'RIFF' || tag4(8) !== 'WAVE') {
    throw new Error('not a RIFF / WAVE file');
  }
  let format = null;
  let position = 12;
  while (position + 8 <= bytes.length) {
    const id = tag4(position);
    const size = view.getUint32(position + 4, true);
    const body = position + 8;
    const end = Math.min(body + size, bytes.length);
    if (id === 'fmt ') {
      if (size < 16 || body + 16 > bytes.length) {
        throw new Error('short fmt chunk');
      }
      let tag = view.getUint16(body, true);
      if (tag === 0xfffe && size >= 40) {
        tag = view.getUint16(body + 24, true); // WAVE_FORMAT_EXTENSIBLE: the sub-format GUID starts with the tag
      }
      format = { tag, channels: view.getUint16(body + 2, true), sampleRate: view.getUint32(body + 4, true), bits: view.getUint16(body + 14, true) };
    } else if (id === 'data') {
      if (format === null) {
        throw new Error('data before fmt');
      }
      if (format.channels === 0) {
        throw new Error('no channels');
      }
      return { samples: decode(view, body, end, format), sampleRate: format.sampleRate, channels: format.channels };
    }
    position = body + size + (size & 1);
  }
  throw new Error('no data chunk');
}

function decode(view, start, end, { tag, bits }) {
  const width = bits / 8;
  const count = Math.floor((end - start) / width);
  const samples = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const offset = start + i * width;
    if (tag === 1 && bits === 8) {
      samples[i] = (view.getUint8(offset) - 128) / 128;
    } else if (tag === 1 && bits === 16) {
      samples[i] = view.getInt16(offset, true) / 32768;
    } else if (tag === 1 && bits === 24) {
      const value = view.getUint8(offset) | (view.getUint8(offset + 1) << 8) | (view.getInt8(offset + 2) << 16);
      samples[i] = value / 8388608;
    } else if (tag === 1 && bits === 32) {
      samples[i] = view.getInt32(offset, true) / 2147483648;
    } else if (tag === 3 && bits === 32) {
      samples[i] = view.getFloat32(offset, true);
    } else if (tag === 3 && bits === 64) {
      samples[i] = view.getFloat64(offset, true);
    } else {
      throw new Error(`unsupported WAV format ${tag} with ${bits} bits`);
    }
  }
  return samples;
}

/** The bytes of a WAV file of `audio`: 16-bit PCM, or 32-bit float with `{ float: true }`. */
export function encodeWav(audio, { float = false } = {}) {
  const channels = Math.max(1, audio.channels ?? 1);
  const width = float ? 4 : 2;
  const samples = audio.samples;
  const dataBytes = samples.length * width;
  const out = Buffer.alloc(44 + dataBytes);
  out.write('RIFF', 0, 'latin1');
  out.writeUInt32LE(36 + dataBytes, 4);
  out.write('WAVEfmt ', 8, 'latin1');
  out.writeUInt32LE(16, 16);
  out.writeUInt16LE(float ? 3 : 1, 20);
  out.writeUInt16LE(channels, 22);
  out.writeUInt32LE(audio.sampleRate, 24);
  out.writeUInt32LE(audio.sampleRate * channels * width, 28);
  out.writeUInt16LE(channels * width, 32);
  out.writeUInt16LE(width * 8, 34);
  out.write('data', 36, 'latin1');
  out.writeUInt32LE(dataBytes, 40);
  for (let i = 0; i < samples.length; i++) {
    if (float) {
      out.writeFloatLE(samples[i], 44 + 4 * i);
    } else {
      out.writeInt16LE(Math.round(Math.max(-1, Math.min(1, samples[i])) * 32767), 44 + 2 * i);
    }
  }
  return out;
}

/** Writes `audio` as a WAV file (16-bit PCM, or 32-bit float with `{ float: true }`). */
export async function writeWav(file, audio, options = {}) {
  await fs.writeFile(file, encodeWav(audio, options));
}
