// Audio arguments and audio results shared by the tasks, sessions and generation.
import * as native from './native.js';
import { SharplightError } from './errors.js';

/** `{ samples: Float32Array, frames, sampleRate, channels }` of an audio argument (`{ samples, sampleRate, channels = 1 }`). */
export function audioInput(audio, what = 'the audio') {
  if (!audio || typeof audio !== 'object') {
    throw new SharplightError('invalid_argument', `${what} must be { samples, sampleRate, channels? }`);
  }
  const samples = audio.samples instanceof Float32Array ? audio.samples : Float32Array.from(audio.samples ?? []);
  const channels = audio.channels ?? 1;
  if (!audio.sampleRate) {
    throw new SharplightError('invalid_argument', `${what} needs its sampleRate`);
  }
  if (!(channels >= 1)) {
    throw new SharplightError('invalid_argument', `${what} needs at least one channel`);
  }
  return { samples, frames: Math.floor(samples.length / channels), sampleRate: audio.sampleRate, channels };
}

/** The leading arguments `samples, frames, sample_rate, channels` of a C call taking audio, the samples copied into `arena`. */
export function audioArgs(arena, audio, what = 'the audio') {
  const input = audioInput(audio, what);
  return [arena.bytes(input.samples), input.frames, input.sampleRate, input.channels];
}
