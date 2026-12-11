// Audio tasks (docs/c-api.md, "Audio tasks"): voice activity, audio embeddings and zero-shot tagging, source separation, neural codecs,
// music and audio generation.
import * as native from './native.js';
import { audioArgs } from './audio.js';
import { audioCallback } from './chat.js';
import { embeddingResult, invalid, labelScores, run, seedValue, textList } from './call.js';

const LONG_AUDIO = { first: 0, average: 1, fusion: 2 };

function longAudio(value) {
  if (value === undefined || value === null) {
    return 0;
  }
  if (!(value in LONG_AUDIO)) {
    throw invalid(`longAudio is one of ${Object.keys(LONG_AUDIO).join(', ')}`);
  }
  return LONG_AUDIO[value];
}

function floats(samples) {
  return samples instanceof Float32Array ? samples : Float32Array.from(samples ?? []);
}

/** A registered `sharplight_audio_progress_callback` calling `onProgress` with plain objects; null without one. */
function progressCallback(arena, onProgress) {
  if (!onProgress) {
    return null;
  }
  return arena.callback((_user, pointer) => {
    const raw = native.read(pointer, native.AudioProgress);
    try {
      onProgress({
        step: native.num(raw.step),
        totalSteps: native.num(raw.total_steps),
        fraction: raw.fraction,
        elapsedMs: raw.elapsed_ms,
      });
    } catch {
      // A throwing handler must not reach the engine.
    }
  }, native.AudioProgressCallback);
}

function audioResult(pointer, output) {
  const raw = native.read(pointer, native.AudioResult);
  const frames = native.num(raw.frames);
  return {
    samples: output.array(raw.samples, frames * raw.channels, Float32Array),
    sampleRate: raw.sample_rate ?? 0,
    channels: raw.channels,
    frames,
    durationMs: raw.duration_ms,
    totalMs: raw.total_ms,
    seed: seedValue(raw.seed ?? 0n),
  };
}

/**
 * Finds the speech in a recording (task "voice-activity": Silero VAD). Options: threshold, negativeThreshold, minSpeechMs, maxSpeechMs,
 * minSilenceMs, speechPadMs (0 = no padding, unset = the default), splitAtLast, signal. 0 / unset = the default.
 */
export function detectVoice(handle, audio, options) {
  return run(
    'sharplight_model_detect_voice',
    options,
    (arena, cancellation) => [
      handle,
      ...audioArgs(arena, audio),
      arena.struct(native.VadOptions, {
        struct_size: native.VadOptions.size,
        flags: (options.splitAtLast ? 2 : 0) | (options.speechPadMs === 0 ? 1 : 0),
        cancellation,
        threshold: options.threshold ?? 0,
        negative_threshold: options.negativeThreshold ?? 0,
        min_speech_ms: options.minSpeechMs ?? 0,
        max_speech_ms: options.maxSpeechMs ?? 0,
        min_silence_ms: options.minSilenceMs ?? 0,
        speech_pad_ms: options.speechPadMs ?? 0,
      }),
    ],
    (pointer) => {
      const raw = native.read(pointer, native.VadResult);
      const segments = [];
      for (let i = 0; i < native.num(raw.segment_count); i++) {
        const segment = native.read(native.at(raw.segments, raw.segment_size, i), native.VoiceSegment);
        segments.push({
          startMs: segment.start_ms,
          endMs: segment.end_ms,
          startFrame: native.num(segment.start_frame),
          endFrame: native.num(segment.end_frame),
          probability: segment.probability,
        });
      }
      return {
        segments,
        probabilities: native.copyArray(raw.probabilities, raw.probability_count, Float32Array),
        frameMs: raw.frame_ms,
        durationMs: raw.duration_ms,
        totalMs: raw.total_ms,
      };
    },
  );
}

/**
 * Embeds a recording (task "audio-embedding": CLAP): one embedding. Options: longAudio ('first' | 'average' | 'fusion'), normalize
 * (default true), output, signal.
 */
export function embedAudio(handle, audio, options) {
  return run(
    'sharplight_model_embed_audio',
    options,
    (arena, cancellation, output) => [
      handle,
      ...audioArgs(arena, audio),
      arena.struct(native.AudioEmbeddingOptions, {
        struct_size: native.AudioEmbeddingOptions.size,
        flags: options.normalize === false ? 1 : 0,
        cancellation,
        long_audio: longAudio(options.longAudio),
        output: output.pointer(arena),
      }),
    ],
    embeddingResult,
  );
}

/**
 * Embeds captions into the audio embedding space, comparable with embedAudio's vectors.
 * Options: normalize (default true), output, signal.
 */
export function embedAudioText(handle, texts, options) {
  const list = textList(texts, 'texts to embed');
  return run(
    'sharplight_model_embed_audio_text',
    options,
    (arena, cancellation, output) => [
      handle,
      arena.strs(list, 'a text'),
      list.length,
      arena.struct(native.AudioEmbeddingOptions, {
        struct_size: native.AudioEmbeddingOptions.size,
        flags: options.normalize === false ? 1 : 0,
        cancellation,
        output: output.pointer(arena),
      }),
    ],
    embeddingResult,
  );
}

/** Scores a recording against candidate labels (zero-shot tagging, softmax scores). Options: topK, longAudio, signal. */
export function classifyAudio(handle, audio, labels, options) {
  const list = textList(labels, 'labels');
  return run(
    'sharplight_model_classify_audio',
    options,
    (arena, cancellation) => [
      handle,
      ...audioArgs(arena, audio),
      arena.strs(list, 'a label'),
      list.length,
      arena.struct(native.AudioClassificationOptions, {
        struct_size: native.AudioClassificationOptions.size,
        cancellation,
        top_k: options.topK ?? 0,
        long_audio: longAudio(options.longAudio),
      }),
    ],
    (pointer) => {
      const raw = native.read(pointer, native.AudioClassificationResult);
      return { labels: labelScores(raw.labels, raw.label_size, raw.label_count), totalMs: raw.total_ms };
    },
  );
}

/**
 * Identifies the spoken language of a recording (task "spoken-language-identification"): languages best first with probabilities. Options:
 * candidates (restrict the answer, reported in their spelling and renormalized; none or empty = every language), topK, signal.
 */
export function identifyLanguage(handle, audio, options) {
  const candidates = typeof options.candidates === 'string' ? [options.candidates] : Array.from(options.candidates ?? []);
  return run(
    'sharplight_model_identify_language',
    options,
    (arena, cancellation) => [
      handle,
      ...audioArgs(arena, audio),
      arena.struct(native.LanguageIdOptions, {
        struct_size: native.LanguageIdOptions.size,
        cancellation,
        candidates: arena.strs(candidates, 'a candidate'),
        candidate_count: candidates.length,
        top_k: options.topK ?? 0,
      }),
    ],
    (pointer) => {
      const raw = native.read(pointer, native.AudioClassificationResult);
      const languages = labelScores(raw.labels, raw.label_size, raw.label_count);
      return { languages, language: languages[0]?.label ?? null, totalMs: raw.total_ms };
    },
  );
}

/** Separates a mixture into stems (task "audio-separation": Demucs). Options: overlap, onProgress, output, signal. */
export function separateAudio(handle, audio, options) {
  return run(
    'sharplight_model_separate_audio',
    options,
    (arena, cancellation, output) => [
      handle,
      ...audioArgs(arena, audio),
      arena.struct(native.SeparationOptions, {
        struct_size: native.SeparationOptions.size,
        flags: options.overlap === undefined || options.overlap === null ? 0 : 1,
        cancellation,
        on_progress: progressCallback(arena, options.onProgress),
        overlap: options.overlap ?? 0,
        output: output.pointer(arena),
      }),
    ],
    (pointer, output) => {
      const raw = native.read(pointer, native.SeparationResult);
      const stems = [];
      for (let i = 0; i < native.num(raw.stem_count); i++) {
        const stem = native.read(native.at(raw.stems, raw.stem_size, i), native.AudioStem);
        const frames = native.num(stem.frames);
        stems.push({
          name: stem.name ?? '',
          samples: output.array(stem.samples, frames * stem.channels, Float32Array),
          sampleRate: stem.sample_rate ?? 0,
          channels: stem.channels,
          frames,
        });
      }
      return { stems, totalMs: raw.total_ms };
    },
  );
}

/**
 * Encodes a recording to discrete codes (task "audio-codec": EnCodec, DAC, Mimi, SNAC, ...). Options: codebooks (0 = the codec's
 * default), output, signal. The result's `codes` (Int32Array, codebook-major) and `scales` go to decodeAudio.
 */
export function encodeAudio(handle, audio, options) {
  return run(
    'sharplight_model_encode_audio',
    options,
    (arena, cancellation, output) => [
      handle,
      ...audioArgs(arena, audio),
      arena.struct(native.AudioCodecOptions, {
        struct_size: native.AudioCodecOptions.size,
        cancellation,
        codebooks: options.codebooks ?? 0,
        output: output.pointer(arena),
      }),
    ],
    (pointer, output) => {
      const raw = native.read(pointer, native.AudioCodes);
      const frames = native.num(raw.frames);
      return {
        codes: output.array(raw.codes, raw.codebooks * frames, Int32Array),
        codebooks: raw.codebooks,
        frames,
        scales: output.array(raw.scales, native.num(raw.scale_count), Float32Array),
        frameRate: raw.frame_rate ?? 0,
        sampleRate: raw.sample_rate ?? 0,
        channels: raw.channels ?? 0,
        codebookCount: raw.codebook_count ?? 0,
        codebookSize: raw.codebook_size ?? 0,
        totalMs: raw.total_ms ?? 0,
      };
    },
  );
}

/**
 * Decodes codes (`{ codes, codebooks, frames, scales? }`: encodeAudio's result, or codes of your own: codebooks x frames int32,
 * codebook-major) back to audio at the codec's rate and channels. Options: output, signal.
 */
export function decodeAudio(handle, codes, options) {
  if (!codes || typeof codes !== 'object') {
    throw invalid('the codes must be { codes, codebooks, frames, scales? }');
  }
  const values = codes.codes instanceof Int32Array ? codes.codes : Int32Array.from(codes.codes ?? []);
  const { codebooks, frames } = codes;
  if (!(codebooks >= 1) || !(frames >= 1) || values.length !== codebooks * frames) {
    throw invalid(`${values.length} codes for ${codebooks} codebooks x ${frames} frames`);
  }
  const scales = codes.scales ? floats(codes.scales) : new Float32Array(0);
  return run(
    'sharplight_model_decode_audio',
    options,
    (arena, cancellation, output) => [
      handle,
      arena.struct(native.AudioCodes, {
        struct_size: native.AudioCodes.size,
        codebooks,
        frames: BigInt(frames),
        codes: arena.bytes(values),
        scale_count: BigInt(scales.length),
        scales: arena.bytes(scales),
      }),
      arena.struct(native.AudioCodecOptions, {
        struct_size: native.AudioCodecOptions.size,
        cancellation,
        output: output.pointer(arena),
      }),
    ],
    audioResult,
  );
}

/**
 * Generates music for `prompt` (task "music-generation": MusicGen). Options: durationMs, seed, greedy, guidanceScale, temperature, topK,
 * topP, melody (an audio argument), onProgress, onAudio (preview pieces), output, signal. 0 / unset = the model's default.
 */
export function generateMusic(handle, prompt, options) {
  const melody = options.melody ?? null;
  return run(
    'sharplight_model_generate_music',
    options,
    (arena, cancellation, output) => {
      const [melodySamples, melodyFrames, melodyRate, melodyChannels] = melody ? audioArgs(arena, melody, 'the melody') : [null, 0, 0, 0];
      const seeded = options.seed !== undefined && options.seed !== null;
      return [
        handle,
        arena.str(prompt, 'the prompt'),
        arena.struct(native.MusicOptions, {
          struct_size: native.MusicOptions.size,
          flags: (seeded ? 1 : 0) | (options.greedy ? 2 : 0),
          cancellation,
          on_progress: progressCallback(arena, options.onProgress),
          on_audio: audioCallback(arena, options.onAudio),
          melody_samples: melodySamples,
          melody_frames: BigInt(melodyFrames),
          seed: BigInt(options.seed ?? 0),
          melody_sample_rate: melodyRate,
          melody_channels: melodyChannels,
          duration_ms: options.durationMs ?? 0,
          guidance_scale: options.guidanceScale ?? 0,
          temperature: options.temperature ?? 0,
          top_k: options.topK ?? 0,
          top_p: options.topP ?? 0,
          output: output.pointer(arena),
        }),
      ];
    },
    audioResult,
  );
}

/**
 * Generates music or sound for `prompt` (task "audio-generation": Stable Audio, ACE-Step). Options: negativePrompt, lyrics, language,
 * durationMs, steps, seed, guidanceScale, shift, onProgress, output, signal. 0 / unset = the model's default.
 */
export function generateAudio(handle, prompt, options) {
  return run(
    'sharplight_model_generate_audio',
    options,
    (arena, cancellation, output) => [
      handle,
      arena.str(prompt, 'the prompt'),
      arena.struct(native.AudioGenerationOptions, {
        struct_size: native.AudioGenerationOptions.size,
        flags: options.seed !== undefined && options.seed !== null ? 1 : 0,
        cancellation,
        on_progress: progressCallback(arena, options.onProgress),
        negative_prompt: arena.str(options.negativePrompt, 'the negative prompt'),
        lyrics: arena.str(options.lyrics, 'the lyrics'),
        language: arena.str(options.language, 'the language'),
        seed: BigInt(options.seed ?? 0),
        duration_ms: options.durationMs ?? 0,
        steps: options.steps ?? 0,
        guidance_scale: options.guidanceScale ?? 0,
        shift: options.shift ?? 0,
        output: output.pointer(arena),
      }),
    ],
    audioResult,
  );
}
