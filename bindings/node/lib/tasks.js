// Transcription, embeddings, reranking, text classification and speech synthesis (docs/c-api.md, the sections of the same names).
import * as native from './native.js';
import { audioCallback } from './chat.js';
import { classificationResult, embeddingResult, invalid, run, textList } from './call.js';

function floats(samples) {
  return samples instanceof Float32Array ? samples : Float32Array.from(samples ?? []);
}

/**
 * Transcribes `audio` (`{ samples, sampleRate, channels }`, interleaved float samples; readWav gives one).
 * Options: language, prompt, translate, signal.
 */
export function transcribe(handle, audio, options) {
  const samples = floats(audio?.samples);
  const channels = audio?.channels ?? 1;
  if (!audio?.sampleRate) {
    throw invalid('the audio needs its sampleRate');
  }
  return run(
    'sharplight_model_transcribe',
    options,
    (arena, cancellation) => [
      handle,
      arena.bytes(samples),
      Math.floor(samples.length / channels),
      audio.sampleRate,
      channels,
      arena.struct(native.TranscriptionOptions, {
        struct_size: native.TranscriptionOptions.size,
        flags: options.translate ? 1 : 0,
        language: arena.str(options.language),
        prompt: arena.str(options.prompt),
        cancellation,
      }),
    ],
    (pointer) => {
      const raw = native.read(pointer, native.TranscriptionResult);
      const segments = [];
      for (let i = 0; i < native.num(raw.segment_count); i++) {
        const segment = native.read(native.at(raw.segments, raw.segment_size, i), native.TranscriptionSegment);
        segments.push({
          startMs: segment.start_ms,
          endMs: segment.end_ms,
          text: segment.text ?? '',
          language: segment.language ?? null,
          speaker: segment.speaker ?? null,
        });
      }
      return {
        text: raw.text ?? '',
        language: raw.language ?? null,
        durationMs: raw.duration_ms,
        waitMs: raw.wait_ms,
        totalMs: raw.total_ms,
        segments,
      };
    },
  );
}

/**
 * Embeds texts. Options: query, document, prompt, dimensions, truncate (default true), output (where the values go: the embeddings are
 * views of it), signal.
 */
export function embed(handle, texts, options) {
  const list = textList(texts, 'texts to embed');
  if (options.query && options.document) {
    throw invalid('query and document exclude each other');
  }
  const flags = (options.query ? 1 : 0) | (options.document ? 2 : 0) | (options.truncate === false ? 4 : 0);
  return run(
    'sharplight_model_embed',
    options,
    (arena, cancellation, output) => [
      handle,
      arena.strs(list, 'a text'),
      list.length,
      arena.struct(native.EmbeddingOptions, {
        struct_size: native.EmbeddingOptions.size,
        flags,
        prompt: arena.str(options.prompt),
        cancellation,
        dimensions: options.dimensions ?? 0,
        output: output.pointer(arena),
      }),
    ],
    embeddingResult,
  );
}

/** Scores how relevant each document is to `query`. Options: instruction, truncate (default true), signal. */
export function rerank(handle, query, documents, options) {
  const list = textList(documents, 'documents to rerank');
  return run(
    'sharplight_model_rerank',
    options,
    (arena, cancellation) => [
      handle,
      arena.str(query, 'the query'),
      arena.strs(list, 'a document'),
      list.length,
      arena.struct(native.RerankOptions, {
        struct_size: native.RerankOptions.size,
        flags: options.truncate === false ? 1 : 0,
        instruction: arena.str(options.instruction),
        cancellation,
      }),
    ],
    (pointer) => {
      const raw = native.read(pointer, native.RerankResult);
      const count = native.num(raw.count);
      const scores = Array.from(native.copyArray(raw.scores, count, Float32Array));
      return {
        scores,
        logits: Array.from(native.copyArray(raw.logits, count, Float32Array)),
        tokenCounts: Array.from(native.copyArray(raw.token_counts, count, Int32Array)),
        ranking: scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a]),
        totalTokens: native.num(raw.total_tokens),
        totalMs: raw.total_ms,
      };
    },
  );
}

/** Classifies texts (or sentence pairs with `pairs`). Options: pairs, topK, truncate (default true), signal. */
export function classifyText(handle, texts, options) {
  const list = textList(texts, 'texts to classify');
  const pairs = options.pairs ? Array.from(options.pairs) : null;
  if (pairs && pairs.length !== list.length) {
    throw invalid(`${pairs.length} pairs for ${list.length} texts`);
  }
  return run(
    'sharplight_model_classify_text',
    options,
    (arena, cancellation) => [
      handle,
      arena.strs(list, 'a text'),
      pairs ? arena.strs(pairs, 'a pair') : null,
      list.length,
      arena.struct(native.ClassificationOptions, {
        struct_size: native.ClassificationOptions.size,
        flags: options.truncate === false ? 1 : 0,
        cancellation,
        top_k: options.topK ?? 0,
      }),
    ],
    classificationResult,
  );
}

/**
 * Speaks `text`. Options: voice, language, instructions, speed, seed, reference (`{ samples, sampleRate, channels, text }`: a
 * recording to clone the voice of), onAudio (chunks as they are generated), output (where the samples go), signal.
 */
export function synthesizeSpeech(handle, text, options) {
  const reference = options.reference ?? null;
  const referenceSamples = reference ? floats(reference.samples) : null;
  const referenceChannels = reference?.channels ?? 1;
  if (reference && !reference.sampleRate) {
    throw invalid('the reference recording needs its sampleRate');
  }
  return run(
    'sharplight_model_synthesize_speech',
    options,
    (arena, cancellation, output) => [
      handle,
      arena.str(text, 'the text'),
      arena.struct(native.SpeechOptions, {
        struct_size: native.SpeechOptions.size,
        flags: options.seed !== undefined && options.seed !== null ? 1 : 0,
        voice: arena.str(options.voice),
        language: arena.str(options.language),
        instructions: arena.str(options.instructions),
        cancellation,
        on_audio: audioCallback(arena, options.onAudio),
        voice_samples: referenceSamples ? arena.bytes(referenceSamples) : null,
        voice_frames: referenceSamples ? Math.floor(referenceSamples.length / referenceChannels) : 0,
        voice_text: arena.str(reference?.text),
        seed: BigInt(options.seed ?? 0),
        voice_sample_rate: reference?.sampleRate ?? 0,
        voice_channels: reference ? referenceChannels : 0,
        speed: options.speed ?? 0,
        output: output.pointer(arena),
      }),
    ],
    (pointer, output) => {
      const raw = native.read(pointer, native.SpeechResult);
      const frames = native.num(raw.frames);
      return {
        samples: output.array(raw.samples, frames * raw.channels, Float32Array),
        sampleRate: raw.sample_rate ?? 0,
        channels: raw.channels,
        frames,
        durationMs: raw.duration_ms,
        totalMs: raw.total_ms,
        voice: raw.voice ?? null,
      };
    },
  );
}
