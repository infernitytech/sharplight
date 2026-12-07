// What the task modules share: running one C call with its argument memory, cancellation and output allocator, argument checks and the
// result shapes several tasks have (embeddings, label scores).
import * as native from './native.js';
import { withCancellation } from './cancel.js';
import { SharplightError } from './errors.js';
import { Output } from './output.js';

/** An invalid_argument error. */
export function invalid(message) {
  return new SharplightError('invalid_argument', message);
}

/** One text or a list of them as a non-empty array. */
export function textList(texts, what) {
  const list = typeof texts === 'string' ? [texts] : Array.from(texts ?? []);
  if (list.length === 0) {
    throw invalid(`no ${what}`);
  }
  return list;
}

/** The number of an enum value given by name (case-insensitive, "-" for "_") or number; `fallback` when unset. */
export function enumValue(names, value, what, fallback = 0) {
  if (value === undefined || value === null) {
    return fallback;
  }
  if (typeof value === 'number' && Number.isInteger(value)) {
    return value;
  }
  const index = names.indexOf(String(value).toLowerCase().replace(/-/g, '_'));
  if (index < 0) {
    throw invalid(`unknown ${what} ${JSON.stringify(value)}; one of ${names.join(', ')}`);
  }
  return index;
}

/** A 64-bit seed of a result: a number when it is exact, else a bigint. */
export function seedValue(value) {
  const big = BigInt(value ?? 0);
  return big <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(big) : big;
}

/** Whether `options.seed` is set. */
export function hasSeed(options) {
  return options.seed !== undefined && options.seed !== null;
}

/**
 * Runs the C function `name` returning one result: an arena for the arguments, a cancellation for `options.signal` and an output
 * allocator for `options.output` (Output: without the option the large arrays land in JavaScript memory without a copy; it reaches the
 * library only through the `output.pointer(arena)` the options struct gets). `build(arena, cancellation, output)` gives the arguments,
 * `decode(result, output)` the value; the result is released at once.
 */
export async function run(name, options, build, decode) {
  const arena = new native.Arena();
  const output = new Output(options.output);
  try {
    return await withCancellation(options.signal, async (cancellation) => {
      const args = build(arena, cancellation, output);
      const [result] = await output.run(() => native.callAsync(name, args, 1));
      try {
        return decode(result, output);
      } finally {
        native.free(result);
      }
    });
  } finally {
    arena.release();
  }
}

/** A `sharplight_embedding_result` (texts, images, audio): one Float32Array view per input. */
export function embeddingResult(pointer, output) {
  const raw = native.read(pointer, native.EmbeddingResult);
  const count = native.num(raw.count);
  const dimensions = raw.dimensions;
  const values = output.array(raw.embeddings, count * dimensions, Float32Array);
  return {
    dimensions,
    embeddings: Array.from({ length: count }, (_, i) => values.subarray(i * dimensions, (i + 1) * dimensions)),
    tokenCounts: raw.token_counts ? Array.from(native.copyArray(raw.token_counts, count, Int32Array)) : new Array(count).fill(0),
    totalTokens: native.num(raw.total_tokens),
    totalMs: raw.total_ms,
  };
}

/** `count` `sharplight_label_score`s of a strided array as `{ label, index, score, logit }`. */
export function labelScores(base, stride, count) {
  const labels = [];
  for (let i = 0; i < native.num(count); i++) {
    const label = native.read(native.at(base, stride, i), native.LabelScore);
    labels.push({ label: label.label ?? '', index: label.index, score: label.score, logit: label.logit });
  }
  return labels;
}

/** A `sharplight_classification_result` (text classification, zero-shot): `{ texts: [{ labels, tokenCount }], totalMs }`. */
export function classificationResult(pointer) {
  const raw = native.read(pointer, native.ClassificationResult);
  const texts = [];
  for (let i = 0; i < native.num(raw.text_count); i++) {
    const text = native.read(native.at(raw.texts, raw.text_size, i), native.TextClassification);
    texts.push({ labels: labelScores(text.labels, text.label_size, text.label_count), tokenCount: text.token_count ?? 0 });
  }
  return { texts, totalMs: raw.total_ms };
}
