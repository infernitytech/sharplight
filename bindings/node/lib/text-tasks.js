// Multi-vector and sparse embeddings, zero-shot and token classification, entity extraction, span scoring, typed decisions and time
// series forecasting (docs/c-api.md, the sections of the same names).
import * as native from './native.js';
import { imageArray } from './images.js';
import { classificationResult, enumValue, invalid, run, textList } from './call.js';

const ROLES = ['text', 'question', 'option', 'media'];
const KINDS = ['choice', 'binary', 'score'];
const AGGREGATIONS = ['default', 'none', 'simple', 'first', 'average', 'max'];
const DECISION_FORMATS = ['model', 'clef', 'decision2'];

function embedFlags(options) {
  if (options.query && options.document) {
    throw invalid('query and document exclude each other');
  }
  return (options.query ? 1 : 0) | (options.document ? 2 : 0) | (options.truncate === false ? 4 : 0);
}

/** A `size_t` array (offsets) as numbers; zeros when the library gave none. */
function offsetsOf(pointer, count) {
  const raw = native.copyArray(pointer, count, BigUint64Array);
  return Array.from({ length: count }, (_, i) => (i < raw.length ? Number(raw[i]) : 0));
}

/**
 * Embeds texts as one vector per token (ColBERT; task "multi-vector-embedding"). Options: query / document (ColBERT's markers and
 * lengths), truncate (default true), output (where the vectors go: an OutputTarget; the result then views that memory), signal.
 * `vectors` holds every row, `offsets[i]..offsets[i + 1]` the rows of text i, which `texts[i].vectors` views.
 */
export function embedMultiVector(handle, texts, options) {
  const list = textList(texts, 'texts to embed');
  const flags = embedFlags(options);
  return run(
    'sharplight_model_embed_multi_vector',
    options,
    (arena, cancellation, output) => [
      handle,
      arena.strs(list, 'a text'),
      list.length,
      arena.struct(native.MultiVectorOptions, {
        struct_size: native.MultiVectorOptions.size,
        flags,
        cancellation,
        output: output.pointer(arena),
      }),
    ],
    (pointer, output) => {
      const raw = native.read(pointer, native.MultiVectorResult);
      const count = native.num(raw.count);
      const dimensions = raw.dimensions;
      const offsets = offsetsOf(raw.offsets, count + 1);
      const rows = offsets[count];
      const vectors = output.array(raw.vectors, rows * dimensions, Float32Array);
      const tokenIds = native.copyArray(raw.token_ids, rows, Int32Array);
      const tokenCounts = Array.from(native.copyArray(raw.token_counts, count, Int32Array));
      return {
        dimensions,
        count,
        offsets,
        vectors,
        tokenIds,
        tokenCounts,
        texts: Array.from({ length: count }, (_, i) => ({
          rows: offsets[i + 1] - offsets[i],
          vectors: vectors.subarray(offsets[i] * dimensions, offsets[i + 1] * dimensions),
          tokenIds: tokenIds.subarray(offsets[i], offsets[i + 1]),
          tokenCount: tokenCounts[i] ?? 0,
        })),
        totalTokens: native.num(raw.total_tokens),
        totalMs: raw.total_ms,
      };
    },
  );
}

/**
 * Embeds texts as sparse vocabulary-weight vectors (SPLADE; task "sparse-embedding"). Options: query, document, truncate (default
 * true), maxEntries (the n largest weights per text; 0 = all), signal.
 */
export function embedSparse(handle, texts, options) {
  const list = textList(texts, 'texts to embed');
  const flags = embedFlags(options);
  return run(
    'sharplight_model_embed_sparse',
    options,
    (arena, cancellation) => [
      handle,
      arena.strs(list, 'a text'),
      list.length,
      arena.struct(native.SparseEmbeddingOptions, {
        struct_size: native.SparseEmbeddingOptions.size,
        flags,
        cancellation,
        max_entries: options.maxEntries ?? 0,
      }),
    ],
    (pointer) => {
      const raw = native.read(pointer, native.SparseEmbeddingResult);
      const count = native.num(raw.count);
      const offsets = offsetsOf(raw.offsets, count + 1);
      const indices = native.copyArray(raw.indices, offsets[count], Int32Array);
      const weights = native.copyArray(raw.weights, offsets[count], Float32Array);
      const counts = native.copyArray(raw.token_counts, count, Int32Array);
      return {
        vocabularySize: raw.vocabulary_size,
        vectors: Array.from({ length: count }, (_, i) => ({
          indices: indices.subarray(offsets[i], offsets[i + 1]),
          weights: weights.subarray(offsets[i], offsets[i + 1]),
          tokenCount: counts[i] ?? 0,
        })),
        totalTokens: native.num(raw.total_tokens),
        totalMs: raw.total_ms,
      };
    },
  );
}

/**
 * Classifies texts into candidate `labels` of the caller's choosing (NLI model; task "zero-shot-classification"). Options:
 * hypothesisTemplate ("{}" stands for the label; default "This example is {}."), multiLabel, truncate (default true), signal.
 */
export function classifyZeroShot(handle, texts, labels, options) {
  const list = textList(texts, 'texts to classify');
  const candidates = textList(labels, 'labels');
  return run(
    'sharplight_model_classify_zero_shot',
    options,
    (arena, cancellation) => [
      handle,
      arena.strs(list, 'a text'),
      list.length,
      arena.strs(candidates, 'a label'),
      candidates.length,
      arena.struct(native.ZeroShotOptions, {
        struct_size: native.ZeroShotOptions.size,
        flags: (options.multiLabel ? 1 : 0) | (options.truncate === false ? 2 : 0),
        hypothesis_template: arena.str(options.hypothesisTemplate, 'the hypothesis template'),
        cancellation,
      }),
    ],
    classificationResult,
  );
}

/**
 * The entities of an entity result. The library's offsets are UTF-8 bytes; JavaScript strings index UTF-16 code units, so `start` /
 * `end` are converted: `inputs[i].slice(start, end) === text`.
 */
function readEntities(pointer, inputs) {
  const raw = native.read(pointer, native.EntityResult);
  const texts = [];
  for (let i = 0; i < native.num(raw.text_count); i++) {
    const text = native.read(native.at(raw.texts, raw.text_size, i), native.TextEntities);
    const encoded = Buffer.from(inputs[i], 'utf8');
    const units = (from, to) => encoded.toString('utf8', from, to).length;
    const entities = [];
    for (let j = 0; j < native.num(text.entity_count); j++) {
      const entity = native.read(native.at(text.entities, text.entity_size, j), native.Entity);
      const start = units(0, Number(entity.start));
      entities.push({
        label: entity.label ?? '',
        text: entity.text ?? '',
        start,
        end: start + units(Number(entity.start), Number(entity.end)),
        score: entity.score,
        tokenIndex: entity.token_index,
      });
    }
    texts.push({ entities, tokenCount: text.token_count ?? 0 });
  }
  return { texts, totalMs: raw.total_ms };
}

/**
 * Tags the tokens of texts (NER, POS; task "token-classification"). Options: aggregation ('simple' by default, 'none', 'first',
 * 'average', 'max'), ignoreLabels (left out of the result; default ['O'], [] keeps everything), signal.
 */
export function classifyTokens(handle, texts, options) {
  const list = textList(texts, 'texts to classify');
  const aggregation = enumValue(AGGREGATIONS, options.aggregation ?? 'default', 'aggregation');
  const ignore = options.ignoreLabels === undefined || options.ignoreLabels === null ? null : Array.from(options.ignoreLabels);
  return run(
    'sharplight_model_classify_tokens',
    options,
    (arena, cancellation) => [
      handle,
      arena.strs(list, 'a text'),
      list.length,
      arena.struct(native.TokenClassificationOptions, {
        struct_size: native.TokenClassificationOptions.size,
        aggregation,
        cancellation,
        // NULL means the default { "O" }; an empty list needs a non-NULL pointer with a count of 0.
        ignore_labels: ignore ? (arena.strs(ignore, 'an ignored label') ?? arena.alloc(8)) : null,
        ignore_label_count: BigInt(ignore?.length ?? 0),
      }),
    ],
    (pointer) => readEntities(pointer, list),
  );
}

/**
 * Finds entities of the types in `labels` (e.g. ['person', 'company']; GLiNER; task "entity-extraction"). Options: threshold (spans
 * whose probability is not above it are dropped; 0 = 0.5), nested (a span may lie inside a kept one), multiLabel (one span with several
 * types), signal.
 */
export function extractEntities(handle, texts, labels, options) {
  const list = textList(texts, 'texts');
  const types = textList(labels, 'entity types');
  return run(
    'sharplight_model_extract_entities',
    options,
    (arena, cancellation) => [
      handle,
      arena.strs(list, 'a text'),
      list.length,
      arena.strs(types, 'an entity type'),
      types.length,
      arena.struct(native.EntityOptions, {
        struct_size: native.EntityOptions.size,
        flags: (options.nested ? 1 : 0) | (options.multiLabel ? 2 : 0),
        cancellation,
        threshold: options.threshold ?? 0,
      }),
    ],
    (pointer) => readEntities(pointer, list),
  );
}

/** A prompt segment of a string, `[text, role?, kind?]` or `{ text, role?, kind? }`. */
function segmentOf(segment) {
  let text;
  let role = 'text';
  let kind = 'choice';
  if (typeof segment === 'string') {
    text = segment;
  } else if (Array.isArray(segment)) {
    [text, role = 'text', kind = 'choice'] = segment;
  } else if (segment && typeof segment === 'object') {
    ({ text, role = 'text', kind = 'choice' } = segment);
  }
  if (typeof text !== 'string') {
    throw invalid('a segment is a string, [text, role, kind] or { text, role, kind }');
  }
  return {
    text,
    role: enumValue(ROLES, role, 'segment role'),
    kind: enumValue(KINDS, kind, 'question kind'),
  };
}

/**
 * Scores the options of one prompt in one forward pass (decision model; task "span-scoring"). `segments` are the prompt pieces in the
 * model's format: strings (plain text), `[text, role, kind]` or `{ text, role, kind }`, `role` 'text' | 'question' | 'option' | 'media',
 * a question's `kind` 'choice' | 'binary' | 'score'. An option belongs to the last question before it (or the first after it). Options:
 * images (fill the 'media' placeholders), specialTokens (default true; false keeps special-token text plain), signal.
 */
export function scoreSpans(handle, segments, options) {
  const converted = Array.from(segments ?? []).map(segmentOf);
  if (converted.length === 0) {
    throw invalid('no segments to score');
  }
  return run(
    'sharplight_model_score_spans',
    options,
    (arena, cancellation) => [
      handle,
      arena.structs(
        native.PromptSegment,
        converted.map((segment) => ({
          text: arena.str(segment.text, 'a segment'),
          role: segment.role,
          kind: segment.kind,
        })),
      ),
      converted.length,
      arena.struct(native.SpanScoringOptions, {
        struct_size: native.SpanScoringOptions.size,
        flags: options.specialTokens === false ? 1 : 0,
        cancellation,
        images: imageArray(arena, options.images),
        image_count: BigInt(options.images?.length ?? 0),
      }),
    ],
    (pointer) => {
      const raw = native.read(pointer, native.SpanScoringResult);
      const count = native.num(raw.option_count);
      return {
        scores: Array.from(native.copyArray(raw.scores, count, Float32Array)),
        probabilities: Array.from(native.copyArray(raw.probabilities, count, Float32Array)),
        optionQuestions: Array.from(native.copyArray(raw.option_questions, count, Int32Array)),
        bestOptions: Array.from(native.copyArray(raw.best_options, raw.question_count, Int32Array)),
        tokenCount: raw.token_count ?? 0,
        totalMs: raw.total_ms,
      };
    },
  );
}

/** A decision value as the library's text: JSON (`JSON.stringify`: a string becomes a JSON string) with `json`, else text only. */
function decisionText(value, json, what) {
  if (value === undefined || value === null) {
    return null;
  }
  if (json) {
    return JSON.stringify(value);
  }
  if (typeof value !== 'string') {
    throw invalid(`${what} must be text (pass json: true for JSON values)`);
  }
  return value;
}

/** A question's options as `{ key, description }`: an object key → description, or an array of keys / `[key, description]` / `{ key, description }` (score levels: descriptions). */
function decisionOptions(options, kind) {
  if (!options) {
    return [];
  }
  if (!Array.isArray(options)) {
    return Object.entries(options).map(([key, description]) => ({
      key,
      description,
    }));
  }
  return options.map((option) => {
    if (Array.isArray(option)) {
      return { key: option[0], description: option[1] };
    }
    if (option && typeof option === 'object') {
      return { key: option.key, description: option.description };
    }
    // Score levels have no keys (level i is "i"); a choice option is its key.
    return kind === 2 ? { key: null, description: option } : { key: option, description: null };
  });
}

/**
 * Answers typed questions about `state` (decision model; task "span-scoring"; what the server's /v1/systemone serves). A question is
 * `{ id, kind: 'choice' | 'binary' | 'score', instructions, options }`; `options`: an object key → description, or an array of keys /
 * `[key, description]` / `{ key, description }` (score questions: the levels' descriptions, lowest first). Options: json (state,
 * instructions and descriptions are JSON values), format ('model', 'clef', 'decision2'), images, specialTokens (default true), signal.
 */
export function decide(handle, state, questions, options) {
  const list = Array.from(questions ?? []);
  if (list.length === 0) {
    throw invalid('no questions');
  }
  const json = Boolean(options.json);
  const format = enumValue(DECISION_FORMATS, options.format ?? 'model', 'decision format');
  return run(
    'sharplight_model_decide',
    options,
    (arena, cancellation) => [
      handle,
      arena.str(decisionText(state, json, 'the state'), 'the state'),
      arena.structs(
        native.DecisionQuestion,
        list.map((question) => {
          const kind = enumValue(KINDS, question.kind ?? 'choice', 'question kind');
          const choices = decisionOptions(question.options, kind);
          return {
            id: arena.str(question.id === undefined ? null : String(question.id), 'the question id'),
            kind,
            instructions: arena.str(decisionText(question.instructions, json, 'the instructions'), 'the instructions'),
            options: arena.structs(
              native.DecisionOption,
              choices.map((choice) => ({
                key: arena.str(choice.key === null || choice.key === undefined ? null : String(choice.key), 'an option key'),
                description: arena.str(decisionText(choice.description, json, 'an option description'), 'an option description'),
              })),
            ),
            option_count: BigInt(choices.length),
          };
        }),
      ),
      list.length,
      arena.struct(native.DecisionOptions, {
        struct_size: native.DecisionOptions.size,
        flags: (json ? 1 : 0) | (options.specialTokens === false ? 2 : 0),
        format,
        cancellation,
        images: imageArray(arena, options.images),
        image_count: BigInt(options.images?.length ?? 0),
      }),
    ],
    (pointer) => {
      const raw = native.read(pointer, native.DecisionResult);
      const answers = [];
      for (let i = 0; i < native.num(raw.answer_count); i++) {
        const answer = native.read(native.at(raw.answers, raw.answer_size, i), native.DecisionAnswer);
        const keys = native.strings(answer.option_keys, answer.option_count);
        const values = native.copyArray(answer.probabilities, answer.option_count, Float64Array);
        // Values that do not apply to the question's kind are NaN.
        const optional = (value) => (value === undefined || Number.isNaN(value) ? null : value);
        answers.push({
          id: answer.id ?? '',
          kind: KINDS[answer.kind] ?? answer.kind,
          choice: answer.choice ?? null,
          score: optional(answer.score),
          confidence: optional(answer.confidence),
          probabilityTrue: optional(answer.probability_true),
          optionKeys: keys,
          probabilities: Object.fromEntries(keys.map((key, j) => [key, values[j]])),
        });
      }
      return {
        answers,
        inputTokens: raw.input_tokens ?? 0,
        totalMs: raw.total_ms,
      };
    },
  );
}

function floats(values) {
  return values instanceof Float32Array ? values : Float32Array.from(values ?? []);
}

/** The series of the argument: one series (numbers) or several (arrays / typed arrays / a mix). */
function seriesList(series) {
  const list = Array.from(series ?? []);
  if (list.length === 0) {
    throw invalid('no series to forecast');
  }
  const single = ArrayBuffer.isView(series) || typeof list[0] === 'number';
  return (single ? [series] : list).map(floats);
}

/**
 * Forecasts series (Chronos, Chronos-Bolt, Chronos-2, TimesFM, Moirai; task "time-series"). `series` is one series (numbers, oldest
 * first, NaN = missing) or several (they need not be aligned). Options: horizon (0 = the model's default), quantileLevels (in (0, 1)),
 * covariates (`{ name, history, future }`) and joint (one multivariate forecast: Chronos-2, Moirai), samples / temperature / topK /
 * seed (sampling models), patchSize / autoPatch (Moirai 1.x), signal.
 */
export function forecast(handle, series, options) {
  const rows = seriesList(series);
  const levels = options.quantileLevels ? floats(options.quantileLevels) : null;
  const covariates = Array.from(options.covariates ?? []);
  const seeded = options.seed !== undefined && options.seed !== null;
  return run(
    'sharplight_model_forecast',
    options,
    (arena, cancellation) => [
      handle,
      arena.structs(
        native.Series,
        rows.map((values) => ({
          values: arena.bytes(values),
          length: BigInt(values.length),
        })),
      ),
      rows.length,
      arena.struct(native.ForecastOptions, {
        struct_size: native.ForecastOptions.size,
        flags: (seeded ? 1 : 0) | (options.autoPatch ? 2 : 0) | (options.joint ? 4 : 0),
        cancellation,
        quantile_levels: levels ? arena.bytes(levels) : null,
        quantile_level_count: BigInt(levels?.length ?? 0),
        covariates: arena.structs(
          native.Covariate,
          covariates.map((covariate) => {
            const history = floats(covariate.history);
            const future = covariate.future === undefined || covariate.future === null ? null : floats(covariate.future);
            return {
              name: arena.str(covariate.name, 'a covariate name'),
              history: arena.bytes(history),
              history_length: BigInt(history.length),
              future: future ? arena.bytes(future) : null,
              future_length: BigInt(future?.length ?? 0),
            };
          }),
        ),
        covariate_count: BigInt(covariates.length),
        seed: BigInt(options.seed ?? 0),
        horizon: options.horizon ?? 0,
        samples: options.samples ?? 0,
        temperature: options.temperature ?? 0,
        top_k: options.topK ?? 0,
        patch_size: options.patchSize ?? 0,
      }),
    ],
    (pointer) => {
      const raw = native.read(pointer, native.ForecastResult);
      const forecasts = [];
      for (let i = 0; i < native.num(raw.count); i++) {
        const item = native.read(native.at(raw.forecasts, raw.forecast_size, i), native.Forecast);
        const horizon = item.horizon;
        const quantileCount = native.num(item.quantile_count);
        const all = native.copyArray(item.quantiles, quantileCount * horizon, Float32Array);
        forecasts.push({
          horizon,
          mean: native.copyArray(item.mean, horizon, Float32Array),
          quantileLevels: native.copyArray(item.quantile_levels, quantileCount, Float32Array),
          // One array per level (ascending), each `horizon` long.
          quantiles: Array.from({ length: quantileCount }, (_, q) => all.subarray(q * horizon, (q + 1) * horizon)),
        });
      }
      return { forecasts, totalMs: raw.total_ms };
    },
  );
}
