// Multi-vector / sparse embeddings, zero-shot and token classification, entities, span scoring, typed decisions, time series and the
// output allocator (#2118); the assertions of bindings/python/tests/test_text_tasks.py. Each test skips when its model is missing.
import assert from 'node:assert/strict';
import { after, before, describe, test } from 'node:test';
import path from 'node:path';

import { createEngine, loadModel, models, modelPath, rejectsWith, skipWithout } from './helpers.js';

const colbertPath = modelPath('COLBERT_MODEL', path.join(models, 'slm', 'answerai-colbert-small-v1.slm'));
const splade = modelPath('SPLADE_MODEL', path.join(models, 'slm', 'granite-embedding-30m-sparse.slm'));
const zeroShot = modelPath('ZERO_SHOT_MODEL', path.join(models, 'slm', 'nli-deberta-v3-xsmall.slm'));
const ner = modelPath('NER_MODEL', path.join(models, 'slm', 'bert-base-NER.slm'));
const gliner = modelPath('GLINER_MODEL', path.join(models, 'slm', 'tiny-random-gliner.slm'));
const decision = modelPath('DECISION_MODEL', path.join(models, 'gguf', 'tiny-random-vllm-decision2-f32.gguf'));
const forecastPath = modelPath('FORECAST_MODEL', path.join(models, 'slm', 'chronos-bolt-tiny.slm'));

let engine = null;
before(async () => {
  if (!skipWithout(true)) {
    engine = await createEngine();
  }
});
after(async () => {
  await engine?.close();
});

/** Runs `body(model)` on a model loaded for `task`, closing it after (`await using` is not in every runtime we test). */
async function withModel(file, task, body) {
  const model = await loadModel(engine, file, task);
  try {
    await body(model);
  } finally {
    await model.close();
  }
}

/** ColBERT's MaxSim: per row of the query the best dot product with any row of the document, summed. */
function maxSim(query, document, dimensions) {
  let total = 0;
  for (let q = 0; q < query.rows; q++) {
    let best = -Infinity;
    for (let d = 0; d < document.rows; d++) {
      let dot = 0;
      for (let k = 0; k < dimensions; k++) {
        dot += query.vectors[q * dimensions + k] * document.vectors[d * dimensions + k];
      }
      best = Math.max(best, dot);
    }
    total += best;
  }
  return total;
}

describe('multi-vector embeddings', { skip: skipWithout(colbertPath) }, () => {
  let model;
  before(async () => {
    model = await loadModel(engine, colbertPath, 'multi-vector-embedding');
  });

  test('embedMultiVector scores a query against documents with MaxSim', async () => {
    const query = await model.embedMultiVector('where do cats sit?', {
      query: true,
    });
    const documents = await model.embedMultiVector(['The cat sat on the mat.', 'Stock markets fell sharply today.'], { document: true });
    assert.equal(query.count, 1);
    assert.equal(documents.count, 2);
    assert.ok(query.dimensions > 0 && documents.dimensions === query.dimensions);
    assert.equal(documents.offsets[0], 0);
    assert.ok(documents.texts[0].rows > 0 && documents.texts[1].rows > 0);
    const dimensions = documents.dimensions;
    assert.equal(documents.vectors.length, documents.offsets[2] * dimensions);
    assert.equal(documents.tokenIds.length, documents.offsets[2]);
    assert.equal(documents.texts[1].vectors.length, documents.texts[1].rows * dimensions);
    assert.ok(documents.tokenCounts.every((c) => c > 0) && documents.totalTokens > 0);
    assert.ok(maxSim(query.texts[0], documents.texts[0], dimensions) > maxSim(query.texts[0], documents.texts[1], dimensions));
  });

  test('the output option receives the vectors', async () => {
    const texts = ['The cat sat on the mat.', 'Stock markets fell.'];
    const copied = await model.embedMultiVector(texts, { document: true });
    const buffers = [];
    const placed = await model.embedMultiVector(texts, {
      document: true,
      output: (bytes) => {
        buffers.push(new Float32Array(bytes / 4 + 16)); // larger is fine
        return buffers[buffers.length - 1];
      },
    });
    assert.equal(buffers.length, 1);
    assert.equal(placed.vectors.buffer, buffers[0].buffer);
    assert.deepEqual(Array.from(placed.vectors), Array.from(copied.vectors));
    assert.deepEqual(placed.offsets, copied.offsets);
    const direct = new Float32Array(copied.vectors.length);
    await model.embedMultiVector(texts, { document: true, output: direct });
    assert.deepEqual(Array.from(direct), Array.from(copied.vectors));
  });

  test('an output that is too small, or a throwing allocator, fails the call with its error', async () => {
    await rejectsWith(model.embedMultiVector('cat', { output: new Float32Array(1) }), 'invalid_argument');
    await assert.rejects(
      model.embedMultiVector('cat', {
        output: () => {
          throw new RangeError('no memory for you');
        },
      }),
      /no memory for you/,
    );
  });

  test('invalid arguments are invalid_argument', async () => {
    await rejectsWith(model.embedMultiVector([]), 'invalid_argument');
    await rejectsWith(model.embedMultiVector('a', { query: true, document: true }), 'invalid_argument');
  });

  after(async () => {
    await model?.close();
  });
});

describe('sparse embeddings', { skip: skipWithout(splade) }, () => {
  test('embedSparse', async () => {
    await withModel(splade, 'sparse-embedding', async (model) => {
      const result = await model.embedSparse(['cats sit on mats', 'a cat on a mat', 'stock markets fell']);
      assert.equal(result.vectors.length, 3);
      assert.ok(result.vocabularySize > 1000);
      for (const vector of result.vectors) {
        assert.ok(vector.indices.length > 0 && vector.indices.length === vector.weights.length && vector.tokenCount > 0);
        assert.deepEqual(
          Array.from(vector.indices),
          Array.from(vector.indices).sort((a, b) => a - b),
        );
        assert.ok(Array.from(vector.indices).every((i) => i >= 0 && i < result.vocabularySize));
        assert.ok(Array.from(vector.weights).every((w) => w !== 0));
      }
      const dot = (a, b) => {
        const weights = new Map(Array.from(b.indices, (index, i) => [index, b.weights[i]]));
        return Array.from(a.indices).reduce((sum, index, i) => sum + (weights.has(index) ? a.weights[i] * weights.get(index) : 0), 0);
      };
      assert.ok(dot(result.vectors[0], result.vectors[1]) > dot(result.vectors[0], result.vectors[2]));
      const limited = await model.embedSparse('cats sit on mats', {
        maxEntries: 8,
      });
      assert.ok(limited.vectors.every((v) => v.indices.length <= 8));
    });
  });
});

describe('zero-shot classification', { skip: skipWithout(zeroShot) }, () => {
  test('classifyZeroShot', async () => {
    await withModel(zeroShot, 'zero-shot-classification', async (model) => {
      const labels = ['technology', 'sports', 'politics'];
      const result = await model.classifyZeroShot(['The new phone has a great camera.', 'The striker scored twice in the final.'], labels);
      assert.deepEqual(
        result.texts.map((t) => t.labels[0].label),
        ['technology', 'sports'],
      );
      const first = result.texts[0].labels;
      assert.deepEqual(first.map((s) => s.index).sort(), [0, 1, 2]);
      assert.ok(Math.abs(first.reduce((sum, s) => sum + s.score, 0) - 1) < 1e-3);
      const multi = await model.classifyZeroShot('The new phone has a great camera.', labels, {
        multiLabel: true,
        hypothesisTemplate: 'It is about {}.',
      });
      assert.equal(multi.texts[0].labels.length, 3);
      assert.equal(multi.texts[0].labels[0].label, 'technology');
      await rejectsWith(model.classifyZeroShot('x', []), 'invalid_argument');
    });
  });
});

describe('token classification', { skip: skipWithout(ner) }, () => {
  test('classifyTokens', async () => {
    await withModel(ner, 'token-classification', async (model) => {
      // A non-ASCII character first: the offsets must be UTF-16 units of the string, not UTF-8 bytes.
      const text = 'Café owner Angela Merkel visited Paris. 😀 Then Berlin.';
      const { entities } = (await model.classifyTokens(text)).texts[0];
      assert.deepEqual(
        entities.slice(0, 2).map((e) => [e.label, e.text]),
        [
          ['PER', 'Angela Merkel'],
          ['LOC', 'Paris'],
        ],
      );
      assert.ok(entities.every((e) => text.slice(e.start, e.end) === e.text && e.score > 0 && e.score <= 1));
      assert.ok(entities.some((e) => e.text === 'Berlin'));
      const tokens = (
        await model.classifyTokens(text, {
          aggregation: 'none',
          ignoreLabels: [],
        })
      ).texts[0].entities;
      assert.ok(tokens.length >= text.split(' ').length && tokens.every((e) => e.tokenIndex >= 0));
      assert.ok(tokens.some((e) => e.label === 'O') && tokens.some((e) => e.label.startsWith('B-')));
      await rejectsWith(model.classifyTokens('x', { aggregation: 'bogus' }), 'invalid_argument');
    });
  });
});

describe('entity extraction', { skip: skipWithout(gliner) }, () => {
  test('extractEntities', async () => {
    // The random-weight tiny GLiNER: only the shape of the answer is checked.
    await withModel(gliner, 'entity-extraction', async (model) => {
      const text = 'Café Müller works at Apple in Cupertino.';
      const result = await model.extractEntities([text, 'Nothing here.'], ['person', 'company'], { threshold: 0.01 });
      assert.equal(result.texts.length, 2);
      assert.ok(result.texts[0].tokenCount > 0);
      for (const e of result.texts[0].entities) {
        assert.ok(['person', 'company'].includes(e.label));
        assert.equal(text.slice(e.start, e.end), e.text);
        assert.equal(e.tokenIndex, -1);
        assert.ok(e.score > 0.01);
      }
      const none = await model.extractEntities(text, ['person'], {
        threshold: 0.999,
      });
      assert.ok(none.texts[0].entities.length <= result.texts[0].entities.length);
    });
  });
});

describe('span scoring and decisions', { skip: skipWithout(decision) }, () => {
  let model;
  before(async () => {
    model = await loadModel(engine, decision, 'span-scoring');
  });
  after(async () => {
    await model?.close();
  });

  test('scoreSpans', async () => {
    const result = await model.scoreSpans([
      'Context:\nThe app crashes on start.\n\nQuestion:\nWhich team?\nOptions:',
      ['\n<option>\n', 'text'],
      ['mobile\n</option>', 'option'],
      { text: '\n<option>\n' },
      { text: 'billing\n</option>', role: 'option' },
      ['\n\nDecision:', 'question', 'choice'],
    ]);
    assert.equal(result.scores.length, 2);
    assert.equal(result.probabilities.length, 2);
    assert.deepEqual(result.optionQuestions, [0, 0]);
    assert.ok(Math.abs(result.probabilities[0] + result.probabilities[1] - 1) < 1e-4);
    assert.equal(result.bestOptions.length, 1);
    assert.ok(result.tokenCount > 10);
    assert.equal(result.bestOptions[0], result.scores[0] >= result.scores[1] ? 0 : 1);
    await rejectsWith(model.scoreSpans([['Question?', 'question']]), 'invalid_argument'); // a question without options
    await rejectsWith(model.scoreSpans([['x', 'bogus']]), 'invalid_argument');
  });

  test('decide', async () => {
    const decisions = await model.decide('Ticket: the app crashes on start.', [
      {
        id: 'team',
        kind: 'choice',
        instructions: 'Which team owns it?',
        options: { mobile: 'The apps', billing: 'Invoices' },
      },
      {
        id: 'urgency',
        kind: 'score',
        instructions: 'How urgent is it?',
        options: ['not urgent', 'soon', 'now'],
      },
      { id: 'bug', kind: 'binary', instructions: 'Is it a bug report?' },
    ]);
    assert.deepEqual(
      decisions.answers.map((a) => a.id),
      ['team', 'urgency', 'bug'],
    );
    assert.ok(decisions.inputTokens > 0);
    const [team, urgency, bug] = decisions.answers;
    assert.equal(team.kind, 'choice');
    assert.ok(['mobile', 'billing'].includes(team.choice));
    assert.equal(team.score, null);
    assert.deepEqual(Object.keys(team.probabilities).sort(), ['billing', 'mobile']);
    assert.ok(Math.abs(Object.values(team.probabilities).reduce((a, b) => a + b, 0) - 1) < 1e-6);
    assert.equal(urgency.choice, null);
    assert.ok(urgency.score >= 0 && urgency.score <= 2);
    assert.deepEqual(urgency.optionKeys, ['0', '1', '2']);
    assert.ok(bug.probabilityTrue !== null && Math.abs(bug.probabilityTrue - bug.probabilities.true) < 1e-9);
    const asJson = await model.decide({ ticket: 'the app crashes' }, [{ id: 'bug', kind: 'binary', instructions: 'Is it a bug?' }], {
      json: true,
    });
    assert.notEqual(asJson.answers[0].probabilityTrue, null);
    await assert.rejects(
      model.decide('x', [
        {
          id: 'team',
          kind: 'choice',
          instructions: 'Which?',
          options: ['a', 'a'],
        },
      ]),
      (error) => error.status === 'invalid_argument' && /team/.test(error.message),
    );
    await rejectsWith(model.decide('x', []), 'invalid_argument');
  });
});

describe('time series', { skip: skipWithout(forecastPath) }, () => {
  test('forecast', async () => {
    await withModel(forecastPath, 'time-series', async (model) => {
      const history = Array.from({ length: 96 }, (_, i) => Math.sin(i / 4));
      const result = await model.forecast(history, {
        horizon: 12,
        quantileLevels: [0.1, 0.5, 0.9],
      });
      assert.equal(result.forecasts.length, 1);
      const forecast = result.forecasts[0];
      assert.equal(forecast.horizon, 12);
      assert.equal(forecast.mean.length, 12);
      assert.equal(forecast.quantiles.length, 3);
      assert.deepEqual(
        Array.from(forecast.quantileLevels, (q) => Math.round(q * 1000) / 1000),
        [0.1, 0.5, 0.9],
      );
      assert.ok(forecast.quantiles.every((q) => q.length === 12));
      assert.ok(forecast.quantiles[0].every((low, i) => low <= forecast.quantiles[2][i]));
      const truth = [96, 97, 98].map((i) => Math.sin(i / 4));
      assert.ok(truth.every((t, i) => Math.abs(forecast.mean[i] - t) < 0.3)); // a sine is easy
      const several = await model.forecast([history, Float32Array.from(history.slice(0, 50))], { horizon: 6 });
      assert.equal(several.forecasts.length, 2);
      assert.ok(several.forecasts.every((f) => f.horizon === 6));
      await rejectsWith(model.forecast([]), 'invalid_argument');
    });
  });
});
