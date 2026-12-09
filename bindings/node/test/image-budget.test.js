// Image token budgets (#2704): an image part's `detail` / `maxTokens` and the model options `imageTokens` / `defaultImageTokens`, as the
// C structs get them. Needs no library.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { imageBudget } from '../lib/chat.js';
import { modelOptions } from '../lib/model.js';
import * as native from '../lib/native.js';

test("an image part's detail and maxTokens become image_tokens", () => {
  assert.equal(imageBudget({ type: 'image' }), 0);
  assert.equal(imageBudget({ type: 'image', detail: 'auto' }), 0);
  assert.equal(imageBudget({ type: 'image', detail: 'low' }), 0xfffffffe);
  assert.equal(imageBudget({ type: 'image', detail: 'high' }), 0xffffffff);
  assert.equal(imageBudget({ type: 'image', maxTokens: 300 }), 300);
  assert.equal(imageBudget({ type: 'image', detail: 'low', maxTokens: 300 }), 300, 'maxTokens wins');
  assert.throws(() => imageBudget({ type: 'image', detail: 'medium' }), { status: 'invalid_argument', message: /detail/ });
  for (const maxTokens of [0, -1, 1.5, 2 ** 31, '300']) {
    assert.throws(() => imageBudget({ type: 'image', maxTokens }), { status: 'invalid_argument', message: /maxTokens/ });
  }
});

test('the detail levels survive the struct', () => {
  const arena = new native.Arena();
  for (const tokens of [0, 300, native.IMAGE_DETAIL_LOW, native.IMAGE_DETAIL_HIGH]) {
    const part = native.read(arena.struct(native.ChatPart, { type: 2, image_tokens: tokens }), native.ChatPart, native.ChatPart.size);
    assert.equal(part.image_tokens, tokens);
  }
});

test('model options carry the image bound and the default budget', () => {
  const arena = new native.Arena();
  const plain = native.read(modelOptions(arena, 'model.gguf'), native.ModelOptions);
  assert.deepEqual([plain.image_tokens, plain.default_image_tokens], [0, 0]);
  const set = native.read(modelOptions(arena, { path: 'model.gguf', imageTokens: 2048, defaultImageTokens: 512 }), native.ModelOptions);
  assert.deepEqual([set.struct_size, set.image_tokens, set.default_image_tokens], [80, 2048, 512]);
});
