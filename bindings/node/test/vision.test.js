// Vision tasks (#2118) on the small models of ~/models/vision/slm (model names as in bindings/python/tests/task_models.py); each test
// skips without its model.
import assert from 'node:assert/strict';
import path from 'node:path';
import { after, before, describe, test } from 'node:test';

import { SharplightError } from '../index.js';
import { createEngine, loadModel, modelPath, models, rejectsWith, skipWithout } from './helpers.js';

const vision = path.join(models, 'vision', 'slm');

/** 320x240: a red 120x120 square on a blue-green gradient (as the Python tests'). */
function picture() {
  const width = 320;
  const height = 240;
  const pixels = new Uint8Array(width * height * 3);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 3;
      const inside = x >= 100 && x < 220 && y >= 60 && y < 180;
      pixels[i] = inside ? 200 : 0;
      pixels[i + 1] = inside ? 40 : y >> 1;
      pixels[i + 2] = inside ? 40 + (x >> 1) : x >> 1;
    }
  }
  return { width, height, format: 'rgb', pixels };
}

const PICTURE = picture();

function toBgra(image) {
  const pixels = new Uint8Array(image.width * image.height * 4);
  for (let i = 0; i < image.width * image.height; i++) {
    pixels[4 * i] = image.pixels[3 * i + 2];
    pixels[4 * i + 1] = image.pixels[3 * i + 1];
    pixels[4 * i + 2] = image.pixels[3 * i];
    pixels[4 * i + 3] = 255;
  }
  return { ...image, format: 'bgra', pixels };
}

const norm = (v) => Math.sqrt(v.reduce((sum, x) => sum + x * x, 0));

const files = {
  classify: modelPath('IMAGE_CLASSIFY_MODEL', path.join(vision, 'resnet-18.slm')),
  embed: modelPath('IMAGE_EMBED_MODEL', path.join(vision, 'siglip-base-patch16-224.slm')),
  detect: modelPath('DETECT_MODEL', path.join(vision, 'rtdetr-r18vd.slm')),
  depth: modelPath('DEPTH_MODEL', path.join(vision, 'depth-anything-v2-small.slm')),
  segment: modelPath('SEGMENT_MODEL', path.join(vision, 'sam2.1-hiera-tiny.slm')),
  semantic: modelPath('SEMANTIC_MODEL', path.join(vision, 'segformer-b0-ade-512.slm')),
  ocr: modelPath('OCR_MODEL', path.join(vision, 'pp-ocrv5-mobile.slm')),
  upscale: modelPath('UPSCALE_MODEL', path.join(vision, 'real-esrgan-x4plus.slm')),
};

describe('vision tasks', { skip: skipWithout() }, () => {
  let engine;
  before(async () => {
    engine = await createEngine();
  });
  after(async () => {
    await engine?.close();
  });

  test('classifyImage', { skip: skipWithout(files.classify) }, async () => {
    const model = await loadModel(engine, files.classify, 'image-classification');
    const result = await model.classifyImage(PICTURE, { topK: 3 });
    assert.equal(result.labels.length, 3);
    assert.ok(result.label);
    assert.ok(result.labels[0].score >= result.labels[1].score && result.labels[1].score >= result.labels[2].score);
    assert.ok((await model.classifyImage(PICTURE, { topK: -1 })).labels.length > 100);
    // RGBA and BGRA are the same picture
    const best = (await model.classifyImage(PICTURE, { topK: 1 })).labels[0];
    assert.equal((await model.classifyImage(toBgra(PICTURE), { topK: 1 })).labels[0].index, best.index);
  });

  test('invalid arguments', { skip: skipWithout(files.classify) }, async () => {
    const model = await loadModel(engine, files.classify, 'image-classification');
    await rejectsWith(model.classifyImage({ width: 4, height: 4, pixels: new Uint8Array(3) }), 'invalid_argument');
    await rejectsWith(model.classifyImage(null), 'invalid_argument');
    await rejectsWith(model.classifyImage({ ...PICTURE, format: 'nope' }), 'invalid_argument');
    await rejectsWith(model.embedImages([]), 'invalid_argument');
    await rejectsWith(model.embedImageTexts([]), 'invalid_argument');
    await rejectsWith(model.segmentImage(PICTURE, {}), 'invalid_argument');
    await rejectsWith(model.segmentImage(PICTURE, { box: [1, 2, 3] }), 'invalid_argument');
    await rejectsWith(model.classifyImage(PICTURE, { candidates: ['a\0b'] }), 'invalid_argument');
    await rejectsWith(model.estimateDepth(PICTURE), 'model_unsupported'); // the wrong task
  });

  test('aborted signal', { skip: skipWithout(files.classify) }, async () => {
    const model = await loadModel(engine, files.classify, 'image-classification');
    await assert.rejects(model.classifyImage(PICTURE, { signal: AbortSignal.abort() }), (error) => {
      assert.ok(error instanceof SharplightError);
      assert.equal(error.name, 'AbortError');
      return true;
    });
  });

  test('image embeddings and zero-shot classification', { skip: skipWithout(files.embed) }, async () => {
    const model = await loadModel(engine, files.embed, 'image-embedding');
    const images = await model.embedImages([PICTURE, toBgra(PICTURE)]);
    const texts = await model.embedImageTexts(['a red square', 'a photo of a dog']);
    assert.equal(images.embeddings.length, 2);
    assert.ok(images.dimensions > 0 && images.dimensions === texts.dimensions);
    assert.ok(Math.abs(norm(images.embeddings[0]) - 1) < 1e-3);
    const diff = Math.max(...images.embeddings[0].map((v, i) => Math.abs(v - images.embeddings[1][i])));
    assert.ok(diff < 1e-3, `BGRA differs by ${diff}`);
    const raw = await model.embedImages(PICTURE, { normalize: false });
    assert.equal(raw.embeddings.length, 1);
    assert.ok(Math.abs(norm(raw.embeddings[0]) - 1) > 1e-3);
    const result = await model.classifyImage(PICTURE, { candidates: ['a photo of a dog', 'a red square'] });
    assert.equal(result.label, 'a red square');
    assert.equal(result.labels[0].index, 1);
  });

  test('output option: into a caller buffer, and a function', { skip: skipWithout(files.embed) }, async () => {
    const model = await loadModel(engine, files.embed, 'image-embedding');
    const expected = await model.embedImages(PICTURE);
    const dimensions = expected.dimensions;
    const target = new Float32Array(dimensions + 8);
    const placed = await model.embedImages(PICTURE, { output: target });
    assert.equal(placed.embeddings[0].buffer, target.buffer);
    assert.deepEqual(Array.from(placed.embeddings[0]), Array.from(expected.embeddings[0]));
    let asked = 0;
    const viaFunction = await model.embedImages(PICTURE, {
      output: (bytes, alignment) => {
        asked++;
        assert.ok(alignment >= 1);
        return new ArrayBuffer(bytes + alignment);
      },
    });
    assert.ok(asked >= 1);
    assert.deepEqual(Array.from(viaFunction.embeddings[0]), Array.from(expected.embeddings[0]));
    // too small: the call fails with the allocator's error
    await rejectsWith(model.embedImages(PICTURE, { output: new Uint8Array(4) }), 'invalid_argument');
  });

  test('detectObjects', { skip: skipWithout(files.detect) }, async () => {
    const model = await loadModel(engine, files.detect, 'object-detection');
    const result = await model.detectObjects(PICTURE, { scoreThreshold: 0.1, maxDetections: 5 });
    assert.ok(result.objects.length > 0 && result.objects.length <= 5);
    const best = result.objects[0];
    assert.ok(best.label);
    assert.ok(best.score >= 0.1 && best.score <= 1 && best.width > 0 && best.box[2] <= 320.5);
    assert.ok(result.objects.every((o) => o.score >= 0.1));
  });

  test('estimateDepth', { skip: skipWithout(files.depth) }, async () => {
    const model = await loadModel(engine, files.depth, 'depth-estimation');
    const depth = await model.estimateDepth(PICTURE);
    assert.equal(depth.width, 320);
    assert.equal(depth.height, 240);
    assert.equal(depth.values.length, 320 * 240);
    assert.ok(depth.values instanceof Float32Array);
    assert.ok(depth.min < depth.max && depth.values[0] >= depth.min && depth.values[0] <= depth.max);
    const small = await model.estimateDepth(PICTURE, { modelSize: true });
    assert.equal(small.values.length, small.width * small.height);
    // into the caller's memory
    const target = new Float32Array(320 * 240);
    const placed = await model.estimateDepth(PICTURE, { output: target });
    assert.equal(placed.values.buffer, target.buffer);
    assert.deepEqual(placed.values.slice(0, 16), depth.values.slice(0, 16));
  });

  test('segmentImage and encodeImage', { skip: skipWithout(files.segment) }, async () => {
    const model = await loadModel(engine, files.segment, 'image-segmentation');
    const result = await model.segmentImage(PICTURE, { points: [[160, 120]] });
    assert.ok(result.masks.length > 1);
    assert.ok(result.masks[0].score >= result.masks.at(-1).score);
    const best = result.masks[0];
    assert.equal(best.mask.width, 320);
    assert.equal(best.mask.height, 240);
    assert.equal(best.mask.format, 'gray');
    assert.ok(Math.abs(best.area - 120 * 120) < 120 * 120 * 0.1); // the red square
    assert.equal(best.mask.pixels.filter((v) => v).length, best.area);

    const encoded = await model.encodeImage(PICTURE);
    assert.deepEqual(await encoded.size(), { width: 320, height: 240 });
    const one = await encoded.segment({ points: [{ x: 160, y: 120 }] }, { singleMask: true });
    assert.equal(one.masks.length, 1);
    assert.ok(Math.abs(one.masks[0].area - 120 * 120) < 120 * 120 * 0.1);
    const boxed = await encoded.segment({ box: [100, 60, 220, 180] }, { singleMask: true });
    assert.ok(Math.abs(boxed.masks[0].area - 120 * 120) < 120 * 120 * 0.1);
    await rejectsWith(encoded.segment({}), 'invalid_argument');
    await encoded.close();
    await encoded.close(); // a no-op
    await rejectsWith(encoded.segment({ points: [[1, 1]] }), 'invalid_state');
    await rejectsWith(encoded.size(), 'invalid_state');

    const scoped = await model.encodeImage(PICTURE);
    try {
      assert.equal((await scoped.size()).width, 320);
    } finally {
      await scoped[Symbol.asyncDispose]();
    }
    await model.close();
  });

  test('an encoded image outlives its engine', { skip: skipWithout(files.segment) }, async () => {
    const own = await createEngine();
    const model = await loadModel(own, files.segment, 'image-segmentation');
    const encoded = await model.encodeImage(PICTURE);
    await own.close(); // releases the encoding; closing it afterwards must not touch the freed handle
    await rejectsWith(encoded.segment({ points: [[160, 120]] }), 'invalid_state');
    await encoded.close();
  });

  test('segmentSemantic', { skip: skipWithout(files.semantic) }, async () => {
    const model = await loadModel(engine, files.semantic, 'image-segmentation-semantic');
    const result = await model.segmentSemantic(PICTURE, { logits: true });
    assert.equal(result.width, 320);
    assert.equal(result.height, 240);
    assert.equal(result.classes.length, 320 * 240);
    assert.ok(result.classCount > 1 && result.classNames.length === result.classCount);
    for (let i = 0; i < result.classes.length; i += 97) {
      assert.ok(result.classes[i] >= 0 && result.classes[i] < result.classCount);
    }
    assert.equal(result.logits.length, result.classCount * result.logitsWidth * result.logitsHeight);
    assert.equal((await model.segmentSemantic(PICTURE)).logits, null);
  });

  test('recognizeText', { skip: skipWithout(files.ocr) }, async () => {
    // Without a font to draw: only that an OCR model answers for a picture (the Python test draws "HELLO 2046" with Pillow).
    const model = await loadModel(engine, files.ocr, 'ocr');
    const result = await model.recognizeText(PICTURE);
    assert.equal(typeof result.text, 'string');
    assert.ok(Array.isArray(result.regions));
  });

  test('upscaleImage', { skip: skipWithout(files.upscale) }, async () => {
    const model = await loadModel(engine, files.upscale, 'image-upscaling');
    const small = { width: 48, height: 32, format: 'rgb', pixels: PICTURE.pixels.slice(0, 48 * 32 * 3) };
    const result = await model.upscaleImage(small);
    assert.ok(result.scale > 1);
    assert.equal(result.image.width, 48 * result.scale);
    assert.equal(result.image.height, 32 * result.scale);
    assert.equal(result.image.pixels.length, 48 * 32 * 3 * result.scale ** 2);
  });
});
