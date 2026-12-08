// Image / video / 3D generation and video enhancement (#2118) on the tiny models of bindings/python/tests/task_models.py; each test skips
// without its model. ENHANCE_MODEL and MESH_MODEL have no default: SHARPLIGHT_TEST_ENHANCE_MODEL / SHARPLIGHT_TEST_MESH_MODEL.
import assert from 'node:assert/strict';
import path from 'node:path';
import { after, before, describe, test } from 'node:test';

import { createEngine, gradientImage, loadModel, modelPath, models, rejectsWith, skipWithout } from './helpers.js';

const tests = path.join(models, 'python-tests');
const imageModel = modelPath('IMAGE_MODEL', path.join(tests, 'tiny-flux.slm'));
const videoModel = modelPath('VIDEO_MODEL', path.join(tests, 'cogvideo.slm'));
const i2vModel = modelPath('VIDEO_I2V_MODEL', path.join(tests, 'cogvideo-i2v.slm'));
const enhanceModel = modelPath('ENHANCE_MODEL', null);
const meshModel = modelPath('MESH_MODEL', null);

const same = (a, b) => Buffer.compare(Buffer.from(a.pixels), Buffer.from(b.pixels)) === 0;

describe('generation', () => {
  let engine;
  before(async () => {
    if (!skipWithout()) {
      engine = await createEngine();
    }
  });
  after(async () => {
    await engine?.close();
  });

  describe('image generation', { skip: skipWithout(imageModel) }, () => {
    let model;
    before(async () => {
      model = await loadModel(engine, imageModel, 'image-generation');
    });
    after(async () => {
      await model?.close();
    });

    test('generates images with progress and previews, reproducibly', async () => {
      const info = await model.imageGenerationInfo();
      assert.ok(info.width > 0 && info.steps > 0 && info.sampler);
      assert.ok(Array.isArray(info.controlModes));
      assert.ok(info.sizeMultiple > 0 && 64 % info.sizeMultiple === 0); // the 64-pixel runs below are multiples of it
      const progress = [];
      const result = await model.generateImage('a cat', {
        width: 64,
        height: 64,
        steps: 2,
        count: 2,
        seed: 7,
        previewInterval: 1,
        onProgress: (p) => progress.push(p),
      });
      assert.equal(result.images.length, 2);
      assert.equal(result.seed, 7);
      for (const image of result.images) {
        assert.equal(image.width, 64);
        assert.equal(image.height, 64);
        assert.equal(image.format, 'rgb');
        assert.equal(image.pixels.length, 64 * 64 * 3);
      }
      assert.ok(progress.some((p) => p.phase === 'denoising' && p.totalSteps > 0));
      const preview = progress.flatMap((p) => p.previews)[0];
      assert.ok(preview && preview.pixels.length > 0 && preview.format === 'rgb');
      assert.ok(progress.at(-1).fraction > 0);
      const again = await model.generateImage('a cat', { width: 64, height: 64, steps: 2, count: 1, seed: 7 });
      assert.ok(same(again.images[0], result.images[0]));
    });

    test('image-to-image', async () => {
      const result = await model.generateImage('a cat', { image: gradientImage(64, 64), strength: 0.5, steps: 2, seed: 1 });
      assert.equal(result.images[0].width, 64);
      assert.equal(result.images[0].height, 64);
    });

    test('inpainting mask works; reference images and controls the model lacks are invalid arguments', async () => {
      const image = gradientImage(64, 64);
      const mask = { width: 64, height: 64, format: 'gray', pixels: new Uint8Array(64 * 64).fill(255) };
      const result = await model.generateImage('a cat', { image, mask, steps: 1, seed: 1 });
      assert.equal(result.images.length, 1);
      await assert.rejects(model.generateImage('a cat', { image, steps: 1, referenceImages: [image] }), /reference images/);
      await assert.rejects(model.generateImage('a cat', { image, steps: 1, controls: [{ image, scale: 0.5 }] }), /ControlNet/);
    });

    test('output buffers: a function places each array, a typed array takes the pixels', async () => {
      const placed = [];
      const result = await model.generateImage('a cat', {
        width: 64,
        height: 64,
        steps: 1,
        seed: 2,
        output: (bytes) => {
          const buffer = new Uint8Array(bytes);
          placed.push(buffer);
          return buffer;
        },
      });
      assert.equal(placed.length, 1);
      assert.equal(result.images[0].pixels.buffer, placed[0].buffer);
      const target = new Uint8Array(64 * 64 * 3);
      const second = await model.generateImage('a cat', { width: 64, height: 64, steps: 1, seed: 2, output: target });
      assert.equal(second.images[0].pixels.buffer, target.buffer);
      assert.ok(same(second.images[0], result.images[0]));
      await assert.rejects(model.generateImage('a cat', { width: 64, height: 64, steps: 1, output: new Uint8Array(4) }), /holds 4 bytes/);
    });

    test('invalid arguments', async () => {
      await assert.rejects(model.generateImage(42), { status: 'invalid_argument' });
      await assert.rejects(model.generateImage('a cat', { image: { width: 4, height: 4 } }), { status: 'invalid_argument' });
      await assert.rejects(model.generateImage('a cat', { image: { width: 4, height: 4, format: 'cmyk', pixels: new Uint8Array(64) } }), {
        status: 'invalid_argument',
      });
      await assert.rejects(model.generateImage('a cat', { controls: [{ encoding: 'nope' }] }), { status: 'invalid_argument' });
      await assert.rejects(model.generateImage('a cat', { sampler: 'no\0sampler' }), { status: 'invalid_argument' });
    });

    test('a throwing progress handler is ignored; cancellation', async () => {
      const result = await model.generateImage('a cat', {
        width: 64,
        height: 64,
        steps: 2,
        onProgress: () => {
          throw new Error('stop here');
        },
      });
      assert.equal(result.images.length, 1);
      await rejectsWith(model.generateImage('a cat', { width: 64, height: 64, steps: 2, signal: AbortSignal.abort() }), 'cancelled');
      const controller = new AbortController();
      await rejectsWith(
        model.generateImage('a cat', { width: 64, height: 64, steps: 2, signal: controller.signal, onProgress: () => controller.abort() }),
        'cancelled',
      );
    });
  });

  describe('video generation', { skip: skipWithout(videoModel) }, () => {
    test('generates a video with progress', async () => {
      const model = await loadModel(engine, videoModel, 'video-generation');
      try {
        const info = await model.videoGenerationInfo();
        assert.ok(info.sizeMultiple > 0 && info.frameStep > 0);
        const progress = [];
        const size = 2 * info.sizeMultiple;
        const video = await model.generateVideo('a cat', {
          width: size,
          height: size,
          frames: 1 + info.frameStep,
          steps: 2,
          seed: 3,
          onProgress: (p) => progress.push(p),
        });
        assert.ok(video.frames.length > 0);
        assert.equal(video.frames[0].width, size);
        assert.equal(video.frames[0].height, size);
        assert.equal(video.seed, 3);
        assert.ok(video.framesPerSecond > 0);
        assert.equal(video.audio, null);
        const phases = new Set(progress.map((p) => p.phase));
        assert.ok(phases.has('denoising') && phases.has('decoding'), [...phases].join());
        await assert.rejects(model.generateVideo('a cat', { image: { width: 2, height: 2 } }), { status: 'invalid_argument' });
      } finally {
        await model.close();
      }
    });
  });

  describe('image-to-video', { skip: skipWithout(i2vModel) }, () => {
    test('takes a first frame', async () => {
      const model = await loadModel(engine, i2vModel, 'video-generation');
      try {
        const info = await model.videoGenerationInfo();
        assert.ok(info.takesImage);
        const first = { width: 64, height: 64, pixels: new Uint8Array(64 * 64 * 3).fill(128) };
        const video = await model.generateVideo('a cat', { image: first, frames: 1 + info.frameStep, steps: 2, seed: 1 });
        assert.ok(video.frames.length > 0);
      } finally {
        await model.close();
      }
    });
  });

  describe('video enhancement', { skip: skipWithout(enhanceModel) }, () => {
    test('upscales frames', async () => {
      const model = await loadModel(engine, enhanceModel, 'video-enhancement');
      try {
        const info = await model.videoEnhancementInfo();
        assert.ok(info.sizeMultiple > 0);
        const frame = gradientImage(32, 32);
        const progress = [];
        const video = await model.enhanceVideo([frame, frame], { scale: 2, seed: 1, onProgress: (p) => progress.push(p) });
        assert.ok(video.frames.length >= 1);
        assert.equal(video.frames[0].width, 64);
        assert.equal(video.frames[0].height, 64);
        assert.ok(progress.length > 0);
        await assert.rejects(model.enhanceVideo([]), { status: 'invalid_argument' });
      } finally {
        await model.close();
      }
    });
  });

  describe('3D generation', { skip: skipWithout(meshModel) }, () => {
    test('generates a mesh', async () => {
      const model = await loadModel(engine, meshModel, '3d-generation');
      try {
        const info = await model.meshGenerationInfo();
        const column = (i) => Math.floor(i / 3) % 64;
        const pixels = new Uint8Array(64 * 64 * 3).map((_, i) => (column(i) >= 16 && column(i) < 48 ? 200 : 30));
        const photo = { width: 64, height: 64, pixels };
        const progress = [];
        const mesh = await model.generateMesh(info.takesImages ? photo : undefined, {
          prompt: info.takesImages ? undefined : 'a cube',
          seed: 1,
          resolution: 64,
          glb: true,
          onProgress: (p) => progress.push(p),
        });
        assert.ok(mesh.vertexCount > 0);
        assert.equal(mesh.positions.length, 3 * mesh.vertexCount);
        if (!mesh.pointCloud) {
          assert.equal(mesh.indices.length, 3 * mesh.triangleCount);
          assert.equal(Buffer.from(mesh.glb.subarray(0, 4)).toString('latin1'), 'glTF');
        }
        assert.ok(progress.length > 0 && progress.every((p) => p.fraction >= 0 && p.fraction <= 1));
      } finally {
        await model.close();
      }
    });
  });
});
