// Vision tasks of a model (docs/c-api.md, "Vision"): classification, image embeddings, detection, depth, segmentation, OCR, upscaling.
import * as native from './native.js';
import { withCancellation } from './cancel.js';
import { SharplightError } from './errors.js';
import { imagePointer, imagePointers, readImage } from './images.js';
import { embeddingResult, invalid, labelScores, run as runCall, textList } from './call.js';

const SCORE_THRESHOLD = 1;
const NO_NORMALIZE = 2;
const NO_MASKS = 4;
const CLASS_AGNOSTIC_NMS = 8;
const MODEL_SIZE = 16;
const LOGITS = 32;
const SINGLE_MASK = 64;
const SEGMENT_BOX = 1;
const REGION_BOX = 1;
const REGION_CONFIDENCE = 2;

/**
 * Runs `name` (call.js `run`): `build(arena, vision)` gives the arguments, where `vision(flags, fields)` encodes the
 * sharplight_vision_options with the call's cancellation and output allocator; `decode(result, output)` the value.
 */
function run(name, options, build, decode) {
  return runCall(
    name,
    options,
    (arena, cancellation, output) =>
      build(arena, (flags = 0, fields = {}) =>
        arena.struct(native.VisionOptions, {
          struct_size: native.VisionOptions.size,
          flags,
          cancellation,
          ...fields,
          output: output.pointer(arena),
        }),
      ),
    decode,
  );
}

/** The `sharplight_segment_prompt` of `{ points, box }` in `arena`. */
function segmentPrompt(arena, prompt) {
  const points = Array.from(prompt?.points ?? []);
  const box = prompt?.box ?? null;
  if (points.length === 0 && box === null) {
    throw invalid('a segmentation prompt needs points or a box');
  }
  if (box !== null && (box.length !== 4 || !Array.from(box).every(Number.isFinite))) {
    throw invalid('box is [left, top, right, bottom]');
  }
  const encoded = points.map((point, i) => {
    const [x, y, positive = true] = Array.isArray(point) ? point : [point?.x, point?.y, point?.positive ?? true];
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      throw invalid(`point ${i} needs finite x and y`);
    }
    return { x, y, positive: positive ? 1 : 0 };
  });
  return arena.struct(native.SegmentPrompt, {
    struct_size: native.SegmentPrompt.size,
    flags: box !== null ? SEGMENT_BOX : 0,
    points: arena.structs(native.SegmentPoint, encoded),
    point_count: BigInt(encoded.length),
    box_x1: box?.[0] ?? 0,
    box_y1: box?.[1] ?? 0,
    box_x2: box?.[2] ?? 0,
    box_y2: box?.[3] ?? 0,
  });
}

function segmentation(pointer, output) {
  const raw = native.read(pointer, native.SegmentationResult);
  const masks = [];
  for (let i = 0; i < native.num(raw.mask_count); i++) {
    const mask = native.read(native.at(raw.masks, raw.mask_size, i), native.SegmentMask, raw.mask_size);
    const image = readImage(mask.mask, output);
    if (image) {
      masks.push({ score: mask.score, area: native.num(mask.area), mask: image });
    }
  }
  return { masks, objectScore: raw.object_score, totalMs: raw.total_ms };
}

/** Classifies an image: over the model's labels, or zero-shot over `options.candidates`. */
export function classifyImage(handle, image, options) {
  const candidates = options.candidates ? Array.from(options.candidates) : [];
  return run(
    'sharplight_model_classify_image',
    options,
    (arena, vision) => [
      handle,
      imagePointer(arena, image),
      arena.strs(candidates, 'a candidate'),
      candidates.length,
      vision(0, { top_k: options.topK ?? 0 }),
    ],
    (pointer) => {
      const raw = native.read(pointer, native.ImageClassificationResult);
      const labels = labelScores(raw.labels, raw.label_size, raw.label_count);
      return { labels, label: labels[0]?.label ?? null, totalMs: raw.total_ms };
    },
  );
}

/** Embeds images. */
export function embedImages(handle, images, options) {
  const list = Array.isArray(images) ? images : [images];
  if (list.length === 0) {
    throw invalid('no images to embed');
  }
  return run(
    'sharplight_model_embed_images',
    options,
    (arena, vision) => [handle, imagePointers(arena, list), list.length, vision(options.normalize === false ? NO_NORMALIZE : 0)],
    embeddingResult,
  );
}

/** Embeds texts on the text side of an image embedding model. */
export function embedImageTexts(handle, texts, options) {
  const list = textList(texts, 'texts to embed');
  return run(
    'sharplight_model_embed_image_texts',
    options,
    (arena, vision) => [handle, arena.strs(list, 'a text'), list.length, vision(options.normalize === false ? NO_NORMALIZE : 0)],
    embeddingResult,
  );
}

/** Finds the objects of an image. */
export function detectObjects(handle, image, options) {
  const threshold = options.scoreThreshold;
  const flags =
    (threshold !== undefined && threshold !== null ? SCORE_THRESHOLD : 0) |
    (options.masks === false ? NO_MASKS : 0) |
    (options.classAgnosticNms ? CLASS_AGNOSTIC_NMS : 0);
  return run(
    'sharplight_model_detect_objects',
    options,
    (arena, vision) => [
      handle,
      imagePointer(arena, image),
      vision(flags, { score_threshold: threshold ?? 0, max_detections: options.maxDetections ?? 0, nms_iou: options.nmsIou ?? 0 }),
    ],
    (pointer, output) => {
      const raw = native.read(pointer, native.DetectionResult);
      const objects = [];
      for (let i = 0; i < native.num(raw.object_count); i++) {
        const o = native.read(native.at(raw.objects, raw.object_size, i), native.DetectedObject, raw.object_size);
        objects.push({
          label: o.label ?? '',
          classIndex: o.class_index,
          score: o.score,
          x: o.x,
          y: o.y,
          width: o.width,
          height: o.height,
          box: [o.x, o.y, o.x + o.width, o.y + o.height],
          readingOrder: o.reading_order ?? -1,
          mask: readImage(o.mask, output),
        });
      }
      return { objects, totalMs: raw.total_ms };
    },
  );
}

/** Estimates the depth of every pixel. */
export function estimateDepth(handle, image, options) {
  return run(
    'sharplight_model_estimate_depth',
    options,
    (arena, vision) => [handle, imagePointer(arena, image), vision(options.modelSize ? MODEL_SIZE : 0)],
    (pointer, output) => {
      const raw = native.read(pointer, native.DepthResult);
      return {
        width: raw.width,
        height: raw.height,
        values: output.array(raw.values, raw.width * raw.height, Float32Array),
        min: raw.min,
        max: raw.max,
        totalMs: raw.total_ms,
      };
    },
  );
}

/** Segments the object a prompt (`options.points`, `options.box`) points at. */
export function segmentImage(handle, image, options) {
  return run(
    'sharplight_model_segment_image',
    options,
    (arena, vision) => [handle, imagePointer(arena, image), segmentPrompt(arena, options), vision(options.singleMask ? SINGLE_MASK : 0)],
    segmentation,
  );
}

/** Encodes an image once (`sharplight_segmentation_image`). Returns the native handle. */
export async function encodeImage(handle, image, options) {
  const arena = new native.Arena();
  try {
    return await withCancellation(options.signal, async (cancellation) => {
      const raw = arena.struct(native.VisionOptions, { struct_size: native.VisionOptions.size, cancellation });
      const [encoded] = await native.callAsync('sharplight_model_encode_image', [handle, imagePointer(arena, image), raw], 1);
      return encoded;
    });
  } finally {
    arena.release();
  }
}

/** Labels every pixel with a class. */
export function segmentSemantic(handle, image, options) {
  return run(
    'sharplight_model_segment_semantic',
    options,
    (arena, vision) => [handle, imagePointer(arena, image), vision((options.modelSize ? MODEL_SIZE : 0) | (options.logits ? LOGITS : 0))],
    (pointer, output) => {
      const raw = native.read(pointer, native.SemanticResult);
      const pixels = raw.width * raw.height;
      const names = raw.class_names ? native.strings(raw.class_names, raw.class_count).map((name) => name ?? null) : [];
      return {
        width: raw.width,
        height: raw.height,
        classes: output.array(raw.classes, pixels, Int32Array),
        classNames: names,
        classCount: raw.class_count,
        logits: raw.logits ? output.array(raw.logits, raw.class_count * raw.logits_width * raw.logits_height, Float32Array) : null,
        logitsWidth: raw.logits_width ?? 0,
        logitsHeight: raw.logits_height ?? 0,
        alpha: raw.alpha ? output.array(raw.alpha, pixels, Float32Array) : null,
        totalMs: raw.total_ms,
      };
    },
  );
}

/** Reads the text of an image. */
export function recognizeText(handle, image, options) {
  return run(
    'sharplight_model_recognize_text',
    options,
    (arena, vision) => [
      handle,
      imagePointer(arena, image),
      vision(0, {
        mode: arena.str(options.mode, 'the mode'),
        input: arena.str(options.input, 'the input'),
        max_tokens: options.maxTokens ?? 0,
      }),
    ],
    (pointer) => {
      const raw = native.read(pointer, native.TextRecognitionResult);
      const regions = [];
      for (let i = 0; i < native.num(raw.region_count); i++) {
        const t = native.read(native.at(raw.regions, raw.region_size, i), native.TextRegion, raw.region_size);
        regions.push({
          text: t.text ?? '',
          box: t.flags & REGION_BOX ? { x: t.x, y: t.y, width: t.width, height: t.height } : null,
          confidence: t.flags & REGION_CONFIDENCE ? t.confidence : null,
        });
      }
      return { text: raw.text ?? '', regions, totalMs: raw.total_ms };
    },
  );
}

/** Upscales an image. */
export function upscaleImage(handle, image, options) {
  return run(
    'sharplight_model_upscale_image',
    options,
    (arena, vision) => [
      handle,
      imagePointer(arena, image),
      vision(0, { tile_size: options.tileSize ?? 0, tile_padding: options.tilePadding ?? 0 }),
    ],
    (pointer, output) => {
      const raw = native.read(pointer, native.UpscaleResult);
      const upscaled = readImage(raw.image, output);
      if (!upscaled) {
        throw new SharplightError('internal', 'the upscaling result has no image');
      }
      return { image: upscaled, scale: raw.scale, totalMs: raw.total_ms };
    },
  );
}

/**
 * An image encoded once by a promptable segmentation model (`model.encodeImage()`), segmented by any number of prompts (clicks) cheaply.
 * It holds host memory (a few MB for SAM 2), not the model: unloading the model invalidates it. `close()` releases it (also
 * `await using`); closing the engine releases what is left.
 */
export class EncodedImage {
  #model;
  #handle;

  /** @hideconstructor */
  constructor(model, handle) {
    this.#model = model;
    this.#handle = handle;
  }

  #live() {
    if (this.#handle === null) {
      throw new SharplightError('invalid_state', 'the encoded image is closed');
    }
    this.#model.engine.handle; // throws once the engine is closed (it released the encoding)
    return this.#handle;
  }

  /** `{ width, height }` of the encoded image in pixels (the prompt's coordinate space). */
  async size() {
    const [width, height] = await native.callAsync('sharplight_segmentation_image_size', [this.#live()], 2);
    return { width, height };
  }

  /**
   * Segments the object the prompt points at: `{ points: [[x, y, positive = true], ...], box: [left, top, right, bottom] }` in pixels
   * of the image. Options: singleMask, output, signal.
   */
  async segment(prompt, options = {}) {
    const handle = this.#live();
    return run(
      'sharplight_segmentation_image_segment',
      options,
      (arena, vision) => [handle, segmentPrompt(arena, prompt), vision(options.singleMask ? SINGLE_MASK : 0)],
      segmentation,
    );
  }

  /** Releases the encoding. Closing again is a no-op. */
  async close() {
    const handle = this.#handle;
    if (handle === null) {
      return;
    }
    this.#handle = null;
    try {
      this.#model.engine.handle;
    } catch {
      return; // the engine's destruction released it
    }
    await native.callAsync('sharplight_segmentation_image_destroy', [handle]);
  }

  async [Symbol.asyncDispose]() {
    await this.close();
  }
}
