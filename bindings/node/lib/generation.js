// Image, video and 3D generation and video enhancement (docs/c-api.md, "Image generation", "Video generation", "Video enhancement",
// "3D generation", "Generation progress").
import * as native from './native.js';
import { imageArray, imagePointer, readImage, readImageAt } from './images.js';
import { enumValue, hasSeed, invalid, run, seedValue } from './call.js';

const GENERATE_SEED = 1;
const TINY_AUTOENCODER = 2;
const VIDEO_DYNAMIC_GUIDANCE = 4;
const VIDEO_NO_DYNAMIC_GUIDANCE = 8;
const VIDEO_TILED_DECODE = 16;
const VIDEO_NO_TILED_DECODE = 32;
const MESH_REMOVE_BACKGROUND = 2;
const MESH_KEEP_BACKGROUND = 4;
const MESH_GLB = 8;
const MESH_POINT_CLOUD = 1;

const PHASES = ['denoising', 'conditioning', 'decoding', 'encoding', 'restoring', 'working'];
const COLOR_CORRECTIONS = ['default', 'none', 'wavelet', 'adain'];
const SIDES = ['unknown', 'front', 'left', 'back', 'right'];
const CONTROL_ENCODINGS = ['signed', 'half_byte_range'];

/** A tri-state option (true = force on, false = force off, undefined = the model's default) as flag bits. */
function tri(value, on, off) {
  return value === undefined || value === null ? 0 : value ? on : off;
}

/**
 * A registered generation callback calling `onProgress` with `{ phase, step, totalSteps, fraction, previews }`; null without one.
 * Previews are copied during the callback (they are valid only then).
 */
function progressCallback(arena, onProgress) {
  if (!onProgress) {
    return null;
  }
  return arena.callback((_user, pointer) => {
    try {
      const raw = native.read(pointer, native.GenerationProgress);
      const previews = [];
      const count = native.num(raw.preview_count);
      for (let i = 0; i < count && raw.previews && raw.preview_size; i++) {
        const preview = readImageAt(native.at(raw.previews, raw.preview_size, i));
        if (preview) {
          previews.push(preview);
        }
      }
      onProgress({
        phase: PHASES[raw.phase] ?? raw.phase,
        step: raw.step ?? 0,
        totalSteps: raw.total_steps ?? 0,
        fraction: raw.fraction ?? 0,
        previews,
      });
    } catch {
      // A throwing handler must not reach the engine.
    }
  }, native.GenerationCallback);
}

async function info(handle, name, type, decode) {
  const [pointer] = await native.callAsync(name, [handle], 1);
  try {
    return decode(native.read(pointer, type));
  } finally {
    native.free(pointer);
  }
}

// ---- Image generation ---------------------------------------------------------------------------------------------------------

/** The defaults and capabilities of an image generation model. */
export function imageGenerationInfo(handle) {
  return info(handle, 'sharplight_model_get_image_generation_info', native.ImageGenerationInfo, (raw) => ({
    flags: raw.flags,
    width: raw.width,
    height: raw.height,
    steps: raw.steps,
    guidanceScale: raw.guidance_scale,
    imageGuidanceScale: raw.image_guidance_scale,
    aestheticScore: raw.aesthetic_score,
    maxReferenceImages: raw.max_reference_images,
    controlNets: raw.control_nets,
    sampler: raw.sampler ?? null,
    controlModes: Array.from(native.copyArray(raw.control_modes, native.num(raw.control_mode_count), Int32Array)),
    sizeMultiple: raw.size_multiple ?? 0,
    guidance: (raw.flags & 1) !== 0,
    imageGuidance: (raw.flags & 2) !== 0,
    aestheticScoreSupported: (raw.flags & 4) !== 0,
    tinyAutoencoder: (raw.flags & 8) !== 0,
    control: (raw.flags & 16) !== 0,
    inpaintingControl: (raw.flags & 32) !== 0,
    controlEncoding: (raw.flags & 64) !== 0,
  }));
}

function controlStructs(arena, controls) {
  const list = Array.from(controls ?? []);
  if (list.length === 0) {
    return null;
  }
  return arena.structs(
    native.ImageControl,
    list.map((control, i) => ({
      struct_size: native.ImageControl.size,
      mode: control.mode === undefined || control.mode === null ? 0 : control.mode + 1,
      scale: control.scale ?? 0,
      start: control.start ?? 0,
      end: control.end ?? 0,
      encoding: enumValue(CONTROL_ENCODINGS, control.encoding, 'control encoding'),
      image: imagePointer(arena, control.image, `control ${i}'s image`),
    })),
  );
}

/**
 * Generates images from `prompt`. Options: negativePrompt, width, height, steps, count, seed, guidanceScale, sampler, image (+ strength:
 * image-to-image; + mask: inpainting), referenceImages, controls (`{ image, mode, scale, start, end, encoding }`), imageGuidanceScale,
 * aestheticScore, negativeAestheticScore, refinerStart, tinyAutoencoder, previewInterval, onProgress, output, signal.
 */
export function generateImage(handle, prompt, options) {
  if (typeof prompt !== 'string') {
    throw invalid('the prompt must be a string');
  }
  return run(
    'sharplight_model_generate_image',
    options,
    (arena, cancellation, output) => [
      handle,
      arena.str(prompt, 'the prompt'),
      arena.struct(native.ImageGenerationOptions, {
        struct_size: native.ImageGenerationOptions.size,
        flags: (hasSeed(options) ? GENERATE_SEED : 0) | (options.tinyAutoencoder ? TINY_AUTOENCODER : 0),
        negative_prompt: arena.str(options.negativePrompt, 'the negative prompt'),
        sampler: arena.str(options.sampler, 'the sampler'),
        image: imagePointer(arena, options.image, 'the image'),
        mask: imagePointer(arena, options.mask, 'the mask'),
        reference_images: imageArray(arena, options.referenceImages, 'reference image'),
        reference_image_count: BigInt(Array.from(options.referenceImages ?? []).length),
        controls: controlStructs(arena, options.controls),
        control_count: BigInt(Array.from(options.controls ?? []).length),
        cancellation,
        on_progress: progressCallback(arena, options.onProgress),
        seed: BigInt(options.seed ?? 0),
        width: options.width ?? 0,
        height: options.height ?? 0,
        steps: options.steps ?? 0,
        count: options.count ?? 0,
        preview_interval: options.previewInterval ?? 0,
        guidance_scale: options.guidanceScale ?? 0,
        image_guidance_scale: options.imageGuidanceScale ?? 0,
        strength: options.strength ?? 0,
        aesthetic_score: options.aestheticScore ?? 0,
        negative_aesthetic_score: options.negativeAestheticScore ?? 0,
        refiner_start: options.refinerStart ?? 0,
        output: output.pointer(arena),
      }),
    ],
    (pointer, output) => {
      const raw = native.read(pointer, native.ImageGenerationResult);
      const images = [];
      for (let i = 0; i < native.num(raw.image_count); i++) {
        const image = readImage(native.read(native.at(raw.images, raw.image_size, i), native.Image), output);
        if (image) {
          images.push(image);
        }
      }
      return { images, seed: seedValue(raw.seed), totalMs: raw.total_ms };
    },
  );
}

// ---- Video generation and enhancement -----------------------------------------------------------------------------------------

/** The defaults and capabilities of a video generation model. */
export function videoGenerationInfo(handle) {
  return info(handle, 'sharplight_model_get_video_generation_info', native.VideoGenerationInfo, (raw) => ({
    flags: raw.flags,
    width: raw.width,
    height: raw.height,
    frames: raw.frames,
    steps: raw.steps,
    framesPerSecond: raw.frames_per_second,
    guidanceScale: raw.guidance_scale,
    sizeMultiple: raw.size_multiple,
    frameStep: raw.frame_step,
    sampler: raw.sampler ?? null,
    negativePrompt: raw.negative_prompt ?? null,
    takesImage: (raw.flags & 1) !== 0,
    requiresImage: (raw.flags & 2) !== 0,
    takesLastImage: (raw.flags & 4) !== 0,
    dynamicGuidance: (raw.flags & 8) !== 0,
  }));
}

function readVideo(pointer, output) {
  const raw = native.read(pointer, native.VideoResult);
  const frames = [];
  for (let i = 0; i < native.num(raw.frame_count); i++) {
    const frame = readImage(native.read(native.at(raw.frames, raw.frame_size, i), native.Image), output);
    if (frame) {
      frames.push(frame);
    }
  }
  const audioFrames = native.num(raw.audio_frames);
  const audio =
    raw.audio_samples && audioFrames > 0
      ? {
          samples: output.array(raw.audio_samples, audioFrames * raw.audio_channels, Float32Array),
          sampleRate: raw.audio_sample_rate,
          channels: raw.audio_channels,
        }
      : null;
  return { frames, framesPerSecond: raw.frames_per_second, seed: seedValue(raw.seed), totalMs: raw.total_ms, audio };
}

/**
 * Generates a video from `prompt`. Options: negativePrompt, width, height, frames, steps, framesPerSecond, seed, guidanceScale,
 * guidanceScale2, sampler, image (image-to-video: the first frame), lastImage, dynamicGuidance / tiledDecode (true = force on, false =
 * force off), previewInterval, onProgress, output (one array per call: a function places the frames and the sound), signal.
 */
export function generateVideo(handle, prompt, options) {
  if (typeof prompt !== 'string') {
    throw invalid('the prompt must be a string');
  }
  return run(
    'sharplight_model_generate_video',
    options,
    (arena, cancellation, output) => [
      handle,
      arena.str(prompt, 'the prompt'),
      arena.struct(native.VideoGenerationOptions, {
        struct_size: native.VideoGenerationOptions.size,
        flags:
          (hasSeed(options) ? GENERATE_SEED : 0) |
          tri(options.dynamicGuidance, VIDEO_DYNAMIC_GUIDANCE, VIDEO_NO_DYNAMIC_GUIDANCE) |
          tri(options.tiledDecode, VIDEO_TILED_DECODE, VIDEO_NO_TILED_DECODE),
        negative_prompt: arena.str(options.negativePrompt, 'the negative prompt'),
        sampler: arena.str(options.sampler, 'the sampler'),
        image: imagePointer(arena, options.image, 'the image'),
        last_image: imagePointer(arena, options.lastImage, 'the last image'),
        cancellation,
        on_progress: progressCallback(arena, options.onProgress),
        seed: BigInt(options.seed ?? 0),
        frames_per_second: options.framesPerSecond ?? 0,
        width: options.width ?? 0,
        height: options.height ?? 0,
        frames: options.frames ?? 0,
        steps: options.steps ?? 0,
        preview_interval: options.previewInterval ?? 0,
        guidance_scale: options.guidanceScale ?? 0,
        guidance_scale_2: options.guidanceScale2 ?? 0,
        output: output.pointer(arena),
      }),
    ],
    readVideo,
  );
}

/** The defaults and capabilities of a video enhancement model. */
export function videoEnhancementInfo(handle) {
  return info(handle, 'sharplight_model_get_video_enhancement_info', native.VideoEnhancementInfo, (raw) => ({
    colorCorrection: COLOR_CORRECTIONS[raw.color_correction] ?? 'default',
    scale: raw.scale,
    framesPerBatch: raw.frames_per_batch,
    sizeMultiple: raw.size_multiple,
    frameMultiple: raw.frame_multiple,
  }));
}

function frameList(frames) {
  if (Array.isArray(frames?.frames)) {
    return frames.frames;
  }
  if (frames && typeof frames === 'object' && 'pixels' in frames) {
    return [frames];
  }
  return Array.from(frames ?? []);
}

/**
 * Restores and upscales `frames` (an image, an array of images of one size, or a video result `{ frames }`). Options: width, height,
 * scale, framesPerSecond, framesPerBatch, colorCorrection ('default' | 'none' | 'wavelet' | 'adain'), seed, onProgress, output, signal.
 */
export function enhanceVideo(handle, frames, options) {
  const list = frameList(frames);
  if (list.length === 0) {
    throw invalid('no frames to enhance');
  }
  return run(
    'sharplight_model_enhance_video',
    options,
    (arena, cancellation, output) => [
      handle,
      imageArray(arena, list, 'frame'),
      list.length,
      arena.struct(native.VideoEnhancementOptions, {
        struct_size: native.VideoEnhancementOptions.size,
        flags: hasSeed(options) ? GENERATE_SEED : 0,
        cancellation,
        on_progress: progressCallback(arena, options.onProgress),
        seed: BigInt(options.seed ?? 0),
        frames_per_second: options.framesPerSecond ?? 0,
        width: options.width ?? 0,
        height: options.height ?? 0,
        scale: options.scale ?? 0,
        frames_per_batch: options.framesPerBatch ?? 0,
        color_correction: enumValue(COLOR_CORRECTIONS, options.colorCorrection, 'color correction'),
        output: output.pointer(arena),
      }),
    ],
    readVideo,
  );
}

// ---- 3D generation ------------------------------------------------------------------------------------------------------------

/** The defaults and capabilities of a 3D generation model. */
export function meshGenerationInfo(handle) {
  return info(handle, 'sharplight_model_get_mesh_generation_info', native.MeshGenerationInfo, (raw) => ({
    flags: raw.flags,
    maxImages: raw.max_images,
    steps: raw.steps,
    guidanceScale: raw.guidance_scale,
    resolution: raw.resolution,
    pointCloud: (raw.flags & 1) !== 0,
    takesImages: (raw.flags & 2) !== 0,
    takesPrompt: (raw.flags & 4) !== 0,
    colors: (raw.flags & 8) !== 0,
    diffusion: (raw.flags & 16) !== 0,
  }));
}

function viewList(views) {
  if (views === undefined || views === null) {
    return [];
  }
  // One image, one view or a list of either; a view has an `image` member.
  const list = Array.isArray(views) ? views : [views];
  return list.map((view) => (view && typeof view === 'object' && view.image ? view : { image: view }));
}

/**
 * Generates a 3D object from `views` (an image, `{ image, side, foreground }` or a list of either; none for text-to-3D models).
 * Options: prompt, seed, resolution, steps, guidanceScale, foregroundRatio, removeBackground (true / false = force), glb (also make the
 * binary glTF), onProgress, output (a function places the arrays one by one), signal.
 */
export function generateMesh(handle, views, options) {
  const list = viewList(views);
  return run(
    'sharplight_model_generate_mesh',
    options,
    (arena, cancellation, output) => [
      handle,
      arena.structs(
        native.MeshView,
        list.map((view, i) => ({
          struct_size: native.MeshView.size,
          side: enumValue(SIDES, view.side, 'side'),
          image: imagePointer(arena, view.image, `view ${i}'s image`),
          foreground: imagePointer(arena, view.foreground, `view ${i}'s foreground`),
        })),
      ),
      list.length,
      arena.struct(native.MeshGenerationOptions, {
        struct_size: native.MeshGenerationOptions.size,
        flags:
          (hasSeed(options) ? GENERATE_SEED : 0) |
          tri(options.removeBackground, MESH_REMOVE_BACKGROUND, MESH_KEEP_BACKGROUND) |
          (options.glb ? MESH_GLB : 0),
        prompt: arena.str(options.prompt, 'the prompt'),
        cancellation,
        on_progress: progressCallback(arena, options.onProgress),
        seed: BigInt(options.seed ?? 0),
        resolution: options.resolution ?? 0,
        steps: options.steps ?? 0,
        guidance_scale: options.guidanceScale ?? 0,
        foreground_ratio: options.foregroundRatio ?? 0,
        output: output.pointer(arena),
      }),
    ],
    (pointer, output) => {
      const raw = native.read(pointer, native.MeshResult);
      const vertices = native.num(raw.vertex_count);
      const triangles = native.num(raw.triangle_count);
      const glbSize = native.num(raw.glb_size);
      return {
        vertexCount: vertices,
        triangleCount: triangles,
        pointCloud: (raw.flags & MESH_POINT_CLOUD) !== 0,
        positions: output.array(raw.positions, vertices * 3, Float32Array),
        normals: raw.normals ? output.array(raw.normals, vertices * 3, Float32Array) : null,
        colors: raw.colors ? output.array(raw.colors, vertices * 3, Uint8Array) : null,
        indices: output.array(raw.indices, triangles * 3, Int32Array),
        glb: raw.glb && glbSize > 0 ? output.array(raw.glb, glbSize, Uint8Array) : null,
        seed: seedValue(raw.seed),
        totalMs: raw.total_ms,
      };
    },
  );
}
