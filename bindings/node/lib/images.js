// Images (docs/c-api.md, "Images"): plain `{ width, height, pixels, format, stride }` objects ↔ sharplight_image.
import * as native from './native.js';
import { SharplightError } from './errors.js';

/** Pixel formats by name, as in SHARPLIGHT_PIXEL_*: bytes per pixel in CHANNELS. */
export const PIXEL_FORMATS = ['rgb', 'rgba', 'bgra', 'gray'];
const CHANNELS = { rgb: 3, rgba: 4, bgra: 4, gray: 1 };

function invalid(message) {
  return new SharplightError('invalid_argument', message);
}

/** Bytes per pixel of a format name. */
export function channelsOf(format) {
  return CHANNELS[format] ?? 3;
}

/**
 * The `sharplight_image` fields of an image argument (`{ width, height, pixels, format = 'rgb', stride = 0 }`, pixels a Uint8Array /
 * Buffer / Uint8ClampedArray, e.g. canvas ImageData with format 'rgba'), with the pixels copied into `arena`.
 */
export function imageFields(arena, image, what = 'an image') {
  if (!image || typeof image !== 'object') {
    throw invalid(`${what} must be { width, height, pixels, format?, stride? }`);
  }
  const format = image.format ?? 'rgb';
  const index = PIXEL_FORMATS.indexOf(format);
  if (index < 0) {
    throw invalid(`${what}: unknown pixel format ${format}; one of ${PIXEL_FORMATS.join(', ')}`);
  }
  const width = image.width | 0;
  const height = image.height | 0;
  if (width <= 0 || height <= 0) {
    throw invalid(`${what} needs a positive width and height`);
  }
  const stride = image.stride ?? 0;
  const row = width * CHANNELS[format];
  const pixels = image.pixels ?? image.data;
  if (!ArrayBuffer.isView(pixels) && !(pixels instanceof ArrayBuffer)) {
    throw invalid(`${what} needs its pixels (a Uint8Array)`);
  }
  const bytes =
    pixels instanceof ArrayBuffer ? new Uint8Array(pixels) : new Uint8Array(pixels.buffer, pixels.byteOffset, pixels.byteLength);
  const needed = (stride || row) * (height - 1) + row;
  if (bytes.byteLength < needed) {
    throw invalid(`${what} has ${bytes.byteLength} bytes of pixels; ${width}x${height} ${format} needs ${needed}`);
  }
  return {
    struct_size: native.Image.size,
    width,
    height,
    stride,
    format: index,
    pixels: arena.bytes(bytes),
  };
}

/** A `const sharplight_image *` of an image argument; null for null / undefined. */
export function imagePointer(arena, image, what = 'an image') {
  if (image === null || image === undefined) {
    return null;
  }
  return arena.struct(native.Image, imageFields(arena, image, what));
}

/** A `sharplight_image` array (frames, views) of `images`; null for none. */
export function imageArray(arena, images, what = 'an image') {
  const list = Array.from(images ?? []);
  if (list.length === 0) {
    return null;
  }
  return arena.structs(
    native.Image,
    list.map((image, i) => imageFields(arena, image, `${what} ${i}`)),
  );
}

/** A `const sharplight_image *const *` array of `images` (one pointer per image); null for none. */
export function imagePointers(arena, images, what = 'an image') {
  const list = Array.from(images ?? []);
  if (list.length === 0) {
    return null;
  }
  const pointers = list.map((image, i) => imagePointer(arena, image, `${what} ${i}`));
  const table = arena.alloc(8 * pointers.length);
  pointers.forEach((pointer, i) => native.koffi.encode(table, 8 * i, 'void *', pointer));
  return table;
}

/**
 * An image of a result from its decoded `sharplight_image` fields (`raw`, e.g. a member read with `read`): pixels through `output`
 * (an Output: a view of the memory it handed out, else a copy) or copied when `output` is null. Null when it has no pixels.
 */
export function readImage(raw, output = null) {
  if (!raw || !raw.pixels || raw.width <= 0 || raw.height <= 0) {
    return null;
  }
  const format = PIXEL_FORMATS[raw.format] ?? 'rgb';
  const row = raw.width * CHANNELS[format];
  const stride = raw.stride || row;
  const bytes = stride * (raw.height - 1) + row;
  const pixels = output ? output.array(raw.pixels, bytes, Uint8Array) : native.copyArray(raw.pixels, bytes, Uint8Array);
  return { width: raw.width, height: raw.height, format, stride, pixels };
}

/** The image of a `sharplight_image *` (e.g. a preview during a callback: always copied). */
export function readImageAt(pointer) {
  return pointer ? readImage(native.read(pointer, native.Image)) : null;
}
