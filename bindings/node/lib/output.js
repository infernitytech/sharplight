// Output buffers (docs/c-api.md, "Output buffers"): a sharplight_output_allocator for one call, so the large arrays of a result (samples,
// pixels, embedding values, maps) land in JavaScript memory instead of being copied out of the result.
import * as native from './native.js';
import { SharplightError } from './errors.js';

/**
 * The allocator of one call. Without a target every array goes into an ArrayBuffer of its own, which the result then holds as a typed
 * array (no copy). With a target (the `output` option: a typed array / ArrayBuffer / Buffer for one array, or a function
 * `(bytes, alignment) => ArrayBufferView | ArrayBuffer` called once per array) the arrays go into the caller's memory. An error of the
 * target (too small, misaligned, a function that throws) fails the call with that error.
 */
export class Output {
  #target;
  #placed = new Map(); // address → { buffer, byteOffset, byteLength }
  #used = false;
  /** The error that failed an allocation (the call then reports it instead of out_of_memory). */
  error = null;

  constructor(target = undefined) {
    this.#target = target ?? null;
  }

  /** The `sharplight_output_allocator *` for the options, in `arena` (its callback lives as long as the arena). */
  pointer(arena) {
    const allocate = arena.callback((_user, size, alignment) => this.#allocate(Number(size), Number(alignment)), native.AllocateCallback);
    return arena.struct(native.OutputAllocator, { struct_size: native.OutputAllocator.size, allocate });
  }

  #allocate(size, alignment) {
    if (this.error) {
      return null;
    }
    try {
      const align = Math.max(1, alignment);
      let view;
      if (this.#target === null) {
        const buffer = new ArrayBuffer(size + align);
        const base = native.koffi.address(buffer);
        const offset = Number((BigInt(align) - (base % BigInt(align))) % BigInt(align));
        view = new Uint8Array(buffer, offset, size);
      } else {
        const given = typeof this.#target === 'function' ? this.#target(size, align) : this.#once();
        view = bytesView(given);
        if (view.byteLength < size) {
          throw new SharplightError('invalid_argument', `the output holds ${view.byteLength} bytes; the result needs ${size}`);
        }
        view = view.subarray(0, size);
      }
      const address = native.koffi.address(view.buffer) + BigInt(view.byteOffset);
      if (address % BigInt(align) !== 0n) {
        throw new SharplightError('invalid_argument', `the output is not aligned to ${align} bytes`);
      }
      this.#placed.set(address, { buffer: view.buffer, byteOffset: view.byteOffset, byteLength: view.byteLength });
      return address;
    } catch (error) {
      this.error = error instanceof Error ? error : new Error(String(error));
      return null;
    }
  }

  #once() {
    if (this.#used) {
      throw new SharplightError('invalid_argument', 'the output holds one array; pass a function to place several');
    }
    this.#used = true;
    return this.#target;
  }

  /**
   * `count` elements of `Type` (Float32Array, Uint8Array, ...) at `address` of a result: a view of the memory the allocator handed out,
   * or a copy when the library did not place the array through it.
   */
  array(address, count, Type) {
    const n = Number(count ?? 0);
    if (!address || n === 0) {
      return new Type(0);
    }
    const placed = this.#placed.get(BigInt(address));
    if (placed && placed.byteLength >= n * Type.BYTES_PER_ELEMENT) {
      return new Type(placed.buffer, placed.byteOffset, n);
    }
    return native.copyArray(address, n, Type);
  }

  /** Runs the C call `call()`; an error recorded by the allocator replaces the call's out_of_memory. */
  async run(call) {
    try {
      return await call();
    } catch (error) {
      throw this.error ?? error;
    }
  }
}

function bytesView(value) {
  if (value instanceof ArrayBuffer) {
    return new Uint8Array(value);
  }
  if (ArrayBuffer.isView(value)) {
    return new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
  }
  throw new SharplightError('invalid_argument', 'the output must be a typed array, a Buffer, an ArrayBuffer or a function returning one');
}
