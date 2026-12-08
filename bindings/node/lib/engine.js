// Engines and devices (docs/c-api.md, "Engine", "Devices", "Plan-fit", "Precompile").
import os from 'node:os';
import path from 'node:path';
import process from 'node:process';

import * as native from './native.js';
import { withCancellation } from './cancel.js';
import { SharplightError } from './errors.js';
import { Model, modelOptions, progressCallback } from './model.js';

const LOG_LEVELS = ['', 'trace', 'debug', 'info', 'warning', 'error'];
const DEVICE_KINDS = ['other', 'cpu', 'integrated_gpu', 'discrete_gpu', 'virtual_gpu'];
const FIT_VERDICTS = ['fits', 'fits_after_unloading', 'needs_offload', 'does_not_fit'];

/** The default storage root: `sharplight/node` in the user's cache folder, or `SHARPLIGHT_NODE_STORAGE`. */
export function defaultStorageRoot() {
  const fromEnvironment = process.env.SHARPLIGHT_NODE_STORAGE;
  if (fromEnvironment) {
    return path.resolve(fromEnvironment);
  }
  const home = os.homedir();
  let cache;
  if (process.platform === 'win32') {
    cache = process.env.LOCALAPPDATA || path.join(home, 'AppData', 'Local');
  } else if (process.platform === 'darwin') {
    cache = path.join(home, 'Library', 'Caches');
  } else {
    cache = process.env.XDG_CACHE_HOME || path.join(home, '.cache');
  }
  return path.join(cache || os.tmpdir(), 'sharplight', 'node');
}

function logLevelNumber(level) {
  const index = LOG_LEVELS.indexOf(level ?? 'info');
  if (index < 1) {
    throw new SharplightError('invalid_argument', `unknown log level ${level}; one of ${LOG_LEVELS.slice(1).join(', ')}`);
  }
  return index;
}

function readDevice(pointer) {
  const raw = native.read(pointer, native.Device);
  return {
    id: raw.id,
    provider: raw.provider,
    name: raw.name,
    kind: DEVICE_KINDS[raw.kind] ?? 'other',
    vendor: raw.vendor ?? '',
    driver: raw.driver ?? '',
    uuid: raw.uuid ?? null,
    totalMemory: native.num(raw.total_memory),
    freeMemory: native.num(raw.free_memory),
    freeMemoryIsExact: raw.free_memory_is_exact === 1,
    features: native.strings(raw.features, raw.feature_count),
    capabilities: readCapabilities(raw),
  };
}

/** The device's capabilities (#2395) as an object of name → value; {} from a library older than the fields. */
function readCapabilities(raw) {
  if (raw.reserved === undefined) {
    return {};
  }
  const names = native.strings(raw.capability_names, raw.capability_count);
  const values = native.strings(raw.capability_values, raw.capability_count);
  return Object.fromEntries(names.map((name, i) => [name, values[i]]));
}

/**
 * An engine: the devices of its providers and the models loaded on them (`sharplight_engine`). Create it with `Engine.create()`;
 * `close()` destroys it with its models (also `await using engine = await Engine.create()`).
 */
export class Engine {
  #handle;
  #logArena;
  #models = new Set();
  #closing = null;

  /** @hideconstructor */
  constructor(handle, logArena) {
    this.#handle = handle;
    this.#logArena = logArena;
  }

  /**
   * Creates an engine. Opens no device and loads no model.
   * @param {import('../index.js').EngineOptions} [options]
   */
  static async create(options = {}) {
    const arena = new native.Arena();
    const logArena = new native.Arena();
    try {
      const root = path.resolve(options.storageRoot ?? defaultStorageRoot());
      let logCallback = null;
      if (options.onLog) {
        const onLog = options.onLog;
        logCallback = logArena.callback((_user, level, category, message) => {
          try {
            onLog(LOG_LEVELS[level] ?? 'error', category ?? '', message ?? '');
          } catch {
            // A throwing log handler must not reach the engine.
          }
        }, native.LogCallback);
      }
      const vulkanDevices = options.vulkanDevices ?? [];
      const raw = arena.struct(native.EngineOptions, {
        struct_size: native.EngineOptions.size,
        abi_version: native.ABI_VERSION,
        storage_root: arena.str(root, 'the storage root'),
        providers: arena.strs(options.providers, 'a provider'),
        provider_count: options.providers?.length ?? 0,
        log_callback: logCallback,
        vulkan_library: arena.str(options.vulkanLibrary),
        vulkan_devices: vulkanDevices.length > 0 ? arena.bytes(Uint32Array.from(vulkanDevices)) : null,
        vulkan_device_count: vulkanDevices.length,
        device_memory_limit: BigInt(options.deviceMemoryLimit ?? 0),
        max_allocation: BigInt(options.maxAllocation ?? 0),
        feature_toggles: arena.strs(options.featureToggles, 'a feature toggle'),
        feature_toggle_count: options.featureToggles?.length ?? 0,
        log_level: logLevelNumber(options.logLevel),
      });
      const [handle] = await native.callAsync('sharplight_engine_create', [raw], 1);
      return new Engine(handle, logArena);
    } catch (error) {
      logArena.release();
      throw error;
    } finally {
      arena.release();
    }
  }

  /** @internal */
  get handle() {
    if (this.#handle === null || this.#closing !== null) {
      throw new SharplightError('invalid_state', 'the engine is closed');
    }
    return this.#handle;
  }

  /** @internal */
  forget(model) {
    this.#models.delete(model);
  }

  /** The devices of the engine's available providers, GPUs first. Opens no device. */
  async devices() {
    const [list] = await native.callAsync('sharplight_engine_get_devices', [this.handle], 1);
    try {
      const raw = native.read(list, native.DeviceList);
      const devices = [];
      for (let i = 0; i < native.num(raw.count); i++) {
        devices.push(readDevice(native.at(raw.devices, raw.device_size, i)));
      }
      return devices;
    } finally {
      native.free(list);
    }
  }

  /** Resolves a device selection ("auto", "gpu", "cpu", a provider name or a device id) to a device; opens the GPUs it compares. */
  async selectDevice(selection = 'auto') {
    const arena = new native.Arena();
    try {
      const [device] = await native.callAsync('sharplight_engine_select_device', [this.handle, arena.str(selection, 'the selection')], 1);
      try {
        return readDevice(device);
      } finally {
        native.free(device);
      }
    } finally {
      arena.release();
    }
  }

  /** Whether the engine saw a device loss that needs a process restart (docs/c-api.md, "Device loss"). */
  async restartRequired() {
    const [result] = await native.callAsync('sharplight_engine_get_restart_required', [this.handle], 1);
    try {
      const raw = native.read(result, native.RestartRequired);
      return {
        restartRequired: raw.restart_required === 1,
        deviceId: raw.device_id ?? null,
        reason: raw.reason ?? null,
        deviceCount: raw.device_count ?? 0,
      };
    } finally {
      native.free(result);
    }
  }

  /**
   * Whether a model with these options fits the device it would load on. Reads only the description at the start of the file (the
   * start of a download is enough); loads nothing.
   * @param {string | import('../index.js').ModelOptions} options
   */
  async planFit(options) {
    const arena = new native.Arena();
    try {
      const [fit] = await native.callAsync('sharplight_engine_plan_fit', [this.handle, modelOptions(arena, options)], 1);
      try {
        const raw = native.read(fit, native.Fit);
        return {
          verdict: FIT_VERDICTS[raw.verdict] ?? 'does_not_fit',
          requiredBytes: native.num(raw.required_bytes),
          availableBytes: native.num(raw.available_bytes),
          freeBytes: native.num(raw.free_bytes),
          totalBytes: native.num(raw.total_bytes),
          reserveBytes: native.num(raw.reserve_bytes),
          weightBytes: native.num(raw.weight_bytes),
          kvBytes: native.num(raw.kv_bytes),
          activationBytes: native.num(raw.activation_bytes),
          cpuShare: raw.cpu_share ?? 0,
          deviceId: raw.device_id ?? null,
          deviceName: raw.device_name ?? null,
          loadsAsConfigured: raw.loads_as_configured === 1,
        };
      } finally {
        native.free(fit);
      }
    } finally {
      arena.release();
    }
  }

  /**
   * Compiles a model for the device it would load on and stores the code where a later load finds it (the engine's artifact store, or
   * with `intoPackage` the model's .slm package). Loads no weights.
   * @param {string | import('../index.js').ModelOptions} options
   * @param {import('../index.js').PrecompileOptions} [precompile]
   */
  async precompile(options, precompile = {}) {
    const arena = new native.Arena();
    try {
      const model = modelOptions(arena, options);
      return await withCancellation(precompile.signal, async (cancellation) => {
        const raw = arena.struct(native.PrecompileOptions, {
          struct_size: native.PrecompileOptions.size,
          flags: precompile.intoPackage ? 1 : 0,
          progress: progressCallback(arena, precompile.onProgress),
          cancellation,
        });
        const [result] = await native.callAsync('sharplight_engine_precompile', [this.handle, model, raw], 1);
        try {
          const r = native.read(result, native.PrecompileResult);
          return {
            deviceCount: r.device_count ?? 0,
            kernels: native.num(r.kernels),
            kernelsCompiled: native.num(r.kernels_compiled),
            devicePrograms: native.num(r.device_programs),
            deviceProgramsReused: native.num(r.device_programs_reused),
            deviceCodeBytes: native.num(r.device_code_bytes),
            durationMs: native.num(r.duration_ms),
            kernelsMs: native.num(r.kernels_ms),
            deviceStageMs: native.num(r.device_stage_ms),
            deviceId: r.device_id ?? null,
          };
        } finally {
          native.free(result);
        }
      });
    } finally {
      arena.release();
    }
  }

  /**
   * Creates a model of the engine; loads nothing and reads no file yet (`model.load()`).
   * @param {string | import('../index.js').ModelOptions} options
   */
  async createModel(options) {
    const arena = new native.Arena();
    try {
      const [handle] = await native.callAsync('sharplight_model_create', [this.handle, modelOptions(arena, options)], 1);
      const model = new Model(this, handle, typeof options === 'string' ? 'chat' : (options.task ?? 'chat'));
      this.#models.add(model);
      return model;
    } finally {
      arena.release();
    }
  }

  /**
   * Creates and loads a model. On failure the model is released.
   * @param {string | import('../index.js').ModelOptions & import('../index.js').LoadOptions} options
   */
  async loadModel(options) {
    const model = await this.createModel(options);
    try {
      await model.load(typeof options === 'string' ? {} : options);
      return model;
    } catch (error) {
      await model.close().catch(() => {});
      throw error;
    }
  }

  /** Destroys the engine: cancels its loads, waits for running calls, destroys its models. Later calls fail; closing again is a no-op. */
  async close() {
    if (this.#handle === null) {
      return;
    }
    this.#closing ??= (async () => {
      const models = [...this.#models];
      for (const model of models) {
        model.detach();
      }
      this.#models.clear();
      try {
        await native.callAsync('sharplight_engine_destroy', [this.#handle]);
      } finally {
        this.#handle = null;
        this.#logArena.release();
        // The destroy released the models' live transcriptions / conversations: no callback of theirs comes any more.
        for (const model of models) {
          model.releaseDetached();
        }
      }
    })();
    await this.#closing;
  }

  async [Symbol.asyncDispose]() {
    await this.close();
  }
}
