/*
 * Sharplight C API. The full contract (threads, ownership, versioning) is in docs/c-api.md.
 *
 * - Every string is UTF-8 and NUL terminated, in both directions.
 * - Ownership of out parameters (each result type's comment repeats it; tools/c-api-check/check-ownership.py checks that every one says):
 *   owned results (structs, lists, error messages) are one allocation: release it with one sharplight_free(). Strings and arrays inside a
 *   returned struct belong to that allocation, except the large arrays placed with a sharplight_output_allocator, which belong to the host.
 *   Handles (engines, models, cancellations, live transcriptions, speech conversations, encoded images) are released by their own
 *   _destroy / _finish function. Borrowed: what a callback receives is valid during that call only. Results of sharplight_version() and
 *   sharplight_status_name() are static and must not be freed.
 * - Functions returning a sharplight_status take an optional `char **error` (may be NULL). It is set to NULL on success and to a
 *   message on failure; release the message with sharplight_free(). Other out parameters are set to NULL on failure.
 * - Every function may be called from any thread, concurrently. Callbacks must not call the API (except sharplight_free(),
 *   sharplight_version(), sharplight_abi_version(), sharplight_status_name() and sharplight_cancellation_cancel()) and must not
 *   unwind (panic, throw, longjmp).
 * - The library cannot be unloaded (no dlclose / FreeLibrary).
 */
#ifndef SHARPLIGHT_H
#define SHARPLIGHT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define SHARPLIGHT_API __declspec(dllimport)
#define SHARPLIGHT_CALL __cdecl
#else
#define SHARPLIGHT_API
#define SHARPLIGHT_CALL
#endif

/*
 * Number of the binary interface this header describes. It changes only when existing binaries would break (2 since Sharplight 0.6:
 * docs/migration.md, "C API (ABI 2)").
 *
 * Names: sharplight_<object>_<verb>; queries returning a result struct are sharplight_<object>_get_<what>. Structs: the first field is
 * struct_size; a `reserved` field (always 0) is padding and stands last, or right after struct_size where every other field is 8 bytes wide
 * (fields added later, such as `output` (#1518), follow it: new fields are only ever appended).
 * Boolean options are bits of a `flags` field.
 */
#define SHARPLIGHT_ABI_VERSION 2u

typedef int32_t sharplight_status;
enum {
    SHARPLIGHT_OK = 0,
    SHARPLIGHT_ERROR_INVALID_ARGUMENT = 1,  /* a NULL, unknown or malformed argument, an unknown device or provider, a stale handle */
    SHARPLIGHT_ERROR_ABI_MISMATCH = 2,      /* the host was built for another SHARPLIGHT_ABI_VERSION */
    SHARPLIGHT_ERROR_INVALID_STATE = 3,     /* not allowed now: called from a callback, or the engine is being destroyed */
    SHARPLIGHT_ERROR_FILE = 4,              /* a file or folder is missing, unreadable or not writable */
    SHARPLIGHT_ERROR_MODEL_UNSUPPORTED = 5, /* the model's format, architecture or weights are not supported, or its file is damaged */
    SHARPLIGHT_ERROR_OUT_OF_MEMORY = 6,     /* the model does not fit, or the device or host is out of memory */
    SHARPLIGHT_ERROR_DEVICE_LOST = 7,       /* the driver lost the device; see sharplight_engine_get_restart_required() for what to do */
    SHARPLIGHT_ERROR_CANCELLED = 8,
    SHARPLIGHT_ERROR_INTERNAL = 9           /* anything else; the message names the cause */
};

typedef int32_t sharplight_log_level;
enum {
    SHARPLIGHT_LOG_TRACE = 1,
    SHARPLIGHT_LOG_DEBUG = 2, /* includes the engine's diagnostic lines */
    SHARPLIGHT_LOG_INFO = 3,
    SHARPLIGHT_LOG_WARNING = 4,
    SHARPLIGHT_LOG_ERROR = 5
};

typedef int32_t sharplight_device_kind;
enum {
    SHARPLIGHT_DEVICE_OTHER = 0,
    SHARPLIGHT_DEVICE_CPU = 1,
    SHARPLIGHT_DEVICE_INTEGRATED_GPU = 2,
    SHARPLIGHT_DEVICE_DISCRETE_GPU = 3,
    SHARPLIGHT_DEVICE_VIRTUAL_GPU = 4
};

/* An engine. Opaque: never dereference it. Owned by the host: release it with sharplight_engine_destroy(). */
typedef struct sharplight_engine sharplight_engine;

/*
 * Receives one log message. The strings are valid during the call only. Comes on any thread, also on several at once and on threads
 * the engine creates, until sharplight_engine_destroy() has returned. Return quickly and do not wait for other threads.
 */
typedef void(SHARPLIGHT_CALL *sharplight_log_callback)(void *user_data, sharplight_log_level level, const char *category,
                                                       const char *message);

/* Options of sharplight_engine_create(). Initialize with SHARPLIGHT_ENGINE_OPTIONS_INIT; new fields are added at the end. */
typedef struct sharplight_engine_options {
    uint32_t struct_size; /* sizeof(sharplight_engine_options) */
    uint32_t abi_version; /* SHARPLIGHT_ABI_VERSION */
    /* Absolute path of the folder for configuration, kernel caches and other files the engine writes; created when missing. Required.
       The environment (SHARPLIGHT_HOME, SHARPLIGHT_COMPILATION_CACHE) and the settings of other Sharplight installations do not
       change it. */
    const char *storage_root;
    /* Names of the providers to register ("metal", "vulkan", "cuda", "webgpu", "cpu"; "cuda" only in the linux-x64 and win-x64
       libraries, with NVRTC next to the library); NULL with count 0 = all of them except "webgpu", which is registered only when named
       (it needs a webgpu.h library such as wgpu-native). Registered in that order: "auto" prefers Vulkan over CUDA and WebGPU on NVIDIA
       GPUs, select "cuda:N" for CUDA, "webgpu:0" for WebGPU. */
    const char *const *providers;
    size_t provider_count;
    /* NULL = messages go to stderr. With a callback the engine writes nothing to stderr (drivers may). */
    sharplight_log_callback log_callback;
    void *log_user_data;
    /*
     * Process-wide device settings (docs/c-api.md, "Process-wide settings"). They apply to every engine of the process, as the
     * environment variables named here do (these fields win over them). An engine created with a value other than the one already in
     * use fails with SHARPLIGHT_ERROR_INVALID_STATE; NULL / 0 leaves a setting as it is.
     */
    const char *vulkan_library;      /* macOS and Android: the Vulkan library to load (SHARPLIGHT_VULKAN_LIBRARY); NULL = the default */
    const uint32_t *vulkan_devices;  /* Vulkan enumeration indices of the devices to list (SHARPLIGHT_VK_DEVICES); NULL with count 0 = all */
    size_t vulkan_device_count;
    uint64_t device_memory_limit;    /* bytes of memory each device may hold, as if it had no more (SHARPLIGHT_LIMIT_DEVICE_MEMORY); 0 = all */
    uint64_t max_allocation;         /* the largest single device allocation in bytes (SHARPLIGHT_LIMIT_MAX_ALLOCATION); 0 = the driver's */
    /* Feature toggles, "NAME=VALUE" each (with or without the SHARPLIGHT_ prefix): the switches of docs/c-api.md, "Process-wide settings". */
    const char *const *feature_toggles;
    size_t feature_toggle_count;
    sharplight_log_level log_level; /* the lowest level reported; SHARPLIGHT_LOG_INFO in the initializer, 0 is not a level */
    uint32_t reserved;              /* 0 */
} sharplight_engine_options;

#define SHARPLIGHT_ENGINE_OPTIONS_INIT                                                                                              \
    {                                                                                                                               \
        (uint32_t)sizeof(sharplight_engine_options), SHARPLIGHT_ABI_VERSION, NULL, NULL, 0, NULL, NULL, NULL, NULL, 0, 0, 0, NULL, 0, \
            SHARPLIGHT_LOG_INFO, 0                                                                                                  \
    }

/*
 * A device. Read only fields below struct_size (a newer library may append some). sharplight_engine_select_device() returns one; one
 * sharplight_free() releases it. In a sharplight_device_list the devices belong to the list.
 */
typedef struct sharplight_device {
    uint32_t struct_size;
    sharplight_device_kind kind;
    const char *id;       /* "provider:index", for device selection; stable while the process runs */
    const char *provider; /* "metal", "vulkan", "cpu" */
    const char *name;
    const char *vendor; /* "" when unknown */
    const char *driver; /* "" when unknown */
    const char *uuid;   /* NULL when unknown; equal for the same GPU under several providers */
    uint64_t total_memory;
    uint64_t free_memory; /* what this process can still allocate */
    int32_t free_memory_is_exact; /* 1 = measured, 0 = an estimate (e.g. the total, of a device that was not opened) */
    uint32_t feature_count;
    const char *const *features; /* detected optional features, sorted */
    /* Provider-specific details (#2395; read them only when struct_size covers them): capability_count names, sorted, and their values at
       the same index, e.g. the CPU device's "native_cpu_library" ("loaded", or why libsharplight_cpu was not loaded). Informational: names
       and values may change between versions. */
    const char *const *capability_names;
    const char *const *capability_values;
    uint32_t capability_count;
    uint32_t reserved;
} sharplight_device;

/* The result of sharplight_engine_get_devices(); one sharplight_free() releases it with its devices. */
typedef struct sharplight_device_list {
    uint32_t struct_size;
    uint32_t device_size; /* stride of `devices`: use sharplight_device_at(), never plain indexing */
    size_t count;
    const sharplight_device *devices;
} sharplight_device_list;

static inline const sharplight_device *sharplight_device_at(const sharplight_device_list *list, size_t index) {
    return (const sharplight_device *)((const char *)list->devices + index * list->device_size);
}

/* The library's SHARPLIGHT_ABI_VERSION. Check it before anything else. */
SHARPLIGHT_API uint32_t SHARPLIGHT_CALL sharplight_abi_version(void);

/* The Sharplight version with the commit, e.g. "0.5.12-alpha+a1b2c3d4e5". Static. */
SHARPLIGHT_API const char *SHARPLIGHT_CALL sharplight_version(void);

/* Name of a status, e.g. "invalid_argument"; "unknown" for other values. Static. */
SHARPLIGHT_API const char *SHARPLIGHT_CALL sharplight_status_name(sharplight_status status);

/* Releases anything the API returned (not handles, not static strings). NULL is allowed. */
SHARPLIGHT_API void SHARPLIGHT_CALL sharplight_free(void *pointer);

/* Creates an engine. Opens no device and loads no model. The options are copied. */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_engine_create(const sharplight_engine_options *options,
                                                                          sharplight_engine **engine, char **error);

/*
 * Cancels the engine's loads and preparations, waits for the calls running on it, unloads and destroys its models (their handles become
 * stale), then releases it. The callbacks are not called after the return. NULL is allowed.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_engine_destroy(sharplight_engine *engine, char **error);

/* Lists the devices of the engine's available providers, GPUs first. Opens no device. */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_engine_get_devices(sharplight_engine *engine, sharplight_device_list **devices,
                                                                               char **error);

/*
 * Resolves a device selection: "auto" (or NULL), "gpu", "cpu", a provider name or a device id. "auto" takes the GPU with the most free
 * memory of the best class (discrete before integrated), and the CPU without a GPU; it opens the GPUs it compares. No model is known
 * yet here: loading with "auto" may take another device when the model does not fit.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_engine_select_device(sharplight_engine *engine, const char *selection,
                                                                                 sharplight_device **device, char **error);

/* The result of sharplight_engine_get_restart_required(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_restart_required {
    uint32_t struct_size;
    /* 1 = a device was lost in a way its driver does not recover from within this process: its models fail every request until the
       process is restarted, and a new engine in this process cannot use it either. 0 = no such loss: after SHARPLIGHT_ERROR_DEVICE_LOST,
       unload and load the model again (or destroy the engine and create a new one). */
    int32_t restart_required;
    const char *device_id;  /* the first such device (as in sharplight_device.id); NULL when restart_required is 0 */
    const char *reason;     /* the driver's message of that loss; NULL when restart_required is 0 */
    uint32_t device_count;  /* devices with such a loss */
    uint32_t reserved;
} sharplight_restart_required;

/*
 * Whether the engine saw a device loss that needs a process restart. Once set it stays set for the engine. Cheap and opens nothing:
 * call it after SHARPLIGHT_ERROR_DEVICE_LOST to choose between reloading the model and restarting the process (docs/c-api.md, "Device loss").
 * The CUDA provider sets it when a sticky CUDA error (illegal address, trap, ...) survives the reopen of the device after the loss.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_engine_get_restart_required(sharplight_engine *engine,
                                                                                        sharplight_restart_required **result, char **error);

/* ---- Models (docs/c-api.md, "Models") ---------------------------------------------------------------------------------------- */

/* A model of an engine: its file and load settings, loaded or not. Opaque. Owned by the host: release it with sharplight_model_destroy()
   (sharplight_engine_destroy() releases the ones left). */
typedef struct sharplight_model sharplight_model;

/* Cancels the loads, preparations and requests it is passed to. Opaque; any thread, also from callbacks. Owned by the host: release it
   with sharplight_cancellation_destroy(). */
typedef struct sharplight_cancellation sharplight_cancellation;

/*
 * Output buffers (docs/c-api.md, "Output buffers"): the options of functions with large results (audio, images, video, depth and segmentation
 * maps, embeddings) take an optional allocator. With one, the large arrays of the result (samples, pixels, embedding values, class maps) go
 * into memory it returns instead of the result's own allocation: a host can generate straight into its own audio buffers, textures or
 * tensors. Those arrays belong to the host (sharplight_free() of the result does not release them; free them the way the allocator
 * allocated them). Everything else of the result (the struct, strings, small arrays) stays in the one allocation for sharplight_free().
 *
 * `allocate` is called during the call, on the calling thread or one of the engine's, once per array (none for an empty array), before
 * the result is written; it must return `size` bytes aligned to `alignment` (1, 4 or 8), or NULL to fail the call with
 * SHARPLIGHT_ERROR_OUT_OF_MEMORY. Like every callback it must not call the API. When the call fails after an allocation, nothing points to
 * the memory the allocator handed out: the host releases it (an arena per call makes that trivial).
 */
typedef void *(SHARPLIGHT_CALL *sharplight_allocate_callback)(void *user_data, size_t size, size_t alignment);

typedef struct sharplight_output_allocator {
    uint32_t struct_size;                 /* sizeof(sharplight_output_allocator) */
    uint32_t reserved;                    /* 0 */
    sharplight_allocate_callback allocate; /* not NULL */
    void *user_data;                      /* passed to allocate */
} sharplight_output_allocator;

/* Flags of sharplight_model_options. */
enum {
    SHARPLIGHT_MODEL_CPU_OFFLOAD = 1u /* layers that do not fit the device run on the CPU */
};

/* What a model is loaded with; also the input of plan-fit and precompile. Initialize with SHARPLIGHT_MODEL_OPTIONS_INIT; 0 / NULL = the default. */
typedef struct sharplight_model_options {
    uint32_t struct_size;   /* sizeof(sharplight_model_options) */
    uint32_t flags;         /* SHARPLIGHT_MODEL_* */
    const char *path;       /* the model file (.gguf, .slm); required. Plan-fit also takes the start of a file (a partial download). */
    /* What the model does: NULL or "chat" = a chat model (sharplight_model_chat); "speech-recognition" = a speech recognizer
       (Whisper, Parakeet, Canary, ... GGUF; sharplight_model_transcribe, sharplight_live_transcription_start); "text-embedding"
       (sharplight_model_embed); "text-reranking" (sharplight_model_rerank); "text-classification" (sharplight_model_classify_text);
       "speech-synthesis" (sharplight_model_synthesize_speech); "multi-vector-embedding" (sharplight_model_embed_multi_vector);
       "sparse-embedding" (sharplight_model_embed_sparse); "zero-shot-classification" (sharplight_model_classify_zero_shot);
       "token-classification" (sharplight_model_classify_tokens); "entity-extraction" (sharplight_model_extract_entities); "span-scoring"
       (sharplight_model_score_spans); "time-series" (sharplight_model_forecast); "voice-activity", "audio-embedding",
       "audio-separation", "audio-codec", "music-generation", "audio-generation" (docs/c-api.md, "Audio tasks"). Every other task kind
       of the engine (docs/c-api.md, "Tasks") loads, plans and prepares too; its request functions follow. */
    const char *task;
    const char *device;     /* a device selection (see sharplight_engine_select_device); NULL = "auto" */
    const char *kv_type;    /* KV cache type: "f16", "bf16", "q8_0", ...; NULL = the model's default */
    const char *projector;  /* vision projector file (mmproj); NULL = the one found next to the model, if any */
    int64_t kv_tokens;      /* KV budget of a batching engine (the open sequential engine ignores it); 0 = every slot's full context */
    int32_t context_length; /* tokens per sequence; 0 = 4096 */
    int32_t slots;          /* concurrent requests (independent sessions, the rest queued); fixed at load; 0 = 1 */
    int32_t batch_tokens;   /* prompt tokens per step; 0 = automatic */
    int32_t image_tokens;   /* vision chat models: the most tokens one image becomes, the bound the vision encoder is compiled for (#2704;
                               fixed at load, the upper limit of sharplight_chat_part.image_tokens); 0 = the model's own budget (at most
                               1,024). Was `reserved` (0): same offset and size */
    int32_t default_image_tokens; /* vision chat models: the budget of image parts with image_tokens 0 ("auto"), within the compiled
                                     bound (#2704); 0 = the compiled bound */
    uint32_t reserved;      /* 0 */
} sharplight_model_options;

#define SHARPLIGHT_MODEL_OPTIONS_INIT \
    { (uint32_t)sizeof(sharplight_model_options), 0, NULL, NULL, NULL, NULL, NULL, 0, 0, 0, 0, 0, 0, 0 }

typedef int32_t sharplight_fit_verdict;
enum {
    SHARPLIGHT_FIT_FITS = 0,                 /* fits in the free memory, with the reserve to spare */
    SHARPLIGHT_FIT_FITS_AFTER_UNLOADING = 1, /* fits once other models of the engine are unloaded */
    SHARPLIGHT_FIT_NEEDS_OFFLOAD = 2,        /* fits only with layers on the CPU (SHARPLIGHT_MODEL_CPU_OFFLOAD) */
    SHARPLIGHT_FIT_DOES_NOT_FIT = 3
};

/* The result of sharplight_engine_plan_fit(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_fit {
    uint32_t struct_size;
    sharplight_fit_verdict verdict;
    uint64_t required_bytes;   /* the model's part on the device: weights + KV cache + activations */
    uint64_t available_bytes; /* what the model may use there: free memory (plus what unloading frees) minus the reserve */
    uint64_t free_bytes;      /* free memory of the device now */
    uint64_t total_bytes;
    uint64_t reserve_bytes;   /* kept free for other applications */
    uint64_t weight_bytes;
    uint64_t kv_bytes;        /* KV cache and other per-sequence state */
    uint64_t activation_bytes;
    double cpu_share;         /* share of the model on the CPU, 0..1 (SHARPLIGHT_FIT_NEEDS_OFFLOAD) */
    const char *device_id;    /* the device the model would load on, e.g. "vulkan:0" */
    const char *device_name;
    int32_t loads_as_configured; /* 1 = a load with these options succeeds (it fits, or offloads as allowed) */
    uint32_t reserved;
} sharplight_fit;

typedef int32_t sharplight_phase;
enum {
    SHARPLIGHT_PHASE_READING = 1,      /* reading the model file's description */
    SHARPLIGHT_PHASE_BUILDING = 2,     /* building the compute graphs */
    SHARPLIGHT_PHASE_PLACING = 3,      /* planning the placement on the devices */
    SHARPLIGHT_PHASE_KERNELS = 4,      /* kernels: completed of total, `cached` of them were stored already */
    SHARPLIGHT_PHASE_DEVICE_STAGE = 5, /* device programs (pipelines) of the kernels: completed of total */
    SHARPLIGHT_PHASE_WEIGHTS = 6,      /* weights read and copied to the device: completed of total bytes */
    SHARPLIGHT_PHASE_READY = 7         /* the end, once */
};

/* One progress report; valid during the callback only. Phases overlap (kernels compile while weights upload); each phase's numbers rise. */
typedef struct sharplight_progress {
    uint32_t struct_size;
    sharplight_phase phase;
    uint64_t completed;
    uint64_t total;
    uint64_t cached;
    const char *device; /* the device's name, or NULL */
} sharplight_progress;

/*
 * Receives progress. Called on the engine's threads, one call at a time, never after the function it was passed to has returned.
 * Return quickly; it may call sharplight_cancellation_cancel() and the functions callbacks may call (see the top of this header).
 */
typedef void(SHARPLIGHT_CALL *sharplight_progress_callback)(void *user_data, const sharplight_progress *progress);

/* Options of sharplight_model_load(). Initialize with SHARPLIGHT_LOAD_OPTIONS_INIT. NULL options = no progress, no cancellation. */
typedef struct sharplight_load_options {
    uint32_t struct_size;
    uint32_t flags; /* none yet: 0 */
    sharplight_progress_callback progress;
    void *progress_user_data;
    sharplight_cancellation *cancellation; /* NULL = not cancellable */
} sharplight_load_options;

#define SHARPLIGHT_LOAD_OPTIONS_INIT { (uint32_t)sizeof(sharplight_load_options), 0, NULL, NULL, NULL }

/* Flags of sharplight_precompile_options. */
enum {
    /* Store into the model's .slm package instead of the engine's artifact store (cache/artifacts of the storage root). */
    SHARPLIGHT_PRECOMPILE_INTO_PACKAGE = 1u
};

/* Options of sharplight_engine_precompile(). Initialize with SHARPLIGHT_PRECOMPILE_OPTIONS_INIT. NULL options = the defaults. */
typedef struct sharplight_precompile_options {
    uint32_t struct_size;
    uint32_t flags; /* SHARPLIGHT_PRECOMPILE_* */
    sharplight_progress_callback progress;
    void *progress_user_data;
    sharplight_cancellation *cancellation;
} sharplight_precompile_options;

#define SHARPLIGHT_PRECOMPILE_OPTIONS_INIT { (uint32_t)sizeof(sharplight_precompile_options), 0, NULL, NULL, NULL }

/* The result of sharplight_engine_precompile(), summed over the devices of the placement; one sharplight_free() releases it. Read only
   fields below struct_size. */
typedef struct sharplight_precompile_result {
    uint32_t struct_size;
    uint32_t device_count;
    uint64_t kernels;          /* kernels of the model; 0 on the CPU (nothing to compile) */
    uint64_t kernels_compiled; /* compiled now; the others were stored already */
    uint64_t device_programs;  /* kernels with device code (pipelines, binaries) */
    int64_t device_programs_reused; /* stored already; -1 = unknown (the driver keeps its own cache) */
    uint64_t device_code_bytes;
    uint64_t duration_ms;
    uint64_t kernels_ms;      /* the kernel stage */
    uint64_t device_stage_ms; /* the device stage */
    const char *device_id;    /* the first device */
} sharplight_precompile_result;

typedef int32_t sharplight_model_state;
enum {
    SHARPLIGHT_MODEL_UNLOADED = 0,
    SHARPLIGHT_MODEL_LOADING = 1,
    SHARPLIGHT_MODEL_LOADED = 2,
    SHARPLIGHT_MODEL_UNLOADING = 3,
    SHARPLIGHT_MODEL_FAILED = 4 /* the last load failed; `error` says why. A new load may be tried. */
};

/* The result of sharplight_model_get_info(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_model_info {
    uint32_t struct_size;
    sharplight_model_state state;
    uint64_t resident_bytes;  /* device memory it holds (loaded) */
    uint64_t estimated_bytes; /* its estimated footprint, from the last load */
    uint64_t idle_ms;         /* since it was loaded or last used (loaded), else 0 */
    const char *path;      /* the model file as an absolute path (Windows: with backslashes, also when it was given with '/') */
    const char *device_id; /* where it is or was last loaded; NULL before the first load */
    const char *error;     /* why the last load failed (SHARPLIGHT_MODEL_FAILED), else NULL */
    int32_t active_requests;
    uint32_t reserved;
} sharplight_model_info;

/*
 * The result of sharplight_model_get_load_statistics(): how the loaded model was loaded and compiled, summed over its devices. Later
 * compilations of the model (new sessions) add to it. One sharplight_free() releases it. Read only fields below struct_size.
 */
typedef struct sharplight_load_statistics {
    uint32_t struct_size;
    uint32_t device_count;          /* devices the model compiled on */
    /* Wall time in which each load phase had unfinished work; phases overlap, so they can add up to more than the load took. */
    uint64_t reading_ms;
    uint64_t building_ms;
    uint64_t placing_ms;
    uint64_t compiling_ms;          /* kernels */
    uint64_t device_compiling_ms;   /* device programs */
    uint64_t uploading_ms;
    uint64_t kernels;               /* kernels the model needed */
    uint64_t kernels_from_cache;    /* of those, taken from stored code (the package, the artifact store); the others were compiled */
    uint64_t pipelines;             /* device programs created */
    uint64_t pipelines_from_device_code; /* of those, from stored device code; the driver compiled the others */
    uint64_t rejected_device_code;  /* stored device code present but not usable (damaged, another driver or OS build) */
    uint64_t pipeline_ms;           /* creating device programs, summed over threads */
    uint64_t model_artifact_entries; /* entries taken from the code stored in the model's package */
} sharplight_load_statistics;

/*
 * Whether a model with these options fits the device it would load on, against the device's free memory now, the engine's reserve and
 * its loaded models. Reads only the description at the start of the file (the start of a download is enough); opens no device and
 * loads nothing.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_engine_plan_fit(sharplight_engine *engine, const sharplight_model_options *options,
                                                                            sharplight_fit **fit, char **error);

/*
 * Compiles a model for the device it would load on, with exactly these options, and stores both stages (kernels and device programs)
 * where a later load finds them: the engine's artifact store, or with SHARPLIGHT_PRECOMPILE_INTO_PACKAGE the model's .slm package. GGUF
 * models too. Uploads no weights and keeps nothing in memory afterwards (devices it opened and the compiler's sessions are released).
 * Blocks until done; SHARPLIGHT_ERROR_CANCELLED when cancelled.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_engine_precompile(sharplight_engine *engine, const sharplight_model_options *model,
                                                                              const sharplight_precompile_options *options,
                                                                              sharplight_precompile_result **result, char **error);

/* Creates a model of the engine from its options (copied). Loads nothing and reads no file yet. */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_create(sharplight_engine *engine, const sharplight_model_options *options,
                                                                         sharplight_model **model, char **error);

/*
 * Loads the model: reads the weights, compiles (from stored code where there is some) and uploads; slots and the KV pool are fixed now.
 * Blocks until it is loaded; nothing to do when it is. A second caller while a load runs waits for it (its own progress callback gets
 * nothing). Cancelling ends the load soon, also while kernels compile, and releases what it allocated: SHARPLIGHT_ERROR_CANCELLED,
 * the model is unloaded. A model stays loaded until sharplight_model_unload(): an idle policy is the host's.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_load(sharplight_model *model, const sharplight_load_options *options,
                                                                       char **error);

/*
 * Unloads the model and returns its device memory; a load in progress is cancelled. Running requests may take up to `drain_ms`
 * milliseconds, then they are cut off. When no model of the engine is loaded any more, its devices are closed too. No-op when not loaded.
 * A plain parameter, not an options struct: an unload has no progress and no cancellation, and the drain time is all it takes.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_unload(sharplight_model *model, uint32_t drain_ms, char **error);

/* The model's state and memory. */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_get_info(sharplight_model *model, sharplight_model_info **info, char **error);

/* How the loaded model was loaded and compiled: time per phase, kernels and device programs compiled or taken from stored code.
 * SHARPLIGHT_ERROR_INVALID_STATE when the model is not loaded. */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_get_load_statistics(sharplight_model *model, sharplight_load_statistics **statistics,
                                                                                      char **error);

/* Flags of sharplight_task_info. */
enum {
    SHARPLIGHT_TASK_INFO_DETECTS_LANGUAGE = 1u, /* speech recognition: detects the spoken language (sharplight_transcription_options.language may be NULL) */
    SHARPLIGHT_TASK_INFO_REQUIRES_LANGUAGE = 2u, /* speech recognition: a request must name one of `languages` */
    SHARPLIGHT_TASK_INFO_TRANSLATES = 4u, /* speech recognition: translates into English (SHARPLIGHT_TRANSCRIBE_TRANSLATE); without it that flag fails */
    SHARPLIGHT_TASK_INFO_SCORES_IMAGES = 8u      /* span scoring: prompts may have images (sharplight_span_scoring_options.images,
                                                    sharplight_decision_options.images; Clef-Flash with its vision tower) */
};

/*
 * What a loaded model offers for its task (#1494); one sharplight_free() releases it. Fields that do not apply to the task are 0 / NULL
 * with count 0. Read only fields below struct_size.
 */
typedef struct sharplight_task_info {
    uint32_t struct_size;
    uint32_t flags;                    /* SHARPLIGHT_TASK_INFO_* */
    const char *task;                  /* the task the model was created with (sharplight_model_options.task); "chat" for a chat model */
    const char *model_name;            /* the model's display name; "" when unknown (and for a chat model) */
    const char *architecture;          /* the canonical architecture id; "" for a chat model */
    int32_t dimensions;                /* embedding size (text / image / audio / multi-vector embedding); vocabulary size of a sparse embedder */
    int32_t sample_rate;               /* Hz of the audio the model takes or produces (speech, audio tasks) */
    int32_t channels;                  /* channels of that audio */
    int32_t max_sequence_length;       /* tokens per input (text tasks; the document length of a multi-vector embedder) */
    size_t voice_count;
    const char *const *voices;         /* speech synthesis (sharplight_speech_options.voice), voiced audio codecs */
    size_t language_count;
    const char *const *languages;      /* speech synthesis / recognition: the languages a request can name; language identification: the
                                          languages the model tells apart; none = any or not applicable */
    size_t label_count;
    const char *const *labels;         /* text / token / image classification and object detection labels, semantic segmentation
                                          class names, audio separation stems */
    size_t prompt_count;
    const char *const *prompt_names;   /* text embedding: names for sharplight_embedding_options.prompt ... */
    const char *const *prompts;        /* ... and the text each prepends */
    size_t guidance_scale_count;
    const float *guidance_scales;      /* speech synthesis: the guidance scales the model was distilled for, if any */
} sharplight_task_info;

/*
 * What the loaded model offers for its task: TTS voices and languages, classifier labels, embedding dimensions and prompt names, sample
 * rates, ... SHARPLIGHT_ERROR_INVALID_STATE when it is not loaded. A chat model gives task "chat" and nothing else.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_get_task_info(sharplight_model *model, sharplight_task_info **info,
                                                                                char **error);

/* Unloads (cutting requests off) and releases the model. NULL is allowed. Destroying the engine destroys its models. */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_destroy(sharplight_model *model, char **error);

/* Creates a cancellation, for any number of calls. */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_cancellation_create(sharplight_cancellation **cancellation, char **error);

/* Cancels: the calls it was passed to end soon with SHARPLIGHT_ERROR_CANCELLED, later ones at once. Any thread, also from a callback. */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_cancellation_cancel(sharplight_cancellation *cancellation, char **error);

/* Releases a cancellation; calls using it are not cancelled by that. NULL is allowed. */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_cancellation_destroy(sharplight_cancellation *cancellation, char **error);

/* ---- Images (docs/c-api.md, "Images") ------------------------------------------------------------------------------------ */

/* Pixel formats of sharplight_image: 8 bits per channel, interleaved. */
enum {
    SHARPLIGHT_PIXEL_RGB8 = 0,  /* 3 bytes per pixel: R, G, B (the default: a zeroed format is RGB) */
    SHARPLIGHT_PIXEL_RGBA8 = 1, /* 4 bytes per pixel: R, G, B, A (alpha is ignored on input) */
    SHARPLIGHT_PIXEL_BGRA8 = 2, /* 4 bytes per pixel: B, G, R, A (Windows / Core Graphics bitmaps; alpha is ignored on input) */
    SHARPLIGHT_PIXEL_GRAY8 = 3  /* 1 byte per pixel (masks, class maps; a gray input image becomes R = G = B) */
};

/*
 * An image, top row first. As an argument the pixels are copied during the call; in a result they live in the result's allocation.
 * Initialize with SHARPLIGHT_IMAGE_INIT or set struct_size.
 */
typedef struct sharplight_image {
    uint32_t struct_size;  /* sizeof(sharplight_image) */
    int32_t width;         /* pixels, > 0 */
    int32_t height;        /* pixels, > 0 */
    int32_t stride;        /* bytes from one row to the next, >= width * bytes per pixel; 0 = width * bytes per pixel */
    int32_t format;        /* SHARPLIGHT_PIXEL_* */
    uint32_t reserved;     /* 0 */
    const uint8_t *pixels; /* height rows of `stride` bytes (the last row needs only width * bytes per pixel) */
} sharplight_image;

#define SHARPLIGHT_IMAGE_INIT { (uint32_t)sizeof(sharplight_image), 0, 0, 0, SHARPLIGHT_PIXEL_RGB8, 0, NULL }

/* ---- Audio chunks (speech synthesis, spoken chat answers, speech conversations) --------------------------------------------- */

/* One piece of generated audio; valid during the callback only. */
typedef struct sharplight_audio_chunk {
    uint32_t struct_size;
    uint32_t channels;
    size_t frames;        /* frames of `channels` interleaved float samples (-1..1) */
    double start_ms;      /* from the start of the speech (a conversation: of the conversation) */
    const float *samples;
    uint32_t sample_rate;
    uint32_t reserved;
} sharplight_audio_chunk;

/*
 * Receives audio as it is generated, one call at a time, never after the call that produced it returned (a conversation: after
 * sharplight_speech_conversation_finish() returned). Speech synthesis and spoken chat answers call it on the thread that called
 * sharplight_model_synthesize_speech() / sharplight_model_chat() (the concatenation equals the synthesis result's audio); a speech conversation
 * calls it on an engine thread. It may call sharplight_cancellation_cancel() and the functions callbacks may call (see the top of this header).
 */
typedef void(SHARPLIGHT_CALL *sharplight_audio_callback)(void *user_data, const sharplight_audio_chunk *chunk);

/* ---- Chat requests (docs/c-api.md, "Chat requests") ------------------------------------------------------------------------ */

/* Kinds of sharplight_chat_part. */
typedef uint32_t sharplight_chat_part_type;
enum {
    SHARPLIGHT_PART_TEXT = 1,  /* `text` */
    SHARPLIGHT_PART_IMAGE = 2, /* `data` / `data_size`: an encoded picture (PNG, JPEG, WebP, ...); needs a vision model (its projector) */
    SHARPLIGHT_PART_AUDIO = 3, /* `data` / `data_size`: an encoded recording (WAV; `format` "wav"), or `samples` / `frames` / `channels` /
                                  `sample_rate`: decoded float samples (-1..1, interleaved); needs an audio model (Qwen2.5-Omni, MiniCPM-o, ...) */
    SHARPLIGHT_PART_VIDEO = 4  /* `data`: a sharplight_chat_video of decoded frames (`data_size` 0; video files are not decoded by this
                                  library), optionally with its audio track in `samples` / `frames` / `channels` / `sample_rate`; needs a
                                  model that takes video (Qwen2.5-VL, Qwen2.5-Omni, ...; the track is heard by models that take audio in video) */
};

/* Flags of sharplight_chat_video. */
enum {
    SHARPLIGHT_VIDEO_NO_AUDIO = 1u /* do not let the model hear the part's audio track */
};

/*
 * The decoded frames of a video part (#1500), sampled the way the model expects them (e.g. 2 frames per second for Qwen2.5-VL / Omni).
 * The frames are copied during the call. Initialize with SHARPLIGHT_CHAT_VIDEO_INIT or set struct_size.
 */
typedef struct sharplight_chat_video {
    uint32_t struct_size;            /* sizeof(sharplight_chat_video) */
    uint32_t flags;                  /* SHARPLIGHT_VIDEO_* */
    const sharplight_image *frames;  /* frame_count images of one size, in display order (any SHARPLIGHT_PIXEL_* format) */
    size_t frame_count;
    double frames_per_second;        /* the rate of `frames` (> 0): their timestamps for the model */
} sharplight_chat_video;

#define SHARPLIGHT_CHAT_VIDEO_INIT { (uint32_t)sizeof(sharplight_chat_video), 0, NULL, 0, 0.0 }

/* Detail levels for sharplight_chat_part.image_tokens (OpenAI's image_url.detail, #2115 / #2383); 0 is "auto", the model's default budget. */
#define SHARPLIGHT_IMAGE_DETAIL_LOW 0xFFFFFFFEu  /* a small budget for a quick look (256 tokens) */
#define SHARPLIGHT_IMAGE_DETAIL_HIGH 0xFFFFFFFFu /* the model's compiled bound (its own pixel budget, at most 1,024 tokens) */

/*
 * One part of a message's content (images and audio for vision and omni models, #1492). The layout is fixed (an array element); new kinds
 * come as new types using these fields. Fields a type does not use must be 0 / NULL.
 */
typedef struct sharplight_chat_part {
    sharplight_chat_part_type type; /* SHARPLIGHT_PART_* */
    uint32_t channels;              /* audio samples: interleaved channels */
    const char *text;               /* text part */
    const void *data;               /* image / audio: the encoded file's bytes */
    size_t data_size;
    const char *format;             /* of `data`: a MIME type ("image/png", "audio/wav") or an audio format ("wav"); NULL = detected */
    const float *samples;           /* audio: decoded samples instead of `data`; video: its audio track (NULL = none) */
    size_t frames;                  /* frames of `channels` samples */
    uint32_t sample_rate;           /* of `samples`, in Hz */
    uint32_t image_tokens;          /* image: the most tokens it becomes (#2383; larger images are scaled down, capped by the model's compiled
                                       bound), 0 = the model's default for images without a detail level, or a SHARPLIGHT_IMAGE_DETAIL_*
                                       level; other parts: 0. Towers with a fixed image size or tile grid ignore it */
} sharplight_chat_part;

/*
 * A tool call: one an earlier assistant message made (sharplight_chat_message.tool_calls, a plain array: fixed layout), or one of the
 * result's tool_calls (read them through sharplight_chat_tool_call_at()).
 */
typedef struct sharplight_tool_call {
    const char *id;        /* the call's id, which the "tool" message with its result refers to (tool_call_id) */
    const char *name;      /* the function */
    const char *arguments; /* its arguments, a JSON object */
} sharplight_tool_call;

/*
 * One message of a conversation. A host built against a header before #1492 passes only `role` and `content` (its request has no
 * message_size); every later host sets sharplight_chat_request.message_size to sizeof(sharplight_chat_message) (SHARPLIGHT_CHAT_REQUEST_INIT
 * does), so fields can be added here at the end. Fields after `content` may be 0 / NULL: `{.role = "user", .content = "Hi"}` is a whole
 * text message (designated initializers keep -Wmissing-field-initializers quiet as the struct grows).
 */
typedef struct sharplight_chat_message {
    const char *role;    /* "system", "user", "assistant", "tool" */
    const char *content; /* the text; NULL when `parts` holds the content, or for an assistant message with only tool_calls */
    const sharplight_chat_part *parts; /* content parts instead of `content` (text, images, audio), in order; NULL = none */
    size_t part_count;
    const sharplight_tool_call *tool_calls; /* role "assistant": the calls it made (replayed history); NULL = none */
    size_t tool_call_count;
    const char *tool_call_id; /* role "tool": the id of the call whose result `content` is */
    const char *name;         /* optional author / function name */
    const char *reasoning;    /* role "assistant": its earlier reasoning, for templates that replay it; NULL = none */
} sharplight_chat_message;

/* A function the model may call (sharplight_chat_request.tools). Fixed layout. */
typedef struct sharplight_tool {
    const char *name;        /* the function's name */
    const char *description; /* what it does, shown to the model; NULL = none */
    const char *parameters;  /* JSON schema object of its arguments; NULL = none */
    uint32_t flags;          /* SHARPLIGHT_TOOL_STRICT */
    uint32_t reserved;       /* 0 */
} sharplight_tool;

/* Flags of sharplight_tool. */
enum {
    SHARPLIGHT_TOOL_STRICT = 1u /* enforce the call syntax and `parameters` with constrained decoding even when the model may answer instead */
};

/* sharplight_chat_request.tool_choice. */
typedef uint32_t sharplight_tool_choice;
enum {
    SHARPLIGHT_TOOL_CHOICE_AUTO = 0,     /* the model decides whether to call a tool (default) */
    SHARPLIGHT_TOOL_CHOICE_NONE = 1,     /* tools are not offered */
    SHARPLIGHT_TOOL_CHOICE_REQUIRED = 2, /* the model must call one of the tools */
    SHARPLIGHT_TOOL_CHOICE_FUNCTION = 3  /* the model must call tool_choice_function */
};

/* A bias added to one token's logit before sampling (sharplight_chat_request.logit_bias, OpenAI's): -100 practically bans the token, +100
   practically forces it. Ids outside the vocabulary are ignored. */
typedef struct sharplight_logit_bias {
    int32_t token; /* the token id of the model's vocabulary */
    float bias;
} sharplight_logit_bias;

/* Flags of sharplight_chat_request. */
enum {
    SHARPLIGHT_CHAT_SEED = 1u,           /* `seed` is set: sampling is reproducible */
    SHARPLIGHT_CHAT_JSON_OBJECT = 2u,    /* without json_schema: the answer is any JSON object */
    SHARPLIGHT_CHAT_NO_SCHEMA_HINT = 4u, /* do not append the JSON instruction to the system prompt (the grammar enforces the format anyway) */
    SHARPLIGHT_CHAT_THINKING = 8u        /* let a reasoning model think; its reasoning goes to the result's `reasoning`, never into `text` */
};

/*
 * Receives a piece of the answer's text as it is generated (the concatenation equals the result's `text`). Called on the thread that
 * called sharplight_model_chat(), one call at a time, never after it returned; the string is valid during the call only. It may call
 * sharplight_cancellation_cancel() and the functions callbacks may call (see the top of this header).
 */
typedef void(SHARPLIGHT_CALL *sharplight_text_callback)(void *user_data, const char *text);

/*
 * A chat request. Initialize with SHARPLIGHT_CHAT_REQUEST_INIT, which holds the defaults below; a zeroed struct (with struct_size set)
 * samples greedily. The messages are rendered with the model's chat template.
 */
typedef struct sharplight_chat_request {
    uint32_t struct_size; /* sizeof(sharplight_chat_request) */
    uint32_t flags;       /* SHARPLIGHT_CHAT_* */
    const sharplight_chat_message *messages;
    size_t message_count;
    /* A JSON schema the answer must match, enforced by constrained decoding; NULL = free text (or SHARPLIGHT_CHAT_JSON_OBJECT). */
    const char *json_schema;
    uint64_t seed;            /* with SHARPLIGHT_CHAT_SEED */
    sharplight_cancellation *cancellation; /* NULL = not cancellable */
    sharplight_text_callback on_text;      /* NULL = no streaming */
    void *user_data;                       /* passed to on_text and on_audio */
    int32_t max_tokens;       /* generated tokens at most; 0 = 1024; never more than fit into the context */
    float temperature;        /* 0 = greedy; default 1.0 (the model's distribution) */
    float top_p;              /* nucleus; 0 or 1 = off (default) */
    int32_t top_k;            /* 0 = off (default) */
    float min_p;              /* 0 = off (default) */
    float repetition_penalty; /* 0 or 1 = off (default) */
    uint32_t timeout_ms;      /* queue wait plus generation; 0 = no limit. The answer so far comes back with SHARPLIGHT_FINISH_TIMEOUT. */
    /* sizeof(sharplight_chat_message), the stride of `messages` (#1492). Must be set when struct_size covers it (SHARPLIGHT_CHAT_REQUEST_INIT
       does); only hosts built before #1492, whose struct_size ends before it, pass 0 and two-pointer messages. */
    uint32_t message_size;
    /* Functions the model may call (#1492); its calls come back in the result's tool_calls with SHARPLIGHT_FINISH_TOOL_CALLS. NULL = none. */
    const sharplight_tool *tools;
    size_t tool_count;
    sharplight_tool_choice tool_choice;  /* SHARPLIGHT_TOOL_CHOICE_*; default auto */
    uint32_t stop_count;                 /* strings in `stop` */
    const char *tool_choice_function;    /* with SHARPLIGHT_TOOL_CHOICE_FUNCTION: the tool's name */
    const char *const *stop;             /* generation ends where one of these appears; the string is not part of the text. NULL = none */
    float presence_penalty;              /* subtracted from the logits of tokens generated before (OpenAI's); 0 = off (default) */
    float frequency_penalty;             /* subtracted per earlier occurrence (OpenAI's); 0 = off (default) */
    const sharplight_logit_bias *logit_bias; /* NULL = none */
    size_t logit_bias_count;
    /* A spoken answer in the model's own voice (#1500; MiniCPM-o, Qwen2.5-Omni with their speech models beside them; others fail with
       SHARPLIGHT_ERROR_MODEL_UNSUPPORTED): its audio comes here, on the calling thread between the on_text calls, and the call returns once
       it is complete. Mono at the voice's rate (24 kHz). NULL = text only. Gets user_data. */
    sharplight_audio_callback on_audio;
    const char *voice; /* with on_audio: one of the model's voices (MiniCPM-o: "default" or a saved voice; Qwen2.5-Omni: "Chelsie", "Ethan"); NULL = its default */
} sharplight_chat_request;

#define SHARPLIGHT_CHAT_REQUEST_INIT                                                                                                     \
    { (uint32_t)sizeof(sharplight_chat_request), 0, NULL, 0, NULL, 0, NULL, NULL, NULL, 0, 1.0f, 1.0f, 0, 0.0f, 1.0f, 0,                \
      (uint32_t)sizeof(sharplight_chat_message), NULL, 0, 0, 0, NULL, NULL, 0.0f, 0.0f, NULL, 0, NULL, NULL }

typedef int32_t sharplight_finish_reason;
enum {
    SHARPLIGHT_FINISH_STOP = 0,   /* the model ended its answer */
    SHARPLIGHT_FINISH_LENGTH = 1, /* max_tokens or the context was reached */
    SHARPLIGHT_FINISH_TIMEOUT = 2,   /* timeout_ms ran out */
    SHARPLIGHT_FINISH_TOOL_CALLS = 3 /* the model called tools (the result's tool_calls); only for requests with tools */
};

/* The result of sharplight_model_chat() and sharplight_model_warm_up(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_chat_result {
    uint32_t struct_size;
    sharplight_finish_reason finish_reason;
    double queue_ms;   /* waiting for a free slot */
    double prefill_ms; /* from getting a slot to the first generated token (prompt processing) */
    double decode_ms;  /* from the first generated token to the end */
    double total_ms;
    const char *text;      /* the answer (warm-up: ""); with json_schema a JSON value matching it */
    const char *reasoning; /* the reasoning (SHARPLIGHT_CHAT_THINKING), else NULL */
    uint32_t prompt_tokens;    /* the rendered prompt (warm-up: the prefilled prefix) */
    uint32_t cached_tokens;    /* of the prompt, reused from the session's context instead of being computed */
    uint32_t generated_tokens;
    uint32_t tool_call_size; /* stride of `tool_calls` (#1492; 0 from libraries before it): use sharplight_chat_tool_call_at() */
    /* The tool calls of the answer (#1492; SHARPLIGHT_FINISH_TOOL_CALLS), in order; NULL when it made none. `text` holds what the model
       wrote besides them (often ""). */
    const sharplight_tool_call *tool_calls;
    size_t tool_call_count;
} sharplight_chat_result;

/* The result's tool call `index` (< tool_call_count; check struct_size covers tool_call_count with older libraries). */
static inline const sharplight_tool_call *sharplight_chat_tool_call_at(const sharplight_chat_result *result, size_t index) {
    return (const sharplight_tool_call *)((const char *)result->tool_calls + index * result->tool_call_size);
}

/*
 * Answers a chat request on a loaded model (SHARPLIGHT_ERROR_INVALID_STATE when it is not loaded: this call does not load it). Blocks
 * until the answer is complete. Any number of threads may call it at once: the model runs them on its `slots` sessions (one by default,
 * so one request at a time), queues the rest in order, and reuses the KV of the prompt start an idle session still holds from its
 * previous request (docs/c-api.md, "Chat requests"). Cancelling ends the request at once and frees its slot
 * (SHARPLIGHT_ERROR_CANCELLED, no result). A generation that fails (device error, invalid numbers) is an error, never an empty answer.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_chat(sharplight_model *model, const sharplight_chat_request *request,
                                                                       sharplight_chat_result **result, char **error);

/*
 * Prefills the prompt prefix that requests starting with these messages share (e.g. the system message, with the schema's instruction)
 * into an idle session's context, without an answer. Later sharplight_model_chat() calls whose messages start with the same ones, with the
 * same json_schema and flags, reuse it (their cached_tokens) while that session still holds it. The messages are those before the first
 * user message (or ending with an assistant message); sampling fields, max_tokens, on_text, on_audio and voice are ignored. The schema's
 * grammar is compiled too.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_warm_up(sharplight_model *model, const sharplight_chat_request *prefix,
                                                                          sharplight_chat_result **result, char **error);

/* ---- Transcription (docs/c-api.md, "Transcription") ------------------------------------------------------------------------ */

/* Flags of sharplight_transcription_options and sharplight_live_transcription_options. */
enum {
    SHARPLIGHT_TRANSCRIBE_TRANSLATE = 1u /* translate into English (models that can, e.g. Whisper) */
};

/* Options of sharplight_model_transcribe(). Initialize with SHARPLIGHT_TRANSCRIPTION_OPTIONS_INIT; 0 / NULL = the default. */
typedef struct sharplight_transcription_options {
    uint32_t struct_size; /* sizeof(sharplight_transcription_options) */
    uint32_t flags;       /* SHARPLIGHT_TRANSCRIBE_* */
    const char *language; /* ISO 639-1, e.g. "en"; NULL = detected */
    const char *prompt;   /* words or spelling to prefer (models with prompts, e.g. Whisper); NULL = none */
    sharplight_cancellation *cancellation; /* NULL = not cancellable */
} sharplight_transcription_options;

#define SHARPLIGHT_TRANSCRIPTION_OPTIONS_INIT { (uint32_t)sizeof(sharplight_transcription_options), 0, NULL, NULL, NULL }

/* One segment of a transcription, in time order. Read only fields below struct_size. */
typedef struct sharplight_transcription_segment {
    uint32_t struct_size;
    uint32_t reserved;
    double start_ms;      /* from the start of the recording */
    double end_ms;
    const char *text;     /* keeps the leading space that separates it from the previous segment */
    const char *language; /* ISO 639-1, given or detected; NULL when unknown */
    const char *speaker;  /* a label such as "0" for models that tell speakers apart; else NULL */
} sharplight_transcription_segment;

/* The result of sharplight_model_transcribe(); one sharplight_free() releases it with its segments. Read only fields below struct_size. */
typedef struct sharplight_transcription_result {
    uint32_t struct_size;
    uint32_t segment_size; /* stride of `segments`: use sharplight_transcription_segment_at(), never plain indexing */
    size_t segment_count;
    double duration_ms; /* length of the recording */
    double wait_ms;     /* waiting for other transcriptions of the model */
    double total_ms;    /* the whole call */
    const char *text;     /* the segment texts concatenated */
    const char *language; /* ISO 639-1, given or detected first; NULL when unknown */
    const sharplight_transcription_segment *segments; /* NULL when there are none */
} sharplight_transcription_result;

static inline const sharplight_transcription_segment *sharplight_transcription_segment_at(const sharplight_transcription_result *result,
                                                                                         size_t index) {
    return (const sharplight_transcription_segment *)((const char *)result->segments + index * result->segment_size);
}

/*
 * Transcribes a whole recording: `frames` frames of `channels` interleaved float samples (-1..1) at `sample_rate` Hz (copied; converted to
 * the model's rate) on a loaded speech recognition model (created with task "speech-recognition"; SHARPLIGHT_ERROR_INVALID_STATE when it
 * is not loaded, SHARPLIGHT_ERROR_MODEL_UNSUPPORTED for another kind of model). Blocks until the text is complete; recordings longer than
 * the model's window are cut into windows. `options` may be NULL. A model runs one transcription at a time: calls from several threads
 * run one after the other (the result's wait_ms), and while a live transcription runs on the model the call fails with
 * SHARPLIGHT_ERROR_INVALID_STATE. Cancelling ends it soon (SHARPLIGHT_ERROR_CANCELLED, no result).
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_transcribe(sharplight_model *model, const float *samples, size_t frames,
                                                                             uint32_t sample_rate, uint32_t channels,
                                                                             const sharplight_transcription_options *options,
                                                                             sharplight_transcription_result **result, char **error);

/* ---- Live transcription (docs/c-api.md, "Live transcription") ------------------------------------------------------------- */

/* A live transcription: audio pushed as it arrives, text coming back while it runs. Opaque. Owned by the host: released by
   sharplight_live_transcription_finish(). */
typedef struct sharplight_live_transcription sharplight_live_transcription;

typedef int32_t sharplight_transcript_kind;
enum {
    SHARPLIGHT_TRANSCRIPT_PARTIAL = 0, /* the whole unconfirmed text after the last final text; replaces the previous partial text */
    SHARPLIGHT_TRANSCRIPT_FINAL = 1    /* newly confirmed text; it never changes, the next final text follows it */
};

/*
 * One update; valid during the callback only. The transcript so far is the concatenation of every final text followed by the latest
 * partial text. Texts keep the leading space that separates them from what precedes them (the first final text starts without it).
 */
typedef struct sharplight_transcript_update {
    uint32_t struct_size;
    sharplight_transcript_kind kind;
    double start_ms;    /* start of the text, from the first pushed sample */
    double end_ms;      /* end of the text */
    double received_ms; /* the audio received when the update was made (its latency is received_ms - end_ms) */
    const char *text;   /* may be "" (a partial text when nothing is unconfirmed) */
    const char *language; /* ISO 639-1, given or detected; NULL when unknown */
} sharplight_transcript_update;

/*
 * Receives the updates of a live transcription. Called on an engine thread, one call at a time and in order, from the start until
 * sharplight_live_transcription_finish() returns, never after. Return quickly: the transcription waits for it. It may call
 * sharplight_cancellation_cancel() and the functions callbacks may call (see the top of this header), not sharplight_live_transcription_push().
 */
typedef void(SHARPLIGHT_CALL *sharplight_transcript_callback)(void *user_data, const sharplight_transcript_update *update);

/* Flags of sharplight_live_transcription_options (besides SHARPLIGHT_TRANSCRIBE_TRANSLATE). */
enum {
    SHARPLIGHT_LIVE_NO_PARTIALS = 2u /* only final updates */
};

/* Options of sharplight_live_transcription_start(). Initialize with SHARPLIGHT_LIVE_TRANSCRIPTION_OPTIONS_INIT; 0 / NULL = the default. */
typedef struct sharplight_live_transcription_options {
    uint32_t struct_size; /* sizeof(sharplight_live_transcription_options) */
    uint32_t flags;       /* SHARPLIGHT_TRANSCRIBE_TRANSLATE, SHARPLIGHT_LIVE_* */
    const char *language; /* ISO 639-1, e.g. "en"; NULL = detected */
    const char *prompt;   /* words or spelling to prefer (models with prompts, e.g. Whisper); NULL = none */
    sharplight_cancellation *cancellation; /* NULL = not cancellable */
    sharplight_transcript_callback on_update; /* required */
    void *user_data;                          /* passed to on_update */
    /* How much new audio triggers the next update, 100..30000; 0 = 1000. Models without a streaming form decode the unconfirmed audio
       again for each update, so shorter intervals cost more compute. */
    uint32_t update_interval_ms;
    /* The longest unconfirmed audio decoded at once, 1000..600000; 0 = 24000 (below Whisper's 30 s window). Beyond it, everything but
       the last segment is confirmed as it stands. */
    uint32_t max_pending_audio_ms;
    int32_t agreement_passes; /* consecutive decodes that must agree on a word to confirm it, 1..10; 0 = 2 */
    uint32_t reserved;        /* 0 */
} sharplight_live_transcription_options;

#define SHARPLIGHT_LIVE_TRANSCRIPTION_OPTIONS_INIT \
    { (uint32_t)sizeof(sharplight_live_transcription_options), 0, NULL, NULL, NULL, NULL, NULL, 0, 0, 0, 0 }

/*
 * Starts a live transcription on a loaded speech recognition model (created with task "speech-recognition"; SHARPLIGHT_ERROR_INVALID_STATE
 * when it is not loaded, SHARPLIGHT_ERROR_MODEL_UNSUPPORTED for another kind of model). A model runs one transcription at a time:
 * another start fails with SHARPLIGHT_ERROR_INVALID_STATE until the first is finished, as does a start while sharplight_model_transcribe()
 * runs on the model. Holds the model (an unload gives it its drain time, then stops it). Every successful start needs a sharplight_live_transcription_finish().
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_live_transcription_start(sharplight_model *model,
                                                                                    const sharplight_live_transcription_options *options,
                                                                                    sharplight_live_transcription **live, char **error);

/*
 * Pushes audio: `frames` frames of `channels` interleaved float samples (-1..1) at `sample_rate` Hz (copied; any rate and channel count,
 * also changing between pushes; converted to the model's). Returns at once: the audio is transcribed on the engine's threads. Push from one
 * thread, or keep the order yourself. Once the transcription has failed or was cancelled, returns its error.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_live_transcription_push(sharplight_live_transcription *live, const float *samples,
                                                                                   size_t frames, uint32_t sample_rate, uint32_t channels,
                                                                                   char **error);

/*
 * Ends the input, waits until the rest is transcribed (its last updates are final ones) and releases the live transcription, also when
 * it fails: the handle is stale afterwards. Returns the transcription's error: SHARPLIGHT_ERROR_CANCELLED when it was cancelled,
 * SHARPLIGHT_ERROR_INVALID_STATE when the model was unloaded meanwhile. NULL is allowed. Destroying the engine stops and releases its
 * live transcriptions (their handles become stale).
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_live_transcription_finish(sharplight_live_transcription *live, char **error);

/* ---- Speech conversations (docs/c-api.md, "Speech conversations") -------------------------------------------------------- */

/* A spoken conversation (#1500): the user's audio pushed as it arrives, the model's spoken reply and its text coming back. Opaque. Owned
   by the host: released by sharplight_speech_conversation_finish(). */
typedef struct sharplight_speech_conversation sharplight_speech_conversation;

/*
 * Receives a piece of the text the model speaks (with its leading space when it starts a word), `time_ms` from the start of the
 * conversation. Called on an engine thread like the conversation's on_audio, one call at a time and in order (a chunk's text pieces before
 * its audio), never after sharplight_speech_conversation_finish() returned. Return quickly. It may call sharplight_cancellation_cancel() and
 * the functions callbacks may call (see the top of this header), not sharplight_speech_conversation_push().
 */
typedef void(SHARPLIGHT_CALL *sharplight_conversation_text_callback)(void *user_data, const char *text, double time_ms);

/* Flags of sharplight_speech_conversation_options. */
enum {
    SHARPLIGHT_CONVERSATION_SEED = 1u,            /* `seed` is set: sampling is reproducible */
    SHARPLIGHT_CONVERSATION_SAMPLING = 2u,        /* the audio_* / text_* sampling fields are set; else the model's own settings */
    SHARPLIGHT_CONVERSATION_NO_LISTEN_AFTER = 4u  /* stop when the input ends (listen_after_ms must be 0) */
};

/* Options of sharplight_speech_conversation_start(). Initialize with SHARPLIGHT_SPEECH_CONVERSATION_OPTIONS_INIT; 0 / NULL = the default. */
typedef struct sharplight_speech_conversation_options {
    uint32_t struct_size; /* sizeof(sharplight_speech_conversation_options) */
    uint32_t flags;       /* SHARPLIGHT_CONVERSATION_* */
    const char *voice;    /* one of the model's voices (Qwen2.5-Omni: "Chelsie", "Ethan"); NULL = its default; one-voice models ignore it */
    sharplight_cancellation *cancellation;         /* NULL = not cancellable */
    sharplight_conversation_text_callback on_text; /* the model's text; NULL = none */
    sharplight_audio_callback on_audio;            /* the model's audio (start_ms from the start of the conversation); NULL = none */
    void *user_data;                               /* passed to on_text and on_audio (one of them is required) */
    uint64_t seed;                                 /* with SHARPLIGHT_CONVERSATION_SEED */
    /* How long a full-duplex model (Moshi) keeps listening to silence after the input ended, for its reply, up to 600000; 0 = 5000.
       Turn-based models (chat models) answer after the input anyway. */
    uint32_t listen_after_ms;
    uint32_t chunk_frames; /* full-duplex models: codec frames per audio chunk (Moshi: 80 ms each), 1..1000; 0 = 4 */
    /* With SHARPLIGHT_CONVERSATION_SAMPLING: selection of the audio codes and of the text tokens (temperature 0 = greedy; top_k 0 and
       top_p 0 / 1 = off). Without it the model's own settings apply (Moshi: audio 0.8 / top-k 250, text 0.7 / top-k 25; chat models
       answer greedily). */
    float audio_temperature;
    int32_t audio_top_k;
    float audio_top_p;
    float text_temperature;
    int32_t text_top_k;
    float text_top_p;
} sharplight_speech_conversation_options;

#define SHARPLIGHT_SPEECH_CONVERSATION_OPTIONS_INIT \
    { (uint32_t)sizeof(sharplight_speech_conversation_options), 0, NULL, NULL, NULL, NULL, NULL, 0, 0, 0, 0.0f, 0, 0.0f, 0.0f, 0, 0.0f }

/*
 * Starts a spoken conversation on a loaded model: a speech-to-speech model (created with task "speech-to-speech": Moshi, full-duplex — it
 * listens and speaks at once, every 80 ms of input yields 80 ms of reply, silence included) or a chat model that hears recordings and speaks
 * in its own voice (Qwen2.5-Omni, MiniCPM-o with their speech models; turn-based — the pushed audio is one user turn, the reply follows once
 * the input is finished). SHARPLIGHT_ERROR_INVALID_STATE when the model is not loaded or holds a conversation already,
 * SHARPLIGHT_ERROR_MODEL_UNSUPPORTED for another kind of model. Holds the model (an unload gives it its drain time, then stops it). Every
 * successful start needs a sharplight_speech_conversation_finish().
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_speech_conversation_start(sharplight_model *model,
                                                                                     const sharplight_speech_conversation_options *options,
                                                                                     sharplight_speech_conversation **conversation, char **error);

/*
 * Pushes the user's audio: `frames` frames of `channels` interleaved float samples (-1..1) at `sample_rate` Hz (copied; any rate and channel
 * count, converted to the model's). Returns at once. Push from one thread, or keep the order yourself. Once the conversation has failed or
 * was cancelled, returns its error.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_speech_conversation_push(sharplight_speech_conversation *conversation,
                                                                                    const float *samples, size_t frames,
                                                                                    uint32_t sample_rate, uint32_t channels, char **error);

/*
 * Ends the input, waits until the model's reply is delivered (a full-duplex model also listens for listen_after_ms) and releases the
 * conversation, also when it fails: the handle is stale afterwards. To stop at once, cancel the options' cancellation first (the result
 * is then SHARPLIGHT_ERROR_CANCELLED); SHARPLIGHT_ERROR_INVALID_STATE when the model was unloaded meanwhile. NULL is allowed. Destroying
 * the engine stops and releases its conversations.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_speech_conversation_finish(sharplight_speech_conversation *conversation, char **error);

/* ---- Generation progress (docs/c-api.md, "Generation progress") ----------------------------------------------------------- */

/* What a generation is doing (sharplight_generation_progress.phase). */
typedef int32_t sharplight_generation_phase;
enum {
    SHARPLIGHT_GENERATION_DENOISING = 0,    /* diffusion steps: step of total_steps */
    SHARPLIGHT_GENERATION_CONDITIONING = 1, /* encoding the prompt and the input images */
    SHARPLIGHT_GENERATION_DECODING = 2,     /* decoding latents to pixels (video: step of total_steps frames or tiles) */
    SHARPLIGHT_GENERATION_ENCODING = 3,     /* video enhancement: encoding the input frames */
    SHARPLIGHT_GENERATION_RESTORING = 4,    /* video enhancement: restoring the frames' latents */
    SHARPLIGHT_GENERATION_WORKING = 5       /* 3D generation: no steps, only `fraction` */
};

/* One progress report of an image, video or 3D generation; valid during the callback only. Read only fields below struct_size. */
typedef struct sharplight_generation_progress {
    uint32_t struct_size;
    sharplight_generation_phase phase;
    int32_t step;          /* steps of the phase done */
    int32_t total_steps;   /* steps of the phase; 0 = unknown */
    double fraction;       /* 0..1, the phase's progress (step / total_steps, or the model's own estimate) */
    size_t preview_count;  /* images of `previews` (a video preview has several frames); 0 = no preview with this report */
    uint32_t preview_size; /* stride of `previews`: use sharplight_generation_preview_at(), never plain indexing */
    uint32_t reserved;
    const sharplight_image *previews; /* RGB8 previews (options.preview_interval); NULL when there are none */
} sharplight_generation_progress;

static inline const sharplight_image *sharplight_generation_preview_at(const sharplight_generation_progress *progress, size_t index) {
    return (const sharplight_image *)((const char *)progress->previews + index * progress->preview_size);
}

/*
 * Receives the progress of a generation. Called on the thread that called the generation function, one call at a time, never after it
 * returned. It may call sharplight_cancellation_cancel() and the functions callbacks may call (see the top of this header).
 */
typedef void(SHARPLIGHT_CALL *sharplight_generation_callback)(void *user_data, const sharplight_generation_progress *progress);

/* ---- Image generation (docs/c-api.md, "Image generation") ------------------------------------------------------------------ */

/* Flags of sharplight_image_generation_options. */
enum {
    SHARPLIGHT_GENERATE_SEED = 1u,            /* `seed` is set: the run is reproducible (also of video generation / enhancement and 3D) */
    SHARPLIGHT_GENERATE_TINY_AUTOENCODER = 2u /* decode with the model's tiny autoencoder: faster, visibly lower fidelity (info flags) */
};

/* How a control image goes into the VAE encoder (sharplight_image_control.encoding; ControlImageEncoding). */
enum {
    SHARPLIGHT_CONTROL_ENCODING_SIGNED = 0,         /* 2x - 1 (diffusers' ControlNet pipelines) */
    SHARPLIGHT_CONTROL_ENCODING_HALF_BYTE_RANGE = 1 /* x * 255 * 0.5 + 0.5: stabilityai/stable-diffusion-3.5-large-controlnet-canny (#1744) */
};

/* One control condition (ControlNet) of an image generation. Read only fields below struct_size; 0 = the default. */
typedef struct sharplight_image_control {
    uint32_t struct_size;  /* sizeof(sharplight_image_control) */
    int32_t mode;          /* union ControlNets: the control mode + 1 (one of capabilities.control_modes + 1); 0 = none */
    float scale;           /* conditioning scale; 0 = 1 */
    float start;           /* the fraction of the steps where the control starts, 0..1 */
    float end;             /* ... and where it ends; 0 = 1 */
    uint32_t encoding;     /* SHARPLIGHT_CONTROL_ENCODING_*, ControlNets that take VAE latents; 0 = signed */
    const sharplight_image *image; /* the condition image; NULL = the request's `image` (inpainting ControlNets) */
} sharplight_image_control;

#define SHARPLIGHT_IMAGE_CONTROL_INIT { (uint32_t)sizeof(sharplight_image_control), 0, 0.0f, 0.0f, 0.0f, 0, NULL }

/* Options of sharplight_model_generate_image(). Initialize with SHARPLIGHT_IMAGE_GENERATION_OPTIONS_INIT; 0 / NULL = the model's default. */
typedef struct sharplight_image_generation_options {
    uint32_t struct_size;          /* sizeof(sharplight_image_generation_options) */
    uint32_t flags;                /* SHARPLIGHT_GENERATE_* */
    const char *negative_prompt;   /* what not to generate (models with classifier-free guidance); NULL = none */
    const char *sampler;           /* a sampler name, e.g. "euler", "dpm++"; NULL = the model's default */
    /* An input image: image-to-image (with `strength`), inpainting (with `mask`) or the image to edit (instruction editing models). */
    const sharplight_image *image;
    /* Inpainting: white (255) = regenerate, black = keep; the size of `image`. GRAY8 or any colour format (its first channel). */
    const sharplight_image *mask;
    const sharplight_image *reference_images; /* reference images of editing models (capabilities.max_reference_images) */
    size_t reference_image_count;
    const sharplight_image_control *controls; /* control conditions (capabilities: SHARPLIGHT_IMAGE_GENERATION_CONTROL) */
    size_t control_count;
    sharplight_cancellation *cancellation;    /* NULL = not cancellable */
    sharplight_generation_callback on_progress; /* NULL = no progress */
    void *user_data;                          /* passed to on_progress */
    uint64_t seed;                 /* with SHARPLIGHT_GENERATE_SEED */
    int32_t width;                 /* pixels; 0 = the model's default (or the input image's size) */
    int32_t height;
    int32_t steps;                 /* denoising steps */
    int32_t count;                 /* images to generate; 0 = 1 */
    int32_t preview_interval;      /* with on_progress: a low-resolution preview every n steps; 0 = none */
    float guidance_scale;          /* classifier-free guidance (or the distilled guidance of FLUX dev); 0 = the default, 1 = off */
    float image_guidance_scale;    /* instruction editing models (capabilities.flags): how closely to keep the input image */
    float strength;                /* image-to-image: how much to change the input image, 0..1; 0 = 0.75 */
    float aesthetic_score;         /* SDXL refiner micro-conditioning (capabilities.flags) */
    float negative_aesthetic_score;
    float refiner_start;           /* models with a refiner: the fraction of the steps where it takes over, 0..1; 0 = 0.8 */
    uint32_t reserved;             /* 0 */
    const sharplight_output_allocator *output; /* NULL = the large arrays stay in the result (docs/c-api.md, "Output buffers") */
} sharplight_image_generation_options;

#define SHARPLIGHT_IMAGE_GENERATION_OPTIONS_INIT                                                                                         \
    { (uint32_t)sizeof(sharplight_image_generation_options), 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, 0, NULL, NULL, NULL, 0, 0, 0, 0, 0, \
      0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0, NULL }

/* The result of sharplight_model_generate_image(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_image_generation_result {
    uint32_t struct_size;
    uint32_t image_size;   /* stride of `images`: use sharplight_generated_image_at(), never plain indexing */
    size_t image_count;
    uint64_t seed;         /* the seed of the first image (image i used seed + i): pass it back to reproduce the run */
    double total_ms;       /* the whole call */
    const sharplight_image *images; /* RGB8, tightly packed (stride = width * 3) */
} sharplight_image_generation_result;

static inline const sharplight_image *sharplight_generated_image_at(const sharplight_image_generation_result *result, size_t index) {
    return (const sharplight_image *)((const char *)result->images + index * result->image_size);
}

/* Capability flags of sharplight_image_generation_info. */
enum {
    SHARPLIGHT_IMAGE_GENERATION_GUIDANCE = 1u,            /* classifier-free guidance (negative_prompt and guidance_scale have an effect) */
    SHARPLIGHT_IMAGE_GENERATION_IMAGE_GUIDANCE = 2u,      /* image_guidance_scale (instruction editing) */
    SHARPLIGHT_IMAGE_GENERATION_AESTHETIC_SCORE = 4u,     /* aesthetic_score / negative_aesthetic_score */
    SHARPLIGHT_IMAGE_GENERATION_TINY_AUTOENCODER = 8u,    /* SHARPLIGHT_GENERATE_TINY_AUTOENCODER */
    SHARPLIGHT_IMAGE_GENERATION_CONTROL = 16u,            /* controls */
    SHARPLIGHT_IMAGE_GENERATION_INPAINTING_CONTROL = 32u, /* an inpainting ControlNet: controls take the request's image and mask */
    SHARPLIGHT_IMAGE_GENERATION_CONTROL_ENCODING = 64u    /* a latent ControlNet: sharplight_image_control.encoding applies */
};

/* What an image generation model does by default and supports; one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_image_generation_info {
    uint32_t struct_size;
    uint32_t flags;               /* SHARPLIGHT_IMAGE_GENERATION_* */
    int32_t width;                /* default size */
    int32_t height;
    int32_t steps;                /* default steps */
    float guidance_scale;         /* default guidance scale */
    float image_guidance_scale;   /* default (with SHARPLIGHT_IMAGE_GENERATION_IMAGE_GUIDANCE) */
    float aesthetic_score;        /* default (with SHARPLIGHT_IMAGE_GENERATION_AESTHETIC_SCORE) */
    int32_t max_reference_images; /* 0 = no reference images */
    int32_t control_nets;         /* ControlNets the model was loaded with */
    const char *sampler;          /* the default sampler */
    size_t control_mode_count;
    const int32_t *control_modes; /* the modes of a union ControlNet (pass mode + 1 in sharplight_image_control.mode) */
    int32_t size_multiple;        /* width and height must be multiples of it; 0 = not known (#2302; older libraries: below struct_size) */
    uint32_t reserved;
} sharplight_image_generation_info;

/* The defaults and capabilities of a loaded image generation model (task "image-generation"). */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_get_image_generation_info(sharplight_model *model,
                                                                                           sharplight_image_generation_info **info,
                                                                                           char **error);

/*
 * Generates images from `prompt` (UTF-8) on a loaded image generation model (created with task "image-generation": Stable Diffusion,
 * SDXL, SD3, FLUX, Z-Image, Qwen-Image, ...; SHARPLIGHT_ERROR_INVALID_STATE when it is not loaded, SHARPLIGHT_ERROR_MODEL_UNSUPPORTED for
 * another kind of model). Blocks until every image is generated; `on_progress` reports the steps on the calling thread. Any number of
 * threads may call it at once (the model runs one generation at a time). `options` may be NULL. Input images are copied during the call.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_generate_image(sharplight_model *model, const char *prompt,
                                                                                 const sharplight_image_generation_options *options,
                                                                                 sharplight_image_generation_result **result, char **error);

/* ---- Video generation and enhancement (docs/c-api.md, "Video generation", "Video enhancement") ------------------------------ */

/* Flags of sharplight_video_generation_options (besides SHARPLIGHT_GENERATE_SEED). */
enum {
    SHARPLIGHT_VIDEO_DYNAMIC_GUIDANCE = 4u,     /* force CogVideoX's dynamic guidance on ... */
    SHARPLIGHT_VIDEO_NO_DYNAMIC_GUIDANCE = 8u,  /* ... or off; neither = the model's default */
    SHARPLIGHT_VIDEO_TILED_DECODE = 16u,        /* force the tiled VAE decode on ... */
    SHARPLIGHT_VIDEO_NO_TILED_DECODE = 32u      /* ... or off; neither = by the video's size */
};

/* Options of sharplight_model_generate_video(). Initialize with SHARPLIGHT_VIDEO_GENERATION_OPTIONS_INIT; 0 / NULL = the model's default. */
typedef struct sharplight_video_generation_options {
    uint32_t struct_size;          /* sizeof(sharplight_video_generation_options) */
    uint32_t flags;                /* SHARPLIGHT_GENERATE_SEED, SHARPLIGHT_VIDEO_* */
    const char *negative_prompt;   /* NULL = the model's default negative prompt */
    const char *sampler;           /* NULL = the model's default */
    const sharplight_image *image; /* image-to-video: the first frame (capabilities: SHARPLIGHT_VIDEO_GENERATION_IMAGE) */
    const sharplight_image *last_image; /* the last frame (SHARPLIGHT_VIDEO_GENERATION_LAST_IMAGE) */
    sharplight_cancellation *cancellation;
    sharplight_generation_callback on_progress;
    void *user_data;
    uint64_t seed;                 /* with SHARPLIGHT_GENERATE_SEED */
    double frames_per_second;      /* 0 = the model's default */
    int32_t width;                 /* a multiple of the info's size_multiple; 0 = the default (or the image's size) */
    int32_t height;
    int32_t frames;                /* frames to generate (the model may round to its frame_step) */
    int32_t steps;
    int32_t preview_interval;      /* with on_progress: a preview clip every n denoising steps; 0 = none */
    float guidance_scale;          /* 0 = the default */
    float guidance_scale_2;        /* the low-noise expert's guidance (Wan 2.2 A14B); 0 = guidance_scale */
    uint32_t reserved;             /* 0 */
    const sharplight_output_allocator *output; /* NULL = the large arrays stay in the result (docs/c-api.md, "Output buffers") */
} sharplight_video_generation_options;

#define SHARPLIGHT_VIDEO_GENERATION_OPTIONS_INIT \
    { (uint32_t)sizeof(sharplight_video_generation_options), 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0.0, 0, 0, 0, 0, 0, 0.0f, 0.0f, 0, NULL }

/* A video: the result of sharplight_model_generate_video() and sharplight_model_enhance_video(); one sharplight_free() releases it. */
typedef struct sharplight_video_result {
    uint32_t struct_size;
    uint32_t frame_size;           /* stride of `frames`: use sharplight_video_frame_at(), never plain indexing */
    size_t frame_count;
    double frames_per_second;
    uint64_t seed;                 /* pass it back with SHARPLIGHT_GENERATE_SEED to reproduce the run */
    double total_ms;               /* the whole call */
    const sharplight_image *frames; /* RGB8, tightly packed, all of one size */
    /* The video's sound track, if the model makes one (LTX-2): `audio_frames` frames of `audio_channels` interleaved float samples. */
    const float *audio_samples;    /* NULL = no sound */
    size_t audio_frames;
    uint32_t audio_sample_rate;
    uint32_t audio_channels;
} sharplight_video_result;

static inline const sharplight_image *sharplight_video_frame_at(const sharplight_video_result *result, size_t index) {
    return (const sharplight_image *)((const char *)result->frames + index * result->frame_size);
}

/* Capability flags of sharplight_video_generation_info. */
enum {
    SHARPLIGHT_VIDEO_GENERATION_IMAGE = 1u,          /* takes a first frame (image-to-video) */
    SHARPLIGHT_VIDEO_GENERATION_REQUIRES_IMAGE = 2u, /* needs one (an image-to-video model) */
    SHARPLIGHT_VIDEO_GENERATION_LAST_IMAGE = 4u,     /* takes a last frame */
    SHARPLIGHT_VIDEO_GENERATION_DYNAMIC_GUIDANCE = 8u /* dynamic guidance is on by default */
};

/* What a video generation model does by default and supports; one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_video_generation_info {
    uint32_t struct_size;
    uint32_t flags;               /* SHARPLIGHT_VIDEO_GENERATION_* */
    int32_t width;                /* defaults */
    int32_t height;
    int32_t frames;
    int32_t steps;
    double frames_per_second;
    float guidance_scale;
    int32_t size_multiple;        /* width and height must be multiples of it */
    int32_t frame_step;           /* frame counts the model takes are 1 + a multiple of it */
    uint32_t reserved;
    const char *sampler;
    const char *negative_prompt;  /* the default negative prompt; NULL = none */
} sharplight_video_generation_info;

/* The defaults and capabilities of a loaded video generation model (task "video-generation"). */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_get_video_generation_info(sharplight_model *model,
                                                                                           sharplight_video_generation_info **info,
                                                                                           char **error);

/*
 * Generates a video from `prompt` (UTF-8) on a loaded video generation model (created with task "video-generation": CogVideoX, Wan,
 * LTX-Video, Mochi, HunyuanVideo, ...; SHARPLIGHT_ERROR_INVALID_STATE when it is not loaded, SHARPLIGHT_ERROR_MODEL_UNSUPPORTED for another
 * kind of model). Blocks until the video is decoded; `on_progress` reports conditioning, denoising and decoding on the calling thread.
 * `options` may be NULL.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_generate_video(sharplight_model *model, const char *prompt,
                                                                                 const sharplight_video_generation_options *options,
                                                                                 sharplight_video_result **result, char **error);

/* Colour correction of sharplight_video_enhancement_options.color_correction. */
enum {
    SHARPLIGHT_COLOR_CORRECTION_DEFAULT = 0, /* the model's default */
    SHARPLIGHT_COLOR_CORRECTION_NONE = 1,
    SHARPLIGHT_COLOR_CORRECTION_WAVELET = 2,
    SHARPLIGHT_COLOR_CORRECTION_ADAIN = 3
};

/* Options of sharplight_model_enhance_video(). Initialize with SHARPLIGHT_VIDEO_ENHANCEMENT_OPTIONS_INIT; 0 / NULL = the model's default. */
typedef struct sharplight_video_enhancement_options {
    uint32_t struct_size;          /* sizeof(sharplight_video_enhancement_options) */
    uint32_t flags;                /* SHARPLIGHT_GENERATE_SEED */
    sharplight_cancellation *cancellation;
    sharplight_generation_callback on_progress;
    void *user_data;
    uint64_t seed;                 /* with SHARPLIGHT_GENERATE_SEED */
    double frames_per_second;      /* of the input; 0 = 24 */
    int32_t width;                 /* output size; only one of width / height keeps the input's aspect ratio; neither = input size * scale */
    int32_t height;
    float scale;                   /* upscaling factor when width / height are 0; 0 = the model's default */
    int32_t frames_per_batch;      /* frames restored at once (memory vs. temporal consistency); 0 = the default */
    int32_t color_correction;      /* SHARPLIGHT_COLOR_CORRECTION_* */
    uint32_t reserved;             /* 0 */
    const sharplight_output_allocator *output; /* NULL = the large arrays stay in the result (docs/c-api.md, "Output buffers") */
} sharplight_video_enhancement_options;

#define SHARPLIGHT_VIDEO_ENHANCEMENT_OPTIONS_INIT \
    { (uint32_t)sizeof(sharplight_video_enhancement_options), 0, NULL, NULL, NULL, 0, 0.0, 0, 0, 0.0f, 0, 0, 0, NULL }

/* What a video enhancement model does by default and supports; one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_video_enhancement_info {
    uint32_t struct_size;
    int32_t color_correction;     /* the default, SHARPLIGHT_COLOR_CORRECTION_* */
    float scale;                  /* default upscaling factor */
    int32_t frames_per_batch;     /* default frames per batch */
    int32_t size_multiple;        /* the network works on multiples of it (other sizes are padded and cropped back) */
    int32_t frame_multiple;       /* frame counts are padded to 1 + a multiple of it */
} sharplight_video_enhancement_info;

/* The defaults and capabilities of a loaded video enhancement model (task "video-enhancement"). */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_get_video_enhancement_info(sharplight_model *model,
                                                                                            sharplight_video_enhancement_info **info,
                                                                                            char **error);

/*
 * Restores and upscales `frame_count` frames (a video, or one image; all of one size; an array of sharplight_image with struct_size set,
 * copied during the call) on a loaded video enhancement model (created with task "video-enhancement": SeedVR2, ...;
 * SHARPLIGHT_ERROR_INVALID_STATE when it is not loaded, SHARPLIGHT_ERROR_MODEL_UNSUPPORTED for another kind of model). Blocks until every
 * frame is restored; `on_progress` reports encoding, restoring and decoding on the calling thread. `options` may be NULL.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_enhance_video(sharplight_model *model, const sharplight_image *frames,
                                                                                size_t frame_count,
                                                                                const sharplight_video_enhancement_options *options,
                                                                                sharplight_video_result **result, char **error);

/* ---- 3D generation (docs/c-api.md, "3D generation") ------------------------------------------------------------------------ */

/* Which side of the object a view shows (sharplight_mesh_view.side). */
enum {
    SHARPLIGHT_SIDE_UNKNOWN = 0,
    SHARPLIGHT_SIDE_FRONT = 1,
    SHARPLIGHT_SIDE_LEFT = 2,
    SHARPLIGHT_SIDE_BACK = 3,
    SHARPLIGHT_SIDE_RIGHT = 4
};

/* One input view of a 3D generation. Read only fields below struct_size. */
typedef struct sharplight_mesh_view {
    uint32_t struct_size;               /* sizeof(sharplight_mesh_view) */
    int32_t side;                       /* SHARPLIGHT_SIDE_* (multi-view models) */
    const sharplight_image *image;      /* the photo of the object; required */
    /* The object's mask (255 = object), the size of `image`: GRAY8, or the alpha of RGBA8 / BGRA8; NULL = the model removes the
       background itself (or the image's own alpha when it is RGBA8 / BGRA8). */
    const sharplight_image *foreground;
} sharplight_mesh_view;

#define SHARPLIGHT_MESH_VIEW_INIT { (uint32_t)sizeof(sharplight_mesh_view), 0, NULL, NULL }

/* Flags of sharplight_mesh_generation_options (besides SHARPLIGHT_GENERATE_SEED). */
enum {
    SHARPLIGHT_MESH_REMOVE_BACKGROUND = 2u,     /* force the background removal on ... */
    SHARPLIGHT_MESH_KEEP_BACKGROUND = 4u,       /* ... or off; neither = the model's default */
    SHARPLIGHT_MESH_GLB = 8u                    /* also write the mesh as binary glTF (result.glb) */
};

/* Options of sharplight_model_generate_mesh(). Initialize with SHARPLIGHT_MESH_GENERATION_OPTIONS_INIT; 0 / NULL = the model's default. */
typedef struct sharplight_mesh_generation_options {
    uint32_t struct_size;          /* sizeof(sharplight_mesh_generation_options) */
    uint32_t flags;                /* SHARPLIGHT_GENERATE_SEED, SHARPLIGHT_MESH_* */
    const char *prompt;            /* text-to-3D models (info flags); NULL = none */
    sharplight_cancellation *cancellation;
    sharplight_generation_callback on_progress; /* phase SHARPLIGHT_GENERATION_WORKING, `fraction` only */
    void *user_data;
    uint64_t seed;                 /* with SHARPLIGHT_GENERATE_SEED (diffusion models) */
    int32_t resolution;            /* marching-cubes grid resolution; 0 = the model's default */
    int32_t steps;                 /* diffusion steps (diffusion models) */
    float guidance_scale;          /* diffusion guidance (diffusion models) */
    float foreground_ratio;        /* how much of the image the object fills after cropping, 0..1; 0 = the model's default */
    const sharplight_output_allocator *output; /* NULL = the large arrays stay in the result (docs/c-api.md, "Output buffers") */
} sharplight_mesh_generation_options;

#define SHARPLIGHT_MESH_GENERATION_OPTIONS_INIT \
    { (uint32_t)sizeof(sharplight_mesh_generation_options), 0, NULL, NULL, NULL, NULL, 0, 0, 0, 0.0f, 0.0f, NULL }

/* The result of sharplight_model_generate_mesh(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_mesh_result {
    uint32_t struct_size;
    uint32_t flags;                /* SHARPLIGHT_MESH_GENERATION_POINT_CLOUD when there are no triangles */
    size_t vertex_count;
    size_t triangle_count;
    uint64_t seed;
    double total_ms;               /* the whole call */
    const float *positions;        /* vertex_count * 3: x, y, z */
    const float *normals;          /* vertex_count * 3, or NULL */
    const uint8_t *colors;         /* vertex_count * 3: r, g, b, or NULL */
    const int32_t *indices;        /* triangle_count * 3 vertex indices (counter-clockwise), NULL for a point cloud */
    const uint8_t *glb;            /* with SHARPLIGHT_MESH_GLB: the mesh as a .glb file; else NULL */
    size_t glb_size;
} sharplight_mesh_result;

/* Flags of sharplight_mesh_result and capability flags of sharplight_mesh_generation_info. */
enum {
    SHARPLIGHT_MESH_GENERATION_POINT_CLOUD = 1u, /* a coloured point cloud, not a triangle mesh */
    SHARPLIGHT_MESH_GENERATION_IMAGE = 2u,       /* info: takes images */
    SHARPLIGHT_MESH_GENERATION_PROMPT = 4u,      /* info: takes a prompt */
    SHARPLIGHT_MESH_GENERATION_COLORS = 8u,      /* info: vertices have colours */
    SHARPLIGHT_MESH_GENERATION_DIFFUSION = 16u   /* info: a diffusion model (steps, guidance_scale, seed) */
};

/* What a 3D generation model does by default and supports; one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_mesh_generation_info {
    uint32_t struct_size;
    uint32_t flags;          /* SHARPLIGHT_MESH_GENERATION_* (POINT_CLOUD: its output) */
    int32_t max_images;      /* views per call */
    int32_t steps;           /* defaults; 0 = not applicable */
    float guidance_scale;
    int32_t resolution;
} sharplight_mesh_generation_info;

/* The defaults and capabilities of a loaded 3D generation model (task "3d-generation"). */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_get_mesh_generation_info(sharplight_model *model,
                                                                                          sharplight_mesh_generation_info **info,
                                                                                          char **error);

/*
 * Generates a 3D object from `view_count` views (photos; NULL / 0 for text-to-3D models) on a loaded 3D generation model (created with
 * task "3d-generation": TripoSR, Hunyuan3D, ...; SHARPLIGHT_ERROR_INVALID_STATE when it is not loaded, SHARPLIGHT_ERROR_MODEL_UNSUPPORTED for
 * another kind of model). Blocks until the mesh is complete; `on_progress` reports on the calling thread. `options` may be NULL.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_generate_mesh(sharplight_model *model, const sharplight_mesh_view *views,
                                                                                size_t view_count,
                                                                                const sharplight_mesh_generation_options *options,
                                                                                sharplight_mesh_result **result, char **error);

/* ---- Embeddings (docs/c-api.md, "Embeddings") ------------------------------------------------------------------------------ */

/* Flags of sharplight_embedding_options. */
enum {
    SHARPLIGHT_EMBED_QUERY = 1u,       /* embed the texts as search queries (the model's "query" prompt, if it has one) */
    SHARPLIGHT_EMBED_DOCUMENT = 2u,    /* embed the texts as documents (the model's "document" or "passage" prompt); not with _QUERY */
    SHARPLIGHT_EMBED_NO_TRUNCATE = 4u  /* a text longer than the model's sequence length is an error instead of being cut */
};

/* Options of sharplight_model_embed(). Initialize with SHARPLIGHT_EMBEDDING_OPTIONS_INIT; 0 / NULL = the default. */
typedef struct sharplight_embedding_options {
    uint32_t struct_size; /* sizeof(sharplight_embedding_options) */
    uint32_t flags;       /* SHARPLIGHT_EMBED_* */
    const char *prompt;   /* the name of one of the model's prompts (e.g. "classification"); NULL = by the flags, else the model's default */
    sharplight_cancellation *cancellation; /* NULL = not cancellable */
    int32_t dimensions;   /* keep the first n dimensions (Matryoshka models), re-normalized; 0 = all */
    uint32_t reserved;    /* 0 */
    const sharplight_output_allocator *output; /* NULL = the large arrays stay in the result (docs/c-api.md, "Output buffers") */
} sharplight_embedding_options;

#define SHARPLIGHT_EMBEDDING_OPTIONS_INIT { (uint32_t)sizeof(sharplight_embedding_options), 0, NULL, NULL, 0, 0, NULL }

/* The result of sharplight_model_embed(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_embedding_result {
    uint32_t struct_size;
    uint32_t dimensions;         /* floats per embedding */
    size_t count;                /* embeddings, one per text, in the order of the texts */
    uint64_t total_tokens;       /* tokens of all texts */
    double total_ms;             /* the whole call */
    const float *embeddings;     /* count * dimensions floats; embedding i starts at embeddings + i * dimensions */
    const int32_t *token_counts; /* count: tokens of each text (after truncation) */
} sharplight_embedding_result;

/*
 * Embeds `count` texts (UTF-8) on a loaded text embedding model (created with task "text-embedding"; SHARPLIGHT_ERROR_INVALID_STATE when it
 * is not loaded, SHARPLIGHT_ERROR_MODEL_UNSUPPORTED for another kind of model). Blocks until every embedding is computed; the texts of one
 * call are batched. Any number of threads may call it at once. `options` may be NULL. Cancelling ends it soon (SHARPLIGHT_ERROR_CANCELLED).
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_embed(sharplight_model *model, const char *const *texts, size_t count,
                                                                        const sharplight_embedding_options *options,
                                                                        sharplight_embedding_result **result, char **error);

/* ---- Reranking (docs/c-api.md, "Reranking") ------------------------------------------------------------------------------- */

/* Flags of sharplight_rerank_options. */
enum {
    SHARPLIGHT_RERANK_NO_TRUNCATE = 1u /* a query-document pair longer than the model's sequence length is an error instead of being cut */
};

/* Options of sharplight_model_rerank(). Initialize with SHARPLIGHT_RERANK_OPTIONS_INIT; 0 / NULL = the default. */
typedef struct sharplight_rerank_options {
    uint32_t struct_size;    /* sizeof(sharplight_rerank_options) */
    uint32_t flags;          /* SHARPLIGHT_RERANK_* */
    const char *instruction; /* the task instruction of instruction-following rerankers (Qwen3-Reranker); NULL = the model's default */
    sharplight_cancellation *cancellation; /* NULL = not cancellable */
} sharplight_rerank_options;

#define SHARPLIGHT_RERANK_OPTIONS_INIT { (uint32_t)sizeof(sharplight_rerank_options), 0, NULL, NULL }

/* The result of sharplight_model_rerank(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_rerank_result {
    uint32_t struct_size;
    uint32_t reserved;
    size_t count;                /* one entry per document, in the order of the documents (not sorted) */
    uint64_t total_tokens;
    double total_ms;             /* the whole call */
    const float *scores;         /* count relevance scores, 0..1: higher = more relevant */
    const float *logits;         /* count raw scores before the sigmoid */
    const int32_t *token_counts; /* count: tokens of each query-document pair */
} sharplight_rerank_result;

/*
 * Scores how relevant each of `count` documents is to `query` on a loaded reranking model (created with task "text-reranking";
 * SHARPLIGHT_ERROR_INVALID_STATE when it is not loaded, SHARPLIGHT_ERROR_MODEL_UNSUPPORTED for another kind of model). Blocks until every
 * document is scored. Any number of threads may call it at once. `options` may be NULL.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_rerank(sharplight_model *model, const char *query, const char *const *documents,
                                                                         size_t count, const sharplight_rerank_options *options,
                                                                         sharplight_rerank_result **result, char **error);

/* ---- Text classification (docs/c-api.md, "Text classification") -------------------------------------------------------- */

/* Flags of sharplight_classification_options. */
enum {
    SHARPLIGHT_CLASSIFY_NO_TRUNCATE = 1u /* a text longer than the model's sequence length is an error instead of being cut */
};

/* Options of sharplight_model_classify_text(). Initialize with SHARPLIGHT_CLASSIFICATION_OPTIONS_INIT; 0 / NULL = the default. */
typedef struct sharplight_classification_options {
    uint32_t struct_size; /* sizeof(sharplight_classification_options) */
    uint32_t flags;       /* SHARPLIGHT_CLASSIFY_* */
    sharplight_cancellation *cancellation; /* NULL = not cancellable */
    int32_t top_k;        /* the best k labels per text; 0 = every label */
    uint32_t reserved;    /* 0 */
} sharplight_classification_options;

#define SHARPLIGHT_CLASSIFICATION_OPTIONS_INIT { (uint32_t)sizeof(sharplight_classification_options), 0, NULL, 0, 0 }

/* One label of a text's classification. Read only fields below struct_size. */
typedef struct sharplight_label_score {
    uint32_t struct_size;
    int32_t index;     /* the label's index in the model's label list */
    float score;       /* probability (softmax, or sigmoid for multi-label models) */
    float logit;
    const char *label;
} sharplight_label_score;

/* The classification of one text: its labels, best first. Read only fields below struct_size. */
typedef struct sharplight_text_classification {
    uint32_t struct_size;
    uint32_t label_size; /* stride of `labels`: use sharplight_label_at(), never plain indexing */
    size_t label_count;
    const sharplight_label_score *labels; /* NULL when there are none */
    int32_t token_count;
    uint32_t reserved;
} sharplight_text_classification;

/* The result of sharplight_model_classify_text(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_classification_result {
    uint32_t struct_size;
    uint32_t text_size; /* stride of `texts`: use sharplight_classification_at(), never plain indexing */
    size_t text_count;  /* one per input text, in order */
    double total_ms;    /* the whole call */
    const sharplight_text_classification *texts;
} sharplight_classification_result;

static inline const sharplight_text_classification *sharplight_classification_at(const sharplight_classification_result *result, size_t index) {
    return (const sharplight_text_classification *)((const char *)result->texts + index * result->text_size);
}

static inline const sharplight_label_score *sharplight_label_at(const sharplight_text_classification *text, size_t index) {
    return (const sharplight_label_score *)((const char *)text->labels + index * text->label_size);
}

/*
 * Classifies `count` texts on a loaded text classification model (created with task "text-classification": sentiment, topic, NLI, ...;
 * SHARPLIGHT_ERROR_INVALID_STATE when it is not loaded, SHARPLIGHT_ERROR_MODEL_UNSUPPORTED for another kind of model). `pairs` (NULL or
 * `count` strings) makes text i and pairs[i] one input (sentence-pair models: NLI premise / hypothesis, paraphrase). Any number of threads
 * may call it at once. `options` may be NULL.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_classify_text(sharplight_model *model, const char *const *texts,
                                                                                const char *const *pairs, size_t count,
                                                                                const sharplight_classification_options *options,
                                                                                sharplight_classification_result **result, char **error);

/* ---- Speech synthesis (docs/c-api.md, "Speech synthesis") --------------------------------------------------------------- */

/* Flags of sharplight_speech_options. */
enum {
    SHARPLIGHT_SPEECH_SEED = 1u /* `seed` is set: sampling is reproducible */
};

/* Options of sharplight_model_synthesize_speech(). Initialize with SHARPLIGHT_SPEECH_OPTIONS_INIT; 0 / NULL = the default. */
typedef struct sharplight_speech_options {
    uint32_t struct_size;  /* sizeof(sharplight_speech_options) */
    uint32_t flags;        /* SHARPLIGHT_SPEECH_* */
    const char *voice;     /* one of the model's voices by name; NULL = its default voice (or the reference recording below) */
    const char *language;  /* ISO 639-1, e.g. "en"; NULL = the model's default or detected from the text */
    const char *instructions; /* how to speak (emotion, dialect), for models that take instructions; NULL = none */
    sharplight_cancellation *cancellation; /* NULL = not cancellable */
    sharplight_audio_callback on_audio;    /* NULL = no streaming */
    void *user_data;                       /* passed to on_audio */
    /* A reference recording to clone the voice of (models that clone voices): `voice_frames` frames of `voice_channels` interleaved float
       samples at `voice_sample_rate` Hz (copied), and optionally what is said in it. NULL = none; not together with `voice`. */
    const float *voice_samples;
    size_t voice_frames;
    const char *voice_text;
    uint64_t seed;          /* with SHARPLIGHT_SPEECH_SEED */
    uint32_t voice_sample_rate;
    uint32_t voice_channels;
    float speed;            /* speaking rate, 0.25..4; 0 = 1 */
    uint32_t reserved;      /* 0 */
    const sharplight_output_allocator *output; /* NULL = the large arrays stay in the result (docs/c-api.md, "Output buffers") */
} sharplight_speech_options;

#define SHARPLIGHT_SPEECH_OPTIONS_INIT \
    { (uint32_t)sizeof(sharplight_speech_options), 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, 0, 0, 0, 0.0f, 0, NULL }

/* The result of sharplight_model_synthesize_speech(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_speech_result {
    uint32_t struct_size;
    uint32_t channels;
    size_t frames;          /* frames of `channels` interleaved float samples (-1..1) */
    double duration_ms;     /* length of the audio */
    double total_ms;        /* the whole call */
    const char *voice;      /* the voice that spoke, when the model names it; else NULL */
    const float *samples;   /* NULL when there is no audio */
    uint32_t sample_rate;
    uint32_t reserved;
} sharplight_speech_result;

/*
 * Speaks `text` on a loaded speech synthesis model (created with task "speech-synthesis"; SHARPLIGHT_ERROR_INVALID_STATE when it is not
 * loaded, SHARPLIGHT_ERROR_MODEL_UNSUPPORTED for another kind of model). Blocks until the audio is complete; with `on_audio` the pieces
 * come as they are generated as well. Any number of threads may call it at once. `options` may be NULL. Cancelling ends it soon
 * (SHARPLIGHT_ERROR_CANCELLED, no result).
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_synthesize_speech(sharplight_model *model, const char *text,
                                                                                    const sharplight_speech_options *options,
                                                                                    sharplight_speech_result **result, char **error);

/* ---- Multi-vector and sparse embeddings (docs/c-api.md, "Multi-vector and sparse embeddings") -------------------------- */

/* Options of sharplight_model_embed_multi_vector(). Initialize with SHARPLIGHT_MULTI_VECTOR_OPTIONS_INIT; 0 / NULL = the default. */
typedef struct sharplight_multi_vector_options {
    uint32_t struct_size; /* sizeof(sharplight_multi_vector_options) */
    uint32_t flags;       /* SHARPLIGHT_EMBED_QUERY / _DOCUMENT (ColBERT's query / document markers and lengths), _NO_TRUNCATE */
    sharplight_cancellation *cancellation; /* NULL = not cancellable */
    const sharplight_output_allocator *output; /* NULL = the large arrays stay in the result (docs/c-api.md, "Output buffers") */
} sharplight_multi_vector_options;

#define SHARPLIGHT_MULTI_VECTOR_OPTIONS_INIT { (uint32_t)sizeof(sharplight_multi_vector_options), 0, NULL, NULL }

/* The result of sharplight_model_embed_multi_vector(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_multi_vector_result {
    uint32_t struct_size;
    uint32_t dimensions;         /* floats per vector */
    size_t count;                /* texts, in order */
    uint64_t total_tokens;
    double total_ms;             /* the whole call */
    /* count + 1 row offsets: the vectors of text i are rows offsets[i] .. offsets[i + 1] - 1 of `vectors`; offsets[count] rows in all */
    const size_t *offsets;
    const float *vectors;        /* offsets[count] * dimensions floats, row-major */
    const int32_t *token_ids;    /* offsets[count]: the token id of each row, -1 where the model does not report it */
    const int32_t *token_counts; /* count: tokens of each text (after truncation) */
} sharplight_multi_vector_result;

/*
 * Embeds `count` texts (UTF-8) as one vector per token on a loaded late-interaction model (ColBERT; created with task
 * "multi-vector-embedding"; SHARPLIGHT_ERROR_INVALID_STATE when it is not loaded, SHARPLIGHT_ERROR_MODEL_UNSUPPORTED for another kind of
 * model). Score a query against a document with MaxSim: the sum over query rows of the best dot product with any document row. Any number
 * of threads may call it at once. `options` may be NULL.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_embed_multi_vector(sharplight_model *model, const char *const *texts,
                                                                                     size_t count, const sharplight_multi_vector_options *options,
                                                                                     sharplight_multi_vector_result **result, char **error);

/* Options of sharplight_model_embed_sparse(). Initialize with SHARPLIGHT_SPARSE_EMBEDDING_OPTIONS_INIT; 0 / NULL = the default. */
typedef struct sharplight_sparse_embedding_options {
    uint32_t struct_size; /* sizeof(sharplight_sparse_embedding_options) */
    uint32_t flags;       /* SHARPLIGHT_EMBED_QUERY / _DOCUMENT, _NO_TRUNCATE */
    sharplight_cancellation *cancellation; /* NULL = not cancellable */
    int32_t max_entries;  /* keep the n largest weights per text; 0 = every non-zero weight */
    uint32_t reserved;    /* 0 */
} sharplight_sparse_embedding_options;

#define SHARPLIGHT_SPARSE_EMBEDDING_OPTIONS_INIT { (uint32_t)sizeof(sharplight_sparse_embedding_options), 0, NULL, 0, 0 }

/* The result of sharplight_model_embed_sparse(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_sparse_embedding_result {
    uint32_t struct_size;
    uint32_t vocabulary_size;    /* the range of the indices */
    size_t count;                /* texts, in order */
    uint64_t total_tokens;
    double total_ms;             /* the whole call */
    /* count + 1 entry offsets: the entries of text i are offsets[i] .. offsets[i + 1] - 1 of `indices` / `weights` */
    const size_t *offsets;
    const int32_t *indices;      /* offsets[count] vocabulary ids, ascending within a text */
    const float *weights;        /* offsets[count] non-zero weights */
    const int32_t *token_counts; /* count: tokens of each text (after truncation) */
} sharplight_sparse_embedding_result;

/*
 * Embeds `count` texts as sparse vocabulary-weight vectors on a loaded learned-sparse model (SPLADE; created with task "sparse-embedding";
 * SHARPLIGHT_ERROR_INVALID_STATE when it is not loaded, SHARPLIGHT_ERROR_MODEL_UNSUPPORTED for another kind of model). Score with the dot
 * product over shared indices. Any number of threads may call it at once. `options` may be NULL.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_embed_sparse(sharplight_model *model, const char *const *texts, size_t count,
                                                                               const sharplight_sparse_embedding_options *options,
                                                                               sharplight_sparse_embedding_result **result, char **error);

/* ---- Zero-shot classification (docs/c-api.md, "Zero-shot classification") ---------------------------------------------- */

/* Flags of sharplight_zero_shot_options. */
enum {
    SHARPLIGHT_ZERO_SHOT_MULTI_LABEL = 1u, /* score each label on its own (entailment vs contradiction) instead of a softmax over the labels */
    SHARPLIGHT_ZERO_SHOT_NO_TRUNCATE = 2u  /* a text longer than the model's sequence length is an error instead of being cut */
};

/* Options of sharplight_model_classify_zero_shot(). Initialize with SHARPLIGHT_ZERO_SHOT_OPTIONS_INIT; 0 / NULL = the default. */
typedef struct sharplight_zero_shot_options {
    uint32_t struct_size;            /* sizeof(sharplight_zero_shot_options) */
    uint32_t flags;                  /* SHARPLIGHT_ZERO_SHOT_* */
    const char *hypothesis_template; /* the hypothesis of each label, "{}" standing for the label; NULL = "This example is {}." */
    sharplight_cancellation *cancellation; /* NULL = not cancellable */
} sharplight_zero_shot_options;

#define SHARPLIGHT_ZERO_SHOT_OPTIONS_INIT { (uint32_t)sizeof(sharplight_zero_shot_options), 0, NULL, NULL }

/*
 * Classifies `count` texts into `label_count` candidate labels of the caller's choosing on a loaded NLI model (created with task
 * "zero-shot-classification"; SHARPLIGHT_ERROR_INVALID_STATE when it is not loaded, SHARPLIGHT_ERROR_MODEL_UNSUPPORTED for another kind of
 * model). The result is that of sharplight_model_classify_text(): per text every candidate label, best first, its `index` the label's
 * position in `labels`. Any number of threads may call it at once. `options` may be NULL.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_classify_zero_shot(sharplight_model *model, const char *const *texts, size_t count,
                                                                                     const char *const *labels, size_t label_count,
                                                                                     const sharplight_zero_shot_options *options,
                                                                                     sharplight_classification_result **result, char **error);

/* ---- Token classification and entity extraction (docs/c-api.md, "Entities") --------------------------------------------- */

/* One labelled piece of an input text. Read only fields below struct_size. */
typedef struct sharplight_entity {
    uint32_t struct_size;
    int32_t token_index; /* token classification: the position of the (first) token, special tokens not counted; -1 for entity extraction */
    size_t start;        /* the first byte in the UTF-8 input text */
    size_t end;          /* the byte after the last one: the entity is text[start .. end - 1] */
    float score;         /* the label's probability */
    uint32_t reserved;
    const char *label;   /* entity extraction: the entity type as given; token classification: the type (PER), or the token's tag (B-PER)
                            with SHARPLIGHT_AGGREGATION_NONE */
    const char *text;    /* the covered text */
} sharplight_entity;

/* The entities of one text, in text order. Read only fields below struct_size. */
typedef struct sharplight_text_entities {
    uint32_t struct_size;
    uint32_t entity_size; /* stride of `entities`: use sharplight_entity_at(), never plain indexing */
    size_t entity_count;
    const sharplight_entity *entities; /* NULL when there are none */
    int32_t token_count;
    uint32_t reserved;
} sharplight_text_entities;

/* The result of sharplight_model_classify_tokens() and sharplight_model_extract_entities(); one sharplight_free() releases it. */
typedef struct sharplight_entity_result {
    uint32_t struct_size;
    uint32_t text_size; /* stride of `texts`: use sharplight_entities_at(), never plain indexing */
    size_t text_count;  /* one per input text, in order */
    double total_ms;    /* the whole call */
    const sharplight_text_entities *texts;
} sharplight_entity_result;

static inline const sharplight_text_entities *sharplight_entities_at(const sharplight_entity_result *result, size_t index) {
    return (const sharplight_text_entities *)((const char *)result->texts + index * result->text_size);
}

static inline const sharplight_entity *sharplight_entity_at(const sharplight_text_entities *text, size_t index) {
    return (const sharplight_entity *)((const char *)text->entities + index * text->entity_size);
}

/* How token classification merges tokens into entities (sharplight_token_classification_options.aggregation). */
typedef enum sharplight_aggregation {
    SHARPLIGHT_AGGREGATION_DEFAULT = 0, /* SHARPLIGHT_AGGREGATION_SIMPLE */
    SHARPLIGHT_AGGREGATION_NONE = 1,    /* one entry per token, labelled with its tag */
    SHARPLIGHT_AGGREGATION_SIMPLE = 2,  /* adjacent tokens of one entity (B- then I- tags) merge; scores averaged */
    SHARPLIGHT_AGGREGATION_FIRST = 3,   /* words take the label of their first token, then merge */
    SHARPLIGHT_AGGREGATION_AVERAGE = 4, /* words take the label of their tokens' averaged scores, then merge */
    SHARPLIGHT_AGGREGATION_MAX = 5      /* words take the label of their best-scoring token, then merge */
} sharplight_aggregation;

/* Options of sharplight_model_classify_tokens(). Initialize with SHARPLIGHT_TOKEN_CLASSIFICATION_OPTIONS_INIT; 0 / NULL = the default. */
typedef struct sharplight_token_classification_options {
    uint32_t struct_size;       /* sizeof(sharplight_token_classification_options) */
    uint32_t aggregation;       /* sharplight_aggregation */
    sharplight_cancellation *cancellation; /* NULL = not cancellable */
    /* Labels (after aggregation) left out of the result. NULL = { "O" } (the outside tag); non-NULL with ignore_label_count 0 = none. */
    const char *const *ignore_labels;
    size_t ignore_label_count;
} sharplight_token_classification_options;

#define SHARPLIGHT_TOKEN_CLASSIFICATION_OPTIONS_INIT { (uint32_t)sizeof(sharplight_token_classification_options), 0, NULL, NULL, 0 }

/*
 * Tags the tokens of `count` texts on a loaded token classification model (NER, POS; created with task "token-classification";
 * SHARPLIGHT_ERROR_INVALID_STATE when it is not loaded, SHARPLIGHT_ERROR_MODEL_UNSUPPORTED for another kind of model). Any number of
 * threads may call it at once. `options` may be NULL.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_classify_tokens(sharplight_model *model, const char *const *texts, size_t count,
                                                                                  const sharplight_token_classification_options *options,
                                                                                  sharplight_entity_result **result, char **error);

/* Flags of sharplight_entity_options. */
enum {
    SHARPLIGHT_ENTITIES_NESTED = 1u,     /* a span may lie inside a kept one (never partly overlap it); default: no two kept spans overlap */
    SHARPLIGHT_ENTITIES_MULTI_LABEL = 2u /* the same span may be kept with several types */
};

/* Options of sharplight_model_extract_entities(). Initialize with SHARPLIGHT_ENTITY_OPTIONS_INIT; 0 / NULL = the default. */
typedef struct sharplight_entity_options {
    uint32_t struct_size; /* sizeof(sharplight_entity_options) */
    uint32_t flags;       /* SHARPLIGHT_ENTITIES_* */
    sharplight_cancellation *cancellation; /* NULL = not cancellable */
    float threshold;      /* spans whose probability is not above it are dropped, 0..1; 0 = 0.5 */
    uint32_t reserved;    /* 0 */
} sharplight_entity_options;

#define SHARPLIGHT_ENTITY_OPTIONS_INIT { (uint32_t)sizeof(sharplight_entity_options), 0, NULL, 0.0f, 0 }

/*
 * Finds entities of `label_count` types of the caller's choosing (e.g. "person", "company") in `count` texts on a loaded open-type entity
 * model (GLiNER; created with task "entity-extraction"; SHARPLIGHT_ERROR_INVALID_STATE when it is not loaded,
 * SHARPLIGHT_ERROR_MODEL_UNSUPPORTED for another kind of model). Any number of threads may call it at once. `options` may be NULL.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_extract_entities(sharplight_model *model, const char *const *texts, size_t count,
                                                                                   const char *const *labels, size_t label_count,
                                                                                   const sharplight_entity_options *options,
                                                                                   sharplight_entity_result **result, char **error);

/* ---- Span scoring (docs/c-api.md, "Span scoring") ---------------------------------------------------------------------- */

/* What a prompt segment is (sharplight_prompt_segment.role). */
typedef enum sharplight_segment_role {
    SHARPLIGHT_SEGMENT_TEXT = 0,     /* context, instructions, markup */
    SHARPLIGHT_SEGMENT_QUESTION = 1, /* a question span: its options are scored for it */
    SHARPLIGHT_SEGMENT_OPTION = 2,   /* an option span */
    SHARPLIGHT_SEGMENT_MEDIA = 3     /* the model's image markers (Clef: "<|vision_start|><|image_pad|><|vision_end|>" per image): not a span;
                                        special-token text is always parsed here, so each image placeholder takes the next of options.images */
} sharplight_segment_role;

/* The kind of a question (sharplight_prompt_segment.kind, for question segments). */
typedef enum sharplight_question_kind {
    SHARPLIGHT_QUESTION_CHOICE = 0, /* pick one of several options */
    SHARPLIGHT_QUESTION_BINARY = 1, /* yes / no */
    SHARPLIGHT_QUESTION_SCORE = 2   /* a rating */
} sharplight_question_kind;

/* One piece of a span scoring prompt, in the model's prompt format; each is tokenized on its own. */
typedef struct sharplight_prompt_segment {
    const char *text;
    uint32_t role; /* sharplight_segment_role */
    uint32_t kind; /* sharplight_question_kind; question segments only */
} sharplight_prompt_segment;

/* Flags of sharplight_span_scoring_options. */
enum {
    SHARPLIGHT_SPANS_NO_SPECIAL_TOKENS = 1u /* special-token text in the segments stays plain text instead of becoming special tokens */
};

/* Options of sharplight_model_score_spans(). Initialize with SHARPLIGHT_SPAN_SCORING_OPTIONS_INIT; 0 / NULL = the default. */
typedef struct sharplight_span_scoring_options {
    uint32_t struct_size; /* sizeof(sharplight_span_scoring_options) */
    uint32_t flags;       /* SHARPLIGHT_SPANS_* */
    sharplight_cancellation *cancellation; /* NULL = not cancellable */
    const sharplight_image *images; /* #1497: image_count images, in placeholder order (SHARPLIGHT_SEGMENT_MEDIA segments); only models whose
                                       task info has SHARPLIGHT_TASK_INFO_SCORES_IMAGES (Clef-Flash with its vision tower) take any */
    size_t image_count;             /* at most 8 */
} sharplight_span_scoring_options;

#define SHARPLIGHT_SPAN_SCORING_OPTIONS_INIT { (uint32_t)sizeof(sharplight_span_scoring_options), 0, NULL, NULL, 0 }

/* The result of sharplight_model_score_spans(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_span_scoring_result {
    uint32_t struct_size;
    uint32_t question_count;
    size_t option_count;               /* one entry per option segment, in prompt order */
    double total_ms;                   /* the whole call */
    const float *scores;               /* option_count raw scores (logits) */
    const float *probabilities;        /* option_count: softmax of the scores over the options of each question */
    const int32_t *option_questions;   /* option_count: the question (0-based, in prompt order) each option belongs to */
    const int32_t *best_options;       /* question_count: the best option of each question (index into the option arrays) */
    int32_t token_count;               /* tokens of the prompt */
    uint32_t reserved;
} sharplight_span_scoring_result;

/*
 * Scores the options of one prompt in one forward pass on a loaded decision model (created with task "span-scoring";
 * SHARPLIGHT_ERROR_INVALID_STATE when it is not loaded, SHARPLIGHT_ERROR_MODEL_UNSUPPORTED for another kind of model). An option belongs to
 * the last question before it, or to the first question after it when it comes before any question. A question or option segment must
 * not be empty, and every question needs an option (else SHARPLIGHT_ERROR_INVALID_ARGUMENT). Calls of several threads are served one after
 * the other. `options` may be NULL.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_score_spans(sharplight_model *model, const sharplight_prompt_segment *segments,
                                                                              size_t segment_count, const sharplight_span_scoring_options *options,
                                                                              sharplight_span_scoring_result **result, char **error);

/* ---- Typed decisions (docs/c-api.md, "Typed decisions"; the server's /v1/systemone) --------------------------------------------- */

/* The prompt format of typed decisions (sharplight_decision_options.format). */
typedef enum sharplight_decision_format {
    SHARPLIGHT_DECISION_FORMAT_MODEL = 0,    /* the model's own, from its span head type (the default) */
    SHARPLIGHT_DECISION_FORMAT_CLEF = 1,     /* Clef: every question in one prompt; takes images */
    SHARPLIGHT_DECISION_FORMAT_DECISION2 = 2 /* vLLM Decision 2.0: one prompt per question; text only */
} sharplight_decision_format;

/* An option of a decision question. */
typedef struct sharplight_decision_option {
    const char *key;         /* choice: the option's key (unique); yes/no: "true" or "false"; score: ignored (level i has key "i") */
    const char *description; /* NULL = none; JSON with SHARPLIGHT_DECISION_JSON */
} sharplight_decision_option;

/* A typed question about the state. */
typedef struct sharplight_decision_question {
    const char *id;           /* unique; names the answer */
    uint32_t kind;            /* sharplight_question_kind */
    uint32_t reserved;        /* 0 */
    const char *instructions; /* required, not empty; JSON with SHARPLIGHT_DECISION_JSON */
    const sharplight_decision_option *options; /* choice: the options; score: the levels, lowest first (2 to 10); yes/no: optional
                                                  descriptions of "true" / "false" */
    size_t option_count;      /* at most 255 */
} sharplight_decision_question;

/* Flags of sharplight_decision_options. */
enum {
    SHARPLIGHT_DECISION_JSON = 1u,              /* state, instructions and descriptions are JSON text (an object, an array, a "string", ...)
                                                   instead of plain text, as in a /v1/systemone request */
    SHARPLIGHT_DECISION_NO_SPECIAL_TOKENS = 2u  /* special-token text in the values stays plain text instead of becoming special tokens */
};

/* Options of sharplight_model_decide(). Initialize with SHARPLIGHT_DECISION_OPTIONS_INIT; 0 / NULL = the default. */
typedef struct sharplight_decision_options {
    uint32_t struct_size; /* sizeof(sharplight_decision_options) */
    uint32_t flags;       /* SHARPLIGHT_DECISION_* */
    uint32_t format;      /* sharplight_decision_format */
    uint32_t reserved;    /* 0 */
    sharplight_cancellation *cancellation; /* NULL = not cancellable */
    const sharplight_image *images; /* images of the state (Clef with its vision tower: SHARPLIGHT_TASK_INFO_SCORES_IMAGES); NULL = none */
    size_t image_count;             /* at most 8 */
} sharplight_decision_options;

#define SHARPLIGHT_DECISION_OPTIONS_INIT { (uint32_t)sizeof(sharplight_decision_options), 0, SHARPLIGHT_DECISION_FORMAT_MODEL, 0, NULL, NULL, 0 }

/* The answer to one question. Values that do not apply to the question's kind are NAN. Read only fields below struct_size. */
typedef struct sharplight_decision_answer {
    uint32_t struct_size;
    uint32_t kind;                   /* sharplight_question_kind */
    const char *id;                  /* the question's id */
    const char *choice;              /* choice: the most probable key; NULL for the other kinds */
    double score;                    /* score: the expected level (0 = the first level) */
    double confidence;               /* choice / score: 0 (no idea) to 1 */
    double probability_true;         /* yes/no: the probability of "true" */
    size_t option_count;
    const char *const *option_keys;  /* option_count keys in the model's order (Clef sorts a choice by key; yes/no keys are "true" / "false";
                                        score keys "0", "1", ...) */
    const double *probabilities;     /* option_count calibrated probabilities (the model's temperatures and score biases), summing to 1 */
} sharplight_decision_answer;

/* The result of sharplight_model_decide(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_decision_result {
    uint32_t struct_size;
    uint32_t answer_size; /* stride of `answers`: use sharplight_decision_answer_at(), never plain indexing */
    size_t answer_count;  /* one per question, in question order */
    double total_ms;      /* the whole call */
    const sharplight_decision_answer *answers;
    int32_t input_tokens; /* tokens of all prompts (image rows included) */
    uint32_t reserved;
} sharplight_decision_result;

static inline const sharplight_decision_answer *sharplight_decision_answer_at(const sharplight_decision_result *result, size_t index) {
    return (const sharplight_decision_answer *)((const char *)result->answers + index * result->answer_size);
}

/*
 * Answers typed questions about a state on a loaded decision model (task "span-scoring"): the library writes the prompts in the model's
 * format (Clef: one forward pass for all questions; Decision 2.0: one per question), scores them and calibrates the probabilities with
 * the model's temperatures and score biases, as the server's /v1/systemone does. `state` is required (plain text, or JSON with
 * SHARPLIGHT_DECISION_JSON). SHARPLIGHT_ERROR_INVALID_ARGUMENT for an invalid request (the message names the question:
 * "questions.<id>: ..."); SHARPLIGHT_ERROR_MODEL_UNSUPPORTED when the model has no known decision format, or images were given and the
 * format or the model takes none. `options` may be NULL.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_decide(sharplight_model *model, const char *state,
                                                                         const sharplight_decision_question *questions, size_t question_count,
                                                                         const sharplight_decision_options *options,
                                                                         sharplight_decision_result **result, char **error);

/* ---- Time series forecasting (docs/c-api.md, "Time series") ------------------------------------------------------------- */

/* One series: `length` values at a regular interval, oldest first; NAN = a missing value. */
typedef struct sharplight_series {
    const float *values;
    size_t length;
} sharplight_series;

/* A covariate of a joint forecast (models that take covariates: Chronos-2, Moirai): a related series that is not forecast itself, with its
   history and, for known-future covariates (a promotion calendar, a weather forecast), its values over the horizon. */
typedef struct sharplight_covariate {
    const char *name;        /* NULL = "covariate_<i>" */
    const float *history;    /* as long as the series' histories and aligned with them; NAN = missing */
    size_t history_length;
    const float *future;     /* one value per forecast step (NAN = unknown); NULL for a past-only covariate */
    size_t future_length;
} sharplight_covariate;

/* Flags of sharplight_forecast_options. */
enum {
    SHARPLIGHT_FORECAST_SEED = 1u,      /* `seed` is set: sampling models (Chronos T5) are reproducible */
    SHARPLIGHT_FORECAST_AUTO_PATCH = 2u, /* models with several patch sizes (Moirai 1.x) pick the one of the lowest validation loss */
    /* The series are the targets of one multivariate forecast (aligned, of one length) that see each other (models with joint forecasting:
       Chronos-2, Moirai; SHARPLIGHT_ERROR_INVALID_ARGUMENT otherwise). Implied by covariates. Without it every series is forecast on its own. */
    SHARPLIGHT_FORECAST_JOINT = 4u
};

/* Options of sharplight_model_forecast(). Initialize with SHARPLIGHT_FORECAST_OPTIONS_INIT; 0 / NULL = the default. */
typedef struct sharplight_forecast_options {
    uint32_t struct_size;   /* sizeof(sharplight_forecast_options) */
    uint32_t flags;         /* SHARPLIGHT_FORECAST_* */
    sharplight_cancellation *cancellation; /* NULL = not cancellable */
    const float *quantile_levels;          /* levels in (0, 1); NULL = the model's own */
    size_t quantile_level_count;
    const sharplight_covariate *covariates; /* of the joint forecast; NULL = none */
    size_t covariate_count;
    uint64_t seed;          /* with SHARPLIGHT_FORECAST_SEED */
    int32_t horizon;        /* steps to forecast; 0 = the model's default */
    int32_t samples;        /* sample paths of sampling models; 0 = the model's default */
    float temperature;      /* sampling temperature of sampling models (> 0); 0 = the model's default */
    int32_t top_k;          /* sampling models: 0 = the model's default */
    int32_t patch_size;     /* models with several patch sizes; 0 = the model's default (see SHARPLIGHT_FORECAST_AUTO_PATCH) */
    uint32_t reserved;      /* 0 */
} sharplight_forecast_options;

#define SHARPLIGHT_FORECAST_OPTIONS_INIT \
    { (uint32_t)sizeof(sharplight_forecast_options), 0, NULL, NULL, 0, NULL, 0, 0, 0, 0, 0.0f, 0, 0, 0 }

/* The forecast of one series. Read only fields below struct_size. */
typedef struct sharplight_forecast {
    uint32_t struct_size;
    uint32_t horizon;                /* forecast steps */
    size_t quantile_count;
    const float *quantile_levels;    /* quantile_count levels, ascending */
    const float *quantiles;          /* quantile_count * horizon: level q's forecast starts at quantiles + q * horizon */
    const float *mean;               /* horizon: the point forecast (the median for quantile models) */
} sharplight_forecast;

/* The result of sharplight_model_forecast(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_forecast_result {
    uint32_t struct_size;
    uint32_t forecast_size; /* stride of `forecasts`: use sharplight_forecast_at(), never plain indexing */
    size_t count;           /* one per series, in order */
    double total_ms;        /* the whole call */
    const sharplight_forecast *forecasts;
} sharplight_forecast_result;

static inline const sharplight_forecast *sharplight_forecast_at(const sharplight_forecast_result *result, size_t index) {
    return (const sharplight_forecast *)((const char *)result->forecasts + index * result->forecast_size);
}

/*
 * Forecasts `count` series on a loaded time series model (Chronos, Chronos-Bolt, Chronos-2, TimesFM, Moirai; created with task
 * "time-series"; SHARPLIGHT_ERROR_INVALID_STATE when it is not loaded, SHARPLIGHT_ERROR_MODEL_UNSUPPORTED for another kind of model). The
 * series are independent and need not be aligned (batched per model pass where the model can), unless SHARPLIGHT_FORECAST_JOINT or covariates
 * make them one multivariate forecast. Any number of threads may call it at once. `options` may be NULL.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_forecast(sharplight_model *model, const sharplight_series *series, size_t count,
                                                                           const sharplight_forecast_options *options,
                                                                           sharplight_forecast_result **result, char **error);

/* ---- Audio tasks (docs/c-api.md, "Audio tasks", #1489) --------------------------------------------------------------------- */

/*
 * Audio in: `frames` frames of `channels` interleaved float samples (-1..1) at `sample_rate` Hz, copied before the call works on them, as
 * sharplight_model_transcribe() takes them; every model converts to its own rate and channels. Audio out: a sharplight_audio_result.
 */

/* Progress of a long audio request (separation, generation). Valid during the callback only. */
typedef struct sharplight_audio_progress {
    uint32_t struct_size;
    uint32_t reserved;
    uint64_t step;        /* units done: denoising steps, generated code frames, separated segments (0 when the task reports only a fraction) */
    uint64_t total_steps; /* units of the request; 0 = unknown */
    double fraction;      /* 0..1 */
    double elapsed_ms;    /* since the call started */
} sharplight_audio_progress;

/*
 * Receives the progress of a request. Called on the thread that called the request function, one call at a time, never after it returned.
 * It may call sharplight_cancellation_cancel() and the functions callbacks may call (see the top of this header).
 */
typedef void(SHARPLIGHT_CALL *sharplight_audio_progress_callback)(void *user_data, const sharplight_audio_progress *progress);

/* Audio a task produced; one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_audio_result {
    uint32_t struct_size;
    uint32_t channels;
    size_t frames;          /* frames of `channels` interleaved float samples (-1..1) */
    double duration_ms;     /* length of the audio */
    double total_ms;        /* the whole call */
    const float *samples;   /* NULL when there is no audio */
    uint32_t sample_rate;
    uint32_t reserved;
    uint64_t seed;          /* generation: the seed the noise or sampling was drawn from (the requested one, or the one picked); else 0 */
} sharplight_audio_result;

/* -- Voice activity ("voice-activity": Silero VAD, ...) -- */

/* Flags of sharplight_vad_options. */
enum {
    SHARPLIGHT_VAD_NO_PAD = 1u,       /* no padding around segments (speech_pad_ms 0 would mean the default) */
    SHARPLIGHT_VAD_SPLIT_AT_LAST = 2u /* split an overlong segment at its last silence instead of its longest one */
};

/* Options of sharplight_model_detect_voice(). Initialize with SHARPLIGHT_VAD_OPTIONS_INIT; 0 / NULL = the default. */
typedef struct sharplight_vad_options {
    uint32_t struct_size;   /* sizeof(sharplight_vad_options) */
    uint32_t flags;         /* SHARPLIGHT_VAD_* */
    sharplight_cancellation *cancellation; /* NULL = not cancellable */
    float threshold;          /* a frame is speech at this probability or more, 0..1; 0 = 0.5 */
    float negative_threshold; /* inside speech, a frame below this is silence; 0 = max(threshold - 0.15, 0.01) */
    uint32_t min_speech_ms;   /* shorter segments are dropped; 0 = 250 */
    uint32_t max_speech_ms;   /* longer segments are split (at a silence when there is one); 0 = unlimited */
    uint32_t min_silence_ms;  /* silence this long ends a segment; 0 = 100 */
    uint32_t speech_pad_ms;   /* every segment grows by this on both sides; 0 = 30 (SHARPLIGHT_VAD_NO_PAD for none) */
} sharplight_vad_options;

#define SHARPLIGHT_VAD_OPTIONS_INIT { (uint32_t)sizeof(sharplight_vad_options), 0, NULL, 0.0f, 0.0f, 0, 0, 0, 0 }

/* One stretch of speech. Read only fields below struct_size. */
typedef struct sharplight_voice_segment {
    uint32_t struct_size;
    float probability;    /* the mean speech probability of the segment's frames */
    double start_ms;
    double end_ms;
    uint64_t start_frame; /* the first frame of the segment, in frames of the input audio */
    uint64_t end_frame;   /* the frame after its last one */
} sharplight_voice_segment;

/* The result of sharplight_model_detect_voice(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_vad_result {
    uint32_t struct_size;
    uint32_t segment_size;  /* stride of `segments`: use sharplight_voice_segment_at(), never plain indexing */
    size_t segment_count;   /* in time order */
    const sharplight_voice_segment *segments; /* NULL when there is no speech */
    size_t probability_count;   /* the model's frames */
    const float *probabilities; /* the speech probability of every frame; frame i covers [i * frame_ms, (i + 1) * frame_ms) */
    double frame_ms;
    double duration_ms;     /* length of the input audio */
    double total_ms;        /* the whole call */
} sharplight_vad_result;

static inline const sharplight_voice_segment *sharplight_voice_segment_at(const sharplight_vad_result *result, size_t index) {
    return (const sharplight_voice_segment *)((const char *)result->segments + index * result->segment_size);
}

/*
 * Finds the speech in a recording on a loaded voice activity model (created with task "voice-activity"; SHARPLIGHT_ERROR_INVALID_STATE when
 * it is not loaded, SHARPLIGHT_ERROR_MODEL_UNSUPPORTED for another kind of model). Blocks until the whole recording is analyzed. A detector
 * runs one request at a time (calls of several threads wait for each other). `options` may be NULL.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_detect_voice(sharplight_model *model, const float *samples, size_t frames,
                                                                               uint32_t sample_rate, uint32_t channels,
                                                                               const sharplight_vad_options *options,
                                                                               sharplight_vad_result **result, char **error);

/* A streaming voice activity analysis of one audio stream (#2873): audio pushed in pieces of any size as it arrives, the speech probabilities of the
   frames each piece completed coming back. Opaque. Owned by the host: released by sharplight_vad_stream_destroy(). */
typedef struct sharplight_vad_stream sharplight_vad_stream;

/* The result of sharplight_vad_stream_get_info(), filled in by the library: set struct_size to sizeof(sharplight_vad_stream_info) first. */
typedef struct sharplight_vad_stream_info {
    uint32_t struct_size;           /* sizeof(sharplight_vad_stream_info) */
    uint32_t sample_rate;           /* the rate of the mono audio the stream takes */
    uint32_t detector_sample_rate;  /* the detector's own rate; frame_samples count samples at this rate */
    uint32_t frame_samples;         /* the detector's samples one probability covers */
    double frame_ms;                /* the duration one probability covers: probability i covers [i * frame_ms, (i + 1) * frame_ms) from the start */
} sharplight_vad_stream_info;

/*
 * Creates a stream on a loaded voice activity model (SHARPLIGHT_ERROR_INVALID_STATE when it is not loaded, SHARPLIGHT_ERROR_MODEL_UNSUPPORTED for another
 * kind of model). It takes mono audio at `sample_rate` Hz (1000..768000; 0 = the detector's own rate; other rates are resampled on the fly, with a delay
 * of about 1 ms). The state carries over from frame to frame, so the probabilities equal those of sharplight_model_detect_voice() on the same audio,
 * whatever the piece sizes. Several streams of one model may run on different threads (the detector serializes their frames); one stream must not be
 * called from two threads at once (the calls wait for each other). A stream holds no lease: unloading the model invalidates it, and its later calls
 * (except sharplight_vad_stream_destroy()) fail with SHARPLIGHT_ERROR_INVALID_STATE.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_vad_stream_create(sharplight_model *model, uint32_t sample_rate,
                                                                              sharplight_vad_stream **stream, char **error);

/* The stream's rates and frame length. */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_vad_stream_get_info(sharplight_vad_stream *stream, sharplight_vad_stream_info *info,
                                                                                char **error);

/* How many probabilities pushing `samples` more samples returns now (so that the host can size the buffer); the push does not change. */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_vad_stream_frame_count(sharplight_vad_stream *stream, size_t samples, size_t *count,
                                                                                   char **error);

/*
 * Analyzes the next piece of audio on the calling thread: `count` mono float samples at the stream's sample rate (any number, also 0; copied before the
 * call returns). The probabilities of the frames it completed are written to `probabilities` (`*written` of them, in time order; the samples of an
 * incomplete frame wait for the next call). `capacity` floats must hold what sharplight_vad_stream_frame_count() says, else
 * SHARPLIGHT_ERROR_INVALID_ARGUMENT and the stream is unchanged. Nothing is allocated. After a failure other than that, call
 * sharplight_vad_stream_reset().
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_vad_stream_push(sharplight_vad_stream *stream, const float *samples, size_t count,
                                                                            float *probabilities, size_t capacity, size_t *written, char **error);

/*
 * Ends the audio: completes the last, partial frame with zeros (as sharplight_model_detect_voice() does at the end of a recording), writes its
 * probability (`*written`: 0 without a partial frame, 1, or 2 when resampling; a `capacity` of 2 always suffices) and starts the stream over as
 * sharplight_vad_stream_reset() does.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_vad_stream_flush(sharplight_vad_stream *stream, float *probabilities, size_t capacity,
                                                                             size_t *written, char **error);

/* Starts over: clears the detector's state, the context and the buffered samples (the next probability is frame 0 again). */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_vad_stream_reset(sharplight_vad_stream *stream, char **error);

/* Releases the stream; no-op for NULL. Also works after the model was unloaded. */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_vad_stream_destroy(sharplight_vad_stream *stream, char **error);

/* -- Audio embeddings and zero-shot audio classification ("audio-embedding": CLAP) -- */

/* What a model of fixed-length clips (CLAP: 10 s) does with longer audio. */
enum {
    SHARPLIGHT_LONG_AUDIO_FIRST = 0,   /* only the first clip */
    SHARPLIGHT_LONG_AUDIO_AVERAGE = 1, /* every clip, the embeddings averaged */
    SHARPLIGHT_LONG_AUDIO_FUSION = 2   /* the whole recording through the model's feature fusion (fused CLAP models; others: the first clip) */
};

/* Flags of sharplight_audio_embedding_options. */
enum {
    SHARPLIGHT_AUDIO_EMBED_NO_NORMALIZE = 1u /* keep the embeddings' length (they are scaled to unit length by default) */
};

/* Options of sharplight_model_embed_audio() and sharplight_model_embed_audio_text(). Initialize with SHARPLIGHT_AUDIO_EMBEDDING_OPTIONS_INIT. */
typedef struct sharplight_audio_embedding_options {
    uint32_t struct_size;   /* sizeof(sharplight_audio_embedding_options) */
    uint32_t flags;         /* SHARPLIGHT_AUDIO_EMBED_* */
    sharplight_cancellation *cancellation; /* NULL = not cancellable */
    int32_t long_audio;     /* SHARPLIGHT_LONG_AUDIO_* (audio only) */
    uint32_t reserved;      /* 0 */
    const sharplight_output_allocator *output; /* NULL = the large arrays stay in the result (docs/c-api.md, "Output buffers") */
} sharplight_audio_embedding_options;

#define SHARPLIGHT_AUDIO_EMBEDDING_OPTIONS_INIT { (uint32_t)sizeof(sharplight_audio_embedding_options), 0, NULL, 0, 0, NULL }

/*
 * Embeds a recording on a loaded audio embedding model (created with task "audio-embedding"): a sharplight_embedding_result with count 1 and
 * no tokens. Blocks until it is computed; calls of several threads wait for each other. `options` may be NULL.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_embed_audio(sharplight_model *model, const float *samples, size_t frames,
                                                                              uint32_t sample_rate, uint32_t channels,
                                                                              const sharplight_audio_embedding_options *options,
                                                                              sharplight_embedding_result **result, char **error);

/*
 * Embeds `count` texts (UTF-8 captions, "the sound of a dog barking") into the audio embedding space of a loaded audio embedding model, so
 * they compare with sharplight_model_embed_audio()'s vectors: one embedding per text, in order. `options` may be NULL.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_embed_audio_text(sharplight_model *model, const char *const *texts, size_t count,
                                                                                   const sharplight_audio_embedding_options *options,
                                                                                   sharplight_embedding_result **result, char **error);

/* Options of sharplight_model_classify_audio(). Initialize with SHARPLIGHT_AUDIO_CLASSIFICATION_OPTIONS_INIT; 0 / NULL = the default. */
typedef struct sharplight_audio_classification_options {
    uint32_t struct_size;   /* sizeof(sharplight_audio_classification_options) */
    uint32_t flags;         /* 0 */
    sharplight_cancellation *cancellation; /* NULL = not cancellable */
    int32_t top_k;          /* the best k labels; 0 = every label */
    int32_t long_audio;     /* SHARPLIGHT_LONG_AUDIO_* */
} sharplight_audio_classification_options;

#define SHARPLIGHT_AUDIO_CLASSIFICATION_OPTIONS_INIT { (uint32_t)sizeof(sharplight_audio_classification_options), 0, NULL, 0, 0 }

/* The result of sharplight_model_classify_audio(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_audio_classification_result {
    uint32_t struct_size;
    uint32_t label_size;    /* stride of `labels`: use sharplight_audio_label_at(), never plain indexing */
    size_t label_count;
    const sharplight_label_score *labels; /* best first; `index` is the label's position in the call's labels, `logit` the scaled similarity */
    double total_ms;        /* the whole call */
} sharplight_audio_classification_result;

static inline const sharplight_label_score *sharplight_audio_label_at(const sharplight_audio_classification_result *result, size_t index) {
    return (const sharplight_label_score *)((const char *)result->labels + index * result->label_size);
}

/*
 * Scores a recording against `label_count` candidate labels (UTF-8 class prompts, e.g. "a dog barking") on a loaded audio embedding model
 * (zero-shot audio tagging; scores are the softmax over the labels). `options` may be NULL.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_classify_audio(sharplight_model *model, const float *samples, size_t frames,
                                                                                 uint32_t sample_rate, uint32_t channels,
                                                                                 const char *const *labels, size_t label_count,
                                                                                 const sharplight_audio_classification_options *options,
                                                                                 sharplight_audio_classification_result **result, char **error);

/* -- Spoken-language identification ("spoken-language-identification": SpeechBrain's ECAPA VoxLingua107) -- */

/* Options of sharplight_model_identify_language(). Initialize with SHARPLIGHT_LANGUAGE_ID_OPTIONS_INIT; 0 / NULL = the default. */
typedef struct sharplight_language_id_options {
    uint32_t struct_size;   /* sizeof(sharplight_language_id_options) */
    uint32_t flags;         /* 0 */
    sharplight_cancellation *cancellation; /* NULL = not cancellable */
    const char *const *candidates; /* UTF-8 languages the answer may be (codes, BCP-47 locales such as "en-US" or English names, e.g. a
                                      recognizer's languages from sharplight_task_info), reported in this spelling with the probabilities
                                      renormalized over them; unknown ones are left out. NULL = every language of the model */
    size_t candidate_count;
    int32_t top_k;          /* the best k languages; 0 = every language */
    uint32_t reserved;      /* 0 */
} sharplight_language_id_options;

#define SHARPLIGHT_LANGUAGE_ID_OPTIONS_INIT { (uint32_t)sizeof(sharplight_language_id_options), 0, NULL, NULL, 0, 0, 0 }

/*
 * Identifies the spoken language of a recording (any rate and channel count; up to the model's first 30 s are analyzed) on a loaded
 * spoken-language identification model. The result is a sharplight_audio_classification_result: best first, `label` the language (an
 * ISO 639 code such as "en", or the candidate's spelling), `score` its probability, `index` its position in the model's languages
 * (sharplight_task_info.languages), `logit` the model's raw output. Fails with SHARPLIGHT_ERROR_INVALID_ARGUMENT when no candidate is one of
 * the model's languages. `options` may be NULL.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_identify_language(sharplight_model *model, const float *samples, size_t frames,
                                                                                    uint32_t sample_rate, uint32_t channels,
                                                                                    const sharplight_language_id_options *options,
                                                                                    sharplight_audio_classification_result **result, char **error);

/* -- Source separation ("audio-separation": Demucs) -- */

/* Flags of sharplight_separation_options. */
enum {
    SHARPLIGHT_SEPARATION_OVERLAP = 1u /* `overlap` is set (else 0.25) */
};

/* Options of sharplight_model_separate_audio(). Initialize with SHARPLIGHT_SEPARATION_OPTIONS_INIT; 0 / NULL = the default. */
typedef struct sharplight_separation_options {
    uint32_t struct_size;   /* sizeof(sharplight_separation_options) */
    uint32_t flags;         /* SHARPLIGHT_SEPARATION_* */
    sharplight_cancellation *cancellation;          /* NULL = not cancellable */
    sharplight_audio_progress_callback on_progress; /* NULL = no progress; `fraction` after every segment */
    void *user_data;                                /* passed to on_progress */
    float overlap;          /* with SHARPLIGHT_SEPARATION_OVERLAP: the fraction of a segment shared with the next, 0..<1 (cross-faded) */
    uint32_t reserved;      /* 0 */
    const sharplight_output_allocator *output; /* NULL = the large arrays stay in the result (docs/c-api.md, "Output buffers") */
} sharplight_separation_options;

#define SHARPLIGHT_SEPARATION_OPTIONS_INIT { (uint32_t)sizeof(sharplight_separation_options), 0, NULL, NULL, NULL, 0.0f, 0, NULL }

/* One separated stem. Read only fields below struct_size. */
typedef struct sharplight_audio_stem {
    uint32_t struct_size;
    uint32_t channels;
    size_t frames;          /* frames of `channels` interleaved float samples, as long as the mixture */
    const char *name;       /* "drums", "bass", "other", "vocals", ... */
    const float *samples;   /* NULL when there is no audio */
    uint32_t sample_rate;
    uint32_t reserved;
} sharplight_audio_stem;

/* The result of sharplight_model_separate_audio(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_separation_result {
    uint32_t struct_size;
    uint32_t stem_size;     /* stride of `stems`: use sharplight_audio_stem_at(), never plain indexing */
    size_t stem_count;      /* in the model's order */
    const sharplight_audio_stem *stems;
    double total_ms;        /* the whole call */
} sharplight_separation_result;

static inline const sharplight_audio_stem *sharplight_audio_stem_at(const sharplight_separation_result *result, size_t index) {
    return (const sharplight_audio_stem *)((const char *)result->stems + index * result->stem_size);
}

/*
 * Separates a mixture into its stems on a loaded separation model (created with task "audio-separation"); the stems are at the model's rate
 * and channels. Blocks until every segment is separated; calls of several threads wait for each other. `options` may be NULL. Cancelling
 * stops it between segments (SHARPLIGHT_ERROR_CANCELLED, no result).
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_separate_audio(sharplight_model *model, const float *samples, size_t frames,
                                                                                 uint32_t sample_rate, uint32_t channels,
                                                                                 const sharplight_separation_options *options,
                                                                                 sharplight_separation_result **result, char **error);

/* -- Neural audio codecs ("audio-codec": EnCodec, DAC, Mimi, SNAC, ...) -- */

/* Options of sharplight_model_encode_audio() / sharplight_model_decode_audio(). Initialize with SHARPLIGHT_AUDIO_CODEC_OPTIONS_INIT. */
typedef struct sharplight_audio_codec_options {
    uint32_t struct_size;   /* sizeof(sharplight_audio_codec_options) */
    uint32_t flags;         /* 0 */
    sharplight_cancellation *cancellation; /* NULL = not cancellable */
    int32_t codebooks;      /* encode: how many codebooks to keep (the bit rate), clamped to the codec's; 0 = the codec's default. Decode: 0 */
    uint32_t reserved;      /* 0 */
    const sharplight_output_allocator *output; /* NULL = the large arrays stay in the result (docs/c-api.md, "Output buffers") */
} sharplight_audio_codec_options;

#define SHARPLIGHT_AUDIO_CODEC_OPTIONS_INIT { (uint32_t)sizeof(sharplight_audio_codec_options), 0, NULL, 0, 0, NULL }

/*
 * Discrete codes of a codec: one code per codebook per frame. sharplight_model_encode_audio() returns them (one sharplight_free() releases
 * it); a host that has codes of its own fills one for sharplight_model_decode_audio() (struct_size = sizeof, the rest as below).
 */
typedef struct sharplight_audio_codes {
    uint32_t struct_size;
    uint32_t codebooks;     /* residual quantizer stages */
    size_t frames;
    const int32_t *codes;   /* codebooks * frames, codebook-major: codes[codebook * frames + frame], each in [0, codebook_size) */
    size_t scale_count;     /* normalizing codecs (EnCodec 48 kHz): one scale per chunk of the audio; else 0 */
    const float *scales;    /* NULL when scale_count is 0; decoding without them uses scale 1 */
    /* The codec's shape (filled by encode; decode ignores them). */
    double frame_rate;      /* frames per second */
    double total_ms;        /* the whole call */
    uint32_t sample_rate;   /* of the audio the codec takes and returns */
    uint32_t channels;
    uint32_t codebook_count; /* codebooks the codec has */
    uint32_t codebook_size;  /* entries per codebook */
} sharplight_audio_codes;

/*
 * Encodes a recording to codes on a loaded codec (created with task "audio-codec"); the audio is converted to the codec's rate and channels
 * and padded to whole frames. Calls of several threads wait for each other. `options` may be NULL.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_encode_audio(sharplight_model *model, const float *samples, size_t frames,
                                                                               uint32_t sample_rate, uint32_t channels,
                                                                               const sharplight_audio_codec_options *options,
                                                                               sharplight_audio_codes **result, char **error);

/*
 * Decodes codes back to audio at the codec's rate and channels (fewer codebooks than the codec has: lower quality). `codes` is copied.
 * `options` may be NULL.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_decode_audio(sharplight_model *model, const sharplight_audio_codes *codes,
                                                                               const sharplight_audio_codec_options *options,
                                                                               sharplight_audio_result **result, char **error);

/* -- Music generation ("music-generation": MusicGen) -- */

/* Flags of sharplight_music_options. */
enum {
    SHARPLIGHT_MUSIC_SEED = 1u,  /* `seed` is set: sampling is reproducible */
    SHARPLIGHT_MUSIC_GREEDY = 2u /* greedy decoding (deterministic) instead of sampling */
};

/* Options of sharplight_model_generate_music(). Initialize with SHARPLIGHT_MUSIC_OPTIONS_INIT; 0 / NULL = the model's default. */
typedef struct sharplight_music_options {
    uint32_t struct_size;   /* sizeof(sharplight_music_options) */
    uint32_t flags;         /* SHARPLIGHT_MUSIC_* */
    sharplight_cancellation *cancellation;          /* NULL = not cancellable */
    sharplight_audio_progress_callback on_progress; /* NULL = none; as generation goes (step = generated code frames) */
    sharplight_audio_callback on_audio;             /* NULL = none; pieces of audio while it is generated (preview: they differ slightly
                                                       from the result at the window borders) */
    void *user_data;                                /* passed to on_progress and on_audio */
    /* A reference melody (melody models; others refuse it): `melody_frames` frames of `melody_channels` interleaved float samples at
       `melody_sample_rate` Hz (copied; the first 30 s are read). NULL = none. */
    const float *melody_samples;
    size_t melody_frames;
    uint64_t seed;          /* with SHARPLIGHT_MUSIC_SEED */
    uint32_t melody_sample_rate;
    uint32_t melody_channels;
    uint32_t duration_ms;   /* 0 = 10 s (or the model's longest when shorter); more than the model's longest is an error */
    float guidance_scale;   /* classifier-free guidance (1 = off); 0 = the model's default */
    float temperature;      /* 0 = the model's default */
    int32_t top_k;          /* 0 = the model's default; -1 = every code */
    float top_p;            /* 0 = the model's default; 1 = every code */
    uint32_t reserved;      /* 0 */
    const sharplight_output_allocator *output; /* NULL = the large arrays stay in the result (docs/c-api.md, "Output buffers") */
} sharplight_music_options;

#define SHARPLIGHT_MUSIC_OPTIONS_INIT \
    { (uint32_t)sizeof(sharplight_music_options), 0, NULL, NULL, NULL, NULL, NULL, 0, 0, 0, 0, 0, 0.0f, 0.0f, 0, 0.0f, 0, NULL }

/*
 * Generates music for `prompt` (UTF-8: genre, instruments, mood) on a loaded music model (created with task "music-generation"); stereo
 * models give two interleaved channels. Blocks until the audio is complete; one request at a time per model (calls of several threads wait).
 * `options` may be NULL. Cancelling stops it between steps (SHARPLIGHT_ERROR_CANCELLED, no result).
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_generate_music(sharplight_model *model, const char *prompt,
                                                                                 const sharplight_music_options *options,
                                                                                 sharplight_audio_result **result, char **error);

/* -- Audio generation ("audio-generation": latent diffusion, Stable Audio, ACE-Step) -- */

/* Flags of sharplight_audio_generation_options. */
enum {
    SHARPLIGHT_AUDIO_GENERATION_SEED = 1u /* `seed` is set: the noise is reproducible */
};

/* Options of sharplight_model_generate_audio(). Initialize with SHARPLIGHT_AUDIO_GENERATION_OPTIONS_INIT; 0 / NULL = the model's default. */
typedef struct sharplight_audio_generation_options {
    uint32_t struct_size;   /* sizeof(sharplight_audio_generation_options) */
    uint32_t flags;         /* SHARPLIGHT_AUDIO_GENERATION_* */
    sharplight_cancellation *cancellation;          /* NULL = not cancellable */
    sharplight_audio_progress_callback on_progress; /* NULL = none; after every denoising step */
    void *user_data;                                /* passed to on_progress */
    const char *negative_prompt; /* what the audio should not sound like (models that take one); NULL = none */
    const char *lyrics;          /* song lyrics with the model's section tags ("[verse]"), models that sing; NULL = instrumental */
    const char *language;        /* language of the lyrics ("en"); NULL = unknown */
    uint64_t seed;          /* with SHARPLIGHT_AUDIO_GENERATION_SEED */
    uint32_t duration_ms;   /* 0 = 10 s (or the model's longest when shorter); more than the model's longest is an error */
    int32_t steps;          /* denoising steps; 0 = the model's default */
    float guidance_scale;   /* classifier-free guidance (1 = off); 0 = the model's default */
    float shift;            /* timestep schedule shift (models that take one); 0 = the model's default */
    const sharplight_output_allocator *output; /* NULL = the large arrays stay in the result (docs/c-api.md, "Output buffers") */
} sharplight_audio_generation_options;

#define SHARPLIGHT_AUDIO_GENERATION_OPTIONS_INIT \
    { (uint32_t)sizeof(sharplight_audio_generation_options), 0, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, 0, 0.0f, 0.0f, NULL }

/*
 * Generates music or sound for `prompt` (UTF-8) on a loaded audio generation model (created with task "audio-generation"). Blocks until the
 * audio is complete; one request at a time per model (calls of several threads wait). `options` may be NULL. Cancelling stops it between
 * steps (SHARPLIGHT_ERROR_CANCELLED, no result).
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_generate_audio(sharplight_model *model, const char *prompt,
                                                                                 const sharplight_audio_generation_options *options,
                                                                                 sharplight_audio_result **result, char **error);

/* ---- Vision (docs/c-api.md, "Vision") ------------------------------------------------------------------------------------- */

/* Flags of sharplight_vision_options. */
enum {
    SHARPLIGHT_VISION_SCORE_THRESHOLD = 1u,     /* object detection: `score_threshold` is set (else 0.5) */
    SHARPLIGHT_VISION_NO_NORMALIZE = 2u,        /* image / text embeddings: the raw vectors instead of unit length */
    SHARPLIGHT_VISION_NO_MASKS = 4u,            /* object detection: no instance masks (models that predict them) */
    SHARPLIGHT_VISION_CLASS_AGNOSTIC_NMS = 8u,  /* object detection: non-maximum suppression across classes */
    SHARPLIGHT_VISION_MODEL_SIZE = 16u,         /* depth, semantic segmentation: the map at the model's output size, not the image's */
    SHARPLIGHT_VISION_LOGITS = 32u,             /* semantic segmentation: also the class scores (logits) */
    SHARPLIGHT_VISION_SINGLE_MASK = 64u         /* promptable segmentation: one mask instead of several candidates */
};

/*
 * Options of the vision functions; each reads the fields of its task and ignores the others. Initialize with
 * SHARPLIGHT_VISION_OPTIONS_INIT; 0 / NULL = the default.
 */
typedef struct sharplight_vision_options {
    uint32_t struct_size;    /* sizeof(sharplight_vision_options) */
    uint32_t flags;          /* SHARPLIGHT_VISION_* */
    sharplight_cancellation *cancellation; /* NULL = not cancellable */
    const char *mode;        /* OCR: one of the model's modes (e.g. "ocr", "table"); NULL = its default */
    const char *input;       /* OCR: the mode's text input (a question, a region), for modes that take one; NULL = none */
    int32_t top_k;           /* image classification: the best k labels; 0 = 5, -1 = every label */
    int32_t max_detections;  /* object detection: at most this many objects, best first; 0 = 100, -1 = no limit */
    float score_threshold;   /* object detection, with SHARPLIGHT_VISION_SCORE_THRESHOLD: the lowest score kept (0..1) */
    float nms_iou;           /* object detection: non-maximum suppression IoU threshold (0..1); 0 = the model's default */
    int32_t max_tokens;      /* OCR: most tokens of generated text per image or region; 0 = 128 */
    int32_t tile_size;       /* image upscaling: tile edge in input pixels (bounds memory); 0 = 192 */
    int32_t tile_padding;    /* image upscaling: overlap around each tile; 0 = 16, -1 = none */
    uint32_t reserved;       /* 0 */
    const sharplight_output_allocator *output; /* NULL = the large arrays stay in the result (docs/c-api.md, "Output buffers") */
} sharplight_vision_options;

#define SHARPLIGHT_VISION_OPTIONS_INIT { (uint32_t)sizeof(sharplight_vision_options), 0, NULL, NULL, NULL, 0, 0, 0.0f, 0.0f, 0, 0, 0, 0, NULL }

/* The result of sharplight_model_classify_image(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_image_classification_result {
    uint32_t struct_size;
    uint32_t label_size;  /* stride of `labels`: use sharplight_image_label_at(), never plain indexing */
    size_t label_count;
    double total_ms;      /* the whole call */
    const sharplight_label_score *labels; /* best first; NULL when there are none */
} sharplight_image_classification_result;

static inline const sharplight_label_score *sharplight_image_label_at(const sharplight_image_classification_result *result, size_t index) {
    return (const sharplight_label_score *)((const char *)result->labels + index * result->label_size);
}

/*
 * Classifies an image. Without candidates (`candidates` NULL, `candidate_count` 0) on a loaded image classification model (created with task
 * "image-classification": ViT, ResNet, ConvNeXt, ...), scored over the model's labels. With `candidate_count` candidate labels (UTF-8, e.g.
 * "a photo of a cat") on a loaded image embedding model with a text side (task "image-embedding": CLIP, SigLIP): zero-shot classification
 * over the candidates, `index` = the candidate's index. SHARPLIGHT_ERROR_INVALID_STATE when the model is not loaded,
 * SHARPLIGHT_ERROR_MODEL_UNSUPPORTED for another kind of model. Any number of threads may call the vision functions at once (a model runs
 * one request at a time). `options` may be NULL. Cancelling ends it soon (SHARPLIGHT_ERROR_CANCELLED).
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_classify_image(sharplight_model *model, const sharplight_image *image,
                                                                                 const char *const *candidates, size_t candidate_count,
                                                                                 const sharplight_vision_options *options,
                                                                                 sharplight_image_classification_result **result, char **error);

/*
 * Embeds `count` images on a loaded image embedding model (created with task "image-embedding": CLIP, SigLIP, DINOv2, ...), into a
 * sharplight_embedding_result (embedding i belongs to images[i]; total_tokens and token_counts are 0). Unit length unless
 * SHARPLIGHT_VISION_NO_NORMALIZE. `options` may be NULL.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_embed_images(sharplight_model *model, const sharplight_image *const *images,
                                                                               size_t count, const sharplight_vision_options *options,
                                                                               sharplight_embedding_result **result, char **error);

/*
 * Embeds `count` texts (UTF-8) with the text side of a loaded image embedding model (CLIP, SigLIP; SHARPLIGHT_ERROR_MODEL_UNSUPPORTED for
 * image-only models like DINOv2), in the space of its image embeddings: compare them by dot product for text-to-image search.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_embed_image_texts(sharplight_model *model, const char *const *texts, size_t count,
                                                                                    const sharplight_vision_options *options,
                                                                                    sharplight_embedding_result **result, char **error);

/* One object found by sharplight_model_detect_objects(). Read only fields below struct_size. */
typedef struct sharplight_detected_object {
    uint32_t struct_size;
    int32_t class_index;   /* the class's index in the model's label list */
    float score;           /* confidence, 0..1 */
    float x;               /* the box in pixels of the input image: left edge */
    float y;               /* top edge */
    float width;
    float height;
    int32_t reading_order; /* document layout models: the region's place in reading order; -1 = none */
    const char *label;
    sharplight_image mask; /* the instance mask (SHARPLIGHT_PIXEL_GRAY8, 255 inside, input image size), models that predict one; else pixels NULL */
} sharplight_detected_object;

/* The result of sharplight_model_detect_objects(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_detection_result {
    uint32_t struct_size;
    uint32_t object_size; /* stride of `objects`: use sharplight_detected_object_at(), never plain indexing */
    size_t object_count;
    double total_ms;      /* the whole call */
    const sharplight_detected_object *objects; /* best first; NULL when there are none */
} sharplight_detection_result;

static inline const sharplight_detected_object *sharplight_detected_object_at(const sharplight_detection_result *result, size_t index) {
    return (const sharplight_detected_object *)((const char *)result->objects + index * result->object_size);
}

/*
 * Finds the objects in an image on a loaded object detection model (created with task "object-detection": DETR, RT-DETR, YOLOS, layout
 * detectors). `options` may be NULL: scores of 0.5 and up, at most 100 objects, masks when the model predicts them.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_detect_objects(sharplight_model *model, const sharplight_image *image,
                                                                                 const sharplight_vision_options *options,
                                                                                 sharplight_detection_result **result, char **error);

/* The result of sharplight_model_estimate_depth(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_depth_result {
    uint32_t struct_size;
    int32_t width;         /* of the map: the input image's, or the model's output with SHARPLIGHT_VISION_MODEL_SIZE */
    int32_t height;
    float min;             /* the smallest value of the map */
    float max;             /* the largest value */
    uint32_t reserved;
    double total_ms;       /* the whole call */
    const float *values;   /* width * height values, row-major: relative depth / disparity (larger = nearer) or metric depth in
                              meters, as the model predicts */
} sharplight_depth_result;

/* Estimates the depth of every pixel of an image on a loaded depth estimation model (task "depth-estimation": Depth Anything, DPT). */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_estimate_depth(sharplight_model *model, const sharplight_image *image,
                                                                                 const sharplight_vision_options *options,
                                                                                 sharplight_depth_result **result, char **error);

/* One point of a sharplight_segment_prompt, in pixels of the image. A fixed layout (an array element): it never grows. */
typedef struct sharplight_segment_point {
    float x;
    float y;
    int32_t positive;   /* 1 = on the object, 0 = background (not on it) */
    uint32_t reserved;  /* 0 */
} sharplight_segment_point;

/* Flags of sharplight_segment_prompt. */
enum {
    SHARPLIGHT_SEGMENT_BOX = 1u /* box_x1 .. box_y2 hold a box around the object */
};

/* What to segment: points and / or a box (at least one). Initialize with SHARPLIGHT_SEGMENT_PROMPT_INIT. */
typedef struct sharplight_segment_prompt {
    uint32_t struct_size;  /* sizeof(sharplight_segment_prompt) */
    uint32_t flags;        /* SHARPLIGHT_SEGMENT_* */
    const sharplight_segment_point *points; /* point_count points (copied); NULL when there are none */
    size_t point_count;
    float box_x1;          /* with SHARPLIGHT_SEGMENT_BOX: left, top, right, bottom in pixels of the image */
    float box_y1;
    float box_x2;
    float box_y2;
} sharplight_segment_prompt;

#define SHARPLIGHT_SEGMENT_PROMPT_INIT { (uint32_t)sizeof(sharplight_segment_prompt), 0, NULL, 0, 0.0f, 0.0f, 0.0f, 0.0f }

/* One candidate mask of a promptable segmentation. Read only fields below struct_size. */
typedef struct sharplight_segment_mask {
    uint32_t struct_size;
    float score;           /* the model's predicted IoU of the mask, 0..1 */
    uint64_t area;         /* pixels inside the object */
    sharplight_image mask; /* SHARPLIGHT_PIXEL_GRAY8 at the input image's size: 255 inside the object, 0 outside */
} sharplight_segment_mask;

/* The result of sharplight_model_segment_image() and sharplight_segmentation_image_segment(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_segmentation_result {
    uint32_t struct_size;
    uint32_t mask_size;   /* stride of `masks`: use sharplight_segment_mask_at(), never plain indexing */
    size_t mask_count;
    double total_ms;      /* the whole call */
    float object_score;   /* the model's logit that the prompt hits an object at all (above 0: likely) */
    uint32_t reserved;
    const sharplight_segment_mask *masks; /* best (highest score) first */
} sharplight_segmentation_result;

static inline const sharplight_segment_mask *sharplight_segment_mask_at(const sharplight_segmentation_result *result, size_t index) {
    return (const sharplight_segment_mask *)((const char *)result->masks + index * result->mask_size);
}

/*
 * Segments the object a prompt points at on a loaded promptable segmentation model (created with task "image-segmentation": SAM 2). Each
 * call encodes the image again: to prompt one image several times (clicks), encode it once with sharplight_model_encode_image() and
 * segment with sharplight_segmentation_image_segment(). Several candidate masks unless SHARPLIGHT_VISION_SINGLE_MASK.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_segment_image(sharplight_model *model, const sharplight_image *image,
                                                                                const sharplight_segment_prompt *prompt,
                                                                                const sharplight_vision_options *options,
                                                                                sharplight_segmentation_result **result, char **error);

/* An image encoded by a promptable segmentation model (sharplight_model_encode_image()), segmented by any number of prompts. Owned by
   the host: release it with sharplight_segmentation_image_destroy(). */
typedef struct sharplight_segmentation_image sharplight_segmentation_image;

/*
 * Runs the expensive image stage of a loaded promptable segmentation model (task "image-segmentation": SAM 2) once; prompts are then cheap
 * (sharplight_segmentation_image_segment()). Of `options` only `cancellation` is used; may be NULL. The handle holds the encoding (host
 * memory, a few MB for SAM 2), not the model: unloading or destroying the model invalidates it (later calls fail with
 * SHARPLIGHT_ERROR_INVALID_STATE; encode again after a reload). Release it with sharplight_segmentation_image_destroy(), before the engine
 * is destroyed (destroying the engine releases what is left).
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_encode_image(sharplight_model *model, const sharplight_image *image,
                                                                               const sharplight_vision_options *options,
                                                                               sharplight_segmentation_image **encoded, char **error);

/*
 * Segments the object a prompt points at on an encoded image, in pixels of that image; the result is that of sharplight_model_segment_image()
 * for the same image. Several candidate masks unless SHARPLIGHT_VISION_SINGLE_MASK. Calls of several threads on one model wait for each
 * other. SHARPLIGHT_ERROR_INVALID_STATE once the model was unloaded.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_segmentation_image_segment(sharplight_segmentation_image *encoded,
                                                                                       const sharplight_segment_prompt *prompt,
                                                                                       const sharplight_vision_options *options,
                                                                                       sharplight_segmentation_result **result, char **error);

/* The size of the encoded image in pixels (the prompt's coordinate space). SHARPLIGHT_ERROR_INVALID_STATE once the model was unloaded. */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_segmentation_image_size(sharplight_segmentation_image *encoded, int32_t *width,
                                                                                    int32_t *height, char **error);

/* Releases an encoded image (valid or invalidated by an unload); waits for calls using it. NULL is a no-op. */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_segmentation_image_destroy(sharplight_segmentation_image *encoded, char **error);

/* The result of sharplight_model_segment_semantic(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_semantic_result {
    uint32_t struct_size;
    int32_t width;               /* of the class map: the input image's, or the model's output with SHARPLIGHT_VISION_MODEL_SIZE */
    int32_t height;
    int32_t class_count;         /* classes the model scores */
    double total_ms;             /* the whole call */
    const int32_t *classes;      /* width * height class indices, row-major */
    const char *const *class_names; /* class_count names by index (NULL entries for classes without one); NULL when the model has none */
    const float *logits;         /* with SHARPLIGHT_VISION_LOGITS: class_count * logits_height * logits_width class scores at the model's
                                    output size, class-major; else NULL */
    int32_t logits_width;
    int32_t logits_height;
    const float *alpha;          /* matting models (BiRefNet, RMBG): the foreground probability of every pixel, width * height; else NULL */
} sharplight_semantic_result;

/*
 * Labels every pixel of an image with a class on a loaded semantic segmentation model (created with task "image-segmentation-semantic":
 * SegFormer, Mask2Former / OneFormer semantic, matting models).
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_segment_semantic(sharplight_model *model, const sharplight_image *image,
                                                                                   const sharplight_vision_options *options,
                                                                                   sharplight_semantic_result **result, char **error);

/* Flags of sharplight_text_region. */
enum {
    SHARPLIGHT_TEXT_REGION_BOX = 1u,       /* x .. height hold the region's box */
    SHARPLIGHT_TEXT_REGION_CONFIDENCE = 2u /* `confidence` is set */
};

/* One piece of recognized text. Read only fields below struct_size. */
typedef struct sharplight_text_region {
    uint32_t struct_size;
    uint32_t flags;      /* SHARPLIGHT_TEXT_REGION_* */
    float x;             /* the box in pixels of the input image (with SHARPLIGHT_TEXT_REGION_BOX) */
    float y;
    float width;
    float height;
    float confidence;    /* 0..1 (with SHARPLIGHT_TEXT_REGION_CONFIDENCE) */
    uint32_t reserved;
    const char *text;
} sharplight_text_region;

/* The result of sharplight_model_recognize_text(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_text_recognition_result {
    uint32_t struct_size;
    uint32_t region_size; /* stride of `regions`: use sharplight_text_region_at(), never plain indexing */
    size_t region_count;
    double total_ms;      /* the whole call */
    const char *text;     /* all text, in reading order */
    const sharplight_text_region *regions; /* the pieces (lines, words) in reading order; NULL when there are none */
} sharplight_text_recognition_result;

static inline const sharplight_text_region *sharplight_text_region_at(const sharplight_text_recognition_result *result, size_t index) {
    return (const sharplight_text_region *)((const char *)result->regions + index * result->region_size);
}

/* Reads the text in an image on a loaded OCR model (created with task "ocr": PaddleOCR, TrOCR, Florence-2, GOT-OCR, ...). */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_recognize_text(sharplight_model *model, const sharplight_image *image,
                                                                                 const sharplight_vision_options *options,
                                                                                 sharplight_text_recognition_result **result, char **error);

/* The result of sharplight_model_upscale_image(); one sharplight_free() releases it. Read only fields below struct_size. */
typedef struct sharplight_upscale_result {
    uint32_t struct_size;
    int32_t scale;          /* the model's factor: the image is `scale` times the input's width and height */
    double total_ms;        /* the whole call */
    sharplight_image image; /* SHARPLIGHT_PIXEL_RGB8, tightly packed */
} sharplight_upscale_result;

/* Upscales an image on a loaded image upscaling model (created with task "image-upscaling": Real-ESRGAN, SwinIR, Swin2SR). */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_upscale_image(sharplight_model *model, const sharplight_image *image,
                                                                                const sharplight_vision_options *options,
                                                                                sharplight_upscale_result **result, char **error);

#ifdef __cplusplus
}
#endif

#endif /* SHARPLIGHT_H */
