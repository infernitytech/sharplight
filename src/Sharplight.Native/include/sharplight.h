/*
 * Sharplight C API. The full contract (threads, ownership, versioning) is in docs/c-api.md.
 *
 * - Every string is UTF-8 and NUL terminated, in both directions.
 * - Everything the API returns through an out parameter, except handles (engines, models, cancellations), is one allocation: release it with one
 *   sharplight_free(). Strings and arrays inside a returned struct belong to that allocation. Results of sharplight_version() and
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
 * struct_size; a `reserved` field (always 0) is padding and stands last, or right after struct_size where every other field is 8 bytes wide.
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

/* An engine. Opaque: never dereference it. */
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
    /* Names of the providers to register ("metal", "vulkan", "cuda", "cpu"; "cuda" only in the linux-x64 and win-x64 libraries, with
       NVRTC next to the library); NULL with count 0 = all of them. Registered in that order: "auto" prefers Vulkan over CUDA on NVIDIA
       GPUs, select "cuda:N" for CUDA. */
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

/* A device. Read only fields below struct_size (a newer library may append some). */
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
} sharplight_device;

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

/* The result of sharplight_engine_get_restart_required(). Read only fields below struct_size. */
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

/* A model of an engine: its file and load settings, loaded or not. Opaque. */
typedef struct sharplight_model sharplight_model;

/* Cancels the loads, preparations and requests it is passed to. Opaque; any thread, also from callbacks. */
typedef struct sharplight_cancellation sharplight_cancellation;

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
       "speech-synthesis" (sharplight_model_synthesize_speech). Every other task kind of the engine (docs/c-api.md, "Tasks") loads,
       plans and prepares too; its request functions follow. */
    const char *task;
    const char *device;     /* a device selection (see sharplight_engine_select_device); NULL = "auto" */
    const char *kv_type;    /* KV cache type: "f16", "bf16", "q8_0", ...; NULL = the model's default */
    const char *projector;  /* vision projector file (mmproj); NULL = the one found next to the model, if any */
    int64_t kv_tokens;      /* tokens of the KV pool all slots share; 0 = every slot's full context */
    int32_t context_length; /* tokens per sequence; 0 = 4096 */
    int32_t slots;          /* sequences served at once; fixed at load; 0 = 4 */
    int32_t batch_tokens;   /* prompt tokens per step; 0 = automatic */
    uint32_t reserved;      /* 0 */
} sharplight_model_options;

#define SHARPLIGHT_MODEL_OPTIONS_INIT \
    { (uint32_t)sizeof(sharplight_model_options), 0, NULL, NULL, NULL, NULL, NULL, 0, 0, 0, 0, 0 }

typedef int32_t sharplight_fit_verdict;
enum {
    SHARPLIGHT_FIT_FITS = 0,                 /* fits in the free memory, with the reserve to spare */
    SHARPLIGHT_FIT_FITS_AFTER_UNLOADING = 1, /* fits once other models of the engine are unloaded */
    SHARPLIGHT_FIT_NEEDS_OFFLOAD = 2,        /* fits only with layers on the CPU (SHARPLIGHT_MODEL_CPU_OFFLOAD) */
    SHARPLIGHT_FIT_DOES_NOT_FIT = 3
};

/* The result of sharplight_engine_plan_fit(). Read only fields below struct_size. */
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

/* The result of sharplight_engine_precompile(), summed over the devices of the placement. Read only fields below struct_size. */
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

/* The result of sharplight_model_get_info(). Read only fields below struct_size. */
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
 * compilations of the model (new sessions) add to it. Read only fields below struct_size.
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

/* ---- Chat requests (docs/c-api.md, "Chat requests") ------------------------------------------------------------------------ */

/* One message of a conversation. */
typedef struct sharplight_chat_message {
    const char *role;    /* "system", "user", "assistant" */
    const char *content;
} sharplight_chat_message;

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
    void *user_data;                       /* passed to on_text */
    int32_t max_tokens;       /* generated tokens at most; 0 = 1024; never more than fit into the context */
    float temperature;        /* 0 = greedy; default 1.0 (the model's distribution) */
    float top_p;              /* nucleus; 0 or 1 = off (default) */
    int32_t top_k;            /* 0 = off (default) */
    float min_p;              /* 0 = off (default) */
    float repetition_penalty; /* 0 or 1 = off (default) */
    uint32_t timeout_ms;      /* queue wait plus generation; 0 = no limit. The answer so far comes back with SHARPLIGHT_FINISH_TIMEOUT. */
    uint32_t reserved;        /* 0 */
} sharplight_chat_request;

#define SHARPLIGHT_CHAT_REQUEST_INIT \
    { (uint32_t)sizeof(sharplight_chat_request), 0, NULL, 0, NULL, 0, NULL, NULL, NULL, 0, 1.0f, 1.0f, 0, 0.0f, 1.0f, 0, 0 }

typedef int32_t sharplight_finish_reason;
enum {
    SHARPLIGHT_FINISH_STOP = 0,   /* the model ended its answer */
    SHARPLIGHT_FINISH_LENGTH = 1, /* max_tokens or the context was reached */
    SHARPLIGHT_FINISH_TIMEOUT = 2 /* timeout_ms ran out */
};

/* The result of sharplight_model_chat() and sharplight_model_warm_up(). Read only fields below struct_size. */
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
    uint32_t cached_tokens;    /* of the prompt, served from the prefix cache instead of being computed */
    uint32_t generated_tokens;
    uint32_t reserved;
} sharplight_chat_result;

/*
 * Answers a chat request on a loaded model (SHARPLIGHT_ERROR_INVALID_STATE when it is not loaded: this call does not load it). Blocks
 * until the answer is complete. Any number of threads may call it at once: the model batches the requests over its slots, queues the
 * rest, and reuses the KV of prompt prefixes it has computed before. Cancelling ends the request at once and frees its slot
 * (SHARPLIGHT_ERROR_CANCELLED, no result). A generation that fails (device error, invalid numbers) is an error, never an empty answer.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_chat(sharplight_model *model, const sharplight_chat_request *request,
                                                                       sharplight_chat_result **result, char **error);

/*
 * Prefills the prompt prefix that requests starting with these messages share (e.g. the system message, with the schema's instruction)
 * into the prefix cache, without an answer. Later sharplight_model_chat() calls whose messages start with the same ones, with the same
 * json_schema and flags, reuse it (their cached_tokens). The messages are those before the first user message (or ending with an
 * assistant message); sampling fields, max_tokens and on_text are ignored. The schema's grammar is compiled too.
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

/* A live transcription: audio pushed as it arrives, text coming back while it runs. Opaque. */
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
} sharplight_embedding_options;

#define SHARPLIGHT_EMBEDDING_OPTIONS_INIT { (uint32_t)sizeof(sharplight_embedding_options), 0, NULL, NULL, 0, 0 }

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

/* One piece of synthesized audio; valid during the callback only. */
typedef struct sharplight_audio_chunk {
    uint32_t struct_size;
    uint32_t channels;
    size_t frames;        /* frames of `channels` interleaved float samples (-1..1) */
    double start_ms;      /* from the start of the speech */
    const float *samples;
    uint32_t sample_rate;
    uint32_t reserved;
} sharplight_audio_chunk;

/*
 * Receives the audio of a synthesis as it is generated (the concatenation equals the result's audio). Called on the thread that called
 * sharplight_model_synthesize_speech(), one call at a time, never after it returned. It may call sharplight_cancellation_cancel() and the
 * functions callbacks may call (see the top of this header).
 */
typedef void(SHARPLIGHT_CALL *sharplight_audio_callback)(void *user_data, const sharplight_audio_chunk *chunk);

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
} sharplight_speech_options;

#define SHARPLIGHT_SPEECH_OPTIONS_INIT \
    { (uint32_t)sizeof(sharplight_speech_options), 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, 0, 0, 0, 0.0f, 0 }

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
} sharplight_vision_options;

#define SHARPLIGHT_VISION_OPTIONS_INIT { (uint32_t)sizeof(sharplight_vision_options), 0, NULL, NULL, NULL, 0, 0, 0.0f, 0.0f, 0, 0, 0, 0 }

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

/* The result of sharplight_model_segment_image(); one sharplight_free() releases it. Read only fields below struct_size. */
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
 * call encodes the image again. Several candidate masks unless SHARPLIGHT_VISION_SINGLE_MASK.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_model_segment_image(sharplight_model *model, const sharplight_image *image,
                                                                                const sharplight_segment_prompt *prompt,
                                                                                const sharplight_vision_options *options,
                                                                                sharplight_segmentation_result **result, char **error);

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
