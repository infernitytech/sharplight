/*
 * Sharplight C API. The full contract (threads, ownership, versioning) is in docs/c-api.md.
 *
 * - Every string is UTF-8 and NUL terminated, in both directions.
 * - Everything the API returns through an out parameter, except the engine handle, is one allocation: release it with one
 *   sharplight_free(). Strings and arrays inside a returned struct belong to that allocation. Results of sharplight_version() and
 *   sharplight_status_name() are static and must not be freed.
 * - Functions returning a sharplight_status take an optional `char **error` (may be NULL). It is set to NULL on success and to a
 *   message on failure; release the message with sharplight_free(). Other out parameters are set to NULL on failure.
 * - Every function may be called from any thread, concurrently. Callbacks must not call the API (except sharplight_free(),
 *   sharplight_version(), sharplight_abi_version() and sharplight_status_name()) and must not unwind (panic, throw, longjmp).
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

/* Number of the binary interface this header describes. It changes only when existing binaries would break. */
#define SHARPLIGHT_ABI_VERSION 1u

typedef int32_t sharplight_status;
enum {
    SHARPLIGHT_OK = 0,
    SHARPLIGHT_ERROR_INVALID_ARGUMENT = 1,  /* a NULL, unknown or malformed argument, an unknown device or provider, a stale handle */
    SHARPLIGHT_ERROR_ABI_MISMATCH = 2,      /* the host was built for another SHARPLIGHT_ABI_VERSION */
    SHARPLIGHT_ERROR_INVALID_STATE = 3,     /* not allowed now: called from a callback, or the engine is being destroyed */
    SHARPLIGHT_ERROR_FILE = 4,              /* a file or folder is missing, unreadable or not writable */
    SHARPLIGHT_ERROR_MODEL_UNSUPPORTED = 5, /* the model's format, architecture or weights are not supported, or its file is damaged */
    SHARPLIGHT_ERROR_OUT_OF_MEMORY = 6,     /* the model does not fit, or the device or host is out of memory */
    SHARPLIGHT_ERROR_DEVICE_LOST = 7,       /* the driver lost the device; destroy the engine and create a new one */
    SHARPLIGHT_ERROR_CANCELLED = 8,
    SHARPLIGHT_ERROR_INTERNAL = 9           /* anything else; the message names the cause */
};

typedef int32_t sharplight_log_level;
enum {
    SHARPLIGHT_LOG_DEFAULT = 0, /* SHARPLIGHT_LOG_INFO */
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
    /* Names of the providers to register ("metal", "vulkan", "cpu"); NULL with count 0 = all of them. */
    const char *const *providers;
    size_t provider_count;
    /* NULL = messages go to stderr. With a callback the engine writes nothing to stderr (drivers may). */
    sharplight_log_callback log_callback;
    void *log_user_data;
    sharplight_log_level log_level; /* the lowest level reported */
    uint32_t reserved;              /* 0 */
} sharplight_engine_options;

#define SHARPLIGHT_ENGINE_OPTIONS_INIT \
    {                                  \
        (uint32_t)sizeof(sharplight_engine_options), SHARPLIGHT_ABI_VERSION, NULL, NULL, 0, NULL, NULL, SHARPLIGHT_LOG_DEFAULT, 0 \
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

/* Releases anything the API returned (not engines, not static strings). NULL is allowed. */
SHARPLIGHT_API void SHARPLIGHT_CALL sharplight_free(void *pointer);

/* Creates an engine. Opens no device and loads no model. The options are copied. */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_engine_create(const sharplight_engine_options *options,
                                                                          sharplight_engine **engine, char **error);

/* Waits for the calls running on the engine, then releases it. The log callback is not called after the return. NULL is allowed. */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_engine_destroy(sharplight_engine *engine, char **error);

/* Lists the devices of the engine's available providers, GPUs first. Opens no device. */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_engine_devices(sharplight_engine *engine, sharplight_device_list **devices,
                                                                           char **error);

/*
 * Resolves a device selection: "auto" (or NULL), "gpu", "cpu", a provider name or a device id. "auto" takes the GPU with the most free
 * memory of the best class (discrete before integrated), and the CPU without a GPU; it opens the GPUs it compares. No model is known
 * yet here: loading with "auto" may take another device when the model does not fit.
 */
SHARPLIGHT_API sharplight_status SHARPLIGHT_CALL sharplight_engine_select_device(sharplight_engine *engine, const char *selection,
                                                                                 sharplight_device **device, char **error);

#ifdef __cplusplus
}
#endif

#endif /* SHARPLIGHT_H */
