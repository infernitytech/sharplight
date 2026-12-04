/*
 * Smoke test of the C API (src/Sharplight.Native). Usage: smoke STORAGE_ROOT HEADER_GGUF [MODEL [DEVICE]]
 * HEADER_GGUF is a GGUF file without tensor data (plan-fit reads only the description; a load fails). With MODEL, a small GGUF chat
 * model, it is prepared, loaded, cancelled, asked (chat, warm-up, streaming, concurrent requests) and unloaded on DEVICE (default "auto"); needs no GPU.
 * The model's options are context 512, 2 slots, 1024 KV tokens q8_0; SHARPLIGHT_SMOKE_CONTEXT / SHARPLIGHT_SMOKE_KV_TOKENS change the first and
 * the last (a customer's configuration, #684), SHARPLIGHT_SMOKE_NO_PREPARE=1 skips the prepares that complete, so the load is cold.
 * SHARPLIGHT_SMOKE_SMAPS=<prefix> writes the process memory at each step (Linux: /proc/self/smaps; macOS: footprint parts, malloc zones,
 * dirty pages per VM region tag, #809), SHARPLIGHT_SMOKE_SETTLE_MS=<ms> measures the unloaded process again after that long (Metal frees
 * an unloaded model's GPU memory asynchronously, within a few seconds), SHARPLIGHT_SMOKE_IDLE_MS=<ms> measures the process 2 s and <ms>
 * after the first prepare, or with SHARPLIGHT_SMOKE_NO_PREPARE=1 after the load (idle compile workers release their Slang global sessions
 * after SHARPLIGHT_COMPILE_IDLE_MS, #640 / #672; a prepare releases them when it returns).
 * SHARPLIGHT_SMOKE_SPEECH_MODEL=<speech GGUF> with SHARPLIGHT_SMOKE_SPEECH_WAV=<recording> also runs whole-recording (#982) and live
 * transcriptions (#959) on SHARPLIGHT_SMOKE_SPEECH_DEVICE (default auto).
 * Task models (#1485) on SHARPLIGHT_SMOKE_TASK_DEVICE (default auto): SHARPLIGHT_SMOKE_EMBED_MODEL (task "text-embedding"),
 * SHARPLIGHT_SMOKE_RERANK_MODEL ("text-reranking"), SHARPLIGHT_SMOKE_CLASSIFY_MODEL ("text-classification"), SHARPLIGHT_SMOKE_TTS_MODEL
 * ("speech-synthesis", with SHARPLIGHT_SMOKE_TTS_PROJECTOR as its projector and SHARPLIGHT_SMOKE_TTS_VOICE as its voice when set).
 * Vision models (#1487), same device, on SHARPLIGHT_SMOKE_IMAGE (a binary PPM; default a synthetic picture): SHARPLIGHT_SMOKE_IMAGE_CLASSIFY_MODEL
 * ("image-classification"), _IMAGE_EMBED_MODEL ("image-embedding"), _DETECT_MODEL ("object-detection"), _DEPTH_MODEL ("depth-estimation"),
 * _SEGMENT_MODEL ("image-segmentation"), _SEMANTIC_MODEL ("image-segmentation-semantic"), _OCR_MODEL ("ocr"; SHARPLIGHT_SMOKE_OCR_EXPECT
 * must be in its text) and _UPSCALE_MODEL ("image-upscaling").
 */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#elif !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#include <shellapi.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif
#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <malloc/malloc.h>
#endif

#include "sharplight.h"

#define CHECK(condition)                                                            \
    do {                                                                            \
        if (!(condition)) {                                                         \
            fprintf(stderr, "smoke.c:%d: check failed: %s\n", __LINE__, #condition); \
            exit(1);                                                                \
        }                                                                           \
    } while (0)

/* Threads, sleeping and resident memory on Linux, macOS and Windows. */
typedef void *(*thread_body)(void *);
#if defined(_WIN32)
typedef struct thread {
    HANDLE handle;
    thread_body body;
    void *argument;
} thread;

static DWORD WINAPI thread_main(LPVOID self) {
    thread *t = (thread *)self;
    t->body(t->argument);
    return 0;
}

static void thread_start(thread *t, thread_body body, void *argument) {
    t->body = body;
    t->argument = argument;
    t->handle = CreateThread(NULL, 0, thread_main, t, 0, NULL);
    CHECK(t->handle != NULL);
}

static void thread_join(thread *t) {
    CHECK(WaitForSingleObject(t->handle, INFINITE) == WAIT_OBJECT_0);
    CloseHandle(t->handle);
}

static void sleep_ms(unsigned ms) { Sleep(ms); }
#else
typedef struct thread {
    pthread_t handle;
} thread;

static void thread_start(thread *t, thread_body body, void *argument) { CHECK(pthread_create(&t->handle, NULL, body, argument) == 0); }

static void thread_join(thread *t) { CHECK(pthread_join(t->handle, NULL) == 0); }

static void sleep_ms(unsigned ms) {
    struct timespec pause = {(time_t)(ms / 1000), (long)(ms % 1000) * 1000 * 1000};
    nanosleep(&pause, NULL);
}
#endif

static atomic_int messages;
static atomic_int destroyed;
static atomic_int reentry_status;
static sharplight_engine *current;

static void SHARPLIGHT_CALL on_log(void *user_data, sharplight_log_level level, const char *category, const char *message) {
    CHECK(!atomic_load(&destroyed));
    CHECK(strcmp((const char *)user_data, "context") == 0);
    CHECK(level >= SHARPLIGHT_LOG_TRACE && level <= SHARPLIGHT_LOG_ERROR);
    printf("log %d %s: %s\n", (int)level, category, message);
    atomic_fetch_add(&messages, 1);
    if (current != NULL) {
        /* The API refuses calls from callbacks. */
        sharplight_device_list *list = (sharplight_device_list *)1;
        atomic_store(&reentry_status, sharplight_engine_get_devices(current, &list, NULL));
        CHECK(list == NULL);
    }
}

/* The status of a failed call, whose message must be there. */
static void expect(sharplight_status actual, sharplight_status expected, char *error) {
    if (actual != expected) {
        fprintf(stderr, "expected %s, got %s: %s\n", sharplight_status_name(expected), sharplight_status_name(actual), error ? error : "");
        exit(1);
    }
    CHECK((expected == SHARPLIGHT_OK) == (error == NULL));
    if (error != NULL) {
        CHECK(error[0] != 0);
        printf("%s: %s\n", sharplight_status_name(actual), error);
        sharplight_free(error);
    }
}

/* Sequenced: the call sets `error` before it is read. */
#define EXPECT(call, expected)                \
    do {                                      \
        sharplight_status actual = (call);    \
        expect(actual, (expected), error);    \
    } while (0)

static void expect_create(const sharplight_engine_options *options, sharplight_status expected) {
    sharplight_engine *engine = (sharplight_engine *)1;
    char *error = (char *)1;
    sharplight_status status = sharplight_engine_create(options, &engine, &error);
    CHECK(engine == NULL);
    expect(status, expected, error);
}

static void check_device(const sharplight_device *device) {
    CHECK(device->struct_size >= sizeof(sharplight_device));
    CHECK(device->total_memory > 0 && device->free_memory <= device->total_memory);
    printf("%s kind %d '%s' vendor '%s' driver '%s' uuid %s, %llu of %llu MiB free%s, features:", device->id, (int)device->kind,
           device->name, device->vendor, device->driver, device->uuid ? device->uuid : "-",
           (unsigned long long)(device->free_memory >> 20), (unsigned long long)(device->total_memory >> 20),
           device->free_memory_is_exact ? "" : " (estimate)");
    for (uint32_t i = 0; i < device->feature_count; i++) {
        printf(" %s", device->features[i]);
    }
    printf("\n");
}

static void *list_devices(void *engine) {
    for (int i = 0; i < 20; i++) {
        sharplight_device_list *list;
        char *error;
        EXPECT(sharplight_engine_get_devices(engine, &list, &error), SHARPLIGHT_OK);
        CHECK(list->count >= 1);
        sharplight_free(list);
    }
    return NULL;
}

/* Milliseconds of a monotonic clock. */
static double now_ms(void) {
#if defined(_WIN32)
    LARGE_INTEGER counter, frequency;
    QueryPerformanceCounter(&counter);
    QueryPerformanceFrequency(&frequency);
    return (double)counter.QuadPart * 1000.0 / (double)frequency.QuadPart;
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
#endif
}

/* macOS: ", footprint N MiB" (phys_footprint, what Activity Monitor shows: includes the GPU's memory of the process, which
   resident_size counts only where the CPU touched it); "" elsewhere. */
static const char *footprint_text(void) {
    static char text[64];
    text[0] = 0;
#if defined(__APPLE__)
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
        snprintf(text, sizeof(text), ", footprint %llu MiB", (unsigned long long)(info.phys_footprint / (1024 * 1024)));
    }
#endif
    return text;
}

/* macOS: ", malloc in use N MiB of M MiB" (all zones: live bytes / what the allocator holds, freed or not); "" elsewhere. */
static const char *malloc_text(void) {
    static char text[96];
    text[0] = 0;
#if defined(__APPLE__)
    malloc_statistics_t stats;
    malloc_zone_statistics(NULL, &stats);
    snprintf(text, sizeof(text), ", malloc in use %zu MiB of %zu MiB", stats.size_in_use >> 20, stats.size_allocated >> 20);
#endif
    return text;
}

/* A positive integer from the environment, or `fallback`. */
static int env_int(const char *name, int fallback) {
    const char *value = getenv(name);
    return value != NULL && atoi(value) > 0 ? atoi(value) : fallback;
}

/* Resident memory of the process in MiB, or -1. */
static long resident_mib(void) {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS counters;
    if (!K32GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters))) {
        return -1;
    }
    return (long)(counters.WorkingSetSize / (1024 * 1024));
#elif defined(__APPLE__)
    mach_task_basic_info_data_t info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &count) != KERN_SUCCESS) {
        return -1;
    }
    return (long)(info.resident_size / (1024 * 1024));
#else
    FILE *f = fopen("/proc/self/statm", "r");
    long pages = -1, resident = -1;
    if (f == NULL) {
        return -1;
    }
    if (fscanf(f, "%ld %ld", &pages, &resident) != 2) {
        resident = -1;
    }
    fclose(f);
    return resident < 0 ? -1 : resident * sysconf(_SC_PAGESIZE) / (1024 * 1024);
#endif
}

/* SHARPLIGHT_SMOKE_SMAPS=<prefix> (Linux): copies /proc/self/smaps to <prefix>-<label>.txt, to see what stays resident (#681). */
static void dump_smaps(const char *label) {
#if defined(__linux__)
    const char *prefix = getenv("SHARPLIGHT_SMOKE_SMAPS");
    if (prefix == NULL || prefix[0] == '\0') {
        return;
    }
    char path[4096];
    snprintf(path, sizeof(path), "%s-%s.txt", prefix, label);
    FILE *in = fopen("/proc/self/smaps", "r");
    FILE *out = fopen(path, "w");
    if (in != NULL && out != NULL) {
        char buffer[65536];
        size_t n;
        while ((n = fread(buffer, 1, sizeof(buffer), in)) > 0) {
            fwrite(buffer, 1, n, out);
        }
    }
    if (in != NULL) {
        fclose(in);
    }
    if (out != NULL) {
        fclose(out);
    }
#elif defined(__APPLE__)
    /* macOS (#809): the footprint's parts, the malloc zones and the dirty / swapped pages of each VM region tag. */
    const char *prefix = getenv("SHARPLIGHT_SMOKE_SMAPS");
    if (prefix == NULL || prefix[0] == '\0') {
        return;
    }
    char path[4096];
    snprintf(path, sizeof(path), "%s-%s.txt", prefix, label);
    FILE *out = fopen(path, "w");
    if (out == NULL) {
        return;
    }
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
        fprintf(out, "phys_footprint %llu MiB, internal %llu, compressed %llu, external %llu, reusable %llu, purgeable volatile %llu, "
                     "ledger graphics %llu (compressed %llu), media %llu, neural %llu, page size %d\n",
                (unsigned long long)(info.phys_footprint >> 20), (unsigned long long)(info.internal >> 20), (unsigned long long)(info.compressed >> 20),
                (unsigned long long)(info.external >> 20), (unsigned long long)(info.reusable >> 20),
                (unsigned long long)(info.purgeable_volatile_resident >> 20), (unsigned long long)(info.ledger_tag_graphics_footprint >> 20),
                (unsigned long long)(info.ledger_tag_graphics_footprint_compressed >> 20), (unsigned long long)(info.ledger_tag_media_footprint >> 20),
                (unsigned long long)(info.ledger_tag_neural_footprint >> 20), info.page_size);
    }
    vm_address_t *zones;
    unsigned zone_count;
    if (malloc_get_all_zones(mach_task_self(), NULL, &zones, &zone_count) == KERN_SUCCESS) {
        for (unsigned i = 0; i < zone_count; i++) {
            malloc_zone_t *zone = (malloc_zone_t *)zones[i];
            malloc_statistics_t stats;
            malloc_zone_statistics(zone, &stats);
            fprintf(out, "zone %s: %u blocks, in use %zu MiB, allocated %zu MiB, max %zu MiB\n", zone->zone_name ? zone->zone_name : "?",
                    stats.blocks_in_use, stats.size_in_use >> 20, stats.size_allocated >> 20, stats.max_size_in_use >> 20);
        }
    }
    /* Dirty + swapped pages per user tag (vmmap's region types; 1-12 malloc, 30 IOKit, 82 IOAccelerator, ...). */
    uint64_t dirty[256] = {0}, swapped[256] = {0}, resident[256] = {0};
    mach_vm_address_t address = 0;
    for (;;) {
        mach_vm_size_t size = 0;
        natural_t depth = 1;
        vm_region_submap_info_data_64_t region;
        mach_msg_type_number_t region_count = VM_REGION_SUBMAP_INFO_COUNT_64;
        if (mach_vm_region_recurse(mach_task_self(), &address, &size, &depth, (vm_region_recurse_info_t)&region, &region_count) != KERN_SUCCESS) {
            break;
        }
        if (region.is_submap) {
            address += size;
            continue;
        }
        unsigned tag = region.user_tag & 255;
        dirty[tag] += (uint64_t)region.pages_dirtied * (uint64_t)vm_page_size;
        swapped[tag] += (uint64_t)region.pages_swapped_out * (uint64_t)vm_page_size;
        resident[tag] += (uint64_t)region.pages_resident * (uint64_t)vm_page_size;
        address += size;
    }
    for (int tag = 0; tag < 256; tag++) {
        if (dirty[tag] + swapped[tag] >= (1u << 20)) {
            fprintf(out, "tag %d: dirty %llu MiB, swapped %llu MiB, resident %llu MiB\n", tag, (unsigned long long)(dirty[tag] >> 20),
                    (unsigned long long)(swapped[tag] >> 20), (unsigned long long)(resident[tag] >> 20));
        }
    }
    fclose(out);
    /* SHARPLIGHT_SMOKE_PAUSE=<label>: wait here for a debugger / heap(1) until the file <prefix>-go exists. */
    const char *pause = getenv("SHARPLIGHT_SMOKE_PAUSE");
    if (pause != NULL && strcmp(pause, label) == 0) {
        snprintf(path, sizeof(path), "%s-go", prefix);
        fprintf(stdout, "paused at %s (pid %d): touch %s\n", label, (int)getpid(), path);
        fflush(stdout);
        FILE *go;
        while ((go = fopen(path, "r")) == NULL) {
            sleep_ms(200);
        }
        fclose(go);
    }
#else
    (void)label;
#endif
}

/* SHARPLIGHT_SMOKE_IDLE_MS=<ms>: the process right after the step that compiled (`label`), 2 s and <ms> later. Idle compile workers
   release their Slang global sessions after SHARPLIGHT_COMPILE_IDLE_MS (#640); a prepare releases them itself when it returns. macOS
   keeps the freed memory in the footprint unless the process started with MallocSpaceEfficient=1 (#809, #672). */
static void idle_readings(const char *label) {
    int idle_ms = env_int("SHARPLIGHT_SMOKE_IDLE_MS", 0);
    if (idle_ms <= 0) {
        return;
    }
    printf("%s: resident %ld MiB%s%s\n", label, resident_mib(), footprint_text(), malloc_text());
    sleep_ms(2000);
    printf("%s, 2000 ms later: resident %ld MiB%s%s\n", label, resident_mib(), footprint_text(), malloc_text());
    if (idle_ms > 2000) {
        sleep_ms((unsigned)(idle_ms - 2000));
        printf("%s, %d ms later: resident %ld MiB%s%s\n", label, idle_ms, resident_mib(), footprint_text(), malloc_text());
    }
    char idle_label[64];
    snprintf(idle_label, sizeof(idle_label), "%s-idle", label);
    dump_smaps(idle_label);
}

typedef struct progress_log {
    int reports;
    int last_phase;
    int ready;
    int kernel_reports;
    uint64_t kernels_total;
    uint64_t kernels_cached;
    int device_stage_reports;
    int weight_reports;
    int in_call;
    int reentry_status;
    sharplight_cancellation *cancel_at_kernels;
} progress_log;

static void SHARPLIGHT_CALL on_progress(void *user_data, const sharplight_progress *progress) {
    progress_log *log = (progress_log *)user_data;
    CHECK(progress->struct_size >= sizeof(sharplight_progress));
    CHECK(!log->in_call); /* one call at a time */
    log->in_call = 1;
    CHECK(!log->ready); /* READY is the last report */
    CHECK(progress->phase >= SHARPLIGHT_PHASE_READING && progress->phase <= SHARPLIGHT_PHASE_READY);
    CHECK(progress->completed <= progress->total);
    log->reports++;
    log->last_phase = progress->phase;
    if (progress->phase == SHARPLIGHT_PHASE_READY) {
        log->ready = 1;
    } else if (progress->phase == SHARPLIGHT_PHASE_KERNELS) {
        log->kernel_reports++;
        if (progress->completed == progress->total) {
            log->kernels_total += progress->total;
            log->kernels_cached += progress->cached;
        }
        if (log->cancel_at_kernels != NULL) {
            /* Allowed from a callback. */
            CHECK(sharplight_cancellation_cancel(log->cancel_at_kernels, NULL) == SHARPLIGHT_OK);
        }
    } else if (progress->phase == SHARPLIGHT_PHASE_DEVICE_STAGE) {
        log->device_stage_reports++;
    } else if (progress->phase == SHARPLIGHT_PHASE_WEIGHTS) {
        log->weight_reports++;
    }
    if (log->reports == 1) {
        sharplight_cancellation *other;
        log->reentry_status = sharplight_cancellation_create(&other, NULL);
    }
    log->in_call = 0;
}

static sharplight_model_info *get_info(sharplight_model *model) {
    sharplight_model_info *info;
    char *error;
    EXPECT(sharplight_model_get_info(model, &info, &error), SHARPLIGHT_OK);
    CHECK(info->struct_size >= sizeof(sharplight_model_info));
    return info;
}

static void expect_state(sharplight_model *model, sharplight_model_state state) {
    sharplight_model_info *info = get_info(model);
    if (info->state != state) {
        fprintf(stderr, "expected state %d, got %d (%s)\n", (int)state, (int)info->state, info->error ? info->error : "");
        exit(1);
    }
    CHECK((state == SHARPLIGHT_MODEL_FAILED) == (info->error != NULL));
    sharplight_free(info);
}

/* Plan-fit from the start of a file, and the refused model options. */
static void check_plan_fit(sharplight_engine *engine, const char *header, const char *not_a_model) {
    sharplight_model_options options = SHARPLIGHT_MODEL_OPTIONS_INIT;
    sharplight_fit *fit;
    char *error;
    options.path = header;
    options.context_length = 8192;
    options.slots = 2;
    options.kv_tokens = 8192;
    options.kv_type = "q8_0";
    options.device = "cpu";
    EXPECT(sharplight_engine_plan_fit(engine, &options, &fit, &error), SHARPLIGHT_OK);
    CHECK(fit->struct_size >= sizeof(sharplight_fit));
    CHECK(fit->verdict >= SHARPLIGHT_FIT_FITS && fit->verdict <= SHARPLIGHT_FIT_DOES_NOT_FIT);
    CHECK(fit->weight_bytes > 0 && fit->kv_bytes > 0 && fit->required_bytes >= fit->weight_bytes);
    CHECK(fit->total_bytes > 0 && fit->free_bytes <= fit->total_bytes);
    CHECK(strcmp(fit->device_id, "cpu:0") == 0 && fit->device_name != NULL);
    printf("plan-fit %s: verdict %d (loads %d), needs %llu MiB (weights %llu, kv %llu, activations %llu), %llu of %llu MiB free, reserve %llu\n",
           fit->device_id, (int)fit->verdict, fit->loads_as_configured, (unsigned long long)(fit->required_bytes >> 20),
           (unsigned long long)(fit->weight_bytes >> 20), (unsigned long long)(fit->kv_bytes >> 20),
           (unsigned long long)(fit->activation_bytes >> 20), (unsigned long long)(fit->free_bytes >> 20),
           (unsigned long long)(fit->total_bytes >> 20), (unsigned long long)(fit->reserve_bytes >> 20));
    uint64_t q8 = fit->kv_bytes;
    sharplight_free(fit);
    options.kv_type = NULL;
    EXPECT(sharplight_engine_plan_fit(engine, &options, &fit, &error), SHARPLIGHT_OK);
    CHECK(fit->kv_bytes > q8); /* f16 by default */
    sharplight_free(fit);

    EXPECT(sharplight_engine_plan_fit(engine, NULL, &fit, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    CHECK(fit == NULL);
    options.kv_type = "nonsense";
    EXPECT(sharplight_engine_plan_fit(engine, &options, &fit, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    options.kv_type = NULL;
    options.slots = -1;
    EXPECT(sharplight_engine_plan_fit(engine, &options, &fit, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    options.slots = 2;
    options.flags = 1u << 9; /* unknown */
    EXPECT(sharplight_engine_plan_fit(engine, &options, &fit, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    options.flags = SHARPLIGHT_MODEL_CPU_OFFLOAD;
    EXPECT(sharplight_engine_plan_fit(engine, &options, &fit, &error), SHARPLIGHT_OK);
    sharplight_free(fit);
    options.flags = 0;
    options.device = "nothing:9";
    EXPECT(sharplight_engine_plan_fit(engine, &options, &fit, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    options.device = "cpu";
    options.path = "/nonexistent/model.gguf";
    EXPECT(sharplight_engine_plan_fit(engine, &options, &fit, &error), SHARPLIGHT_ERROR_FILE);

    /* A model whose file has no tensor data: created, its load fails, and it says why. */
    sharplight_model *model;
    EXPECT(sharplight_model_create(engine, &options, &model, &error), SHARPLIGHT_ERROR_FILE);
    CHECK(model == NULL);
    options.path = not_a_model;
    EXPECT(sharplight_model_create(engine, &options, &model, &error), SHARPLIGHT_ERROR_MODEL_UNSUPPORTED);
    options.path = header;
    EXPECT(sharplight_model_create(engine, &options, &model, &error), SHARPLIGHT_OK);
    expect_state(model, SHARPLIGHT_MODEL_UNLOADED);
    sharplight_status status = sharplight_model_load(model, NULL, &error);
    CHECK(status != SHARPLIGHT_OK);
    expect(status, status, error);
    expect_state(model, SHARPLIGHT_MODEL_FAILED);
    EXPECT(sharplight_model_destroy(model, &error), SHARPLIGHT_OK);
    EXPECT(sharplight_model_get_info(model, NULL, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    sharplight_model_info *info;
    EXPECT(sharplight_model_get_info(model, &info, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_model_destroy(NULL, &error), SHARPLIGHT_OK);
}

typedef struct load_job {
    sharplight_model *model;
    sharplight_status status;
} load_job;

static void *load_model(void *argument) {
    load_job *job = (load_job *)argument;
    job->status = sharplight_model_load(job->model, NULL, NULL);
    return NULL;
}

/* ---- Chat requests ---- */

static const char *const schema = "{\"type\":\"object\",\"properties\":{\"answer\":{\"type\":\"string\"},\"confidence\":{\"type\":\"integer\"}},"
                                  "\"required\":[\"answer\",\"confidence\"]}";
static const sharplight_chat_message prefix_messages[] = {
    {"system", "You are a terse assistant of a hardware store. Answer every question in one short sentence. Prices are in euros. "
               "The store opens at eight and closes at six, Monday to Saturday. It sells tools, paint, garden supplies and wood."},
};

typedef struct text_log {
    char text[8192];
    size_t length;
    int pieces;
    sharplight_cancellation *cancel_at_first; /* cancelled from the callback */
    sharplight_model *model;                  /* the API is refused from the callback */
    sharplight_status reentry_status;
} text_log;

static void SHARPLIGHT_CALL on_text(void *user_data, const char *text) {
    text_log *log = (text_log *)user_data;
    size_t length = strlen(text);
    CHECK(length > 0 && log->length + length < sizeof(log->text));
    memcpy(log->text + log->length, text, length + 1);
    log->length += length;
    log->pieces++;
    if (log->model != NULL) {
        sharplight_model_info *info = (sharplight_model_info *)1;
        log->reentry_status = sharplight_model_get_info(log->model, &info, NULL);
        CHECK(info == NULL);
    }
    if (log->cancel_at_first != NULL) {
        CHECK(sharplight_cancellation_cancel(log->cancel_at_first, NULL) == SHARPLIGHT_OK);
    }
}

static sharplight_chat_request question(const sharplight_chat_message *messages, size_t count) {
    sharplight_chat_request request = SHARPLIGHT_CHAT_REQUEST_INIT;
    request.messages = messages;
    request.message_count = count;
    request.temperature = 0; /* greedy */
    request.max_tokens = 48;
    return request;
}

static void print_result(const char *what, const sharplight_chat_result *result) {
    printf("%s: finish %d, prompt %u (cached %u), generated %u, queue %.1f ms, prefill %.1f ms, decode %.1f ms, total %.1f ms: %s\n", what,
           (int)result->finish_reason, result->prompt_tokens, result->cached_tokens, result->generated_tokens, result->queue_ms,
           result->prefill_ms, result->decode_ms, result->total_ms, result->text);
}

typedef struct chat_job {
    sharplight_model *model;
    sharplight_chat_request request;
    sharplight_status status;
    sharplight_chat_result *result;
} chat_job;

static void *run_chat(void *argument) {
    chat_job *job = (chat_job *)argument;
    job->status = sharplight_model_chat(job->model, &job->request, &job->result, NULL);
    return NULL;
}

static void check_chat(sharplight_model *model) {
    char *error;
    sharplight_chat_result *result;
    const sharplight_chat_message messages[] = {prefix_messages[0], {"user", "When does the store open on Saturday?"}};

    /* Refused requests. */
    EXPECT(sharplight_model_chat(model, NULL, &result, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    CHECK(result == NULL);
    sharplight_chat_request request = question(messages, 0);
    EXPECT(sharplight_model_chat(model, &request, &result, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    request = question(messages, 2);
    request.temperature = -1;
    EXPECT(sharplight_model_chat(model, &request, &result, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    request = question(messages, 2);
    request.flags = 1u << 9;
    EXPECT(sharplight_model_chat(model, &request, &result, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    request = question(messages, 2);
    request.json_schema = "{\"type\": 17}";
    EXPECT(sharplight_model_chat(model, &request, &result, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    const sharplight_chat_message no_role[] = {{NULL, "Hi"}};
    request = question(no_role, 1);
    EXPECT(sharplight_model_chat(model, &request, &result, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);

    /* Warm-up of the system message with the schema: nothing generated; a second one finds it cached. */
    sharplight_chat_request prefix = question(prefix_messages, 1);
    prefix.json_schema = schema;
    EXPECT(sharplight_model_warm_up(model, &prefix, &result, &error), SHARPLIGHT_OK);
    print_result("warm-up", result);
    CHECK(result->struct_size >= sizeof(sharplight_chat_result) && result->prompt_tokens > 20 && result->generated_tokens == 0);
    CHECK(strcmp(result->text, "") == 0 && result->reasoning == NULL);
    uint32_t prefix_tokens = result->prompt_tokens;
    sharplight_free(result);
    EXPECT(sharplight_model_warm_up(model, &prefix, &result, &error), SHARPLIGHT_OK);
    print_result("warm-up again", result);
    CHECK(result->prompt_tokens == prefix_tokens && result->cached_tokens > 0);
    sharplight_free(result);

    /* A schema answer, streamed; the prefix comes from the cache. */
    text_log streamed = {0};
    request = question(messages, 2);
    request.json_schema = schema;
    request.on_text = on_text;
    request.user_data = &streamed;
    streamed.model = model;
    EXPECT(sharplight_model_chat(model, &request, &result, &error), SHARPLIGHT_OK);
    print_result("chat", result);
    CHECK(result->finish_reason == SHARPLIGHT_FINISH_STOP || result->finish_reason == SHARPLIGHT_FINISH_LENGTH);
    CHECK(result->generated_tokens > 0 && result->prompt_tokens > prefix_tokens && result->cached_tokens > 0);
    CHECK(result->text[0] == '{' && strcmp(result->text, streamed.text) == 0 && streamed.pieces > 0);
    CHECK(streamed.reentry_status == SHARPLIGHT_ERROR_INVALID_STATE);
    CHECK(result->prefill_ms > 0 && result->total_ms >= result->prefill_ms);
    char first[8192];
    snprintf(first, sizeof(first), "%s", result->text);
    sharplight_free(result);

    /* Again (its whole prompt may come from the cache now, whose other row counts may flip a near tie, so the text can differ); without the
       schema hint the answer still matches the schema (the grammar enforces it). */
    request.on_text = NULL;
    EXPECT(sharplight_model_chat(model, &request, &result, &error), SHARPLIGHT_OK);
    print_result("chat again", result);
    CHECK(result->text[0] == '{' && result->cached_tokens >= prefix_tokens);
    printf("same text as the first: %s\n", strcmp(result->text, first) == 0 ? "yes" : "no");
    sharplight_free(result);
    request.flags = SHARPLIGHT_CHAT_NO_SCHEMA_HINT;
    EXPECT(sharplight_model_chat(model, &request, &result, &error), SHARPLIGHT_OK);
    print_result("chat without the hint", result);
    CHECK(result->text[0] == '{');
    sharplight_free(result);

    /* max_tokens ends it; sampled with a seed. */
    request = question(messages, 2);
    request.max_tokens = 3;
    request.temperature = 0.8f;
    request.top_p = 0.9f;
    request.top_k = 40;
    request.flags = SHARPLIGHT_CHAT_SEED;
    request.seed = 42;
    EXPECT(sharplight_model_chat(model, &request, &result, &error), SHARPLIGHT_OK);
    CHECK(result->finish_reason == SHARPLIGHT_FINISH_LENGTH && result->generated_tokens == 3);
    sharplight_free(result);

    /* Cancelled from the text callback, and before it starts. */
    text_log cancelled = {0};
    EXPECT(sharplight_cancellation_create(&cancelled.cancel_at_first, &error), SHARPLIGHT_OK);
    request = question(messages, 2);
    request.max_tokens = 200;
    request.on_text = on_text;
    request.user_data = &cancelled;
    request.cancellation = cancelled.cancel_at_first;
    EXPECT(sharplight_model_chat(model, &request, &result, &error), SHARPLIGHT_ERROR_CANCELLED);
    CHECK(result == NULL && cancelled.pieces >= 1 && cancelled.pieces < 200);
    request.on_text = NULL;
    EXPECT(sharplight_model_chat(model, &request, &result, &error), SHARPLIGHT_ERROR_CANCELLED);
    EXPECT(sharplight_model_warm_up(model, &request, &result, &error), SHARPLIGHT_ERROR_CANCELLED);
    EXPECT(sharplight_cancellation_destroy(cancelled.cancel_at_first, &error), SHARPLIGHT_OK);

    /* Concurrent requests from threads .NET does not know (more than the model's 2 slots: the rest queue). */
    enum { jobs_count = 5 };
    thread threads[jobs_count];
    chat_job jobs[jobs_count];
    for (int i = 0; i < jobs_count; i++) {
        jobs[i] = (chat_job){model, question(messages, 2), -1, NULL};
        jobs[i].request.max_tokens = 16;
        thread_start(&threads[i], run_chat, &jobs[i]);
    }
    for (int i = 0; i < jobs_count; i++) {
        thread_join(&threads[i]);
        CHECK(jobs[i].status == SHARPLIGHT_OK && jobs[i].result->generated_tokens > 0);
        print_result("concurrent", jobs[i].result);
        sharplight_free(jobs[i].result);
    }
}

/* A request running while the model is unloaded is cut off after the drain time. */
static void check_unload_during_chat(sharplight_model *model) {
    char *error;
    const sharplight_chat_message messages[] = {{"user", "Count from one to two hundred, in words."}};
    chat_job job = {model, question(messages, 1), -1, NULL};
    job.request.max_tokens = 400;
    job.request.json_schema = "{\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"minItems\":300}"; /* cannot end early */
    thread runner;
    thread_start(&runner, run_chat, &job);
    sleep_ms(200);
    EXPECT(sharplight_model_unload(model, 0, &error), SHARPLIGHT_OK);
    thread_join(&runner);
    printf("chat during unload: %s\n", sharplight_status_name(job.status));
    if (job.result != NULL) {
        print_result("chat during unload", job.result);
    }
    CHECK(job.status == SHARPLIGHT_ERROR_INVALID_STATE && job.result == NULL);
    sharplight_free(job.result);
    sharplight_chat_result *result;
    job.request.max_tokens = 4;
    EXPECT(sharplight_model_chat(model, &job.request, &result, &error), SHARPLIGHT_ERROR_INVALID_STATE);
}

/* info->path is the absolute path the engine resolved: on Windows with backslashes, while run.sh passes D:/a/... (#700). */
static int same_path(const char *a, const char *b) {
#if defined(_WIN32)
    for (;; a++, b++) {
        char x = *a == '/' ? '\\' : *a, y = *b == '/' ? '\\' : *b;
        if (x >= 'A' && x <= 'Z') x = (char)(x - 'A' + 'a');
        if (y >= 'A' && y <= 'Z') y = (char)(y - 'A' + 'a');
        if (x != y) return 0;
        if (x == 0) return 1;
    }
#else
    return strcmp(a, b) == 0;
#endif
}

static void check_model(sharplight_engine *engine, const char *path, const char *device) {
    sharplight_model_options options = SHARPLIGHT_MODEL_OPTIONS_INIT;
    char *error;
    options.path = path;
    options.device = device;
    options.context_length = env_int("SHARPLIGHT_SMOKE_CONTEXT", 512);
    options.slots = 2;
    options.kv_tokens = env_int("SHARPLIGHT_SMOKE_KV_TOKENS", 1024);
    options.kv_type = "q8_0";
    int no_prepare = env_int("SHARPLIGHT_SMOKE_NO_PREPARE", 0) != 0;
    printf("model options: context %d, %d slots, %lld KV tokens %s%s\n", (int)options.context_length, (int)options.slots, (long long)options.kv_tokens, options.kv_type,
           no_prepare ? ", no prepare" : "");
    printf("resident before: %ld MiB%s\n", resident_mib(), footprint_text());
    dump_smaps("before");

    /* Prepare: cancelled before it starts, cancelled from the progress callback, then twice to the end. */
    sharplight_cancellation *cancellation;
    EXPECT(sharplight_cancellation_create(&cancellation, &error), SHARPLIGHT_OK);
    EXPECT(sharplight_cancellation_cancel(cancellation, &error), SHARPLIGHT_OK);
    sharplight_precompile_options prepare = SHARPLIGHT_PRECOMPILE_OPTIONS_INIT;
    sharplight_precompile_result *result;
    prepare.cancellation = cancellation;
    EXPECT(sharplight_engine_precompile(engine, &options, &prepare, &result, &error), SHARPLIGHT_ERROR_CANCELLED);
    CHECK(result == NULL);
    EXPECT(sharplight_cancellation_destroy(cancellation, &error), SHARPLIGHT_OK);
    prepare.flags = 1u << 7;
    EXPECT(sharplight_engine_precompile(engine, &options, &prepare, &result, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    prepare.flags = SHARPLIGHT_PRECOMPILE_INTO_PACKAGE; /* a GGUF file is no package */
    prepare.cancellation = NULL;
    EXPECT(sharplight_engine_precompile(engine, &options, &prepare, &result, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    prepare.flags = 0;

    progress_log log = {0};
    EXPECT(sharplight_cancellation_create(&log.cancel_at_kernels, &error), SHARPLIGHT_OK);
    prepare.progress = on_progress;
    prepare.progress_user_data = &log;
    prepare.cancellation = log.cancel_at_kernels;
    sharplight_status status = sharplight_engine_precompile(engine, &options, &prepare, &result, &error);
    if (log.kernel_reports > 0) {
        expect(status, SHARPLIGHT_ERROR_CANCELLED, error);
    } else {
        expect(status, SHARPLIGHT_OK, error); /* the CPU: nothing to compile, nothing to cancel */
        sharplight_free(result);
    }
    CHECK(log.reports == 0 || log.reentry_status == SHARPLIGHT_ERROR_INVALID_STATE);
    EXPECT(sharplight_cancellation_destroy(log.cancel_at_kernels, &error), SHARPLIGHT_OK);

    uint64_t prepared_kernels = 0;
    for (int run = 0; run < (no_prepare ? 0 : 2); run++) {
        progress_log prepared = {0};
        prepare.progress_user_data = &prepared;
        prepare.cancellation = NULL;
        EXPECT(sharplight_engine_precompile(engine, &options, &prepare, &result, &error), SHARPLIGHT_OK);
        CHECK(result->struct_size >= sizeof(sharplight_precompile_result) && result->device_count == 1);
        printf("prepare %d on %s: %llu kernels (%llu compiled), %llu device programs (%lld stored already, %llu bytes), %llu ms (kernels %llu, device stage %llu), "
               "%d progress reports, resident %ld MiB%s\n",
               run, result->device_id, (unsigned long long)result->kernels, (unsigned long long)result->kernels_compiled,
               (unsigned long long)result->device_programs, (long long)result->device_programs_reused,
               (unsigned long long)result->device_code_bytes, (unsigned long long)result->duration_ms,
               (unsigned long long)result->kernels_ms, (unsigned long long)result->device_stage_ms, prepared.reports, resident_mib(), footprint_text());
        CHECK(prepared.weight_reports == 0); /* no weights are uploaded */
        prepared_kernels = result->kernels;
        if (run == 1) {
            CHECK(result->kernels_compiled == 0);
            CHECK(result->device_programs_reused < 0 || (uint64_t)result->device_programs_reused == result->device_programs);
        }
        sharplight_free(result);
        dump_smaps(run == 0 ? "prepared" : "prepared-again");
        if (run == 0) {
            idle_readings("prepared");
        }
    }

    /* Load with progress, from three threads at once. */
    sharplight_model *model;
    EXPECT(sharplight_model_create(engine, &options, &model, &error), SHARPLIGHT_OK);
    expect_state(model, SHARPLIGHT_MODEL_UNLOADED);
    const sharplight_chat_message hello[] = {{"user", "Hi"}};
    sharplight_chat_request hi = question(hello, 1);
    sharplight_chat_result *answer;
    EXPECT(sharplight_model_chat(model, &hi, &answer, &error), SHARPLIGHT_ERROR_INVALID_STATE); /* not loaded: no lazy load */
    expect_state(model, SHARPLIGHT_MODEL_UNLOADED);
    progress_log loading = {0};
    sharplight_load_options load = SHARPLIGHT_LOAD_OPTIONS_INIT;
    load.progress = on_progress;
    load.progress_user_data = &loading;
    thread threads[2];
    load_job jobs[2] = {{model, -1}, {model, -1}};
    double load_started = now_ms();
    for (int i = 0; i < 2; i++) {
        thread_start(&threads[i], load_model, &jobs[i]);
    }
    EXPECT(sharplight_model_load(model, &load, &error), SHARPLIGHT_OK);
    double load_ms = now_ms() - load_started;
    for (int i = 0; i < 2; i++) {
        thread_join(&threads[i]);
        CHECK(jobs[i].status == SHARPLIGHT_OK);
    }
    expect_state(model, SHARPLIGHT_MODEL_LOADED);
    if (loading.reports > 0) {
        /* This thread's load ran (the others joined it): its progress ended with READY. */
        CHECK(loading.ready && loading.last_phase == SHARPLIGHT_PHASE_READY);
        /* Everything was prepared (the CPU has no kernels to prepare: its "kernels" are lowered operations). */
        CHECK(no_prepare || prepared_kernels == 0 || loading.kernels_cached == loading.kernels_total);
        printf("load: %.0f ms, %d progress reports, %llu kernels, %llu cached, %d device stage reports, %d weight reports\n", load_ms, loading.reports,
               (unsigned long long)loading.kernels_total, (unsigned long long)loading.kernels_cached, loading.device_stage_reports,
               loading.weight_reports);
    }
    EXPECT(sharplight_model_load(model, NULL, &error), SHARPLIGHT_OK); /* loaded: nothing to do */
    sharplight_model_info *info = get_info(model);
    CHECK(info->resident_bytes > 0 && info->device_id != NULL && same_path(info->path, path));
    printf("loaded on %s: %llu MiB resident (estimated %llu), process resident %ld MiB%s\n", info->device_id,
           (unsigned long long)(info->resident_bytes >> 20), (unsigned long long)(info->estimated_bytes >> 20), resident_mib(), footprint_text());
    sharplight_free(info);
    dump_smaps("loaded");
    if (no_prepare) {
        idle_readings("loaded"); /* the load compiled */
    }
    sharplight_load_statistics *statistics;
    EXPECT(sharplight_model_get_load_statistics(model, NULL, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_model_get_load_statistics(model, &statistics, &error), SHARPLIGHT_OK);
    CHECK(statistics->struct_size >= sizeof(sharplight_load_statistics));
    CHECK(statistics->kernels_from_cache <= statistics->kernels && statistics->pipelines_from_device_code <= statistics->pipelines);
    printf("load statistics: %u device(s), reading %llu ms, compiling %llu ms, device compiling %llu ms, uploading %llu ms; %llu kernels "
           "(%llu from cache), %llu pipelines (%llu from device code, %llu rejected), %llu package entries\n",
           statistics->device_count, (unsigned long long)statistics->reading_ms, (unsigned long long)statistics->compiling_ms,
           (unsigned long long)statistics->device_compiling_ms, (unsigned long long)statistics->uploading_ms,
           (unsigned long long)statistics->kernels, (unsigned long long)statistics->kernels_from_cache,
           (unsigned long long)statistics->pipelines, (unsigned long long)statistics->pipelines_from_device_code,
           (unsigned long long)statistics->rejected_device_code, (unsigned long long)statistics->model_artifact_entries);
    sharplight_free(statistics);

    /* A second model whose load is cancelled before it starts. */
    sharplight_model *other;
    EXPECT(sharplight_model_create(engine, &options, &other, &error), SHARPLIGHT_OK);
    EXPECT(sharplight_cancellation_create(&cancellation, &error), SHARPLIGHT_OK);
    EXPECT(sharplight_cancellation_cancel(cancellation, &error), SHARPLIGHT_OK);
    load.progress = NULL;
    load.cancellation = cancellation;
    EXPECT(sharplight_model_load(other, &load, &error), SHARPLIGHT_ERROR_CANCELLED);
    expect_state(other, SHARPLIGHT_MODEL_UNLOADED);
    EXPECT(sharplight_model_get_load_statistics(other, &statistics, &error), SHARPLIGHT_ERROR_INVALID_STATE); /* not loaded */
    CHECK(statistics == NULL);
    EXPECT(sharplight_cancellation_destroy(cancellation, &error), SHARPLIGHT_OK);
    EXPECT(sharplight_model_destroy(other, &error), SHARPLIGHT_OK);

    check_chat(model);
    check_unload_during_chat(model);
    EXPECT(sharplight_model_load(model, NULL, &error), SHARPLIGHT_OK);

    /* Unload: the memory goes back; the model may load again. */
    EXPECT(sharplight_model_unload(model, 1000, &error), SHARPLIGHT_OK);
    expect_state(model, SHARPLIGHT_MODEL_UNLOADED);
    EXPECT(sharplight_model_unload(model, 0, &error), SHARPLIGHT_OK);
    printf("unloaded: process resident %ld MiB%s\n", resident_mib(), footprint_text());
    dump_smaps("unloaded");
    if (env_int("SHARPLIGHT_SMOKE_SETTLE_MS", 0) > 0) {
        sleep_ms((unsigned)env_int("SHARPLIGHT_SMOKE_SETTLE_MS", 0));
        printf("unloaded, %d ms later: process resident %ld MiB%s\n", env_int("SHARPLIGHT_SMOKE_SETTLE_MS", 0), resident_mib(), footprint_text());
        dump_smaps("unloaded-settled");
    }
    EXPECT(sharplight_model_load(model, NULL, &error), SHARPLIGHT_OK);
    expect_state(model, SHARPLIGHT_MODEL_LOADED);
    /* The engine's destruction unloads and destroys it. */
}

/* ---- Live transcription (#959) ---------------------------------------------------------------------------------------------- */

/* A WAV file (PCM 16-bit or float 32-bit, any rate and channels) as interleaved floats. */
typedef struct wav {
    float *samples;
    size_t frames;
    uint32_t sample_rate;
    uint32_t channels;
} wav;

static uint32_t le32(const unsigned char *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
static uint16_t le16(const unsigned char *p) { return (uint16_t)(p[0] | p[1] << 8); }

static wav read_wav(const char *path) {
    FILE *file = fopen(path, "rb");
    CHECK(file != NULL);
    CHECK(fseek(file, 0, SEEK_END) == 0);
    long size = ftell(file);
    CHECK(size > 44 && fseek(file, 0, SEEK_SET) == 0);
    unsigned char *bytes = malloc((size_t)size);
    CHECK(bytes != NULL && fread(bytes, 1, (size_t)size, file) == (size_t)size);
    fclose(file);
    CHECK(memcmp(bytes, "RIFF", 4) == 0 && memcmp(bytes + 8, "WAVE", 4) == 0);
    wav result = {NULL, 0, 0, 0};
    uint16_t format = 0, bits = 0;
    for (size_t at = 12; at + 8 <= (size_t)size;) {
        uint32_t length = le32(bytes + at + 4);
        const unsigned char *body = bytes + at + 8;
        CHECK(at + 8 + length <= (size_t)size);
        if (memcmp(bytes + at, "fmt ", 4) == 0) {
            format = le16(body);
            result.channels = le16(body + 2);
            result.sample_rate = le32(body + 4);
            bits = le16(body + 14);
            if (format == 0xfffe) {
                format = le16(body + 24); /* WAVE_FORMAT_EXTENSIBLE: the subformat */
            }
        } else if (memcmp(bytes + at, "data", 4) == 0) {
            CHECK(result.channels > 0 && ((format == 1 && bits == 16) || (format == 3 && bits == 32)));
            size_t count = length / (bits / 8);
            result.frames = count / result.channels;
            result.samples = malloc(count * sizeof(float));
            CHECK(result.samples != NULL);
            for (size_t i = 0; i < count; i++) {
                if (format == 1) {
                    result.samples[i] = (float)(int16_t)le16(body + 2 * i) / 32768.0f;
                } else {
                    uint32_t raw = le32(body + 4 * i);
                    memcpy(&result.samples[i], &raw, sizeof(float));
                }
            }
        }
        at += 8 + length + (length & 1);
    }
    free(bytes);
    CHECK(result.samples != NULL);
    return result;
}

typedef struct transcript_log {
    char finals[8192];
    int partials;
    int updates;
    atomic_int pushed_done;
    int finals_before_end; /* final updates while audio was still being pushed */
    sharplight_live_transcription *live; /* for the push the callback must not make */
    atomic_int reentry_status;
    sharplight_cancellation *cancel_after_first; /* cancelled at the first update, from the callback */
} transcript_log;

static void SHARPLIGHT_CALL on_transcript(void *user_data, const sharplight_transcript_update *update) {
    transcript_log *log = user_data;
    CHECK(update->struct_size >= sizeof(sharplight_transcript_update));
    CHECK(update->kind == SHARPLIGHT_TRANSCRIPT_PARTIAL || update->kind == SHARPLIGHT_TRANSCRIPT_FINAL);
    CHECK(update->text != NULL);
    CHECK(update->end_ms >= update->start_ms && update->start_ms >= 0 && update->received_ms >= 0);
    log->updates++;
    if (update->kind == SHARPLIGHT_TRANSCRIPT_FINAL) {
        CHECK(strlen(log->finals) + strlen(update->text) < sizeof(log->finals));
        strcat(log->finals, update->text);
        log->finals_before_end += !atomic_load(&log->pushed_done);
        printf("  final [%.0f-%.0f ms, received %.0f%s%s]: %s\n", update->start_ms, update->end_ms, update->received_ms,
               update->language ? ", " : "", update->language ? update->language : "", update->text);
    } else {
        log->partials++;
        printf("  partial [%.0f-%.0f ms]: %s\n", update->start_ms, update->end_ms, update->text);
    }
    if (log->live != NULL) {
        float silence[16] = {0};
        atomic_store(&log->reentry_status, sharplight_live_transcription_push(log->live, silence, 16, 16000, 1, NULL));
        log->live = NULL;
    }
    if (log->cancel_after_first != NULL) {
        CHECK(sharplight_cancellation_cancel(log->cancel_after_first, NULL) == SHARPLIGHT_OK);
    }
}

/* Pushes the recording in pieces of `piece_ms`, sleeping `pace` times the piece's duration after each (0 = as fast as possible). */
static void push_wav(sharplight_live_transcription *live, const wav *audio, unsigned piece_ms, double pace) {
    char *error;
    size_t piece = (size_t)audio->sample_rate * piece_ms / 1000;
    double slowest = 0;
    for (size_t at = 0; at < audio->frames; at += piece) {
        size_t frames = audio->frames - at < piece ? audio->frames - at : piece;
        double started = now_ms();
        EXPECT(sharplight_live_transcription_push(live, audio->samples + at * audio->channels, frames, audio->sample_rate, audio->channels, &error),
               SHARPLIGHT_OK);
        slowest = now_ms() - started > slowest ? now_ms() - started : slowest;
        if (pace > 0) {
            sleep_ms((unsigned)(piece_ms * pace));
        }
    }
    printf("pushed %zu frames in pieces of %u ms, the slowest push took %.2f ms\n", audio->frames, piece_ms, slowest);
}

/* Checks a whole-recording transcription's result (#982) and returns its text (the caller frees `result`). */
static const char *check_transcription_result(const sharplight_transcription_result *result, const wav *audio) {
    CHECK(result->struct_size >= sizeof(sharplight_transcription_result));
    CHECK(result->segment_size >= sizeof(sharplight_transcription_segment));
    CHECK(result->text != NULL && result->text[0] != 0);
    CHECK(result->segment_count > 0 && result->segments != NULL);
    CHECK(result->wait_ms >= 0 && result->total_ms >= result->wait_ms);
    double length = 1000.0 * audio->frames / audio->sample_rate;
    CHECK(result->duration_ms > 0.9 * length && result->duration_ms < 1.1 * length + 100);
    double start = 0;
    for (size_t i = 0; i < result->segment_count; i++) {
        const sharplight_transcription_segment *segment = sharplight_transcription_segment_at(result, i);
        CHECK(segment->struct_size >= sizeof(sharplight_transcription_segment));
        CHECK(segment->text != NULL);
        CHECK(segment->start_ms >= start && segment->end_ms >= segment->start_ms); /* in time order */
        const char *words = segment->text;
        while (*words == ' ') {
            words++;
        }
        CHECK(strstr(result->text, words) != NULL); /* the text is the segments' texts */
        start = segment->start_ms;
    }
    return result->text;
}

typedef struct transcribe_job {
    sharplight_model *model;
    const wav *audio;
    sharplight_status status;
    sharplight_transcription_result *result;
} transcribe_job;

static void *run_transcribe(void *argument) {
    transcribe_job *job = argument;
    char *error = NULL;
    job->status = sharplight_model_transcribe(job->model, job->audio->samples, job->audio->frames, job->audio->sample_rate, job->audio->channels,
                                              NULL, &job->result, &error);
    if (job->status != SHARPLIGHT_OK) {
        printf("transcribe: %s: %s\n", sharplight_status_name(job->status), error ? error : "");
    }
    sharplight_free(error);
    return NULL;
}

/* Whole recordings (#982): one call, two threads at once (one waits for the other), and a cancelled call. */
static void check_transcribe(sharplight_model *model, const wav *audio) {
    char *error;
    sharplight_transcription_result *result;
    double started = now_ms();
    EXPECT(sharplight_model_transcribe(model, audio->samples, audio->frames, audio->sample_rate, audio->channels, NULL, &result, &error),
           SHARPLIGHT_OK);
    const char *text = check_transcription_result(result, audio);
    printf("transcribed in %.0f ms (%.1f s of audio, %zu segment(s), language %s): %s\n", now_ms() - started, result->duration_ms / 1000,
           result->segment_count, result->language ? result->language : "unknown", text);
    for (size_t i = 0; i < result->segment_count; i++) {
        const sharplight_transcription_segment *segment = sharplight_transcription_segment_at(result, i);
        printf("  segment [%.0f-%.0f ms]: %s\n", segment->start_ms, segment->end_ms, segment->text);
    }
    if (getenv("SHARPLIGHT_SMOKE_SPEECH_EXPECT") != NULL) {
        CHECK(strstr(text, getenv("SHARPLIGHT_SMOKE_SPEECH_EXPECT")) != NULL);
    }

    /* Two threads at once: they run one after the other and give the same text (greedy decoding). */
    transcribe_job jobs[2];
    thread threads[2];
    for (int i = 0; i < 2; i++) {
        jobs[i] = (transcribe_job){model, audio, -1, NULL};
        thread_start(&threads[i], run_transcribe, &jobs[i]);
    }
    for (int i = 0; i < 2; i++) {
        thread_join(&threads[i]);
    }
    for (int i = 0; i < 2; i++) {
        CHECK(jobs[i].status == SHARPLIGHT_OK);
        CHECK(strcmp(check_transcription_result(jobs[i].result, audio), text) == 0);
    }
    double waited = jobs[0].result->wait_ms > jobs[1].result->wait_ms ? jobs[0].result->wait_ms : jobs[1].result->wait_ms;
    printf("two transcriptions at once: %.0f / %.0f ms, the second waited %.0f ms\n", jobs[0].result->total_ms, jobs[1].result->total_ms, waited);
    sharplight_free(jobs[0].result);
    sharplight_free(jobs[1].result);
    sharplight_free(result);

    /* Cancelled before it starts. */
    sharplight_transcription_options options = SHARPLIGHT_TRANSCRIPTION_OPTIONS_INIT;
    options.language = "en";
    EXPECT(sharplight_cancellation_create(&options.cancellation, &error), SHARPLIGHT_OK);
    EXPECT(sharplight_cancellation_cancel(options.cancellation, &error), SHARPLIGHT_OK);
    result = (sharplight_transcription_result *)1;
    EXPECT(sharplight_model_transcribe(model, audio->samples, audio->frames, audio->sample_rate, audio->channels, &options, &result, &error),
           SHARPLIGHT_ERROR_CANCELLED);
    CHECK(result == NULL);
    EXPECT(sharplight_cancellation_destroy(options.cancellation, &error), SHARPLIGHT_OK);
}

/* Arguments and states that need no speech model: an unknown task, a model that is not loaded, missing options, NULL handles. */
static void check_live_arguments(sharplight_engine *engine, const char *header) {
    sharplight_model_options options = SHARPLIGHT_MODEL_OPTIONS_INIT;
    sharplight_model *model = (sharplight_model *)1;
    sharplight_live_transcription *live = (sharplight_live_transcription *)1;
    char *error;
    options.path = header;
    options.task = "no-such-task";
    EXPECT(sharplight_model_create(engine, &options, &model, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    CHECK(model == NULL);
    options.task = "speech-recognition";
    EXPECT(sharplight_model_create(engine, &options, &model, &error), SHARPLIGHT_OK);
    transcript_log log;
    memset(&log, 0, sizeof(log));
    sharplight_live_transcription_options live_options = SHARPLIGHT_LIVE_TRANSCRIPTION_OPTIONS_INIT;
    live_options.on_update = on_transcript;
    live_options.user_data = &log;
    EXPECT(sharplight_live_transcription_start(model, &live_options, &live, &error), SHARPLIGHT_ERROR_INVALID_STATE); /* not loaded */
    CHECK(live == NULL);
    EXPECT(sharplight_live_transcription_start(model, NULL, &live, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_live_transcription_start(model, &live_options, NULL, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    live_options.on_update = NULL;
    EXPECT(sharplight_live_transcription_start(model, &live_options, &live, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    live_options.on_update = on_transcript;
    live_options.flags = 0x80;
    EXPECT(sharplight_live_transcription_start(model, &live_options, &live, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    live_options.flags = 0;
    live_options.update_interval_ms = 5;
    EXPECT(sharplight_live_transcription_start(model, &live_options, &live, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    live_options.update_interval_ms = 0;
    /* Whole-recording transcription (#982): the same checks. */
    float samples[4] = {0};
    sharplight_transcription_result *transcribed = (sharplight_transcription_result *)1;
    sharplight_transcription_options transcribe_options = SHARPLIGHT_TRANSCRIPTION_OPTIONS_INIT;
    EXPECT(sharplight_model_transcribe(model, samples, 4, 16000, 1, NULL, &transcribed, &error), SHARPLIGHT_ERROR_INVALID_STATE); /* not loaded */
    CHECK(transcribed == NULL);
    EXPECT(sharplight_model_transcribe(model, samples, 4, 16000, 1, &transcribe_options, NULL, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_model_transcribe(model, samples, 4, 0, 1, NULL, &transcribed, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_model_transcribe(model, samples, 4, 16000, 0, NULL, &transcribed, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_model_transcribe(model, NULL, 4, 16000, 1, NULL, &transcribed, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_model_transcribe(model, samples, 0, 16000, 1, NULL, &transcribed, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    transcribe_options.flags = 0x80;
    EXPECT(sharplight_model_transcribe(model, samples, 4, 16000, 1, &transcribe_options, &transcribed, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_model_transcribe(NULL, samples, 4, 16000, 1, NULL, &transcribed, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_model_destroy(model, &error), SHARPLIGHT_OK);
    EXPECT(sharplight_live_transcription_push(NULL, samples, 4, 16000, 1, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_live_transcription_push(NULL, samples, 4, 0, 1, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_live_transcription_finish(NULL, &error), SHARPLIGHT_OK);
}

/* Left running when the engine is destroyed: its handle must be stale afterwards. */
static sharplight_live_transcription *abandoned_live;

/*
 * A speech recognition model (SHARPLIGHT_SMOKE_SPEECH_MODEL, a GGUF of transcribe.cpp / whisper.cpp) transcribes a recording
 * (SHARPLIGHT_SMOKE_SPEECH_WAV) whole and pushed live; SHARPLIGHT_SMOKE_SPEECH_EXPECT is a word the transcript must contain,
 * SHARPLIGHT_SMOKE_SPEECH_PACE=<x> sleeps x times each piece's duration (1 = real time).
 */
static void check_live_transcription(sharplight_engine *engine, const char *path, const char *wav_path, const char *device) {
    char *error;
    wav audio = read_wav(wav_path);
    printf("live transcription: %s, %s (%.1f s, %u Hz, %u channels)\n", path, wav_path, (double)audio.frames / audio.sample_rate,
           audio.sample_rate, audio.channels);
    sharplight_model_options options = SHARPLIGHT_MODEL_OPTIONS_INIT;
    options.path = path;
    options.device = device;
    options.task = "speech-recognition";
    sharplight_model *model;
    EXPECT(sharplight_model_create(engine, &options, &model, &error), SHARPLIGHT_OK);
    double started = now_ms();
    EXPECT(sharplight_model_load(model, NULL, &error), SHARPLIGHT_OK);
    printf("speech model loaded in %.0f ms\n", now_ms() - started);

    /* A speech model answers no chat. */
    sharplight_chat_message hello = {"user", "hello"};
    sharplight_chat_request request = SHARPLIGHT_CHAT_REQUEST_INIT;
    request.messages = &hello;
    request.message_count = 1;
    sharplight_chat_result *result;
    EXPECT(sharplight_model_chat(model, &request, &result, &error), SHARPLIGHT_ERROR_MODEL_UNSUPPORTED);

    check_transcribe(model, &audio);

    /* The whole recording, in pieces of 100 ms. */
    transcript_log log;
    memset(&log, 0, sizeof(log));
    sharplight_live_transcription_options live_options = SHARPLIGHT_LIVE_TRANSCRIPTION_OPTIONS_INIT;
    live_options.on_update = on_transcript;
    live_options.user_data = &log;
    live_options.update_interval_ms = 1000;
    sharplight_live_transcription *live, *second;
    EXPECT(sharplight_live_transcription_start(model, &live_options, &live, &error), SHARPLIGHT_OK);
    log.live = live;
    EXPECT(sharplight_live_transcription_start(model, &live_options, &second, &error), SHARPLIGHT_ERROR_INVALID_STATE); /* one at a time */
    sharplight_transcription_result *transcribed;
    EXPECT(sharplight_model_transcribe(model, audio.samples, audio.frames, audio.sample_rate, audio.channels, NULL, &transcribed, &error),
           SHARPLIGHT_ERROR_INVALID_STATE); /* not beside a live transcription */
    const char *pace = getenv("SHARPLIGHT_SMOKE_SPEECH_PACE");
    started = now_ms();
    push_wav(live, &audio, 100, pace ? atof(pace) : 0);
    atomic_store(&log.pushed_done, 1);
    double pushed = now_ms();
    EXPECT(sharplight_live_transcription_finish(live, &error), SHARPLIGHT_OK);
    printf("live transcription: %d updates (%d partial), %d final before the input ended; pushed in %.0f ms, finished %.0f ms later\n",
           log.updates, log.partials, log.finals_before_end, pushed - started, now_ms() - pushed);
    printf("transcript: %s\n", log.finals);
    CHECK(log.updates > 0 && log.finals[0] != 0);
    CHECK(atomic_load(&log.reentry_status) == SHARPLIGHT_ERROR_INVALID_STATE); /* no push from the callback */
    if (getenv("SHARPLIGHT_SMOKE_SPEECH_EXPECT") != NULL) {
        CHECK(strstr(log.finals, getenv("SHARPLIGHT_SMOKE_SPEECH_EXPECT")) != NULL);
    }
    float silence[160] = {0};
    EXPECT(sharplight_live_transcription_push(live, silence, 160, 16000, 1, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT); /* stale */
    EXPECT(sharplight_live_transcription_finish(live, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);

    /* Only final updates; the input ends at once (no audio at all). */
    memset(&log, 0, sizeof(log));
    live_options.flags = SHARPLIGHT_LIVE_NO_PARTIALS;
    EXPECT(sharplight_live_transcription_start(model, &live_options, &live, &error), SHARPLIGHT_OK);
    EXPECT(sharplight_live_transcription_finish(live, &error), SHARPLIGHT_OK);
    CHECK(log.partials == 0 && log.finals[0] == 0);
    live_options.flags = 0;

    /* Cancelled from the callback at the first update: the next push or the finish says so. */
    memset(&log, 0, sizeof(log));
    EXPECT(sharplight_cancellation_create(&log.cancel_after_first, &error), SHARPLIGHT_OK);
    live_options.cancellation = log.cancel_after_first;
    EXPECT(sharplight_live_transcription_start(model, &live_options, &live, &error), SHARPLIGHT_OK);
    push_wav(live, &audio, 500, 0);
    EXPECT(sharplight_live_transcription_finish(live, &error), log.updates > 0 ? SHARPLIGHT_ERROR_CANCELLED : SHARPLIGHT_OK);
    printf("cancelled after %d update(s)\n", log.updates);
    EXPECT(sharplight_cancellation_destroy(log.cancel_after_first, &error), SHARPLIGHT_OK);
    live_options.cancellation = NULL;

    /* Unloading stops it after the drain time; the model can run another one after loading again. */
    memset(&log, 0, sizeof(log));
    EXPECT(sharplight_live_transcription_start(model, &live_options, &live, &error), SHARPLIGHT_OK);
    push_wav(live, &audio, 1000, 0);
    EXPECT(sharplight_model_unload(model, 100, &error), SHARPLIGHT_OK);
    expect_state(model, SHARPLIGHT_MODEL_UNLOADED);
    EXPECT(sharplight_live_transcription_push(live, silence, 160, 16000, 1, &error), SHARPLIGHT_ERROR_INVALID_STATE);
    EXPECT(sharplight_live_transcription_finish(live, &error), SHARPLIGHT_ERROR_INVALID_STATE);
    EXPECT(sharplight_model_load(model, NULL, &error), SHARPLIGHT_OK);

    /* Left running: the engine's destruction ends it. */
    static transcript_log abandoned;
    memset(&abandoned, 0, sizeof(abandoned));
    live_options.user_data = &abandoned;
    EXPECT(sharplight_live_transcription_start(model, &live_options, &abandoned_live, &error), SHARPLIGHT_OK);
    push_wav(abandoned_live, &audio, 1000, 0);
    free(audio.samples);
}

/* ---- Task models (#1485) -------------------------------------------------------------------------------------------------- */

/* Every task function refuses bad arguments, models that are not loaded and models of another task, without a model file. */
static void check_task_arguments(sharplight_engine *engine, const char *header) {
    char *error;
    const char *texts[] = {"one", "two"};
    const char *with_null[] = {"one", NULL};
    sharplight_model_options options = SHARPLIGHT_MODEL_OPTIONS_INIT;
    options.path = header;
    /* Every task kind of the engine is a task of the C API. */
    const char *const tasks[] = {"text-embedding", "text-reranking", "text-classification", "speech-synthesis", "image-generation",
                                 "object-detection", "time-series"};
    for (size_t i = 0; i < sizeof(tasks) / sizeof(tasks[0]); i++) {
        sharplight_model *created;
        options.task = tasks[i];
        EXPECT(sharplight_model_create(engine, &options, &created, &error), SHARPLIGHT_OK);
        EXPECT(sharplight_model_destroy(created, &error), SHARPLIGHT_OK);
    }

    options.task = "text-embedding";
    sharplight_model *model;
    EXPECT(sharplight_model_create(engine, &options, &model, &error), SHARPLIGHT_OK);
    sharplight_embedding_result *embedded = (sharplight_embedding_result *)1;
    sharplight_embedding_options embed_options = SHARPLIGHT_EMBEDDING_OPTIONS_INIT;
    EXPECT(sharplight_model_embed(model, texts, 2, NULL, &embedded, &error), SHARPLIGHT_ERROR_INVALID_STATE); /* not loaded */
    CHECK(embedded == NULL);
    EXPECT(sharplight_model_embed(model, texts, 2, &embed_options, NULL, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_model_embed(model, texts, 0, NULL, &embedded, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_model_embed(model, NULL, 2, NULL, &embedded, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_model_embed(model, with_null, 2, NULL, &embedded, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    embed_options.flags = SHARPLIGHT_EMBED_QUERY | SHARPLIGHT_EMBED_DOCUMENT;
    EXPECT(sharplight_model_embed(model, texts, 2, &embed_options, &embedded, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    embed_options.flags = 0x80;
    EXPECT(sharplight_model_embed(model, texts, 2, &embed_options, &embedded, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    embed_options.flags = 0;
    embed_options.dimensions = -1;
    EXPECT(sharplight_model_embed(model, texts, 2, &embed_options, &embedded, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_model_embed(NULL, texts, 2, NULL, &embedded, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);

    sharplight_rerank_result *ranked = (sharplight_rerank_result *)1;
    sharplight_rerank_options rerank_options = SHARPLIGHT_RERANK_OPTIONS_INIT;
    EXPECT(sharplight_model_rerank(model, "query", texts, 2, NULL, &ranked, &error), SHARPLIGHT_ERROR_INVALID_STATE);
    CHECK(ranked == NULL);
    EXPECT(sharplight_model_rerank(model, NULL, texts, 2, NULL, &ranked, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_model_rerank(model, "query", texts, 0, NULL, &ranked, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    rerank_options.flags = 0x80;
    EXPECT(sharplight_model_rerank(model, "query", texts, 2, &rerank_options, &ranked, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);

    sharplight_classification_result *classified = (sharplight_classification_result *)1;
    sharplight_classification_options classify_options = SHARPLIGHT_CLASSIFICATION_OPTIONS_INIT;
    EXPECT(sharplight_model_classify_text(model, texts, NULL, 2, NULL, &classified, &error), SHARPLIGHT_ERROR_INVALID_STATE);
    CHECK(classified == NULL);
    EXPECT(sharplight_model_classify_text(model, texts, with_null, 2, NULL, &classified, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    classify_options.top_k = -1;
    EXPECT(sharplight_model_classify_text(model, texts, NULL, 2, &classify_options, &classified, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);

    sharplight_speech_result *spoken = (sharplight_speech_result *)1;
    sharplight_speech_options speech_options = SHARPLIGHT_SPEECH_OPTIONS_INIT;
    EXPECT(sharplight_model_synthesize_speech(model, "Hello.", NULL, &spoken, &error), SHARPLIGHT_ERROR_INVALID_STATE);
    CHECK(spoken == NULL);
    EXPECT(sharplight_model_synthesize_speech(model, NULL, NULL, &spoken, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_model_synthesize_speech(model, "  ", NULL, &spoken, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    speech_options.speed = 9.0f;
    EXPECT(sharplight_model_synthesize_speech(model, "Hello.", &speech_options, &spoken, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    speech_options.speed = 0.0f;
    float reference[160] = {0};
    speech_options.voice = "alice";
    speech_options.voice_samples = reference;
    speech_options.voice_frames = 160;
    speech_options.voice_sample_rate = 16000;
    speech_options.voice_channels = 1;
    EXPECT(sharplight_model_synthesize_speech(model, "Hello.", &speech_options, &spoken, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_model_destroy(model, &error), SHARPLIGHT_OK);
}

static sharplight_model *load_task_model(sharplight_engine *engine, const char *path, const char *task, const char *projector) {
    char *error;
    sharplight_model_options options = SHARPLIGHT_MODEL_OPTIONS_INIT;
    options.path = path;
    options.task = task;
    options.projector = projector;
    options.device = getenv("SHARPLIGHT_SMOKE_TASK_DEVICE");
    sharplight_model *model;
    EXPECT(sharplight_model_create(engine, &options, &model, &error), SHARPLIGHT_OK);
    double started = now_ms();
    EXPECT(sharplight_model_load(model, NULL, &error), SHARPLIGHT_OK);
    printf("%s model loaded in %.0f ms: %s\n", task, now_ms() - started, path);

    /* A task model answers no chat. */
    sharplight_chat_message hello = {"user", "hello"};
    sharplight_chat_request request = SHARPLIGHT_CHAT_REQUEST_INIT;
    request.messages = &hello;
    request.message_count = 1;
    sharplight_chat_result *result;
    EXPECT(sharplight_model_chat(model, &request, &result, &error), SHARPLIGHT_ERROR_MODEL_UNSUPPORTED);
    return model;
}

static double cosine(const float *a, const float *b, uint32_t n) {
    double dot = 0, na = 0, nb = 0;
    for (uint32_t i = 0; i < n; i++) {
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
    }
    return dot / (sqrt(na) * sqrt(nb) + 1e-12);
}

static void check_embedding(sharplight_engine *engine, const char *path) {
    char *error;
    sharplight_model *model = load_task_model(engine, path, "text-embedding", NULL);
    const char *texts[] = {"The cat sat on the mat.", "A cat was sitting on a rug.", "Stock markets fell sharply on Monday."};
    sharplight_embedding_result *result;
    EXPECT(sharplight_model_embed(model, texts, 3, NULL, &result, &error), SHARPLIGHT_OK);
    CHECK(result->struct_size == sizeof(sharplight_embedding_result));
    CHECK(result->count == 3 && result->dimensions > 0);
    CHECK(result->total_tokens > 0 && result->token_counts[0] > 0);
    uint32_t n = result->dimensions;
    double close = cosine(result->embeddings, result->embeddings + n, n);
    double far = cosine(result->embeddings, result->embeddings + 2 * n, n);
    printf("embeddings: %u dimensions, %llu tokens, cos(cat, cat) %.3f, cos(cat, stocks) %.3f, %.0f ms\n", n,
           (unsigned long long)result->total_tokens, close, far, result->total_ms);
    CHECK(close > far);
    sharplight_free(result);

    /* As queries, cut to fewer dimensions; more dimensions than the model has is an error. */
    sharplight_embedding_options options = SHARPLIGHT_EMBEDDING_OPTIONS_INIT;
    options.flags = SHARPLIGHT_EMBED_QUERY;
    options.dimensions = (int32_t)(n / 2);
    EXPECT(sharplight_model_embed(model, texts, 1, &options, &result, &error), SHARPLIGHT_OK);
    CHECK(result->count == 1 && result->dimensions == n / 2);
    sharplight_free(result);
    options.dimensions = (int32_t)n + 1;
    EXPECT(sharplight_model_embed(model, texts, 1, &options, &result, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);

    /* Not another task's function. */
    sharplight_speech_result *spoken;
    EXPECT(sharplight_model_synthesize_speech(model, "Hello.", NULL, &spoken, &error), SHARPLIGHT_ERROR_MODEL_UNSUPPORTED);
    EXPECT(sharplight_model_destroy(model, &error), SHARPLIGHT_OK);
}

static void check_rerank(sharplight_engine *engine, const char *path) {
    char *error;
    sharplight_model *model = load_task_model(engine, path, "text-reranking", NULL);
    const char *documents[] = {"Paris is the capital and largest city of France.", "Bananas are rich in potassium."};
    sharplight_rerank_result *result;
    EXPECT(sharplight_model_rerank(model, "What is the capital of France?", documents, 2, NULL, &result, &error), SHARPLIGHT_OK);
    CHECK(result->struct_size == sizeof(sharplight_rerank_result));
    CHECK(result->count == 2 && result->total_tokens > 0);
    printf("rerank: scores %.4f %.4f (logits %.3f %.3f), %.0f ms\n", result->scores[0], result->scores[1], result->logits[0], result->logits[1],
           result->total_ms);
    CHECK(result->scores[0] >= 0 && result->scores[0] <= 1 && result->scores[1] >= 0 && result->scores[1] <= 1);
    CHECK(result->scores[0] > result->scores[1]);
    sharplight_free(result);
    EXPECT(sharplight_model_destroy(model, &error), SHARPLIGHT_OK);
}

static void check_classify(sharplight_engine *engine, const char *path) {
    char *error;
    sharplight_model *model = load_task_model(engine, path, "text-classification", NULL);
    const char *texts[] = {"I love this, it is wonderful!", "This is terrible, I hate it."};
    sharplight_classification_options options = SHARPLIGHT_CLASSIFICATION_OPTIONS_INIT;
    options.top_k = 1;
    sharplight_classification_result *result;
    EXPECT(sharplight_model_classify_text(model, texts, NULL, 2, &options, &result, &error), SHARPLIGHT_OK);
    CHECK(result->struct_size == sizeof(sharplight_classification_result));
    CHECK(result->text_count == 2);
    for (size_t i = 0; i < 2; i++) {
        const sharplight_text_classification *text = sharplight_classification_at(result, i);
        CHECK(text->label_count == 1 && text->token_count > 0);
        const sharplight_label_score *top = sharplight_label_at(text, 0);
        CHECK(top->label != NULL && top->score >= 0 && top->score <= 1);
        printf("classify: \"%s\" -> %s (%.3f)\n", texts[i], top->label, top->score);
    }
    sharplight_free(result);
    EXPECT(sharplight_model_destroy(model, &error), SHARPLIGHT_OK);
}

typedef struct audio_log {
    size_t frames;
    int chunks;
    double next_ms;
} audio_log;

static void SHARPLIGHT_CALL on_audio(void *user_data, const sharplight_audio_chunk *chunk) {
    audio_log *log = (audio_log *)user_data;
    CHECK(chunk->struct_size == sizeof(sharplight_audio_chunk));
    CHECK(chunk->frames > 0 && chunk->samples != NULL && chunk->sample_rate > 0 && chunk->channels > 0);
    CHECK(chunk->start_ms >= log->next_ms - 1 && chunk->start_ms <= log->next_ms + 1);
    log->next_ms = chunk->start_ms + 1000.0 * (double)chunk->frames / chunk->sample_rate;
    log->frames += chunk->frames;
    log->chunks++;
}

static double peak(const float *samples, size_t count) {
    double max = 0;
    for (size_t i = 0; i < count; i++) {
        double value = fabs(samples[i]);
        max = value > max ? value : max;
    }
    return max;
}

static void check_speech(sharplight_engine *engine, const char *path, const char *projector) {
    char *error;
    sharplight_model *model = load_task_model(engine, path, "speech-synthesis", projector);
    const char *text = "Hello from the Sharplight C API.";
    sharplight_speech_options options = SHARPLIGHT_SPEECH_OPTIONS_INIT;
    options.voice = getenv("SHARPLIGHT_SMOKE_TTS_VOICE");
    options.flags = SHARPLIGHT_SPEECH_SEED;
    options.seed = 7;
    sharplight_speech_result *result;
    EXPECT(sharplight_model_synthesize_speech(model, text, &options, &result, &error), SHARPLIGHT_OK);
    CHECK(result->struct_size == sizeof(sharplight_speech_result));
    CHECK(result->frames > 0 && result->sample_rate > 0 && result->channels > 0 && result->samples != NULL);
    double level = peak(result->samples, result->frames * result->channels);
    printf("speech: %.0f ms of audio at %u Hz (peak %.3f, voice %s) in %.0f ms\n", result->duration_ms, result->sample_rate, level,
           result->voice ? result->voice : "-", result->total_ms);
    CHECK(level > 0.01 && level <= 1.5);
    sharplight_free(result);

    /* Streaming: the pieces add up to the result. */
    audio_log log;
    memset(&log, 0, sizeof(log));
    options.on_audio = on_audio;
    options.user_data = &log;
    EXPECT(sharplight_model_synthesize_speech(model, text, &options, &result, &error), SHARPLIGHT_OK);
    printf("speech streamed: %d pieces, %zu frames (result %zu)\n", log.chunks, log.frames, (size_t)result->frames);
    CHECK(log.chunks > 0 && log.frames == result->frames);
    sharplight_free(result);
    EXPECT(sharplight_model_destroy(model, &error), SHARPLIGHT_OK);
}

static void check_tasks(sharplight_engine *engine) {
    if (getenv("SHARPLIGHT_SMOKE_EMBED_MODEL") != NULL) {
        check_embedding(engine, getenv("SHARPLIGHT_SMOKE_EMBED_MODEL"));
    }
    if (getenv("SHARPLIGHT_SMOKE_RERANK_MODEL") != NULL) {
        check_rerank(engine, getenv("SHARPLIGHT_SMOKE_RERANK_MODEL"));
    }
    if (getenv("SHARPLIGHT_SMOKE_CLASSIFY_MODEL") != NULL) {
        check_classify(engine, getenv("SHARPLIGHT_SMOKE_CLASSIFY_MODEL"));
    }
    if (getenv("SHARPLIGHT_SMOKE_TTS_MODEL") != NULL) {
        check_speech(engine, getenv("SHARPLIGHT_SMOKE_TTS_MODEL"), getenv("SHARPLIGHT_SMOKE_TTS_PROJECTOR"));
    }
}

/* ---- Vision (#1487) ------------------------------------------------------------------------------------------------------- */

/* A test image: SHARPLIGHT_SMOKE_IMAGE (a binary PPM, P6, 8 bits) when set, else a synthetic 160 x 120 picture (sky, ground, a red box). */
typedef struct test_image {
    int32_t width;
    int32_t height;
    uint8_t *rgb;
} test_image;

static int ppm_number(FILE *file) {
    int c = fgetc(file);
    while (c == '#' || c == ' ' || c == '\n' || c == '\r' || c == '\t') {
        if (c == '#') {
            while (c != '\n' && c != EOF) {
                c = fgetc(file);
            }
        }
        c = fgetc(file);
    }
    int value = 0;
    while (c >= '0' && c <= '9') {
        value = value * 10 + (c - '0');
        c = fgetc(file);
    }
    return value;
}

static test_image read_test_image(void) {
    test_image image = {160, 120, NULL};
    const char *path = getenv("SHARPLIGHT_SMOKE_IMAGE");
    if (path != NULL) {
        FILE *file = fopen(path, "rb");
        CHECK(file != NULL);
        CHECK(fgetc(file) == 'P' && fgetc(file) == '6');
        image.width = ppm_number(file);
        image.height = ppm_number(file);
        CHECK(ppm_number(file) == 255 && image.width > 0 && image.height > 0);
        size_t size = (size_t)image.width * (size_t)image.height * 3;
        image.rgb = (uint8_t *)malloc(size);
        CHECK(image.rgb != NULL && fread(image.rgb, 1, size, file) == size);
        fclose(file);
        return image;
    }
    image.rgb = (uint8_t *)malloc((size_t)image.width * (size_t)image.height * 3);
    CHECK(image.rgb != NULL);
    for (int32_t y = 0; y < image.height; y++) {
        for (int32_t x = 0; x < image.width; x++) {
            uint8_t *p = image.rgb + ((size_t)y * (size_t)image.width + (size_t)x) * 3;
            int box = x >= 60 && x < 100 && y >= 50 && y < 100;
            p[0] = box ? 220 : (uint8_t)(y < 60 ? 90 : 60);
            p[1] = box ? 30 : (uint8_t)(y < 60 ? 150 : 120 + x / 4);
            p[2] = box ? 40 : (uint8_t)(y < 60 ? 230 : 50);
        }
    }
    return image;
}

static sharplight_image rgb_image(const test_image *image) {
    sharplight_image result = SHARPLIGHT_IMAGE_INIT;
    result.width = image->width;
    result.height = image->height;
    result.pixels = image->rgb;
    return result;
}

/* Every vision function refuses bad arguments and models that are not loaded, without a model file. */
static void check_vision_arguments(sharplight_engine *engine, const char *header) {
    char *error;
    uint8_t pixels[4 * 4 * 4] = {0};
    sharplight_image image = SHARPLIGHT_IMAGE_INIT;
    image.width = 4;
    image.height = 4;
    image.pixels = pixels;
    const sharplight_image *images[] = {&image};
    const char *candidates[] = {"a cat", "a dog"};
    sharplight_model_options model_options = SHARPLIGHT_MODEL_OPTIONS_INIT;
    model_options.path = header;
    const char *const tasks[] = {"image-classification", "image-embedding", "object-detection", "depth-estimation", "image-segmentation",
                                 "image-segmentation-semantic", "ocr", "image-upscaling"};
    for (size_t i = 0; i < sizeof(tasks) / sizeof(tasks[0]); i++) {
        sharplight_model *created;
        model_options.task = tasks[i];
        EXPECT(sharplight_model_create(engine, &model_options, &created, &error), SHARPLIGHT_OK);
        EXPECT(sharplight_model_destroy(created, &error), SHARPLIGHT_OK);
    }

    model_options.task = "image-classification";
    sharplight_model *model;
    EXPECT(sharplight_model_create(engine, &model_options, &model, &error), SHARPLIGHT_OK);
    sharplight_image_classification_result *classified = (sharplight_image_classification_result *)1;
    EXPECT(sharplight_model_classify_image(model, &image, NULL, 0, NULL, &classified, &error), SHARPLIGHT_ERROR_INVALID_STATE); /* not loaded */
    CHECK(classified == NULL);
    EXPECT(sharplight_model_classify_image(model, &image, NULL, 0, NULL, NULL, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_model_classify_image(NULL, &image, NULL, 0, NULL, &classified, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_model_classify_image(model, NULL, NULL, 0, NULL, &classified, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_model_classify_image(model, &image, NULL, 2, NULL, &classified, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_model_classify_image(model, &image, candidates, 0, NULL, &classified, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);

    /* Malformed images. */
    sharplight_image bad = image;
    bad.struct_size = 8;
    EXPECT(sharplight_model_classify_image(model, &bad, NULL, 0, NULL, &classified, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    bad = image;
    bad.width = 0;
    EXPECT(sharplight_model_classify_image(model, &bad, NULL, 0, NULL, &classified, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    bad = image;
    bad.height = 1 << 20;
    EXPECT(sharplight_model_classify_image(model, &bad, NULL, 0, NULL, &classified, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    bad = image;
    bad.format = 9;
    EXPECT(sharplight_model_classify_image(model, &bad, NULL, 0, NULL, &classified, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    bad = image;
    bad.stride = 11; /* less than 4 * 3 */
    EXPECT(sharplight_model_classify_image(model, &bad, NULL, 0, NULL, &classified, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    bad = image;
    bad.pixels = NULL;
    EXPECT(sharplight_model_classify_image(model, &bad, NULL, 0, NULL, &classified, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    bad = image;
    bad.reserved = 1;
    EXPECT(sharplight_model_classify_image(model, &bad, NULL, 0, NULL, &classified, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);

    /* Malformed options. */
    sharplight_vision_options options = SHARPLIGHT_VISION_OPTIONS_INIT;
    options.flags = 0x1000;
    EXPECT(sharplight_model_classify_image(model, &image, NULL, 0, &options, &classified, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    options.flags = 0;
    options.reserved = 1;
    EXPECT(sharplight_model_classify_image(model, &image, NULL, 0, &options, &classified, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    options.reserved = 0;
    options.top_k = -2;
    EXPECT(sharplight_model_classify_image(model, &image, NULL, 0, &options, &classified, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    options.top_k = 0;

    sharplight_embedding_result *embedded = (sharplight_embedding_result *)1;
    EXPECT(sharplight_model_embed_images(model, images, 1, NULL, &embedded, &error), SHARPLIGHT_ERROR_INVALID_STATE);
    CHECK(embedded == NULL);
    EXPECT(sharplight_model_embed_images(model, images, 0, NULL, &embedded, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_model_embed_images(model, NULL, 1, NULL, &embedded, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_model_embed_image_texts(model, candidates, 2, NULL, &embedded, &error), SHARPLIGHT_ERROR_INVALID_STATE);
    EXPECT(sharplight_model_embed_image_texts(model, candidates, 0, NULL, &embedded, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);

    sharplight_detection_result *detected = (sharplight_detection_result *)1;
    EXPECT(sharplight_model_detect_objects(model, &image, NULL, &detected, &error), SHARPLIGHT_ERROR_INVALID_STATE);
    CHECK(detected == NULL);
    options.flags = SHARPLIGHT_VISION_SCORE_THRESHOLD;
    options.score_threshold = 1.5f;
    EXPECT(sharplight_model_detect_objects(model, &image, &options, &detected, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    options.flags = 0;
    options.score_threshold = 0;
    options.max_detections = -2;
    EXPECT(sharplight_model_detect_objects(model, &image, &options, &detected, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    options.max_detections = 0;
    options.nms_iou = -0.5f;
    EXPECT(sharplight_model_detect_objects(model, &image, &options, &detected, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    options.nms_iou = 0;

    sharplight_depth_result *depth = (sharplight_depth_result *)1;
    EXPECT(sharplight_model_estimate_depth(model, &image, NULL, &depth, &error), SHARPLIGHT_ERROR_INVALID_STATE);
    CHECK(depth == NULL);

    sharplight_segmentation_result *segmented = (sharplight_segmentation_result *)1;
    sharplight_segment_point point = {2.0f, 2.0f, 1, 0};
    sharplight_segment_prompt prompt = SHARPLIGHT_SEGMENT_PROMPT_INIT;
    prompt.points = &point;
    prompt.point_count = 1;
    EXPECT(sharplight_model_segment_image(model, &image, &prompt, NULL, &segmented, &error), SHARPLIGHT_ERROR_INVALID_STATE);
    CHECK(segmented == NULL);
    EXPECT(sharplight_model_segment_image(model, &image, NULL, NULL, &segmented, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    sharplight_segment_prompt empty = SHARPLIGHT_SEGMENT_PROMPT_INIT;
    EXPECT(sharplight_model_segment_image(model, &image, &empty, NULL, &segmented, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    empty.flags = SHARPLIGHT_SEGMENT_BOX; /* an empty box */
    EXPECT(sharplight_model_segment_image(model, &image, &empty, NULL, &segmented, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    point.positive = 2;
    EXPECT(sharplight_model_segment_image(model, &image, &prompt, NULL, &segmented, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    point.positive = 1;
    prompt.points = NULL;
    EXPECT(sharplight_model_segment_image(model, &image, &prompt, NULL, &segmented, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);

    sharplight_semantic_result *semantic = (sharplight_semantic_result *)1;
    EXPECT(sharplight_model_segment_semantic(model, &image, NULL, &semantic, &error), SHARPLIGHT_ERROR_INVALID_STATE);
    CHECK(semantic == NULL);

    sharplight_text_recognition_result *recognized = (sharplight_text_recognition_result *)1;
    EXPECT(sharplight_model_recognize_text(model, &image, NULL, &recognized, &error), SHARPLIGHT_ERROR_INVALID_STATE);
    CHECK(recognized == NULL);
    options.max_tokens = -1;
    EXPECT(sharplight_model_recognize_text(model, &image, &options, &recognized, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    options.max_tokens = 0;

    sharplight_upscale_result *upscaled = (sharplight_upscale_result *)1;
    EXPECT(sharplight_model_upscale_image(model, &image, NULL, &upscaled, &error), SHARPLIGHT_ERROR_INVALID_STATE);
    CHECK(upscaled == NULL);
    options.tile_padding = -2;
    EXPECT(sharplight_model_upscale_image(model, &image, &options, &upscaled, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_model_destroy(model, &error), SHARPLIGHT_OK);
}

/* The image as BGRA with padded rows: classifies exactly like the RGB original (the conversion is lossless). */
static uint8_t *bgra_copy(const test_image *image, int32_t stride) {
    uint8_t *bgra = (uint8_t *)calloc((size_t)stride * (size_t)image->height, 1);
    CHECK(bgra != NULL);
    for (int32_t y = 0; y < image->height; y++) {
        for (int32_t x = 0; x < image->width; x++) {
            const uint8_t *s = image->rgb + ((size_t)y * (size_t)image->width + (size_t)x) * 3;
            uint8_t *d = bgra + (size_t)y * (size_t)stride + (size_t)x * 4;
            d[0] = s[2];
            d[1] = s[1];
            d[2] = s[0];
            d[3] = 255;
        }
    }
    return bgra;
}

static void check_image_classification(sharplight_engine *engine, const char *path, const test_image *picture) {
    char *error;
    sharplight_model *model = load_task_model(engine, path, "image-classification", NULL);
    sharplight_image image = rgb_image(picture);
    sharplight_vision_options options = SHARPLIGHT_VISION_OPTIONS_INIT;
    options.top_k = 3;
    sharplight_image_classification_result *result;
    EXPECT(sharplight_model_classify_image(model, &image, NULL, 0, &options, &result, &error), SHARPLIGHT_OK);
    CHECK(result->struct_size == sizeof(sharplight_image_classification_result) && result->label_count == 3);
    for (size_t i = 0; i < result->label_count; i++) {
        const sharplight_label_score *label = sharplight_image_label_at(result, i);
        CHECK(label->label != NULL && label->score >= 0 && label->score <= 1);
        CHECK(i == 0 || label->score <= sharplight_image_label_at(result, i - 1)->score);
        printf("image classification: %zu. %s (%d) %.4f\n", i + 1, label->label, label->index, label->score);
    }
    printf("image classification: %.0f ms\n", result->total_ms);

    /* BGRA with padded rows: the same answer. */
    int32_t stride = picture->width * 4 + 12;
    uint8_t *bgra = bgra_copy(picture, stride);
    sharplight_image other = image;
    other.format = SHARPLIGHT_PIXEL_BGRA8;
    other.stride = stride;
    other.pixels = bgra;
    sharplight_image_classification_result *again;
    EXPECT(sharplight_model_classify_image(model, &other, NULL, 0, &options, &again, &error), SHARPLIGHT_OK);
    CHECK(again->label_count == 3 && sharplight_image_label_at(again, 0)->index == sharplight_image_label_at(result, 0)->index);
    CHECK(fabs(sharplight_image_label_at(again, 0)->score - sharplight_image_label_at(result, 0)->score) < 1e-4);
    sharplight_free(again);
    free(bgra);
    sharplight_free(result);

    options.top_k = -1; /* every label */
    EXPECT(sharplight_model_classify_image(model, &image, NULL, 0, &options, &result, &error), SHARPLIGHT_OK);
    printf("image classification: %zu labels in all\n", result->label_count);
    CHECK(result->label_count > 3);
    sharplight_free(result);

    /* Not another task's function. */
    sharplight_depth_result *depth;
    EXPECT(sharplight_model_estimate_depth(model, &image, NULL, &depth, &error), SHARPLIGHT_ERROR_MODEL_UNSUPPORTED);
    EXPECT(sharplight_model_destroy(model, &error), SHARPLIGHT_OK);
}

static void check_image_embedding(sharplight_engine *engine, const char *path, const test_image *picture) {
    char *error;
    sharplight_model *model = load_task_model(engine, path, "image-embedding", NULL);
    sharplight_image image = rgb_image(picture);
    /* The picture and its upside-down copy. */
    size_t row = (size_t)picture->width * 3;
    uint8_t *flipped = (uint8_t *)malloc(row * (size_t)picture->height);
    CHECK(flipped != NULL);
    for (int32_t y = 0; y < picture->height; y++) {
        memcpy(flipped + (size_t)y * row, picture->rgb + (size_t)(picture->height - 1 - y) * row, row);
    }
    sharplight_image other = image;
    other.pixels = flipped;
    const sharplight_image *images[] = {&image, &other, &image};
    sharplight_embedding_result *result;
    EXPECT(sharplight_model_embed_images(model, images, 3, NULL, &result, &error), SHARPLIGHT_OK);
    CHECK(result->struct_size == sizeof(sharplight_embedding_result) && result->count == 3 && result->dimensions > 0);
    uint32_t n = result->dimensions;
    double same = cosine(result->embeddings, result->embeddings + 2 * n, n);
    double norm = cosine(result->embeddings, result->embeddings, n);
    double length = 0;
    for (uint32_t i = 0; i < n; i++) {
        length += (double)result->embeddings[i] * result->embeddings[i];
    }
    printf("image embeddings: %u dimensions, cos(same) %.4f, cos(flipped) %.4f, |e| %.4f, %.0f ms\n", n, same,
           cosine(result->embeddings, result->embeddings + n, n), sqrt(length), result->total_ms);
    CHECK(same > 0.999 && norm > 0.999 && fabs(sqrt(length) - 1.0) < 1e-3);
    sharplight_free(result);
    free(flipped);

    /* The text side, and zero-shot classification over candidates (CLIP / SigLIP; image-only models refuse both). */
    const char *texts[] = {"a red square on green grass under a blue sky", "a page of printed text"};
    sharplight_status status = sharplight_model_embed_image_texts(model, texts, 2, NULL, &result, &error);
    if (status == SHARPLIGHT_ERROR_MODEL_UNSUPPORTED) {
        printf("image embeddings: no text side (%s)\n", error);
        sharplight_free(error);
        sharplight_image_classification_result *classified;
        EXPECT(sharplight_model_classify_image(model, &image, texts, 2, NULL, &classified, &error), SHARPLIGHT_ERROR_MODEL_UNSUPPORTED);
    } else {
        expect(status, SHARPLIGHT_OK, error);
        CHECK(result->count == 2 && result->dimensions == n);
        sharplight_free(result);
        sharplight_vision_options options = SHARPLIGHT_VISION_OPTIONS_INIT;
        options.top_k = -1;
        sharplight_image_classification_result *classified;
        EXPECT(sharplight_model_classify_image(model, &image, texts, 2, &options, &classified, &error), SHARPLIGHT_OK);
        CHECK(classified->label_count == 2);
        const sharplight_label_score *top = sharplight_image_label_at(classified, 0);
        printf("zero-shot: %s (%d) %.4f\n", top->label, top->index, top->score);
        CHECK(top->index >= 0 && top->index < 2 && strcmp(top->label, texts[top->index]) == 0);
        sharplight_free(classified);
    }
    EXPECT(sharplight_model_destroy(model, &error), SHARPLIGHT_OK);
}

static void check_object_detection(sharplight_engine *engine, const char *path, const test_image *picture) {
    char *error;
    sharplight_model *model = load_task_model(engine, path, "object-detection", NULL);
    sharplight_image image = rgb_image(picture);
    sharplight_vision_options options = SHARPLIGHT_VISION_OPTIONS_INIT;
    options.flags = SHARPLIGHT_VISION_SCORE_THRESHOLD;
    options.score_threshold = 0.0f; /* everything the model returns, so a synthetic picture has objects too */
    options.max_detections = 5;
    sharplight_detection_result *result;
    EXPECT(sharplight_model_detect_objects(model, &image, &options, &result, &error), SHARPLIGHT_OK);
    CHECK(result->struct_size == sizeof(sharplight_detection_result));
    CHECK(result->object_count > 0 && result->object_count <= 5);
    for (size_t i = 0; i < result->object_count; i++) {
        const sharplight_detected_object *object = sharplight_detected_object_at(result, i);
        CHECK(object->label != NULL && object->score >= 0 && object->score <= 1 && object->width >= 0 && object->height >= 0);
        CHECK(object->mask.pixels == NULL || (object->mask.format == SHARPLIGHT_PIXEL_GRAY8 && object->mask.width > 0));
        printf("detection: %s %.3f at (%.0f, %.0f) %.0f x %.0f%s\n", object->label, object->score, object->x, object->y, object->width,
               object->height, object->mask.pixels ? " with mask" : "");
    }
    printf("detection: %zu objects, %.0f ms\n", result->object_count, result->total_ms);
    sharplight_free(result);
    EXPECT(sharplight_model_destroy(model, &error), SHARPLIGHT_OK);
}

static void check_depth(sharplight_engine *engine, const char *path, const test_image *picture) {
    char *error;
    sharplight_model *model = load_task_model(engine, path, "depth-estimation", NULL);
    sharplight_image image = rgb_image(picture);
    sharplight_depth_result *result;
    EXPECT(sharplight_model_estimate_depth(model, &image, NULL, &result, &error), SHARPLIGHT_OK);
    CHECK(result->struct_size == sizeof(sharplight_depth_result));
    CHECK(result->width == picture->width && result->height == picture->height && result->values != NULL);
    float min = result->values[0], max = result->values[0];
    for (size_t i = 0; i < (size_t)result->width * (size_t)result->height; i++) {
        CHECK(isfinite(result->values[i]));
        min = result->values[i] < min ? result->values[i] : min;
        max = result->values[i] > max ? result->values[i] : max;
    }
    printf("depth: %d x %d, %.3f .. %.3f, %.0f ms\n", result->width, result->height, result->min, result->max, result->total_ms);
    CHECK(min == result->min && max == result->max && max > min);
    sharplight_free(result);

    sharplight_vision_options options = SHARPLIGHT_VISION_OPTIONS_INIT;
    options.flags = SHARPLIGHT_VISION_MODEL_SIZE;
    EXPECT(sharplight_model_estimate_depth(model, &image, &options, &result, &error), SHARPLIGHT_OK);
    printf("depth at the model's size: %d x %d\n", result->width, result->height);
    CHECK(result->width > 0 && result->height > 0);
    sharplight_free(result);
    EXPECT(sharplight_model_destroy(model, &error), SHARPLIGHT_OK);
}

static void check_segmentation(sharplight_engine *engine, const char *path, const test_image *picture) {
    char *error;
    sharplight_model *model = load_task_model(engine, path, "image-segmentation", NULL);
    sharplight_image image = rgb_image(picture);
    /* A point in the middle and a box around the middle half. */
    sharplight_segment_point point = {picture->width / 2.0f, picture->height / 2.0f + 10.0f, 1, 0};
    sharplight_segment_prompt prompt = SHARPLIGHT_SEGMENT_PROMPT_INIT;
    prompt.points = &point;
    prompt.point_count = 1;
    sharplight_segmentation_result *result;
    EXPECT(sharplight_model_segment_image(model, &image, &prompt, NULL, &result, &error), SHARPLIGHT_OK);
    CHECK(result->struct_size == sizeof(sharplight_segmentation_result) && result->mask_count > 0);
    for (size_t i = 0; i < result->mask_count; i++) {
        const sharplight_segment_mask *mask = sharplight_segment_mask_at(result, i);
        CHECK(mask->mask.width == picture->width && mask->mask.height == picture->height && mask->mask.format == SHARPLIGHT_PIXEL_GRAY8);
        uint64_t inside = 0;
        for (size_t p = 0; p < (size_t)mask->mask.width * (size_t)mask->mask.height; p++) {
            CHECK(mask->mask.pixels[p] == 0 || mask->mask.pixels[p] == 255);
            inside += mask->mask.pixels[p] == 255;
        }
        CHECK(inside == mask->area);
        CHECK(i == 0 || mask->score <= sharplight_segment_mask_at(result, i - 1)->score);
        printf("segmentation: mask %zu score %.3f, %llu pixels\n", i, mask->score, (unsigned long long)mask->area);
    }
    printf("segmentation: object score %.3f, %.0f ms\n", result->object_score, result->total_ms);
    sharplight_free(result);

    sharplight_vision_options options = SHARPLIGHT_VISION_OPTIONS_INIT;
    options.flags = SHARPLIGHT_VISION_SINGLE_MASK;
    prompt.flags = SHARPLIGHT_SEGMENT_BOX;
    prompt.box_x1 = picture->width / 4.0f;
    prompt.box_y1 = picture->height / 4.0f;
    prompt.box_x2 = picture->width * 0.75f;
    prompt.box_y2 = picture->height * 0.85f;
    EXPECT(sharplight_model_segment_image(model, &image, &prompt, &options, &result, &error), SHARPLIGHT_OK);
    printf("segmentation with a box: %zu mask(s)\n", result->mask_count);
    CHECK(result->mask_count == 1);
    sharplight_free(result);
    EXPECT(sharplight_model_destroy(model, &error), SHARPLIGHT_OK);
}

static void check_semantic(sharplight_engine *engine, const char *path, const test_image *picture) {
    char *error;
    sharplight_model *model = load_task_model(engine, path, "image-segmentation-semantic", NULL);
    sharplight_image image = rgb_image(picture);
    sharplight_vision_options options = SHARPLIGHT_VISION_OPTIONS_INIT;
    options.flags = SHARPLIGHT_VISION_LOGITS;
    sharplight_semantic_result *result;
    EXPECT(sharplight_model_segment_semantic(model, &image, &options, &result, &error), SHARPLIGHT_OK);
    CHECK(result->struct_size == sizeof(sharplight_semantic_result));
    CHECK(result->width == picture->width && result->height == picture->height && result->class_count > 0);
    int32_t first = result->classes[0];
    for (size_t i = 0; i < (size_t)result->width * (size_t)result->height; i++) {
        CHECK(result->classes[i] >= 0 && result->classes[i] < result->class_count);
    }
    CHECK(result->alpha != NULL || (result->logits != NULL && result->logits_width > 0 && result->logits_height > 0));
    printf("semantic segmentation: %d classes, top-left pixel %s (%d), logits %d x %d, %.0f ms\n", result->class_count,
           result->class_names && result->class_names[first] ? result->class_names[first] : "-", first, result->logits_width,
           result->logits_height, result->total_ms);
    sharplight_free(result);
    EXPECT(sharplight_model_destroy(model, &error), SHARPLIGHT_OK);
}

static void check_ocr(sharplight_engine *engine, const char *path, const test_image *picture) {
    char *error;
    sharplight_model *model = load_task_model(engine, path, "ocr", NULL);
    sharplight_image image = rgb_image(picture);
    sharplight_text_recognition_result *result;
    EXPECT(sharplight_model_recognize_text(model, &image, NULL, &result, &error), SHARPLIGHT_OK);
    CHECK(result->struct_size == sizeof(sharplight_text_recognition_result) && result->text != NULL);
    for (size_t i = 0; i < result->region_count; i++) {
        const sharplight_text_region *region = sharplight_text_region_at(result, i);
        CHECK(region->text != NULL);
        printf("ocr region %zu: \"%s\"%s\n", i, region->text, region->flags & SHARPLIGHT_TEXT_REGION_BOX ? " (boxed)" : "");
    }
    printf("ocr: \"%s\", %zu regions, %.0f ms\n", result->text, result->region_count, result->total_ms);
    const char *expected = getenv("SHARPLIGHT_SMOKE_OCR_EXPECT");
    CHECK(expected == NULL || strstr(result->text, expected) != NULL);
    sharplight_free(result);
    sharplight_vision_options options = SHARPLIGHT_VISION_OPTIONS_INIT;
    options.mode = "no-such-mode";
    sharplight_status status = sharplight_model_recognize_text(model, &image, &options, &result, &error);
    CHECK(status != SHARPLIGHT_OK || result != NULL); /* models without modes ignore it */
    if (status == SHARPLIGHT_OK) {
        sharplight_free(result);
    } else {
        expect(status, SHARPLIGHT_ERROR_INVALID_ARGUMENT, error);
    }
    EXPECT(sharplight_model_destroy(model, &error), SHARPLIGHT_OK);
}

static void check_upscaling(sharplight_engine *engine, const char *path, const test_image *picture) {
    char *error;
    sharplight_model *model = load_task_model(engine, path, "image-upscaling", NULL);
    sharplight_image image = rgb_image(picture);
    image.width = picture->width < 64 ? picture->width : 64; /* a crop through the stride: keeps the run short */
    image.height = picture->height < 48 ? picture->height : 48;
    image.stride = picture->width * 3;
    sharplight_upscale_result *result;
    EXPECT(sharplight_model_upscale_image(model, &image, NULL, &result, &error), SHARPLIGHT_OK);
    CHECK(result->struct_size == sizeof(sharplight_upscale_result) && result->scale >= 1);
    CHECK(result->image.width == image.width * result->scale && result->image.height == image.height * result->scale);
    CHECK(result->image.format == SHARPLIGHT_PIXEL_RGB8 && result->image.stride == result->image.width * 3 && result->image.pixels != NULL);
    printf("upscaling: %d x %d -> %d x %d (x%d), %.0f ms\n", image.width, image.height, result->image.width, result->image.height, result->scale,
           result->total_ms);
    sharplight_free(result);
    EXPECT(sharplight_model_destroy(model, &error), SHARPLIGHT_OK);
}

static void check_vision(sharplight_engine *engine) {
    static const struct {
        const char *variable;
        void (*check)(sharplight_engine *, const char *, const test_image *);
    } runs[] = {
        {"SHARPLIGHT_SMOKE_IMAGE_CLASSIFY_MODEL", check_image_classification},
        {"SHARPLIGHT_SMOKE_IMAGE_EMBED_MODEL", check_image_embedding},
        {"SHARPLIGHT_SMOKE_DETECT_MODEL", check_object_detection},
        {"SHARPLIGHT_SMOKE_DEPTH_MODEL", check_depth},
        {"SHARPLIGHT_SMOKE_SEGMENT_MODEL", check_segmentation},
        {"SHARPLIGHT_SMOKE_SEMANTIC_MODEL", check_semantic},
        {"SHARPLIGHT_SMOKE_OCR_MODEL", check_ocr},
        {"SHARPLIGHT_SMOKE_UPSCALE_MODEL", check_upscaling},
    };
    test_image picture = {0, 0, NULL};
    for (size_t i = 0; i < sizeof(runs) / sizeof(runs[0]); i++) {
        const char *path = getenv(runs[i].variable);
        if (path == NULL) {
            continue;
        }
        if (picture.rgb == NULL) {
            picture = read_test_image();
        }
        runs[i].check(engine, path, &picture);
    }
    free(picture.rgb);
}

#if defined(_WIN32)
/* The arguments as UTF-8 (main's are in the ANSI code page): the C API takes UTF-8 paths on every system. */
static char **utf8_arguments(int *argc) {
    wchar_t **wide = CommandLineToArgvW(GetCommandLineW(), argc);
    CHECK(wide != NULL);
    char **argv = calloc((size_t)*argc + 1, sizeof(char *));
    CHECK(argv != NULL);
    for (int i = 0; i < *argc; i++) {
        int size = WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, NULL, 0, NULL, NULL);
        CHECK(size > 0);
        argv[i] = malloc((size_t)size);
        CHECK(argv[i] != NULL);
        CHECK(WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, argv[i], size, NULL, NULL) == size);
    }
    LocalFree(wide);
    return argv;
}
#endif

int main(int argc, char **argv) {
#if defined(_WIN32)
    argv = utf8_arguments(&argc);
#endif
    CHECK(argc >= 3 && argc <= 5);
    CHECK(sharplight_abi_version() == SHARPLIGHT_ABI_VERSION);
    CHECK(strchr(sharplight_version(), '+') != NULL);
    CHECK(sharplight_version() == sharplight_version());
    printf("Sharplight %s, ABI %u\n", sharplight_version(), sharplight_abi_version());
    CHECK(strcmp(sharplight_status_name(SHARPLIGHT_ERROR_DEVICE_LOST), "device_lost") == 0);
    CHECK(strcmp(sharplight_status_name(12345), "unknown") == 0);
    sharplight_free(NULL);

    /* Refused options. */
    sharplight_engine_options options = SHARPLIGHT_ENGINE_OPTIONS_INIT;
    expect_create(NULL, SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    expect_create(&options, SHARPLIGHT_ERROR_INVALID_ARGUMENT); /* no storage root */
    options.storage_root = "relative/folder";
    expect_create(&options, SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    options.storage_root = "/\xff\xfe";
    expect_create(&options, SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    char under_a_file[4096]; /* a folder inside a file cannot be created */
    CHECK(snprintf(under_a_file, sizeof(under_a_file), "%s/sharplight", argv[2]) < (int)sizeof(under_a_file));
    options.storage_root = under_a_file;
    expect_create(&options, SHARPLIGHT_ERROR_FILE);
    options.storage_root = argv[1];
    options.abi_version = SHARPLIGHT_ABI_VERSION + 1;
    expect_create(&options, SHARPLIGHT_ERROR_ABI_MISMATCH);
    options.abi_version = SHARPLIGHT_ABI_VERSION;
    options.struct_size = 4;
    expect_create(&options, SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    options.struct_size = sizeof(options);
    options.log_level = 99;
    expect_create(&options, SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    options.log_level = 0; /* not a level (ABI 2) */
    expect_create(&options, SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    options.log_level = SHARPLIGHT_LOG_INFO;
    /* Process-wide settings: malformed ones are refused before anything is applied. */
    const char *malformed_toggles[] = {"NO_EQUALS_SIGN"};
    options.feature_toggles = malformed_toggles;
    options.feature_toggle_count = 1;
    expect_create(&options, SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    options.feature_toggles = NULL;
    expect_create(&options, SHARPLIGHT_ERROR_INVALID_ARGUMENT); /* NULL with a count */
    const char *twice_toggles[] = {"LIMIT_MAX_ALLOCATION=1G"};
    options.feature_toggles = twice_toggles;
    options.max_allocation = 1ull << 30;
    expect_create(&options, SHARPLIGHT_ERROR_INVALID_ARGUMENT); /* the typed field and a toggle name the same setting */
    options.feature_toggles = NULL;
    options.feature_toggle_count = 0;
    options.max_allocation = 0;
    options.vulkan_device_count = 1;
    expect_create(&options, SHARPLIGHT_ERROR_INVALID_ARGUMENT); /* vulkan_devices NULL with a count */
    options.vulkan_device_count = 0;
    options.vulkan_library = "";
    expect_create(&options, SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    options.vulkan_library = NULL;
    const char *unknown[] = {"cpu", "gpu-of-the-future"};
    options.providers = unknown;
    options.provider_count = 2;
    expect_create(&options, SHARPLIGHT_ERROR_INVALID_ARGUMENT);

    /* A newer host: zero fields at the end are fine, others are not. */
    struct {
        sharplight_engine_options options;
        uint64_t future;
    } newer = {options, 0};
    const char *cpu[] = {"cpu"};
    newer.options.struct_size = sizeof(newer);
    newer.options.providers = cpu;
    newer.options.provider_count = 1;
    /* No callback: Information lines go to stderr, which run.sh keeps for driver messages (Android's "No kernel compiler", #851). */
    newer.options.log_level = SHARPLIGHT_LOG_WARNING;
    sharplight_engine *engine;
    char *error;
    newer.future = 1;
    expect_create(&newer.options, SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    newer.future = 0;
    EXPECT(sharplight_engine_create(&newer.options, &engine, &error), SHARPLIGHT_OK);
    EXPECT(sharplight_engine_destroy(engine, &error), SHARPLIGHT_OK);

    /* Feature toggles: one nothing reads is accepted (and may be given again with the same value); one the first engine read with
       another value (SHARPLIGHT_KERNEL_COMPILER, read at engine creation) cannot change any more. */
    const char *unused_toggles[] = {"SMOKE_UNUSED_SWITCH=1"};
    newer.options.feature_toggles = unused_toggles;
    newer.options.feature_toggle_count = 1;
    EXPECT(sharplight_engine_create(&newer.options, &engine, &error), SHARPLIGHT_OK);
    EXPECT(sharplight_engine_destroy(engine, &error), SHARPLIGHT_OK);
    EXPECT(sharplight_engine_create(&newer.options, &engine, &error), SHARPLIGHT_OK);
    EXPECT(sharplight_engine_destroy(engine, &error), SHARPLIGHT_OK);
    const char *late_toggles[] = {"KERNEL_COMPILER=smoke-changed-too-late"};
    newer.options.feature_toggles = late_toggles;
    expect_create(&newer.options, SHARPLIGHT_ERROR_INVALID_STATE);
    newer.options.feature_toggles = NULL;
    newer.options.feature_toggle_count = 0;

    /* An engine with every provider. */
    options.providers = NULL;
    options.provider_count = 0;
    options.log_callback = on_log;
    options.log_user_data = "context";
    options.log_level = SHARPLIGHT_LOG_TRACE;
    EXPECT(sharplight_engine_create(&options, &engine, &error), SHARPLIGHT_OK);
    sharplight_device_list *list;
    EXPECT(sharplight_engine_get_devices(engine, &list, &error), SHARPLIGHT_OK);
    int cpus = 0;
    for (size_t i = 0; i < list->count; i++) {
        const sharplight_device *device = sharplight_device_at(list, i);
        check_device(device);
        cpus += strcmp(device->provider, "cpu") == 0 && device->kind == SHARPLIGHT_DEVICE_CPU;
    }
    CHECK(cpus == 1);
    sharplight_free(list);

    sharplight_device *device;
    EXPECT(sharplight_engine_select_device(engine, NULL, &device, &error), SHARPLIGHT_OK);
    check_device(device);
    sharplight_free(device);
    current = engine;
    EXPECT(sharplight_engine_select_device(engine, "cpu:0", &device, &error), SHARPLIGHT_OK);
    current = NULL;
    CHECK(atomic_load(&reentry_status) == SHARPLIGHT_ERROR_INVALID_STATE);
    CHECK(strcmp(device->id, "cpu:0") == 0);
    sharplight_free(device);
    EXPECT(sharplight_engine_select_device(engine, "nothing:7", &device, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_engine_select_device(engine, "cpu,cpu", &device, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    CHECK(sharplight_engine_select_device(engine, "nothing", &device, NULL) == SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_engine_get_devices(engine, NULL, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);

    /* No device was lost: no restart required (#757). */
    sharplight_restart_required *restart;
    EXPECT(sharplight_engine_get_restart_required(engine, &restart, &error), SHARPLIGHT_OK);
    CHECK(restart->struct_size == sizeof(sharplight_restart_required));
    CHECK(restart->restart_required == 0 && restart->device_count == 0);
    CHECK(restart->device_id == NULL && restart->reason == NULL);
    sharplight_free(restart);
    EXPECT(sharplight_engine_get_restart_required(engine, NULL, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);

    /* Threads .NET does not know. */
    thread threads[4];
    for (int i = 0; i < 4; i++) {
        thread_start(&threads[i], list_devices, engine);
    }
    for (int i = 0; i < 4; i++) {
        thread_join(&threads[i]);
    }

    check_plan_fit(engine, argv[2], argv[0]);
    check_live_arguments(engine, argv[2]);
    check_task_arguments(engine, argv[2]);
    check_vision_arguments(engine, argv[2]);
    if (argc >= 4) {
        check_model(engine, argv[3], argc == 5 ? argv[4] : NULL);
    }
    if (getenv("SHARPLIGHT_SMOKE_SPEECH_MODEL") != NULL && getenv("SHARPLIGHT_SMOKE_SPEECH_WAV") != NULL) {
        check_live_transcription(engine, getenv("SHARPLIGHT_SMOKE_SPEECH_MODEL"), getenv("SHARPLIGHT_SMOKE_SPEECH_WAV"),
                                 getenv("SHARPLIGHT_SMOKE_SPEECH_DEVICE"));
    }
    check_tasks(engine);
    check_vision(engine);

    CHECK(atomic_load(&messages) > 0);
    EXPECT(sharplight_engine_destroy(engine, &error), SHARPLIGHT_OK);
    atomic_store(&destroyed, 1);

    /* Stale and NULL handles. */
    EXPECT(sharplight_engine_get_devices(engine, &list, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    CHECK(list == NULL);
    EXPECT(sharplight_engine_get_devices(NULL, &list, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_engine_get_restart_required(engine, &restart, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    CHECK(restart == NULL);
    EXPECT(sharplight_engine_destroy(engine, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_engine_destroy(NULL, &error), SHARPLIGHT_OK);
    if (abandoned_live != NULL) {
        float silence[160] = {0};
        EXPECT(sharplight_live_transcription_push(abandoned_live, silence, 160, 16000, 1, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
        EXPECT(sharplight_live_transcription_finish(abandoned_live, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    }
    printf("smoke test passed\n");
    return 0;
}
