/* Smoke test of the C API (src/Sharplight.Native): loads no model and needs no GPU. Usage: smoke STORAGE_ROOT */
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sharplight.h"

#define CHECK(condition)                                                            \
    do {                                                                            \
        if (!(condition)) {                                                         \
            fprintf(stderr, "smoke.c:%d: check failed: %s\n", __LINE__, #condition); \
            exit(1);                                                                \
        }                                                                           \
    } while (0)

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
        atomic_store(&reentry_status, sharplight_engine_devices(current, &list, NULL));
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
        EXPECT(sharplight_engine_devices(engine, &list, &error), SHARPLIGHT_OK);
        CHECK(list->count >= 1);
        sharplight_free(list);
    }
    return NULL;
}

int main(int argc, char **argv) {
    CHECK(argc == 2);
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
    options.storage_root = "/dev/null/sharplight";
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
    options.log_level = SHARPLIGHT_LOG_DEFAULT;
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
    sharplight_engine *engine;
    char *error;
    newer.future = 1;
    expect_create(&newer.options, SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    newer.future = 0;
    EXPECT(sharplight_engine_create(&newer.options, &engine, &error), SHARPLIGHT_OK);
    EXPECT(sharplight_engine_destroy(engine, &error), SHARPLIGHT_OK);

    /* An engine with every provider. */
    options.providers = NULL;
    options.provider_count = 0;
    options.log_callback = on_log;
    options.log_user_data = "context";
    options.log_level = SHARPLIGHT_LOG_TRACE;
    EXPECT(sharplight_engine_create(&options, &engine, &error), SHARPLIGHT_OK);
    sharplight_device_list *list;
    EXPECT(sharplight_engine_devices(engine, &list, &error), SHARPLIGHT_OK);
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
    EXPECT(sharplight_engine_devices(engine, NULL, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);

    /* Threads .NET does not know. */
    pthread_t threads[4];
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_create(&threads[i], NULL, list_devices, engine) == 0);
    }
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_join(threads[i], NULL) == 0);
    }

    CHECK(atomic_load(&messages) > 0);
    EXPECT(sharplight_engine_destroy(engine, &error), SHARPLIGHT_OK);
    atomic_store(&destroyed, 1);

    /* Stale and NULL handles. */
    EXPECT(sharplight_engine_devices(engine, &list, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    CHECK(list == NULL);
    EXPECT(sharplight_engine_devices(NULL, &list, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_engine_destroy(engine, &error), SHARPLIGHT_ERROR_INVALID_ARGUMENT);
    EXPECT(sharplight_engine_destroy(NULL, &error), SHARPLIGHT_OK);
    printf("smoke test passed\n");
    return 0;
}
