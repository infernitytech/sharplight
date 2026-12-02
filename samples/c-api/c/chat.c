/*
 * Sharplight's C API, the shortest path: load a GGUF chat model, ask one question, print the answer. Usage: chat MODEL.gguf [DEVICE]
 * Build against a C API package (sharplight-c-<version>-<rid>): see ../README.md.
 */
#include <stdio.h>
#include <stdlib.h>

#include "sharplight.h"

/* Prints a failed call's message and exits. */
static void check(const char *what, sharplight_status status, char *error) {
    if (status != SHARPLIGHT_OK) {
        fprintf(stderr, "%s: %s: %s\n", what, sharplight_status_name(status), error ? error : "");
        sharplight_free(error);
        exit(1);
    }
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) {
        fprintf(stderr, "usage: %s MODEL.gguf [DEVICE]\n", argv[0]);
        return 2;
    }
    if (sharplight_abi_version() != SHARPLIGHT_ABI_VERSION) {
        fprintf(stderr, "the library has ABI %u, this program was built for %u\n", sharplight_abi_version(), SHARPLIGHT_ABI_VERSION);
        return 1;
    }
    char *error;
    /* Everything the engine writes (compiled kernels) goes below the storage root, an absolute path. */
    const char *storage = getenv("SHARPLIGHT_SAMPLE_STORAGE");
    sharplight_engine_options options = SHARPLIGHT_ENGINE_OPTIONS_INIT;
    options.storage_root = storage != NULL ? storage : "/tmp/sharplight-c-sample";
    sharplight_engine *engine;
    check("engine", sharplight_engine_create(&options, &engine, &error), error);

    sharplight_model_options model_options = SHARPLIGHT_MODEL_OPTIONS_INIT;
    model_options.path = argv[1];
    model_options.device = argc == 3 ? argv[2] : NULL;
    model_options.context_length = 2048;
    model_options.slots = 1;
    sharplight_model *model;
    check("model", sharplight_model_create(engine, &model_options, &model, &error), error);
    check("load", sharplight_model_load(model, NULL, &error), error);

    const sharplight_chat_message messages[] = {{"user", "Name three colors of the rainbow."}};
    sharplight_chat_request request = SHARPLIGHT_CHAT_REQUEST_INIT;
    request.messages = messages;
    request.message_count = 1;
    request.max_tokens = 64;
    request.temperature = 0; /* greedy */
    sharplight_chat_result *result;
    check("chat", sharplight_model_chat(model, &request, &result, &error), error);
    printf("%s\n(%u prompt tokens, %u generated, %.0f ms)\n", result->text, result->prompt_tokens, result->generated_tokens, result->total_ms);
    sharplight_free(result);

    check("destroy", sharplight_model_destroy(model, &error), error);
    check("destroy", sharplight_engine_destroy(engine, &error), error);
    return 0;
}
