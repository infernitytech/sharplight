/*
 * Sharplight's C API: live transcription. Loads a speech recognition GGUF (Whisper, Parakeet, Canary, ...), pushes a WAV file in pieces
 * of 100 ms in real time, as a microphone would, and prints the text while it comes: the confirmed text, then the unconfirmed rest in
 * brackets. Usage: transcribe_live MODEL.gguf RECORDING.wav [DEVICE]   (16-bit PCM or 32-bit float WAV, any rate and channels)
 * Build against a C API package (sharplight-c-<version>-<rid>): see ../README.md.
 */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#elif !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static void sleep_ms(unsigned ms) { Sleep(ms); }
#else
#include <time.h>
static void sleep_ms(unsigned ms) {
    struct timespec pause = {(time_t)(ms / 1000), (long)(ms % 1000) * 1000000L};
    nanosleep(&pause, NULL);
}
#endif

#include "sharplight.h"

/* Prints a failed call's message and exits. */
static void check(const char *what, sharplight_status status, char *error) {
    if (status != SHARPLIGHT_OK) {
        fprintf(stderr, "%s: %s: %s\n", what, sharplight_status_name(status), error ? error : "");
        sharplight_free(error);
        exit(1);
    }
}

/* Called on an engine thread, one update at a time: copy what you need and return quickly. */
static void SHARPLIGHT_CALL on_update(void *user_data, const sharplight_transcript_update *update) {
    (void)user_data;
    if (update->kind == SHARPLIGHT_TRANSCRIPT_FINAL) {
        printf("%s", update->text); /* appended for good */
    } else if (update->text[0] != 0) {
        printf(" [%s]\n", update->text); /* may still change: the next partial text replaces it */
    }
    fflush(stdout);
}

/* The samples of a WAV file as interleaved floats (enough of RIFF for this sample). */
static float *read_wav(const char *path, size_t *frames, uint32_t *rate, uint32_t *channels) {
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        return NULL;
    }
    unsigned char header[8];
    uint16_t format = 0, bits = 0;
    float *samples = NULL;
    if (fread(header, 1, 4, file) != 4 || memcmp(header, "RIFF", 4) != 0 || fseek(file, 12, SEEK_SET) != 0) {
        fclose(file);
        return NULL;
    }
    while (samples == NULL && fread(header, 1, 8, file) == 8) {
        uint32_t length = header[4] | header[5] << 8 | header[6] << 16 | (uint32_t)header[7] << 24;
        unsigned char *body = malloc(length + 1u);
        if (body == NULL || fread(body, 1, length + (length & 1), file) < length) {
            free(body);
            break;
        }
        if (memcmp(header, "fmt ", 4) == 0 && length >= 16) {
            format = (uint16_t)(body[0] | body[1] << 8);
            *channels = (uint32_t)(body[2] | body[3] << 8);
            *rate = body[4] | body[5] << 8 | body[6] << 16 | (uint32_t)body[7] << 24;
            bits = (uint16_t)(body[14] | body[15] << 8);
            if (format == 0xfffe && length >= 26) {
                format = (uint16_t)(body[24] | body[25] << 8); /* WAVE_FORMAT_EXTENSIBLE */
            }
        } else if (memcmp(header, "data", 4) == 0 && *channels > 0 && ((format == 1 && bits == 16) || (format == 3 && bits == 32))) {
            size_t count = length / (bits / 8);
            *frames = count / *channels;
            samples = malloc(count * sizeof(float) + 1);
            for (size_t i = 0; samples != NULL && i < count; i++) {
                if (format == 1) {
                    samples[i] = (float)(int16_t)(body[2 * i] | body[2 * i + 1] << 8) / 32768.0f;
                } else {
                    memcpy(&samples[i], body + 4 * i, sizeof(float));
                }
            }
        }
        free(body);
    }
    fclose(file);
    return samples;
}

int main(int argc, char **argv) {
    if (argc < 3 || argc > 4) {
        fprintf(stderr, "usage: %s MODEL.gguf RECORDING.wav [DEVICE]\n", argv[0]);
        return 2;
    }
    if (sharplight_abi_version() != SHARPLIGHT_ABI_VERSION) {
        fprintf(stderr, "the library has ABI %u, this program was built for %u\n", sharplight_abi_version(), SHARPLIGHT_ABI_VERSION);
        return 1;
    }
    size_t frames = 0;
    uint32_t rate = 0, channels = 0;
    float *samples = read_wav(argv[2], &frames, &rate, &channels);
    if (samples == NULL) {
        fprintf(stderr, "%s is no 16-bit PCM or 32-bit float WAV file\n", argv[2]);
        return 1;
    }

    char *error;
    const char *storage = getenv("SHARPLIGHT_SAMPLE_STORAGE");
    sharplight_engine_options options = SHARPLIGHT_ENGINE_OPTIONS_INIT;
    options.storage_root = storage != NULL ? storage : "/tmp/sharplight-c-sample";
    sharplight_engine *engine;
    check("engine", sharplight_engine_create(&options, &engine, &error), error);

    /* A speech recognizer is a model with the task "speech-recognition". */
    sharplight_model_options model_options = SHARPLIGHT_MODEL_OPTIONS_INIT;
    model_options.path = argv[1];
    model_options.device = argc == 4 ? argv[3] : NULL;
    model_options.task = "speech-recognition";
    sharplight_model *model;
    check("model", sharplight_model_create(engine, &model_options, &model, &error), error);
    check("load", sharplight_model_load(model, NULL, &error), error);

    sharplight_live_transcription_options live_options = SHARPLIGHT_LIVE_TRANSCRIPTION_OPTIONS_INIT;
    live_options.on_update = on_update;
    live_options.update_interval_ms = 1000; /* a decode per second of new audio */
    sharplight_live_transcription *live;
    check("start", sharplight_live_transcription_start(model, &live_options, &live, &error), error);

    /* As a microphone delivers it: 100 ms at a time. push copies the samples and returns at once. */
    size_t piece = rate / 10;
    for (size_t at = 0; at < frames; at += piece) {
        size_t count = frames - at < piece ? frames - at : piece;
        check("push", sharplight_live_transcription_push(live, samples + at * channels, count, rate, channels, &error), error);
        sleep_ms(100);
    }
    /* The rest is transcribed, its last updates are final ones; then the handle is released. */
    check("finish", sharplight_live_transcription_finish(live, &error), error);
    printf("\n");

    free(samples);
    check("destroy", sharplight_engine_destroy(engine, &error), error);
    return 0;
}
