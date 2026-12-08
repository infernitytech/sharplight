/*
 * sharplight-hiprtc: a hiprtc compile worker of the HIP provider (#2399). hiprtc compiles one program at a time per process (comgr's
 * global lock, #2078), so HiprtcWorkerPool (src/Sharplight.Hip) runs several of these and sends each one kernel at a time.
 *
 *   sharplight-hiprtc <path of libhiprtc>
 *
 * Loads hiprtc with dlopen (no link-time dependency on ROCm), then answers requests on stdin / stdout until stdin closes. Every
 * integer is a 32-bit little-endian value (the worker runs on the parent's machine); a blob is its length followed by its bytes.
 *
 *   hello    (worker -> parent, once): u32 magic 0x52484c53 ("SLHR"), u32 protocol version 1, i32 status (0 = hiprtc loaded), blob message
 *   request  (parent -> worker):       u32 option count, u32 header count, blob file name, blob source, option blobs, (name, text) blob pairs
 *   response (worker -> parent):       i32 status, blob payload
 *     status 0: payload = the code object
 *     status 1: hiprtcCompileProgram failed; payload = i32 hiprtcResult followed by hiprtc's whole log
 *     status 2: another hiprtc call failed; payload = the message
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define MAGIC 0x52484c53u
#define PROTOCOL 1u
#define MAX_BLOB (1u << 30)

typedef int (*create_fn)(void **, const char *, const char *, int, const char *const *, const char *const *);
typedef int (*compile_fn)(void *, int, const char *const *);
typedef int (*destroy_fn)(void **);
typedef int (*size_fn)(void *, size_t *);
typedef int (*get_fn)(void *, char *);
typedef const char *(*error_fn)(int);

static create_fn hiprtc_create;
static compile_fn hiprtc_compile;
static destroy_fn hiprtc_destroy;
static size_fn hiprtc_log_size, hiprtc_code_size;
static get_fn hiprtc_log, hiprtc_code;
static error_fn hiprtc_error;

static int read_all(void *buffer, size_t size)
{
    char *p = buffer;
    while (size > 0) {
        ssize_t n = read(0, p, size);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        p += n;
        size -= (size_t)n;
    }
    return 0;
}

static int write_all(const void *buffer, size_t size)
{
    const char *p = buffer;
    while (size > 0) {
        ssize_t n = write(1, p, size);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        p += n;
        size -= (size_t)n;
    }
    return 0;
}

static int read_u32(uint32_t *value) { return read_all(value, 4); }

/* A blob as a NUL-terminated string (sources, options and names carry no NUL). */
static char *read_blob(void)
{
    uint32_t size;
    if (read_u32(&size) != 0 || size > MAX_BLOB) return NULL;
    char *text = malloc((size_t)size + 1);
    if (text == NULL) return NULL;
    if (read_all(text, size) != 0) {
        free(text);
        return NULL;
    }
    text[size] = '\0';
    return text;
}

static int respond(int32_t status, const void *head, uint32_t head_size, const void *payload, uint32_t size)
{
    uint32_t total = head_size + size;
    if (write_all(&status, 4) != 0 || write_all(&total, 4) != 0) return -1;
    if (head_size > 0 && write_all(head, head_size) != 0) return -1;
    return size > 0 ? write_all(payload, size) : 0;
}

static int fail(const char *what, int result)
{
    char message[512];
    snprintf(message, sizeof message, "hiprtc %s failed: %s (%d)", what, hiprtc_error ? hiprtc_error(result) : "?", result);
    return respond(2, NULL, 0, message, (uint32_t)strlen(message));
}

/* One request; -1 when stdin closed or a write failed (the worker ends). */
static int serve(void)
{
    uint32_t option_count, header_count;
    if (read_u32(&option_count) != 0 || read_u32(&header_count) != 0 || option_count > 4096 || header_count > 4096) return -1;
    int status = -1;
    char *name = read_blob();
    char *source = read_blob();
    char **options = calloc(option_count + 1, sizeof(char *));
    char **header_names = calloc(header_count + 1, sizeof(char *));
    char **header_texts = calloc(header_count + 1, sizeof(char *));
    if (name == NULL || source == NULL || options == NULL || header_names == NULL || header_texts == NULL) goto done;
    for (uint32_t i = 0; i < option_count; i++)
        if ((options[i] = read_blob()) == NULL) goto done;
    for (uint32_t i = 0; i < header_count; i++)
        if ((header_names[i] = read_blob()) == NULL || (header_texts[i] = read_blob()) == NULL) goto done;

    void *program = NULL;
    int result = hiprtc_create(&program, source, name, (int)header_count, (const char *const *)header_texts, (const char *const *)header_names);
    if (result != 0) {
        status = fail("hiprtcCreateProgram", result);
        goto done;
    }

    result = hiprtc_compile(program, (int)option_count, (const char *const *)options);
    size_t size = 0;
    if (result != 0) {
        char *log = NULL;
        if (hiprtc_log_size(program, &size) == 0 && size > 0 && size < MAX_BLOB && (log = malloc(size)) != NULL && hiprtc_log(program, log) == 0) {
            while (size > 0 && log[size - 1] == '\0') size--;
        } else {
            size = 0;
        }
        int32_t code = result;
        status = respond(1, &code, 4, log, (uint32_t)size);
        free(log);
    } else if ((result = hiprtc_code_size(program, &size)) != 0) {
        status = fail("hiprtcGetCodeSize", result);
    } else {
        char *code = size < MAX_BLOB ? malloc(size > 0 ? size : 1) : NULL;
        if (code == NULL) {
            const char *message = "sharplight-hiprtc: out of memory for the code object";
            status = respond(2, NULL, 0, message, (uint32_t)strlen(message));
        } else if ((result = hiprtc_code(program, code)) != 0) {
            status = fail("hiprtcGetCode", result);
        } else {
            status = respond(0, NULL, 0, code, (uint32_t)size);
        }
        free(code);
    }

    hiprtc_destroy(&program);

done:
    free(name);
    free(source);
    for (uint32_t i = 0; options != NULL && i < option_count; i++) free(options[i]);
    for (uint32_t i = 0; header_names != NULL && i < header_count; i++) free(header_names[i]);
    for (uint32_t i = 0; header_texts != NULL && i < header_count; i++) free(header_texts[i]);
    free(options);
    free(header_names);
    free(header_texts);
    return status;
}

static int hello(int32_t status, const char *message)
{
    uint32_t head[2] = { MAGIC, PROTOCOL };
    uint32_t size = (uint32_t)strlen(message);
    return write_all(head, sizeof head) == 0 && write_all(&status, 4) == 0 && write_all(&size, 4) == 0 && write_all(message, size) == 0 ? 0 : -1;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: sharplight-hiprtc <path of libhiprtc>\n(a compile worker of Sharplight's HIP provider; it speaks a binary protocol on stdin / stdout)\n");
        return 2;
    }

    void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (library == NULL) {
        const char *error = dlerror();
        hello(1, error ? error : "dlopen failed");
        return 1;
    }

    hiprtc_create = (create_fn)dlsym(library, "hiprtcCreateProgram");
    hiprtc_compile = (compile_fn)dlsym(library, "hiprtcCompileProgram");
    hiprtc_destroy = (destroy_fn)dlsym(library, "hiprtcDestroyProgram");
    hiprtc_log_size = (size_fn)dlsym(library, "hiprtcGetProgramLogSize");
    hiprtc_log = (get_fn)dlsym(library, "hiprtcGetProgramLog");
    hiprtc_code_size = (size_fn)dlsym(library, "hiprtcGetCodeSize");
    hiprtc_code = (get_fn)dlsym(library, "hiprtcGetCode");
    hiprtc_error = (error_fn)dlsym(library, "hiprtcGetErrorString");
    if (!hiprtc_create || !hiprtc_compile || !hiprtc_destroy || !hiprtc_log_size || !hiprtc_log || !hiprtc_code_size || !hiprtc_code) {
        hello(1, "libhiprtc lacks a hiprtc entry point");
        return 1;
    }

    if (hello(0, "") != 0) return 1;
    while (serve() == 0) {
    }

    return 0;
}
