// Generates Fixtures/ggml_quantize_ref.bin: deterministic f32 inputs and the bytes of ggml's reference quantizers
// (quantize_row_{q4_0,q4_1,q5_0,q5_1,q8_0,q4_K,q5_K,q6_K}_ref from ggml-quants.c).
//
// Usage (LLAMA = a llama.cpp checkout):
//   gcc -O2 -ffp-contract=off -I$LLAMA/ggml/include -I$LLAMA/ggml/src make_quantize_reference.c $LLAMA/ggml/src/ggml-quants.c -lm -o mkref
//   ./mkref ggml_quantize_ref.bin
// (-ffp-contract=off keeps the float arithmetic unfused, as the C# port computes it.)
//
// File: int32 caseCount; per case: int32 rows, int32 cols, float[rows*cols] input; then for each of the 8 formats in the order
// below: int32 ggml type id, byte[rows * cols / blockSize * blockBytes] (rows quantized independently and concatenated).
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "ggml.h"
#include "ggml-quants.h"

// ggml-quants.c references these; they are unused by the reference quantizers.
void ggml_abort(const char * file, int line, const char * fmt, ...) { fprintf(stderr, "abort %s:%d\n", file, line); abort(); }
size_t ggml_row_size(enum ggml_type t, int64_t n) { (void)t; (void)n; abort(); }
size_t ggml_type_size(enum ggml_type t) { (void)t; abort(); }
const char * ggml_type_name(enum ggml_type t) { (void)t; return "?"; }

static uint32_t s = 12345;
static float rnd(void) { s = s * 1664525u + 1013904223u; return ((s >> 8) & 0xFFFF) / 65536.0f; }
static float gauss(void) { float u = rnd() + 1e-6f, v = rnd(); return sqrtf(-2 * logf(u)) * cosf(6.2831853f * v); }

typedef void (*quant_fn)(const float *, void *, int64_t);
static const struct { int id; int bs; int bb; quant_fn fn; } kFormats[] = {
    { GGML_TYPE_Q4_0, 32, 18, (quant_fn)quantize_row_q4_0_ref },
    { GGML_TYPE_Q4_1, 32, 20, (quant_fn)quantize_row_q4_1_ref },
    { GGML_TYPE_Q5_0, 32, 22, (quant_fn)quantize_row_q5_0_ref },
    { GGML_TYPE_Q5_1, 32, 24, (quant_fn)quantize_row_q5_1_ref },
    { GGML_TYPE_Q8_0, 32, 34, (quant_fn)quantize_row_q8_0_ref },
    { GGML_TYPE_Q4_K, 256, 144, (quant_fn)quantize_row_q4_K_ref },
    { GGML_TYPE_Q5_K, 256, 176, (quant_fn)quantize_row_q5_K_ref },
    { GGML_TYPE_Q6_K, 256, 210, (quant_fn)quantize_row_q6_K_ref },
};

static void emit(FILE * f, int rows, int cols, const float * x) {
    fwrite(&rows, 4, 1, f);
    fwrite(&cols, 4, 1, f);
    fwrite(x, 4, (size_t)rows * cols, f);
    for (int t = 0; t < 8; t++) {
        int id = kFormats[t].id;
        fwrite(&id, 4, 1, f);
        size_t rb = (size_t)cols / kFormats[t].bs * kFormats[t].bb;
        uint8_t * q = calloc(rb, 1);
        for (int r = 0; r < rows; r++) {
            memset(q, 0xA5, rb);
            kFormats[t].fn(x + (size_t)r * cols, q, cols);
            fwrite(q, 1, rb, f);
        }
        free(q);
    }
}

int main(int argc, char ** argv) {
    FILE * f = fopen(argv[1], "wb");
    int n = 7;
    fwrite(&n, 4, 1, f);
    float * x = malloc(4096 * 4);

    // 1: gaussian, rows of growing scale
    for (int i = 0; i < 8 * 512; i++) { x[i] = gauss() * (1 + i / 512); }
    emit(f, 8, 512, x);
    // 2: uniform in [-1, 1]
    for (int i = 0; i < 4 * 1024; i++) { x[i] = rnd() * 2 - 1; }
    emit(f, 4, 1024, x);
    // 3: gaussian with sparse large outliers
    for (int i = 0; i < 4 * 512; i++) { x[i] = gauss() * 0.05f; if (i % 97 == 13) { x[i] *= 60; } }
    emit(f, 4, 512, x);
    // 4: gaussian with all-zero blocks (32 and 256 wide) and a zero row
    for (int i = 0; i < 4 * 512; i++) { x[i] = gauss(); }
    memset(x + 32, 0, 32 * 4);
    memset(x + 512 + 256, 0, 256 * 4);
    memset(x + 1024, 0, 512 * 4);
    memset(x + 1536 + 64, 0, 16 * 4);
    emit(f, 4, 512, x);
    // 5: one long small-magnitude row
    for (int i = 0; i < 2048; i++) { x[i] = gauss() * 1e-3f; }
    emit(f, 1, 2048, x);
    // 6: all-positive (min > 0) and all-negative rows
    for (int i = 0; i < 2 * 1024; i++) { x[i] = (i < 1024 ? 3.0f : -2.0f) + gauss() * 0.5f; }
    emit(f, 2, 1024, x);
    // 7: constant blocks, tiny values, a single spike
    for (int i = 0; i < 2 * 512; i++) { x[i] = 0.75f; }
    for (int i = 512; i < 1024; i++) { x[i] = (i % 256 == 7) ? 100.0f : 1e-6f * (i % 5); }
    emit(f, 2, 512, x);

    fclose(f);
    free(x);
    return 0;
}
