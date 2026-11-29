// Generates Fixtures/ggml_quantize_imatrix_ref.bin: deterministic f32 inputs, optional importance vectors and the bytes of ggml's
// public row quantizers quantize_{q2_K,q3_K,q4_0,q4_1,q5_0,q5_1,q4_K,q5_K,q6_K,iq4_nl,iq4_xs}(src, dst, nrow, n_per_row, imatrix)
// from ggml-quants.c — the functions llama-quantize calls through ggml_quantize_chunk. Without an imatrix the K-quants and the
// legacy formats take their _ref quantizers, IQ4_NL / IQ4_XS their search with x^2 weights; with one, the quant_weights paths.
//
// Usage (LLAMA = a llama.cpp checkout):
//   gcc -O2 -ffp-contract=off -I$LLAMA/ggml/include -I$LLAMA/ggml/src make_quantize_imatrix_reference.c $LLAMA/ggml/src/ggml-quants.c -lm -o mkref2
//   ./mkref2 ggml_quantize_imatrix_ref.bin
// (-ffp-contract=off keeps the float arithmetic unfused, as the C# port computes it.)
//
// File: int32 caseCount; per case: int32 rows, int32 cols, int32 hasImatrix, float[rows*cols] input, float[cols] imatrix if
// hasImatrix; then for each of the formats in the order below: int32 ggml type id, byte[rows * cols / blockSize * blockBytes].
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "ggml.h"
#include "ggml-quants.h"

// ggml-quants.c references these; the quantizers used here do not call them.
void ggml_abort(const char * file, int line, const char * fmt, ...) { fprintf(stderr, "abort %s:%d\n", file, line); abort(); }
size_t ggml_row_size(enum ggml_type t, int64_t n) {
    switch (t) {
        case GGML_TYPE_Q2_K: return n / 256 * 84;
        case GGML_TYPE_Q3_K: return n / 256 * 110;
        case GGML_TYPE_Q4_K: return n / 256 * 144;
        case GGML_TYPE_Q5_K: return n / 256 * 176;
        case GGML_TYPE_Q6_K: return n / 256 * 210;
        case GGML_TYPE_IQ4_XS: return n / 256 * 136;
        case GGML_TYPE_Q4_0: return n / 32 * 18;
        case GGML_TYPE_Q4_1: return n / 32 * 20;
        case GGML_TYPE_Q5_0: return n / 32 * 22;
        case GGML_TYPE_Q5_1: return n / 32 * 24;
        case GGML_TYPE_Q8_0: return n / 32 * 34;
        case GGML_TYPE_IQ4_NL: return n / 32 * 18;
        default: abort();
    }
}
size_t ggml_type_size(enum ggml_type t) { (void)t; abort(); }
const char * ggml_type_name(enum ggml_type t) { (void)t; return "?"; }

static uint32_t s = 4242;
static float rnd(void) { s = s * 1664525u + 1013904223u; return ((s >> 8) & 0xFFFF) / 65536.0f; }
static float gauss(void) { float u = rnd() + 1e-6f, v = rnd(); return sqrtf(-2 * logf(u)) * cosf(6.2831853f * v); }

typedef size_t (*quant_fn)(const float *, void *, int64_t, int64_t, const float *);
static const struct { int id; int bs; int bb; quant_fn fn; } kFormats[] = {
    { GGML_TYPE_Q2_K, 256, 84, quantize_q2_K },
    { GGML_TYPE_Q3_K, 256, 110, quantize_q3_K },
    { GGML_TYPE_Q4_0, 32, 18, quantize_q4_0 },
    { GGML_TYPE_Q4_1, 32, 20, quantize_q4_1 },
    { GGML_TYPE_Q5_0, 32, 22, quantize_q5_0 },
    { GGML_TYPE_Q5_1, 32, 24, quantize_q5_1 },
    { GGML_TYPE_Q4_K, 256, 144, quantize_q4_K },
    { GGML_TYPE_Q5_K, 256, 176, quantize_q5_K },
    { GGML_TYPE_Q6_K, 256, 210, quantize_q6_K },
    { GGML_TYPE_IQ4_NL, 32, 18, quantize_iq4_nl },
    { GGML_TYPE_IQ4_XS, 256, 136, quantize_iq4_xs },
};
#define N_FORMATS ((int)(sizeof(kFormats) / sizeof(kFormats[0])))

static void emit(FILE * f, int rows, int cols, const float * x, const float * imatrix) {
    int has = imatrix != NULL;
    fwrite(&rows, 4, 1, f);
    fwrite(&cols, 4, 1, f);
    fwrite(&has, 4, 1, f);
    fwrite(x, 4, (size_t)rows * cols, f);
    if (has) { fwrite(imatrix, 4, (size_t)cols, f); }
    for (int t = 0; t < N_FORMATS; t++) {
        int id = kFormats[t].id;
        fwrite(&id, 4, 1, f);
        size_t rb = (size_t)cols / kFormats[t].bs * kFormats[t].bb;
        uint8_t * q = malloc(rb * rows);
        memset(q, 0xA5, rb * rows);
        kFormats[t].fn(x, q, rows, cols, imatrix);
        fwrite(q, 1, rb * rows, f);
        free(q);
    }
}

// An importance vector like llama-imatrix's: mean squared activations, a few strong channels, optionally some zero columns.
static void importance(float * w, int cols, int zeros) {
    for (int i = 0; i < cols; i++) {
        float a = gauss();
        w[i] = a * a * (i % 61 == 5 ? 40.0f : 1.0f) + 0.01f * rnd();
        if (zeros && i % 37 == 3) { w[i] = 0.0f; }
    }
}

int main(int argc, char ** argv) {
    FILE * f = fopen(argv[1], "wb");
    int n = 12;
    fwrite(&n, 4, 1, f);
    float * x = malloc(8192 * 4);
    float * w = malloc(2048 * 4);

    for (int pass = 0; pass < 2; pass++) {
        // 1: gaussian, rows of growing scale
        for (int i = 0; i < 8 * 512; i++) { x[i] = gauss() * (1 + i / 512); }
        importance(w, 512, 0);
        emit(f, 8, 512, x, pass ? w : NULL);
        // 2: uniform in [-1, 1]
        for (int i = 0; i < 4 * 1024; i++) { x[i] = rnd() * 2 - 1; }
        importance(w, 1024, 1);
        emit(f, 4, 1024, x, pass ? w : NULL);
        // 3: gaussian with sparse large outliers
        for (int i = 0; i < 4 * 512; i++) { x[i] = gauss() * 0.05f; if (i % 97 == 13) { x[i] *= 60; } }
        importance(w, 512, 0);
        emit(f, 4, 512, x, pass ? w : NULL);
        // 4: gaussian with all-zero blocks (16, 32 and 256 wide) and a zero row
        for (int i = 0; i < 4 * 512; i++) { x[i] = gauss(); }
        memset(x + 32, 0, 32 * 4);
        memset(x + 512 + 256, 0, 256 * 4);
        memset(x + 1024, 0, 512 * 4);
        memset(x + 1536 + 64, 0, 16 * 4);
        importance(w, 512, 1);
        emit(f, 4, 512, x, pass ? w : NULL);
        // 5: all-positive (min > 0) and all-negative rows
        for (int i = 0; i < 2 * 1024; i++) { x[i] = (i < 1024 ? 3.0f : -2.0f) + gauss() * 0.5f; }
        importance(w, 1024, 0);
        emit(f, 2, 1024, x, pass ? w : NULL);
        // 6: constant blocks, tiny values, a single spike; a heavy-tailed row
        for (int i = 0; i < 512; i++) { x[i] = 0.75f; }
        for (int i = 512; i < 1024; i++) { x[i] = (i % 256 == 7) ? 100.0f : 1e-6f * (i % 5); }
        for (int i = 1024; i < 1536; i++) { float g = gauss(); x[i] = g * g * g * 0.02f; }
        importance(w, 512, 0);
        emit(f, 3, 512, x, pass ? w : NULL);
    }

    fclose(f);
    free(x);
    free(w);
    return 0;
}
