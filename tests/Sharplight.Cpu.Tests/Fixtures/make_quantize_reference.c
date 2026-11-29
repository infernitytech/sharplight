// Generates Fixtures/ggml_quantize_ref.bin: deterministic f32 inputs and the bytes of ggml's reference quantizers
// (quantize_row_{q4_0,q4_1,q5_0,q5_1,q8_0,q4_K,q5_K,q6_K}_ref from ggml-quants.c), and with --ext Fixtures/ggml_quantize_ext_ref.bin:
// the same inputs plus one importance vector per case, the bytes of quantize_row_{q2_K,q3_K,iq4_nl,iq4_xs}_ref and those of
// quantize_<type>(row, dst, 1, cols, importance) (the quantize_row_*_impl importance-matrix paths).
//
// Usage (LLAMA = a llama.cpp checkout):
//   gcc -O2 -ffp-contract=off -I$LLAMA/ggml/include -I$LLAMA/ggml/src make_quantize_reference.c $LLAMA/ggml/src/ggml-quants.c -lm -o mkref
//   ./mkref ggml_quantize_ref.bin
//   ./mkref --ext ggml_quantize_ext_ref.bin
//   ./mkref --iq ggml_quantize_iq_ref.bin
// (-ffp-contract=off keeps the float arithmetic unfused, as the C# port computes it.)
//
// File: int32 caseCount; per case: int32 rows, int32 cols, float[rows*cols] input; then for each of the 8 formats in the order
// below: int32 ggml type id, byte[rows * cols / blockSize * blockBytes] (rows quantized independently and concatenated).
// --ext file: int32 caseCount; per case: int32 rows, int32 cols, float[rows*cols] input, float[cols] importance; then the 4
// reference formats of kExtRef, the 11 importance formats of kImportance and quantize_iq4_nl without weights, each as int32 ggml type id + bytes as above.
// --iq file (the 1-3 bit grid formats, #308): int32 caseCount; per case: int32 rows, int32 cols, float[rows*cols] input, float[cols]
// importance (the --ext vectors); then the 7 formats of kIq with importance, then the 4 of them that take NULL weights (kIqNoWeights,
// llama-quantize without --imatrix), each as int32 ggml type id + bytes. Every row is quantized twice over differently filled
// destinations and must come out equal (no bytes left unwritten).
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "ggml.h"
#include "ggml-quants.h"

// ggml-quants.c references these; they are unused by the reference quantizers.
void ggml_abort(const char * file, int line, const char * fmt, ...) { fprintf(stderr, "abort %s:%d\n", file, line); abort(); }
static int block_size(enum ggml_type t);
static int block_bytes(enum ggml_type t);
size_t ggml_row_size(enum ggml_type t, int64_t n) { return (size_t)(n / block_size(t)) * block_bytes(t); }
size_t ggml_type_size(enum ggml_type t) { return block_bytes(t); }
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

typedef size_t (*quant_imp_fn)(const float *, void *, int64_t, int64_t, const float *);
static const struct { int id; int bs; int bb; quant_fn fn; } kExtRef[] = {
    { GGML_TYPE_Q2_K, 256, 84, (quant_fn)quantize_row_q2_K_ref },
    { GGML_TYPE_Q3_K, 256, 110, (quant_fn)quantize_row_q3_K_ref },
    { GGML_TYPE_IQ4_NL, 32, 18, (quant_fn)quantize_row_iq4_nl_ref },
    { GGML_TYPE_IQ4_XS, 256, 136, (quant_fn)quantize_row_iq4_xs_ref },
};
static const struct { int id; int bs; int bb; quant_imp_fn fn; } kImportance[] = {
    { GGML_TYPE_Q4_0, 32, 18, quantize_q4_0 },
    { GGML_TYPE_Q4_1, 32, 20, quantize_q4_1 },
    { GGML_TYPE_Q5_0, 32, 22, quantize_q5_0 },
    { GGML_TYPE_Q5_1, 32, 24, quantize_q5_1 },
    { GGML_TYPE_Q2_K, 256, 84, quantize_q2_K },
    { GGML_TYPE_Q3_K, 256, 110, quantize_q3_K },
    { GGML_TYPE_Q4_K, 256, 144, quantize_q4_K },
    { GGML_TYPE_Q5_K, 256, 176, quantize_q5_K },
    { GGML_TYPE_Q6_K, 256, 210, quantize_q6_K },
    { GGML_TYPE_IQ4_NL, 32, 18, quantize_iq4_nl },
    { GGML_TYPE_IQ4_XS, 256, 136, quantize_iq4_xs },
};

static const struct { int id; int bs; int bb; quant_imp_fn fn; } kIq[] = {
    { GGML_TYPE_IQ2_XXS, 256, 66, quantize_iq2_xxs },
    { GGML_TYPE_IQ2_XS, 256, 74, quantize_iq2_xs },
    { GGML_TYPE_IQ2_S, 256, 82, quantize_iq2_s },
    { GGML_TYPE_IQ3_XXS, 256, 98, quantize_iq3_xxs },
    { GGML_TYPE_IQ3_S, 256, 110, quantize_iq3_s },
    { GGML_TYPE_IQ1_S, 256, 50, quantize_iq1_s },
    { GGML_TYPE_IQ1_M, 256, 56, quantize_iq1_m },
};
static const int kIqNoWeights[] = { 2, 3, 4, 6 }; // indices into kIq: iq2_s, iq3_xxs, iq3_s, iq1_m

static int block_size(enum ggml_type t) {
    for (size_t i = 0; i < sizeof(kImportance) / sizeof(kImportance[0]); i++) { if (kImportance[i].id == (int)t) { return kImportance[i].bs; } }
    for (size_t i = 0; i < sizeof(kIq) / sizeof(kIq[0]); i++) { if (kIq[i].id == (int)t) { return kIq[i].bs; } }
    abort();
}
static int block_bytes(enum ggml_type t) {
    for (size_t i = 0; i < sizeof(kImportance) / sizeof(kImportance[0]); i++) { if (kImportance[i].id == (int)t) { return kImportance[i].bb; } }
    for (size_t i = 0; i < sizeof(kIq) / sizeof(kIq[0]); i++) { if (kIq[i].id == (int)t) { return kIq[i].bb; } }
    abort();
}

static int s_ext = 0;
static int s_case = 0;
static uint32_t s_imp = 777;
static float rnd_imp(void) { s_imp = s_imp * 1664525u + 1013904223u; return ((s_imp >> 8) & 0xFFFF) / 65536.0f; }

// Importance per column, like mean squared activations: log-uniform over ~4 orders of magnitude, every 23rd column tiny; case 2 has
// all-equal weights. Drawn from its own generator so the inputs stay those of the base fixture.
static void make_importance(float * w, int cols) {
    for (int i = 0; i < cols; i++) {
        float v = powf(10.0f, 4.0f * rnd_imp() - 2.0f);
        w[i] = s_case == 2 ? 0.25f : (i % 23 == 5 ? 1e-7f * (1 + i % 3) : v);
    }
}

// quantize_row_iq4_nl_ref stores the codes of the previous block for an all-zero block (d = 0), and reads uninitialized memory when
// the row starts with such blocks; those qs bytes (which decode to 0 either way) are written as 0 to keep the file reproducible.
static void clear_undefined_iq4_nl(uint8_t * q, int blocks) {
    for (int b = 0; b < blocks; b++) {
        uint16_t d;
        memcpy(&d, q + 18 * b, 2);
        if ((d & 0x7FFF) != 0) {
            return;
        }
        memset(q + 18 * b + 2, 0, 16);
    }
}

static void emit_ext(FILE * f, int rows, int cols, const float * x) {
    fwrite(&rows, 4, 1, f);
    fwrite(&cols, 4, 1, f);
    fwrite(x, 4, (size_t)rows * cols, f);
    float * w = malloc((size_t)cols * 4);
    make_importance(w, cols);
    fwrite(w, 4, cols, f);
    for (size_t t = 0; t < sizeof(kExtRef) / sizeof(kExtRef[0]); t++) {
        int id = kExtRef[t].id;
        fwrite(&id, 4, 1, f);
        size_t rb = (size_t)cols / kExtRef[t].bs * kExtRef[t].bb;
        uint8_t * q = calloc(rb, 1);
        for (int r = 0; r < rows; r++) {
            memset(q, 0xA5, rb);
            kExtRef[t].fn(x + (size_t)r * cols, q, cols);
            if (id == GGML_TYPE_IQ4_NL) {
                clear_undefined_iq4_nl(q, cols / 32);
            }
            fwrite(q, 1, rb, f);
        }
        free(q);
    }
    for (size_t t = 0; t < sizeof(kImportance) / sizeof(kImportance[0]); t++) {
        int id = kImportance[t].id;
        fwrite(&id, 4, 1, f);
        size_t rb = (size_t)cols / kImportance[t].bs * kImportance[t].bb;
        uint8_t * q = calloc(rb, 1);
        for (int r = 0; r < rows; r++) {
            memset(q, 0xA5, rb);
            kImportance[t].fn(x + (size_t)r * cols, q, 1, cols, w);
            fwrite(q, 1, rb, f);
        }
        free(q);
    }
    // quantize_iq4_nl without weights (what llama-quantize runs; its scale search differs from quantize_row_iq4_nl_ref).
    {
        int id = GGML_TYPE_IQ4_NL;
        fwrite(&id, 4, 1, f);
        size_t rb = (size_t)cols / 32 * 18;
        uint8_t * q = calloc(rb, 1);
        for (int r = 0; r < rows; r++) {
            memset(q, 0xA5, rb);
            quantize_iq4_nl(x + (size_t)r * cols, q, 1, cols, NULL);
            fwrite(q, 1, rb, f);
        }
        free(q);
    }
    free(w);
}

static void emit_iq_format(FILE * f, int t, int rows, int cols, const float * x, const float * w) {
    int id = kIq[t].id;
    fwrite(&id, 4, 1, f);
    size_t rb = (size_t)cols / kIq[t].bs * kIq[t].bb;
    uint8_t * q = calloc(rb, 1);
    uint8_t * q2 = calloc(rb, 1);
    for (int r = 0; r < rows; r++) {
        memset(q, 0xA5, rb);
        memset(q2, 0x5A, rb);
        kIq[t].fn(x + (size_t)r * cols, q, 1, cols, w);
        kIq[t].fn(x + (size_t)r * cols, q2, 1, cols, w);
        if (memcmp(q, q2, rb) != 0) {
            fprintf(stderr, "type %d case %d row %d: output depends on the destination's old bytes\n", id, s_case, r);
            abort();
        }
        fwrite(q, 1, rb, f);
    }
    free(q);
    free(q2);
}

static void emit_iq(FILE * f, int rows, int cols, const float * x) {
    fwrite(&rows, 4, 1, f);
    fwrite(&cols, 4, 1, f);
    fwrite(x, 4, (size_t)rows * cols, f);
    float * w = malloc((size_t)cols * 4);
    make_importance(w, cols);
    fwrite(w, 4, cols, f);
    for (size_t t = 0; t < sizeof(kIq) / sizeof(kIq[0]); t++) {
        emit_iq_format(f, (int)t, rows, cols, x, w);
    }
    for (size_t t = 0; t < sizeof(kIqNoWeights) / sizeof(kIqNoWeights[0]); t++) {
        emit_iq_format(f, kIqNoWeights[t], rows, cols, x, NULL);
    }
    free(w);
}

static void emit(FILE * f, int rows, int cols, const float * x) {
    s_case++;
    if (s_ext == 2) {
        emit_iq(f, rows, cols, x);
        return;
    }
    if (s_ext) {
        emit_ext(f, rows, cols, x);
        return;
    }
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
    if (argc > 2 && strcmp(argv[1], "--ext") == 0) {
        s_ext = 1;
        argv++;
    } else if (argc > 2 && strcmp(argv[1], "--iq") == 0) {
        s_ext = 2;
        argv++;
        iq2xs_init_impl(GGML_TYPE_IQ2_XXS);
        iq2xs_init_impl(GGML_TYPE_IQ2_XS);
        iq2xs_init_impl(GGML_TYPE_IQ2_S);
        iq2xs_init_impl(GGML_TYPE_IQ1_S);
        iq2xs_init_impl(GGML_TYPE_IQ1_M);
        iq3xs_init_impl(256);
        iq3xs_init_impl(512);
    }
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
