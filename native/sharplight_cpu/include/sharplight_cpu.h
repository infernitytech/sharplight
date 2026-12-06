// Sharplight's native CPU kernels (#1803): the SME int8 GEMM of Apple M4 and later. .NET 11 has no SME intrinsics, so Sharplight.Cpu
// calls this library where hw.optional.arm.FEAT_SME is 1 and falls back to its managed kernels when the library is missing.
//
// Layouts (32 = two 512-bit streaming vectors of int32 lanes; one K step is 4 values):
//   A packed: [ceil(M/32)][K/4][32 rows][4]   int8, rows past M are don't-care (their outputs are never stored)
//   B packed: [ceil(N/32)][K/4][32 cols][4]   int8, columns past N are zero
// K must be a multiple of 4 and at most SLCPU_MAX_K (int32 sums of int8 · int8 cannot overflow below it).
#ifndef SHARPLIGHT_CPU_H
#define SHARPLIGHT_CPU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SLCPU_ABI_VERSION 1
#define SLCPU_MAX_K 131072

#if defined(_WIN32)
#define SLCPU_API __declspec(dllexport)
#else
#define SLCPU_API __attribute__((visibility("default")))
#endif

// ABI version of the library (SLCPU_ABI_VERSION); callable on every CPU.
SLCPU_API int32_t slcpu_abi_version(void);

// Streaming vector length in bytes (64 on Apple M4 / M6). Call only where FEAT_SME is present: the kernels below need 64.
SLCPU_API int32_t slcpu_sme_vector_bytes(void);

// Bytes of the packed A of m rows / packed B of n columns.
SLCPU_API int64_t slcpu_sme_packed_bytes(int32_t rows, int32_t k);

// Packs m rows of k int8 values (row i at a + i * lda) into the A layout (rows past m are zero).
SLCPU_API void slcpu_sme_pack_a(const int8_t *a, int64_t lda, int32_t m, int32_t k, int8_t *dst);

// Packs n weight rows of k int8 values (row j at w + j * ldw) into the B layout.
SLCPU_API void slcpu_sme_pack_b(const int8_t *w, int64_t ldw, int32_t n, int32_t k, int8_t *dst);

// c[i * ldc + j] = (float) sum_k A[i][k] * B[j][k] for rows i < m and columns j in [n0, n1), summed in int32 over all of K and
// converted once. n0 is a multiple of 32; b is the whole packed B (panel n0 / 32 is read first). Enters streaming mode once.
SLCPU_API void slcpu_sme_gemm_s8(const int8_t *a, int32_t m, int32_t k, const int8_t *b, int32_t n0, int32_t n1, float *c, int64_t ldc);

#ifdef __cplusplus
}
#endif

#endif
