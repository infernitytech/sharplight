// Sharplight's native CPU kernels: the SME int8 GEMM of Apple M4 and later (#1803, src/sme_int8.c, osx-arm64) and the AMX int8 / bf16
// GEMMs of Intel Xeon 4th gen and later (#2036, src/amx.c, linux-x64). .NET 11 has neither SME nor AMX intrinsics, so Sharplight.Cpu calls
// this library where the CPU has the unit and falls back to its managed kernels when the library is missing. Each platform builds one of
// the two files; both define slcpu_abi_version.
//
// SME layouts (32 = two 512-bit streaming vectors of int32 lanes; one K step is 4 values):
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

// ---- SME (#1803), osx-arm64 only.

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

// ---- AMX (#2036): int8 and bf16 GEMMs on the tile unit of Intel Xeon 4th gen (Sapphire Rapids) and later, Linux x64 only.
//
// Layouts (32 = two 16-row / 16-column tiles; kp = K rounded up to 64 int8 or 32 bf16 values, zero past K):
//   A packed (int8): [ceil(M/32) * 32 rows][kp]                 row-major, rows past M zero
//   B packed (int8): [ceil(N/16) panels][kp/4][16 cols][4]      columns past N zero (VNNI quads: one 1 KB tile per K step of 64)
//   A packed (bf16): [ceil(M/32) * 32 rows][kp]                 row-major bf16
//   B packed (bf16): [ceil(N/16) panels][kp/2][16 cols][2]      bf16 VNNI pairs
// K is at most SLCPU_MAX_K for int8. Call slcpu_amx_init once per process before any GEMM (the threads calling the GEMMs may be any).

#define SLCPU_AMX_BLOCK 32
#define SLCPU_AMX_TILE 1
#define SLCPU_AMX_INT8 2
#define SLCPU_AMX_BF16 4

// SLCPU_AMX_* bits the CPU reports (CPUID leaf 7 and the OS-enabled tile state in XCR0); 0 on CPUs without AMX. Callable on every x64 CPU.
SLCPU_API int32_t slcpu_amx_features(void);

// Asks Linux for the tile data state (arch_prctl ARCH_REQ_XCOMP_PERM, process-wide): 0 when granted, a negative errno otherwise
// (-ENODEV without AMX). The GEMMs below fault (SIGILL) without it.
SLCPU_API int32_t slcpu_amx_init(void);

// Bytes of the packed A of m rows / packed B of n columns.
SLCPU_API int64_t slcpu_amx_packed_bytes_s8(int32_t rows, int32_t k);
SLCPU_API int64_t slcpu_amx_packed_bytes_bf16(int32_t rows, int32_t k);

SLCPU_API void slcpu_amx_pack_a_s8(const int8_t *a, int64_t lda, int32_t m, int32_t k, int8_t *dst);
SLCPU_API void slcpu_amx_pack_b_s8(const int8_t *w, int64_t ldw, int32_t n, int32_t k, int8_t *dst);

// f32 activations / f32 or bf16 weights into the bf16 layouts (f32 rounded to nearest even).
SLCPU_API void slcpu_amx_pack_a_bf16(const float *a, int64_t lda, int32_t m, int32_t k, uint16_t *dst);
SLCPU_API void slcpu_amx_pack_b_bf16(const uint16_t *w, int64_t ldw, int32_t n, int32_t k, uint16_t *dst);
SLCPU_API void slcpu_amx_pack_b_bf16_f32(const float *w, int64_t ldw, int32_t n, int32_t k, uint16_t *dst);

// c[i * ldc + j] = sum_k A[i][k] * B[j][k] for rows i < m and columns j in [n0, n1); n0 is a multiple of 32, b the whole packed B.
// int8: summed in int32 over all of K and converted once. bf16: products summed in f32 by the tile unit. One tile configuration per call
// (on the calling thread), released at the end.
SLCPU_API void slcpu_amx_gemm_s8(const int8_t *a, int32_t m, int32_t k, const int8_t *b, int32_t n0, int32_t n1, float *c, int64_t ldc);
SLCPU_API void slcpu_amx_gemm_bf16(const uint16_t *a, int32_t m, int32_t k, const uint16_t *b, int32_t n0, int32_t n1, float *c, int64_t ldc);

// Scalar form of slcpu_amx_gemm_s8 on the same layouts, for tests of the callers on CPUs without AMX (no slcpu_amx_init needed).
SLCPU_API void slcpu_amx_reference_gemm_s8(const int8_t *a, int32_t m, int32_t k, const int8_t *b, int32_t n0, int32_t n1, float *c, int64_t ldc);

#ifdef __cplusplus
}
#endif

#endif
