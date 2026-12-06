// #1803: int8 · int8 -> int32 GEMM on the SME unit of Apple M4 and later (svmopa_za32_s8, four 16x16 int32 ZA tiles = 32x32 outputs per
// K step of 4), from #1795's prototype (bench/arm64/int8_gemm/int8_gemm.c, ~4 TOP/s from one thread on the M6). Built with
// -mcpu=apple-m1+sme (build.sh): Apple cores have no SVE outside streaming mode, so -march=armv9.2-a code SIGILLs; only slcpu_abi_version
// may run on cores without SME.
#include "sharplight_cpu.h"

#include <arm_sme.h>
#include <string.h>

int32_t slcpu_abi_version(void)
{
    return SLCPU_ABI_VERSION;
}

int32_t slcpu_sme_vector_bytes(void)
{
    return (int32_t)svcntsb();
}

int64_t slcpu_sme_packed_bytes(int32_t rows, int32_t k)
{
    return (int64_t)((rows + 31) / 32) * 32 * k;
}

static void pack(const int8_t *src, int64_t ld, int32_t count, int32_t k, int8_t *dst)
{
    int32_t blocks = (count + 31) / 32;
    for (int32_t t = 0; t < blocks; t++)
    {
        int8_t *block = dst + (int64_t)t * 32 * k;
        for (int32_t r = 0; r < 32; r++)
        {
            int32_t row = t * 32 + r;
            if (row >= count)
            {
                for (int32_t s = 0; s < k / 4; s++)
                {
                    memset(block + (int64_t)s * 128 + r * 4, 0, 4);
                }

                continue;
            }

            const int8_t *x = src + row * ld;
            for (int32_t s = 0; s < k / 4; s++)
            {
                memcpy(block + (int64_t)s * 128 + r * 4, x + s * 4, 4);
            }
        }
    }
}

void slcpu_sme_pack_a(const int8_t *a, int64_t lda, int32_t m, int32_t k, int8_t *dst)
{
    pack(a, lda, m, k, dst);
}

void slcpu_sme_pack_b(const int8_t *w, int64_t ldw, int32_t n, int32_t k, int8_t *dst)
{
    pack(w, ldw, n, k, dst);
}

// One streaming-mode entry for the whole column range: per 32-column panel (its packed B, 32 x K bytes, stays in L1 / L2) every
// 32-row block of A, then the ZA tiles are read out row by row, converted to f32 and stored under row / column predicates.
__arm_locally_streaming __arm_new("za") void slcpu_sme_gemm_s8(const int8_t *a, int32_t m, int32_t k, const int8_t *b, int32_t n0, int32_t n1,
    float *c, int64_t ldc)
{
    svbool_t all = svptrue_b8();
    svbool_t all32 = svptrue_b32();
    int32_t steps = k / 4;
    int32_t mblocks = (m + 31) / 32;
    for (int32_t col = n0; col < n1; col += 32)
    {
        const int8_t *panel = b + (int64_t)col * k;
        svbool_t p0 = svwhilelt_b32_s32(col, n1);
        svbool_t p1 = svwhilelt_b32_s32(col + 16, n1);
        for (int32_t mt = 0; mt < mblocks; mt++)
        {
            const int8_t *pa = a + (int64_t)mt * 32 * k;
            const int8_t *pb = panel;
            svzero_za();
            for (int32_t s = 0; s < steps; s++)
            {
                svint8_t za0 = svld1_s8(all, pa);
                svint8_t za1 = svld1_s8(all, pa + 64);
                svint8_t zb0 = svld1_s8(all, pb);
                svint8_t zb1 = svld1_s8(all, pb + 64);
                svmopa_za32_s8_m(0, all, all, za0, zb0);
                svmopa_za32_s8_m(1, all, all, za0, zb1);
                svmopa_za32_s8_m(2, all, all, za1, zb0);
                svmopa_za32_s8_m(3, all, all, za1, zb1);
                pa += 128;
                pb += 128;
            }

            int32_t row0 = mt * 32;
            int32_t top = m - row0 < 16 ? m - row0 : 16;
            int32_t bottom = m - row0 - 16 < 16 ? m - row0 - 16 : 16;
            for (int32_t r = 0; r < top; r++)
            {
                float *c0 = c + (int64_t)(row0 + r) * ldc + col;
                svst1_f32(p0, c0, svcvt_f32_s32_x(all32, svread_hor_za32_s32_m(svundef_s32(), all32, 0, r)));
                svst1_f32(p1, c0 + 16, svcvt_f32_s32_x(all32, svread_hor_za32_s32_m(svundef_s32(), all32, 1, r)));
            }

            for (int32_t r = 0; r < bottom; r++)
            {
                float *c1 = c + (int64_t)(row0 + 16 + r) * ldc + col;
                svst1_f32(p0, c1, svcvt_f32_s32_x(all32, svread_hor_za32_s32_m(svundef_s32(), all32, 2, r)));
                svst1_f32(p1, c1 + 16, svcvt_f32_s32_x(all32, svread_hor_za32_s32_m(svundef_s32(), all32, 3, r)));
            }
        }
    }
}
