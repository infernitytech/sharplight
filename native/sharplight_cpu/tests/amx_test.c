// #2036: checks slcpu_amx_gemm_s8 / slcpu_amx_gemm_bf16 against scalar references (edge rows / columns, K tails, column ranges, extreme
// codes; also the scalar reference kernel, which runs everywhere) and times 1576 x 768 x 3072 (best of 10). Skips (exit 0) on CPUs without AMX. Without AMX hardware it runs under Intel SDE:
// SLCPU_TEST_RUNNER="sde64 -spr --" build.sh linux-x64 --test.
#include "sharplight_cpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static float bf16_value(float value)
{
    // The packing rounds to nearest even; the reference uses the same rounding.
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    bits &= 0xffff0000u;
    float r;
    memcpy(&r, &bits, sizeof(r));
    return r;
}

static int check_s8(int m, int n, int k, int n0, int n1, int extreme, int reference)
{
    int lda = k + 5;
    int8_t *a = malloc((size_t)m * lda), *w = malloc((size_t)n * k);
    for (long i = 0; i < (long)m * lda; i++)
    {
        a[i] = extreme ? (i % 3 == 0 ? -128 : 127) : (int8_t)(rand() % 256 - 128);
    }

    for (long i = 0; i < (long)n * k; i++)
    {
        w[i] = extreme ? (i % 2 == 0 ? -128 : -127) : (int8_t)(rand() % 256 - 128);
    }

    int8_t *pa = malloc((size_t)slcpu_amx_packed_bytes_s8(m, k)), *pb = malloc((size_t)slcpu_amx_packed_bytes_s8(n, k));
    slcpu_amx_pack_a_s8(a, lda, m, k, pa);
    slcpu_amx_pack_b_s8(w, k, n, k, pb);
    int ldc = n + 3;
    float *c = malloc(sizeof(float) * (size_t)(m + 1) * ldc);
    for (long i = 0; i < (long)(m + 1) * ldc; i++)
    {
        c[i] = -1.5f;
    }

    (reference ? slcpu_amx_reference_gemm_s8 : slcpu_amx_gemm_s8)(pa, m, k, pb, n0, n1, c, ldc);
    int bad = 0;
    for (int i = 0; i < m + 1 && bad < 5; i++)
    {
        for (int j = 0; j < ldc && bad < 5; j++)
        {
            float expected = -1.5f;
            if (i < m && j >= n0 && j < n1)
            {
                int32_t sum = 0;
                for (int q = 0; q < k; q++)
                {
                    sum += a[(long)i * lda + q] * w[(long)j * k + q];
                }

                expected = (float)sum;
            }

            if (c[(long)i * ldc + j] != expected)
            {
                printf("s8 m=%d n=%d k=%d [%d,%d): c[%d][%d] = %g, expected %g\n", m, n, k, n0, n1, i, j, c[(long)i * ldc + j], expected);
                bad++;
            }
        }
    }

    free(a);
    free(w);
    free(pa);
    free(pb);
    free(c);
    return bad;
}

static int check_bf16(int m, int n, int k, int n0, int n1)
{
    int lda = k + 3;
    float *a = malloc(sizeof(float) * (size_t)m * lda), *w = malloc(sizeof(float) * (size_t)n * k);
    for (long i = 0; i < (long)m * lda; i++)
    {
        a[i] = (float)rand() / RAND_MAX * 2 - 1;
    }

    for (long i = 0; i < (long)n * k; i++)
    {
        w[i] = (float)rand() / RAND_MAX * 2 - 1;
    }

    uint16_t *pa = malloc((size_t)slcpu_amx_packed_bytes_bf16(m, k)), *pb = malloc((size_t)slcpu_amx_packed_bytes_bf16(n, k));
    slcpu_amx_pack_a_bf16(a, lda, m, k, pa);
    slcpu_amx_pack_b_bf16_f32(w, k, n, k, pb);
    // The bf16-weight packing must give the same bytes as the f32 one for weights already in bf16.
    uint16_t *w16 = malloc(sizeof(uint16_t) * (size_t)n * k);
    for (long i = 0; i < (long)n * k; i++)
    {
        float r = bf16_value(w[i]);
        uint32_t bits;
        memcpy(&bits, &r, sizeof(bits));
        w16[i] = (uint16_t)(bits >> 16);
    }

    uint16_t *pb16 = malloc((size_t)slcpu_amx_packed_bytes_bf16(n, k));
    slcpu_amx_pack_b_bf16(w16, k, n, k, pb16);
    int bad = memcmp(pb, pb16, (size_t)slcpu_amx_packed_bytes_bf16(n, k)) != 0;
    if (bad)
    {
        printf("bf16 n=%d k=%d: bf16 and f32 weight packings differ\n", n, k);
    }

    int ldc = n + 1;
    float *c = malloc(sizeof(float) * (size_t)(m + 1) * ldc);
    for (long i = 0; i < (long)(m + 1) * ldc; i++)
    {
        c[i] = -1.5f;
    }

    slcpu_amx_gemm_bf16(pa, m, k, pb, n0, n1, c, ldc);
    for (int i = 0; i < m + 1 && bad < 5; i++)
    {
        for (int j = 0; j < ldc && bad < 5; j++)
        {
            double expected = -1.5;
            double magnitude = 0;
            if (i < m && j >= n0 && j < n1)
            {
                expected = 0;
                for (int q = 0; q < k; q++)
                {
                    double p = (double)bf16_value(a[(long)i * lda + q]) * bf16_value(w[(long)j * k + q]);
                    expected += p;
                    magnitude += fabs(p);
                }
            }

            // The tile unit sums the exact bf16 products in f32 (order and rounding of its own): a bound relative to the sum of |products|.
            double got = c[(long)i * ldc + j];
            if (fabs(got - expected) > 1e-5 * (magnitude + 1) * 4)
            {
                printf("bf16 m=%d n=%d k=%d [%d,%d): c[%d][%d] = %g, expected %g\n", m, n, k, n0, n1, i, j, got, expected);
                bad++;
            }
        }
    }

    free(a);
    free(w);
    free(w16);
    free(pa);
    free(pb);
    free(pb16);
    free(c);
    return bad;
}

static void bench(void)
{
    int m = 1576, n = 768, k = 3072;
    int8_t *a = malloc((size_t)m * k), *w = malloc((size_t)n * k);
    for (long i = 0; i < (long)m * k; i++)
    {
        a[i] = (int8_t)(rand() % 256 - 128);
    }

    for (long i = 0; i < (long)n * k; i++)
    {
        w[i] = (int8_t)(rand() % 256 - 128);
    }

    int8_t *pa = malloc((size_t)slcpu_amx_packed_bytes_s8(m, k)), *pb = malloc((size_t)slcpu_amx_packed_bytes_s8(n, k));
    slcpu_amx_pack_a_s8(a, k, m, k, pa);
    slcpu_amx_pack_b_s8(w, k, n, k, pb);
    float *c = malloc(sizeof(float) * (size_t)m * n);
    double best = 1e9;
    for (int r = 0; r < 10; r++)
    {
        double t0 = now();
        slcpu_amx_gemm_s8(pa, m, k, pb, 0, n, c, n);
        double t = now() - t0;
        best = t < best ? t : best;
    }

    printf("s8 %dx%dx%d one thread: %.3f ms, %.2f TOP/s\n", m, n, k, best * 1e3, 2.0 * m * n * k / best / 1e12);
    free(a);
    free(w);
    free(pa);
    free(pb);
    free(c);
}

int main(int argc, char **argv)
{
    // The scalar reference on the same layouts runs everywhere (it is what the managed tests use without AMX).
    srand(2035);
    int reference_bad = check_s8(33, 100, 160, 32, 70, 0, 1) + check_s8(70, 65, 1024, 0, 65, 1, 1);
    printf(reference_bad == 0 ? "reference int8 kernel matches\n" : "reference int8 kernel: %d mismatches\n", reference_bad);
    if (reference_bad != 0)
    {
        return 1;
    }

    int features = slcpu_amx_features();
    if ((features & (SLCPU_AMX_INT8 | SLCPU_AMX_BF16)) != (SLCPU_AMX_INT8 | SLCPU_AMX_BF16))
    {
        printf("skipped: no AMX-INT8 / AMX-BF16 (features %d)\n", features);
        return 0;
    }

    int init = slcpu_amx_init();
    if (init != 0)
    {
        printf("slcpu_amx_init failed: %d\n", init);
        return 1;
    }

    srand(2036);
    int bad = 0;
    // Edge rows (1, 15, 16, 17, 31, 33), edge columns (1, 16, 17, 33), K tails (32, 96 = 64 + 32) and column ranges from a panel start.
    int shapes[][5] = {
        { 1, 1, 64, 0, 1 }, { 15, 16, 32, 0, 16 }, { 16, 17, 96, 0, 17 }, { 17, 33, 128, 0, 33 }, { 31, 64, 160, 32, 64 },
        { 33, 100, 256, 32, 70 }, { 64, 96, 1024, 0, 96 }, { 70, 65, 4096, 32, 65 },
    };
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++)
    {
        int *v = shapes[s];
        bad += check_s8(v[0], v[1], v[2], v[3], v[4], 0, 0);
        bad += check_bf16(v[0], v[1], v[2], v[3], v[4]);
    }

    bad += check_s8(40, 48, 4096, 0, 48, 1, 0);
    bad += check_s8(33, 40, SLCPU_MAX_K, 0, 40, 1, 0);
    printf(bad == 0 ? "AMX int8 / bf16 GEMMs match the references\n" : "AMX GEMMs: %d mismatches\n", bad);
    if (bad == 0 && (argc < 2 || strcmp(argv[1], "--no-bench") != 0))
    {
        bench();
    }

    return bad == 0 ? 0 : 1;
}
