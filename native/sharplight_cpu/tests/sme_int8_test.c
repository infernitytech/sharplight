// #1803: checks slcpu_sme_gemm_s8 against a scalar int32 reference (edge rows / columns, column ranges, extreme codes) and times
// 1576 x 768 x 3072 (best of 20). Skips (exit 0) on CPUs without SME.
#include "sharplight_cpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <sys/sysctl.h>
#include <time.h>

static int has_sme(void)
{
    int value = 0;
    size_t size = sizeof(value);
    return sysctlbyname("hw.optional.arm.FEAT_SME", &value, &size, NULL, 0) == 0 && value == 1;
}

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static int check(int m, int n, int k, int n0, int n1, int extreme)
{
    int8_t *a = malloc((size_t)m * k), *w = malloc((size_t)n * k);
    for (long i = 0; i < (long)m * k; i++)
    {
        a[i] = extreme ? (i % 3 == 0 ? -128 : 127) : (int8_t)(rand() % 256 - 128);
    }

    for (long i = 0; i < (long)n * k; i++)
    {
        w[i] = extreme ? (i % 2 == 0 ? -128 : -127) : (int8_t)(rand() % 256 - 128);
    }

    int8_t *pa = malloc((size_t)slcpu_sme_packed_bytes(m, k)), *pb = malloc((size_t)slcpu_sme_packed_bytes(n, k));
    slcpu_sme_pack_a(a, k, m, k, pa);
    slcpu_sme_pack_b(w, k, n, k, pb);
    int ldc = n + 3;
    float *c = malloc(sizeof(float) * (size_t)(m + 1) * ldc);
    for (long i = 0; i < (long)(m + 1) * ldc; i++)
    {
        c[i] = -1.5f;
    }

    slcpu_sme_gemm_s8(pa, m, k, pb, n0, n1, c, ldc);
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
                    sum += a[(long)i * k + q] * w[(long)j * k + q];
                }

                expected = (float)sum;
            }

            if (c[(long)i * ldc + j] != expected)
            {
                printf("  m=%d n=%d k=%d [%d,%d): c[%d][%d] = %g, expected %g\n", m, n, k, n0, n1, i, j, c[(long)i * ldc + j], expected);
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

int main(void)
{
    printf("slcpu abi %d\n", slcpu_abi_version());
    if (!has_sme())
    {
        printf("no SME on this CPU: skipped\n");
        return 0;
    }

    printf("streaming vector bytes %d\n", slcpu_sme_vector_bytes());
    if (slcpu_sme_vector_bytes() != 64)
    {
        printf("kernels need 64-byte streaming vectors: skipped\n");
        return 0;
    }

    int bad = 0;
    bad += check(1, 1, 4, 0, 1, 0);
    bad += check(32, 32, 64, 0, 32, 0);
    bad += check(37, 70, 96, 0, 70, 0);
    bad += check(37, 70, 96, 32, 70, 0);
    bad += check(37, 70, 96, 32, 64, 0);
    bad += check(100, 45, 256, 0, 45, 0);
    bad += check(17, 33, 4096, 0, 33, 1);
    if (bad > 0)
    {
        printf("FAILED\n");
        return 1;
    }

    printf("exact: ok\n");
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

    int8_t *pa = malloc((size_t)slcpu_sme_packed_bytes(m, k)), *pb = malloc((size_t)slcpu_sme_packed_bytes(n, k));
    slcpu_sme_pack_a(a, k, m, k, pa);
    slcpu_sme_pack_b(w, k, n, k, pb);
    float *c = malloc(sizeof(float) * (size_t)m * n);
    double best = 1e9;
    for (int r = 0; r < 20; r++)
    {
        double t0 = now();
        slcpu_sme_gemm_s8(pa, m, k, pb, 0, n, c, n);
        double t = now() - t0;
        best = t < best ? t : best;
    }

    printf("%dx%dx%d: %.3f ms (%.2f TOP/s), one thread\n", m, n, k, best * 1e3, 2.0 * m * n * k / best * 1e-12);
    return 0;
}
