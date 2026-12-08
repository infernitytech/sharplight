// #1795: int8 GEMM throughput on Apple M4+ / M6 — NEON sdot vs NEON i8mm smmla vs SME smopa vs Accelerate sgemm (reference).
// C[M][N] = A[M][K] · B[N][K]ᵀ with prepacked operands, int8 x int8 -> int32 ("raw"), and the Q8_0 form ("q8": per 32 values of K an f32
// scale per row of A and per column of B, i.e. int32 sums are converted and scaled every 32 K values, as Sharplight's IntGemm does).
// Build: clang -O3 -march=armv9.2-a+sme2+i8mm -framework Accelerate int8_gemm.c -o int8_gemm
// Run:   ./int8_gemm [M K N] [reps]   (default 1576 768 3072, the ViT-B/16 up projection at batch 8)
#include <arm_neon.h>
#include <arm_sme.h>
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int M, K, N;
static int8_t *A, *B;          // row-major [M][K], [N][K]
static float *As, *Bs;         // Q8_0 scales [M][K/32], [N][K/32]
static int32_t *Cref;
static float *Cf, *Cfref;
static int32_t *C;

// ---- NEON sdot, 8 rows x 8 columns: A packed [M/8][K/4][8 rows][4], B packed [N/8][K/4][8 cols][4] -------------------------------------
static int8_t *Ap_dot, *Bp_dot;

static void pack_dot(void)
{
    Ap_dot = aligned_alloc(64, (size_t)M * K);
    Bp_dot = aligned_alloc(64, (size_t)N * K);
    for (int t = 0; t < M / 8; t++)
        for (int k = 0; k < K / 4; k++)
            for (int r = 0; r < 8; r++)
                memcpy(Ap_dot + ((size_t)t * K / 4 + k) * 32 + r * 4, A + (size_t)(t * 8 + r) * K + k * 4, 4);
    for (int t = 0; t < N / 8; t++)
        for (int k = 0; k < K / 4; k++)
            for (int c = 0; c < 8; c++)
                memcpy(Bp_dot + ((size_t)t * K / 4 + k) * 32 + c * 4, B + (size_t)(t * 8 + c) * K + k * 4, 4);
}

static void tile_dot(int mt, int nt, int q8)
{
    const int8_t *a = Ap_dot + (size_t)mt * 8 * K, *b = Bp_dot + (size_t)nt * 8 * K;
    int32x4_t acc[8][2];
    float32x4_t f[8][2];
    for (int r = 0; r < 8; r++)
        f[r][0] = f[r][1] = vdupq_n_f32(0);
    int gsteps = q8 ? 8 : K / 4;
    for (int g = 0; g < K / 4 / gsteps; g++)
    {
        for (int r = 0; r < 8; r++)
            acc[r][0] = acc[r][1] = vdupq_n_s32(0);
        for (int s = 0; s < gsteps; s++)
        {
            int8x16_t a0 = vld1q_s8(a), a1 = vld1q_s8(a + 16), b0 = vld1q_s8(b), b1 = vld1q_s8(b + 16);
            acc[0][0] = vdotq_laneq_s32(acc[0][0], b0, a0, 0); acc[0][1] = vdotq_laneq_s32(acc[0][1], b1, a0, 0);
            acc[1][0] = vdotq_laneq_s32(acc[1][0], b0, a0, 1); acc[1][1] = vdotq_laneq_s32(acc[1][1], b1, a0, 1);
            acc[2][0] = vdotq_laneq_s32(acc[2][0], b0, a0, 2); acc[2][1] = vdotq_laneq_s32(acc[2][1], b1, a0, 2);
            acc[3][0] = vdotq_laneq_s32(acc[3][0], b0, a0, 3); acc[3][1] = vdotq_laneq_s32(acc[3][1], b1, a0, 3);
            acc[4][0] = vdotq_laneq_s32(acc[4][0], b0, a1, 0); acc[4][1] = vdotq_laneq_s32(acc[4][1], b1, a1, 0);
            acc[5][0] = vdotq_laneq_s32(acc[5][0], b0, a1, 1); acc[5][1] = vdotq_laneq_s32(acc[5][1], b1, a1, 1);
            acc[6][0] = vdotq_laneq_s32(acc[6][0], b0, a1, 2); acc[6][1] = vdotq_laneq_s32(acc[6][1], b1, a1, 2);
            acc[7][0] = vdotq_laneq_s32(acc[7][0], b0, a1, 3); acc[7][1] = vdotq_laneq_s32(acc[7][1], b1, a1, 3);
            a += 32;
            b += 32;
        }
        if (q8)
        {
            int kb = g;
            float32x4_t w0 = vld1q_f32(Bs + 0), w1 = w0;   // column scales of this group (gathered below)
            float wc[8];
            for (int c = 0; c < 8; c++)
                wc[c] = Bs[(size_t)(nt * 8 + c) * (K / 32) + kb];
            w0 = vld1q_f32(wc);
            w1 = vld1q_f32(wc + 4);
            for (int r = 0; r < 8; r++)
            {
                float d = As[(size_t)(mt * 8 + r) * (K / 32) + kb];
                f[r][0] = vfmaq_f32(f[r][0], vcvtq_f32_s32(acc[r][0]), vmulq_n_f32(w0, d));
                f[r][1] = vfmaq_f32(f[r][1], vcvtq_f32_s32(acc[r][1]), vmulq_n_f32(w1, d));
            }
        }
    }
    for (int r = 0; r < 8; r++)
    {
        if (q8)
        {
            vst1q_f32(Cf + (size_t)(mt * 8 + r) * N + nt * 8, f[r][0]);
            vst1q_f32(Cf + (size_t)(mt * 8 + r) * N + nt * 8 + 4, f[r][1]);
        }
        else
        {
            vst1q_s32(C + (size_t)(mt * 8 + r) * N + nt * 8, acc[r][0]);
            vst1q_s32(C + (size_t)(mt * 8 + r) * N + nt * 8 + 4, acc[r][1]);
        }
    }
}

// ---- NEON i8mm smmla, 8 rows x 8 columns: A packed [M/8][K/8][8 rows][8], B packed [N/8][K/8][8 cols][8] --------------------------------
// smmla vd.4s, vn.16b, vm.16b: vd (2x2, row-major) += vn (2 rows x 8) · vm (2 cols x 8)ᵀ.
static int8_t *Ap_mm, *Bp_mm;

static void pack_mm(void)
{
    Ap_mm = aligned_alloc(64, (size_t)M * K);
    Bp_mm = aligned_alloc(64, (size_t)N * K);
    for (int t = 0; t < M / 8; t++)
        for (int k = 0; k < K / 8; k++)
            for (int r = 0; r < 8; r++)
                memcpy(Ap_mm + ((size_t)t * K / 8 + k) * 64 + r * 8, A + (size_t)(t * 8 + r) * K + k * 8, 8);
    for (int t = 0; t < N / 8; t++)
        for (int k = 0; k < K / 8; k++)
            for (int c = 0; c < 8; c++)
                memcpy(Bp_mm + ((size_t)t * K / 8 + k) * 64 + c * 8, B + (size_t)(t * 8 + c) * K + k * 8, 8);
}

static void tile_mm(int mt, int nt, int q8)
{
    const int8_t *a = Ap_mm + (size_t)mt * 8 * K, *b = Bp_mm + (size_t)nt * 8 * K;
    int32x4_t acc[4][4];   // [row pair][col pair], lanes r0c0 r0c1 r1c0 r1c1
    float32x4_t f[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            f[i][j] = vdupq_n_f32(0);
    int gsteps = q8 ? 4 : K / 8;
    for (int g = 0; g < K / 8 / gsteps; g++)
    {
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                acc[i][j] = vdupq_n_s32(0);
        for (int s = 0; s < gsteps; s++)
        {
            int8x16_t a0 = vld1q_s8(a), a1 = vld1q_s8(a + 16), a2 = vld1q_s8(a + 32), a3 = vld1q_s8(a + 48);
            int8x16_t b0 = vld1q_s8(b), b1 = vld1q_s8(b + 16), b2 = vld1q_s8(b + 32), b3 = vld1q_s8(b + 48);
            acc[0][0] = vmmlaq_s32(acc[0][0], a0, b0); acc[0][1] = vmmlaq_s32(acc[0][1], a0, b1);
            acc[0][2] = vmmlaq_s32(acc[0][2], a0, b2); acc[0][3] = vmmlaq_s32(acc[0][3], a0, b3);
            acc[1][0] = vmmlaq_s32(acc[1][0], a1, b0); acc[1][1] = vmmlaq_s32(acc[1][1], a1, b1);
            acc[1][2] = vmmlaq_s32(acc[1][2], a1, b2); acc[1][3] = vmmlaq_s32(acc[1][3], a1, b3);
            acc[2][0] = vmmlaq_s32(acc[2][0], a2, b0); acc[2][1] = vmmlaq_s32(acc[2][1], a2, b1);
            acc[2][2] = vmmlaq_s32(acc[2][2], a2, b2); acc[2][3] = vmmlaq_s32(acc[2][3], a2, b3);
            acc[3][0] = vmmlaq_s32(acc[3][0], a3, b0); acc[3][1] = vmmlaq_s32(acc[3][1], a3, b1);
            acc[3][2] = vmmlaq_s32(acc[3][2], a3, b2); acc[3][3] = vmmlaq_s32(acc[3][3], a3, b3);
            a += 64;
            b += 64;
        }
        if (q8)
        {
            // scale lanes per (row pair i, col pair j): dA[r] * dB[c] for r0c0 r0c1 r1c0 r1c1
            float da[8], db[8];
            for (int r = 0; r < 8; r++)
            {
                da[r] = As[(size_t)(mt * 8 + r) * (K / 32) + g];
                db[r] = Bs[(size_t)(nt * 8 + r) * (K / 32) + g];
            }
            for (int i = 0; i < 4; i++)
            {
                float32x4_t ra = {da[2 * i], da[2 * i], da[2 * i + 1], da[2 * i + 1]};
                for (int j = 0; j < 4; j++)
                {
                    float32x4_t cb = {db[2 * j], db[2 * j + 1], db[2 * j], db[2 * j + 1]};
                    f[i][j] = vfmaq_f32(f[i][j], vcvtq_f32_s32(acc[i][j]), vmulq_f32(ra, cb));
                }
            }
        }
    }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
        {
            size_t o0 = (size_t)(mt * 8 + 2 * i) * N + nt * 8 + 2 * j, o1 = o0 + N;
            if (q8)
            {
                vst1_f32(Cf + o0, vget_low_f32(f[i][j]));
                vst1_f32(Cf + o1, vget_high_f32(f[i][j]));
            }
            else
            {
                vst1_s32(C + o0, vget_low_s32(acc[i][j]));
                vst1_s32(C + o1, vget_high_s32(acc[i][j]));
            }
        }
}

// ---- SME smopa, 32 rows x 32 columns per call (four 16x16 int32 ZA tiles at SVL 512) -----------------------------------------------------
// A packed [M/32][K/4][32 rows][4], B packed [N/32][K/4][32 cols][4]: one K step of 4 is two 64-byte vectors per operand.
static int8_t *Ap_sme, *Bp_sme;

static void pack_sme(void)
{
    Ap_sme = aligned_alloc(64, (size_t)M * K);
    Bp_sme = aligned_alloc(64, (size_t)N * K);
    for (int t = 0; t < M / 32; t++)
        for (int k = 0; k < K / 4; k++)
            for (int r = 0; r < 32; r++)
                memcpy(Ap_sme + ((size_t)t * K / 4 + k) * 128 + r * 4, A + (size_t)(t * 32 + r) * K + k * 4, 4);
    for (int t = 0; t < N / 32; t++)
        for (int k = 0; k < K / 4; k++)
            for (int c = 0; c < 32; c++)
                memcpy(Bp_sme + ((size_t)t * K / 4 + k) * 128 + c * 4, B + (size_t)(t * 32 + c) * K + k * 4, 4);
}

__arm_locally_streaming __arm_new("za") static void sme_block(int mt0, int mt1, int nt)
{
    svbool_t all = svptrue_b8();
    svbool_t all32 = svptrue_b32();
    const int8_t *b0 = Bp_sme + (size_t)nt * 32 * K;
    for (int mt = mt0; mt < mt1; mt++)
    {
        const int8_t *a = Ap_sme + (size_t)mt * 32 * K, *b = b0;
        svzero_za();
        for (int s = 0; s < K / 4; s++)
        {
            svint8_t za0 = svld1_s8(all, a), za1 = svld1_s8(all, a + 64);
            svint8_t zb0 = svld1_s8(all, b), zb1 = svld1_s8(all, b + 64);
            svmopa_za32_s8_m(0, all, all, za0, zb0);
            svmopa_za32_s8_m(1, all, all, za0, zb1);
            svmopa_za32_s8_m(2, all, all, za1, zb0);
            svmopa_za32_s8_m(3, all, all, za1, zb1);
            a += 128;
            b += 128;
        }
        for (int r = 0; r < 16; r++)
        {
            int32_t *c0 = C + (size_t)(mt * 32 + r) * N + nt * 32, *c1 = c0 + (size_t)16 * N;
            svst1_s32(all32, c0, svread_hor_za32_s32_m(svundef_s32(), all32, 0, r));
            svst1_s32(all32, c0 + 16, svread_hor_za32_s32_m(svundef_s32(), all32, 1, r));
            svst1_s32(all32, c1, svread_hor_za32_s32_m(svundef_s32(), all32, 2, r));
            svst1_s32(all32, c1 + 16, svread_hor_za32_s32_m(svundef_s32(), all32, 3, r));
        }
    }
}

// Q8_0 on SME: per 32 K values (8 smopa steps) the four int32 tiles are read out, converted and scaled into an f32 accumulator kept in
// memory (32x32 floats = 4 KiB per block, L1-resident).
__arm_locally_streaming __arm_new("za") static void sme_block_q8(int mt0, int mt1, int nt)
{
    svbool_t all = svptrue_b8();
    svbool_t all32 = svptrue_b32();
    float acc[32][32] __attribute__((aligned(64)));
    for (int mt = mt0; mt < mt1; mt++)
    {
        const int8_t *a = Ap_sme + (size_t)mt * 32 * K, *b = Bp_sme + (size_t)nt * 32 * K;
        memset(acc, 0, sizeof(acc));
        for (int g = 0; g < K / 32; g++)
        {
            svzero_za();
            for (int s = 0; s < 8; s++)
            {
                svint8_t za0 = svld1_s8(all, a), za1 = svld1_s8(all, a + 64);
                svint8_t zb0 = svld1_s8(all, b), zb1 = svld1_s8(all, b + 64);
                svmopa_za32_s8_m(0, all, all, za0, zb0);
                svmopa_za32_s8_m(1, all, all, za0, zb1);
                svmopa_za32_s8_m(2, all, all, za1, zb0);
                svmopa_za32_s8_m(3, all, all, za1, zb1);
                a += 128;
                b += 128;
            }
            // column scales (32) of this group
            float wc[32] __attribute__((aligned(64)));
            for (int c = 0; c < 32; c++)
                wc[c] = Bs[(size_t)(nt * 32 + c) * (K / 32) + g];
            svfloat32_t w0 = svld1_f32(all32, wc), w1 = svld1_f32(all32, wc + 16);
            for (int r = 0; r < 16; r++)
            {
                float d0 = As[(size_t)(mt * 32 + r) * (K / 32) + g], d1 = As[(size_t)(mt * 32 + 16 + r) * (K / 32) + g];
                svfloat32_t s00 = svmul_n_f32_x(all32, w0, d0), s01 = svmul_n_f32_x(all32, w1, d0);
                svfloat32_t s10 = svmul_n_f32_x(all32, w0, d1), s11 = svmul_n_f32_x(all32, w1, d1);
                float *r0 = acc[r], *r1 = acc[16 + r];
                svst1_f32(all32, r0, svmla_f32_x(all32, svld1_f32(all32, r0), svcvt_f32_s32_x(all32, svread_hor_za32_s32_m(svundef_s32(), all32, 0, r)), s00));
                svst1_f32(all32, r0 + 16, svmla_f32_x(all32, svld1_f32(all32, r0 + 16), svcvt_f32_s32_x(all32, svread_hor_za32_s32_m(svundef_s32(), all32, 1, r)), s01));
                svst1_f32(all32, r1, svmla_f32_x(all32, svld1_f32(all32, r1), svcvt_f32_s32_x(all32, svread_hor_za32_s32_m(svundef_s32(), all32, 2, r)), s10));
                svst1_f32(all32, r1 + 16, svmla_f32_x(all32, svld1_f32(all32, r1 + 16), svcvt_f32_s32_x(all32, svread_hor_za32_s32_m(svundef_s32(), all32, 3, r)), s11));
            }
        }
        for (int r = 0; r < 32; r++)
            memcpy(Cf + (size_t)(mt * 32 + r) * N + nt * 32, acc[r], 32 * sizeof(float));
    }
}

// ---- drivers ------------------------------------------------------------------------------------------------------------------------------
static int g_q8;

static void run_neon(void (*tile)(int, int, int), int threads)
{
    int mt = M / 8, nt = N / 8;
    // tasks: column panels of 8 x row blocks of 64 rows (keeps the B panel in L1 while it meets 8 A tiles)
    int mb = 8, mblocks = (mt + mb - 1) / mb;
    int tasks = nt * mblocks;
    if (threads == 1)
    {
        for (int t = 0; t < tasks; t++)
        {
            int n = t % nt, blk = t / nt;
            for (int m = blk * mb; m < mt && m < (blk + 1) * mb; m++)
                tile(m, n, g_q8);
        }
        return;
    }
    dispatch_apply(tasks, DISPATCH_APPLY_AUTO, ^(size_t t) {
        int n = (int)(t % nt), blk = (int)(t / nt);
        for (int m = blk * mb; m < mt && m < (blk + 1) * mb; m++)
            tile(m, n, g_q8);
    });
}

static void run_sme(int threads)
{
    int mt = M / 32, nt = N / 32;
    if (threads <= 1)
    {
        for (int n = 0; n < nt; n++)
            g_q8 ? sme_block_q8(0, mt, n) : sme_block(0, mt, n);
        return;
    }
    dispatch_apply(threads, DISPATCH_APPLY_AUTO, ^(size_t p) {
        int n0 = (int)(nt * p / threads), n1 = (int)(nt * (p + 1) / threads);
        for (int n = n0; n < n1; n++)
            g_q8 ? sme_block_q8(0, mt, n) : sme_block(0, mt, n);
    });
}

static int check_raw(void)
{
    for (size_t i = 0; i < (size_t)M * N; i++)
        if (C[i] != Cref[i])
        {
            printf("  MISMATCH at %zu: %d vs %d\n", i, C[i], Cref[i]);
            return 0;
        }
    return 1;
}

static double check_q8(void)
{
    double worst = 0;
    for (size_t i = 0; i < (size_t)M * N; i++)
    {
        double d = Cf[i] - Cfref[i];
        d = d < 0 ? -d : d;
        double s = Cfref[i] < 0 ? -Cfref[i] : Cfref[i];
        double rel = d / (s + 1e-3);
        if (rel > worst)
            worst = rel;
    }
    return worst;
}

#define TIME(label, call, ops, verify)                                                                                                   \
    do                                                                                                                                   \
    {                                                                                                                                    \
        call;                                                                                                                            \
        double best = 1e9;                                                                                                               \
        for (int rep = 0; rep < reps; rep++)                                                                                             \
        {                                                                                                                                \
            double t0 = now();                                                                                                           \
            call;                                                                                                                        \
            double dt = now() - t0;                                                                                                      \
            if (dt < best)                                                                                                               \
                best = dt;                                                                                                               \
        }                                                                                                                                \
        printf("%-34s %8.3f ms  %6.2f TOP/s  %s\n", label, best * 1e3, (ops) / best * 1e-12, verify);                                 \
    } while (0)

int main(int argc, char **argv)
{
    M = argc > 3 ? atoi(argv[1]) : 1576;
    K = argc > 3 ? atoi(argv[2]) : 768;
    N = argc > 3 ? atoi(argv[3]) : 3072;
    int reps = argc > 4 ? atoi(argv[4]) : 20;
    // pad M to 32 for every kernel (1576 -> 1600; the extra rows are computed and counted out of the rate)
    int mReal = M;
    M = (M + 31) / 32 * 32;
    if (K % 32 || N % 32)
    {
        fprintf(stderr, "K and N must be multiples of 32\n");
        return 2;
    }
    double ops = 2.0 * mReal * K * N;
    printf("M %d (padded %d) K %d N %d, best of %d\n", mReal, M, K, N, reps);
    A = aligned_alloc(64, (size_t)M * K);
    B = aligned_alloc(64, (size_t)N * K);
    As = aligned_alloc(64, (size_t)M * K / 32 * 4);
    Bs = aligned_alloc(64, (size_t)N * K / 32 * 4);
    srand(7);
    for (size_t i = 0; i < (size_t)M * K; i++)
        A[i] = (int8_t)(rand() % 255 - 127);
    for (size_t i = 0; i < (size_t)N * K; i++)
        B[i] = (int8_t)(rand() % 255 - 127);
    for (size_t i = 0; i < (size_t)M * K / 32; i++)
        As[i] = 0.001f + (rand() % 1000) * 1e-5f;
    for (size_t i = 0; i < (size_t)N * K / 32; i++)
        Bs[i] = 0.001f + (rand() % 1000) * 1e-5f;
    C = aligned_alloc(64, (size_t)M * N * 4);
    Cref = aligned_alloc(64, (size_t)M * N * 4);
    Cf = aligned_alloc(64, (size_t)M * N * 4);
    Cfref = aligned_alloc(64, (size_t)M * N * 4);
    dispatch_apply(M, DISPATCH_APPLY_AUTO, ^(size_t r) {
        for (int c = 0; c < N; c++)
        {
            int32_t s = 0;
            double q = 0;
            for (int g = 0; g < K / 32; g++)
            {
                int32_t gs = 0;
                for (int k = g * 32; k < g * 32 + 32; k++)
                    gs += A[r * K + k] * B[(size_t)c * K + k];
                s += gs;
                q += (double)gs * As[r * (K / 32) + g] * Bs[(size_t)c * (K / 32) + g];
            }
            Cref[r * N + c] = s;
            Cfref[r * N + c] = (float)q;
        }
    });
    pack_dot();
    pack_mm();
    pack_sme();

    char v[64];
    for (g_q8 = 0; g_q8 <= 1; g_q8++)
    {
        printf("-- %s\n", g_q8 ? "Q8_0 (scale per 32 K, f32 result)" : "raw int8 -> int32");
#define VERIFY() (g_q8 ? (snprintf(v, sizeof v, "max rel %.1e", check_q8()), v) : (check_raw() ? "exact" : "WRONG"))
        TIME("neon sdot 8x8, all cores", run_neon(tile_dot, 0), ops, VERIFY());
        TIME("neon i8mm smmla 8x8, all cores", run_neon(tile_mm, 0), ops, VERIFY());
        TIME("neon sdot 8x8, 1 thread", run_neon(tile_dot, 1), ops, VERIFY());
        TIME("neon i8mm smmla 8x8, 1 thread", run_neon(tile_mm, 1), ops, VERIFY());
        for (int t = 1; t <= 4; t *= 2)
        {
            char label[64];
            snprintf(label, sizeof label, "sme smopa 32x32, %d thread%s", t, t > 1 ? "s" : "");
            TIME(label, run_sme(t), ops, VERIFY());
        }
    }

    // reference: Accelerate sgemm on the same shape (f32)
    float *Af = aligned_alloc(64, (size_t)M * K * 4), *Bf = aligned_alloc(64, (size_t)N * K * 4);
    for (size_t i = 0; i < (size_t)M * K; i++)
        Af[i] = A[i];
    for (size_t i = 0; i < (size_t)N * K; i++)
        Bf[i] = B[i];
    printf("-- reference\n");
    TIME("accelerate sgemm f32, 1 call", cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mReal, N, K, 1, Af, K, Bf, K, 0, Cf, N), ops, "");
    return 0;
}
