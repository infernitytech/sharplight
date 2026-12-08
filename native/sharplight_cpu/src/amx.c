// #2036: int8 · int8 -> int32 and bf16 · bf16 -> f32 GEMMs on the AMX tile unit of Intel Xeon 4th gen (Sapphire Rapids) and later
// (tdpbssd / tdpbf16ps, eight 1 KB tile registers: four 16x16 accumulators = 32x32 outputs, two A and two B tiles per K step of 64 int8
// or 32 bf16 values). .NET 11 has no AMX intrinsics. Linux x64 only: the kernel must ask for the tile state first (arch_prctl
// ARCH_REQ_XCOMP_PERM, slcpu_amx_init). The file is built for the x86-64-v2 baseline (build.sh); only the functions with the AMX target
// attribute use tile instructions, so the library loads on every x64 CPU.
#include "sharplight_cpu.h"

#include <cpuid.h>
#include <errno.h>
#include <immintrin.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

#define ARCH_GET_XCOMP_PERM 0x1022
#define ARCH_REQ_XCOMP_PERM 0x1023
#define XFEATURE_XTILECFG 17
#define XFEATURE_XTILEDATA 18

#define AMX_TARGET __attribute__((target("amx-tile,amx-int8,amx-bf16")))

// Tile configuration (palette 1): 64 bytes, colsb per tile in bytes, rows per tile.
int32_t slcpu_abi_version(void)
{
    return SLCPU_ABI_VERSION;
}

typedef struct
{
    uint8_t palette_id;
    uint8_t start_row;
    uint8_t reserved[14];
    uint16_t colsb[16];
    uint8_t rows[16];
} tile_config;

int32_t slcpu_amx_features(void)
{
    unsigned int eax, ebx, ecx, edx;
    if (__get_cpuid_max(0, NULL) < 7)
    {
        return 0;
    }

    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    int32_t features = 0;
    // CPUID.(EAX=7, ECX=0):EDX bit 24 AMX-TILE, bit 25 AMX-INT8, bit 22 AMX-BF16.
    if (edx & (1u << 24))
    {
        features |= SLCPU_AMX_TILE;
        if (edx & (1u << 25))
        {
            features |= SLCPU_AMX_INT8;
        }

        if (edx & (1u << 22))
        {
            features |= SLCPU_AMX_BF16;
        }
    }

    // The OS must also enable the tile state in XCR0 (bits 17 and 18) for AMX to be usable at all.
    __cpuid(1, eax, ebx, ecx, edx);
    if (!(ecx & (1u << 27)))
    {
        return 0;
    }

    uint32_t xcr0_lo, xcr0_hi;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & (3u << XFEATURE_XTILECFG)) != (3u << XFEATURE_XTILECFG))
    {
        return 0;
    }

    return features;
}

int32_t slcpu_amx_init(void)
{
    if (!(slcpu_amx_features() & SLCPU_AMX_TILE))
    {
        return -ENODEV;
    }

    // Linux 5.16+: the tile data state (8 KB per thread) is off until the process asks for it; the permission holds for every thread
    // of the process, present and future. Asking again after it was granted is harmless.
    if (syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) != 0)
    {
        return -errno;
    }

    unsigned long bitmask = 0;
    if (syscall(SYS_arch_prctl, ARCH_GET_XCOMP_PERM, &bitmask) != 0)
    {
        return -errno;
    }

    return (bitmask & (1ul << XFEATURE_XTILEDATA)) ? 0 : -EPERM;
}

static int64_t round_up(int64_t value, int64_t to)
{
    return (value + to - 1) / to * to;
}

int64_t slcpu_amx_packed_bytes_s8(int32_t rows, int32_t k)
{
    return round_up(rows, SLCPU_AMX_BLOCK) * round_up(k, 64);
}

int64_t slcpu_amx_packed_bytes_bf16(int32_t rows, int32_t k)
{
    return round_up(rows, SLCPU_AMX_BLOCK) * round_up(k, 32) * 2;
}

void slcpu_amx_pack_a_s8(const int8_t *a, int64_t lda, int32_t m, int32_t k, int8_t *dst)
{
    int64_t kp = round_up(k, 64);
    int64_t rows = round_up(m, SLCPU_AMX_BLOCK);
    for (int64_t i = 0; i < rows; i++)
    {
        int8_t *d = dst + i * kp;
        if (i < m)
        {
            memcpy(d, a + i * lda, (size_t)k);
            memset(d + k, 0, (size_t)(kp - k));
        }
        else
        {
            memset(d, 0, (size_t)kp);
        }
    }
}

// B: per 16-column panel [kp / 4][16 columns][4] (a 64-row x 64-byte tile per K step of 64, contiguous), zero past n and k.
void slcpu_amx_pack_b_s8(const int8_t *w, int64_t ldw, int32_t n, int32_t k, int8_t *dst)
{
    int64_t kp = round_up(k, 64);
    int64_t cols = round_up(n, SLCPU_AMX_BLOCK);
    for (int64_t j = 0; j < cols; j++)
    {
        int8_t *panel = dst + (j / 16) * 16 * kp;
        int64_t lane = j % 16;
        const int8_t *x = j < n ? w + j * ldw : NULL;
        for (int64_t q = 0; q < kp; q += 4)
        {
            int8_t *d = panel + (q / 4) * 64 + lane * 4;
            for (int t = 0; t < 4; t++)
            {
                d[t] = x != NULL && q + t < k ? x[q + t] : 0;
            }
        }
    }
}

// f32 -> bf16, round to nearest even (NaNs stay NaNs).
static uint16_t to_bf16(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u)
    {
        return (uint16_t)((bits >> 16) | 0x40);
    }

    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

void slcpu_amx_pack_a_bf16(const float *a, int64_t lda, int32_t m, int32_t k, uint16_t *dst)
{
    int64_t kp = round_up(k, 32);
    int64_t rows = round_up(m, SLCPU_AMX_BLOCK);
    for (int64_t i = 0; i < rows; i++)
    {
        uint16_t *d = dst + i * kp;
        for (int64_t q = 0; q < kp; q++)
        {
            d[q] = i < m && q < k ? to_bf16(a[i * lda + q]) : 0;
        }
    }
}

// B: per 16-column panel [kp / 2][16 columns][2] bf16 (VNNI pairs), zero past n and k. Weights as bf16 (w16) or f32 (w32).
static void pack_b_bf16(const uint16_t *w16, const float *w32, int64_t ldw, int32_t n, int32_t k, uint16_t *dst)
{
    int64_t kp = round_up(k, 32);
    int64_t cols = round_up(n, SLCPU_AMX_BLOCK);
    for (int64_t j = 0; j < cols; j++)
    {
        uint16_t *panel = dst + (j / 16) * 16 * kp;
        int64_t lane = j % 16;
        for (int64_t q = 0; q < kp; q += 2)
        {
            uint16_t *d = panel + (q / 2) * 32 + lane * 2;
            for (int t = 0; t < 2; t++)
            {
                uint16_t v = 0;
                if (j < n && q + t < k)
                {
                    v = w16 != NULL ? w16[j * ldw + q + t] : to_bf16(w32[j * ldw + q + t]);
                }

                d[t] = v;
            }
        }
    }
}

void slcpu_amx_pack_b_bf16(const uint16_t *w, int64_t ldw, int32_t n, int32_t k, uint16_t *dst)
{
    pack_b_bf16(w, NULL, ldw, n, k, dst);
}

void slcpu_amx_pack_b_bf16_f32(const float *w, int64_t ldw, int32_t n, int32_t k, uint16_t *dst)
{
    pack_b_bf16(NULL, w, ldw, n, k, dst);
}

// tmm0-3: C (16 x 16 x 4 bytes), tmm4-5: A (16 rows x 64 bytes), tmm6-7: B (16 rows x 64 bytes).
AMX_TARGET static void configure(void)
{
    tile_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.palette_id = 1;
    for (int t = 0; t < 8; t++)
    {
        cfg.colsb[t] = 64;
        cfg.rows[t] = 16;
    }

    _tile_loadconfig(&cfg);
}

// Stores the four accumulators' rows below m and columns in [col, n1) of the 32x32 block at (row0, col): int32 sums converted to f32
// (int8) or the f32 sums as they are (bf16).
AMX_TARGET static void store_block(int convert, int32_t row0, int32_t m, int32_t col, int32_t n1, float *c, int64_t ldc)
{
    int32_t rows = m - row0 < 32 ? m - row0 : 32;
    int32_t cols = n1 - col < 32 ? n1 - col : 32;
    if (!convert && rows == 32 && cols == 32)
    {
        float *base = c + (int64_t)row0 * ldc + col;
        _tile_stored(0, base, ldc * 4);
        _tile_stored(1, base + 16, ldc * 4);
        _tile_stored(2, base + 16 * ldc, ldc * 4);
        _tile_stored(3, base + 16 * ldc + 16, ldc * 4);
        return;
    }

    _Alignas(64) int32_t acc[4][16][16];
    _tile_stored(0, acc[0], 64);
    _tile_stored(1, acc[1], 64);
    _tile_stored(2, acc[2], 64);
    _tile_stored(3, acc[3], 64);
    for (int32_t r = 0; r < rows; r++)
    {
        float *out = c + (int64_t)(row0 + r) * ldc + col;
        const int32_t *top = acc[(r / 16) * 2][r % 16];
        const int32_t *right = acc[(r / 16) * 2 + 1][r % 16];
        for (int32_t j = 0; j < cols; j++)
        {
            int32_t v = j < 16 ? top[j] : right[j - 16];
            if (convert)
            {
                out[j] = (float)v;
            }
            else
            {
                memcpy(&out[j], &v, sizeof(float));
            }
        }
    }
}

// Per 32-column panel pair (its packed B, 32 x kp bytes, stays in L1 / L2) every 32-row block of A: four accumulators over all of K,
// then stored under the row / column bounds. One tile configuration per call, released at the end.
AMX_TARGET void slcpu_amx_gemm_s8(const int8_t *a, int32_t m, int32_t k, const int8_t *b, int32_t n0, int32_t n1, float *c, int64_t ldc)
{
    int64_t kp = round_up(k, 64);
    int32_t mblocks = (m + 31) / 32;
    configure();
    for (int32_t col = n0; col < n1; col += 32)
    {
        const int8_t *b0 = b + (int64_t)col * kp;
        const int8_t *b1 = b0 + 16 * kp;
        for (int32_t mt = 0; mt < mblocks; mt++)
        {
            const int8_t *a0 = a + (int64_t)mt * 32 * kp;
            const int8_t *a1 = a0 + 16 * kp;
            _tile_zero(0);
            _tile_zero(1);
            _tile_zero(2);
            _tile_zero(3);
            for (int64_t q = 0; q < kp; q += 64)
            {
                _tile_loadd(4, a0 + q, kp);
                _tile_loadd(5, a1 + q, kp);
                _tile_loadd(6, b0 + q * 16, 64);
                _tile_loadd(7, b1 + q * 16, 64);
                _tile_dpbssd(0, 4, 6);
                _tile_dpbssd(1, 4, 7);
                _tile_dpbssd(2, 5, 6);
                _tile_dpbssd(3, 5, 7);
            }

            store_block(1, mt * 32, m, col, n1, c, ldc);
        }
    }

    _tile_release();
}

AMX_TARGET void slcpu_amx_gemm_bf16(const uint16_t *a, int32_t m, int32_t k, const uint16_t *b, int32_t n0, int32_t n1, float *c, int64_t ldc)
{
    int64_t kp = round_up(k, 32);
    int32_t mblocks = (m + 31) / 32;
    configure();
    for (int32_t col = n0; col < n1; col += 32)
    {
        const uint16_t *b0 = b + (int64_t)col * kp;
        const uint16_t *b1 = b0 + 16 * kp;
        for (int32_t mt = 0; mt < mblocks; mt++)
        {
            const uint16_t *a0 = a + (int64_t)mt * 32 * kp;
            const uint16_t *a1 = a0 + 16 * kp;
            _tile_zero(0);
            _tile_zero(1);
            _tile_zero(2);
            _tile_zero(3);
            for (int64_t q = 0; q < kp; q += 32)
            {
                _tile_loadd(4, a0 + q, kp * 2);
                _tile_loadd(5, a1 + q, kp * 2);
                _tile_loadd(6, b0 + q * 16, 64);
                _tile_loadd(7, b1 + q * 16, 64);
                _tile_dpbf16ps(0, 4, 6);
                _tile_dpbf16ps(1, 4, 7);
                _tile_dpbf16ps(2, 5, 6);
                _tile_dpbf16ps(3, 5, 7);
            }

            store_block(0, mt * 32, m, col, n1, c, ldc);
        }
    }

    _tile_release();
}

// Scalar form of slcpu_amx_gemm_s8 over the same packed layouts (no AMX needed): lets the managed callers' packing, row / column slicing
// and offsets be tested on every x64 CPU (AmxGemm.UseReferenceKernel, tests only). Not a fallback for real work.
void slcpu_amx_reference_gemm_s8(const int8_t *a, int32_t m, int32_t k, const int8_t *b, int32_t n0, int32_t n1, float *c, int64_t ldc)
{
    int64_t kp = round_up(k, 64);
    for (int32_t i = 0; i < m; i++)
    {
        const int8_t *row = a + (int64_t)i * kp;
        for (int32_t j = n0; j < n1; j++)
        {
            const int8_t *panel = b + (int64_t)(j / 16) * 16 * kp + (j % 16) * 4;
            int32_t sum = 0;
            for (int64_t q = 0; q < kp; q += 4)
            {
                const int8_t *w = panel + (q / 4) * 64;
                sum += row[q] * w[0] + row[q + 1] * w[1] + row[q + 2] * w[2] + row[q + 3] * w[3];
            }

            c[(int64_t)i * ldc + j] = (float)sum;
        }
    }
}
