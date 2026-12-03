// Additive codebook (AQLM) matrix product, StandardOps.CodebookMatMul (#186): y[t, r] = scale[r / OG] * sum_k x[t, k] * W[r, k], with
// W[r, g*IG + b] = sum_c books[c, codes[r / OG, g, c] & (S - 1), r % OG, b] decoded from the codes as the product runs (never stored).
// One subgroup per output row and CB_TT activation rows per workgroup column: each lane decodes the weights of the input groups
// g = lane, lane + SG, ... once and multiplies them with every activation row of the tile.
// Macros: CB_N (rows), CB_K (columns), CB_C (codebooks), CB_S (codebook size, a power of two), CB_OG / CB_IG (out / in group size),
// CB_CODE_BYTES (1, 2 or 4), CB_BF16 (codebooks are bf16, else f16), CB_SCALE (0 f32, 1 f16, 2 bf16), CB_TT (activation rows per
// workgroup), CB_WARPS (subgroups per workgroup), CB_VEC (IG == 8 and 16-byte aligned codebooks: one 16-byte load per vector),
// CB_XVEC (IG and K multiples of 4, 16-byte aligned activations: 16-byte activation loads).
#include "common.slang"

#define CB_GROUPS (CB_K / CB_IG)

struct CodebookParams { uint8_t* codes; uint16_t* books; uint8_t* scales; float* x; float* y; uint T; };

uint cb_code(uint8_t* codes, uint index)
{
#if CB_CODE_BYTES == 1
    return uint(codes[index]);
#elif CB_CODE_BYTES == 2
    return uint(((uint16_t*)codes)[index]);
#else
    return ((uint*)codes)[index];
#endif
}

float cb_book(uint16_t h)
{
#if CB_BF16
    return bf2f(h);
#else
    return h2f(h);
#endif
}

/// v rounded to the codebook type, ties to even, by its bits: RADV removes f16tof32(f32tof16(v)) (#519).
float cb_round(float v)
{
    uint bits = asuint(v);
#if CB_BF16
    return asfloat((bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u);
#else
    // Below 2^-14 f16 is a grid of 2^-24.
    return abs(v) < 6.103515625e-5 ? rint(v * 16777216.0) / 16777216.0 : asfloat((bits + 0x0FFFu + ((bits >> 13) & 1u)) & 0xFFFFE000u);
#endif
}

/// The scale of output group o, rounded to the codebook type (as the reference dequantization reads it).
float cb_scale(uint8_t* scales, uint o)
{
#if CB_SCALE == 0
    float s = ((float*)scales)[o];
#elif CB_SCALE == 1
    float s = h2f(((uint16_t*)scales)[o]);
#else
    float s = bf2f(((uint16_t*)scales)[o]);
#endif
    return cb_round(s);
}

[shader("compute")]
[numthreads(SG * CB_WARPS, 1, 1)]
void codebook_matmul(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform CodebookParams p)
{
    uint warp = tid.x / SG;
    uint lane = tid.x % SG;
    uint row = gid.x * CB_WARPS + warp;
    uint t0 = gid.y * CB_TT;
    if (row >= CB_N)
    {
        return;
    }

    uint outGroup = row / CB_OG;
    uint within = row % CB_OG;
    float acc[CB_TT];
    [ForceUnroll]
    for (int t = 0; t < CB_TT; t++)
    {
        acc[t] = 0;
    }

    for (uint g = lane; g < CB_GROUPS; g += SG)
    {
        float w[CB_IG];
        [ForceUnroll]
        for (int b = 0; b < CB_IG; b++)
        {
            w[b] = 0;
        }

        [ForceUnroll]
        for (int c = 0; c < CB_C; c++)
        {
            uint code = cb_code(p.codes, (outGroup * CB_GROUPS + g) * CB_C + c) & uint(CB_S - 1);
            uint64_t base = (uint64_t(uint(c) * CB_S + code) * CB_OG + within) * CB_IG;
#if CB_VEC
            uint4 u = LOAD16A(p.books + base);
            w[0] += cb_book(uint16_t(u.x & 0xFFFF)); w[1] += cb_book(uint16_t(u.x >> 16));
            w[2] += cb_book(uint16_t(u.y & 0xFFFF)); w[3] += cb_book(uint16_t(u.y >> 16));
            w[4] += cb_book(uint16_t(u.z & 0xFFFF)); w[5] += cb_book(uint16_t(u.z >> 16));
            w[6] += cb_book(uint16_t(u.w & 0xFFFF)); w[7] += cb_book(uint16_t(u.w >> 16));
#else
            [ForceUnroll]
            for (int b = 0; b < CB_IG; b++)
            {
                w[b] += cb_book(p.books[base + b]);
            }
#endif
        }

        [ForceUnroll]
        for (int t = 0; t < CB_TT; t++)
        {
            // Rows past T read row T - 1 (never stored): a branch per row kept the loads of the tile from overlapping (#518).
            // Tiles of one row only serve T = 1.
#if CB_TT == 1
            float* xr = p.x + g * CB_IG;
#else
            float* xr = p.x + uint64_t(min(t0 + t, p.T - 1)) * CB_K + g * CB_IG;
#endif
            // An explicit fma chain: the compiler contracted the plain sum of products differently per tile size (NVRTC for sm_89: row 1
            // of a 2-row product differed from its single-row product, #1290), and rows up to CB_TT must stay row-invariant.
            float s = 0;
#if CB_XVEC
            [ForceUnroll]
            for (int b = 0; b < CB_IG; b += 4)
            {
                float4 v = LOAD16AF(xr + b);
                s = fma(v.x, w[b], s);
                s = fma(v.y, w[b + 1], s);
                s = fma(v.z, w[b + 2], s);
                s = fma(v.w, w[b + 3], s);
            }
#else
            [ForceUnroll]
            for (int b = 0; b < CB_IG; b++)
            {
                s = fma(xr[b], w[b], s);
            }
#endif

            acc[t] += s;
        }
    }

    float scale = cb_scale(p.scales, outGroup);
    [ForceUnroll]
    for (int t = 0; t < CB_TT; t++)
    {
        float v = WaveActiveSum(acc[t]);
        if (lane == 0 && t0 + t < p.T)
        {
            p.y[uint64_t(t0 + t) * CB_N + row] = v * scale;
        }
    }
}

#ifdef CB_LINE
// The dense f16 weight of the product (#519): each thread decodes one input group of one output row per step, four steps apart by the
// thread count. Sum and product are rounded to the codebook type as the reference dequantization rounds them (bf16 values then become f16).
#define CB_DTHREADS 256
#define CB_DSTEPS 4

struct CodebookDecodeParams { uint8_t* codes; uint16_t* books; uint8_t* scales; uint16_t* w; };

uint cb_half(float sum, float scale)
{
#if CB_C > 1
    sum = cb_round(sum);
#endif
#if CB_BF16
    return f32tof16(cb_round(sum * scale));
#else
    return f32tof16(sum * scale);
#endif
}

[shader("compute")]
[numthreads(CB_DTHREADS, 1, 1)]
void codebook_decode(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform CodebookDecodeParams p)
{
    uint64_t first = (uint64_t(gid.y) * CB_LINE + gid.x) * (CB_DTHREADS * CB_DSTEPS) + tid.x;
    [ForceUnroll]
    for (uint step = 0; step < CB_DSTEPS; step++)
    {
        uint64_t item = first + step * CB_DTHREADS;
        if (item < uint64_t(CB_N) * CB_GROUPS)
        {
            uint row = uint(item / CB_GROUPS);
            uint g = uint(item % CB_GROUPS);
            uint outGroup = row / CB_OG;
            float w[CB_IG];
            [ForceUnroll]
            for (int b = 0; b < CB_IG; b++)
            {
                w[b] = 0;
            }

            [ForceUnroll]
            for (int c = 0; c < CB_C; c++)
            {
                uint code = cb_code(p.codes, (outGroup * CB_GROUPS + g) * CB_C + c) & uint(CB_S - 1);
                uint64_t base = (uint64_t(uint(c) * CB_S + code) * CB_OG + row % CB_OG) * CB_IG;
#if CB_VEC
                uint4 u = LOAD16A(p.books + base);
                w[0] += cb_book(uint16_t(u.x & 0xFFFF)); w[1] += cb_book(uint16_t(u.x >> 16));
                w[2] += cb_book(uint16_t(u.y & 0xFFFF)); w[3] += cb_book(uint16_t(u.y >> 16));
                w[4] += cb_book(uint16_t(u.z & 0xFFFF)); w[5] += cb_book(uint16_t(u.z >> 16));
                w[6] += cb_book(uint16_t(u.w & 0xFFFF)); w[7] += cb_book(uint16_t(u.w >> 16));
#else
                [ForceUnroll]
                for (int b = 0; b < CB_IG; b++)
                {
                    w[b] += cb_book(p.books[base + b]);
                }
#endif
            }

            float scale = cb_scale(p.scales, outGroup);
            uint64_t dst = item * CB_IG;
#if CB_VEC
            uint4 packed = uint4(cb_half(w[0], scale) | (cb_half(w[1], scale) << 16), cb_half(w[2], scale) | (cb_half(w[3], scale) << 16),
                cb_half(w[4], scale) | (cb_half(w[5], scale) << 16), cb_half(w[6], scale) | (cb_half(w[7], scale) << 16));
            STORE16A((uint4*)(p.w + dst), packed);
#else
            [ForceUnroll]
            for (int b = 0; b < CB_IG; b++)
            {
                p.w[dst + b] = uint16_t(cb_half(w[b], scale));
            }
#endif
        }
    }
}
#endif
