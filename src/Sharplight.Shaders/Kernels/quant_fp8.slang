#pragma once
// FP8 (OCP E4M3FN / E5M2) weight decoders. Included by common.slang (after the FMT_* ids); the CPU reference is Quant.Fp8.cs.
//  * f8e4m3 / f8e5m2: one code per byte, rows of K bytes.
//  * f8e4m3_b32 / f8e4m3_b128: blocks of { f32 d; u8 q[B] } (36 / 132 bytes, 4-byte aligned) along the row, value = d * e4m3(q).
//  * f8e4m3_b32r / f8e4m3_b128r (FP8_SPLIT): the same rows repacked on upload to [K codes][K / B f32 scales].
//  * f8e4m3_b128g (FP8_SPLIT, FP8_GROUPED): groups of 128 rows, [128 rows of K codes][K / 128 blocks of the 128 rows' f32 scales].
//
// Decoding goes through half bits, exact for every code: an E4M3 code's sign moved to bit 15 and its 7 exponent/mantissa bits
// to bits 7..13 is the half code * 2^-8 (the exponent biases differ by 8; E4M3 subnormals m * 2^-9 become the half subnormals
// m * 2^-17). E5M2 is the upper byte of a half. One multiply by 256 * d then applies the block scale. NaN codes stay NaN.

#if defined(WFMT) && (WFMT == FMT_F8E4M3 || WFMT == FMT_F8E5M2 || WFMT == FMT_F8E4M3_B32 || WFMT == FMT_F8E4M3_B128 \
                      || WFMT == FMT_F8E4M3_B32R || WFMT == FMT_F8E4M3_B128R || WFMT == FMT_F8E4M3_B128G)
#define WFMT_FP8 1
#if WFMT == FMT_F8E4M3_B32 || WFMT == FMT_F8E4M3_B32R
#define FP8_BLOCK 32
#elif WFMT == FMT_F8E4M3_B128 || WFMT == FMT_F8E4M3_B128R || WFMT == FMT_F8E4M3_B128G
#define FP8_BLOCK 128
#else
#define FP8_BLOCK 0
#endif
#endif
// FP8_SPLIT: rows in the aligned split layout [K codes][K / B f32 scales] (16-byte aligned codes).
#if defined(WFMT) && (WFMT == FMT_F8E4M3_B32R || WFMT == FMT_F8E4M3_B128R || WFMT == FMT_F8E4M3_B128G)
#define FP8_SPLIT 1
#else
#define FP8_SPLIT 0
#endif
// FP8_GROUPED: the split layout in groups of 128 rows (f8e4m3_b128g).
#if defined(WFMT) && WFMT == FMT_F8E4M3_B128G
#define FP8_GROUPED 1
#else
#define FP8_GROUPED 0
#endif

// Two FP8 codes (bytes 0,1 of u, or bytes 2,3 when hi) as packed half bits: E4M3 as value * 2^-8, E5M2 exactly.
uint fp8x2_bits(uint u, bool hi, bool e5m2)
{
    uint v = hi ? (u >> 16) : (u & 0xFFFFu);
    if (e5m2)
    {
        return ((v & 0xFFu) << 8) | ((v & 0xFF00u) << 16);
    }
    return ((v & 0x7Fu) << 7) | ((v & 0x80u) << 8) | ((v & 0x7F00u) << 15) | ((v & 0x8000u) << 16);
}

// Address of the 8 codes [8g, 8g + 8) of row `row` and the multiplier of their half bits (256 * block scale for E4M3, 1 for
// E5M2). blockValues: 0 for unscaled codes (rows of K bytes), else 32 or 128 (blocks of 4 + blockValues bytes).
addr_t fp8_group(uint8_t* base, uint64_t rowBytes, uint row, uint g, uint blockValues, bool e5m2, out float multiplier)
{
    addr_t at = uint64_t(base) + rowBytes * row;
    multiplier = e5m2 ? 1.0 : 256.0;
    if (blockValues == 0)
    {
        return at + uint64_t(g) * 8;
    }

    uint groupsPerBlock = blockValues / 8;
#if FP8_GROUPED
    // Group of 128 rows: the rows' codes (K = rowBytes * B / (B + 4) each), then per block the 128 rows' scales.
    uint64_t kCodes = rowBytes / (blockValues + 4) * blockValues;
    addr_t group = uint64_t(base) + rowBytes * (row & ~127u);
    multiplier *= asfloat(*(uint*)(group + 128 * kCodes + (g / groupsPerBlock) * 512 + (row & 127u) * 4));
    return group + kCodes * (row & 127u) + uint64_t(g) * 8;
#elif FP8_SPLIT
    // Codes first (rowBytes * B / (B + 4) of them), then one f32 scale per block.
    multiplier *= asfloat(*(uint*)(at + rowBytes / (blockValues + 4) * blockValues + (g / groupsPerBlock) * 4));
    return at + uint64_t(g) * 8;
#else
    uint64_t block = at + uint64_t(g / groupsPerBlock) * (blockValues + 4);
    multiplier *= asfloat(*(uint*)block);
    return block + 4 + (g % groupsPerBlock) * 8;
#endif
}

// FP8_CVT (CUDA C++, #2434; SHARPLIGHT_FP8_CVT=0 off): E4M3 code pairs become packed halves through the hardware conversion
// (cvt.rn.f16x2.e4m3x2, one instruction on sm_89 and later; NVRTC builds for older devices take fp8x2_bits) as the code's own value
// instead of value * 2^-8, and load8_fp8 multiplies by d instead of 256 d. Both are exact, so every weight is the same f32 product
// value * d, rounded once. The integer form spent ~6 operations per pair; the single-row matvecs of FP8 checkpoints decode every
// weight they stream this way.
#if SL_TARGET_CUDA && !defined(SL_TARGET_HIP) && !defined(FP8_CVT)
#define FP8_CVT 1
#endif
#if SL_TARGET_CUDA && !defined(SL_TARGET_HIP) && FP8_CVT
#define FP8_CVT_PRELUDE R"(
#ifndef SL_FP8_CVT_PRELUDE
#define SL_FP8_CVT_PRELUDE
__device__ __forceinline__ unsigned sl_e4m3x2_h2(unsigned v)
{
#if !defined(SL_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    unsigned r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"((unsigned short)v));
    return r;
#else
    // value * 2^-8 as half bits (fp8x2_bits), times 256 through f32 (exact both ways).
    unsigned h = ((v & 0x7Fu) << 7) | ((v & 0x80u) << 8) | ((v & 0x7F00u) << 15) | ((v & 0x8000u) << 16);
    float lo, hi;
    unsigned short l, u;
    asm("cvt.f32.f16 %0, %1;" : "=f"(lo) : "h"((unsigned short)(h & 0xFFFFu)));
    asm("cvt.f32.f16 %0, %1;" : "=f"(hi) : "h"((unsigned short)(h >> 16)));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(l) : "f"(lo * 256.0f));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(u) : "f"(hi * 256.0f));
    return (unsigned)l | ((unsigned)u << 16);
#endif
}
#endif
)"
uint fp8_e4m3x2_h2(uint v)
{
    __target_switch { case cuda: __requirePrelude(FP8_CVT_PRELUDE); __intrinsic_asm "sl_e4m3x2_h2($0)"; }
}
#endif

// The 8 values [8g, 8g + 8) of row `row` as f32.
void load8_fp8(uint8_t* base, uint64_t rowBytes, uint row, uint g, uint blockValues, bool e5m2, out float v[8])
{
    float s;
    uint* p = (uint*)fp8_group(base, rowBytes, row, g, blockValues, e5m2, s);
    uint c0 = p[0], c1 = p[1];
#if SL_TARGET_CUDA && !defined(SL_TARGET_HIP) && FP8_CVT
    if (!e5m2)
    {
        s = s * (1.0 / 256.0);
        uint hc[4] = { fp8_e4m3x2_h2(c0 & 0xFFFFu), fp8_e4m3x2_h2(c0 >> 16), fp8_e4m3x2_h2(c1 & 0xFFFFu), fp8_e4m3x2_h2(c1 >> 16) };
        [ForceUnroll]
        for (int i = 0; i < 4; i++)
        {
            v[2 * i] = f16tof32(hc[i] & 0xFFFFu) * s;
            v[2 * i + 1] = f16tof32(hc[i] >> 16) * s;
        }
        return;
    }
#endif
    uint h[4] = { fp8x2_bits(c0, false, e5m2), fp8x2_bits(c0, true, e5m2), fp8x2_bits(c1, false, e5m2), fp8x2_bits(c1, true, e5m2) };
    [ForceUnroll]
    for (int i = 0; i < 4; i++)
    {
        v[2 * i] = f16tof32(h[i] & 0xFFFFu) * s;
        v[2 * i + 1] = f16tof32(h[i] >> 16) * s;
    }
}

#ifdef WFMT_FP8
// Packed-half decoding for the tensor-core GEMMs (needs Float16).

// Packed half bits times s: one half2 multiply while s is a normal half (one rounding beyond s's own), else in f32.
uint fp8_scale_h2(uint bits, float s)
{
    if (abs(s) >= 6.103515625e-05 && abs(s) <= 65504.0)
    {
        return bit_cast<uint>(bit_cast<half2>(bits) * half2(half(s), half(s)));
    }
    return f32tof16(f16tof32(bits & 0xFFFFu) * s) | (f32tof16(f16tof32(bits >> 16) * s) << 16);
}

// Packed halves of 4 codes (one word).
uint2 fp8x4_h(uint c, float s)
{
    bool e5m2 = WFMT == FMT_F8E5M2;
    uint lo = fp8x2_bits(c, false, e5m2);
    uint hi = fp8x2_bits(c, true, e5m2);
    if (e5m2)
    {
        return uint2(lo, hi);   // exact halves, unscaled
    }
    return uint2(fp8_scale_h2(lo, s), fp8_scale_h2(hi, s));
}

// The 8 weights [8g, 8g + 8) of row `row` as packed halves.
uint4 load8h_fp8(uint8_t* w, uint64_t rowBytes, uint row, uint g)
{
    float s;
    uint* p = (uint*)fp8_group(w, rowBytes, row, g, FP8_BLOCK, WFMT == FMT_F8E5M2, s);
    uint2 a = fp8x4_h(p[0], s), b = fp8x4_h(p[1], s);
    return uint4(a, b);
}

// The 16 weights [16 g16, 16 g16 + 16) as packed halves (lo: first 8). Both groups lie in one block (blocks hold 32 or 128 values).
void load16h_fp8(uint8_t* w, uint64_t rowBytes, uint row, uint g16, out uint4 lo, out uint4 hi)
{
    float s;
    uint* p = (uint*)fp8_group(w, rowBytes, row, g16 * 2, FP8_BLOCK, WFMT == FMT_F8E5M2, s);
#if FP8_SPLIT || FP8_BLOCK == 0
    uint4 q = *(uint4*)p;   // 16-byte aligned codes
#else
    uint4 q = uint4(p[0], p[1], p[2], p[3]);
#endif
    lo = uint4(fp8x4_h(q.x, s), fp8x4_h(q.y, s));
    hi = uint4(fp8x4_h(q.z, s), fp8x4_h(q.w, s));
}
#endif
