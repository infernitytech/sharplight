// CDNA forms of the cooperative-matrix products (#2392): included by hip_wmma.slang, its C++ is compiled on gfx9 (__GFX9__: gfx908
// MI100, gfx90a MI200, gfx942 MI300, gfx950 MI350), where the kernels run as two logical 32-lane warps per 64-lane wavefront
// (docs/notes/hip.md "Wave64"). The fragments keep the mma.sync registers of cuda_mma.slang, as on RDNA (hip_wmma.slang).
//
// MFMA instructions work on the whole wavefront, while each 32-lane half owns a fragment of its own. When the whole wavefront is
// active (EXEC all ones, which a converged pair of warps gives), one product serves both halves: two 16x16x16 MFMAs (gfx90a / gfx942 /
// gfx950: f32_16x16x16f16, f32_16x16x16bf16_1k, i32_16x16x32_i8 on gfx94x / gfx950, two i32_16x16x16i8 on gfx908 / gfx90a, two
// f32_16x16x8bf16 on gfx908; E4M3: f32_16x16x32_fp8_fp8 on gfx950), MFMA h multiplying the fragments of half h, with the operands and
// accumulators exchanged across the wavefront by ds_bpermute: 4 rounds per operand and 8 per accumulator direction, i.e. 24 for two
// products (the WMMA forms need 24-32 for one). Otherwise (one warp of the pair skips the product, a 32-thread workgroup) the product
// runs half-local on the vector ALU: each lane gathers its two A rows and four B columns from its own half (48 bpermutes) and sums
// 8 x 16 (32 for 8-bit) products. ds_bpermute reads 0 from inactive lanes, so the fast path is only taken with every lane active.
//
// MFMA 16x16x16 layouts (wave64): A lane L holds row L % 16, B lane L column L % 16, both the K values 4 q .. 4 q + 3 (8-bit: 8 q ..)
// with q = L / 16; D lane L holds column L % 16, rows 4 q .. 4 q + 3 (one register each). Which K a slot holds does not matter as long
// as A and B agree: slot s (s = 0, 1: the low and high halves of the lane's K range) of quarter q holds the 32-bit word q + 4 s of the
// line, so both words of a lane come from the same mma.sync lane 4 (x & 7) + q of the half (x = L % 16).
//
// Operand round i (0..3): lane L (x, q, k = x >> 3) reads the word for MFMA h' = k ^ (i & 1), slot s = i >> 1 from lane
// 32 h' + 4 (x & 7) + q, which sends its register (H ^ (i & 1)) + 2 (i >> 1) (A) or 2 (H ^ (i & 1)) + (i >> 1) (B), H its own half.
// Accumulator in, round i: lane L (C = L % 16, p = L / 16) takes u = i ^ key, key = (C & 1) + 2 (C >> 3) + 4 (p >> 1), u = j + 4 h'
// (row 4 p + j of half h'), from lane 32 h' + 16 (p & 1) + 4 j + ((C >> 1) & 3), which sends its register reg(i ^ u) with
// reg(e) = (e & 1) + 4 ((e >> 1) & 1) + 2 (e >> 2). Accumulator out, round i: mma.sync lane M (half h, g, c) with key = (g & 3) + 4 h
// takes t = i ^ key, t = cb + 2 ct + 4 rh (row g + 8 rh, column 8 ct + 2 c + cb), into register 4 ct + cb + 2 rh, from lane
// 8 ct + 2 c + cb + 16 (2 rh + (g >> 2)), which sends its MFMA output i ^ t (output 4 h + r: row r of its quarter, MFMA h).
// tools/hip/mfma_exchange_check.py mirrors these formulas on 64 simulated lanes.
#pragma once

#define HIP_MFMA_PRELUDE R"(
#if defined(__GFX9__) && !defined(SL_MFMA_PRELUDE)
#define SL_MFMA_PRELUDE
typedef _Float16 sl_mh4 __attribute__((ext_vector_type(4)));
typedef short sl_ms4 __attribute__((ext_vector_type(4)));
typedef short sl_ms2 __attribute__((ext_vector_type(2)));
typedef float sl_mf4 __attribute__((ext_vector_type(4)));
typedef int sl_mi4 __attribute__((ext_vector_type(4)));
typedef unsigned sl_mu2 __attribute__((ext_vector_type(2)));
typedef unsigned sl_mu4 __attribute__((ext_vector_type(4)));

#if defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || defined(__gfx950__)
#define SL_MFMA_I8_K32 1
#else
#define SL_MFMA_I8_K32 0
#endif

__device__ __forceinline__ unsigned sl_mperm(unsigned src, unsigned v) { return (unsigned)__builtin_amdgcn_ds_bpermute((int)(src << 2), (int)v); }
__device__ __forceinline__ unsigned sl_msel4(const unsigned (&v)[4], unsigned i)
{
    unsigned lo = (i & 1) ? v[1] : v[0], hi = (i & 1) ? v[3] : v[2];
    return (i & 2) ? hi : lo;
}
__device__ __forceinline__ unsigned sl_msel8(const unsigned (&v)[8], unsigned i)
{
    unsigned a = (i & 1) ? v[1] : v[0], b = (i & 1) ? v[3] : v[2], c = (i & 1) ? v[5] : v[4], d = (i & 1) ? v[7] : v[6];
    unsigned lo = (i & 2) ? b : a, hi = (i & 2) ? d : c;
    return (i & 4) ? hi : lo;
}

// mma.sync fragment -> the two slots of both MFMAs: o[h'][s].
template<bool B> __device__ __forceinline__ void sl_moperand(uint4 r, unsigned (&o)[2][2])
{
    const unsigned L = __lane_id() & 63u, H = L >> 5, x = L & 15, q = (L >> 4) & 3, k = x >> 3;
    const unsigned regs[4] = { r.x, r.y, r.z, r.w };
    unsigned t[4];
#pragma unroll
    for (unsigned i = 0; i < 4; i++)
    {
        unsigned hh = H ^ (i & 1), s = i >> 1;
        unsigned src = 32 * (k ^ (i & 1)) + 4 * (x & 7) + q;
        t[i] = sl_mperm(src, sl_msel4(regs, B ? 2 * hh + s : hh + 2 * s));
    }
#pragma unroll
    for (unsigned h = 0; h < 2; h++)
#pragma unroll
        for (unsigned s = 0; s < 2; s++)
            o[h][s] = (h ^ k) ? t[2 * s + 1] : t[2 * s];
}

__device__ __forceinline__ unsigned sl_mreg(unsigned e) { return (e & 1) + 4 * ((e >> 1) & 1) + 2 * (e >> 2); }

// mma.sync accumulator registers m -> MFMA accumulators c[4 h' + j].
__device__ __forceinline__ void sl_macc_in(const unsigned (&m)[8], unsigned (&c)[8])
{
    const unsigned L = __lane_id() & 63u, C = L & 15, p = L >> 4;
    const unsigned key = (C & 1) + 2 * (C >> 3) + 4 * (p >> 1), us = ((L >> 2) & 3) + 4 * (L >> 5);
    unsigned t[8];
#pragma unroll
    for (unsigned i = 0; i < 8; i++)
    {
        unsigned u = i ^ key;
        unsigned src = 32 * (u >> 2) + 16 * (p & 1) + 4 * (u & 3) + ((C >> 1) & 3);
        t[i] = sl_mperm(src, sl_msel8(m, sl_mreg(i ^ us)));
    }
#pragma unroll
    for (unsigned u = 0; u < 8; u++)
        c[u] = sl_msel8(t, u ^ key);
}

// MFMA outputs d[4 h + r] -> mma.sync accumulator registers of this lane's half.
__device__ __forceinline__ void sl_macc_out(const unsigned (&d)[8], unsigned (&m)[8])
{
    const unsigned L = __lane_id() & 63u, g = (L >> 2) & 7, c = L & 3, key = (g & 3) + 4 * (L >> 5);
    const unsigned ts = (L & 1) + 2 * ((L >> 3) & 1) + 4 * (L >> 5);
    unsigned t[8];
#pragma unroll
    for (unsigned i = 0; i < 8; i++)
    {
        unsigned tt = i ^ key, cb = tt & 1, ct = (tt >> 1) & 1, rh = tt >> 2;
        unsigned src = 8 * ct + 2 * c + cb + 16 * (2 * rh + (g >> 2));
        t[i] = sl_mperm(src, sl_msel8(d, i ^ ts));
    }
#pragma unroll
    for (unsigned tt = 0; tt < 8; tt++)
    {
        unsigned cb = tt & 1, ct = (tt >> 1) & 1, rh = tt >> 2;
        m[4 * ct + cb + 2 * rh] = sl_msel8(t, tt ^ key);
    }
}

// The 32-bit word w of a line as two (16-bit) or four (8-bit) floats or ints, for the half-local path.
__device__ __forceinline__ float sl_mbf(unsigned h) { return __builtin_bit_cast(float, h << 16); }
__device__ __forceinline__ float sl_me4m3(unsigned b)
{
    // OCP E4M3: 1 sign, 4 exponent (bias 7), 3 mantissa bits; 0x7F / 0xFF are NaN.
    unsigned e = (b >> 3) & 15, f = b & 7;
    float v = e == 0 ? (float)f * 0.001953125f : __builtin_bit_cast(float, ((e + 120) << 23) | (f << 20));
    if ((b & 0x7F) == 0x7F)
        v = __builtin_nanf("");
    return (b & 0x80) ? -v : v;
}
template<int Op> __device__ __forceinline__ float sl_mdotf(unsigned a, unsigned b)
{
    if constexpr (Op == 0)
    {
        return (float)__builtin_bit_cast(_Float16, (unsigned short)a) * (float)__builtin_bit_cast(_Float16, (unsigned short)b)
            + (float)__builtin_bit_cast(_Float16, (unsigned short)(a >> 16)) * (float)__builtin_bit_cast(_Float16, (unsigned short)(b >> 16));
    }
    else if constexpr (Op == 1)
        return sl_mbf(a & 0xFFFF) * sl_mbf(b & 0xFFFF) + sl_mbf(a >> 16) * sl_mbf(b >> 16);
    else
    {
        float s = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < 4; i++)
            s += sl_me4m3((a >> (8 * i)) & 0xFF) * sl_me4m3((b >> (8 * i)) & 0xFF);
        return s;
    }
}
__device__ __forceinline__ int sl_mdoti(unsigned a, unsigned b)
{
    int s = 0;
#pragma unroll
    for (unsigned i = 0; i < 4; i++)
        s += (int)(signed char)(a >> (8 * i)) * (int)(signed char)(b >> (8 * i));
    return s;
}

// Half-local product: lane 4 g + c of a half reads rows g, g + 8 of A (word w of row g + 8 k: lane 4 g + (w & 3), register k + 2 (w >> 2))
// and columns 2 c + cb + 8 ct of B (word w: lane 4 (2 c + cb) + (w & 3), register 2 ct + (w >> 2)) from its own half; every source
// sends the same register in a round.
template<int Op> __device__ __forceinline__ void sl_mlocal(uint4 a, uint4 b, unsigned (&m)[8])
{
    const unsigned L = __lane_id() & 63u, base = L & 32, g = (L >> 2) & 7, c = L & 3;
    const unsigned ar[4] = { a.x, a.y, a.z, a.w }, br[4] = { b.x, b.y, b.z, b.w };
    unsigned aw[2][8], bw[4][8];
#pragma unroll
    for (unsigned j = 0; j < 4; j++)
#pragma unroll
        for (unsigned wq = 0; wq < 4; wq++)
            aw[j & 1][wq + 4 * (j >> 1)] = sl_mperm(base + 4 * g + wq, ar[j]);
#pragma unroll
    for (unsigned cb = 0; cb < 2; cb++)
#pragma unroll
        for (unsigned j = 0; j < 4; j++)
#pragma unroll
            for (unsigned wq = 0; wq < 4; wq++)
                bw[cb + 2 * (j >> 1)][wq + 4 * (j & 1)] = sl_mperm(base + 4 * (2 * c + cb) + wq, br[j]);
#pragma unroll
    for (unsigned rh = 0; rh < 2; rh++)
#pragma unroll
        for (unsigned col = 0; col < 4; col++) // col = cb + 2 ct
        {
            unsigned reg = 4 * (col >> 1) + (col & 1) + 2 * rh;
            if constexpr (Op == 2)
            {
                int s = (int)m[reg];
#pragma unroll
                for (unsigned w = 0; w < 8; w++)
                    s += sl_mdoti(aw[rh][w], bw[col][w]);
                m[reg] = (unsigned)s;
            }
            else
            {
                float s = __builtin_bit_cast(float, m[reg]);
#pragma unroll
                for (unsigned w = 0; w < 8; w++)
                    s += sl_mdotf<Op == 3 ? 2 : Op>(aw[rh][w], bw[col][w]);
                m[reg] = __builtin_bit_cast(unsigned, s);
            }
        }
}

template<int Op> __device__ __forceinline__ sl_mu4 sl_mfma1(const unsigned (&a)[2], const unsigned (&b)[2], sl_mu4 c)
{
    if constexpr (Op == 0)
    {
        sl_mh4 av = __builtin_bit_cast(sl_mh4, sl_mu2{ a[0], a[1] }), bv = __builtin_bit_cast(sl_mh4, sl_mu2{ b[0], b[1] });
        return __builtin_bit_cast(sl_mu4, __builtin_amdgcn_mfma_f32_16x16x16f16(av, bv, __builtin_bit_cast(sl_mf4, c), 0, 0, 0));
    }
    else if constexpr (Op == 1)
    {
#if defined(__gfx908__)
        sl_mf4 acc = __builtin_bit_cast(sl_mf4, c);
        acc = __builtin_amdgcn_mfma_f32_16x16x8bf16(__builtin_bit_cast(sl_ms2, a[0]), __builtin_bit_cast(sl_ms2, b[0]), acc, 0, 0, 0);
        acc = __builtin_amdgcn_mfma_f32_16x16x8bf16(__builtin_bit_cast(sl_ms2, a[1]), __builtin_bit_cast(sl_ms2, b[1]), acc, 0, 0, 0);
        return __builtin_bit_cast(sl_mu4, acc);
#else
        sl_ms4 av = __builtin_bit_cast(sl_ms4, sl_mu2{ a[0], a[1] }), bv = __builtin_bit_cast(sl_ms4, sl_mu2{ b[0], b[1] });
        return __builtin_bit_cast(sl_mu4, __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(av, bv, __builtin_bit_cast(sl_mf4, c), 0, 0, 0));
#endif
    }
    else if constexpr (Op == 2)
    {
#if SL_MFMA_I8_K32
        long av = (long)(((unsigned long long)a[1] << 32) | a[0]), bv = (long)(((unsigned long long)b[1] << 32) | b[0]);
        return __builtin_bit_cast(sl_mu4, __builtin_amdgcn_mfma_i32_16x16x32_i8(av, bv, __builtin_bit_cast(sl_mi4, c), 0, 0, 0));
#else
        sl_mi4 acc = __builtin_bit_cast(sl_mi4, c);
        acc = __builtin_amdgcn_mfma_i32_16x16x16i8((int)a[0], (int)b[0], acc, 0, 0, 0);
        acc = __builtin_amdgcn_mfma_i32_16x16x16i8((int)a[1], (int)b[1], acc, 0, 0, 0);
        return __builtin_bit_cast(sl_mu4, acc);
#endif
    }
    else
    {
#if defined(__gfx950__)
        // OCP E4M3 on gfx950 (not listed as a device feature until verified on hardware; gfx94x's fp8 MFMAs take FNUZ).
        long av = (long)(((unsigned long long)a[1] << 32) | a[0]), bv = (long)(((unsigned long long)b[1] << 32) | b[0]);
        return __builtin_bit_cast(sl_mu4, __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(av, bv, __builtin_bit_cast(sl_mf4, c), 0, 0, 0));
#else
        __builtin_trap();
        return c;
#endif
    }
}

// One 16x16 product with K = 16 (16-bit) or 32 (8-bit) on fragments of cuda_mma.slang: Op 0 f16, 1 bf16, 2 int8, 3 E4M3.
template<int Op, class T> __device__ __forceinline__ Matrix<T, 2, 4> sl_mfma(uint4 a, uint4 b, Vector<T, 4> c0, Vector<T, 4> c1)
{
    unsigned m[8];
    {
        T v[8] = { c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w };
#pragma unroll
        for (unsigned i = 0; i < 8; i++)
            m[i] = __builtin_bit_cast(unsigned, v[i]);
    }
    if (__builtin_amdgcn_read_exec() == ~0ull)
    {
        unsigned ao[2][2], bo[2][2], cw[8], dw[8];
        sl_moperand<false>(a, ao);
        sl_moperand<true>(b, bo);
        sl_macc_in(m, cw);
#pragma unroll
        for (unsigned h = 0; h < 2; h++)
        {
            sl_mu4 d = sl_mfma1<Op>(ao[h], bo[h], sl_mu4{ cw[4 * h], cw[4 * h + 1], cw[4 * h + 2], cw[4 * h + 3] });
#pragma unroll
            for (unsigned r = 0; r < 4; r++)
                dw[4 * h + r] = d[r];
        }
        sl_macc_out(dw, m);
    }
    else
    {
#if defined(__gfx950__)
        sl_mlocal<Op>(a, b, m);
#else
        if constexpr (Op == 3)
            __builtin_trap();
        else
            sl_mlocal<Op>(a, b, m);
#endif
    }
    Matrix<T, 2, 4> r;
    T v[8];
#pragma unroll
    for (unsigned i = 0; i < 8; i++)
        v[i] = __builtin_bit_cast(T, m[i]);
    r.rows[0] = Vector<T, 4>{ v[0], v[1], v[2], v[3] };
    r.rows[1] = Vector<T, 4>{ v[4], v[5], v[6], v[7] };
    return r;
}
template<int Op, class T> __device__ __forceinline__ Matrix<T, 2, 4> sl_hip_mma(uint4 a, uint4 b, Vector<T, 4> c0, Vector<T, 4> c1)
{
    return sl_mfma<Op, T>(a, b, c0, c1);
}
#endif
)"
