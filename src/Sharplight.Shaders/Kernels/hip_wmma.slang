// HIP forms of the cooperative-matrix products (#2076): included by cuda_mma.slang when SL_TARGET_HIP is set (the HIP provider's
// CUDA C++, compiled by hiprtc). The fragments keep the registers of the CUDA forms (the mma.sync layout of cuda_mma.slang,
// DeviceFeatures.MatrixMmaLayout), so every kernel and lowering rule written against that layout holds; a product exchanges the
// operands and the accumulator between that layout and the one of RDNA's WMMA instructions with ds_bpermute (wave32 only: RDNA 3
// gfx11, RDNA 4 gfx12; CDNA has MFMA instead: hip_mfma.slang).
//
// WMMA 16x16x16 layouts (wave32): A lane l holds row l % 16, B lane l column l % 16; gfx11 the whole K of the line (lanes 16-31
// repeat 0-15), gfx12 half of it per lane half. Which K a slot holds does not matter as long as A and B agree, so both are filled
// the same way: words (two 16-bit or four 8-bit values) 4 h .. 4 h + 3 of the line on gfx12 (h = l / 16; the 8-bit products take
// words 4 h, + 1 in the first and 4 h + 2, + 3 in the second instruction), all 8 on gfx11 (words 0-3 / 4-7 for the 8-bit pair).
// Accumulator: lane l holds column l % 16, slot v row 2 v + h (gfx11) or v + 8 h (gfx12).
//
// mma.sync side (cuda_mma.slang): operand word w of line x (A row, B column) is in lane 4 (x & 7) + (w & 3), register
// (x >> 3) + 2 (w >> 2) of A and 2 (x >> 3) + (w >> 2) of B; accumulator element (row R, column C) in lane 4 (R & 7) + ((C & 7) >> 1),
// register 4 (C >> 3) + (C & 1) + 2 (R >> 3) of (t0, t1). Each exchange runs in rounds in which every lane reads one 32-bit value of
// another lane and all lanes reading the same source want the same value (so the source picks it from its own lane id): 8 rounds
// per accumulator direction, 8 (gfx11) / 4 (gfx12) per operand.
//
// CDNA (gfx9, wave64) takes the MFMA forms of hip_mfma.slang instead (#2392); both preludes define sl_hip_mma, which the products below call.
#pragma once
#include "hip_mfma.slang"

#define HIP_WMMA_PRELUDE R"(
#if !defined(__GFX9__) && !defined(SL_WMMA_PRELUDE)
#define SL_WMMA_PRELUDE
typedef _Float16 sl_wh16 __attribute__((ext_vector_type(16)));
typedef _Float16 sl_wh8 __attribute__((ext_vector_type(8)));
typedef short sl_ws16 __attribute__((ext_vector_type(16)));
typedef short sl_ws8 __attribute__((ext_vector_type(8)));
typedef float sl_wf8 __attribute__((ext_vector_type(8)));
typedef int sl_wi8 __attribute__((ext_vector_type(8)));
typedef int sl_wi4 __attribute__((ext_vector_type(4)));
typedef int sl_wi2 __attribute__((ext_vector_type(2)));
typedef unsigned sl_wu8 __attribute__((ext_vector_type(8)));
typedef unsigned sl_wu4 __attribute__((ext_vector_type(4)));
typedef unsigned sl_wu2 __attribute__((ext_vector_type(2)));

#if defined(__GFX11__)
#define SL_WMMA_GFX11 1
#else
#define SL_WMMA_GFX11 0
#endif

__device__ __forceinline__ unsigned sl_wlane() { return __lane_id() & 31u; }
__device__ __forceinline__ unsigned sl_wperm(unsigned src, unsigned v) { return (unsigned)__builtin_amdgcn_ds_bpermute((int)(src << 2), (int)v); }

// v[i] for a lane-dependent i as a select tree (a dynamic index into a register array would go through scratch memory).
__device__ __forceinline__ unsigned sl_wsel4(const unsigned (&v)[4], unsigned i)
{
    unsigned lo = (i & 1) ? v[1] : v[0], hi = (i & 1) ? v[3] : v[2];
    return (i & 2) ? hi : lo;
}
__device__ __forceinline__ unsigned sl_wsel8(const unsigned (&v)[8], unsigned i)
{
    unsigned a = (i & 1) ? v[1] : v[0], b = (i & 1) ? v[3] : v[2], c = (i & 1) ? v[5] : v[4], d = (i & 1) ? v[7] : v[6];
    unsigned lo = (i & 2) ? b : a, hi = (i & 2) ? d : c;
    return (i & 4) ? hi : lo;
}

// Register of operand word w of line x: A (x >> 3) + 2 (w >> 2), B 2 (x >> 3) + (w >> 2) (xh = x >> 3, wh = w >> 2).
template<bool B> __device__ __forceinline__ unsigned sl_wreg(unsigned xh, unsigned wh) { return B ? 2 * xh + wh : xh + 2 * wh; }

#if SL_WMMA_GFX11
// gfx11: the 8 words of line l % 16. Round i: a lane of line half k = x >> 3 reads word i ^ k, so the two lines of a source quad
// (x, x + 8) read different lanes; the source serves line half (u ^ i) & 1 (u = its lane & 3).
template<bool B> __device__ __forceinline__ void sl_woperand(uint4 r, unsigned (&o)[8])
{
    const unsigned l = sl_wlane(), x = l & 15, k = x >> 3, u = l & 3;
    const unsigned regs[4] = { r.x, r.y, r.z, r.w };
    unsigned t[8];
#pragma unroll
    for (unsigned i = 0; i < 8; i++)
    {
        unsigned w = i ^ k;
        t[i] = sl_wperm(4 * (x & 7) + (w & 3), sl_wsel4(regs, sl_wreg<B>((u ^ i) & 1, i >> 2)));
    }
#pragma unroll
    for (unsigned w = 0; w < 8; w++)
        o[w] = k ? t[w ^ 1] : t[w];
}
#else
// gfx12: words 4 h .. 4 h + 3 of line l % 16. Round i: a lane of key k = (x >> 3) + 2 h reads word 4 h + (i ^ k); the source serves
// key i ^ u.
template<bool B> __device__ __forceinline__ void sl_woperand(uint4 r, unsigned (&o)[4])
{
    const unsigned l = sl_wlane(), x = l & 15, k = (x >> 3) + 2 * (l >> 4), u = l & 3;
    const unsigned regs[4] = { r.x, r.y, r.z, r.w };
    unsigned t[4];
#pragma unroll
    for (unsigned i = 0; i < 4; i++)
    {
        unsigned kk = i ^ u;
        t[i] = sl_wperm(4 * (x & 7) + (i ^ k), sl_wsel4(regs, sl_wreg<B>(kk & 1, kk >> 1)));
    }
#pragma unroll
    for (unsigned w = 0; w < 4; w++)
        o[w] = sl_wsel4(t, w ^ k);
}
#endif

// Swaps bits 1 and 2: mma.sync register index (4 tile + column bit + 2 row half) <-> exchange slot (column bit, tile, row half).
__device__ __forceinline__ unsigned sl_wswap12(unsigned x) { return (x & 1) | ((x & 2) << 1) | ((x & 4) >> 1); }

// Exchange keys of this lane: E as a WMMA accumulator lane (its column within the source quad's columns, gfx12 also the row half),
// Z as an mma.sync accumulator lane (gfx11 its row pair, gfx12 its row).
__device__ __forceinline__ unsigned sl_wacc_e(unsigned l) { unsigned j = l & 15; return (j & 1) + 2 * (j >> 3) + (SL_WMMA_GFX11 ? 0 : 4 * (l >> 4)); }
__device__ __forceinline__ unsigned sl_wacc_z(unsigned l) { return SL_WMMA_GFX11 ? l >> 3 : l >> 2; }

// mma.sync accumulator registers m (t0, t1 as bits) -> WMMA accumulator c. Round i: WMMA lane l takes slot v = i ^ E from the lane
// that holds (row of slot v, column l % 16); that lane sends its register swap12(i ^ Z).
__device__ __forceinline__ void sl_wacc_in(const unsigned (&m)[8], unsigned (&c)[8])
{
    const unsigned l = sl_wlane(), j = l & 15, h = l >> 4, q = (j & 7) >> 1, e = sl_wacc_e(l), z = sl_wacc_z(l);
    unsigned ms[8], t[8];
#pragma unroll
    for (unsigned y = 0; y < 8; y++)
        ms[y] = m[sl_wswap12(y)];
#pragma unroll
    for (unsigned i = 0; i < 8; i++)
    {
        unsigned v = i ^ e;
        unsigned src = SL_WMMA_GFX11 ? 4 * (2 * (v & 3) + h) + q : 4 * v + q;
        t[i] = sl_wperm(src, sl_wsel8(ms, i ^ z));
    }
#pragma unroll
    for (unsigned v = 0; v < 8; v++)
        c[v] = sl_wsel8(t, v ^ e);
}

// The inverse: round i, mma.sync lane L takes from WMMA lane 2 (L & 3) + (e & 1) + 8 ((e >> 1) & 1) + 16 (row half) with e = i ^ Z
// the slot that lane sends (i ^ its E), into register swap12(e).
__device__ __forceinline__ void sl_wacc_out(const unsigned (&c)[8], unsigned (&m)[8])
{
    const unsigned l = sl_wlane(), e = sl_wacc_e(l), z = sl_wacc_z(l);
    unsigned t[8];
#pragma unroll
    for (unsigned i = 0; i < 8; i++)
    {
        unsigned ez = i ^ z;
        unsigned half = SL_WMMA_GFX11 ? (l >> 2) & 1 : ez >> 2;
        unsigned src = 2 * (l & 3) + (ez & 1) + 8 * ((ez >> 1) & 1) + 16 * half;
        t[i] = sl_wperm(src, sl_wsel8(c, i ^ e));
    }
#pragma unroll
    for (unsigned x = 0; x < 8; x++)
        m[x] = sl_wsel8(t, sl_wswap12(x) ^ z);
}

template<class T> __device__ __forceinline__ void sl_wacc_bits(Vector<T, 4> t0, Vector<T, 4> t1, unsigned (&m)[8])
{
    T v[8] = { t0.x, t0.y, t0.z, t0.w, t1.x, t1.y, t1.z, t1.w };
#pragma unroll
    for (unsigned i = 0; i < 8; i++)
        m[i] = __builtin_bit_cast(unsigned, v[i]);
}

template<class T> __device__ __forceinline__ Matrix<T, 2, 4> sl_wacc_matrix(const unsigned (&m)[8])
{
    Matrix<T, 2, 4> r;
    T v[8];
#pragma unroll
    for (unsigned i = 0; i < 8; i++)
        v[i] = __builtin_bit_cast(T, m[i]);
    r.rows[0] = Vector<T, 4>{ v[0], v[1], v[2], v[3] };
    r.rows[1] = Vector<T, 4>{ v[4], v[5], v[6], v[7] };
    return r;
}

template<bool Int> struct sl_wacc_type { typedef sl_wf8 type; };
template<> struct sl_wacc_type<true> { typedef sl_wi8 type; };

// One 16x16 product with K = 16 (16-bit) or 32 (8-bit) on fragments of cuda_mma.slang: Op 0 f16, 1 bf16, 2 int8, 3 E4M3.
template<int Op, class T> __device__ __forceinline__ Matrix<T, 2, 4> sl_wmma(uint4 a, uint4 b, Vector<T, 4> c0, Vector<T, 4> c1)
{
    typedef typename sl_wacc_type<Op == 2>::type Acc;
    unsigned m[8], cw[8];
    sl_wacc_bits<T>(c0, c1, m);
    sl_wacc_in(m, cw);
    Acc acc = __builtin_bit_cast(Acc, sl_wu8{ cw[0], cw[1], cw[2], cw[3], cw[4], cw[5], cw[6], cw[7] });
#if SL_WMMA_GFX11
    unsigned aw[8], bw[8];
    sl_woperand<false>(a, aw);
    sl_woperand<true>(b, bw);
    sl_wu8 av = { aw[0], aw[1], aw[2], aw[3], aw[4], aw[5], aw[6], aw[7] }, bv = { bw[0], bw[1], bw[2], bw[3], bw[4], bw[5], bw[6], bw[7] };
    if constexpr (Op == 0)
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(sl_wh16, av), __builtin_bit_cast(sl_wh16, bv), acc);
    else if constexpr (Op == 1)
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(sl_ws16, av), __builtin_bit_cast(sl_ws16, bv), acc);
    else if constexpr (Op == 2)
    {
        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, __builtin_bit_cast(sl_wi4, av.lo), true, __builtin_bit_cast(sl_wi4, bv.lo), acc, false);
        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, __builtin_bit_cast(sl_wi4, av.hi), true, __builtin_bit_cast(sl_wi4, bv.hi), acc, false);
    }
    else
        __builtin_trap(); // RDNA 3 has no 8-bit float WMMA
#else
    unsigned aw[4], bw[4];
    sl_woperand<false>(a, aw);
    sl_woperand<true>(b, bw);
    sl_wu4 av = { aw[0], aw[1], aw[2], aw[3] }, bv = { bw[0], bw[1], bw[2], bw[3] };
    if constexpr (Op == 0)
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(sl_wh8, av), __builtin_bit_cast(sl_wh8, bv), acc);
    else if constexpr (Op == 1)
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(sl_ws8, av), __builtin_bit_cast(sl_ws8, bv), acc);
    else if constexpr (Op == 2)
    {
        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, __builtin_bit_cast(sl_wi2, av.lo), true, __builtin_bit_cast(sl_wi2, bv.lo), acc, false);
        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, __builtin_bit_cast(sl_wi2, av.hi), true, __builtin_bit_cast(sl_wi2, bv.hi), acc, false);
    }
    else
    {
        // OCP E4M3 on RDNA 4 (not listed as a device feature until verified on hardware).
        acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(__builtin_bit_cast(sl_wi2, av.lo), __builtin_bit_cast(sl_wi2, bv.lo), acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(__builtin_bit_cast(sl_wi2, av.hi), __builtin_bit_cast(sl_wi2, bv.hi), acc);
    }
#endif
    sl_wu8 dv = __builtin_bit_cast(sl_wu8, acc);
#pragma unroll
    for (unsigned i = 0; i < 8; i++)
        cw[i] = dv[i];
    sl_wacc_out(cw, m);
    return sl_wacc_matrix<T>(m);
}
template<int Op, class T> __device__ __forceinline__ Matrix<T, 2, 4> sl_hip_mma(uint4 a, uint4 b, Vector<T, 4> c0, Vector<T, 4> c1)
{
    return sl_wmma<Op, T>(a, b, c0, c1);
}
#endif
)"

float2x4 hip_wmma_f16(uint4 a, uint4 b, float4 c0, float4 c1)
{
    __target_switch { case cuda: __requirePrelude(HIP_WMMA_PRELUDE); __requirePrelude(HIP_MFMA_PRELUDE); __intrinsic_asm "sl_hip_mma<0, float>($0, $1, $2, $3)"; }
}
float2x4 hip_wmma_bf16(uint4 a, uint4 b, float4 c0, float4 c1)
{
    __target_switch { case cuda: __requirePrelude(HIP_WMMA_PRELUDE); __requirePrelude(HIP_MFMA_PRELUDE); __intrinsic_asm "sl_hip_mma<1, float>($0, $1, $2, $3)"; }
}
int2x4 hip_wmma_s8(uint4 a, uint4 b, int4 c0, int4 c1)
{
    __target_switch { case cuda: __requirePrelude(HIP_WMMA_PRELUDE); __requirePrelude(HIP_MFMA_PRELUDE); __intrinsic_asm "sl_hip_mma<2, int>($0, $1, $2, $3)"; }
}
float2x4 hip_wmma_e4m3(uint4 a, uint4 b, float4 c0, float4 c1)
{
    __target_switch { case cuda: __requirePrelude(HIP_WMMA_PRELUDE); __requirePrelude(HIP_MFMA_PRELUDE); __intrinsic_asm "sl_hip_mma<3, float>($0, $1, $2, $3)"; }
}
