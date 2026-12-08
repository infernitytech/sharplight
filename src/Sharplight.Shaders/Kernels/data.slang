// Data movement kernels.
#include "common.slang"

#ifdef KERNEL_GATHER
// ---------------------------------------------------------------------------------------------
// Gather rows: table [V, D] of format WFMT (ROW_BYTES per row) or f32 with row stride TS
// (when WFMT == FMT_F32 and TS is defined the table may be an intermediate); idx i32 [N];
// out dense [N, D] f32. One thread per 8 values.
// SUB_D (optional): a table row is D / SUB_D stored rows of SUB_D values, ROW_BYTES each — a rank-3 [V, H, W] table whose
// W-value rows were repacked one by one (Q8_0R, #1799).
// Macros: D, WFMT, ROW_BYTES, SUB_D
struct GatherParams
{
#if HAS_GRID
    uint* grid;
#endif
    uint8_t* table;
    int* idx;
    float* y;
    uint N;
};

[shader("compute")]
[numthreads(128, 1, 1)]
void gather(uint3 dtid : SV_DispatchThreadID, uniform GatherParams p)
{
    GRID_BIND(p);
    const uint G = D / 8;
    uint id = dtid.x;
    if (id >= p.N * G) return;
    uint n = id / G, g = id % G;
    uint row = uint(p.idx[n]);
    float v[8];
#ifdef SUB_D
    load8(p.table, ROW_BYTES, row * (D / SUB_D) + g / (SUB_D / 8), g % (SUB_D / 8), v);
#else
    load8(p.table, ROW_BYTES, row, g, v);
#endif
    float* yr = p.y + uint64_t(n) * D + g * 8;
    [ForceUnroll] for (int i = 0; i < 8; i++) yr[i] = v[i];
}

#endif

#if defined(KERNEL_CACHE_WRITE) || defined(KERNEL_CACHE_WRITE_Q)
// ---------------------------------------------------------------------------------------------
// Cache write: x [T, R1, INNER] with strides (S0, S1) → state rows [n_past + t] (dense rows of
// R1*INNER elements) converting to f16 when DST_F16; `cache_write_q` quantizes to the block format DST_FMT
// (FMT_Q8_0 / FMT_Q4_0 / FMT_F8E4M3_B32 / FMT_F8E4M3, INNER a multiple of 32). KV_COMP > 1 (`cache_write` only): a compressed cache, see seq_row_c.
// Macros: R1, INNER, S0, S1, DST_F16 / DST_FMT, KV_COMP / COMP_SLOT_CTX
struct CacheParams
{
    float* x;
    uint8_t* dst;
    uint* rt;
#if MULTI_SEQ
    int* seq;   // [T, 4] (slot, position, ...): row t goes to cache row seq_row(slot, position)
#endif
#if PAGED
    int* pages; // [slots, PAGE_MB] block table
#endif
    uint T;
#if DST_FMT == FMT_F8E4M3
    float inv;  // f8e4m3 (#1975): 1 / the cache's static per-tensor scale (StateDefinition.KvScale): the codes are of x * inv
#endif
};

// CW_WORDS (#2290): an f16 cache with an even row length takes two values per thread and stores them as one 32-bit word (the lowering
// launches half the threads). On WGSL a 16-bit store is an atomicAnd + atomicOr on its word, which keeps every load of the kernel atomic
// (no L1; WgslSlotSpecialization.PlainAccess); a whole-word store leaves it plain.
#define CW_WORDS (DST_F16 && (R1 * INNER) % 2 == 0)
[shader("compute")]
[numthreads(128, 1, 1)]
void cache_write(uint3 dtid : SV_DispatchThreadID, uniform CacheParams p)
{
    const uint ROW = R1 * INNER;
#if CW_WORDS
    // #2290: two f16 values per lane, stored as one 32-bit word (r even, so di too).
    uint id = dtid.x * 2;
#else
    uint id = dtid.x;
#endif
    if (id >= p.T * ROW) return;
    uint t = id / ROW, r = id % ROW;
    uint r1 = r / INNER, i = r % INNER;
    float v = p.x[uint64_t(t) * S0 + uint64_t(r1) * S1 + i];
#if CW_WORDS
    uint r1b = (r + 1) / INNER, ib = (r + 1) % INNER;
    float v2 = p.x[uint64_t(t) * S0 + uint64_t(r1b) * S1 + ib];
#endif
#if KV_COMP > 1
    // Compressed cache: only the rows that close a window are written, to their window's entry.
#if MULTI_SEQ
    uint pos = uint(p.seq[t * 4 + 1]);
#else
    uint pos = p.rt[RT_N_PAST] + t;
#endif
    if ((pos + 1) % KV_COMP != 0) return;
#if MULTI_SEQ
    uint64_t di = seq_row_c(SEQ_PAGES(p), uint(p.seq[t * 4]), (pos + 1) / KV_COMP - 1) * ROW + r;
#else
    uint64_t di = uint64_t((pos + 1) / KV_COMP - 1) * ROW + r;
#endif
#elif MULTI_SEQ
    uint64_t di = seq_row(SEQ_PAGES(p), uint(p.seq[t * 4]), uint(p.seq[t * 4 + 1])) * ROW + r;
#else
    uint64_t di = uint64_t(p.rt[RT_N_PAST] + t) * ROW + r;
#endif
#if CW_WORDS
    *(uint*)byteAt((uint8_t*)p.dst, di * 2) = uint(f2h(v)) | (uint(f2h(v2)) << 16);
#elif DST_F16
    *(uint16_t*)byteAt((uint8_t*)p.dst, di * 2) = f2h(v);
#else
    *(float*)byteAt((uint8_t*)p.dst, di * 4) = v;
#endif
}
#endif

#ifdef KERNEL_CACHE_WRITE_Q
// One thread per 32-value block: scale from the block's absolute maximum (q8_0: amax / 127; q4_0: the value of largest
// magnitude / -8, as llama.cpp's reference quantizers; f8e4m3_b32: amax / 448), then the f16 scale and the quants as 16-bit
// words (blocks of 34 / 18 bytes are 2-byte aligned; f8e4m3_b32: an f32 scale and 32-bit words).
#define CQ_BPR (R1 * INNER / 32)                         // blocks per token row
#define CQ_BYTES (DST_FMT == FMT_F8E4M3_B32 ? 36 : DST_FMT == FMT_F8E4M3 ? 32 : DST_FMT == FMT_Q8_0 ? 34 : 18)
[shader("compute")]
[numthreads(128, 1, 1)]
void cache_write_q(uint3 dtid : SV_DispatchThreadID, uniform CacheParams p)
{
    uint id = dtid.x;
    if (id >= p.T * CQ_BPR) return;
    uint t = id / CQ_BPR, blk = id % CQ_BPR;
    uint r1 = blk * 32 / INNER, i0 = blk * 32 % INNER;
    float* src = p.x + uint64_t(t) * S0 + uint64_t(r1) * S1 + i0;
    float v[32];
    float amax = 0, vmax = 0;
    [ForceUnroll]
    for (uint i = 0; i < 32; i++)
    {
        v[i] = src[i];
        if (abs(v[i]) > amax)
        {
            amax = abs(v[i]);
            vmax = v[i];
        }
    }
#if MULTI_SEQ
    uint64_t row = seq_row(SEQ_PAGES(p), uint(p.seq[t * 4]), uint(p.seq[t * 4 + 1]));
#else
    uint64_t row = p.rt[RT_N_PAST] + t;
#endif
    uint8_t* dst = byteAt(p.dst, (row * CQ_BPR + blk) * CQ_BYTES);
#if DST_FMT == FMT_F8E4M3_B32
    // f32 scale amax / 448 and E4M3 codes rounded to nearest even, as 32-bit words (blocks of 36 bytes are 4-byte aligned).
    float d = amax / 448.0;
    *(float*)dst = d;
    [ForceUnroll]
    for (uint i = 0; i < 8; i++)
    {
        *(uint*)(dst + 4 + 4 * i) = e4m3_pack4(float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]), d);
    }
#elif DST_FMT == FMT_F8E4M3
    // f8e4m3 (#1956): the E4M3 codes of the values times p.inv (1 / the static per-tensor scale, #1975; 1 for unit scales), saturated at
    // ±448, rounded to nearest even, as 32-bit words.
    [ForceUnroll]
    for (uint i = 0; i < 8; i++)
    {
        *(uint*)(dst + 4 * i) = e4m3_pack4(float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]) * p.inv, 1.0);
    }
#elif DST_FMT == FMT_Q8_0
    float d = amax / 127.0;
    float inv = d != 0 ? 1.0 / d : 0.0;
    *(uint16_t*)dst = f2h(d);
    [ForceUnroll]
    for (uint i = 0; i < 16; i++)
    {
        uint lo = uint(int(round(v[2 * i] * inv))) & 0xFF;
        uint hi = uint(int(round(v[2 * i + 1] * inv))) & 0xFF;
        *(uint16_t*)(dst + 2 + 2 * i) = uint16_t(lo | (hi << 8));
    }
#else
    float d = vmax / -8.0;
    float inv = d != 0 ? 1.0 / d : 0.0;
    *(uint16_t*)dst = f2h(d);
    [ForceUnroll]
    for (uint i = 0; i < 8; i++)
    {
        uint b0 = min(15u, uint(v[2 * i] * inv + 8.5)) | (min(15u, uint(v[2 * i + 16] * inv + 8.5)) << 4);
        uint b1 = min(15u, uint(v[2 * i + 1] * inv + 8.5)) | (min(15u, uint(v[2 * i + 17] * inv + 8.5)) << 4);
        *(uint16_t*)(dst + 2 + 2 * i) = uint16_t(b0 | (b1 << 8));
    }
#endif
}
#endif

#ifdef KERNEL_FILL
// ---------------------------------------------------------------------------------------------
// Zero-fill (state reset): one thread per uint.
struct FillParams
{
    uint* dst;
    uint count;
    uint value;
    uint stride;   // total threads in the dispatch (grid-stride loop)
};

[shader("compute")]
[numthreads(256, 1, 1)]
void fill(uint3 dtid : SV_DispatchThreadID, uniform FillParams p)
{
    for (uint i = dtid.x; i < p.count; i += p.stride) p.dst[i] = p.value;
}
#endif

#ifdef KERNEL_TO_F16
// Rows of f32 (row stride X_STRIDE elements) -> dense f16 rows of K elements, 8 per thread.
// Tensor-core GEMMs read their activations this way: half the bytes per tile load.
struct ToF16Params
{
    float* x;
    uint16_t* y;
    uint T;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void to_f16(uint3 dtid : SV_DispatchThreadID, uniform ToF16Params p)
{
    uint64_t g = dtid.x;
    uint64_t row = g / (K / 8), c = (g % (K / 8)) * 8;
    if (row >= p.T) return;
    float* xp = p.x + row * X_STRIDE + c;
    float4 a = CV_F4(xp), b = CV_F4(xp + 4);
    uint4 u;
    u.x = f32tof16(a.x) | (f32tof16(a.y) << 16);
    u.y = f32tof16(a.z) | (f32tof16(a.w) << 16);
    u.z = f32tof16(b.x) | (f32tof16(b.y) << 16);
    u.w = f32tof16(b.z) | (f32tof16(b.w) << 16);
    CV_ST16(p.y + row * K + c, u);
}
#endif

#ifdef KERNEL_TO_F16_RANGED
// Rows of f32 (row stride X_STRIDE elements) -> a row-ranged f16 copy (common.slang, f16_range_scale): dense f16 rows of K
// elements, then one scale word per row at byte offset Y_RS. One workgroup per row (f16_range_row).
#include "f16_range_row.slang"

struct ToF16RangedParams
{
    float* x;
    uint8_t* y;
    uint T;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void to_f16_ranged(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform ToF16RangedParams p)
{
    uint row = gid.x, tid = ltid.x;
    if (row >= p.T) return;
    uint word = f16_range_row(p.x + uint64_t(row) * X_STRIDE, uint64_t(p.y) + uint64_t(row) * K * 2, tid);
    if (tid == 0) *(uint*)(uint64_t(p.y) + Y_RS + uint64_t(row) * 4) = word;
}
#endif

#ifdef KERNEL_F16_RANGE_FIXUP
// Completes a row-ranged f16 copy that its producer wrote unscaled (the dual gemm_cm2's store, DUAL_Y16): the producer raised
// flags[t] to the bits of the largest magnitude it saw from 2^15 on (atomic max; 0 otherwise). Rows with a flag are converted
// again from the f32 rows x (row stride K) with f16_range_scale, and every row gets its scale word (at byte offset Y_RS of y).
// The flags are left zero for the next launch. One workgroup per row.
// FIXUP_FROM_HALF (a row norm's ranged copy, #1147: the norm may leave its f32 rows out): only the values whose unscaled f16 reaches
// 2^15 are read from x (the norm stores those); the others are scaled from their f16 value, which is the conversion's result except
// where the scaled value is an f16 subnormal (rounded twice there, at most one subnormal step apart).
struct F16RangeFixupParams
{
    float* x;
    uint8_t* y;
    uint* flags;
    uint T;
};

groupshared uint gRangeFlag;

[shader("compute")]
[numthreads(256, 1, 1)]
void f16_range_fixup(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform F16RangeFixupParams p)
{
    uint row = gid.x, tid = ltid.x;
    if (row >= p.T) return;
    if (tid == 0) gRangeFlag = p.flags[row];
    GroupMemoryBarrierWithGroupSync();
    uint flag = gRangeFlag;
    uint* word = (uint*)(uint64_t(p.y) + Y_RS + uint64_t(row) * 4);
    if (flag == 0)
    {
        if (tid == 0) *word = 0u;
        return;
    }
    float s = f16_range_scale(asfloat(flag));
    float* xr = p.x + uint64_t(row) * K;
    uint64_t yr = uint64_t(p.y) + uint64_t(row) * K * 2;
    for (uint c = tid * 8; c < K; c += 2048)
    {
#ifdef FIXUP_FROM_HALF
        uint4 h = CV_U4(yr + uint64_t(c) * 2);
        float v[8] = { f16tof32(h.x & 0xFFFFu), f16tof32(h.x >> 16), f16tof32(h.y & 0xFFFFu), f16tof32(h.y >> 16),
                       f16tof32(h.z & 0xFFFFu), f16tof32(h.z >> 16), f16tof32(h.w & 0xFFFFu), f16tof32(h.w >> 16) };
        [ForceUnroll] for (uint e = 0; e < 8; e++) if (abs(v[e]) >= 32768.0) v[e] = xr[c + e];
        float4 a = float4(v[0], v[1], v[2], v[3]) * s, b = float4(v[4], v[5], v[6], v[7]) * s;
#else
        float4 a = CV_F4(xr + c) * s, b = CV_F4(xr + c + 4) * s;
#endif
        CV_ST16(yr + uint64_t(c) * 2, uint4(f32tof16(a.x) | (f32tof16(a.y) << 16), f32tof16(a.z) | (f32tof16(a.w) << 16),
                                            f32tof16(b.x) | (f32tof16(b.y) << 16), f32tof16(b.z) | (f32tof16(b.w) << 16)));
    }
    if (tid == 0)
    {
        *word = s == 1.0 ? 0u : asuint(1.0 / s);
        p.flags[row] = 0u;
    }
}
#endif

#ifdef KERNEL_F16_RANGE_UNSCALE
// Undoes the row scales of a row-ranged f16 copy (common.slang, f16_range_scale) in the output of a GEMM that read it: rows of
// y (N values, row stride Y_STRIDE) whose scale word (byte offset X_RS of x) is set are multiplied by its inverse. 64 rows per
// workgroup; the rows without a scale (nearly all) cost one word read.
struct F16RangeUnscaleParams
{
    uint8_t* x;
    float* y;
    uint T;
};

groupshared uint gUnscale[64];

[shader("compute")]
[numthreads(64, 1, 1)]
void f16_range_unscale(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform F16RangeUnscaleParams p)
{
    uint t0 = gid.x * 64, tid = ltid.x;
    uint word = t0 + tid < p.T ? *(uint*)(uint64_t(p.x) + X_RS + uint64_t(t0 + tid) * 4) : 0u;
    gUnscale[tid] = word;
    GroupMemoryBarrierWithGroupSync();
    for (uint r = 0; r < 64; r++)
    {
        uint w = gUnscale[r];
        if (w == 0) continue;
        float inv = f16_range_inverse(w);
        float* yr = p.y + uint64_t(t0 + r) * Y_STRIDE;
        for (uint n = tid; n < N; n += 64) yr[n] *= inv;
    }
}
#endif

#if defined(KERNEL_SPLIT_ROWS) || defined(KERNEL_SPLIT_ROWS_NARROW)
// Rows of f32 (row stride X_STRIDE elements) -> the split f16 form of the split-f16 GEMM (common.slang): per row
// 4K + 16 bytes holding K hi halves, K lo halves and 1 / split_scale of the row's largest magnitude (the row was multiplied
// by split_scale before splitting). One workgroup per row, 8 values per thread and step.
// SPLIT_PARTS = 1 (fast matrix precision): the hi halves only, 2K + 16 bytes per row (K hi halves, then 1 / split_scale).
#ifndef SPLIT_PARTS
#define SPLIT_PARTS 3
#endif
#if SPLIT_PARTS == 1
#define SPLIT_HALVES 1
#else
#define SPLIT_HALVES 2
#endif
struct SplitRowsParams
{
    float* x;
    uint8_t* y;
    uint T;
};

groupshared float gSplitMax[8];

[shader("compute")]
[numthreads(256, 1, 1)]
void split_rows(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform SplitRowsParams p)
{
    uint row = gid.x, tid = ltid.x;
    float* xr = p.x + uint64_t(row) * X_STRIDE;
    float m = 0;
    for (uint c = tid * 8; c < K; c += 2048)
    {
        float4 a = CV_F4(xr + c), b = CV_F4(xr + c + 4);
        m = max(m, max(max(max(abs(a.x), abs(a.y)), max(abs(a.z), abs(a.w))), max(max(abs(b.x), abs(b.y)), max(abs(b.z), abs(b.w)))));
    }
    m = WaveActiveMax(m);
    if (tid % 32 == 0) gSplitMax[tid / 32] = m;
    GroupMemoryBarrierWithGroupSync();
    m = max(max(max(gSplitMax[0], gSplitMax[1]), max(gSplitMax[2], gSplitMax[3])), max(max(gSplitMax[4], gSplitMax[5]), max(gSplitMax[6], gSplitMax[7])));
    float s = split_scale(m);
    uint64_t yr = uint64_t(p.y) + uint64_t(row) * (2 * SPLIT_HALVES * uint64_t(K) + 16);
    for (uint c = tid * 8; c < K; c += 2048)
    {
        float4 a = CV_F4(xr + c), b = CV_F4(xr + c + 4);
        float v[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        uint4 lo;
        uint4 hi = split8_scaled(v, s, lo);
        CV_ST16(yr + uint64_t(c) * 2, hi);
#if SPLIT_HALVES == 2
        CV_ST16(yr + (uint64_t(K) + c) * 2, lo);
#endif
    }
    if (tid == 0) *(float*)(yr + 2 * SPLIT_HALVES * uint64_t(K)) = 1.0 / s;
}

#ifdef KERNEL_SPLIT_ROWS_NARROW
// split_rows for short rows (K up to 512, where most of split_rows' 256 threads would idle): SPLIT_LANES lanes of a subgroup
// (a power of two up to 32) per row, 256 / SPLIT_LANES rows per workgroup. Same values and layout as split_rows.
[shader("compute")]
[numthreads(256, 1, 1)]
void split_rows_narrow(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform SplitRowsParams p)
{
    uint lane = WaveGetLaneIndex();
    uint l = ltid.x % SPLIT_LANES;
    uint row = gid.x * (256 / SPLIT_LANES) + ltid.x / SPLIT_LANES;
    bool live = row < p.T;
    float* xr = p.x + uint64_t(live ? row : 0) * X_STRIDE;
    float m = 0;
    if (live)
    {
        for (uint c = l * 8; c < K; c += SPLIT_LANES * 8)
        {
            float4 a = CV_F4(xr + c), b = CV_F4(xr + c + 4);
            m = max(m, max(max(max(abs(a.x), abs(a.y)), max(abs(a.z), abs(a.w))), max(max(abs(b.x), abs(b.y)), max(abs(b.z), abs(b.w)))));
        }
    }
    [ForceUnroll] for (uint d = 1; d < SPLIT_LANES; d <<= 1) m = max(m, WaveReadLaneAt(m, lane ^ d));
    if (!live) return;
    float s = split_scale(m);
    uint64_t yr = uint64_t(p.y) + uint64_t(row) * (2 * SPLIT_HALVES * uint64_t(K) + 16);
    for (uint c = l * 8; c < K; c += SPLIT_LANES * 8)
    {
        float4 a = CV_F4(xr + c), b = CV_F4(xr + c + 4);
        float v[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        uint4 lo;
        uint4 hi = split8_scaled(v, s, lo);
        CV_ST16(yr + uint64_t(c) * 2, hi);
#if SPLIT_HALVES == 2
        CV_ST16(yr + (uint64_t(K) + c) * 2, lo);
#endif
    }
    if (l == 0) *(float*)(yr + 2 * SPLIT_HALVES * uint64_t(K)) = 1.0 / s;
}
#endif
#endif

#ifdef KERNEL_SPLIT_BLOCKS
// Rows of f32 (row stride X_STRIDE elements) -> block-split rows (common.slang, SPLIT_BLOCK_ROW_BYTES; #429), for the steps whose
// rows no producing GEMM wrote in that form. One thread per 8 values, the 4 threads of a 32-value block in consecutive lanes
// (K % 32 == 0). Values and rounding equal the producers' (split_h1 per value, split_scale of the block's largest magnitude).
// SPLIT_PARTS 1 (fast matrix precision, #835): the block-scaled rows (hi halves only, SCALED_BLOCK_ROW_BYTES).
#ifndef SPLIT_PARTS
#define SPLIT_PARTS 3
#endif
#if SPLIT_PARTS == 1
#define SPLIT_BLOCK_HALVES 1
#else
#define SPLIT_BLOCK_HALVES 2
#endif
struct SplitBlocksParams
{
    float* x;
    uint8_t* y;
    uint T;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void split_blocks(uint3 dtid : SV_DispatchThreadID, uniform SplitBlocksParams p)
{
    uint lane = WaveGetLaneIndex();
    uint64_t i = dtid.x;
    uint64_t row = i / (K / 8), c = (i % (K / 8)) * 8;
    bool live = row < p.T;
    float v[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    if (live)
    {
        float* xr = p.x + row * X_STRIDE + c;
        float4 a = CV_F4(xr), b = CV_F4(xr + 4);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    }
    float m = 0;
    [ForceUnroll] for (uint e = 0; e < 8; e++) m = max(m, abs(v[e]));
    m = max(m, WaveReadLaneAt(m, lane ^ 1));
    m = max(m, WaveReadLaneAt(m, lane ^ 2));
    if (!live) return;
    float s = split_scale(m);
    uint4 lo;
    uint4 hi = split8_scaled(v, s, lo);
    uint64_t yr = uint64_t(p.y) + row * (2 * SPLIT_BLOCK_HALVES * uint64_t(K) + SPLIT_BLOCK_SCALE_BYTES(K));
    CV_ST16(yr + c * 2, hi);
#if SPLIT_BLOCK_HALVES == 2
    CV_ST16(yr + (uint64_t(K) + c) * 2, lo);
#endif
    if (c % 32 == 0) *(float*)(yr + 2 * SPLIT_BLOCK_HALVES * uint64_t(K) + (c / 32) * 4) = 1.0 / s;
}
#endif

#ifdef KERNEL_SPLIT_STRIDED
// A strided f32 matrix of R rows x K values (value (r, k) at x + r * SR + k * SKS) -> split f16 rows, the operands of the split-f16
// GEMM for products of two activations (bmm, #464): with SPLIT_X the activation layout of split_rows (per row 2 * SPLIT_HALVES * K
// bytes, then 1 / split_scale times ALPHA as f32 at the row's end, 16 bytes reserved), else the weight layout of the host's split
// (SplitScaleTable: per row K hi halves, then K lo halves; split_scale of the row in s[r]). Values and scales equal split_rows'
// for the same row. 32 rows per workgroup; reads go along whichever of rows / values is contiguous (ROWS_FAST: SR == 1), and each
// 64-value chunk is transposed through shared memory so the f16 rows are written in 16-byte runs. Needs K % 8 == 0.
#ifndef SPLIT_PARTS
#define SPLIT_PARTS 3
#endif
#if SPLIT_PARTS == 1
#define SPLIT_HALVES 1
#else
#define SPLIT_HALVES 2
#endif
#ifndef SPLIT_X
#define SPLIT_X 0
#endif
#ifndef ALPHA
#define ALPHA 1.0
#endif
struct SplitStridedParams
{
    float* x;
    uint8_t* y;
    float* s;
};

#define SS_ROWS 32
#define SS_CHUNK 64
#if SPLIT_X
#define SS_ROW_BYTES (2 * SPLIT_HALVES * uint64_t(K) + 16)
#else
#define SS_ROW_BYTES (2 * SPLIT_HALVES * uint64_t(K))
#endif
groupshared float gSsTile[SS_ROWS][SS_CHUNK + 1];
groupshared float gSsMax[SS_ROWS][8];

[shader("compute")]
[numthreads(256, 1, 1)]
void split_strided(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform SplitStridedParams p)
{
    uint tid = ltid.x;
    uint r0 = gid.x * SS_ROWS;
#if ROWS_FAST
    uint rr = tid % SS_ROWS, kl = tid / SS_ROWS;
#else
    uint rr = tid / 8, kl = tid % 8;
#endif
    bool live = r0 + rr < R;
    float* xr = p.x + uint64_t(live ? r0 + rr : 0) * SR;
    float m = 0;
    if (live)
    {
        for (uint k = kl; k < K; k += 8) m = max(m, abs(xr[uint64_t(k) * SKS]));
    }
    gSsMax[rr][kl] = m;
    GroupMemoryBarrierWithGroupSync();
    // The writer of a chunk: row wr's values g * 8 .. g * 8 + 7.
    uint wr = tid / 8, g = tid % 8;
    float s = 0;
    [ForceUnroll] for (uint j = 0; j < 8; j++) s = max(s, gSsMax[wr][j]);
    s = split_scale(s);
    bool wlive = r0 + wr < R;
    uint64_t yr = uint64_t(p.y) + uint64_t(wlive ? r0 + wr : 0) * SS_ROW_BYTES;
    for (uint k0 = 0; k0 < K; k0 += SS_CHUNK)
    {
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll]
        for (uint j = 0; j < SS_CHUNK / 8; j++)
        {
            uint k = k0 + kl + j * 8;
            gSsTile[rr][kl + j * 8] = live && k < K ? xr[uint64_t(k) * SKS] : 0.0;
        }
        GroupMemoryBarrierWithGroupSync();
        uint k = k0 + g * 8;
        if (wlive && k < K)
        {
            float v[8];
            [ForceUnroll] for (uint e = 0; e < 8; e++) v[e] = gSsTile[wr][g * 8 + e];
            uint4 lo;
            uint4 hi = split8_scaled(v, s, lo);
            CV_ST16(yr + uint64_t(k) * 2, hi);
#if SPLIT_HALVES == 2
            CV_ST16(yr + (uint64_t(K) + k) * 2, lo);
#endif
        }
    }
    if (wlive && g == 0)
    {
#if SPLIT_X
        *(float*)(yr + 2 * SPLIT_HALVES * uint64_t(K)) = (1.0 / s) * ALPHA;
#else
        p.s[r0 + wr] = s;
#endif
    }
}
#endif
