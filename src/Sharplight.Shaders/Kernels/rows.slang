// Row kernels over the innermost axis (one subgroup per row): Softmax, LayerNorm, ReduceSum/Max, ArgMax; LayerNorm of
// few rows also with one workgroup per row.
// Rows are addressed as [T, R1, D] with strides (S0, S1) elements; outputs are dense.
// Macros: D, R1, S0, S1, SG, ROWS_PER_WG (default 4)
#include "common.slang"

#ifndef ROWS_PER_WG
#define ROWS_PER_WG 4
#endif

// LayerNorm's split-f16 output (#69): with LN_YS the parameters carry ys, the split rows the split-f16 GEMM reads (data.slang
// split_rows' layout: per row K hi halves, K lo halves (SPLIT_PARTS 1: none) and 1 / split_scale of the row's largest magnitude,
// 2 * LN_HALVES * D + 16 bytes), written from the normalized values (bit-identical to split_rows of the f32 output) where
// LN_SPLIT is 1 (also the f32 rows) or 2 (the split rows only: every reader of the output takes them).
// LN_F16 (layernorm_wg only, #1708): ys is instead the f16 copy the f16 tensor-core GEMMs read (rows of D halves); with LN_F16_RS
// (the byte offset of its per-row scale words in ys) a row-ranged copy (common.slang, f16_range_scale): bit-identical to
// to_f16_ranged (data.slang) of the f32 output, so its readers need no conversion launch. LN_SPLIT 1 / 2 as above.
#ifndef LN_SPLIT
#define LN_SPLIT 0
#endif
#if SPLIT_PARTS == 1
#define LN_HALVES 1
#else
#define LN_HALVES 2
#endif
#if LN_YS
#define LN_YS_FIELD uint8_t* ys;
#else
#define LN_YS_FIELD
#endif

#ifdef KERNEL_SOFTMAX
// y = softmax(x * SCALE) (LOG_SOFTMAX: log-softmax)
struct SoftmaxParams { float* x; float* y; uint T; };

[shader("compute")]
[numthreads(SG * ROWS_PER_WG, 1, 1)]
void softmax(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform SoftmaxParams p)
{
    uint lane = ltid.x % SG;
    uint row = gid.x * ROWS_PER_WG + ltid.x / SG;
    if (row >= p.T * R1) return;
    uint t = row / R1, r1 = row % R1;
    float* xr = p.x + uint64_t(t) * S0 + uint64_t(r1) * S1;
    float* yr = p.y + uint64_t(row) * D;
    float m = -3.4028235e38;
    for (uint i = lane; i < D; i += SG) m = max(m, xr[i] * SCALE);
    m = WaveActiveMax(m);
    float s = 0;
    for (uint i = lane; i < D; i += SG) s += exp(xr[i] * SCALE - m);
    s = WaveActiveSum(s);
#if LOG_SOFTMAX
    float ls = log(s);
    for (uint i = lane; i < D; i += SG) yr[i] = xr[i] * SCALE - m - ls;
#else
    float inv = 1.0 / s;
    for (uint i = lane; i < D; i += SG) yr[i] = exp(xr[i] * SCALE - m) * inv;
#endif
}
#endif

#ifdef KERNEL_LAYERNORM
// y = (x - mean) / sqrt(var + EPS) * w + b   (HAS_W / HAS_B)
struct LnParams { float* x; float* w; float* b; float* y; LN_YS_FIELD uint T; };

[shader("compute")]
[numthreads(SG * ROWS_PER_WG, 1, 1)]
void layernorm(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform LnParams p)
{
    uint lane = ltid.x % SG;
    uint row = gid.x * ROWS_PER_WG + ltid.x / SG;
    if (row >= p.T * R1) return;
    uint t = row / R1, r1 = row % R1;
    float* xr = p.x + uint64_t(t) * S0 + uint64_t(r1) * S1;
    float* yr = p.y + uint64_t(row) * D;
    float s = 0;
    for (uint i = lane; i < D; i += SG) s += xr[i];
    float mean = WaveActiveSum(s) / float(D);
    float v = 0;
    for (uint i = lane; i < D; i += SG) { float d = xr[i] - mean; v += d * d; }
    float rstd = rsqrt(WaveActiveSum(v) / float(D) + EPS);
    for (uint i = lane; i < D; i += SG)
    {
        float r = (xr[i] - mean) * rstd;
#if HAS_W
        r *= p.w[i];
#endif
#if HAS_B
        r += p.b[i];
#endif
        yr[i] = r;
    }
}
#endif

#ifdef KERNEL_LAYERNORM_WG
// LayerNorm of few rows (decode): one 256-thread workgroup per row, the row held in registers between the passes
// (a single subgroup walking a few-thousand-wide row is latency bound). Same math and macros as layernorm.
#define LN_THREADS 256
#define LN_PER ((D + LN_THREADS - 1) / LN_THREADS)
struct LnParams { float* x; float* w; float* b; float* y; LN_YS_FIELD uint T; };
groupshared float lnPart[LN_THREADS];

float ln_block_sum(float v, uint tid)
{
    v = wave_sum_f(v);
    uint lanes = WaveGetLaneCount();
    if (wave_first_lane()) lnPart[tid / lanes] = v;
    GroupMemoryBarrierWithGroupSync();
    float total = 0;
    for (uint i = 0; i < LN_THREADS / lanes; i++) total += lnPart[i];
    GroupMemoryBarrierWithGroupSync();
    return total;
}

float ln_block_max(float v, uint tid)
{
    v = wave_max_f(v);
    uint lanes = WaveGetLaneCount();
    if (wave_first_lane()) lnPart[tid / lanes] = v;
    GroupMemoryBarrierWithGroupSync();
    float total = 0;
    for (uint i = 0; i < LN_THREADS / lanes; i++) total = max(total, lnPart[i]);
    GroupMemoryBarrierWithGroupSync();
    return total;
}

[shader("compute")]
[numthreads(LN_THREADS, 1, 1)]
void layernorm_wg(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform LnParams p)
{
    uint tid = ltid.x;
    uint row = gid.x;
    uint t = row / R1, r1 = row % R1;
    float* xr = p.x + uint64_t(t) * S0 + uint64_t(r1) * S1;
    float* yr = p.y + uint64_t(row) * D;
    float v[LN_PER];
    float s = 0;
    [ForceUnroll]
    for (uint k = 0; k < LN_PER; k++)
    {
        uint i = tid + k * LN_THREADS;
        v[k] = i < D ? xr[i] : 0.0;
        s += v[k];
    }
    float mean = ln_block_sum(s, tid) / float(D);
    float q = 0;
    [ForceUnroll]
    for (uint k = 0; k < LN_PER; k++)
    {
        // Explicit fma (#1708): the driver contracts a plain sum of products differently per variant (LN_SPLIT 0 / 1 / 2, LN_F16),
        // and every variant must compute the same rows (docs/notes/gpu-common.md, contraction).
        float d = tid + k * LN_THREADS < D ? v[k] - mean : 0.0;
        q = fma(d, d, q);
    }
    float rstd = rsqrt(ln_block_sum(q, tid) / float(D) + EPS);
#if LN_SPLIT
    float m = 0;
#endif
    [ForceUnroll]
    for (uint k = 0; k < LN_PER; k++)
    {
        uint i = tid + k * LN_THREADS;
        if (i < D)
        {
            float r = (v[k] - mean) * rstd;
#if HAS_W && HAS_B
            r = fma(r, p.w[i], p.b[i]);
#elif HAS_W
            r *= p.w[i];
#elif HAS_B
            r += p.b[i];
#endif
#if LN_SPLIT != 2
            yr[i] = r;
#endif
#if LN_SPLIT
            v[k] = r;
            m = max(m, abs(r));
#endif
        }
    }
#if LN_SPLIT && defined(LN_F16)
#ifdef LN_F16_RS
    float sc = f16_range_scale(ln_block_max(m, tid));
#else
    float sc = 1.0;
#endif
    uint64_t ysr = uint64_t(p.ys) + uint64_t(row) * (2 * uint64_t(D));
    [ForceUnroll]
    for (uint k = 0; k < LN_PER; k++)
    {
        // A lane pair stores one word: the even lane both halves.
        uint i = tid + k * LN_THREADS;
        uint h = f32tof16(v[k] * sc);
        uint hOther = WaveReadLaneAt(h, WaveGetLaneIndex() ^ 1u);
        if (i < D && (tid & 1u) == 0) *(uint*)(ysr + uint64_t(i) * 2) = h | (hOther << 16);
    }
#ifdef LN_F16_RS
    if (tid == 0) *(uint*)(uint64_t(p.ys) + LN_F16_RS + uint64_t(row) * 4) = sc == 1.0 ? 0u : asuint(1.0 / sc);
#endif
#elif LN_SPLIT
    float sc = split_scale(ln_block_max(m, tid));
    uint64_t ysr = uint64_t(p.ys) + uint64_t(row) * (2 * LN_HALVES * uint64_t(D) + 16);
    [ForceUnroll]
    for (uint k = 0; k < LN_PER; k++)
    {
        // A lane pair stores one word each: the even lane both hi parts, the odd lane both lo parts.
        uint i = tid + k * LN_THREADS;
        uint16_t lo;
        uint16_t hi = split_h1(v[k] * sc, lo);
        uint hiOther = WaveReadLaneAt(uint(hi), WaveGetLaneIndex() ^ 1u);
        uint loOther = WaveReadLaneAt(uint(lo), WaveGetLaneIndex() ^ 1u);
        if (i < D)
        {
            if ((tid & 1u) == 0) *(uint*)(ysr + uint64_t(i) * 2) = uint(hi) | (hiOther << 16);
            else if (LN_HALVES == 2) *(uint*)(ysr + (uint64_t(D) + i - 1) * 2) = loOther | (uint(lo) << 16);
        }
    }
    if (tid == 0) *(float*)(ysr + 2 * LN_HALVES * uint64_t(D)) = 1.0 / sc;
#endif
}
#endif

#ifdef KERNEL_LAYERNORM_CS
// LayerNorm over a channel-strided view (rows adjacent in memory, the D values of a row SI elements apart, e.g. the
// channels-last view of an NCHW tensor): a 256-thread workgroup normalizes 32 rows. The statistics passes read with the
// rows across the lanes (coalesced); the output pass transposes 32x32 blocks through shared memory so both the strided
// reads and the dense row writes are coalesced. Same math and macros as layernorm plus SI (S1 must be 1).
#define LNC_ROWS 32
#define LNC_THREADS 256
#define LNC_PARTS (LNC_THREADS / LNC_ROWS)
struct LnParams { float* x; float* w; float* b; float* y; LN_YS_FIELD uint T; };
groupshared float lncPart[LNC_PARTS][LNC_ROWS];
groupshared float lncStat[2][LNC_ROWS];
groupshared float lncTile[32][33];
#define LNC_KEEP 384
// Block c0 of the 32 rows into lncTile (row rr's value c0 + j at lncTile[j][rr]).
#define LNC_LOAD_TILE(c0) \
    GroupMemoryBarrierWithGroupSync(); \
    [ForceUnroll] for (uint kt = 0; kt < 32 / LNC_PARTS; kt++) \
    { \
        uint ct = (c0) + sub + kt * LNC_PARTS; \
        lncTile[sub + kt * LNC_PARTS][lane] = valid && ct < D ? xr[uint64_t(ct) * SI] : 0.0; \
    } \
    GroupMemoryBarrierWithGroupSync()
#if HAS_W
#define LNC_W(c) * ((c) < D ? p.w[c] : 0.0)
#else
#define LNC_W(c)
#endif
#if HAS_B
#define LNC_B(c) + ((c) < D ? p.b[c] : 0.0)
#else
#define LNC_B(c)
#endif
// The normalized value c of the tile's row rr (lane = c % 32).
#define LNC_VALUE(rr, c) ((lncTile[lane][rr] - lncStat[0][rr]) * lncStat[1][rr] LNC_W(c) LNC_B(c))
// Each row's split scale from the subgroup maximum of lsc (the row's largest magnitude), and its 1 / scale word.
#define LNC_SCALES() \
    [ForceUnroll] for (uint ks = 0; ks < 32 / LNC_PARTS; ks++) \
    { \
        lsc[ks] = split_scale(WaveActiveMax(lsc[ks])); \
        uint srow = gid.x * LNC_ROWS + sub + ks * LNC_PARTS; \
        if (lane == 0 && srow < rows) \
        { \
            *(float*)(uint64_t(p.ys) + uint64_t(srow) * (2 * LN_HALVES * uint64_t(D) + 16) + 2 * LN_HALVES * uint64_t(D)) = 1.0 / lsc[ks]; \
        } \
    }
#if LN_SPLIT
// Value v (column c) of row rr: the f32 row (LN_SPLIT 1) and the split parts scaled by sc, a lane pair storing one word each
// (the even lane both hi parts, the odd lane both lo parts).
#define LNC_STORE(rr, c, v, sc) \
    { \
        uint orow = gid.x * LNC_ROWS + (rr); \
        uint16_t lo; \
        uint16_t hi = split_h1((v) * (sc), lo); \
        uint hiOther = WaveReadLaneAt(uint(hi), lane ^ 1u); \
        uint loOther = WaveReadLaneAt(uint(lo), lane ^ 1u); \
        if (orow < rows && (c) < D) \
        { \
            LNC_STORE_F32(orow, c, v); \
            uint64_t ysr = uint64_t(p.ys) + uint64_t(orow) * (2 * LN_HALVES * uint64_t(D) + 16); \
            if ((lane & 1u) == 0) *(uint*)(ysr + uint64_t(c) * 2) = uint(hi) | (hiOther << 16); \
            else if (LN_HALVES == 2) *(uint*)(ysr + (uint64_t(D) + (c) - 1) * 2) = loOther | (uint(lo) << 16); \
        } \
    }
#else
#define LNC_STORE(rr, c, v, sc) \
    { \
        uint orow = gid.x * LNC_ROWS + (rr); \
        if (orow < rows && (c) < D) { LNC_STORE_F32(orow, c, v); } \
    }
#endif
#if LN_SPLIT == 2
#define LNC_STORE_F32(orow, c, v)
#else
#define LNC_STORE_F32(orow, c, v) p.y[uint64_t(orow) * D + (c)] = (v)
#endif

[shader("compute")]
[numthreads(LNC_THREADS, 1, 1)]
void layernorm_cs(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform LnParams p)
{
    uint tid = ltid.x;
    uint r = tid % LNC_ROWS, part = tid / LNC_ROWS;
    uint rows = p.T * R1;
    uint row = gid.x * LNC_ROWS + r;
    bool valid = row < rows;
    float* xr = p.x + uint64_t(row / R1) * S0 + uint64_t(row % R1) * S1;
    float s = 0;
    if (valid)
    {
        for (uint i = part; i < D; i += LNC_PARTS) s += xr[uint64_t(i) * SI];
    }
    lncPart[part][r] = s;
    GroupMemoryBarrierWithGroupSync();
    if (tid < LNC_ROWS)
    {
        float t = 0;
        [ForceUnroll] for (uint k = 0; k < LNC_PARTS; k++) t += lncPart[k][tid];
        lncStat[0][tid] = t / float(D);
    }
    GroupMemoryBarrierWithGroupSync();
    float mean = lncStat[0][r];
    float q = 0;
    if (valid)
    {
        for (uint i = part; i < D; i += LNC_PARTS) { float d = xr[uint64_t(i) * SI] - mean; q += d * d; }
    }
    lncPart[part][r] = q;
    GroupMemoryBarrierWithGroupSync();
    if (tid < LNC_ROWS)
    {
        float t = 0;
        [ForceUnroll] for (uint k = 0; k < LNC_PARTS; k++) t += lncPart[k][tid];
        lncStat[1][tid] = rsqrt(t / float(D) + EPS);
    }
    // Output: blocks of 32 values of the 32 rows; read with the rows across the lanes, write with the values across them.
    // Subgroup sub holds rows sub + 8 k, its lanes 32 consecutive values (the split rows need 32-lane subgroups).
    uint lane = tid % 32, sub = tid / 32;
#if LN_SPLIT
    // The split rows' scales need each row's largest magnitude before any split value is stored: rows up to LNC_KEEP values
    // keep their normalized values in registers, longer ones walk the blocks twice.
    float lsc[32 / LNC_PARTS];
    [ForceUnroll] for (uint k = 0; k < 32 / LNC_PARTS; k++) lsc[k] = 0;
#if D <= LNC_KEEP
    float lv[D / 32][32 / LNC_PARTS];
    [ForceUnroll] for (uint blk = 0; blk < D / 32; blk++)
    {
        LNC_LOAD_TILE(blk * 32);
        [ForceUnroll] for (uint k = 0; k < 32 / LNC_PARTS; k++)
        {
            uint rr = sub + k * LNC_PARTS;
            float v = LNC_VALUE(rr, blk * 32 + lane);
            lv[blk][k] = v;
            lsc[k] = gid.x * LNC_ROWS + rr < rows ? max(lsc[k], abs(v)) : 0.0;
        }
    }
    LNC_SCALES();
    [ForceUnroll] for (uint blk = 0; blk < D / 32; blk++)
    {
        [ForceUnroll] for (uint k = 0; k < 32 / LNC_PARTS; k++)
        {
            LNC_STORE(sub + k * LNC_PARTS, blk * 32 + lane, lv[blk][k], lsc[k]);
        }
    }
    return;
#else
    for (uint c0 = 0; c0 < D; c0 += 32)
    {
        LNC_LOAD_TILE(c0);
        [ForceUnroll] for (uint k = 0; k < 32 / LNC_PARTS; k++)
        {
            uint rr = sub + k * LNC_PARTS;
            float v = LNC_VALUE(rr, c0 + lane);
            if (gid.x * LNC_ROWS + rr < rows && c0 + lane < D) lsc[k] = max(lsc[k], abs(v));
        }
    }
    LNC_SCALES();
#endif
#endif
    for (uint c0 = 0; c0 < D; c0 += 32)
    {
        LNC_LOAD_TILE(c0);
        [ForceUnroll] for (uint k = 0; k < 32 / LNC_PARTS; k++)
        {
            uint rr = sub + k * LNC_PARTS;
#if LN_SPLIT
            LNC_STORE(rr, c0 + lane, LNC_VALUE(rr, c0 + lane), lsc[k]);
#else
            LNC_STORE(rr, c0 + lane, LNC_VALUE(rr, c0 + lane), 1.0);
#endif
        }
    }
}
#endif

#ifdef KERNEL_ROWREDUCE_NARROW
// Reduction of short rows (D up to 32, e.g. the k expert slots of a MoE block): one thread per row, with an inner
// stride SI so permuted views ([T, H, k] over [T, k, H]) need no dense copy and neighbouring threads read neighbouring
// addresses. MODE as in rowreduce.
struct RrParams { float* x; float* y; uint T; };

[shader("compute")]
[numthreads(256, 1, 1)]
void rowreduce_narrow(uint3 tid : SV_DispatchThreadID, uniform RrParams p)
{
    uint row = tid.x;
    if (row >= p.T * R1) return;
    uint t = row / R1, r1 = row % R1;
    float* xr = p.x + uint64_t(t) * S0 + uint64_t(r1) * S1;
#if MODE == 0
    float s = 0;
    [ForceUnroll] for (uint i = 0; i < D; i++) s += xr[uint64_t(i) * SI];
    p.y[row] = s;
#elif MODE == 1
    float m = -3.4028235e38;
    [ForceUnroll] for (uint i = 0; i < D; i++) m = max(m, xr[uint64_t(i) * SI]);
    p.y[row] = m;
#else
    float m = xr[0];
    uint best = 0;
    [ForceUnroll] for (uint i = 1; i < D; i++) { float v = xr[uint64_t(i) * SI]; if (v > m) { m = v; best = i; } }
    ((uint*)p.y)[row] = best;
#endif
}
#endif

#ifdef KERNEL_ROWREDUCE
// MODE 0 = sum, 1 = max, 2 = argmax (i32 output, first maximum). Output dense [T*R1].
struct RrParams { float* x; float* y; uint T; };

[shader("compute")]
[numthreads(SG * ROWS_PER_WG, 1, 1)]
void rowreduce(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform RrParams p)
{
    uint lane = ltid.x % SG;
    uint row = gid.x * ROWS_PER_WG + ltid.x / SG;
    if (row >= p.T * R1) return;
    uint t = row / R1, r1 = row % R1;
    float* xr = p.x + uint64_t(t) * S0 + uint64_t(r1) * S1;
#if MODE == 0
    float s = 0;
    for (uint i = lane; i < D; i += SG) s += xr[i];
    s = WaveActiveSum(s);
    if (lane == 0) p.y[row] = s;
#elif MODE == 1
    float m = -3.4028235e38;
    for (uint i = lane; i < D; i += SG) m = max(m, xr[i]);
    m = WaveActiveMax(m);
    if (lane == 0) p.y[row] = m;
#else
    float m = -3.4028235e38;
    uint bi = 0xFFFFFFFFu;
    for (uint i = lane; i < D; i += SG) { float v = xr[i]; if (v > m || bi == 0xFFFFFFFFu) { m = v; bi = i; } }
    float gm = WaveActiveMax(m);
    uint cand = (m == gm) ? bi : 0xFFFFFFFFu;
    uint best = WaveActiveMin(cand);
    if (lane == 0) ((uint*)p.y)[row] = best;
#endif
}
#endif
