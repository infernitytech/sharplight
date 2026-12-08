// Rotary embedding. x: [T, H, D] with strides (S0, S1), inner contiguous; positions: i32 [T, A];
// y: dense [T, H, D]. One thread per (t, h, pair).
// Macros: H, D, S0, S1, A, ROT (rotated dims), THETA_SCALE (= base^(-2/ROT)), FREQ_SCALE, ATTN_FACTOR (cos/sin multiplier, YaRN magnitude),
//         NEOX (1 = pairs (i, i+ROT/2), 0 = pairs (2i, 2i+1)),
//         MROPE (0/1), INTERLEAVED (0/1), SEC0..SEC3 (multi-axis sections),
//         PER_ELEMENT (0/1): the sections index the rotated elements two by two (element e takes the axis of pair section e / 2), so the two
//         elements of a neox pair can follow different axes (XD-RoPE),
//         HAS_FF (0/1): per-frequency divisors ff[ROT/2] (theta_i /= ff[i]; llama3 / yarn / longrope scaling)
#include "common.slang"

struct Params
{
    float* x;
    int* pos;
    float* y;
    float* ff;
    uint T;
};

uint axis_for_pair(uint i)
{
#if MROPE
    const uint secDims = SEC0 + SEC1 + SEC2 + SEC3;
    uint sector = i % secDims;
#if INTERLEAVED
    if (sector % 3 == 1 && sector < 3 * SEC1) return 1;
    if (sector % 3 == 2 && sector < 3 * SEC2) return 2;
    if (sector % 3 == 0 && sector < 3 * SEC0) return 0;
    return 3;
#else
    if (sector < SEC0) return 0;
    if (sector < SEC0 + SEC1) return 1;
    if (sector < SEC0 + SEC1 + SEC2) return 2;
    return 3;
#endif
#else
    return 0;
#endif
}

// The rotation angle of frequency i at the position on an axis.
float angle(int* pos, float* ff, uint t, uint axis, uint i)
{
    float position = float(pos[t * A + axis]);
    float theta = FREQ_SCALE * position * pow(THETA_SCALE, float(i));
#if HAS_FF
    theta /= ff[i];
#endif
    return theta;
}

// cos and sin (times ATTN_FACTOR) of the angles of pair i, whose elements are i0 and i1: (c, s) for i0 and (c2, s2) for i1. Without
// per-element sections both elements share one angle.
void pair_angles(int* pos, float* ff, uint t, uint i, uint i0, uint i1, out float c, out float s, out float c2, out float s2)
{
#if PER_ELEMENT
    float theta = angle(pos, ff, t, axis_for_pair(i0 / 2), i);
    float theta2 = angle(pos, ff, t, axis_for_pair(i1 / 2), i);
#else
    float theta = angle(pos, ff, t, axis_for_pair(i), i);
    float theta2 = theta;
#endif
    c = cos(theta) * ATTN_FACTOR;
    s = sin(theta) * ATTN_FACTOR;
    c2 = cos(theta2) * ATTN_FACTOR;
    s2 = sin(theta2) * ATTN_FACTOR;
}

#if !defined(KERNEL_ROPE_ROW) && !defined(KERNEL_ROPE_QKV)
// Q16 (#2426): y holds the rows as f16 words of the values times Q16_SCALE (word e of its bytes at element e; see rope_row).
#ifndef Q16
#define Q16 0
#endif
#if Q16
#define ROPE_ST(i, v) *(uint16_t*)byteAt((uint8_t*)p.y, ((uint64_t(t) * H + h) * D + (i)) * 2) = f2h((v) * float(Q16_SCALE))
#else
#define ROPE_ST(i, v) yr[i] = (v)
#endif
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uniform Params p)
{
    const uint PAIRS = D / 2;
    uint idx = dtid.x;
    if (idx >= p.T * H * PAIRS) return;
    uint i = idx % PAIRS;
    uint h = (idx / PAIRS) % H;
    uint t = idx / (PAIRS * H);
    float* xr = p.x + uint64_t(t) * S0 + uint64_t(h) * S1;
    float* yr = p.y + (uint64_t(t) * H + h) * D;

    uint i0, i1;
#if NEOX
    if (i < ROT / 2) { i0 = i; i1 = i + ROT / 2; }
    else { uint j = ROT + 2 * (i - ROT / 2); i0 = j; i1 = j + 1; }
#else
    i0 = 2 * i; i1 = 2 * i + 1;
#endif
    float x0 = xr[i0], x1 = xr[i1];
    uint pairIndex = NEOX ? i : i; // frequency index for rotated pairs
    if (pairIndex < ROT / 2)
    {
        float c, s, c2, s2;
        pair_angles(p.pos, p.ff, t, pairIndex, i0, i1, c, s, c2, s2);
        ROPE_ST(i0, x0 * c - x1 * s);
        ROPE_ST(i1, x0 * s2 + x1 * c2);
    }
    else
    {
        ROPE_ST(i0, x0);
        ROPE_ST(i1, x1);
    }
}
#endif

#ifdef KERNEL_ROPE_ROW
// ---------------------------------------------------------------------------------------------
// Row variant: one workgroup per (t, h). NORM: RmsNorm (weight w[D], EPS) of the row before rotating.
// CACHE_OUT: store into a [ctx, H, D] cache at row rt[RT_N_PAST] + t (CACHE_F16: f16 cache) instead of y.
// Q16 (#2426, without CACHE_OUT): y holds the rows as f16 words of the values times Q16_SCALE (the attention's scale) instead of f32.
#ifndef Q16
#define Q16 0
#endif
struct RowParams
{
    float* x;
    int* pos;
    float* w;
    uint8_t* y;
    uint* rt;
    float* ff;
#if MULTI_SEQ
    int* seq;   // [T, 4] (slot, position, ...): CACHE_OUT row of t is seq_row(slot, position)
#endif
#if PAGED
    int* pages; // [slots, PAGE_MB] block table
#endif
    uint T;
};

groupshared float red[64];

void store(RowParams p, uint t, uint h, uint i, float v)
{
#if CACHE_OUT
#if MULTI_SEQ
    uint64_t di = (seq_row(SEQ_PAGES(p), uint(p.seq[t * 4]), uint(p.seq[t * 4 + 1])) * H + h) * D + i;
#else
    uint64_t di = (uint64_t(p.rt[RT_N_PAST] + t) * H + h) * D + i;
#endif
#if CACHE_F16
    *(uint16_t*)byteAt((uint8_t*)p.y, di * 2) = f2h(v);
#else
    *(float*)byteAt((uint8_t*)p.y, di * 4) = v;
#endif
#elif Q16
    // #2426: the row as f16 words of v · Q16_SCALE (word e of y's bytes at element e), which fm's register form reads as its queries.
    *(uint16_t*)byteAt((uint8_t*)p.y, ((uint64_t(t) * H + h) * D + i) * 2) = f2h(v * float(Q16_SCALE));
#else
    ((float*)p.y)[(uint64_t(t) * H + h) * D + i] = v;
#endif
}

// RR_WORDS (#2290): the f16 stores (CACHE_F16 cache rows, Q16 rows) as whole 32-bit words, two values per lane, when every word holds
// values of one lane: D a multiple of 4 and ROT of 4 (NEOX: the partners of word (2q, 2q + 1) are word (2q + ROT/2, 2q + 1 + ROT/2)).
// On WGSL a narrow store is an atomicAnd + atomicOr on its word, which keeps the whole kernel's loads atomic (no L1;
// WgslSlotSpecialization.PlainAccess); a word store leaves it plain.
#if CACHE_OUT
#define RR_F16 CACHE_F16
#else
#define RR_F16 Q16
#endif
#define RR_WORDS (RR_F16 && D % 4 == 0 && ROT % 4 == 0)

#if RR_WORDS
// The f16 word of elements i (low half) and i + 1 (high half, i even) of the (t, h) row.
void store_word(RowParams p, uint t, uint h, uint i, float lo, float hi)
{
#if CACHE_OUT
#if MULTI_SEQ
    uint64_t di = (seq_row(SEQ_PAGES(p), uint(p.seq[t * 4]), uint(p.seq[t * 4 + 1])) * H + h) * D + i;
#else
    uint64_t di = (uint64_t(p.rt[RT_N_PAST] + t) * H + h) * D + i;
#endif
#else
    uint64_t di = (uint64_t(t) * H + h) * D + i;
    lo *= float(Q16_SCALE);
    hi *= float(Q16_SCALE);
#endif
    *(uint*)byteAt((uint8_t*)p.y, di * 2) = uint(f2h(lo)) | (uint(f2h(hi)) << 16);
}
#endif

// Pair i of the (t, h) row: its elements i0, i1 and their rotated values v0, v1.
void rope_pair(RowParams p, float* xr, float scale, uint t, uint i, out uint i0, out uint i1, out float v0, out float v1)
{
#if NEOX
    if (i < ROT / 2) { i0 = i; i1 = i + ROT / 2; }
    else { uint j = ROT + 2 * (i - ROT / 2); i0 = j; i1 = j + 1; }
#else
    i0 = 2 * i; i1 = 2 * i + 1;
#endif
    float x0 = xr[i0] * scale, x1 = xr[i1] * scale;
#if NORM
    x0 *= p.w[i0]; x1 *= p.w[i1];
#endif
    if (i < ROT / 2)
    {
        float c, s, c2, s2;
        pair_angles(p.pos, p.ff, t, i, i0, i1, c, s, c2, s2);
        v0 = x0 * c - x1 * s;
        v1 = x0 * s2 + x1 * c2;
    }
    else
    {
        v0 = x0;
        v1 = x1;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void rope_row(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform RowParams p)
{
    const uint PAIRS = D / 2;
    uint row = gid.x;
    if (row >= p.T * H) return;
    uint t = row / H, h = row % H, lt = ltid.x;
    float* xr = p.x + uint64_t(t) * S0 + uint64_t(h) * S1;

    float scale = 1.0;
#if NORM
    float ss = 0;
    for (uint i = lt; i < D; i += 64) { float v = xr[i]; ss += v * v; }
    red[lt] = ss;
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (uint s = 32; s > 0; s >>= 1) { if (lt < s) red[lt] += red[lt + s]; GroupMemoryBarrierWithGroupSync(); }
    scale = rsqrt(red[0] / float(D) + EPS);
#endif

#if RR_WORDS
    // Pairs 2q and 2q + 1 per lane: elements 4q .. 4q + 3 (NEOX rotated: 2q, 2q + 1 and their partners at + ROT/2) as two words.
    for (uint q = lt; q < PAIRS / 2; q += 64)
    {
        uint a0, a1, b0, b1;
        float va0, va1, vb0, vb1;
        rope_pair(p, xr, scale, t, 2 * q, a0, a1, va0, va1);
        rope_pair(p, xr, scale, t, 2 * q + 1, b0, b1, vb0, vb1);
        if (NEOX && 2 * q < ROT / 2)
        {
            store_word(p, t, h, a0, va0, vb0);
            store_word(p, t, h, a1, va1, vb1);
        }
        else
        {
            store_word(p, t, h, a0, va0, va1);
            store_word(p, t, h, b0, vb0, vb1);
        }
    }
#else
    for (uint i = lt; i < PAIRS; i += 64)
    {
        uint i0, i1;
        float v0, v1;
        rope_pair(p, xr, scale, t, i, i0, i1, v0, v1);
        store(p, t, h, i0, v0);
        store(p, t, h, i1, v1);
    }
#endif
}
#endif

#ifdef KERNEL_ROPE_QKV
// ---------------------------------------------------------------------------------------------
// The q, k and v rows of one attention layer in one launch (one workgroup per QKV_RPW (t, head of q, k or v) rows): workgroups h < HQ rotate
// query head h of xq (strides QS0, QS1; NORM_Q: RmsNorm with wq, EPS_Q, first) into yq [T, HQ, D]; HQ <= h < HQ + HK rotate key
// head h - HQ of xk (KS0, KS1; NORM_K with wk, EPS_K) into the key cache kc; the last HK copy value head h - HQ - HK of xv (VS0, VS1)
// into the value cache vc (NORM_V, #2349: first divided by its RMS with EPS_V, a weight-less RmsNorm such as Gemma 4's v_norm).
// Both caches are [ctx, HK, D] rows of the same positions (rope_row's CACHE_OUT row; CACHE_F16: f16; CACHE_F8:
// f8e4m3_b32 blocks as cache_write_q writes them, warp form only).
// The rope macros (D, ROT, NEOX, ...) are those of rope_row, shared by q and k.
struct QkvParams
{
    float* xq;
    float* xk;
    float* xv;
    int* pos;
    float* wq;
    float* wk;
    float* yq;
    uint8_t* kc;
    uint8_t* vc;
    uint* rt;
    float* ff;
#if MULTI_SEQ
    int* seq;
#endif
#if PAGED
    int* pages;
#endif
    uint T;
#if CACHE_F8 == 2
    float kinv;  // f8e4m3 (#1975): 1 / the key cache's static per-tensor scale (the codes are of k * kinv)
    float vinv;  // 1 / the value cache's scale
    float qks;   // Q_F16: the key cache's scale, folded into the stored Q · scale (the attention reads keys / k_scale)
#endif
};

groupshared float qkvRed[64];

// Cache element index of (t, key head h, dimension i).
uint64_t qkv_cache_index(QkvParams p, uint t, uint h, uint i)
{
#if MULTI_SEQ
    return (seq_row(SEQ_PAGES(p), uint(p.seq[t * 4]), uint(p.seq[t * 4 + 1])) * HK + h) * D + i;
#else
    return (uint64_t(p.rt[RT_N_PAST] + t) * HK + h) * D + i;
#endif
}

void qkv_cache_store(uint8_t* cache, uint64_t di, float v)
{
#if CACHE_F16
    *(uint16_t*)byteAt(cache, di * 2) = f2h(v);
#else
    *(float*)byteAt(cache, di * 4) = v;
#endif
}

// Q16_MIN / K16_MIN / V16_MIN (#1373; CUDA): at steps of that many rows or more, the q / k / v rows are bf16 planes (their FP8 GEMM
// stores them so, GemmOutputBf16MinRows): element e of the row tensor is the 16-bit word e of its bytes, at the same element strides.
// 0: always f32.
#ifndef Q16_MIN
#define Q16_MIN 0
#endif
#ifndef K16_MIN
#define K16_MIN 0
#endif
#ifndef V16_MIN
#define V16_MIN 0
#endif
#ifndef NORM_V
#define NORM_V 0
#endif
#ifndef EPS_V
#define EPS_V 0.0
#endif

// Element i of the row at element offset row of tensor xb: f32 (xr = xb + row), or the bf16 word row + i of xb's plane (b16).
float qkv_x(float* xr, uint64_t row, float* xb, uint i, bool b16)
{
    return b16 ? bf2f(((uint16_t*)xb)[row + i]) : xr[i];
}

// True when rows of this launch with bf16 planes from min16 rows on (Q16_MIN / K16_MIN / V16_MIN) are bf16.
bool qkv_b16(QkvParams p, uint min16)
{
    return min16 > 0 && p.T >= min16;
}

// The reciprocal RMS of row xr (all 64 threads take part).
float qkv_rms_scale(float* xr, uint64_t row, float* xb, bool b16, uint lt, float eps)
{
    float ss = 0;
    for (uint i = lt; i < D; i += 64) { float v = qkv_x(xr, row, xb, i, b16); ss += v * v; }
    qkvRed[lt] = ss;
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (uint s = 32; s > 0; s >>= 1) { if (lt < s) qkvRed[lt] += qkvRed[lt + s]; GroupMemoryBarrierWithGroupSync(); }
    float scale = rsqrt(qkvRed[0] / float(D) + eps);
    // The workgroup's next row reuses qkvRed (QKV_RPW > 1).
    GroupMemoryBarrierWithGroupSync();
    return scale;
}

// Query head hh (Q) or key head hh of row t: the norm (with weight w), the rotation, the store to yq or to the key cache. The row and
// weight pointers are arguments (not selected inside: the SPIR-V target does not take a select of two buffer pointers).
void qkv_rope_head(QkvParams p, float* xb, uint64_t row, float* w, bool norm, float eps, bool Q, uint t, uint hh, uint lt)
{
    const uint PAIRS = D / 2;
    float* xr = xb + row;
    bool b16 = qkv_b16(p, Q ? Q16_MIN : K16_MIN);
    float scale = 1.0;
    if (norm)
    {
        scale = qkv_rms_scale(xr, row, xb, b16, lt, eps);
    }

    for (uint i = lt; i < PAIRS; i += 64)
    {
        uint i0, i1;
#if NEOX
        if (i < ROT / 2) { i0 = i; i1 = i + ROT / 2; }
        else { uint j = ROT + 2 * (i - ROT / 2); i0 = j; i1 = j + 1; }
#else
        i0 = 2 * i; i1 = 2 * i + 1;
#endif
        float x0 = qkv_x(xr, row, xb, i0, b16) * scale, x1 = qkv_x(xr, row, xb, i1, b16) * scale;
        if (norm)
        {
            x0 *= w[i0];
            x1 *= w[i1];
        }

        float y0 = x0, y1 = x1;
        if (i < ROT / 2)
        {
            float c, s, c2, s2;
            pair_angles(p.pos, p.ff, t, i, i0, i1, c, s, c2, s2);
            y0 = x0 * c - x1 * s;
            y1 = x0 * s2 + x1 * c2;
        }

        if (Q)
        {
            p.yq[(uint64_t(t) * HQ + hh) * D + i0] = y0;
            p.yq[(uint64_t(t) * HQ + hh) * D + i1] = y1;
        }
        else
        {
            qkv_cache_store(p.kc, qkv_cache_index(p, t, hh, i0), y0);
            qkv_cache_store(p.kc, qkv_cache_index(p, t, hh, i1), y1);
        }
    }
}

#ifndef QKV_WARP
#define QKV_WARP 0
#endif
// Q_F16 (#1571; warp form): yq holds the query rows as f16 words, element e of [T, HQ, D] as the 16-bit word e of yq's bytes, each the
// f16 round to nearest of y * asfloat(Q_SCALE_BITS) (the attention's softmax scale): the value attn_prefill_native.cu's FN_Q16 reads in
// place of its own fn_pack(q * FN_SCALE), the same f32 product and the same rounding, so the attention computes the same bits.
#ifndef Q_F16
#define Q_F16 0
#endif
#ifndef Q_SCALE_BITS
#define Q_SCALE_BITS 0x3F800000u
#endif
#ifndef CACHE_F8
#define CACHE_F8 0
#endif
#if QKV_WARP
// QKV_WARP (CUDA, 32-lane warps): one warp per (t, head) row, four rows per 128-thread workgroup at a time, no shared memory and no
// barrier. The q / k norm's reduction is the 64-thread form's tree, bit for bit: lane l holds the partials of threads l and l + 32
// (their sum is the tree's first level), and the xor butterfly computes every later level of lane 0's chain from the same operands.
// The rotation runs the same arithmetic per pair, two pairs per lane where the 64-thread form ran one.
float qkv_rms_scale_warp(float* xr, uint64_t row, float* xb, bool b16, uint lane, float eps)
{
    float a = 0, b = 0;
    for (uint i = lane; i < D; i += 64) { float v = qkv_x(xr, row, xb, i, b16); a += v * v; }
    for (uint i = lane + 32; i < D; i += 64) { float v = qkv_x(xr, row, xb, i, b16); b += v * v; }
    float s = a + b;
    [ForceUnroll]
    for (uint m = 16; m > 0; m >>= 1) { s += WaveReadLaneAt(s, lane ^ m); }
    return rsqrt(WaveReadLaneAt(s, 0) / float(D) + eps);
}

void qkv_rope_head_warp(QkvParams p, float* xb, uint64_t row, float* w, bool norm, float eps, bool Q, uint t, uint hh, uint lane)
{
    const uint PAIRS = D / 2;
    float* xr = xb + row;
    bool b16 = qkv_b16(p, Q ? Q16_MIN : K16_MIN);
    float scale = 1.0;
    if (norm)
    {
        scale = qkv_rms_scale_warp(xr, row, xb, b16, lane, eps);
    }

    for (uint i = lane; i < PAIRS; i += 32)
    {
        uint i0, i1;
#if NEOX
        if (i < ROT / 2) { i0 = i; i1 = i + ROT / 2; }
        else { uint j = ROT + 2 * (i - ROT / 2); i0 = j; i1 = j + 1; }
#else
        i0 = 2 * i; i1 = 2 * i + 1;
#endif
        float x0 = qkv_x(xr, row, xb, i0, b16) * scale, x1 = qkv_x(xr, row, xb, i1, b16) * scale;
        if (norm)
        {
            x0 *= w[i0];
            x1 *= w[i1];
        }

        float y0 = x0, y1 = x1;
        if (i < ROT / 2)
        {
            float c, s, c2, s2;
            pair_angles(p.pos, p.ff, t, i, i0, i1, c, s, c2, s2);
            y0 = x0 * c - x1 * s;
            y1 = x0 * s2 + x1 * c2;
        }

        if (Q)
        {
#if Q_F16
#if CACHE_F8 == 2
            const float qs = asfloat(uint(Q_SCALE_BITS)) * p.qks;   // f8e4m3 keys hold k / k_scale (#1975)
#else
            const float qs = asfloat(uint(Q_SCALE_BITS));
#endif
            uint16_t* yh = (uint16_t*)p.yq + (uint64_t(t) * HQ + hh) * D;
#if NEOX
            yh[i0] = f2h(y0 * qs);
            yh[i1] = f2h(y1 * qs);
#else
            // i0 = 2 i, i1 = 2 i + 1: one 32-bit store of the pair (rows of even D start 4-byte aligned).
            ((uint*)yh)[i] = uint(f2h(y0 * qs)) | (uint(f2h(y1 * qs)) << 16);
#endif
#else
            p.yq[(uint64_t(t) * HQ + hh) * D + i0] = y0;
            p.yq[(uint64_t(t) * HQ + hh) * D + i1] = y1;
#endif
        }
        else
        {
            qkv_cache_store(p.kc, qkv_cache_index(p, t, hh, i0), y0);
            qkv_cache_store(p.kc, qkv_cache_index(p, t, hh, i1), y1);
        }
    }
}

#if CACHE_F8
#if CACHE_F8 == 2
#define QKV_KINV(p) ((p).kinv)
#define QKV_VINV(p) ((p).vinv)
#else
#define QKV_KINV(p) 1.0
#define QKV_VINV(p) 1.0
#endif
// CACHE_F8 (#1076): f8e4m3_b32 caches (D a multiple of 32). Lane l of a row's warp computes element 32 k + l of the rotated key row or
// of the value row, so each 32-value block of the cache is one warp step: its scale amax / 448 from a warp max, then the E4M3 codes
// rounded to nearest even as cache_write_q writes them (the same arithmetic per value: the separate rope_row / cache_write_q launches
// store the same bytes).
//
// CACHE_F8 == 2 (#1956): f8e4m3 caches (one E4M3 code per value, no stored scale): the codes of the values times inv, 1 / the cache's
// static per-tensor scale (#1975; p.kinv / p.vinv, 1 for unit scales), as cache_write_q stores them.
void qkv_store_f8(uint8_t* cache, uint64_t blockStart, float y, uint lane, float inv)
{
#if CACHE_F8 == 2
    uint code = e4m3_code(y * inv);
    uint word = code | (WaveReadLaneAt(code, (lane + 1) & 31) << 8) | (WaveReadLaneAt(code, (lane + 2) & 31) << 16)
              | (WaveReadLaneAt(code, (lane + 3) & 31) << 24);
    if ((lane & 3) == 0)
    {
        *(uint*)byteAt(cache, blockStart + lane) = word;
    }
#else
    float amax = WaveActiveMax(abs(y));
    float d = amax / 448.0;
    float id = d > 0 ? 1.0 / d : 0.0;
    uint code = e4m3_code(y * id);
    uint word = code | (WaveReadLaneAt(code, (lane + 1) & 31) << 8) | (WaveReadLaneAt(code, (lane + 2) & 31) << 16)
              | (WaveReadLaneAt(code, (lane + 3) & 31) << 24);
    uint8_t* blk = byteAt(cache, blockStart / 32 * 36);
    if (lane == 0)
    {
        *(float*)blk = d;
    }
    if ((lane & 3) == 0)
    {
        *(uint*)(blk + 4 + lane) = word;
    }
#endif
}

// Key head hh of row t into the f8e4m3_b32 key cache: element e = 32 k + lane per step (its pair partner read alongside).
void qkv_rope_key_warp_f8(QkvParams p, float* xb, uint64_t row, float* w, bool norm, float eps, uint t, uint hh, uint lane)
{
    float* xr = xb + row;
    bool b16 = qkv_b16(p, K16_MIN);
    float scale = 1.0;
    if (norm)
    {
        scale = qkv_rms_scale_warp(xr, row, xb, b16, lane, eps);
    }

    for (uint e = lane; e < D; e += 32)
    {
        uint i, i0, i1;
        bool first;
#if NEOX
        if (e < ROT)
        {
            first = e < ROT / 2;
            i = first ? e : e - ROT / 2;
            i0 = i;
            i1 = i + ROT / 2;
        }
        else
        {
            i = ROT / 2 + (e - ROT) / 2;
            i0 = ROT + 2 * (i - ROT / 2);
            i1 = i0 + 1;
            first = e == i0;
        }
#else
        i = e / 2;
        i0 = 2 * i;
        i1 = i0 + 1;
        first = e == i0;
#endif
        float x0 = qkv_x(xr, row, xb, i0, b16) * scale, x1 = qkv_x(xr, row, xb, i1, b16) * scale;
        if (norm)
        {
            x0 *= w[i0];
            x1 *= w[i1];
        }

        float y = first ? x0 : x1;
        if (i < ROT / 2)
        {
            float c, s, c2, s2;
            pair_angles(p.pos, p.ff, t, i, i0, i1, c, s, c2, s2);
            y = first ? x0 * c - x1 * s : x0 * s2 + x1 * c2;
        }

        qkv_store_f8(p.kc, qkv_cache_index(p, t, hh, e - lane), y, lane, QKV_KINV(p));
    }
}
#endif

void rope_qkv_row_warp(QkvParams p, uint row, uint lane)
{
    const uint HEADS = HQ + 2 * HK;
    uint t = row / HEADS, h = row % HEADS;
    if (h < HQ)
    {
        qkv_rope_head_warp(p, p.xq, uint64_t(t) * QS0 + uint64_t(h) * QS1, p.wq, NORM_Q != 0, EPS_Q, true, t, h, lane);
    }
    else if (h < HQ + HK)
    {
#if CACHE_F8
        qkv_rope_key_warp_f8(p, p.xk, uint64_t(t) * KS0 + uint64_t(h - HQ) * KS1, p.wk, NORM_K != 0, EPS_K, t, h - HQ, lane);
#else
        qkv_rope_head_warp(p, p.xk, uint64_t(t) * KS0 + uint64_t(h - HQ) * KS1, p.wk, NORM_K != 0, EPS_K, false, t, h - HQ, lane);
#endif
    }
    else
    {
        uint hv = h - HQ - HK;
        uint64_t vrow = uint64_t(t) * VS0 + uint64_t(hv) * VS1;
        float* vr = p.xv + vrow;
        bool b16 = qkv_b16(p, V16_MIN);
#if NORM_V
        float vs = qkv_rms_scale_warp(vr, vrow, p.xv, b16, lane, EPS_V);
#else
        const float vs = 1.0;
#endif
        for (uint i = lane; i < D; i += 32)
        {
#if CACHE_F8
            qkv_store_f8(p.vc, qkv_cache_index(p, t, hv, i - lane), qkv_x(vr, vrow, p.xv, i, b16) * vs, lane, QKV_VINV(p));
#else
            qkv_cache_store(p.vc, qkv_cache_index(p, t, hv, i), qkv_x(vr, vrow, p.xv, i, b16) * vs);
#endif
        }
    }
}
#elif CACHE_F8 || Q_F16
#error "rope_qkv: CACHE_F8 and Q_F16 need the warp form (QKV_WARP)"
#endif

// QKV_RPW (rows per workgroup, default 1): each workgroup runs that many consecutive (t, head) rows one after another; a launch of
// short rows (64 values, no norm) is otherwise bound by how fast workgroups start.
#ifndef QKV_RPW
#define QKV_RPW 1
#endif

void rope_qkv_row(QkvParams p, uint row, uint lt)
{
    const uint HEADS = HQ + 2 * HK;
    uint t = row / HEADS, h = row % HEADS;
    if (h < HQ)
    {
        qkv_rope_head(p, p.xq, uint64_t(t) * QS0 + uint64_t(h) * QS1, p.wq, NORM_Q != 0, EPS_Q, true, t, h, lt);
    }
    else if (h < HQ + HK)
    {
        qkv_rope_head(p, p.xk, uint64_t(t) * KS0 + uint64_t(h - HQ) * KS1, p.wk, NORM_K != 0, EPS_K, false, t, h - HQ, lt);
    }
    else
    {
        uint hv = h - HQ - HK;
        uint64_t vrow = uint64_t(t) * VS0 + uint64_t(hv) * VS1;
        float* vr = p.xv + vrow;
        bool b16 = qkv_b16(p, V16_MIN);
#if NORM_V
        float vs = qkv_rms_scale(vr, vrow, p.xv, b16, lt, EPS_V);
#else
        const float vs = 1.0;
#endif
        for (uint i = lt; i < D; i += 64)
        {
            qkv_cache_store(p.vc, qkv_cache_index(p, t, hv, i), qkv_x(vr, vrow, p.xv, i, b16) * vs);
        }
    }
}

#if QKV_WARP
// QKV_RPW rows per warp (consecutive), four warps per workgroup.
[shader("compute")]
[numthreads(128, 1, 1)]
void rope_qkv(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform QkvParams p)
{
    const uint rows = p.T * (HQ + 2 * HK);
    uint lane = ltid.x % 32;
    uint first = (gid.x * 4 + ltid.x / 32) * QKV_RPW;
    for (uint r = 0; r < QKV_RPW; r++)
    {
        uint row = first + r;
        if (row >= rows) return;
        rope_qkv_row_warp(p, row, lane);
    }
}
#else
[shader("compute")]
[numthreads(64, 1, 1)]
void rope_qkv(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform QkvParams p)
{
    const uint rows = p.T * (HQ + 2 * HK);
    for (uint r = 0; r < QKV_RPW; r++)
    {
        uint row = gid.x * QKV_RPW + r;
        if (row >= rows) return;
        rope_qkv_row(p, row, ltid.x);
    }
}
#endif
#endif
