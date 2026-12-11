// Chunked (WY / UT-transform) form of the gated delta rule for prefill, on cooperative matrices (16x16x16 f16 x f16 + f32).
// Same recurrence as delta_rule (recurrent.slang); per head, with state S [DV, DK] and q, k L2-normalized:
//   S_t = exp(g_t) S_{t-1} + beta_t (v_t - exp(g_t) S_{t-1} k_t) k_t^T,   o_t = SCALE * S_t q_t.
// Tokens are cut into chunks of 64 rows that never straddle a sequence run. Within a chunk, with G_t = sum_{s <= t} g_s
// (inclusive, chunk-local) and S0 the state at the chunk start:
//   L  = strictly lower (beta_t exp(G_t - G_s) k_t . k_s),   X = (I + L)^-1,   Tb = X diag(beta)
//   P  = lower incl. diagonal (SCALE exp(G_t - G_s) q_t . k_s)
//   R  = V - diag(exp(G)) K S0^T,   U = Tb R
//   O  = SCALE diag(exp(G)) Q S0^T + P U
//   S^T <- exp(G_last) S0^T + K^T diag(exp(G_last - G)) U
// All exponents are <= 0. Three launches:
//   delta_chunk_qk     normalized q, k rows as f16 planes (zeros for the 64 rows past T, which chunk tiles may read)
//   delta_chunk_prep   per (value head, chunk), all chunks in parallel: G, Tb and P as f16 planes (the triangular inverse in
//                      f32 by forward substitution, one column per thread in registers, no workgroup barriers); PREP_HPW value
//                      heads of one key head share a workgroup and its K K^T / Q K^T (#1108)
//   delta_chunk_state  per (value head, BV state columns, run), sequential over the run's chunks: the products with the state,
//                      which stays in f32 accumulators for the whole run.
// PARTS = 2: every matrix operand is split into f16 hi + lo (about 22 mantissa bits; hi*hi + hi*lo + lo*hi), close to f32.
//            lo is stored scaled by LO_SCALE: unscaled it would mostly be an f16 subnormal (|x| < 0.1 already gives
//            |lo| < 2^-14), which devices may flush to zero; the cross products accumulate separately and are scaled back.
// PARTS = 1: one f16 product (reduced precision).
// Scratch (indexed by global token row, so chunks of different runs never collide; SROWS = row bound + 64):
//   qk  half [PARTS][2 (q, k)][SROWS][HK][DK]
//   tp  half [PARTS][2 (Tb, P)][SROWS][HV][64]
//   gc  float [SROWS][HV]                  (chunk-local cumulative log decay G)
// Macros: HK HV DK DV QS0 QS1 KS0 KS1 VS0 VS1 SCALE NORM_Q EPS_Q NORM_K EPS_K MULTI_SEQ PARTS BV SROWS CHUNK_MIN G_TS G_HS B_TS B_HS
// STATE_THREADS (128 or 256: subgroups of delta_chunk_state), STATE_FMT (state16.slang: a 16-bit state is widened through the
// f32 staging tile at the run start and rounded to the state format after every chunk, the chunked analogue of the
// token-by-token kernel's rounding after every row; within a chunk the products use the f32 accumulators).
// SNAPSHOT (multi-sequence snapshot form, see RecurrentSnapshots): one more binding after the runs table, snapshots [U, 4] i32
// (k1, row1, k2, row2). A run with k1 > 0 starts with a chunk of k1 mod 64 rows (when not 0), so that a chunk ends after its row k1;
// with k2 > 0 the chunk across row k2 is cut there and the chunks go on from k2 (chunk_bounds); delta_chunk_state stores the state
// at both into state rows row1 / row2 as well.
// SSD (Mamba-2 selective scan with a scalar decay per head, SelectiveScan): the same chunk algebra without the delta correction,
// S_t = exp(dt_t A) S_{t-1} + dt_t x_t B_t^T, y_t = S_t C_t + D x_t, i.e. q = C, k = B (HK = groups, GROUPED_HEADS), v = x, SCALE = 1,
// beta_t = dt_t = max(softplus(raw_t + dt_bias), DT_MIN) and g_t = dt_t A. There is no L and no solve: Tb = diag(dt), R = V, so
// U = diag(dt) V and the products K S^T (step 2) and Tb R (step 4) are dropped. P = exp(G_t - G_s) (C B^T)_ts: C B^T is the same
// for all heads of a group, so the SSD delta_chunk_prep computes it once per workgroup of SSD_HPW heads (#162). The ChunkParams pointers g and beta carry the raw
// dt (row stride G_TS) and the dt bias [HV]; ssmA [HV] and ssmD [HV] follow gc. delta_chunk_prep writes dt next to G in gc
// (gc [2][SROWS][HV]), and delta_chunk_state adds the D skip to the outputs. U is stored scaled by a power of two per chunk,
// 2^-e with 2^e <= max dt < 2^(e+1): dt can be ~1e-5 (dt bias -12 in granite-4.0-h-tiny), which would put U below the f16 normal
// range, where the two-part split keeps only one f16 of precision; P U and K^T U' are scaled back in f32 (exact).
// Tb and P are lower triangular: delta_chunk_state skips their tiles above the diagonal (the SSD prep does not write them).
// NO_DELTA (LinearAttention's linear / gated rules, S_t = exp(g_t) S_{t-1} + v_t k_t^T): the chunk algebra with Tb = I and R = V, so
// U = V; delta_chunk_prep writes only G and P (no K K^T, no solve, no Tb plane) and delta_chunk_state drops K S^T (step 2) and
// Tb R (step 4). beta is not read.
// KV_REP (LinearAttention with q_heads = KV_REP kv_heads): HK = HV = the query heads, each a virtual head that reads k, v, g and beta
// of head h / KV_REP (q and the outputs of head h). The state of a key/value head is then carried KV_REP times (identically).
// KV_SHARED (with KV_REP): what depends only on the key/value head is computed once, by its first virtual head h0 = h - h % KV_REP:
// delta_chunk_qk writes the k planes of h0 only, delta_chunk_prep runs per key/value head (grid x = HV / KV_REP: G, K K^T, the solve
// and Tb once, Q_g K^T and P for each of its KV_REP query heads g), and delta_chunk_state (still per virtual head) reads k, G and Tb
// of h0 and P of its own head.
// Requires 32-wide subgroups, DK % 16 == 0, DV % BV == 0, BV % 16 == 0.
#include "common.slang"
#include "state16.slang"
#include "softplus.slang"
using namespace linalg;

#define CH 64
#define NT 128
#ifndef PARTS
#define PARTS 1
#endif
#ifndef NORM_Q
#define NORM_Q 0
#endif
#ifndef NORM_K
#define NORM_K 0
#endif
#ifndef CHUNK_MIN
#define CHUNK_MIN 0
#endif
#ifndef SNAPSHOT
#define SNAPSHOT 0
#endif
#ifndef SSD
#define SSD 0
#endif
#ifndef NO_DELTA
#define NO_DELTA 0
#endif
#ifndef KV_REP
#define KV_REP 1
#endif
#ifndef KV_SHARED
#define KV_SHARED 0
#endif
#ifndef SEGS
#define SEGS 1
#endif
// The virtual head whose k planes, G and Tb serve head h.
#if KV_SHARED
#define KV_HEAD0(h) ((h) - (h) % KV_REP)
#else
#define KV_HEAD0(h) (h)
#endif
// No K S^T product and no U = Tb R in delta_chunk_state.
#define U_IS_V (SSD || NO_DELTA)
// Row and head strides of g and beta (dense [T, HV] by default). LinearAttention (ONNX) passes beta [T, 1] (B_HS = 0) and,
// without a decay, a single zero for g (G_TS = G_HS = 0).
#ifndef G_TS
#define G_TS HV
#endif
#ifndef G_HS
#define G_HS 1
#endif
#ifndef B_TS
#define B_TS HV
#endif
#ifndef B_HS
#define B_HS 1
#endif

#if SL_TARGET_CUDA
#include "cuda_mma.slang"
typealias MA = CuA16;
typealias MB = CuB16;
typealias MC = CuAccF;
typealias MCH = CuAccH;
#else
typealias MA = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias MB = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias MC = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;
typealias MCH = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;
#endif

// Element offsets of the scratch planes.
uint64_t qk_off(uint part, uint which, uint row, uint hk) { return ((uint64_t(part * 2 + which) * SROWS + row) * HK + hk) * DK; }
uint64_t tp_off(uint part, uint which, uint row, uint h) { return ((uint64_t(part * 2 + which) * SROWS + row) * HV + h) * CH; }

#include "chunk_planes.slang"

// The f16 parts of x (chunk_planes.slang).
void split2(float x, out half hi, out half lo)
{
    split_planes(x, PARTS, hi, lo);
}

struct ChunkParams
{
    float* q;
    float* k;
    float* v;
    float* g;
    float* beta;
    STATE_T* state;
    float* o;
    half* qk;
    half* tp;
    float* gc;
    float* seg;   // SEGS: segment end states and decays (delta_chunk_segfix); unused otherwise
#if SSD
    float* ssmA;
    float* ssmD;
#endif
#if MULTI_SEQ
    int* runs;   // [U, 4] (slot, first row, row count, first position); grid z = run; state [S, HV, DV, DK]
#endif
#if SNAPSHOT
    int* snaps;
#endif
    uint T;
};

// The snapshot rows (k1, k2) of run z (SNAPSHOT; 0 for none, k1 < k2): chunks end after both.
uint2 chunk_snaps(ChunkParams p, uint z)
{
#if SNAPSHOT
    return uint2(uint(max(p.snaps[z * 4], 0)), uint(max(p.snaps[z * 4 + 2], 0)));
#else
    return uint2(0u, 0u);
#endif
}

// Rows the chunks of a run are shifted by: the first chunk has 64 - shift rows, so that a chunk ends after the run's row k1 when it
// keeps a snapshot there; 0 otherwise.
uint chunk_shift(uint2 ks)
{
    return ks.x > 0 ? (CH - ks.x % CH) % CH : 0u;
}

// End of the chunk of a run (n rows) that starts at its row c0: 64 rows on (the first chunk 64 - shift), cut at the snapshot row k2
// when it lies inside; the chunks after k2 start there.
uint chunk_end(uint2 ks, uint c0, uint n)
{
    uint e = min(n, c0 == 0 ? CH - chunk_shift(ks) : c0 + CH);
    return ks.y > c0 ? min(e, ks.y) : e;
}

// Rows [start, end) of chunk c of a run (n rows; start >= n: no such chunk): before k2 chunk c covers [c * 64 - shift,
// (c + 1) * 64 - shift) (the first one from row 0), the one across k2 ends there, and chunk m2 + i (m2 = the chunks before k2)
// covers [k2 + 64 i, k2 + 64 (i + 1)). The same chunks chunk_end walks.
uint2 chunk_bounds(uint2 ks, uint c, uint n)
{
    uint shift = chunk_shift(ks);
    uint m2 = ks.y > 0 ? (ks.y + shift + CH - 1) / CH : 0xFFFFFFFFu;
    if (c >= m2)
    {
        uint s = ks.y + (c - m2) * CH;
        return uint2(s, min(n, s + CH));
    }
    return uint2(c == 0 ? 0u : c * CH - shift, min(min(n, (c + 1) * CH - shift), ks.y > 0 ? ks.y : n));
}

// (slot, first row, row count, fresh) of this workgroup's run.
int4 chunk_run(ChunkParams p, uint z)
{
#if MULTI_SEQ
    return int4(p.runs[z * 4], p.runs[z * 4 + 1], p.runs[z * 4 + 2], p.runs[z * 4 + 3] == 0 ? 1 : 0);
#else
    return int4(0, 0, int(p.T), 0);
#endif
}

#ifdef KERNEL_DELTA_CHUNK_QK
// ---------------------------------------------------------------------------------------------
// One subgroup per (row, key head): q and k rows L2-normalized when NORM_Q / NORM_K, written as f16 planes.
// Rows [T, T + 64) are written as zeros: chunk tiles read up to 63 rows past a run's end.
#define QK_E ((DK + 31) / 32)
[shader("compute")]
[numthreads(NT, 1, 1)]
void delta_chunk_qk(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform ChunkParams p)
{
    uint lane = ltid.x % 32;
    uint row = gid.x * (NT / 32) + ltid.x / 32;
    uint hk = gid.y;
    if (row >= p.T + CH || row >= SROWS) return;
    bool live = row < p.T;
    bool writeK = KV_HEAD0(hk) == hk;   // KV_SHARED: the other virtual heads read these k planes
    float qv[QK_E];
    float kv[QK_E];
    float qs = 0, ks = 0;
    [ForceUnroll]
    for (uint e = 0; e < QK_E; e++)
    {
        uint i = lane + e * 32;
        qv[e] = live && i < DK ? p.q[uint64_t(row) * QS0 + uint64_t(hk) * QS1 + i] : 0.0;
        kv[e] = live && i < DK && writeK ? p.k[uint64_t(row) * KS0 + uint64_t(hk / KV_REP) * KS1 + i] : 0.0;
        // Each 32-value slice summed over the subgroup, then the slices in order: the order of conv1d_tokens' QK_PLANES form
        // (recurrent.slang, one subgroup per slice), so the planes are bit-identical whichever kernel writes them (#1117).
        qs += WaveActiveSum(qv[e] * qv[e]);
        ks += WaveActiveSum(kv[e] * kv[e]);
    }
#if NORM_Q
    float qn = live ? rsqrt(qs + EPS_Q) : 0.0;
#else
    float qn = 1.0;
#endif
#if NORM_K
    float kn = live ? rsqrt(ks + EPS_K) : 0.0;
#else
    float kn = 1.0;
#endif
    [ForceUnroll]
    for (uint e = 0; e < QK_E; e++)
    {
        uint i = lane + e * 32;
        if (i >= DK) continue;
        half qh, ql, kh, kl;
        split2(qv[e] * qn, qh, ql);
        split2(kv[e] * kn, kh, kl);
        p.qk[qk_off(0, 0, row, hk) + i] = qh;
        if (writeK) p.qk[qk_off(0, 1, row, hk) + i] = kh;
#if PARTS > 1
        p.qk[qk_off(1, 0, row, hk) + i] = ql;
        if (writeK) p.qk[qk_off(1, 1, row, hk) + i] = kl;
#endif
    }
}
#endif

// acc += A * B over the parts: hi*hi into acc, the (scaled) cross products hi*lo + lo*hi into cor;
// MMA_DONE folds cor back into acc.
#if PARTS > 1
#define MMA_PARTS(acc, cor, aHi, aLo, bHi, bLo) { acc = coopMatMulAdd<float, false>(aHi, bHi, acc); cor = coopMatMulAdd<float, false>(aLo, bHi, coopMatMulAdd<float, false>(aHi, bLo, cor)); }
#define MMA_DONE(acc, cor) acc = acc + cor * MC(1.0 / LO_SCALE)
#else
#define MMA_PARTS(acc, cor, aHi, aLo, bHi, bLo) acc = coopMatMulAdd<float, false>(aHi, bHi, acc)
#define MMA_DONE(acc, cor)
#endif

// The chunk kernels use 8 subgroups. Global operand fragments of a product are loaded for its whole K loop before the
// products: the loads then overlap instead of each paying the memory latency in turn.
#define NTC 256
#define NSG (NTC / 32)

// Fragment arrays: hi part and (two parts) lo part.
#define DECL_FRAGS(T, name, n) T name##H[n]; T name##L[n];
// A device-memory fragment of the f16 planes. CUDA: read as 32-bit words (offsets and strides are even), one aligned load per word
// instead of two 16-bit loads and a merge (#164, benchmarks §204).
#ifndef WORD_FRAGS
#define WORD_FRAGS SL_TARGET_CUDA
#endif
#if WORD_FRAGS
#define FRAG(T, layout, ptr, off, stride) T.Load<layout>((uint*)(ptr), uint((off) / 2), uint((stride) / 2))
#else
#define FRAG(T, layout, ptr, off, stride) T.Load<layout>(ptr, uint(off), uint(stride))
#endif
#if PARTS > 1
#define LOAD_FRAG(T, name, i, layout, ptr, offHi, offLo, stride) { name##H[i] = FRAG(T, layout, ptr, offHi, stride); name##L[i] = FRAG(T, layout, ptr, offLo, stride); }
#else
#define LOAD_FRAG(T, name, i, layout, ptr, offHi, offLo, stride) { name##H[i] = FRAG(T, layout, ptr, offHi, stride); }
#endif

#if defined(KERNEL_DELTA_CHUNK_PREP) && !SSD
// ---------------------------------------------------------------------------------------------
// Workgroup (PREP_HPW value heads of one key head, chunk c of run z): G, Tb = (I + L)^-1 diag(beta) and P of the chunk for each of
// its value heads. K K^T and Q K^T depend only on the key head, so they are computed once for the workgroup's value heads (#1108):
// subgroup sg computes the 16x16 tiles (sg / 2, 2 (sg % 2) + {0, 1}) of both (tiles above the diagonal are skipped). The
// heads' triangular solves then run side by side (64 threads each), every thread writing its column of Tb from registers.
// PREP_HPW: value heads per workgroup (divides HV / HK, at most 4; 1 with KV_SHARED, which groups query heads instead).
#ifndef PREP_HPW
#define PREP_HPW 1
#endif
#if PREP_HPW > 1 && (KV_SHARED || NO_DELTA)
#error PREP_HPW needs the delta rule without KV_SHARED
#endif
// Value head r of key head hk (the inverse of KEY_HEAD).
#if GROUPED_HEADS
#define VALUE_HEAD(hk, r) ((hk) * (HV / HK) + (r))
#else
#define VALUE_HEAD(hk, r) ((hk) + (r) * HK)
#endif
#define PAS (CH + 4)
#define KB (DK / 16)
#define PREP_T (PREP_HPW * CH * PAS)
groupshared float pA[PREP_T];       // K K^T -> L per head (tile i: head i; tile 0 in place), later Q K^T in tile 0
#if !NO_DELTA
groupshared float pB[PREP_HPW * CH];
#endif
groupshared float pG[PREP_HPW * CH];

// P of nh_ heads, head hh_ = hexpr_ (an expression of hh_) with G at pG[hh_ * CH + t]: SCALE exp(G_t - G_s) (Q K^T)_ts (Q K^T in
// pA tile 0) for the live rows, four columns per thread (one 8-byte store per part; entry (row t, head hh_, columns s0..s0+3), so
// that consecutive threads write adjacent halves). The tiles above the diagonal are not written: delta_chunk_state skips them.
#define STORE_P(nh_, hexpr_)                                                                                          \
    for (uint e_ = tid; e_ < nv * (nh_) * (CH / 4); e_ += NTC)                                                        \
    {                                                                                                                 \
        uint s0_ = (e_ % (CH / 4)) * 4, hh_ = (e_ / (CH / 4)) % (nh_), t_ = e_ / (CH / 4 * (nh_));                    \
        if (s0_ / 16 > t_ / 16) continue;                                                                             \
        float gt_ = pG[hh_ * CH + t_];                                                                                \
        uint hiBits_[2], loBits_[2];                                                                                  \
        [ForceUnroll]                                                                                                 \
        for (uint i_ = 0; i_ < 4; i_++)                                                                               \
        {                                                                                                             \
            uint s_ = s0_ + i_;                                                                                       \
            float pv_ = s_ <= t_ ? SCALE * exp(gt_ - pG[hh_ * CH + s_]) * pA[t_ * PAS + s_] : 0.0;                    \
            half hi_, lo_;                                                                                            \
            split2(pv_, hi_, lo_);                                                                                    \
            uint sh_ = (i_ % 2) * 16;                                                                                 \
            hiBits_[i_ / 2] = (i_ % 2 == 0 ? 0u : hiBits_[i_ / 2]) | (uint(asuint16(hi_)) << sh_);                    \
            loBits_[i_ / 2] = (i_ % 2 == 0 ? 0u : loBits_[i_ / 2]) | (uint(asuint16(lo_)) << sh_);                    \
        }                                                                                                             \
        CH_ST8(p.tp + tp_off(0, 1, row0 + t_, hexpr_) + s0_, uint2(hiBits_[0], hiBits_[1]));                     \
        if (PARTS > 1) CH_ST8(p.tp + tp_off(1, 1, row0 + t_, hexpr_) + s0_, uint2(loBits_[0], loBits_[1]));       \
    }

[shader("compute")]
[numthreads(NTC, 1, 1)]
void delta_chunk_prep(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform ChunkParams p)
{
#if PREP_HPW > 1
    // Workgroup x: head block gid.x % (HV / HK / PREP_HPW) of key head gid.x / (HV / HK / PREP_HPW).
    uint hk = gid.x / (HV / HK / PREP_HPW), r0 = gid.x % (HV / HK / PREP_HPW) * PREP_HPW;
    uint h = VALUE_HEAD(hk, r0);
#define PREP_HEAD(i) VALUE_HEAD(hk, r0 + (i))
#else
    // KV_SHARED: workgroup x is key/value head gid.x; h is its first virtual head (the query heads are h + g, g < KV_REP).
    uint h = KV_SHARED ? gid.x * KV_REP : gid.x, hk = KEY_HEAD(h);
#define PREP_HEAD(i) h
#endif
    uint c = gid.y;
    uint tid = ltid.x, sg = tid / 32;
    int4 run = chunk_run(p, gid.z);
    uint n = uint(run.z);
    // Chunk c covers the run's rows [start, end) (chunk_bounds).
    uint2 bounds = chunk_bounds(chunk_snaps(p, gid.z), c, n);
    uint start = bounds.x;
    if (start >= n || n < CHUNK_MIN) return;
    uint row0 = uint(run.y) + start;
    uint nv = bounds.y - start;
    const uint64_t qkStride = uint64_t(HK) * DK;
    // This thread's head (of the workgroup's) and row / column in the per-head phases.
    uint hi = tid / CH, ht = tid % CH;
    uint hh = PREP_HEAD(min(hi, uint(PREP_HPW - 1)));

    // Chunk-local inclusive cumulative log decay (two 32-row subgroup scans per head) and beta.
    if (tid < PREP_HPW * CH)
    {
        float gv = ht < nv ? p.g[uint64_t(row0 + ht) * G_TS + (hh / KV_REP) * G_HS] : 0.0;
#if !NO_DELTA
        pB[tid] = ht < nv ? p.beta[uint64_t(row0 + ht) * B_TS + (hh / KV_REP) * B_HS] : 0.0;
#endif
        pG[tid] = WavePrefixSum(gv) + gv;
    }

    // K K^T and Q K^T tiles of this subgroup; Q K^T stays in registers until pA is free again.
    uint rb = sg / 2;
    MC qkT[2];
    {
        DECL_FRAGS(MA, ak, KB)
        DECL_FRAGS(MA, aq, KB)
        [ForceUnroll]
        for (uint kk = 0; kk < KB; kk++)
        {
#if !NO_DELTA
            LOAD_FRAG(MA, ak, kk, CoopMatMatrixLayout.RowMajor, p.qk, qk_off(0, 1, row0 + rb * 16, hk) + kk * 16, qk_off(1, 1, row0 + rb * 16, hk) + kk * 16, qkStride);
#endif
            LOAD_FRAG(MA, aq, kk, CoopMatMatrixLayout.RowMajor, p.qk, qk_off(0, 0, row0 + rb * 16, hk) + kk * 16, qk_off(1, 0, row0 + rb * 16, hk) + kk * 16, qkStride);
        }
        [ForceUnroll]
        for (uint j = 0; j < 2; j++)
        {
            uint cb = 2 * (sg % 2) + j;
            MC acc = MC(0.0), cor = MC(0.0), acq = MC(0.0), coq = MC(0.0);
            if (cb <= rb)
            {
                DECL_FRAGS(MB, b, KB)
                [ForceUnroll]
                for (uint kk = 0; kk < KB; kk++)
                {
                    LOAD_FRAG(MB, b, kk, CoopMatMatrixLayout.ColumnMajor, p.qk, qk_off(0, 1, row0 + cb * 16, hk) + kk * 16, qk_off(1, 1, row0 + cb * 16, hk) + kk * 16, qkStride);
                }
                [ForceUnroll]
                for (uint kk = 0; kk < KB; kk++)
                {
#if !NO_DELTA
                    MMA_PARTS(acc, cor, akH[kk], akL[kk], bH[kk], bL[kk]);
#endif
                    MMA_PARTS(acq, coq, aqH[kk], aqL[kk], bH[kk], bL[kk]);
                }
                MMA_DONE(acq, coq);
#if !NO_DELTA
                MMA_DONE(acc, cor);
                acc.Store<CoopMatMatrixLayout.RowMajor>(pA, rb * 16 * PAS + cb * 16, PAS);
#endif
            }
            qkT[j] = acq;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid < PREP_HPW * CH && ht >= 32) pG[tid] += pG[tid - ht + 31];
    GroupMemoryBarrierWithGroupSync();
    if (tid < PREP_HPW * CH && ht < nv) p.gc[uint64_t(row0 + ht) * HV + hh] = pG[tid];

#if !NO_DELTA
    // L per head: heads 1.. into their own tiles first (they read K K^T in tile 0), then head 0 in place.
#if PREP_HPW > 1
    for (uint e = tid; e < (PREP_HPW - 1) * CH * CH; e += NTC)
    {
        uint i = e / (CH * CH) + 1, t = e / CH % CH, s = e % CH;
        pA[i * CH * PAS + t * PAS + s] = t < nv && s < t ? pB[i * CH + t] * exp(pG[i * CH + t] - pG[i * CH + s]) * pA[t * PAS + s] : 0.0;
    }
    GroupMemoryBarrierWithGroupSync();
#endif
    for (uint e = tid; e < CH * CH; e += NTC)
    {
        uint t = e / CH, s = e % CH;
        pA[t * PAS + s] = t < nv && s < t ? pB[t] * exp(pG[t] - pG[s]) * pA[t * PAS + s] : 0.0;
    }
    GroupMemoryBarrierWithGroupSync();
    // X = (I + L)^-1 by forward substitution without workgroup barriers: thread j of head i solves column j in registers
    // (fully unrolled, so x stays in registers; L is read as a broadcast) and writes Tb = X diag(beta) for the live rows as soon as a
    // row is done. Two partial sums halve the dependency chain (four or eight measured equal, #1108).
    if (tid < PREP_HPW * CH)
    {
        uint lb = hi * CH * PAS;
        float bj = pB[tid];
        float x[CH];
        [ForceUnroll]
        for (uint i = 0; i < CH; i++)
        {
            float a0 = i == ht ? 1.0 : 0.0, a1 = 0.0;
            [ForceUnroll]
            for (uint s = 0; s + 1 < i; s += 2)
            {
                a0 -= pA[lb + i * PAS + s] * x[s];
                a1 -= pA[lb + i * PAS + s + 1] * x[s + 1];
            }
            if ((i & 1) != 0) a0 -= pA[lb + i * PAS + i - 1] * x[i - 1];
            x[i] = a0 + a1;
            if (i < nv)
            {
                half th, tl;
                split2(x[i] * bj, th, tl);
                p.tp[tp_off(0, 0, row0 + i, hh) + ht] = th;
#if PARTS > 1
                p.tp[tp_off(1, 0, row0 + i, hh) + ht] = tl;
#endif
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
#endif

    [ForceUnroll]
    for (uint j = 0; j < 2; j++)
    {
        uint cb = 2 * (sg % 2) + j;
        if (cb <= rb) qkT[j].Store<CoopMatMatrixLayout.RowMajor>(pA, rb * 16 * PAS + cb * 16, PAS);
    }
    GroupMemoryBarrierWithGroupSync();
    STORE_P(PREP_HPW, PREP_HEAD(hh_))
#if KV_SHARED
    // The other query heads of the key/value head: Q_g K^T through pA, then their P planes.
    for (uint g = 1; g < KV_REP; g++)
    {
        GroupMemoryBarrierWithGroupSync();   // pA is still read by the previous head's P
        {
            DECL_FRAGS(MA, aq, KB)
            [ForceUnroll]
            for (uint kk = 0; kk < KB; kk++)
            {
                LOAD_FRAG(MA, aq, kk, CoopMatMatrixLayout.RowMajor, p.qk, qk_off(0, 0, row0 + rb * 16, hk + g) + kk * 16, qk_off(1, 0, row0 + rb * 16, hk + g) + kk * 16, qkStride);
            }
            [ForceUnroll]
            for (uint j = 0; j < 2; j++)
            {
                uint cb = 2 * (sg % 2) + j;
                if (cb > rb) continue;
                MC acq = MC(0.0), coq = MC(0.0);
                DECL_FRAGS(MB, b, KB)
                [ForceUnroll]
                for (uint kk = 0; kk < KB; kk++)
                {
                    LOAD_FRAG(MB, b, kk, CoopMatMatrixLayout.ColumnMajor, p.qk, qk_off(0, 1, row0 + cb * 16, hk) + kk * 16, qk_off(1, 1, row0 + cb * 16, hk) + kk * 16, qkStride);
                }
                [ForceUnroll]
                for (uint kk = 0; kk < KB; kk++)
                {
                    MMA_PARTS(acq, coq, aqH[kk], aqL[kk], bH[kk], bL[kk]);
                }
                MMA_DONE(acq, coq);
                acq.Store<CoopMatMatrixLayout.RowMajor>(pA, rb * 16 * PAS + cb * 16, PAS);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        STORE_P(1, h + g)
    }
#endif
}
#endif

#if defined(KERNEL_DELTA_CHUNK_PREP) && SSD
// ---------------------------------------------------------------------------------------------
// SSD: workgroup (SSD_HPW consecutive heads of one B / C group, chunk c of run z). Without the delta correction P only needs
// Q K^T = C B^T, which all heads of a group share: it is computed once per workgroup (subgroup sg: the tiles
// (sg / 2, 2 (sg % 2) + {0, 1}), as above) and every head's P = exp(G_t - G_s) (C B^T)_ts is written from it. Per head the
// workgroup computes dt = max(softplus(raw + bias), DT_MIN) and the chunk-local G of g = dt A, and writes both into gc.
#ifndef SSD_HPW
#define SSD_HPW 1
#endif
#define PAS (CH + 4)
#define KB (DK / 16)
groupshared float pA[CH * PAS];         // C B^T
groupshared float pG[SSD_HPW * CH];     // G per head
groupshared float pB[SSD_HPW * CH];     // dt per head

[shader("compute")]
[numthreads(NTC, 1, 1)]
void delta_chunk_prep(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform ChunkParams p)
{
    uint h0 = gid.x * SSD_HPW, hk = KEY_HEAD(h0), c = gid.y;
    uint tid = ltid.x, sg = tid / 32;
    int4 run = chunk_run(p, gid.z);
    uint n = uint(run.z);
    uint2 bounds = chunk_bounds(chunk_snaps(p, gid.z), c, n);
    uint start = bounds.x;
    if (start >= n || n < CHUNK_MIN) return;
    uint row0 = uint(run.y) + start;
    uint nv = bounds.y - start;
    const uint64_t qkStride = uint64_t(HK) * DK;

    // dt and the two 32-row subgroup scans of g per head (entry i: head h0 + i / 64, row i % 64; a subgroup's lanes share a head).
    for (uint i = tid; i < SSD_HPW * CH; i += NTC)
    {
        uint h = h0 + i / CH, t = i % CH;
        float dtv = 0.0;
        if (t < nv)
        {
            // dt as in ssm_scan (ssm.slang), g = dt A.
            float x = p.g[uint64_t(row0 + t) * G_TS + h * G_HS] + p.beta[h];
            dtv = max(ssm_softplus(x), DT_MIN);
        }
        float gv = dtv * p.ssmA[h];
        pB[i] = dtv;
        pG[i] = WavePrefixSum(gv) + gv;
    }

    // C B^T tiles of this subgroup -> pA (tiles above the diagonal are skipped).
    uint rb = sg / 2;
    {
        DECL_FRAGS(MA, aq, KB)
        [ForceUnroll]
        for (uint kk = 0; kk < KB; kk++)
        {
            LOAD_FRAG(MA, aq, kk, CoopMatMatrixLayout.RowMajor, p.qk, qk_off(0, 0, row0 + rb * 16, hk) + kk * 16, qk_off(1, 0, row0 + rb * 16, hk) + kk * 16, qkStride);
        }
        [ForceUnroll]
        for (uint j = 0; j < 2; j++)
        {
            uint cb = 2 * (sg % 2) + j;
            if (cb <= rb)
            {
                DECL_FRAGS(MB, b, KB)
                [ForceUnroll]
                for (uint kk = 0; kk < KB; kk++)
                {
                    LOAD_FRAG(MB, b, kk, CoopMatMatrixLayout.ColumnMajor, p.qk, qk_off(0, 1, row0 + cb * 16, hk) + kk * 16, qk_off(1, 1, row0 + cb * 16, hk) + kk * 16, qkStride);
                }
                MC acq = MC(0.0), coq = MC(0.0);
                [ForceUnroll]
                for (uint kk = 0; kk < KB; kk++)
                {
                    MMA_PARTS(acq, coq, aqH[kk], aqL[kk], bH[kk], bL[kk]);
                }
                MMA_DONE(acq, coq);
                acq.Store<CoopMatMatrixLayout.RowMajor>(pA, rb * 16 * PAS + cb * 16, PAS);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint i = tid; i < SSD_HPW * CH; i += NTC)
    {
        if (i % CH >= 32)
        {
            pG[i] += pG[i - i % CH + 31];
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // G and dt of the live rows (gc [2][SROWS][HV]; the block's heads are adjacent in a row).
    for (uint i = tid; i < nv * SSD_HPW; i += NTC)
    {
        uint t = i / SSD_HPW, hh = i % SSD_HPW;
        p.gc[uint64_t(row0 + t) * HV + h0 + hh] = pG[hh * CH + t];
        p.gc[(uint64_t(SROWS) + row0 + t) * HV + h0 + hh] = pB[hh * CH + t];
    }

    // P of every head for the live rows, four columns per thread (one 8-byte store per part): entry e = (row t, head hh, columns
    // s0..s0+3), so that consecutive threads write adjacent halves. The tiles above the diagonal are not written: delta_chunk_state
    // skips them (they are zero).
    for (uint e = tid; e < nv * SSD_HPW * (CH / 4); e += NTC)
    {
        uint s0 = (e % (CH / 4)) * 4, hh = (e / (CH / 4)) % SSD_HPW, t = e / (CH / 4 * SSD_HPW);
        if (s0 / 16 > t / 16)
        {
            continue;
        }
        float gt = pG[hh * CH + t];
        uint hiBits[2], loBits[2];
        [ForceUnroll]
        for (uint i = 0; i < 4; i++)
        {
            uint s = s0 + i;
            float pv = s <= t ? SCALE * exp(gt - pG[hh * CH + s]) * pA[t * PAS + s] : 0.0;
            half hi, lo;
            split2(pv, hi, lo);
            uint sh = (i % 2) * 16;
            hiBits[i / 2] = (i % 2 == 0 ? 0u : hiBits[i / 2]) | (uint(asuint16(hi)) << sh);
            loBits[i / 2] = (i % 2 == 0 ? 0u : loBits[i / 2]) | (uint(asuint16(lo)) << sh);
        }
        CH_ST8(p.tp + tp_off(0, 1, row0 + t, h0 + hh) + s0, uint2(hiBits[0], hiBits[1]));
#if PARTS > 1
        CH_ST8(p.tp + tp_off(1, 1, row0 + t, h0 + hh) + s0, uint2(loBits[0], loBits[1]));
#endif
    }
}
#endif

#if SEGS > 1 && (!U_IS_V || STATE_FMT || SNAPSHOT || KV_REP > 1)
#error SEGS needs a scalar-decay form without the delta correction (SSD / NO_DELTA), an f32 state, no snapshots and no KV_REP
#endif
// SEGS: chunks per segment of a run of n rows (the run's chunks cut into SEGS segments of whole chunks, the last one shorter).
uint seg_chunks(uint n)
{
    uint chunks = (n + CH - 1) / CH;
    return (chunks + SEGS - 1) / SEGS;
}

#ifdef KERNEL_DELTA_CHUNK_STATE
// The sequential pass runs STATE_THREADS (4 or 8 subgroups); 4 subgroups keep the registers low enough for two resident
// workgroups per multiprocessor (chosen by the lowering).
#ifndef STATE_THREADS
#define STATE_THREADS 256
#endif
#undef NTC
#define NTC STATE_THREADS
// ---------------------------------------------------------------------------------------------
// Workgroup (value head h, state columns [j0, j0 + BV), run z): walks the run's chunks; S^T [DK, BV] lives in f32
// accumulators. Subgroup sg owns the state row tiles sg, sg + 8, ... (each with all BV / 16 column tiles).
#define CB (BV / 16)
#define RB (DK / 16)
#define S_ROWS ((RB + NSG - 1) / NSG)
#define ROWS_A (DK > CH ? DK : CH)
#define FS (BV + 8)                 // f16 tile row stride (halves)
#define XS BV                       // f32 staging row stride
#define X_ROWS (DK > 2 * CH ? DK : 2 * CH)
#define V_PER (CH * BV / NTC)
groupshared half fA[PARTS * ROWS_A * FS];   // S^T [DK][BV] planes, later U' = diag(exp(G_last - G)) U [64][BV]
groupshared half fB[PARTS * CH * FS];       // R [64][BV], later U
groupshared float fX[X_ROWS * XS];          // [K; Q] S^T, then U, then P U (two parts: first the f32 state)
// REG_SPLIT (CUDA; SPIR-V on DeviceFeatures.MatrixMmaLayout devices, #422): the accumulators' element layout is known
// (cuda_mma.slang; SPIR-V verifies it once per workgroup, REG_PROBE), so step 1 splits the state into f16 planes in registers (no
// f32 staging, no barrier) and fG / fDt are double-buffered by chunk parity, which drops the barrier after step 7 (#177). Other
// targets keep the staged form.
#ifndef REG_SPLIT
#if SL_TARGET_CUDA
#define REG_SPLIT 1
#else
#define REG_SPLIT 0
#endif
#endif
#define REG_PROBE (REG_SPLIT && !SL_TARGET_CUDA && (PARTS > 1 || STATE_FMT))
#if REG_SPLIT
#define G_BUFS 2
#else
#define G_BUFS 1
#endif
groupshared float fG[G_BUFS * CH];
#if SSD
groupshared float fDt[G_BUFS * CH];
groupshared float fDtMax[G_BUFS * 2];
#define LOAD_DT(r0_, nv_) if (tid < CH) dtNext = p.gc[(uint64_t(SROWS) + (r0_) + min(tid, (nv_) - 1)) * HV + h];
#else
#define LOAD_DT(r0_, nv_)
#endif

// Writes x as f16 parts into a planes array (plane stride `planeSize`).
#define STORE_PARTS(arr, planeSize, idx, x) { half hi_, lo_; split2(x, hi_, lo_); arr[idx] = hi_; if (PARTS > 1) arr[(planeSize) + (idx)] = lo_; }

// Loads G (thread t < 64: row t) and V (V_PER values per thread) of the chunk of run rows [c, e).
#define LOAD_V_G(c, e)                                                                                                \
    {                                                                                                                 \
        uint r0_ = uint(run.y) + (c), nv_ = (e) - (c);                                                                \
        if (tid < CH) gNext = p.gc[uint64_t(r0_ + min(tid, nv_ - 1)) * HV + h0];                                      \
        LOAD_DT(r0_, nv_)                                                                                             \
        [ForceUnroll]                                                                                                 \
        for (uint i_ = 0; i_ < V_PER; i_++)                                                                          \
        {                                                                                                             \
            uint e_ = tid + i_ * NTC, t_ = e_ / BV, j_ = e_ % BV;                                                     \
            vr[i_] = t_ < nv_ ? v_load(p.v, p.T, uint64_t(r0_ + t_), uint64_t(h / KV_REP) * VS1 + j0 + j_) : 0.0;   \
        }                                                                                                             \
    }
// Stores the state accumulators S^T into the state rows at dst (S^T(i, j) at dst[j * DK + i]); a 16-bit state goes through the f32
// staging tile fX (rounding the last chunk's update; step 1 rounds the state at every other chunk boundary).
#if STATE_FMT
#define STORE_STATE(dst)                                                                                              \
    {                                                                                                                 \
        [ForceUnroll]                                                                                                 \
        for (uint m_ = 0; m_ < S_ROWS; m_++)                                                                          \
        {                                                                                                             \
            uint ri_ = sg + m_ * NSG;                                                                                 \
            if (ri_ >= RB) continue;                                                                                  \
            [ForceUnroll]                                                                                             \
            for (uint ci_ = 0; ci_ < CB; ci_++)                                                                       \
                S[m_][ci_].Store<CoopMatMatrixLayout.RowMajor>(fX, ri_ * 16 * XS + ci_ * 16, XS);                     \
        }                                                                                                             \
        GroupMemoryBarrierWithGroupSync();                                                                            \
        for (uint e_ = tid; e_ < DK * BV; e_ += NTC)                                                                  \
        {                                                                                                             \
            uint i_ = e_ % DK, j_ = e_ / DK;                                                                          \
            (dst)[j_ * DK + i_] = state_store(state_round(fX[i_ * XS + j_]));                                         \
        }                                                                                                             \
    }
#else
#define STORE_STATE(dst)                                                                                              \
    {                                                                                                                 \
        [ForceUnroll]                                                                                                 \
        for (uint m_ = 0; m_ < S_ROWS; m_++)                                                                          \
        {                                                                                                             \
            uint ri_ = sg + m_ * NSG;                                                                                 \
            if (ri_ >= RB) continue;                                                                                  \
            [ForceUnroll]                                                                                             \
            for (uint ci_ = 0; ci_ < CB; ci_++)                                                                       \
                S[m_][ci_].Store<CoopMatMatrixLayout.ColumnMajor>(dst, ci_ * 16 * DK + ri_ * 16, DK);                 \
        }                                                                                                             \
    }
#endif
[shader("compute")]
[numthreads(NTC, 1, 1)]
void delta_chunk_state(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform ChunkParams p)
{
    uint h = gid.x, hk = KEY_HEAD(h), j0 = gid.y * BV;
    // KV_SHARED: k planes, G and Tb of the first virtual head of h's key/value head (q, P and the outputs are h's own).
    uint h0 = KV_HEAD0(h), hk0 = KEY_HEAD(h0);
    uint tid = ltid.x, sg = tid / 32;
    int4 run = chunk_run(p, SEGS > 1 ? 0u : gid.z);
    uint n = uint(run.z);
    if (n == 0 || n < CHUNK_MIN) return;
#if SEGS > 1
    // Segment gid.z of the (single) run: rows [cBegin, nEnd), from a zero state unless it is the first segment; its end state and
    // total log decay go to the segment scratch, delta_chunk_segfix adds the incoming state's part to the outputs.
    uint segChunks = seg_chunks(n);
    uint cBegin = gid.z * segChunks * CH;
    if (cBegin >= n) return;
    uint nEnd = min(n, cBegin + segChunks * CH);
    bool fresh = gid.z > 0 || run.w != 0;
    float segLog = 0.0;
#else
    uint cBegin = 0, nEnd = n;
    bool fresh = run.w != 0;
#endif
    STATE_T* st = p.state + ((uint64_t(run.x) * HV + h) * DV + j0) * DK;   // S^T(i, j) at st[j * DK + i]

    MC S[S_ROWS][CB];
#if REG_PROBE
    // The accumulator layout step 1 relies on, verified once (as in matmul_skinny's sk_direct_layout): a wrong detection gives NaN
    // outputs instead of silently wrong ones.
    bool layoutOk = true;
    {
        for (uint e = tid; e < 256; e += NTC) fX[e] = float(e);
        GroupMemoryBarrierWithGroupSync();
        MC probe = MC.Load<CoopMatMatrixLayout.RowMajor>(fX, 0, 16);
        uint lane = tid % 32;
        [ForceUnroll]
        for (uint e = 0; e < 8; e++)
        {
            layoutOk = layoutOk && uint(probe[e]) == (lane / 4 + 8 * (e >> 2)) * 16 + 2 * (lane % 4) + (e & 1) + 8 * ((e >> 1) & 1);
        }
        layoutOk = WaveActiveAllTrue(layoutOk);
        GroupMemoryBarrierWithGroupSync();
    }
#endif
#if STATE_FMT
    // 16-bit state: widened into the f32 staging tile as S^T [DK][BV] (fX is free until step 1).
    if (!fresh)
    {
        for (uint e = tid; e < DK * BV; e += NTC)
        {
            uint i = e % DK, j = e / DK;
            fX[i * XS + j] = state_load(st[j * DK + i]);
        }
    }
    GroupMemoryBarrierWithGroupSync();
#endif
    [ForceUnroll]
    for (uint m = 0; m < S_ROWS; m++)
    {
        uint ri = sg + m * NSG;
        [ForceUnroll]
        for (uint ci = 0; ci < CB; ci++)
        {
#if STATE_FMT
            S[m][ci] = fresh || ri >= RB ? MC(0.0) : MC.Load<CoopMatMatrixLayout.RowMajor>(fX, ri * 16 * XS + ci * 16, XS);
#else
            S[m][ci] = fresh || ri >= RB ? MC(0.0) : MC.Load<CoopMatMatrixLayout.ColumnMajor>(st, ci * 16 * DK + ri * 16, DK);
#endif
        }
    }
#if STATE_FMT
    GroupMemoryBarrierWithGroupSync();   // fX is rewritten by step 1
#endif
#if REG_PROBE
    if (!layoutOk)
    {
        [ForceUnroll]
        for (uint m = 0; m < S_ROWS; m++)
        {
            [ForceUnroll]
            for (uint ci = 0; ci < CB; ci++) S[m][ci] = MC(SL_NAN);
        }
    }
#endif

    const uint64_t qkStride = uint64_t(HK) * DK;
    const uint64_t tpStride = uint64_t(HV) * CH;
    // G and V of the next chunk are loaded while the current one is processed.
    float gNext = 0, dtNext = 0;
    float vr[V_PER];
#if SNAPSHOT
    STATE_T* snapSt = p.state + ((uint64_t(p.snaps[gid.z * 4 + 1]) * HV + h) * DV + j0) * DK;
    STATE_T* snapSt2 = p.state + ((uint64_t(p.snaps[gid.z * 4 + 3]) * HV + h) * DV + j0) * DK;
#endif
    // Chunk [c0, c1) of the run; chunks end after the snapshot rows inside the run (chunk_end; no snapshots with SEGS).
    const uint2 ks = chunk_snaps(p, gid.z);
    uint c0 = cBegin, c1 = chunk_end(ks, cBegin, nEnd);
    LOAD_V_G(c0, c1)
#if SSD
    const float ssmD = p.ssmD[h];
#endif
    uint parity = 0;
    while (c0 < nEnd)
    {
        uint row0 = uint(run.y) + c0;
        uint nv = c1 - c0;
        bool more = c1 < nEnd;
        // fG / fDt of this chunk (REG_SPLIT: the buffer of this chunk's parity; step 7 of the previous chunk may still read the other).
        uint gb = REG_SPLIT ? parity * CH : 0u;
        if (tid < CH) fG[gb + tid] = gNext;
#if SSD
        if (tid < CH)
        {
            fDt[gb + tid] = dtNext;
            float m = WaveActiveMax(dtNext);
            if (tid % 32 == 0) fDtMax[(REG_SPLIT ? parity * 2 : 0u) + tid / 32] = m;
        }
#endif
#if SSD
        // The current chunk's V (step 3 loads the next one into vr) for the D skip of step 7.
        float vc[V_PER];
        [ForceUnroll]
        for (uint i = 0; i < V_PER; i++) vc[i] = vr[i];
#endif

        // 1. S^T -> f16 planes fA [DK][BV]. Two parts: staged in f32 and split in scalar code (a converted accumulator
        // can come back from the driver unrounded, which would leave the lo part zero). A 16-bit state is staged too: the
        // state after every chunk is rounded to the state format (like the token-by-token kernel's after every row) and the
        // accumulators continue from the rounded values.
#define STAGE_STATE (!REG_SPLIT && (PARTS > 1 || STATE_FMT))
#if REG_SPLIT
        // In registers: lane 4 g + c holds element e at row g + 8 (e >> 2), column 2 c + (e & 1) + 8 ((e >> 1) & 1).
        {
            uint lane = tid % 32, lg = lane / 4, lc = lane % 4;
            [ForceUnroll]
            for (uint m = 0; m < S_ROWS; m++)
            {
                uint ri = sg + m * NSG;
                if (ri >= RB) continue;
                [ForceUnroll]
                for (uint ci = 0; ci < CB; ci++)
                {
#if PARTS == 1 && !STATE_FMT
                    MCH hi = MCH(S[m][ci]);
                    hi.Store<CoopMatMatrixLayout.RowMajor>(fA, ri * 16 * FS + ci * 16, FS);
#else
                    [ForceUnroll]
                    for (uint e = 0; e < 8; e++)
                    {
                        uint i = ri * 16 + lg + 8 * (e >> 2), j = ci * 16 + 2 * lc + (e & 1) + 8 * ((e >> 1) & 1);
#if STATE_FMT
                        float sv = state_round(S[m][ci][e]);
                        S[m][ci][e] = sv;
#else
                        float sv = S[m][ci][e];
#endif
                        STORE_PARTS(fA, ROWS_A * FS, i * FS + j, sv);
                    }
#endif
                }
            }
        }
#else
        [ForceUnroll]
        for (uint m = 0; m < S_ROWS; m++)
        {
            uint ri = sg + m * NSG;
            if (ri >= RB) continue;
            [ForceUnroll]
            for (uint ci = 0; ci < CB; ci++)
            {
#if STAGE_STATE
                S[m][ci].Store<CoopMatMatrixLayout.RowMajor>(fX, ri * 16 * XS + ci * 16, XS);
#else
                MCH hi = MCH(S[m][ci]);
                hi.Store<CoopMatMatrixLayout.RowMajor>(fA, ri * 16 * FS + ci * 16, FS);
#endif
            }
        }
#if STAGE_STATE
        GroupMemoryBarrierWithGroupSync();
        for (uint e = tid; e < DK * BV; e += NTC)
        {
            uint i = e / BV, j = e % BV;
#if STATE_FMT
            float sv = state_round(fX[i * XS + j]);
            fX[i * XS + j] = sv;
#else
            float sv = fX[i * XS + j];
#endif
            STORE_PARTS(fA, ROWS_A * FS, i * FS + j, sv);
        }
#endif
#if STATE_FMT
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll]
        for (uint m = 0; m < S_ROWS; m++)
        {
            uint ri = sg + m * NSG;
            if (ri >= RB) continue;
            [ForceUnroll]
            for (uint ci = 0; ci < CB; ci++)
            {
                S[m][ci] = MC.Load<CoopMatMatrixLayout.RowMajor>(fX, ri * 16 * XS + ci * 16, XS);
            }
        }
#endif
#endif
        GroupMemoryBarrierWithGroupSync();
        float gLast = fG[gb + CH - 1];
#if SEGS > 1
        segLog += gLast;
#endif

        // 2. [K; Q] S^T -> fX rows 0..63 (K), 64..127 (Q): subgroup sg owns the row tiles sg, sg + NSG, ...
        // (Splitting U_IS_V's Q tiles' columns over the idle subgroups, or loading the next chunk's Q fragments here, measured slower, #177.)
        [ForceUnroll]
        for (uint tt = 0; tt < 8 / NSG; tt++)
        {
            uint tile = sg + tt * NSG;
            uint which = tile < 4 ? 1 : 0;
            if (U_IS_V && which == 1) continue;   // no K S^T without the delta correction
            uint r = row0 + (tile % 4) * 16;
            MC acc[CB], cor[CB];
            [ForceUnroll]
            for (uint ci = 0; ci < CB; ci++)
            {
                acc[ci] = MC(0.0);
                cor[ci] = MC(0.0);
            }
            [ForceUnroll]
            for (uint kk = 0; kk < RB; kk++)
            {
                DECL_FRAGS(MA, aA, 1)
                uint ah = which == 1 ? hk0 : hk;
                LOAD_FRAG(MA, aA, 0, CoopMatMatrixLayout.RowMajor, p.qk, qk_off(0, which, r, ah) + kk * 16, qk_off(1, which, r, ah) + kk * 16, qkStride);
                [ForceUnroll]
                for (uint ci = 0; ci < CB; ci++)
                {
                    MB bH = MB.Load<CoopMatMatrixLayout.RowMajor>(fA, kk * 16 * FS + ci * 16, FS);
#if PARTS > 1
                    MB bL = MB.Load<CoopMatMatrixLayout.RowMajor>(fA, ROWS_A * FS + kk * 16 * FS + ci * 16, FS);
#endif
                    MMA_PARTS(acc[ci], cor[ci], aAH[0], aAL[0], bH, bL);
                }
            }
            [ForceUnroll]
            for (uint ci = 0; ci < CB; ci++)
            {
                MMA_DONE(acc[ci], cor[ci]);
                acc[ci].Store<CoopMatMatrixLayout.RowMajor>(fX, tile * 16 * XS + ci * 16, XS);
            }
        }
        // Operands of the 64 x 64 products, row tile sg % 4: with 8 subgroups, subgroups 0-3 compute U = Tb R (step 4) and
        // 4-7 P U (step 6a); with 4, every subgroup computes both. The first operand is loaded now so that its latency
        // overlaps steps 2 and 3.
        bool doU = !U_IS_V && (NSG == 4 || sg < 4), doPU = NSG == 4 || sg >= 4;
        uint tileRow = row0 + (sg % 4) * 16;
        DECL_FRAGS(MA, aT, 4)
        {
            uint which = doU ? 0 : 1, th = doU ? h0 : h;
            [ForceUnroll]
            for (uint kk = 0; kk < 4; kk++)
            {
                if (kk > sg % 4) continue;   // Tb and P are lower triangular: their tiles above the diagonal are zero
                LOAD_FRAG(MA, aT, kk, CoopMatMatrixLayout.RowMajor, p.tp, tp_off(0, which, tileRow, th) + kk * 16, tp_off(1, which, tileRow, th) + kk * 16, tpStride);
            }
        }
        GroupMemoryBarrierWithGroupSync();

#if U_IS_V
        // 3. U = V (SSD: diag(dt) V, scaled by uScale) -> fB, diag(exp(G_last - G)) U -> fA (rows past the chunk end are zero).
#if SSD
        uint pb = REG_SPLIT ? parity * 2 : 0u;
        float dtMax = max(fDtMax[pb], fDtMax[pb + 1]);
        uint dtExp = (asuint(dtMax) >> 23) & 0xFFu;
        float uScale = dtExp == 0u ? 0.0 : asfloat((254u - dtExp) << 23);   // 2^-e
        float uUnscale = asfloat(dtExp << 23);                               // 2^e (0 for a chunk without dt)
#endif
        [ForceUnroll]
        for (uint i = 0; i < V_PER; i++)
        {
            uint e = tid + i * NTC, t = e / BV, j = e % BV;
#if SSD
            float u = t < nv ? fDt[gb + t] * uScale * vr[i] : 0.0;
#else
            float u = t < nv ? vr[i] : 0.0;
#endif
            STORE_PARTS(fB, CH * FS, t * FS + j, u);
            STORE_PARTS(fA, ROWS_A * FS, t * FS + j, u * exp(gLast - fG[gb + t]));
        }
        if (more) LOAD_V_G(c1, chunk_end(ks, c1, nEnd))
        GroupMemoryBarrierWithGroupSync();
#else
        // 3. R = V - diag(exp(G)) K S^T -> fB.
        [ForceUnroll]
        for (uint i = 0; i < V_PER; i++)
        {
            uint e = tid + i * NTC, t = e / BV, j = e % BV;
            float r = t < nv ? vr[i] - exp(fG[gb + t]) * fX[t * XS + j] : 0.0;
            STORE_PARTS(fB, CH * FS, t * FS + j, r);
        }
        if (more) LOAD_V_G(c1, chunk_end(ks, c1, nEnd))
        GroupMemoryBarrierWithGroupSync();

        // 4. U = Tb R -> fX rows 0..63.
        if (doU)
        {
            [ForceUnroll]
            for (uint ci = 0; ci < CB; ci++)
            {
                MC acc = MC(0.0), cor = MC(0.0);
                [ForceUnroll]
                for (uint kk = 0; kk < 4; kk++)
                {
                    if (kk > sg % 4) continue;
                    MB bH = MB.Load<CoopMatMatrixLayout.RowMajor>(fB, kk * 16 * FS + ci * 16, FS);
#if PARTS > 1
                    MB bL = MB.Load<CoopMatMatrixLayout.RowMajor>(fB, CH * FS + kk * 16 * FS + ci * 16, FS);
#endif
                    MMA_PARTS(acc, cor, aTH[kk], aTL[kk], bH, bL);
                }
                MMA_DONE(acc, cor);
                acc.Store<CoopMatMatrixLayout.RowMajor>(fX, (sg % 4) * 16 * XS + ci * 16, XS);
            }
        }
        if (NSG == 4)
        {
            // P for step 6a.
            [ForceUnroll]
            for (uint kk = 0; kk < 4; kk++)
            {
                if (kk > sg % 4) continue;
                LOAD_FRAG(MA, aT, kk, CoopMatMatrixLayout.RowMajor, p.tp, tp_off(0, 1, tileRow, h) + kk * 16, tp_off(1, 1, tileRow, h) + kk * 16, tpStride);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // 5. U -> fB, diag(exp(G_last - G)) U -> fA (rows past the chunk end are zero).
        for (uint e = tid; e < CH * BV; e += NTC)
        {
            uint t = e / BV, j = e % BV;
            float u = t < nv ? fX[t * XS + j] : 0.0;
            STORE_PARTS(fB, CH * FS, t * FS + j, u);
            STORE_PARTS(fA, ROWS_A * FS, t * FS + j, u * exp(gLast - fG[gb + t]));
        }
        GroupMemoryBarrierWithGroupSync();
#endif

        // 6a. P U -> fX rows 0..63.
        if (doPU)
        {
            [ForceUnroll]
            for (uint ci = 0; ci < CB; ci++)
            {
                MC acc = MC(0.0), cor = MC(0.0);
                [ForceUnroll]
                for (uint kk = 0; kk < 4; kk++)
                {
                    if (kk > sg % 4) continue;
                    MB bH = MB.Load<CoopMatMatrixLayout.RowMajor>(fB, kk * 16 * FS + ci * 16, FS);
#if PARTS > 1
                    MB bL = MB.Load<CoopMatMatrixLayout.RowMajor>(fB, CH * FS + kk * 16 * FS + ci * 16, FS);
#endif
                    MMA_PARTS(acc, cor, aTH[kk], aTL[kk], bH, bL);
                }
                MMA_DONE(acc, cor);
#if SSD
                acc = acc * MC(uUnscale);
#endif
                acc.Store<CoopMatMatrixLayout.RowMajor>(fX, (sg % 4) * 16 * XS + ci * 16, XS);
            }
        }
        // 6b. S^T = exp(G_last) S^T + K^T U'. Its K^T operand is loaded only now: preloading it next to the step 4 / 6a
        // operands would cost the registers of a second resident workgroup (and was slower for SSD too, #177).
        DECL_FRAGS(MA, aK, 4 * S_ROWS)
        [ForceUnroll]
        for (uint m = 0; m < S_ROWS; m++)
        {
            uint ri = min(sg + m * NSG, uint(RB - 1));
            [ForceUnroll]
            for (uint kk = 0; kk < 4; kk++)
            {
                LOAD_FRAG(MA, aK, m * 4 + kk, CoopMatMatrixLayout.ColumnMajor, p.qk, qk_off(0, 1, row0 + kk * 16, hk0) + ri * 16, qk_off(1, 1, row0 + kk * 16, hk0) + ri * 16, qkStride);
            }
        }
        MC decay = MC(exp(gLast));
        [ForceUnroll]
        for (uint m = 0; m < S_ROWS; m++)
        {
            if (sg + m * NSG >= RB) continue;
            [ForceUnroll]
            for (uint ci = 0; ci < CB; ci++)
            {
#if SSD
                MC acc = MC(0.0), cor = MC(0.0);
#else
                MC acc = S[m][ci] * decay, cor = MC(0.0);
#endif
                [ForceUnroll]
                for (uint kk = 0; kk < 4; kk++)
                {
                    MB bH = MB.Load<CoopMatMatrixLayout.RowMajor>(fA, kk * 16 * FS + ci * 16, FS);
#if PARTS > 1
                    MB bL = MB.Load<CoopMatMatrixLayout.RowMajor>(fA, ROWS_A * FS + kk * 16 * FS + ci * 16, FS);
#endif
                    MMA_PARTS(acc, cor, aKH[m * 4 + kk], aKL[m * 4 + kk], bH, bL);
                }
                MMA_DONE(acc, cor);
#if SSD
                S[m][ci] = S[m][ci] * decay + acc * MC(uUnscale);
#else
                S[m][ci] = acc;
#endif
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // 7. O = SCALE diag(exp(G)) Q S^T + P U (SSD: + D x, from the chunk's V in registers).
#if SSD
        [ForceUnroll]
        for (uint i = 0; i < V_PER; i++)
        {
            uint e = tid + i * NTC, t = e / BV, j = e % BV;
            if (t < nv) p.o[(uint64_t(row0 + t) * HV + h) * DV + j0 + j] = SCALE * exp(fG[gb + t]) * fX[(CH + t) * XS + j] + fX[t * XS + j] + ssmD * vc[i];
        }
#else
        for (uint e = tid; e < nv * BV; e += NTC)
        {
            uint t = e / BV, j = e % BV;
            out_store(p.o, p.T, (uint64_t(row0 + t) * HV + h) * DV + j0 + j, SCALE * exp(fG[gb + t]) * fX[(CH + t) * XS + j] + fX[t * XS + j]);
        }
#endif
#if !REG_SPLIT
        GroupMemoryBarrierWithGroupSync();   // fG and fX are rewritten by the next chunk
#endif
        // REG_SPLIT: the next chunk writes the other fG / fDt buffer and fX only after its step 1 barrier.
#if SNAPSHOT
        if (c1 == ks.x || c1 == ks.y)
        {
#if STATE_FMT && REG_SPLIT
            GroupMemoryBarrierWithGroupSync();   // step 7 reads fX
#endif
            STATE_T* snapDst = c1 == ks.x ? snapSt : snapSt2;
            STORE_STATE(snapDst)
#if STATE_FMT
            GroupMemoryBarrierWithGroupSync();   // fX is rewritten by the next chunk
#endif
        }
#endif
        parity ^= 1u;
        c0 = c1;
        c1 = chunk_end(ks, c1, nEnd);
    }

#if STATE_FMT && REG_SPLIT
    GroupMemoryBarrierWithGroupSync();   // step 7 reads fX
#endif
#if SEGS > 1
    float* segSt = p.seg + ((uint64_t(gid.z) * HV + h) * DV + j0) * DK;
    STORE_STATE(segSt)
    if (gid.y == 0 && tid == 0) p.seg[uint64_t(SEGS) * HV * DV * DK + gid.z * HV + h] = segLog;
#else
    STORE_STATE(st)
#endif
}
#endif

#if SEGS > 1
// ---------------------------------------------------------------------------------------------
// SEGS (> 1, single run, f32 state, scalar decay: SSD / NO_DELTA): delta_chunk_state ran the run's chunks as SEGS segments in
// parallel (Mamba-2's chunk_state; grid z = segment), each from a zero state except the first, and stored each segment's end
// state E_s and total log decay D_s. The state entering segment s is S_1 = E_0, S_{s+1} = exp(D_s) S_s + E_s; as the recurrence is
// linear in the state, the outputs of segment s >= 1 lack SCALE exp(pre_t) Q_t S_s^T, pre_t = the log decay from the segment start
// to row t. Two more launches:
//   delta_chunk_segpass  one thread per state element (state_passing): S_s^T as f16 planes for s >= 1, and the run's final state
//   delta_chunk_segfix   adds the term to the outputs (below)
// Scratch seg (f32): E [SEGS][HV][DV][DK] (column c = head * DV + j: E_s^T(i, c) at [s][c][i]), D [SEGS][HV], then from SEG_PLANES
// (as halves) S_s^T [SEGS - 1][PARTS][DK][HV * DV] (row-major B operands of the [HV * DV] output row).
#define SEG_STRIDE (uint64_t(HV) * DV * DK)
#define SEG_PLANES ((uint64_t(SEGS) * (SEG_STRIDE + HV) + 63) / 64 * 64)
#define SEG_PLANE(s, part) ((uint64_t((s) - 1) * PARTS + (part)) * DK * (HV * DV))
#endif

#ifdef KERNEL_DELTA_CHUNK_SEGPASS
// Workgroup: a 32 x 32 tile (columns [c0, c0 + 32), rows [i0, i0 + 32)) of the states. Reads go along i (the state layout), the
// plane stores along c through a transposing tile in shared memory.
#undef NTC
#define NTC 256
groupshared float fT[32 * 33];
[shader("compute")]
[numthreads(NTC, 1, 1)]
void delta_chunk_segpass(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform ChunkParams p)
{
    int4 run = chunk_run(p, 0);
    uint n = uint(run.z);
    if (n == 0 || n < CHUNK_MIN) return;
    uint tid = ltid.x, i0 = gid.x * 32, c0 = gid.y * 32;
    uint chunks = (n + CH - 1) / CH, segChunks = seg_chunks(n), used = (chunks + segChunks - 1) / segChunks;
    float* segLog = p.seg + SEGS * SEG_STRIDE;
    half* planes = (half*)(p.seg + SEG_PLANES);
    // Thread: rows i0 + tid % 32 of the columns c0 + tid / 32 + 8 m (reads); columns c0 + tid % 32 of the rows i0 + tid / 32 + 8 m (stores).
    float s[4];
    [ForceUnroll]
    for (uint m = 0; m < 4; m++)
    {
        uint c = c0 + tid / 32 + 8 * m;
        s[m] = p.seg[uint64_t(c) * DK + i0 + tid % 32];
    }
    for (uint u = 1; u < SEGS; u++)
    {
        if (u >= used) break;
        [ForceUnroll]
        for (uint m = 0; m < 4; m++) fT[(tid / 32 + 8 * m) * 33 + tid % 32] = s[m];
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll]
        for (uint m = 0; m < 4; m++)
        {
            uint ii = tid / 32 + 8 * m, cc = tid % 32;
            half hi, lo;
            split2(fT[cc * 33 + ii], hi, lo);
            uint64_t e = uint64_t(i0 + ii) * (HV * DV) + c0 + cc;
            planes[SEG_PLANE(u, 0) + e] = hi;
#if PARTS > 1
            planes[SEG_PLANE(u, 1) + e] = lo;
#endif
        }
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll]
        for (uint m = 0; m < 4; m++)
        {
            uint c = c0 + tid / 32 + 8 * m;
            s[m] = exp(segLog[u * HV + c / DV]) * s[m] + p.seg[u * SEG_STRIDE + uint64_t(c) * DK + i0 + tid % 32];
        }
    }
    [ForceUnroll]
    for (uint m = 0; m < 4; m++)
    {
        uint c = c0 + tid / 32 + 8 * m;
        p.state[uint64_t(run.x) * SEG_STRIDE + uint64_t(c) * DK + i0 + tid % 32] = s[m];
    }
}
#endif

#ifdef KERNEL_DELTA_CHUNK_SEGFIX
// Workgroup (columns [c0, c0 + 16 FIX_SG) of the [HV * DV] output row, all in the heads of one key head (GROUPED_HEADS, so that they
// share Q), z): adds the term to FIX_CHUNKS consecutive chunks of one segment s >= 1 (z = (s - 1) * groups per segment + group).
// Subgroup sg keeps S_s^T of its 16 columns (one head's) in B fragments; each chunk's Q planes are staged in shared memory once
// for all subgroups.
#if !(SEGS > 1)
#error delta_chunk_segfix needs SEGS > 1
#endif
#if !GROUPED_HEADS && HK > 1
#error delta_chunk_segfix needs the heads of a key head to be adjacent (GROUPED_HEADS)
#endif
#ifndef FIX_CHUNKS
#define FIX_CHUNKS 4
#endif
#ifndef FIX_SG
#define FIX_SG 8
#endif
// CUDA: the outputs straight from / into registers in the mma accumulator layout (cuda_mma.slang).
#ifndef FIX_REG
#define FIX_REG SL_TARGET_CUDA
#endif
#undef NTC
#define NTC (FIX_SG * 32)
#define RB (DK / 16)
#define FIX_COLS (FIX_SG * 16)
#define QS8 ((DK + 8) / 8)                         // uint4 per staged Q row (8 halves of padding)
#define LH_MAX ((FIX_COLS + DV - 1) / DV + 1)      // heads a workgroup's columns touch
groupshared uint4 fQ[PARTS * CH * QS8];          // Q planes of the chunk [part][row][DK]
#if !FIX_REG
groupshared float fXs[FIX_SG * 256];             // a subgroup's 16 x 16 product tile
#endif
groupshared float fG[LH_MAX * CH];
groupshared float fPre[LH_MAX];
[shader("compute")]
[numthreads(NTC, 1, 1)]
void delta_chunk_segfix(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform ChunkParams p)
{
    uint tid = ltid.x, sg = tid / 32, lane = tid % 32;
    uint c0 = gid.x * FIX_COLS, hFirst = c0 / DV, hk = KEY_HEAD(hFirst);
    int4 run = chunk_run(p, 0);
    uint n = uint(run.z);
    if (n == 0 || n < CHUNK_MIN) return;
    uint chunks = (n + CH - 1) / CH, segChunks = seg_chunks(n);
    uint groups = (segChunks + FIX_CHUNKS - 1) / FIX_CHUNKS;
    uint sIdx = 1 + gid.z / groups;
    uint cFirst = sIdx * segChunks + (gid.z % groups) * FIX_CHUNKS;
    uint cEnd = min(min(cFirst + FIX_CHUNKS, (sIdx + 1) * segChunks), chunks);
    if (cFirst >= cEnd) return;
    uint col = c0 + sg * 16, hS = col / DV, lh = hS - hFirst;

    // S_s^T of the subgroup's columns (delta_chunk_segpass's planes).
    half* planes = (half*)(p.seg + SEG_PLANES);
    DECL_FRAGS(MB, bS, RB)
    [ForceUnroll]
    for (uint kk = 0; kk < RB; kk++)
    {
        LOAD_FRAG(MB, bS, kk, CoopMatMatrixLayout.RowMajor, planes, SEG_PLANE(sIdx, 0) + kk * 16 * (HV * DV) + col,
            SEG_PLANE(sIdx, PARTS - 1) + kk * 16 * (HV * DV) + col, HV * DV);
    }
    // pre at cFirst for every head of the columns: the G_last of the segment's earlier chunks (all full).
    for (uint l = sg; l < LH_MAX; l += FIX_SG)
    {
        uint h = min(hFirst + l, uint(HV - 1));
        float a = 0.0;
        for (uint k = sIdx * segChunks + lane; k < cFirst; k += 32) a += p.gc[uint64_t(uint(run.y) + k * CH + CH - 1) * HV + h];
        a = WaveActiveSum(a);
        if (lane == 0) fPre[l] = a;
    }
    GroupMemoryBarrierWithGroupSync();
    float pre = fPre[lh];

    for (uint c = cFirst; c < cEnd; c++)
    {
        uint row0 = uint(run.y) + c * CH, nv = min(n - c * CH, uint(CH));
        // Q planes of the chunk -> fQ, G of the heads -> fG.
        for (uint e = tid; e < PARTS * CH * (DK / 8); e += NTC)
        {
            uint part = e / (CH * (DK / 8)), t = (e / (DK / 8)) % CH, q8 = e % (DK / 8);
            fQ[(part * CH + t) * QS8 + q8] = LOAD16A(p.qk + qk_off(part, 0, row0 + t, hk) + q8 * 8);
        }
        for (uint e = tid; e < LH_MAX * CH; e += NTC)
        {
            uint l = e / CH, t = e % CH;
            fG[e] = p.gc[uint64_t(row0 + min(t, nv - 1)) * HV + min(hFirst + l, uint(HV - 1))];
        }
#if FIX_REG
        // The chunk's outputs in the accumulator layout (lane 4 g + c: element e at row g + 8 (e >> 2), column
        // 2 c + (e & 1) + 8 ((e >> 1) & 1)), read before the products so that the latency overlaps them; then each lane adds its
        // elements' term from the registers.
        uint lg = lane / 4, lc = lane % 4;
        float ov[4][8];
        [ForceUnroll]
        for (uint tile = 0; tile < 4; tile++)
        {
            [ForceUnroll]
            for (uint e = 0; e < 8; e++)
            {
                uint t = tile * 16 + lg + 8 * (e >> 2), j = 2 * lc + (e & 1) + 8 * ((e >> 1) & 1);
                ov[tile][e] = t < nv ? p.o[uint64_t(row0 + t) * (HV * DV) + col + j] : 0.0;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll]
        for (uint tile = 0; tile < 4; tile++)
        {
            if (tile * 16 >= nv) continue;
            MC acc = MC(0.0), cor = MC(0.0);
            [ForceUnroll]
            for (uint kk = 0; kk < RB; kk++)
            {
                MA aH = MA.Load<CoopMatMatrixLayout.RowMajor>(fQ, (tile * 16) * QS8 + kk * 2, QS8);
#if PARTS > 1
                MA aL = MA.Load<CoopMatMatrixLayout.RowMajor>(fQ, (CH + tile * 16) * QS8 + kk * 2, QS8);
#endif
                MMA_PARTS(acc, cor, aH, aL, bSH[kk], bSL[kk]);
            }
            MMA_DONE(acc, cor);
            [ForceUnroll]
            for (uint e = 0; e < 8; e++)
            {
                uint t = tile * 16 + lg + 8 * (e >> 2), j = 2 * lc + (e & 1) + 8 * ((e >> 1) & 1);
                if (t < nv) p.o[uint64_t(row0 + t) * (HV * DV) + col + j] = ov[tile][e] + SCALE * exp(pre + fG[lh * CH + t]) * acc[e];
            }
        }
#else
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll]
        for (uint tile = 0; tile < 4; tile++)
        {
            if (tile * 16 >= nv) continue;   // uniform
            // The tile's outputs (lane: row r of 8 values), read before the products so that the latency overlaps them.
            float ov[8];
            [ForceUnroll]
            for (uint m = 0; m < 8; m++)
            {
                uint qq = lane + 32 * m, t = tile * 16 + qq / 16;
                ov[m] = t < nv ? p.o[uint64_t(row0 + t) * (HV * DV) + col + qq % 16] : 0.0;
            }
            MC acc = MC(0.0), cor = MC(0.0);
            [ForceUnroll]
            for (uint kk = 0; kk < RB; kk++)
            {
                MA aH = MA.Load<CoopMatMatrixLayout.RowMajor>(fQ, (tile * 16) * QS8 + kk * 2, QS8);
#if PARTS > 1
                MA aL = MA.Load<CoopMatMatrixLayout.RowMajor>(fQ, (CH + tile * 16) * QS8 + kk * 2, QS8);
#endif
                MMA_PARTS(acc, cor, aH, aL, bSH[kk], bSL[kk]);
            }
            MMA_DONE(acc, cor);
            acc.Store<CoopMatMatrixLayout.RowMajor>(fXs, sg * 256, 16);
            GroupMemoryBarrierWithGroupSync();
            [ForceUnroll]
            for (uint m = 0; m < 8; m++)
            {
                uint qq = lane + 32 * m, t = tile * 16 + qq / 16;
                if (t < nv) p.o[uint64_t(row0 + t) * (HV * DV) + col + qq % 16] = ov[m] + SCALE * exp(pre + fG[lh * CH + t]) * fXs[sg * 256 + qq];
            }
            GroupMemoryBarrierWithGroupSync();
        }
#endif
        pre += fG[lh * CH + CH - 1];
        GroupMemoryBarrierWithGroupSync();   // fQ and fG are rewritten by the next chunk
    }
}
#endif
