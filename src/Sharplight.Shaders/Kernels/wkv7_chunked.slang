// Chunked form of the RWKV-7 recurrence (Wkv7, see wkv.slang) for prefill, in f32. Per head, with the state S [N (value i), N (key j)]:
//   u_t = S_{t-1} a_t,   S_t = S_{t-1} diag(w_t) + u_t b_t^T + v_t k_t^T,   y_t = S_t r_t
// Tokens are cut into chunks of CH = 32 rows that never straddle a sequence run. Within a chunk, with the per-channel cumulative
// log decay G_t = sum_{s <= t} log w_s (chunk-local, inclusive, G_0 = 0), Gamma_t = exp(G_t) and S0 the state at the chunk start:
//   S_t = S0 diag(Gamma_t) + sum_{s <= t} (v_s k_s^T + u_s b_s^T) diag(Gamma_t / Gamma_s)
// In row form (rows = tokens of the chunk; A~ = a (.) Gamma_{t-1}, R~ = r (.) Gamma_t, K- = k (.) Gamma_L / Gamma_s, B- likewise):
//   Ab[t,s] = sum_j a_tj b_sj exp(G_{t-1,j} - G_sj) (s < t),  Ak likewise with k,   Pb[t,s] = sum_j r_tj b_sj exp(G_tj - G_sj) (s <= t),  Pk
//   U = A~ S0^T + Ak V + Ab U   =>   U = W S0^T + Uv,   W = (I - Ab)^-1 A~,   Uv = (I - Ab)^-1 Ak V
//   Y = R~ S0^T + Pk V + Pb U  =  Qe S0^T + Yv,   Qe = R~ + Pb W,   Yv = Pk V + Pb Uv
//   S_L^T = diag(Gamma_L) S0^T + K-^T V + B-^T U  =  Ac S0^T + Hc,   Ac = diag(Gamma_L) + B-^T W,   Hc = K-^T V + B-^T Uv
// Everything but the two products with S0 is independent of the state, so three launches:
//   wkv7_chunk_prep  per (head, chunk, run), all chunks in parallel: Qe (scratch, by token row), Yv (into y), Ac | Hc (scratch, by chunk slot).
//                    The intra-chunk matrices take exp(G_x - G_s) per element (every exponent <= 0), so no factor overflows whatever the
//                    decay (FLA's decay-scaled k / q factorization would need 16-row sub-chunks for that); the solve is a forward
//                    substitution, one column per thread in registers.
//   wkv7_chunk_scan  per (head, BV value channels, run), sequential over the run's chunks: S0^T <- Ac S0^T + Hc; each chunk's S0^T replaces
//                    the Hc block it has read (Hc is not needed any more), so the slot then holds Ac | S0^T.
//   wkv7_chunk_out   per (head, chunk, run), all chunks in parallel: y += Qe S0^T.
// log w is clamped at LW_MIN (-60: a decay below e^-60 per row counts as e^-60), which keeps G - G' free of cancellation at any decay.
// Scratch: qe float [SROWS][H][N]; ac float [slots][H][SLOT]: B-^T W [N][N] row-major (Ac without its diagonal), Hc in column blocks
// [N / BV][N][BV] (the scan workgroup of a block reads and overwrites only its own, coalesced), Gamma_L [N]. Chunk slots: chunk c of run z is slot
// base(z) + c, base(z) = the chunks of the runs before z (runs below CHUNK_MIN rows have none).
// STATE_FMT (state16.slang): a 16-bit state is rounded after every chunk (the token kernel rounds after every row).
// MULTI_SEQ: runs [U, 4] (slot, first row, row count, first position), grid z = run, state [S, H, N, N]; runs below CHUNK_MIN rows are left
// to the token kernel (SEQ_MAX_ROWS there). SNAPSHOT: snapshots [U, 2] i32 (k, row): a run with k > 0 starts with a chunk of k mod CH rows
// (when not 0), so that a chunk ends after its row k; the scan stores the state there into state row `row` as well.
// Macros: H, N (64), BV (value channels per scan workgroup: 8 or 16), SROWS, MULTI_SEQ, CHUNK_MIN, SNAPSHOT, STATE_FMT. Needs 32-wide subgroups.
#include "state16.slang"

#define CH 32
#define NP (N + 1)          // padded row stride of the f32 tiles (rows read by different lanes hit different banks)
#define SLOT (2 * N * N + N)   // floats per (slot, head) of the ac scratch
#define LW_MIN -60.0
#ifndef MULTI_SEQ
#define MULTI_SEQ 0
#endif
#ifndef CHUNK_MIN
#define CHUNK_MIN 0
#endif
#ifndef SNAPSHOT
#define SNAPSHOT 0
#endif
#if N != 64
#error wkv7_chunked needs N == 64
#endif

struct Wkv7ChunkParams
{
    float* r;
    float* w;
    float* k;
    float* v;
    float* a;
    float* b;
    STATE_T* state;
    float* y;
    float* qe;
    float* ac;
#if MULTI_SEQ
    int* runs;
#endif
#if SNAPSHOT
    int* snaps;
#endif
    uint T;
};

// Rows the chunks of run z are shifted by: the first chunk has CH - shift rows, so that a chunk ends after the run's row k when it
// keeps a snapshot there (SNAPSHOT); 0 otherwise.
uint wkv_chunk_shift(Wkv7ChunkParams p, uint z)
{
#if SNAPSHOT
    int k = p.snaps[z * 2];
    return k > 0 ? (CH - uint(k) % CH) % CH : 0u;
#else
    return 0u;
#endif
}

// (slot, first row, row count, fresh) of run z.
int4 wkv_chunk_run(Wkv7ChunkParams p, uint z)
{
#if MULTI_SEQ
    return int4(p.runs[z * 4], p.runs[z * 4 + 1], p.runs[z * 4 + 2], p.runs[z * 4 + 3] == 0 ? 1 : 0);
#else
    return int4(0, 0, int(p.T), 0);
#endif
}

// First chunk slot of run z.
uint wkv_chunk_base(Wkv7ChunkParams p, uint z)
{
    uint base = 0;
#if MULTI_SEQ
    for (uint u = 0; u < z; u++)
    {
        uint n = uint(p.runs[u * 4 + 2]);
        if (n > 0 && n >= CHUNK_MIN) base += (n + wkv_chunk_shift(p, u) + CH - 1) / CH;
    }
#endif
    return base;
}

#ifdef KERNEL_WKV7_CHUNK_PREP
// ---------------------------------------------------------------------------------------------
// Workgroup (head h, chunk c of run z), 256 threads. Shared layout (floats, [CH][N] tiles of 2048 and [CH][CH] matrices of 1024), by step:
//   1     a, r, k, b, G at 2048, 4096, 6144, 8192, 10240 (rows XOR-swizzled, see RAW)
//   2     Ab, Ak at 0, 1024 (free space)          3   Pb, Pk at 2048, 3072 (over a, read by step 2 only)
//   4-7   V, W, Uv, K- at 4096, 6144, 8192, 10240 (over r, k, b, G); B- at 0 (over Ab and Ak, after the solves)
// 48 KB in all, two workgroups per multiprocessor.
#define NTH 256
#define MP CH
#define O_MAT (CH * MP)
#define O_V (4 * O_MAT)
#define O_W (O_V + CH * N)
#define O_U (O_W + CH * N)
#define O_K (O_U + CH * N)
#define O_A (2 * O_MAT)
#define O_R O_V
#define O_KR O_W
#define O_BR O_U
#define O_G O_K
#define SM_FLOATS (O_K + CH * N)
groupshared float sm[SM_FLOATS];
// Element (row t, channel j) of an input tile: channel bits 2-4 flipped by the row's 4-row block, so that the lanes of the intra-chunk
// products (4 channels x up to 8 row blocks) hit different banks and a row read by consecutive channels stays conflict-free.
#define RAW(t, j) ((t) * N + ((j) ^ ((((t) >> 2) & 7) << 2)))

// Lower 4x4 tile `idx` (0 .. 35) of the 32x32 intra-chunk matrices as (row block, column block); the upper ones (36 .. 63) follow.
uint2 wkv_tile(uint idx)
{
    if (idx < 36)
    {
        uint tb = 0;
        while ((tb + 1) * (tb + 2) / 2 <= idx) tb++;
        return uint2(tb, idx - tb * (tb + 1) / 2);
    }
    uint u = idx - 36, sb = 1;
    while (sb * (sb + 1) / 2 <= u) sb++;
    return uint2(u - sb * (sb - 1) / 2, sb);
}

[shader("compute")]
[numthreads(NTH, 1, 1)]
void wkv7_chunk_prep(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Wkv7ChunkParams p)
{
    uint h = gid.x, c = gid.y, tid = ltid.x;
    int4 run = wkv_chunk_run(p, gid.z);
    uint n = uint(run.z);
    uint shift = wkv_chunk_shift(p, gid.z);
    uint start = c == 0 ? 0u : c * CH - shift;
    if (n == 0 || n < CHUNK_MIN || start >= n) return;
    uint row0 = uint(run.y) + start;
    uint nv = min((c + 1) * CH - shift, n) - start;
    uint slot = wkv_chunk_base(p, gid.z) + c;

    // 1. a, r, k, b and log w of the chunk (rows past its end: zero inputs, no decay); G by a prefix sum per channel.
    for (uint e = tid; e < CH * N; e += NTH)
    {
        uint t = e / N, j = e % N, o = RAW(t, j);
        bool live = t < nv;
        uint64_t at = (uint64_t(row0 + t) * H + h) * N + j;
        sm[O_A + o] = live ? p.a[at] : 0.0;
        sm[O_R + o] = live ? p.r[at] : 0.0;
        sm[O_KR + o] = live ? p.k[at] : 0.0;
        sm[O_BR + o] = live ? p.b[at] : 0.0;
        sm[O_G + o] = live ? max(log(p.w[at]), LW_MIN) : 0.0;
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid < N)
    {
        float g = 0.0;
        for (uint t = 0; t < CH; t++)
        {
            g += sm[O_G + RAW(t, tid)];
            sm[O_G + RAW(t, tid)] = g;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Intra-chunk matrices: lane group of 4 (lanes 4 x + jr) per 4x4 tile, lane jr summing the channels j = 4 jj + jr; Ab / Ak in step 2,
    // Pb / Pk in step 3 (32 accumulators each). Tile entries above the diagonal (whose exponents may be positive) are discarded by the
    // selects. Thread (part = tid / N, column jc) later holds one decay-scaled column.
    uint tile = tid / 4, jr = tid % 4;
    uint2 tbs = wkv_tile(tile);
    uint t0 = tbs.x * 4, s0 = tbs.y * 4;
    uint part = tid / N, jc = tid % N;
    bool tiled = tid < 160;   // the warps holding the lower tiles (0 .. 35) and a few upper ones
    float m0[16], m1[16];

    // 2. Ab, Ak; A~ = a (.) Gamma_{t-1} (part 1) into registers.
    [ForceUnroll]
    for (uint e = 0; e < 16; e++)
    {
        m0[e] = 0.0;
        m1[e] = 0.0;
    }
    if (tiled)
    {
        for (uint jj = 0; jj < N / 4; jj++)
        {
            uint j = 4 * jj + jr;
            float gx[4], at[4], gs[4], ks[4], bs[4];
            [ForceUnroll]
            for (uint q = 0; q < 4; q++)
            {
                gx[q] = t0 + q > 0 ? sm[O_G + RAW(t0 + q - 1, j)] : 0.0;
                at[q] = sm[O_A + RAW(t0 + q, j)];
                gs[q] = sm[O_G + RAW(s0 + q, j)];
                ks[q] = sm[O_KR + RAW(s0 + q, j)];
                bs[q] = sm[O_BR + RAW(s0 + q, j)];
            }
            [ForceUnroll]
            for (uint qt = 0; qt < 4; qt++)
            {
                [ForceUnroll]
                for (uint qs = 0; qs < 4; qs++)
                {
                    float ae = at[qt] * exp(gx[qt] - gs[qs]);
                    m0[qt * 4 + qs] += ae * bs[qs];
                    m1[qt * 4 + qs] += ae * ks[qs];
                }
            }
        }
    }
    float xv[CH];
    if (part == 1)
    {
        [ForceUnroll]
        for (uint t = 0; t < CH; t++) xv[t] = sm[O_A + RAW(t, jc)] * (t > 0 ? exp(sm[O_G + RAW(t - 1, jc)]) : 1.0);
    }
    [ForceUnroll]
    for (uint e = 0; e < 16; e++)
    {
        uint t = t0 + e / 4, s = s0 + e % 4;
        [ForceUnroll]
        for (uint off = 1; off < 4; off <<= 1)
        {
            m0[e] += WaveReadLaneAt(m0[e], WaveGetLaneIndex() ^ off);
            m1[e] += WaveReadLaneAt(m1[e], WaveGetLaneIndex() ^ off);
        }
        if (jr == 0)
        {
            uint o = t * MP + s;
            sm[o] = s < t ? m0[e] : 0.0;
            sm[O_MAT + o] = s < t ? m1[e] : 0.0;
        }
    }
    GroupMemoryBarrierWithGroupSync();   // a is read for the last time

    // 3. Pb, Pk (over a).
    [ForceUnroll]
    for (uint e = 0; e < 16; e++)
    {
        m0[e] = 0.0;
        m1[e] = 0.0;
    }
    if (tiled)
    {
        for (uint jj = 0; jj < N / 4; jj++)
        {
            uint j = 4 * jj + jr;
            float gt[4], rt[4], gs[4], ks[4], bs[4];
            [ForceUnroll]
            for (uint q = 0; q < 4; q++)
            {
                gt[q] = sm[O_G + RAW(t0 + q, j)];
                rt[q] = sm[O_R + RAW(t0 + q, j)];
                gs[q] = sm[O_G + RAW(s0 + q, j)];
                ks[q] = sm[O_KR + RAW(s0 + q, j)];
                bs[q] = sm[O_BR + RAW(s0 + q, j)];
            }
            [ForceUnroll]
            for (uint qt = 0; qt < 4; qt++)
            {
                [ForceUnroll]
                for (uint qs = 0; qs < 4; qs++)
                {
                    float re = rt[qt] * exp(gt[qt] - gs[qs]);
                    m0[qt * 4 + qs] += re * bs[qs];
                    m1[qt * 4 + qs] += re * ks[qs];
                }
            }
        }
    }
    [ForceUnroll]
    for (uint e = 0; e < 16; e++)
    {
        uint t = t0 + e / 4, s = s0 + e % 4;
        [ForceUnroll]
        for (uint off = 1; off < 4; off <<= 1)
        {
            m0[e] += WaveReadLaneAt(m0[e], WaveGetLaneIndex() ^ off);
            m1[e] += WaveReadLaneAt(m1[e], WaveGetLaneIndex() ^ off);
        }
        if (jr == 0)
        {
            uint o = t * MP + s;
            sm[2 * O_MAT + o] = s <= t ? m0[e] : 0.0;
            sm[3 * O_MAT + o] = s <= t ? m1[e] : 0.0;
        }
    }

    // 4. Decay-scaled columns: R~ = r (.) Gamma_t (part 0) into the Qe scratch (completed in place by step 4b), K- / B- = k / b (.)
    // Gamma_L / Gamma_t (parts 2, 3) into registers; Gamma_L into the slot. Then V, A~ (the right-hand side of the W solve) and K-
    // into their tiles (over r, k and G).
    float gl = sm[O_G + RAW(CH - 1, jc)];
    if (part != 1)
    {
        [ForceUnroll]
        for (uint t = 0; t < CH; t++)
        {
            float g = sm[O_G + RAW(t, jc)];
            if (part == 0)
            {
                if (t < nv) p.qe[(uint64_t(row0 + t) * H + h) * N + jc] = sm[O_R + RAW(t, jc)] * exp(g);
            }
            else
            {
                xv[t] = sm[(part == 2 ? O_KR : O_BR) + RAW(t, jc)] * exp(gl - g);
            }
        }
    }
    if (part == 0) p.ac[(uint64_t(slot) * H + h) * SLOT + 2 * N * N + jc] = exp(gl);
    GroupMemoryBarrierWithGroupSync();
    for (uint e = tid; e < CH * N; e += NTH)
    {
        uint t = e / N, j = e % N;
        sm[O_V + t * N + j] = t < nv ? p.v[(uint64_t(row0 + t) * H + h) * N + j] : 0.0;
    }
    if (part == 1 || part == 2)
    {
        [ForceUnroll]
        for (uint t = 0; t < CH; t++) sm[(part == 1 ? O_W : O_K) + t * N + jc] = xv[t];
    }
    GroupMemoryBarrierWithGroupSync();

    // 4a. (I - Ab) W = A~ (part 1, column jc, forward substitution in place); Ak V (part 2) into the Uv tile. Dot products of row t of an
    // intra-chunk matrix (at m) with column jc of a tile (at x) over s < sEnd, four independent sums.
#define ROW_DOT(res, m, x, t, sEnd)                                                                                   \
    {                                                                                                                 \
        float d0_ = 0.0, d1_ = 0.0, d2_ = 0.0, d3_ = 0.0;                                                             \
        uint s_ = 0;                                                                                                  \
        for (; s_ + 4 <= (sEnd); s_ += 4)                                                                             \
        {                                                                                                             \
            d0_ += sm[(m) + (t) * MP + s_] * sm[(x) + s_ * N + jc];                                                   \
            d1_ += sm[(m) + (t) * MP + s_ + 1] * sm[(x) + (s_ + 1) * N + jc];                                         \
            d2_ += sm[(m) + (t) * MP + s_ + 2] * sm[(x) + (s_ + 2) * N + jc];                                         \
            d3_ += sm[(m) + (t) * MP + s_ + 3] * sm[(x) + (s_ + 3) * N + jc];                                         \
        }                                                                                                             \
        for (; s_ < (sEnd); s_++) d0_ += sm[(m) + (t) * MP + s_] * sm[(x) + s_ * N + jc];                             \
        res = (d0_ + d1_) + (d2_ + d3_);                                                                              \
    }
    if (part == 1)
    {
        for (uint t = 1; t < CH; t++)
        {
            float d;
            ROW_DOT(d, 0, O_W, t, t)
            sm[O_W + t * N + jc] += d;
        }
    }
    else if (part == 2)
    {
        for (uint t = 0; t < CH; t++)
        {
            float d;
            ROW_DOT(d, O_MAT, O_V, t, t)
            sm[O_U + t * N + jc] = d;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // 4b. Uv = (I - Ab)^-1 (Ak V) (part 3, column jc, in place); Qe += Pb W (part 0, column jc, in the scratch).
    if (part == 3)
    {
        for (uint t = 1; t < CH; t++)
        {
            float d;
            ROW_DOT(d, 0, O_U, t, t)
            sm[O_U + t * N + jc] += d;
        }
    }
    else if (part == 0)
    {
        for (uint t = 0; t < nv; t++)
        {
            float d;
            ROW_DOT(d, 2 * O_MAT, O_W, t, t + 1)
            p.qe[(uint64_t(row0 + t) * H + h) * N + jc] += d;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // B- over Ab and Ak (not needed any more).
    if (part == 3)
    {
        [ForceUnroll]
        for (uint t = 0; t < CH; t++) sm[t * N + jc] = xv[t];
    }

    // 5. Yv = Pk V + Pb Uv (into y), column jc; the rows split over the four parts by cost (row t takes 2 (t + 1) products).
    {
        uint tBeg = part == 0 ? 0u : part == 1 ? 16u : part == 2 ? 23u : 28u;
        uint tEnd = min(nv, part == 0 ? 16u : part == 1 ? 23u : part == 2 ? 28u : 32u);
        for (uint t = tBeg; t < tEnd; t++)
        {
            float d0, d1;
            ROW_DOT(d0, 3 * O_MAT, O_V, t, t + 1)
            ROW_DOT(d1, 2 * O_MAT, O_U, t, t + 1)
            p.y[(uint64_t(row0 + t) * H + h) * N + jc] = d0 + d1;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // 7. B-^T W (columns l, l + 32), Hc = K-^T V + B-^T Uv (columns l, l + 32 of Hc): warp w owns rows 8 w .. 8 w + 7,
    // lane l the columns (stores of a warp are 32 consecutive floats).
    uint wr = (tid / 32) * 8, l = tid % 32;
    float aA[16], aH[16];
    [ForceUnroll]
    for (uint e = 0; e < 16; e++)
    {
        uint row = wr + e / 2, col = l + 32 * (e % 2);
        aA[e] = 0.0;
        aH[e] = 0.0;
    }
    for (uint t = 0; t < CH; t++)
    {
        float xk[8], xb[8];
        [ForceUnroll]
        for (uint q = 0; q < 8; q++)
        {
            xk[q] = sm[O_K + t * N + wr + q];
            xb[q] = sm[t * N + wr + q];
        }
        float yw0 = sm[O_W + t * N + l], yw1 = sm[O_W + t * N + l + 32];
        float yv0 = sm[O_V + t * N + l], yv1 = sm[O_V + t * N + l + 32];
        float yu0 = sm[O_U + t * N + l], yu1 = sm[O_U + t * N + l + 32];
        [ForceUnroll]
        for (uint q = 0; q < 8; q++)
        {
            aA[2 * q] += xb[q] * yw0;
            aA[2 * q + 1] += xb[q] * yw1;
            aH[2 * q] += xk[q] * yv0 + xb[q] * yu0;
            aH[2 * q + 1] += xk[q] * yv1 + xb[q] * yu1;
        }
    }
    float* dst = p.ac + (uint64_t(slot) * H + h) * SLOT;
    [ForceUnroll]
    for (uint e = 0; e < 16; e++)
    {
        uint row = wr + e / 2, col = l + 32 * (e % 2);
        dst[row * N + col] = aA[e];
        dst[N * N + (col / BV) * (N * BV) + row * BV + col % BV] = aH[e];
    }
}
#endif

#ifdef KERNEL_WKV7_CHUNK_SCAN
// ---------------------------------------------------------------------------------------------
// Workgroup (head h, value channels [j0, j0 + BV), run z), N * BV / 4 threads: thread (row i = tid % N, column group cg = tid / N)
// computes four columns of row i of S^T. Per chunk, Ac is staged in shared memory with coalesced loads (the next chunk's while the
// current one is computed) and read back as float4 rows (padded to 68 floats: conflict-free); S0^T [N][BV] sits in shared memory as
// float4 (one broadcast load per four products).
#define NTS (N * BV / 4)
#define BV4 (BV / 4)
#define AS4 (N / 4 + 1)               // Ac row stride in float4
#define A_PER (N * N / 4 / NTS)       // float4 of Ac per thread
groupshared float4 cS[N * BV4];
groupshared float4 cA[N * AS4];

// Stores S0^T (cS) into the state rows at dst (S[j0 + c][k] at dst[c * N + k]).
#define STORE_STATE(dst)                                                                                              \
    {                                                                                                                 \
        for (uint e_ = tid; e_ < N * BV; e_ += NTS)                                                                   \
        {                                                                                                             \
            uint k_ = e_ % N, c_ = e_ / N;                                                                            \
            (dst)[c_ * N + k_] = state_store(cS[k_ * BV4 + c_ / 4][c_ % 4]);                                          \
        }                                                                                                             \
    }

// Loads Ac of slot `slot_` (A_PER float4 per thread, coalesced) and this thread's four Hc values.
#define LOAD_AC(slot_)                                                                                                \
    {                                                                                                                 \
        float* base_ = p.ac + (uint64_t(slot_) * H + h) * SLOT;                                                       \
        [ForceUnroll]                                                                                                 \
        for (uint m_ = 0; m_ < A_PER; m_++)                                                                           \
        {                                                                                                             \
            float* q_ = base_ + 4 * (tid + m_ * NTS);                                                                 \
            nA[m_] = float4(q_[0], q_[1], q_[2], q_[3]);                                                              \
        }                                                                                                             \
        float* h_ = base_ + N * N + gid.y * (N * BV) + i * BV + 4 * cg;                                               \
        nH = float4(h_[0], h_[1], h_[2], h_[3]);                                                                      \
        nG = base_[2 * N * N + i];                                                                                    \
    }

[shader("compute")]
[numthreads(NTS, 1, 1)]
void wkv7_chunk_scan(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Wkv7ChunkParams p)
{
    uint h = gid.x, j0 = gid.y * BV, tid = ltid.x;
    int4 run = wkv_chunk_run(p, gid.z);
    uint n = uint(run.z);
    if (n == 0 || n < CHUNK_MIN) return;
    bool fresh = run.w != 0;
    STATE_T* st = p.state + ((uint64_t(run.x) * H + h) * N + j0) * N;
    for (uint e = tid; e < N * BV; e += NTS)
    {
        uint k = e % N, cc = e / N;
        cS[k * BV4 + cc / 4][cc % 4] = fresh ? 0.0 : state_load(st[cc * N + k]);
    }
#if SNAPSHOT
    uint snapK = uint(max(p.snaps[gid.z * 2], 0));
    STATE_T* snapSt = p.state + ((uint64_t(p.snaps[gid.z * 2 + 1]) * H + h) * N + j0) * N;
#endif

    uint i = tid % N, cg = tid / N;
    uint slot = wkv_chunk_base(p, gid.z);
    uint c0 = 0, c1 = min(n, CH - wkv_chunk_shift(p, gid.z));
    float4 nA[A_PER], nH;
    float nG;
    LOAD_AC(slot)
    while (c0 < n)
    {
        [ForceUnroll]
        for (uint m = 0; m < A_PER; m++)
        {
            uint e = tid + m * NTS;
            cA[(e / (N / 4)) * AS4 + e % (N / 4)] = nA[m];
        }
        float4 s = nH;
        float gamma = nG;
        GroupMemoryBarrierWithGroupSync();
        uint c2 = min(n, c1 + CH);
        if (c1 < n) LOAD_AC(slot + 1)

        // S_L^T = (diag(Gamma_L) + B-^T W) S0^T + Hc (row i, columns 4 cg ..); S0^T replaces the Hc columns (for wkv7_chunk_out).
        float4 s0 = cS[i * BV4 + cg];
        s += gamma * s0;
        [ForceUnroll]
        for (uint k4 = 0; k4 < N / 4; k4++)
        {
            float4 a = cA[i * AS4 + k4];
            s += a.x * cS[(4 * k4) * BV4 + cg];
            s += a.y * cS[(4 * k4 + 1) * BV4 + cg];
            s += a.z * cS[(4 * k4 + 2) * BV4 + cg];
            s += a.w * cS[(4 * k4 + 3) * BV4 + cg];
        }
        float* row = p.ac + (uint64_t(slot) * H + h) * SLOT + N * N + gid.y * (N * BV) + i * BV + 4 * cg;
        row[0] = s0.x;
        row[1] = s0.y;
        row[2] = s0.z;
        row[3] = s0.w;
        GroupMemoryBarrierWithGroupSync();
        cS[i * BV4 + cg] = float4(state_round(s.x), state_round(s.y), state_round(s.z), state_round(s.w));
        GroupMemoryBarrierWithGroupSync();
#if SNAPSHOT
        if (c1 == snapK)
        {
            STORE_STATE(snapSt)
        }
#endif
        c0 = c1;
        c1 = c2;
        slot++;
    }
    STORE_STATE(st)
}
#endif

#ifdef KERNEL_WKV7_CHUNK_OUT
// ---------------------------------------------------------------------------------------------
// Workgroup (head h, chunk c of run z), 256 threads: y[t] += Qe[t] S0^T for the chunk's rows; thread (row t = tid / 8, columns 8 (tid % 8) ..).
#define NTO 256
groupshared float4 oS[N * N / 4];
groupshared float oQ[CH * NP];

[shader("compute")]
[numthreads(NTO, 1, 1)]
void wkv7_chunk_out(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Wkv7ChunkParams p)
{
    uint h = gid.x, c = gid.y, tid = ltid.x;
    int4 run = wkv_chunk_run(p, gid.z);
    uint n = uint(run.z);
    uint shift = wkv_chunk_shift(p, gid.z);
    uint start = c == 0 ? 0u : c * CH - shift;
    if (n == 0 || n < CHUNK_MIN || start >= n) return;
    uint row0 = uint(run.y) + start;
    uint nv = min((c + 1) * CH - shift, n) - start;
    uint slot = wkv_chunk_base(p, gid.z) + c;
    // S0^T [N][N] from the Hc blocks [N / BV][N][BV].
    float* sp = p.ac + (uint64_t(slot) * H + h) * SLOT + N * N;
    for (uint e = tid; e < N * N / 4; e += NTO)
    {
        uint k = e / (N / 4), c4 = e % (N / 4), col = 4 * c4;
        float* q = sp + (col / BV) * (N * BV) + k * BV + col % BV;
        oS[e] = float4(q[0], q[1], q[2], q[3]);
    }
    for (uint e = tid; e < CH * N; e += NTO)
    {
        uint t = e / N, k = e % N;
        oQ[t * NP + k] = t < nv ? p.qe[(uint64_t(row0 + t) * H + h) * N + k] : 0.0;
    }
    GroupMemoryBarrierWithGroupSync();
    uint t = tid / 8, cb = tid % 8;
    float4 y0 = float4(0.0), y1 = float4(0.0);
    for (uint k = 0; k < N; k++)
    {
        float x = oQ[t * NP + k];
        y0 += x * oS[k * (N / 4) + 2 * cb];
        y1 += x * oS[k * (N / 4) + 2 * cb + 1];
    }
    if (t < nv)
    {
        float* yp = p.y + (uint64_t(row0 + t) * H + h) * N + 8 * cb;
        yp[0] += y0.x;
        yp[1] += y0.y;
        yp[2] += y0.z;
        yp[3] += y0.w;
        yp[4] += y1.x;
        yp[5] += y1.y;
        yp[6] += y1.z;
        yp[7] += y1.w;
    }
}
#endif
