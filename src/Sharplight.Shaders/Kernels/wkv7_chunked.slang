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
//                    decay (FLA's decay-scaled k / q factorization would need 16-row sub-chunks for that); (I - Ab)^-1 comes from a forward
//                    substitution in one warp (a column per lane, in registers), W and Uv are products with it on all threads.
//   wkv7_chunk_scan  per (head, BV value channels, run), sequential over the run's chunks: S0^T <- Ac S0^T + Hc; each chunk's S0^T replaces
//                    the Hc block it has read (Hc is not needed any more), so the slot then holds Ac | S0^T.
//   wkv7_chunk_out   per (head, chunk, run), all chunks in parallel: y += Qe S0^T.
// log w is clamped at LW_MIN (-60: a decay below e^-60 per row counts as e^-60), which keeps G - G' free of cancellation at any decay.
// Scratch: qe float [SROWS][H][N]; ac float [slots][H][SLOT]: B-^T W [N][N] row-major (Ac without its diagonal), Hc in column blocks
// [N / BV][N][BV] (the scan workgroup of a block reads and overwrites only its own, coalesced), Gamma_L [N]. Chunk slots: chunk c of run z is slot
// base(z) + c, base(z) = the chunks of the runs before z (runs below CHUNK_MIN rows have none).
// STATE_FMT (state16.slang): a 16-bit state is rounded after every chunk (the token kernel rounds after every row).
// MULTI_SEQ: runs [U, 4] (slot, first row, row count, first position), grid z = run, state [S, H, N, N]; runs below CHUNK_MIN rows are left
// to the token kernel (SEQ_MAX_ROWS there). SNAPSHOT: snapshots [U, 4] i32 (k1, row1, k2, row2): a run with k1 > 0 starts with a chunk of
// k1 mod CH rows (when not 0), so that a chunk ends after its row k1, and the chunk across k2 > 0 ends there (the chunks after it start
// there, wkv_chunk_bounds); the scan stores the state at both into state rows row1 / row2 as well.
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

// The snapshot rows (k1, k2) of run z (SNAPSHOT; 0 for none, k1 < k2): chunks end after both.
uint2 wkv_chunk_snaps(Wkv7ChunkParams p, uint z)
{
#if SNAPSHOT
    return uint2(uint(max(p.snaps[z * 4], 0)), uint(max(p.snaps[z * 4 + 2], 0)));
#else
    return uint2(0u, 0u);
#endif
}

// Rows the chunks of a run are shifted by: the first chunk has CH - shift rows, so that a chunk ends after the run's row k1 when it
// keeps a snapshot there; 0 otherwise.
uint wkv_chunk_shift(uint2 ks)
{
    return ks.x > 0 ? (CH - ks.x % CH) % CH : 0u;
}

// Chunks of a run before its snapshot row k2 (the last one ends there), or all of them without one.
uint wkv_chunks_before(uint2 ks, uint n)
{
    return ks.y > 0 ? (ks.y + wkv_chunk_shift(ks) + CH - 1) / CH : (n + wkv_chunk_shift(ks) + CH - 1) / CH;
}

// Rows [start, end) of chunk c of a run (n rows; start >= n: no such chunk): before k2 chunk c covers [c CH - shift,
// (c + 1) CH - shift) (the first one from row 0), the one across k2 ends there, and the chunks after it start at k2 + i CH.
uint2 wkv_chunk_bounds(uint2 ks, uint c, uint n)
{
    uint shift = wkv_chunk_shift(ks);
    uint m2 = ks.y > 0 ? wkv_chunks_before(ks, n) : 0xFFFFFFFFu;
    if (c >= m2)
    {
        uint s = ks.y + (c - m2) * CH;
        return uint2(s, min(n, s + CH));
    }
    return uint2(c == 0 ? 0u : c * CH - shift, min(min(n, (c + 1) * CH - shift), ks.y > 0 ? ks.y : n));
}

// Chunks of a run of n rows (wkv_chunk_bounds).
uint wkv_chunk_count(uint2 ks, uint n)
{
    return ks.y > 0 ? wkv_chunks_before(ks, n) + (n - ks.y + CH - 1) / CH : wkv_chunks_before(ks, n);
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
        if (n > 0 && n >= CHUNK_MIN) base += wkv_chunk_count(wkv_chunk_snaps(p, u), n);
    }
#endif
    return base;
}

#ifdef KERNEL_WKV7_CHUNK_PREP
// ---------------------------------------------------------------------------------------------
// Workgroup (head h, chunk c of run z), 256 threads; every step but the inverse runs on all of them. Shared memory in units of 1024 floats
// (a [CH][CH] matrix takes one, a [CH][N] tile two), by step:
//   1-3  0 Ab, 1 Ak; 2-3 a (RAW), then Pb, Pk (step 3); 4-5 r, 6-7 k, 8-9 b, 10-11 G (RAW); 0 also holds the prefix sums of step 1
//   4    4-5 A~, 6-7 V (plain rows)          5   8 Inv = (I - Ab)^-1 (warp 0), 10-11 X = Ak V (warps 4-7)
//   6    W = Inv A~ over A~, Uv = Inv X over X          7   Qe, Yv out; 8-9 K-, 0-1 B-          8   B-^T W, Hc out
// 48 KB in all, two workgroups per multiprocessor. The matrices are stored whole (zeros above the diagonal), so the products of steps 5-7
// run over full 4- / 8-row blocks of s. Thread (warp rg = tid / 32, lane l) owns rows rg + 8 i (i < 4), columns l and l + 32 of every
// [CH][N] operand it keeps in registers (A~, R~, K-, B-, W, Uv; register tiles that reuse each shared load 2-4 times, rows balanced
// over the triangular sums); in step 1 thread (seg = tid / N, jc = tid % N) loads rows 8 seg .. 8 seg + 7 of channel jc.
#define NTH 256
#define MP CH
#define UNIT (CH * CH)
#define O_AB 0
#define O_AK UNIT
#define O_A (2 * UNIT)
#define O_PB (2 * UNIT)
#define O_PK (3 * UNIT)
#define O_R (4 * UNIT)
#define O_KR (6 * UNIT)
#define O_BR (8 * UNIT)
#define O_G (10 * UNIT)
#define O_AT (4 * UNIT)
#define O_V (6 * UNIT)
#define O_INV (8 * UNIT)
#define O_X (10 * UNIT)
#define O_KM (8 * UNIT)
#define O_BM 0
#define SM_FLOATS (12 * UNIT)
#define OWN 4   // own rows per thread (rg + 8 i), each in columns l and l + 32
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
    uint2 bounds = wkv_chunk_bounds(wkv_chunk_snaps(p, gid.z), c, n);
    uint start = bounds.x;
    if (n == 0 || n < CHUNK_MIN || start >= n) return;
    uint row0 = uint(run.y) + start;
    uint nv = bounds.y - start;
    uint slot = wkv_chunk_base(p, gid.z) + c;
    uint seg = tid / N, jc = tid % N;
    uint rg = tid / 32, l = tid % 32;

    // 1. a, r, k, b and log w of rows 8 seg .. of channel jc (rows past the chunk's end: zero inputs, no decay); G by a prefix sum per
    // channel, in registers within the 8 rows, then over the segments.
    float lw[8];
    [ForceUnroll]
    for (uint i = 0; i < 8; i++)
    {
        uint t = 8 * seg + i, o = RAW(t, jc);
        bool live = t < nv;
        uint64_t at = (uint64_t(row0 + t) * H + h) * N + jc;
        sm[O_A + o] = live ? p.a[at] : 0.0;
        sm[O_R + o] = live ? p.r[at] : 0.0;
        sm[O_KR + o] = live ? p.k[at] : 0.0;
        sm[O_BR + o] = live ? p.b[at] : 0.0;
        lw[i] = live ? max(log(p.w[at]), LW_MIN) : 0.0;
        if (i > 0) lw[i] += lw[i - 1];
    }
    sm[O_AB + tid] = lw[7];
    GroupMemoryBarrierWithGroupSync();
    {
        float off = 0.0;
        for (uint s = 0; s < seg; s++) off += sm[O_AB + s * N + jc];
        [ForceUnroll]
        for (uint i = 0; i < 8; i++) sm[O_G + RAW(8 * seg + i, jc)] = lw[i] + off;
    }
    GroupMemoryBarrierWithGroupSync();

    // Intra-chunk matrices: lane group of 4 (lanes 4 x + jr) per 4x4 tile, lane jr summing the channels j = 4 jj + jr; Ab / Ak in step 2,
    // Pb / Pk in step 3 (32 accumulators each). Tile entries above the diagonal (whose exponents may be positive) are discarded by the
    // selects (and the upper tiles, which no lane sums, come out as zeros).
    uint tile = tid / 4, jr = tid % 4;
    uint2 tbs = wkv_tile(tile);
    uint t0 = tbs.x * 4, s0 = tbs.y * 4;
    bool tiled = tid < 160;   // the warps holding the lower tiles (0 .. 35) and a few upper ones
    float m0[16], m1[16];

    // 2. Ab, Ak; A~ = a (.) Gamma_{t-1} of the own rows into registers.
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
    float xa[2 * OWN];
    [ForceUnroll]
    for (uint e = 0; e < 2 * OWN; e++)
    {
        uint t = rg + 8 * (e / 2), j = l + 32 * (e % 2);
        xa[e] = sm[O_A + RAW(t, j)] * (t > 0 ? exp(sm[O_G + RAW(t - 1, j)]) : 1.0);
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
            sm[O_AB + o] = s < t ? m0[e] : 0.0;
            sm[O_AK + o] = s < t ? m1[e] : 0.0;
        }
    }
    GroupMemoryBarrierWithGroupSync();   // a is read for the last time

    // 3. Pb, Pk (over a); R~ = r (.) Gamma_t, K- / B- = k / b (.) Gamma_L / Gamma_t of the own rows into registers; Gamma_L into the slot.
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
    float xr[2 * OWN], xk[2 * OWN], xb[2 * OWN];
    [ForceUnroll]
    for (uint e = 0; e < 2 * OWN; e++)
    {
        uint t = rg + 8 * (e / 2), j = l + 32 * (e % 2);
        float g = sm[O_G + RAW(t, j)];
        float dl = exp(sm[O_G + RAW(CH - 1, j)] - g);
        xr[e] = sm[O_R + RAW(t, j)] * exp(g);
        xk[e] = sm[O_KR + RAW(t, j)] * dl;
        xb[e] = sm[O_BR + RAW(t, j)] * dl;
    }
    if (seg == 0) p.ac[(uint64_t(slot) * H + h) * SLOT + 2 * N * N + jc] = exp(sm[O_G + RAW(CH - 1, jc)]);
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
            sm[O_PB + o] = s <= t ? m0[e] : 0.0;
            sm[O_PK + o] = s <= t ? m1[e] : 0.0;
        }
    }
    GroupMemoryBarrierWithGroupSync();   // r, k, b and G are read for the last time

    // 4. A~ and V as plain rows (over r and k).
    [ForceUnroll]
    for (uint e = 0; e < 2 * OWN; e++)
    {
        uint t = rg + 8 * (e / 2), j = l + 32 * (e % 2);
        sm[O_AT + t * N + j] = xa[e];
        sm[O_V + t * N + j] = t < nv ? p.v[(uint64_t(row0 + t) * H + h) * N + j] : 0.0;
    }
    GroupMemoryBarrierWithGroupSync();

    // 5. Inv = (I - Ab)^-1 (warp 0, lane = column, forward substitution in registers; unit lower triangular, so x_t = e_t + sum_{s < t}
    // Ab[t,s] x_s gives its column for every row); X = Ak V (warps 4-7: warp 4 + g rows g + 4 i (i < 8), columns l and l + 32; row block
    // s4 of the sum only for the rows i >= s4 at or below it).
    if (tid < CH)
    {
        // Column tid of Inv, row by row; the lane reads back only the entries it has written itself.
        for (uint t = 0; t < CH; t++)
        {
            float d0 = t == tid ? 1.0 : 0.0, d1 = 0.0;
            uint s = 0;
            for (; s + 2 <= t; s += 2)
            {
                d0 += sm[O_AB + t * MP + s] * sm[O_INV + s * MP + tid];
                d1 += sm[O_AB + t * MP + s + 1] * sm[O_INV + (s + 1) * MP + tid];
            }
            if (s < t) d0 += sm[O_AB + t * MP + s] * sm[O_INV + s * MP + tid];
            sm[O_INV + t * MP + tid] = d0 + d1;
        }
    }
    else if (tid >= 128)
    {
        uint g4 = rg - 4;
        float acc[16];
        [ForceUnroll]
        for (uint e = 0; e < 16; e++) acc[e] = 0.0;
        [loop]
        for (uint s4 = 0; s4 < CH / 4; s4++)
        {
            [ForceUnroll]
            for (uint q = 0; q < 4; q++)
            {
                uint s = 4 * s4 + q;
                float v0 = sm[O_V + s * N + l], v1 = sm[O_V + s * N + l + 32];
                [ForceUnroll]
                for (uint i = 0; i < 8; i++)
                {
                    if (i < s4) continue;
                    float m = sm[O_AK + (g4 + 4 * i) * MP + s];
                    acc[2 * i] += m * v0;
                    acc[2 * i + 1] += m * v1;
                }
            }
        }
        [ForceUnroll]
        for (uint e = 0; e < 16; e++) sm[O_X + (g4 + 4 * (e / 2)) * N + l + 32 * (e % 2)] = acc[e];
    }
    GroupMemoryBarrierWithGroupSync();

    // 6. W = Inv A~, Uv = Inv X (in place: own elements into registers first; row block b of the sum only for the own rows i >= b).
    float xw[2 * OWN], xu[2 * OWN];
    [ForceUnroll]
    for (uint e = 0; e < 2 * OWN; e++)
    {
        xw[e] = 0.0;
        xu[e] = 0.0;
    }
    [loop]
    for (uint b8 = 0; b8 < OWN; b8++)
    {
        [ForceUnroll]
        for (uint q = 0; q < 8; q++)
        {
            uint s = 8 * b8 + q;
            float a0 = sm[O_AT + s * N + l], a1 = sm[O_AT + s * N + l + 32];
            float x0 = sm[O_X + s * N + l], x1 = sm[O_X + s * N + l + 32];
            [ForceUnroll]
            for (uint i = 0; i < OWN; i++)
            {
                if (i < b8) continue;
                float m = sm[O_INV + (rg + 8 * i) * MP + s];
                xw[2 * i] += m * a0;
                xw[2 * i + 1] += m * a1;
                xu[2 * i] += m * x0;
                xu[2 * i + 1] += m * x1;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (uint e = 0; e < 2 * OWN; e++)
    {
        uint t = rg + 8 * (e / 2), j = l + 32 * (e % 2);
        sm[O_AT + t * N + j] = xw[e];
        sm[O_X + t * N + j] = xu[e];
    }
    GroupMemoryBarrierWithGroupSync();

    // 7. Qe = R~ + Pb W (scratch), Yv = Pk V + Pb Uv (into y); K- and B- as plain rows (over Inv, and over Ab and Ak).
    float yv[2 * OWN];
    [ForceUnroll]
    for (uint e = 0; e < 2 * OWN; e++) yv[e] = 0.0;
    [loop]
    for (uint b8 = 0; b8 < OWN; b8++)
    {
        [ForceUnroll]
        for (uint q = 0; q < 8; q++)
        {
            uint s = 8 * b8 + q;
            float w0 = sm[O_AT + s * N + l], w1 = sm[O_AT + s * N + l + 32];
            float u0 = sm[O_X + s * N + l], u1 = sm[O_X + s * N + l + 32];
            float v0 = sm[O_V + s * N + l], v1 = sm[O_V + s * N + l + 32];
            [ForceUnroll]
            for (uint i = 0; i < OWN; i++)
            {
                if (i < b8) continue;
                float pb = sm[O_PB + (rg + 8 * i) * MP + s], pk = sm[O_PK + (rg + 8 * i) * MP + s];
                xr[2 * i] += pb * w0;
                xr[2 * i + 1] += pb * w1;
                yv[2 * i] += pk * v0 + pb * u0;
                yv[2 * i + 1] += pk * v1 + pb * u1;
            }
        }
    }
    [ForceUnroll]
    for (uint e = 0; e < 2 * OWN; e++)
    {
        uint t = rg + 8 * (e / 2), j = l + 32 * (e % 2);
        if (t < nv)
        {
            uint64_t at = (uint64_t(row0 + t) * H + h) * N + j;
            p.qe[at] = xr[e];
            p.y[at] = yv[e];
        }
        sm[O_KM + t * N + j] = xk[e];
        sm[O_BM + t * N + j] = xb[e];
    }
    GroupMemoryBarrierWithGroupSync();

    // 8. B-^T W (columns l, l + 32), Hc = K-^T V + B-^T Uv (columns l, l + 32 of Hc): warp w owns rows 8 w .. 8 w + 7,
    // lane l the columns (stores of a warp are 32 consecutive floats).
    uint wr = rg * 8;
    float aA[16], aH[16];
    [ForceUnroll]
    for (uint e = 0; e < 16; e++)
    {
        aA[e] = 0.0;
        aH[e] = 0.0;
    }
    for (uint t = 0; t < CH; t++)
    {
        float qk[8], qb[8];
        [ForceUnroll]
        for (uint q = 0; q < 8; q++)
        {
            qk[q] = sm[O_KM + t * N + wr + q];
            qb[q] = sm[O_BM + t * N + wr + q];
        }
        float yw0 = sm[O_AT + t * N + l], yw1 = sm[O_AT + t * N + l + 32];
        float yv0 = sm[O_V + t * N + l], yv1 = sm[O_V + t * N + l + 32];
        float yu0 = sm[O_X + t * N + l], yu1 = sm[O_X + t * N + l + 32];
        [ForceUnroll]
        for (uint q = 0; q < 8; q++)
        {
            aA[2 * q] += qb[q] * yw0;
            aA[2 * q + 1] += qb[q] * yw1;
            aH[2 * q] += qk[q] * yv0 + qb[q] * yu0;
            aH[2 * q + 1] += qk[q] * yv1 + qb[q] * yu1;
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
        // Threads e, e + N, ... store the components of one shared float4: wrong in MSL on Apple GPUs (docs/notes/metal.md "Threadgroup
        // vectors", #2182). The chunked form does not run there (its 48 KB of shared memory exceed their 32 KB, WkvChunkable): store one
        // whole vector per thread before letting it.
        cS[k * BV4 + cc / 4][cc % 4] = fresh ? 0.0 : state_load(st[cc * N + k]);
    }
#if SNAPSHOT
    STATE_T* snapSt = p.state + ((uint64_t(p.snaps[gid.z * 4 + 1]) * H + h) * N + j0) * N;
    STATE_T* snapSt2 = p.state + ((uint64_t(p.snaps[gid.z * 4 + 3]) * H + h) * N + j0) * N;
#endif

    uint i = tid % N, cg = tid / N;
    uint slot = wkv_chunk_base(p, gid.z);
    const uint2 ks = wkv_chunk_snaps(p, gid.z);
    uint c0 = 0, c1 = wkv_chunk_bounds(ks, 0, n).y;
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
        uint c2 = ks.y > c1 ? min(min(n, c1 + CH), ks.y) : min(n, c1 + CH);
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
        if (c1 == ks.x || c1 == ks.y)
        {
            STATE_T* snapDst = c1 == ks.x ? snapSt : snapSt2;
            STORE_STATE(snapDst)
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
    uint2 bounds = wkv_chunk_bounds(wkv_chunk_snaps(p, gid.z), c, n);
    uint start = bounds.x;
    if (n == 0 || n < CHUNK_MIN || start >= n) return;
    uint row0 = uint(run.y) + start;
    uint nv = bounds.y - start;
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
