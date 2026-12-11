// Lightning-indexer key selection (IndexerTopK: DeepSeek sparse attention and its block / pooled group variants) in two launches over the query
// rows [row0, row0 + rows) of a launch:
//   index_scores: the score of every candidate group g of GROUP positions the row sees, into scores[((t - row0) * SH + s) * NG + g]:
//                 GROUP_POOLED: the score of the group's pooled key (per channel, softmax over the members of gate + position gate weights the
//                 keys; with POOL_NORM / POOL_ROPE normed (weight `pnorm`) and rotated like a mean key, POOL_LAST: the last POOL_ROPE channels,
//                 POOL_GPTJ: interleaved pairs); GROUP_MEAN: the score of the mean of the members' keys, RMS-normed (POOL_NORM, weight `gate`, epsilon POOL_EPS)
//                 and its first POOL_ROPE channels rotated as neox pairs (base POOL_BASE) at the group's first position; otherwise the best
//                 score of its visible positions. Position score: sum_h w[t][h] * relu(q[t][h] . key), or with
//                 PER_HEAD q[t][s] . key for selection head s. The row's latest LOCAL groups score +inf.
//                 Grid (ceil(NG / WG), rows); one thread per group (the row's queries and head weights are uniform loads).
//   index_select: one workgroup per (row, selection head); the BUDGET / GROUP best groups (radix select, then an ordered collection: groups above
//                 the threshold in ascending order, then the ties at it in ascending order; a row with at most that many candidate groups keeps
//                 all of them), listed with their positions (-1 where the row cannot see), then with TAIL the visible positions of the row's
//                 incomplete group (OWN_GROUP: the row's own group is never a candidate, the tail lists its visible positions), -1 padded to
//                 WIDTH entries.
// BLOCK_KEYS (GROUP_MEAN of raw keys, #2660): a third launch first, index_block_keys, writes the normed, rotated mean key of every group the
// batch sees into `blocks` (at the group's first cache row / GROUP), and index_scores is a tiled product of the rows' query heads with
// them, instead of rebuilding each group's mean key per query row (Qwen4-35B-A3B pp32K: 351 ms per layer -> a few ms).
// Rows with at most BUDGET / GROUP candidate groups are not scored (index_select keeps all their groups without reading scores).
// index_scores_row (BLOCK_KEYS with subgroup operations, RS_LANES lanes per group, #2689) scores steps whose rows are each alone in their
// run (decode) in one launch instead of index_block_keys + index_scores. SELECT_SG (subgroup operations, SS_KEYS keys per thread in
// registers): index_select's exact selection in three radix passes over the row in registers, same output as the portable form.
// q: [T, H, D] dense f32; keys: the cache [ctx, 1, D] (pooled: [ctx, 1, 2D], key | gate) in KEY_F16 ? f16 : f32; w: [T, H] dense f32 (not PER_HEAD);
// gate: [GROUP, D] dense f32 (GROUP_POOLED) or the pool norm weight [D] (GROUP_MEAN with POOL_NORM); out: [T, SH, WIDTH] i32.
// CAND_GROUP > 0 (plain selection): only the visible positions of the groups of CAND_GROUP positions that the candidates row cand[t] (CAND_M
// entries, a group selection's output: every listed group starts with its first position, -1 elsewhere) lists are candidates; the others
// score -inf and do not count as visible.
// SINK > 0 (plain selection): the row's first SINK positions are always picked, like the LOCAL latest ones.
// CAND_FORCED (CAND_GROUP > 0 with SINK or LOCAL, Kolibri 1.1): the sink and latest positions are candidates (always picked) whether the
// candidates row lists their group or not; the listed groups are kept in a shared bitmap of CAND_WORDS words, and the select launch counts and
// lists the candidates in parallel.
// KEY_NVFP4: the cache rows hold [NVFP4-rounded key | raw key] (2D values); positions are scored with the rounded half, GROUP_MEAN averages
// the raw half and rounds the mean to NVFP4 per 16 channels (no POOL_NORM / POOL_ROPE).
// POOL_MROPE (with POOL_ROPE): the pooled / mean key rotates at the M-RoPE positions of its group's first cache row, read from `ppos`
// (f32 [ctx, 1, 4], the position cache: same rows as the keys), rotated pair i taking axis pool_axis(i) (sections PSEC0..PSEC3, PIMROPE:
// interleaved, the Rope op's rules) instead of the group's first position.
// KV_COMP > 1: the keys are a compressed cache (see seq_row_c): a row at position p sees its entries [0, (p + 1) / KV_COMP), CTX counts entries.
// Macros: H, D (multiple of 8), BUDGET, GROUP, GROUP_POOLED, GROUP_MEAN / POOL_NORM / POOL_EPS / POOL_ROPE (even) / POOL_BASE / POOL_GPTJ / POOL_LAST,
// LOCAL, TAIL, OWN_GROUP, PER_HEAD, WIDTH, CTX (positions per row: the per-sequence context),
// KEY_F16, WG, RT_N_PAST; MULTI_SEQ / SLOT_CTX and PAGED / PAGE_BS / PAGE_MB for the multi-sequence and paged forms (row t sees positions
// [0, seq[t].position] of its slot).
#include "common.slang"
#include "radix_select.slang"
#if KEY_NVFP4
#include "nvfp4_common.slang"
#endif

#ifndef SINK
#define SINK 0
#endif
#ifndef KEY_NVFP4
#define KEY_NVFP4 0
#endif
#ifndef POOL_MROPE
#define POOL_MROPE 0
#endif
#ifndef BLOCK_KEYS
#define BLOCK_KEYS 0
#endif
#ifndef BK_RUNS
#define BK_RUNS 0
#endif
#ifndef SELECT_SG
#define SELECT_SG 0
#endif

#if PER_HEAD
#define SH H
#else
#define SH 1
#endif
#define NG ((CTX + GROUP - 1) / GROUP)
#define KG (BUDGET / GROUP)
#ifndef CAND_GROUP
#define CAND_GROUP 0
#define CAND_M 1
#endif
#if CAND_GROUP > 0
#define CAND_GROUPS (CAND_M / CAND_GROUP)
#else
#define CAND_GROUPS 1
#endif
#if CAND_GROUP > 0 && (SINK > 0 || LOCAL > 0)
#define CAND_FORCED 1
#define CAND_WORDS ((CTX + CAND_GROUP * 32 - 1) / (CAND_GROUP * 32))
#else
#define CAND_FORCED 0
#endif
#if GROUP_POOLED || KEY_NVFP4
#define ROW_VALUES (2 * D)
#else
#define ROW_VALUES D
#endif
#if KEY_NVFP4
#define MEAN_HALF (D / 8)   // chunk offset of the raw keys
#else
#define MEAN_HALF 0
#endif

struct IndexerParams
{
    float* q;
    uint8_t* keys;
    float* w;
    float* gate;
    float* pnorm;   // GROUP_POOLED with POOL_NORM: the pooled key's norm weight [D]
    int* cand;   // CAND_GROUP: [T, CAND_M] candidate positions
    float* ppos;   // POOL_MROPE: the position cache [ctx, 1, 4] (time, row, column, extra of each key cache row)
    float* scores;
    float* blocks;   // BLOCK_KEYS: the mean keys [cache rows / GROUP, D] f32 (index_block_keys), at the cache row of a group's first member / GROUP
    int* out;
    uint* rt;
#if MULTI_SEQ
    int* seq;    // [T, 4] (slot, position, run length, run index) per query row
#endif
#if PAGED
    int* pages;  // [slots, PAGE_MB] block table of the paged cache
#endif
#if BK_RUNS
    int* runs;   // [U, 4] (slot, first row, row count, first position) per run: index_block_keys' grid rows
#endif
    uint T;
    uint row0;   // first query row of this launch
};

// Visible positions (compressed cache: the entries of the complete windows) of query row t and its slot.
uint visible_keys(IndexerParams p, uint t, out uint slot)
{
#if MULTI_SEQ
    slot = uint(p.seq[t * 4]);
    return (uint(p.seq[t * 4 + 1]) + 1) / KV_COMP;
#else
    slot = 0;
    return (p.rt[RT_N_PAST] + t + 1) / KV_COMP;
#endif
}

// Candidate groups of a row that sees L positions: complete groups when pooled or mean, otherwise every group with a visible position.
uint candidate_groups(uint L)
{
#if OWN_GROUP
    return (L - 1) / GROUP;   // the complete groups before the row's own
#elif GROUP_POOLED || GROUP_MEAN
    return L / GROUP;
#else
    return (L + GROUP - 1) / GROUP;
#endif
}

uint64_t key_row(IndexerParams p, uint slot, uint j)
{
#if MULTI_SEQ && KV_COMP > 1
    return seq_row_c(SEQ_PAGES(p), slot, j);
#elif MULTI_SEQ
#if PAGED
    return seq_row(p.pages, slot, j);
#else
    return seq_row(p.seq, slot, j);   // contiguous slots: the pages argument is unused
#endif
#else
    return j;
#endif
}

#if POOL_ROPE > 0
#if POOL_MROPE
// The position axis of rotated pair i (llama.cpp's M-RoPE sector rules, as rope.slang's axis_for_pair).
uint pool_axis(uint i)
{
    const uint secDims = PSEC0 + PSEC1 + PSEC2 + PSEC3;
    uint sector = i % secDims;
#if PIMROPE
    if (sector % 3 == 1 && sector < 3 * PSEC1) return 1;
    if (sector % 3 == 2 && sector < 3 * PSEC2) return 2;
    if (sector % 3 == 0 && sector < 3 * PSEC0) return 0;
    return 3;
#else
    if (sector < PSEC0) return 0;
    if (sector < PSEC0 + PSEC1) return 1;
    if (sector < PSEC0 + PSEC1 + PSEC2) return 2;
    return 3;
#endif
}
#endif

// The position rotated pair i of group g's pooled / mean key rotates at: the group's first position, or with POOL_MROPE the stored position
// of its first cache row on the pair's axis.
float pool_position(IndexerParams p, uint slot, uint g, uint i)
{
#if POOL_MROPE
    return p.ppos[key_row(p, slot, g * GROUP) * 4 + pool_axis(i)];
#else
    return float(g * GROUP);
#endif
}
#endif

void load_key8(IndexerParams p, uint64_t row, uint chunk, out float v[8])
{
#if KEY_F16
    load8_f16(p.keys, ROW_VALUES * 2, uint(row), chunk, v);
#else
    load8_f32(p.keys, ROW_VALUES * 4, uint(row), chunk, v);
#endif
}

#if CAND_FORCED
groupshared uint sCandBits[CAND_WORDS];   // the groups the row's candidates row lists

// Fills sCandBits from the candidates row of t (every thread of the workgroup takes part; ends with a barrier).
void build_candidate_bits(IndexerParams p, uint t, uint tid)
{
    for (uint w = tid; w < CAND_WORDS; w += WG)
    {
        sCandBits[w] = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint i = tid; i < CAND_GROUPS; i += WG)
    {
        int first = p.cand[uint64_t(t) * CAND_M + i * CAND_GROUP];
        if (first >= 0)
        {
            uint grp = uint(first) / CAND_GROUP;
            InterlockedOr(sCandBits[grp / 32], 1u << (grp % 32));
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

// Whether position j (< L) is always picked: a sink or one of the latest LOCAL positions.
bool is_forced(uint j, uint L)
{
    return j < SINK || j + LOCAL >= L;
}

// Whether position j (< L) is a candidate: forced, or in a listed group.
bool is_member(uint j, uint L)
{
    uint grp = j / CAND_GROUP;
    return is_forced(j, L) || (sCandBits[grp / 32] & (1u << (grp % 32))) != 0;
}
#endif

#if CAND_GROUP > 0
// Whether the candidates row of t lists the group of position j.
bool is_candidate(IndexerParams p, uint t, uint j)
{
    for (uint i = 0; i < CAND_GROUPS; i++)
    {
        int first = p.cand[uint64_t(t) * CAND_M + i * CAND_GROUP];
        if (first >= 0 && uint(first) / CAND_GROUP == j / CAND_GROUP)
        {
            return true;
        }
    }
    return false;
}
#endif

#if BLOCK_KEYS
// The block whose mean key group g of `slot` keeps in `blocks`: its first member's cache row / GROUP (the host checks that slot ranges and
// pages start at multiples of GROUP).
uint64_t block_index(IndexerParams p, uint slot, uint g)
{
    return key_row(p, slot, g * GROUP) / GROUP;
}

// Run of query row t (MULTI_SEQ: the run index of the row table; one run otherwise).
uint row_run(IndexerParams p, uint t)
{
#if MULTI_SEQ
    return uint(p.seq[t * 4 + 3]);
#else
    return 0;
#endif
}
#endif

#ifdef KERNEL_INDEX_BLOCK_KEYS
// index_block_keys (BLOCK_KEYS, GROUP_MEAN): the mean key of every complete group the last row of a run sees, RMS-normed (POOL_NORM, weight
// `gate`) and its first POOL_ROPE channels rotated as neox pairs at the group's first position (or POOL_MROPE positions), into `blocks` —
// once per launch instead of once per (query row, group) in index_scores. One thread per channel, WG / D groups per workgroup;
// grid (ceil(NG / (WG / D)), BK_RUNS ? U : MULTI_SEQ ? T : 1): with MULTI_SEQ only the last row of each run works (it sees the most of its
// slot); BK_RUNS (#2897) launches one grid row per run (its last row from the runs table) instead of one per query row, of which all but the
// runs' last rows returned at once (a 2,048-row prompt step: ~2.4M empty workgroups, 2.5 ms per layer whatever the depth).
#define BK_GPW (WG / D)
groupshared float sMean[WG];
groupshared float sSquares[BK_GPW];

[shader("compute")]
[numthreads(WG, 1, 1)]
void index_block_keys(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform IndexerParams p)
{
    uint tid = ltid.x;
#if MULTI_SEQ && BK_RUNS
    int runRows = p.runs[gid.y * 4 + 2];
    if (SL_UNIFORM(runRows <= 0))
    {
        return;
    }
    uint t = uint(p.runs[gid.y * 4 + 1] + runRows) - 1;   // the run's last row
#elif MULTI_SEQ
    uint t = gid.y;
    uint next = uint(p.seq[min(t + 1, p.T - 1) * 4 + 3]);   // the next row's run (t's own after the last row)
    if (SL_UNIFORM(t + 1 < p.T && next == uint(p.seq[t * 4 + 3])))
    {
        return;
    }
#else
    uint t = p.T - 1;
#endif
    uint slot;
    uint L = SL_UNIFORM(visible_keys(p, t, slot));
    uint groups = candidate_groups(L);
    if (gid.x * BK_GPW >= groups)
    {
        return;
    }
    uint local = tid / D;
    uint c = tid % D;
    uint g = gid.x * BK_GPW + local;
    bool valid = g < groups;
    float m = 0;
    if (valid)
    {
        for (uint i = 0; i < GROUP; i++)
        {
            uint64_t row = key_row(p, slot, g * GROUP + i);
#if KEY_F16
            uint u = *(uint*)(p.keys + (row * ROW_VALUES + (c & ~1u)) * 2);
            m += f16tof32((c & 1) != 0 ? u >> 16 : u & 0xFFFF);
#else
            m += *(float*)(p.keys + (row * ROW_VALUES + c) * 4);
#endif
        }
        m *= 1.0 / GROUP;
    }
#if POOL_NORM
    // The sum of squares in channel order (one thread per group), so the keys round as the per-row form's (SHARPLIGHT_INDEXER_BLOCK_KEYS=0).
    sMean[tid] = m;
    GroupMemoryBarrierWithGroupSync();
    if (c == 0)
    {
        float squares = 0;
        for (uint d = 0; d < D; d++)
        {
            squares += sMean[tid + d] * sMean[tid + d];
        }
        sSquares[local] = squares;
    }
    GroupMemoryBarrierWithGroupSync();
    m *= rsqrt(sSquares[local] / D + POOL_EPS) * p.gate[c];
    GroupMemoryBarrierWithGroupSync();   // sMean is written again below
#endif
#if POOL_ROPE > 0
    sMean[tid] = m;
    GroupMemoryBarrierWithGroupSync();
    if (c < POOL_ROPE)
    {
        bool low = c < POOL_ROPE / 2;
        uint i = low ? c : c - POOL_ROPE / 2;
        float other = sMean[low ? tid + POOL_ROPE / 2 : tid - POOL_ROPE / 2];
        float theta = valid ? pool_position(p, slot, g, i) * pow(float(POOL_BASE), -2.0 * float(i) / float(POOL_ROPE)) : 0.0;
        float cs = cos(theta);
        float sn = sin(theta);
        m = low ? m * cs - other * sn : m * cs + other * sn;
    }
#endif
    if (valid)
    {
        p.blocks[block_index(p, slot, g) * D + c] = m;
    }
}
#endif

#ifdef KERNEL_INDEX_SCORES_ROW
// index_scores_row (BLOCK_KEYS, subgroup operations, #2689): the scores of query rows that are alone in their runs (decode) without
// index_block_keys' scratch: RS_LANES lanes of a subgroup per group, each with RS_CPL channels of the group's mean key in registers (the
// members' keys summed in order), the RMS norm's squares and the head dot products summed over the lanes by xor shuffles, the neox
// partner channels (POOL_ROPE / 2 apart, RS_ROPE_LANES lanes) read by shuffles. Every group's key is read once per row, nothing is
// written but the scores (index_block_keys + the tiled product wrote and read the f32 mean keys and ran a 32-row tile for one row).
// Grid (ceil(NG / RS_GPW), rows): the host launches it instead of the other two when every row is alone in its run (a single row, or
// MULTI_SEQ with as many runs as rows).
#ifndef RS_LANES
#define RS_LANES 8
#endif
#define RS_CPL (D / RS_LANES)
#define RS_GPW (WG / RS_LANES)
#if POOL_ROPE > 0
#define RS_ROPE_LANES (POOL_ROPE / 2 / RS_CPL)   // lanes between neox partners
#define RS_PAIRS (POOL_ROPE / 2 / RS_LANES)      // rotation angles per lane
#endif

[shader("compute")]
[numthreads(WG, 1, 1)]
void index_scores_row(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform IndexerParams p)
{
    uint t = p.row0 + gid.y;
    uint slot;
    uint L = SL_UNIFORM(visible_keys(p, t, slot));
    uint candidates = candidate_groups(L);
    if (candidates <= KG || gid.x * RS_GPW >= candidates)
    {
        return;
    }
    uint tid = ltid.x;
    uint part = tid % RS_LANES;
    uint lane = tid % SG;
    uint g = gid.x * RS_GPW + tid / RS_LANES;
    // Lanes past the last group take its key too: every lane of a subgroup takes part in the shuffles.
    uint gk = min(g, candidates - 1u);
    // The row's query channels and the norm weight first (their loads overlap the keys').
    float* qr = p.q + uint64_t(t) * (H * D) + part * RS_CPL;
    float qv[H][RS_CPL];
    [ForceUnroll] for (uint h = 0; h < H; h++) [ForceUnroll] for (uint e = 0; e < RS_CPL; e++) qv[h][e] = qr[h * D + e];
#if POOL_NORM
    float nw[RS_CPL];
    [ForceUnroll] for (uint e = 0; e < RS_CPL; e++) nw[e] = p.gate[part * RS_CPL + e];
#endif
    float m[RS_CPL];
    [ForceUnroll] for (uint e = 0; e < RS_CPL; e++) m[e] = 0;
    for (uint i = 0; i < GROUP; i++)
    {
        uint64_t row = key_row(p, slot, gk * GROUP + i);
        [ForceUnroll]
        for (uint c8 = 0; c8 < RS_CPL / 8; c8++)
        {
            float k[8];
            load_key8(p, row, part * (RS_CPL / 8) + c8, k);
            [ForceUnroll] for (uint e = 0; e < 8; e++) m[c8 * 8 + e] += k[e];
        }
    }
    [ForceUnroll] for (uint e = 0; e < RS_CPL; e++) m[e] *= 1.0 / GROUP;
#if POOL_NORM
    float squares = 0;
    [ForceUnroll] for (uint e = 0; e < RS_CPL; e++) squares += m[e] * m[e];
    [ForceUnroll] for (uint o = 1; o < RS_LANES; o <<= 1) squares += WaveReadLaneAt(squares, lane ^ o);
    float rinv = rsqrt(squares / D + POOL_EPS);
    [ForceUnroll] for (uint e = 0; e < RS_CPL; e++) m[e] *= rinv * nw[e];
#endif
#if POOL_ROPE > 0
    {
        // The group's POOL_ROPE / 2 rotation angles, RS_PAIRS per lane (pair i on lane i / RS_PAIRS, entry i % RS_PAIRS), then each
        // rotated channel reads its pair's cosine and sine and its partner channel by shuffles.
        float cs[RS_PAIRS];
        float sn[RS_PAIRS];
        [ForceUnroll]
        for (uint k = 0; k < RS_PAIRS; k++)
        {
            uint i = part * RS_PAIRS + k;
            float theta = pool_position(p, slot, gk, i) * pow(float(POOL_BASE), -2.0 * float(i) / float(POOL_ROPE));
            cs[k] = cos(theta);
            sn[k] = sin(theta);
        }
        bool low = part < RS_ROPE_LANES;
        bool rotated = part < 2 * RS_ROPE_LANES;
        uint partner = rotated ? (low ? lane + RS_ROPE_LANES : lane - RS_ROPE_LANES) : lane;
        uint first = lane - part + (part % RS_ROPE_LANES) * RS_CPL / RS_PAIRS;   // the lane with the pair of channel e = 0
        [ForceUnroll]
        for (uint e = 0; e < RS_CPL; e++)
        {
            float other = WaveReadLaneAt(m[e], partner);
            float c = WaveReadLaneAt(cs[e % RS_PAIRS], first + e / RS_PAIRS);
            float sv = WaveReadLaneAt(sn[e % RS_PAIRS], first + e / RS_PAIRS);
            if (rotated)
            {
                m[e] = low ? m[e] * c - other * sv : m[e] * c + other * sv;
            }
        }
    }
#endif
    float acc[H];
    [ForceUnroll]
    for (uint h = 0; h < H; h++)
    {
        float s = 0;
        [ForceUnroll]
        for (uint c8 = 0; c8 < RS_CPL / 8; c8++)
        {
            float part8 = 0;
            [ForceUnroll] for (uint e = 0; e < 8; e++) part8 += qv[h][c8 * 8 + e] * m[c8 * 8 + e];
            s += part8;
        }
        [ForceUnroll] for (uint o = 1; o < RS_LANES; o <<= 1) s += WaveReadLaneAt(s, lane ^ o);
        acc[h] = s;
    }
    if (g < candidates && part == 0)
    {
        float best[SH];
        head_scores(p, t, acc, best);
#if LOCAL > 0
        if (g + LOCAL > (L - 1) / GROUP)
        {
            [ForceUnroll] for (uint s = 0; s < SH; s++) best[s] = (1.0 / 0.0);
        }
#endif
#if SINK > 0
        if (g < SINK)
        {
            [ForceUnroll] for (uint s = 0; s < SH; s++) best[s] = (1.0 / 0.0);
        }
#endif
        [ForceUnroll] for (uint s = 0; s < SH; s++) p.scores[(uint64_t(t - p.row0) * SH + s) * NG + g] = best[s];
    }
}
#endif

#if defined(KERNEL_INDEX_SCORES) || defined(KERNEL_INDEX_SCORES_ROW)
// Per-head dot products of the row's queries with the key of cache row `row`, added to acc.
void dot_heads(IndexerParams p, float* qr, uint64_t row, inout float acc[H])
{
    for (uint c = 0; c < D / 8; c++)
    {
        float k[8];
        load_key8(p, row, c, k);
        [ForceUnroll]
        for (uint h = 0; h < H; h++)
        {
            float s = 0;
            [ForceUnroll] for (uint e = 0; e < 8; e++) s += qr[h * D + c * 8 + e] * k[e];
            acc[h] += s;
        }
    }
}

#if GROUP_MEAN
// Channels [8c, 8c + 8) of group g's mean key; with `normed` (and POOL_NORM) scaled by the inverse RMS rinv and the norm weight.
void mean_chunk(IndexerParams p, uint slot, uint g, uint c, bool normed, float rinv, out float v[8])
{
    [ForceUnroll] for (uint e = 0; e < 8; e++) v[e] = 0;
    for (uint i = 0; i < GROUP; i++)
    {
        float k[8];
        load_key8(p, key_row(p, slot, g * GROUP + i), MEAN_HALF + c, k);
        [ForceUnroll] for (uint e = 0; e < 8; e++) v[e] += k[e];
    }
    [ForceUnroll]
    for (uint e = 0; e < 8; e++)
    {
        v[e] *= 1.0 / GROUP;
#if POOL_NORM
        if (normed)
        {
            v[e] *= rinv * p.gate[c * 8 + e];
        }
#endif
    }
}
#endif

// The scores of one key from its per-head dot products: per selection head, or the weighted sum of the positive ones.
void head_scores(IndexerParams p, uint t, float acc[H], out float score[SH])
{
#if PER_HEAD
    [ForceUnroll] for (uint h = 0; h < H; h++) score[h] = acc[h];
#else
    float s = 0;
    [ForceUnroll] for (uint h = 0; h < H; h++) s += p.w[uint64_t(t) * H + h] * max(acc[h], 0.0);
    score[0] = s;
#endif
}

#ifdef KERNEL_INDEX_SCORES
#if BLOCK_KEYS
// index_scores over the mean keys of index_block_keys: a tiled product of the rows' query heads [TILE_R rows x H, D] with the block keys
// [TILE_G, D] (Σ_h w[t][h] · relu(q[t][h] · key), or per selection head), staged through shared memory in BK_KC channels. A workgroup
// takes TILE_R rows and TILE_G groups; each thread BK_RPT rows (lr + 16 j) and 4 groups (lg + 16 m). Rows of different runs (MULTI_SEQ)
// see different slots: the tile goes over the runs among its rows one after another. Rows with at most KG candidate groups keep them all
// (index_select reads no scores), so they are not scored. Grid (ceil(NG / TILE_G), ceil(rows / TILE_R)).
#define BK_RPT (H >= 8 ? 1 : 8 / H)
#define TILE_R (16 * BK_RPT)
#define TILE_G 64
#define BK_QV (TILE_R * H)
groupshared float sQ[BK_KC][BK_QV];
groupshared float sK[BK_KC][TILE_G];

[shader("compute")]
[numthreads(WG, 1, 1)]
void index_scores(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform IndexerParams p)
{
    uint tid = ltid.x;
    uint lr = tid / 16;
    uint lg = tid % 16;
    uint g0 = gid.x * TILE_G;
    uint tileFirst = p.row0 + gid.y * TILE_R;
    uint tileEnd = min(tileFirst + TILE_R, min(p.row0 + SLICE_ROWS, p.T));
    uint a = tileFirst;
    while (a < tileEnd)
    {
        // The rows [a, b) of a's run; the last of them sees the most groups.
#if MULTI_SEQ
        uint b = a + 1;
        uint run = row_run(p, a);
        while (b < tileEnd && row_run(p, b) == run)
        {
            b++;
        }
        b = SL_UNIFORM(b);
#else
        uint b = tileEnd;
#endif
        uint slot;
        uint most = candidate_groups(SL_UNIFORM(visible_keys(p, b - 1, slot)));
        if (most > KG && g0 < most)
        {
            float acc[BK_RPT][H][4];
            [ForceUnroll] for (uint j = 0; j < BK_RPT; j++) [ForceUnroll] for (uint h = 0; h < H; h++) [ForceUnroll] for (uint m = 0; m < 4; m++) acc[j][h][m] = 0;
            for (uint kc = 0; kc < D; kc += BK_KC)
            {
                for (uint e = tid; e < BK_QV * BK_KC; e += WG)
                {
                    uint qv = e / BK_KC;
                    uint k = e % BK_KC;
                    uint t = tileFirst + qv / H;
                    sQ[k][qv] = t >= a && t < b ? p.q[(uint64_t(t) * H + qv % H) * D + kc + k] : 0.0;
                }
                for (uint e = tid; e < TILE_G * BK_KC; e += WG)
                {
                    uint gl = e / BK_KC;
                    uint k = e % BK_KC;
                    uint g = g0 + gl;
                    sK[k][gl] = g < most ? p.blocks[block_index(p, slot, g) * D + kc + k] : 0.0;
                }
                GroupMemoryBarrierWithGroupSync();
                for (uint k8 = 0; k8 < BK_KC; k8 += 8)
                {
                    // Partial sums over 8 channels added to the dot products, the per-row form's rounding.
                    float part[BK_RPT][H][4];
                    [ForceUnroll] for (uint j = 0; j < BK_RPT; j++) [ForceUnroll] for (uint h = 0; h < H; h++) [ForceUnroll] for (uint m = 0; m < 4; m++) part[j][h][m] = 0;
                    [ForceUnroll]
                    for (uint e = 0; e < 8; e++)
                    {
                        uint k = k8 + e;
                        float kv[4];
                        [ForceUnroll] for (uint m = 0; m < 4; m++) kv[m] = sK[k][lg + 16 * m];
                        [ForceUnroll]
                        for (uint j = 0; j < BK_RPT; j++)
                        {
                            [ForceUnroll]
                            for (uint h = 0; h < H; h++)
                            {
                                float qv = sQ[k][(lr + 16 * j) * H + h];
                                [ForceUnroll] for (uint m = 0; m < 4; m++) part[j][h][m] += qv * kv[m];
                            }
                        }
                    }
                    [ForceUnroll] for (uint j = 0; j < BK_RPT; j++) [ForceUnroll] for (uint h = 0; h < H; h++) [ForceUnroll] for (uint m = 0; m < 4; m++) acc[j][h][m] += part[j][h][m];
                }
                GroupMemoryBarrierWithGroupSync();
            }
            [ForceUnroll]
            for (uint j = 0; j < BK_RPT; j++)
            {
                uint t = tileFirst + lr + 16 * j;
                if (t < a || t >= b)
                {
                    continue;
                }
                uint rowSlot;
                uint L = visible_keys(p, t, rowSlot);
                uint candidates = candidate_groups(L);
                if (candidates <= KG)
                {
                    continue;
                }
                [ForceUnroll]
                for (uint m = 0; m < 4; m++)
                {
                    uint g = g0 + lg + 16 * m;
                    if (g >= candidates)
                    {
                        continue;
                    }
                    float dots[H];
                    [ForceUnroll] for (uint h = 0; h < H; h++) dots[h] = acc[j][h][m];
                    float best[SH];
                    head_scores(p, t, dots, best);
#if LOCAL > 0
                    if (g + LOCAL > (L - 1) / GROUP)
                    {
                        [ForceUnroll] for (uint s = 0; s < SH; s++) best[s] = (1.0 / 0.0);
                    }
#endif
#if SINK > 0
                    if (g < SINK)
                    {
                        [ForceUnroll] for (uint s = 0; s < SH; s++) best[s] = (1.0 / 0.0);
                    }
#endif
                    [ForceUnroll] for (uint s = 0; s < SH; s++) p.scores[(uint64_t(t - p.row0) * SH + s) * NG + g] = best[s];
                }
            }
        }
        a = b;
    }
}
#else
[shader("compute")]
[numthreads(WG, 1, 1)]
void index_scores(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform IndexerParams p)
{
    uint t = gid.y + p.row0;
    uint tid = ltid.x;
    uint slot;
    uint L = visible_keys(p, t, slot);
    uint g = gid.x * WG + tid;
#if CAND_FORCED
    // Groups of one position: forced positions score +inf, those outside the listed groups -inf (written as 1.0 / 0.0: Tint rejects the
    // constant-folded bitcast of an infinity's bits, #2146).
    build_candidate_bits(p, t, tid);
    if (g >= L)
    {
        return;
    }
    float forcedScore[SH];
    if (is_forced(g, L) || !is_member(g, L))
    {
        [ForceUnroll] for (uint s = 0; s < SH; s++) forcedScore[s] = is_forced(g, L) ? (1.0 / 0.0) : (-1.0 / 0.0);
    }
    else
    {
        float acc[H];
        [ForceUnroll] for (uint h = 0; h < H; h++) acc[h] = 0;
        dot_heads(p, p.q + uint64_t(t) * (H * D), key_row(p, slot, g), acc);
        head_scores(p, t, acc, forcedScore);
    }
    [ForceUnroll] for (uint s = 0; s < SH; s++) p.scores[(uint64_t(t - p.row0) * SH + s) * NG + g] = forcedScore[s];
    return;
#else
    // A row with at most KG candidate groups keeps them all: index_select reads none of its scores.
    if (g >= candidate_groups(L) || candidate_groups(L) <= KG)
    {
        return;
    }

    float* qr = p.q + uint64_t(t) * (H * D);
    float best[SH];
#if GROUP_POOLED && (POOL_NORM || POOL_ROPE > 0)
    // The whole pooled key (online softmax per channel), then its norm and rotation, which need every channel.
    float pk[D];
    float squares = 0;
    for (uint c = 0; c < D / 8; c++)
    {
        float m[8], l[8], pooled[8];
        [ForceUnroll] for (uint e = 0; e < 8; e++) { m[e] = -1e30; l[e] = 0; pooled[e] = 0; }
        for (uint i = 0; i < GROUP; i++)
        {
            uint64_t row = key_row(p, slot, g * GROUP + i);
            float k[8], gt[8];
            load_key8(p, row, c, k);
            load_key8(p, row, D / 8 + c, gt);
            [ForceUnroll]
            for (uint e = 0; e < 8; e++)
            {
                float logit = gt[e] + p.gate[i * D + c * 8 + e];
                float mNew = max(m[e], logit);
                float corr = exp(m[e] - mNew);
                float pe = exp(logit - mNew);
                l[e] = l[e] * corr + pe;
                pooled[e] = pooled[e] * corr + pe * k[e];
                m[e] = mNew;
            }
        }
        [ForceUnroll]
        for (uint e = 0; e < 8; e++)
        {
            pk[c * 8 + e] = pooled[e] / l[e];
            squares += pk[c * 8 + e] * pk[c * 8 + e];
        }
    }
#if POOL_NORM
    float rinv = rsqrt(squares / D + POOL_EPS);
    for (uint d = 0; d < D; d++)
    {
        pk[d] *= rinv * p.pnorm[d];
    }
#endif
#if POOL_ROPE > 0
    {
        uint first = POOL_LAST ? D - POOL_ROPE : 0;
        for (uint i = 0; i < POOL_ROPE / 2; i++)
        {
            uint a = first + (POOL_GPTJ ? 2 * i : i);
            uint b = first + (POOL_GPTJ ? 2 * i + 1 : i + POOL_ROPE / 2);
            float theta = pool_position(p, slot, g, i) * pow(float(POOL_BASE), -2.0 * float(i) / float(POOL_ROPE));
            float cs = cos(theta);
            float sn = sin(theta);
            float x0 = pk[a];
            float x1 = pk[b];
            pk[a] = x0 * cs - x1 * sn;
            pk[b] = x1 * cs + x0 * sn;
        }
    }
#endif
    float acc[H];
    [ForceUnroll]
    for (uint h = 0; h < H; h++)
    {
        float s = 0;
        for (uint d = 0; d < D; d++)
        {
            s += qr[h * D + d] * pk[d];
        }
        acc[h] = s;
    }
    head_scores(p, t, acc, best);
#elif GROUP_POOLED
    float acc[H];
    [ForceUnroll] for (uint h = 0; h < H; h++) acc[h] = 0;
    for (uint c = 0; c < D / 8; c++)
    {
        // Online softmax over the members, per channel, of gate + position gate weighting the keys.
        float m[8], l[8], pooled[8];
        [ForceUnroll] for (uint e = 0; e < 8; e++) { m[e] = -1e30; l[e] = 0; pooled[e] = 0; }
        for (uint i = 0; i < GROUP; i++)
        {
            uint64_t row = key_row(p, slot, g * GROUP + i);
            float k[8], gt[8];
            load_key8(p, row, c, k);
            load_key8(p, row, D / 8 + c, gt);
            [ForceUnroll]
            for (uint e = 0; e < 8; e++)
            {
                float logit = gt[e] + p.gate[i * D + c * 8 + e];
                float mNew = max(m[e], logit);
                float corr = exp(m[e] - mNew);
                float pe = exp(logit - mNew);
                l[e] = l[e] * corr + pe;
                pooled[e] = pooled[e] * corr + pe * k[e];
                m[e] = mNew;
            }
        }
        [ForceUnroll]
        for (uint h = 0; h < H; h++)
        {
            float s = 0;
            [ForceUnroll] for (uint e = 0; e < 8; e++) s += qr[h * D + c * 8 + e] * (pooled[e] / l[e]);
            acc[h] += s;
        }
    }
    head_scores(p, t, acc, best);
#elif GROUP_MEAN && KEY_NVFP4
    // The mean of the raw keys, rounded to NVFP4 per 16 channels.
    float acc[H];
    [ForceUnroll] for (uint h = 0; h < H; h++) acc[h] = 0;
    for (uint c = 0; c < D / 8; c += 2)
    {
        float m0[8], m1[8];
        mean_chunk(p, slot, g, c, false, 1.0, m0);
        mean_chunk(p, slot, g, c + 1, false, 1.0, m1);
        float amax = 0;
        [ForceUnroll] for (uint e = 0; e < 8; e++) amax = max(amax, max(abs(m0[e]), abs(m1[e])));
        float sc = nvfp4_scale(amax);
        [ForceUnroll]
        for (uint e = 0; e < 8; e++)
        {
            m0[e] = nvfp4_value(m0[e], sc);
            m1[e] = nvfp4_value(m1[e], sc);
        }
        [ForceUnroll]
        for (uint h = 0; h < H; h++)
        {
            float s = 0;
            [ForceUnroll] for (uint e = 0; e < 8; e++) s += qr[h * D + c * 8 + e] * m0[e];
            [ForceUnroll] for (uint e = 0; e < 8; e++) s += qr[h * D + (c + 1) * 8 + e] * m1[e];
            acc[h] += s;
        }
    }
    head_scores(p, t, acc, best);
#elif GROUP_MEAN
    float acc[H];
    [ForceUnroll] for (uint h = 0; h < H; h++) acc[h] = 0;
    float rinv = 1.0;
#if POOL_NORM
    float squares = 0;
    for (uint c = 0; c < D / 8; c++)
    {
        float m[8];
        mean_chunk(p, slot, g, c, false, 1.0, m);
        [ForceUnroll] for (uint e = 0; e < 8; e++) squares += m[e] * m[e];
    }
    rinv = rsqrt(squares / D + POOL_EPS);
#endif
    for (uint c = 0; c < D / 8; c++)
    {
        float m[8];
        mean_chunk(p, slot, g, c, true, rinv, m);
#if POOL_ROPE > 0
        if (c * 8 < POOL_ROPE)
        {
            // Neox pairs (i, i + R/2): each rotated channel needs its partner, half a rotation away (possibly in another chunk).
            float rotated[8];
            [ForceUnroll]
            for (uint e = 0; e < 8; e++)
            {
                uint ch = c * 8 + e;
                rotated[e] = m[e];
                if (ch < POOL_ROPE)
                {
                    bool low = ch < POOL_ROPE / 2;
                    uint partner = low ? ch + POOL_ROPE / 2 : ch - POOL_ROPE / 2;
                    float o[8];
                    mean_chunk(p, slot, g, partner / 8, true, rinv, o);
                    float other = o[partner % 8];
                    uint i = ch % (POOL_ROPE / 2);
                    float theta = pool_position(p, slot, g, i) * pow(float(POOL_BASE), -2.0 * float(i) / float(POOL_ROPE));
                    float cs = cos(theta);
                    float sn = sin(theta);
                    rotated[e] = low ? m[e] * cs - other * sn : m[e] * cs + other * sn;
                }
            }
            [ForceUnroll] for (uint e = 0; e < 8; e++) m[e] = rotated[e];
        }
#endif
        [ForceUnroll]
        for (uint h = 0; h < H; h++)
        {
            float s = 0;
            [ForceUnroll] for (uint e = 0; e < 8; e++) s += qr[h * D + c * 8 + e] * m[e];
            acc[h] += s;
        }
    }
    head_scores(p, t, acc, best);
#else
    [ForceUnroll] for (uint s = 0; s < SH; s++) best[s] = (-1.0 / 0.0);
    uint end = min(L, (g + 1) * GROUP);
#if CAND_GROUP > 0
    if (!is_candidate(p, t, g))
    {
        end = 0;
    }
#endif
    for (uint j = g * GROUP; j < end; j++)
    {
        float acc[H];
        [ForceUnroll] for (uint h = 0; h < H; h++) acc[h] = 0;
        dot_heads(p, qr, key_row(p, slot, j), acc);
        float score[SH];
        head_scores(p, t, acc, score);
        [ForceUnroll] for (uint s = 0; s < SH; s++) best[s] = max(best[s], score[s]);
    }
#endif
#if LOCAL > 0
    uint last = (L - 1) / GROUP;
    if (g + LOCAL > last)
    {
        [ForceUnroll] for (uint s = 0; s < SH; s++) best[s] = (1.0 / 0.0);
    }
#endif
#if SINK > 0
    if (g < SINK)
    {
        [ForceUnroll] for (uint s = 0; s < SH; s++) best[s] = (1.0 / 0.0);
    }
#endif
    [ForceUnroll] for (uint s = 0; s < SH; s++) p.scores[(uint64_t(t - p.row0) * SH + s) * NG + g] = best[s];
#endif
}
#endif
#endif
#endif

#ifdef KERNEL_INDEX_SELECT
groupshared int sSel[KG];   // the picked groups, in output order
groupshared uint sCount;
#if SELECT_SG
// SELECT_SG (subgroup operations, #2689): a row with more than KG candidate groups (no CAND_GROUP) keeps its keys in registers (SS_KEYS
// per thread, strided: group tid + s * WG; 0 = read from the scores again) and finds the KG-th best key exactly in three radix passes of
// 11, 11 and 10 bits (2048 bins, suffix sums through subgroup prefix sums), instead of radix_select's four 8-bit passes over the row
// in memory. The groups above it and the ties at it are marked in two bitmaps, then listed in index order (popcount prefix sums):
// the same output as the portable form.
#define SS_BINS 2048u
#define SS_BPT (SS_BINS / WG)
#define SS_WAVES (WG / SG)
#define SS_WORDS ((NG + 31) / 32)
groupshared uint sBins[2 * SS_BINS];   // two buffers: pass q counts into (q & 1), clearing the other one for the next pass
groupshared uint sWaveGt[SS_WAVES];
groupshared uint sWaveEq[SS_WAVES];
groupshared uint sGtBits[SS_WORDS];
groupshared uint sEqBits[SS_WORDS];
groupshared uint sSsPrefix;
groupshared uint sSsRemaining;

// The sum of the subgroup totals before thread tid's subgroup (a prefix sum over lanes; SS_WAVES <= SG, see the host).
#define SS_WAVES_BEFORE(tid, totals) WaveReadLaneAt(WavePrefixSum((tid) % SG < SS_WAVES ? totals[(tid) % SG] : 0u), (tid) / SG)

// Exclusive prefix sums of gt and eq over the workgroup's threads (every thread calls it; ends with a barrier).
void ss_scan_pair(uint tid, uint gt, uint eq, out uint gtBefore, out uint eqBefore)
{
    uint lane = tid % SG;
    gtBefore = WavePrefixSum(gt);
    eqBefore = WavePrefixSum(eq);
    if (lane == SG - 1u)
    {
        sWaveGt[tid / SG] = gtBefore + gt;
        sWaveEq[tid / SG] = eqBefore + eq;
    }
    GroupMemoryBarrierWithGroupSync();
    gtBefore += SS_WAVES_BEFORE(tid, sWaveGt);
    eqBefore += SS_WAVES_BEFORE(tid, sWaveEq);
    GroupMemoryBarrierWithGroupSync();
}
#endif
#if CAND_FORCED
groupshared uint sOffsets[WG];          // per thread: the candidates before its chunk of positions
groupshared uint sVisible;              // the row's candidate positions
#elif CAND_GROUP > 0
groupshared int sGroups[CAND_GROUPS];   // the listed candidate groups, ascending
groupshared uint sVisible;              // the row's visible candidate positions
#endif

[shader("compute")]
[numthreads(WG, 1, 1)]
void index_select(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform IndexerParams p)
{
    uint t = gid.x / SH + p.row0;
    uint head = gid.x % SH;
    uint tid = ltid.x;
    uint slot;
    uint L = SL_UNIFORM(visible_keys(p, t, slot));   // guards the selection's barriers (WGSL uniformity, #2146)
    uint candidates = candidate_groups(L);
#if CAND_FORCED
    // Count the candidates per chunk of positions, then list them all in ascending order when there are at most KG.
    build_candidate_bits(p, t, tid);
    uint span = (L + WG - 1) / WG;
    uint from = min(tid * span, L);
    uint to = min(from + span, L);
    uint members = 0;
    for (uint j = from; j < to; j++)
    {
        members += is_member(j, L) ? 1 : 0;
    }
    sOffsets[tid] = members;
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0)
    {
        uint total = 0;
        for (uint i = 0; i < WG; i++)
        {
            uint n = sOffsets[i];
            sOffsets[i] = total;
            total += n;
        }
        sVisible = total;
    }
    GroupMemoryBarrierWithGroupSync();
    bool listed = SL_UNIFORM(sVisible <= KG);   // uniform (SL_UNIFORM: a workgroup read, non-uniform to WGSL's analysis)
    if (listed)
    {
        uint at = sOffsets[tid];
        for (uint j = from; j < to; j++)
        {
            if (is_member(j, L))
            {
                sSel[at++] = int(j);
            }
        }
        if (tid == 0)
        {
            sCount = sVisible;
        }
    }
#elif CAND_GROUP > 0
    if (tid == 0)
    {
        // The listed groups, sorted and deduplicated, and the number of visible positions in them.
        uint n = 0;
        for (uint i = 0; i < CAND_GROUPS; i++)
        {
            int first = p.cand[uint64_t(t) * CAND_M + i * CAND_GROUP];
            if (first < 0)
            {
                continue;
            }
            int grp = first / CAND_GROUP;
            uint at = n;
            bool seen = false;
            for (uint k = 0; k < n; k++)
            {
                seen = seen || sGroups[k] == grp;
            }
            if (seen)
            {
                continue;
            }
            while (at > 0 && sGroups[at - 1] > grp)
            {
                sGroups[at] = sGroups[at - 1];
                at--;
            }
            sGroups[at] = grp;
            n++;
        }
        uint visible = 0;
        for (uint k = 0; k < n; k++)
        {
            uint first = uint(sGroups[k]) * CAND_GROUP;
            visible += first < L ? min(L - first, uint(CAND_GROUP)) : 0;
        }
        sVisible = visible;
        if (visible <= KG)
        {
            // All of them, ascending.
            uint m = 0;
            for (uint k = 0; k < n; k++)
            {
                for (uint j = uint(sGroups[k]) * CAND_GROUP; j < min(L, uint(sGroups[k] + 1) * CAND_GROUP); j++)
                {
                    sSel[m++] = int(j);
                }
            }
            sCount = m;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    bool listed = SL_UNIFORM(sVisible <= KG);   // uniform: sSel / sCount hold every visible candidate
#else
    bool listed = false;
#endif
    if (listed)
    {
        // nothing to select
    }
    else if (candidates <= KG)
    {
        for (uint i = tid; i < candidates; i += WG)
        {
            sSel[i] = int(i);
        }
        if (tid == 0)
        {
            sCount = candidates;
        }
    }
    else
    {
        float* row = p.scores + (uint64_t(t - p.row0) * SH + head) * NG;
#if SELECT_SG
        // Groups tid + s * WG, s < count.
        uint count = tid < candidates ? (candidates - tid + WG - 1u) / WG : 0u;
#if SS_KEYS
        uint keys[SS_KEYS];
        [ForceUnroll]
        for (uint s = 0; s < SS_KEYS; s++)
        {
            // Unconditional loads (a clamped index) so that they are all in flight at once.
            uint key = radix_key(row[min(tid + s * WG, candidates - 1u)]);
            keys[s] = s < count ? key : 0u;
        }
#define SS_FOR(s) [ForceUnroll] for (uint s = 0; s < SS_KEYS; s++) if (s < count)
#define SS_KEY(s) keys[s]
#else
#define SS_FOR(s) for (uint s = 0; s < count; s++)
#define SS_KEY(s) radix_key(row[tid + s * WG])
#endif
        // The KG-th best key: bits 21-31, 10-20, then 0-9 of the keys that match the bits found so far.
        uint prefix = 0u;
        uint mask = 0u;
        uint remaining = KG;
        for (uint b = tid; b < SS_BINS; b += WG)
        {
            sBins[b] = 0u;
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint pass = 0u; pass < 3u; pass++)
        {
            uint shift = pass == 0u ? 21u : (pass == 1u ? 10u : 0u);
            uint bins = pass == 2u ? 1024u : 2048u;
            uint base = (pass & 1u) * SS_BINS;
            SS_FOR(s)
            {
                uint key = SS_KEY(s);
                if ((key & mask) == prefix)
                {
                    InterlockedAdd(sBins[base + ((key >> shift) & (bins - 1u))], 1u);
                }
            }
            for (uint b = tid; b < SS_BINS; b += WG)
            {
                sBins[(base ^ SS_BINS) + b] = 0u;
            }
            GroupMemoryBarrierWithGroupSync();
            // Thread t sums bins [SS_BINS - (t + 1) SS_BPT, SS_BINS - t SS_BPT), high to low (bins of the last pass above 1024 are empty).
            uint top = SS_BINS - 1u - tid * SS_BPT;
            uint counts[SS_BPT];
            uint sum = 0u;
            [ForceUnroll]
            for (uint i = 0; i < SS_BPT; i++)
            {
                counts[i] = sBins[base + top - i];
                sum += counts[i];
            }
            uint above = WavePrefixSum(sum);
            if (tid % SG == SG - 1u)
            {
                sWaveGt[tid / SG] = above + sum;
            }
            GroupMemoryBarrierWithGroupSync();
            above += SS_WAVES_BEFORE(tid, sWaveGt);
            [ForceUnroll]
            for (uint i = 0; i < SS_BPT; i++)
            {
                if (above < remaining && above + counts[i] >= remaining)
                {
                    sSsPrefix = prefix | ((top - i) << shift);
                    sSsRemaining = remaining - above;
                }
                above += counts[i];
            }
            GroupMemoryBarrierWithGroupSync();
            prefix = sSsPrefix;
            remaining = sSsRemaining;
            mask |= (bins - 1u) << shift;
        }
        uint threshold = prefix;
        uint needEq = remaining;
        uint greater = KG - needEq;
        // Mark the groups above the threshold and those at it.
        uint words = (candidates + 31u) / 32u;
        for (uint w = tid; w < words; w += WG)
        {
            sGtBits[w] = 0u;
            sEqBits[w] = 0u;
        }
        GroupMemoryBarrierWithGroupSync();
        SS_FOR(s)
        {
            uint key = SS_KEY(s);
            uint g = tid + s * WG;
            if (key > threshold)
            {
                InterlockedOr(sGtBits[g / 32u], 1u << (g % 32u));
            }
            else if (key == threshold)
            {
                InterlockedOr(sEqBits[g / 32u], 1u << (g % 32u));
            }
        }
        GroupMemoryBarrierWithGroupSync();
        // List them in index order: thread t takes words [t * span, (t + 1) * span).
        uint span = (words + WG - 1u) / WG;
        uint first = min(tid * span, words);
        uint last = min(first + span, words);
        uint gt = 0u;
        uint eq = 0u;
        for (uint w = first; w < last; w++)
        {
            gt += countbits(sGtBits[w]);
            eq += countbits(sEqBits[w]);
        }
        uint gtSlot;
        uint eqRank;
        ss_scan_pair(tid, gt, eq, gtSlot, eqRank);
        for (uint w = first; w < last; w++)
        {
            uint bits = sGtBits[w];
            while (bits != 0u)
            {
                uint bit = firstbitlow(bits);
                bits &= bits - 1u;
                sSel[gtSlot] = int(w * 32u + bit);
                gtSlot++;
            }
            bits = eqRank < needEq ? sEqBits[w] : 0u;
            while (bits != 0u)
            {
                uint bit = firstbitlow(bits);
                bits &= bits - 1u;
                if (eqRank < needEq)
                {
                    sSel[greater + eqRank] = int(w * 32u + bit);
                }
                eqRank++;
            }
        }
#else
        uint threshold;
        uint needEq;
        radix_threshold(tid, row, 1, candidates, KG, threshold, needEq);
        uint greater = KG - needEq;
        uint chunk = (candidates + WG - 1) / WG;
        uint begin = min(tid * chunk, candidates);
        uint end = min(begin + chunk, candidates);
        uint gtSlot;
        uint eqRank;
        radix_ranks(tid, row, 1, begin, end, threshold, gtSlot, eqRank);
        for (uint g = begin; g < end; g++)
        {
            uint key = radix_key(row[g]);
            if (key > threshold)
            {
                sSel[gtSlot] = int(g);
                gtSlot++;
            }
            else if (key == threshold)
            {
                if (eqRank < needEq)
                {
                    sSel[greater + eqRank] = int(g);
                }
                eqRank++;
            }
        }
#endif
        if (tid == 0)
        {
            sCount = KG;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    int* out = p.out + (uint64_t(t) * SH + head) * WIDTH;
    uint count = sCount;
    for (uint i = tid; i < WIDTH; i += WG)
    {
        int position = -1;
        if (i < BUDGET)
        {
            uint entry = i / GROUP;
            if (entry < count)
            {
                uint j = uint(sSel[entry]) * GROUP + i % GROUP;
                position = j < L ? int(j) : -1;
            }
        }
        else
        {
            uint j = candidates * GROUP + (i - BUDGET);   // the tail: the incomplete group's visible positions
            position = j < L ? int(j) : -1;
        }
        out[i] = position;
    }
}
#endif
