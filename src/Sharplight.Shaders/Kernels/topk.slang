// Top-k along one axis of a dense f32 tensor viewed as [outer, LEN, INNER]; one row = one (outer, inner) pair.
// Output order (ONNX sorted=1): best value first, ties broken by the lower index; NaN ranks as the largest value,
// -0 equals +0. Values are re-read from x, so they are bit-exact copies of the input.
// Macros: LEN K INNER LARGEST (1 = largest, 0 = smallest).
//   topk_rows:     one workgroup of WG threads per row (radix select of the k-th key, ordered collection, bitonic sort).
//                  Macros: WG (power of two, 256), P2 (power of two >= K). Uses only shared memory and barriers.
//   topk_rows_sg:  K <= WG with subgroup operations: an 11-bit radix pass, the k-th key's bin and the ones above it ranked by
//                  subgroup-sorted lists (long rows, #435). Macros of topk_rows plus ROW_KEYS.
//   topk_subgroup: one subgroup (SG lanes) per row for small K (<= 16): per-lane sorted lists merged by subgroup reductions.
//   topk_serial:   one thread per row (O(K * LEN)); only with DYNAMIC, for k beyond the shared-memory sort.
// DYNAMIC = 1: LEN and K are push constants (p.len, p.k: a symbolic axis or k, e.g. k = min(200, detections)), K <= LEN; the
// macros K and P2 then give the bound of k. topk_rows and topk_serial only.
// Grid: x * 65535 + y covers the rows; rows beyond p.rows return immediately.
#include "common.slang"
// The radix selection compares topk_key (declared below; Slang resolves global declarations in any order).
#define RADIX_KEY(v) topk_key(v)
#include "radix_select.slang"

#ifndef DYNAMIC
#define DYNAMIC 0
#endif

#if DYNAMIC
struct TopKParams { float* x; float* vals; int* idx; uint rows; uint len; uint k; };
#define TOPK_LEN(p) (p.len)
#define TOPK_K(p) min(p.k, p.len)
#else
struct TopKParams { float* x; float* vals; int* idx; uint rows; };
#define TOPK_LEN(p) uint(LEN)
#define TOPK_K(p) uint(K)
#endif

// Order-preserving key: larger key = better element (for LARGEST = 0 the order is reversed).
uint topk_key(float v)
{
#if LARGEST
    return radix_key(v);
#else
    return ~radix_key(v);
#endif
}

uint topk_row(uint3 gid) { return gid.y * 65535u + gid.x; }
uint64_t topk_in_base(uint row, uint len) { return uint64_t(row / INNER) * (uint64_t(len) * INNER) + (row % INNER); }
uint64_t topk_out_base(uint row, uint k) { return uint64_t(row / INNER) * (uint64_t(k) * INNER) + (row % INNER); }

#ifdef KERNEL_TOPK_ROWS
groupshared uint sKey[P2];
groupshared uint sIdx[P2];

[shader("compute")]
[numthreads(WG, 1, 1)]
void topk_rows(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform TopKParams p)
{
    uint row = topk_row(gid);
    if (row >= p.rows)
    {
        return;
    }

    uint tid = ltid.x;
    uint len = TOPK_LEN(p);
    uint kSel = TOPK_K(p);
    if (kSel == 0u)
    {
        return;
    }

    float* xr = p.x + topk_in_base(row, len);

    // 1. Radix select: the key T of the k-th best element and the number of elements equal to T that belong to the top k.
    uint threshold;
    uint needEq;
    radix_threshold(tid, xr, INNER, len, kSel, threshold, needEq);
    uint greater = kSel - needEq;

    // 2. Ordered collection: thread t owns the contiguous chunk [t*C, (t+1)*C); elements equal to the threshold are
    //    taken in index order (lowest indices win ties), elements above it all go into slots [0, greater).
    uint chunk = (len + WG - 1) / WG;
    uint begin = min(tid * chunk, len);
    uint end = min(begin + chunk, len);
    uint gtSlot;
    uint eqRank;
    radix_ranks(tid, xr, INNER, begin, end, threshold, gtSlot, eqRank);
    for (uint j = begin; j < end; j++)
    {
        uint k = topk_key(xr[uint64_t(j) * INNER]);
        if (k > threshold)
        {
            sKey[gtSlot] = k;
            sIdx[gtSlot] = j;
            gtSlot++;
        }
        else if (k == threshold)
        {
            if (eqRank < needEq)
            {
                sKey[greater + eqRank] = k;
                sIdx[greater + eqRank] = j;
            }
            eqRank++;
        }
    }
    for (uint s = kSel + tid; s < P2; s += WG)
    {
        sKey[s] = 0u;
        sIdx[s] = 0xFFFFFFFFu;
    }
    GroupMemoryBarrierWithGroupSync();

    // 3. Bitonic sort of the P2 slots, best first (key descending, index ascending; padding sorts last).
    for (uint size = 2; size <= P2; size <<= 1)
    {
        for (uint stride = size >> 1; stride > 0; stride >>= 1)
        {
            for (uint i = tid; i < P2; i += WG)
            {
                uint partner = i ^ stride;
                if (partner > i)
                {
                    uint ka = sKey[i];
                    uint kb = sKey[partner];
                    uint ia = sIdx[i];
                    uint ib = sIdx[partner];
                    bool partnerBetter = kb > ka || (kb == ka && ib < ia);
                    bool bestFirst = (i & size) == 0;
                    if (partnerBetter == bestFirst)
                    {
                        sKey[i] = kb;
                        sKey[partner] = ka;
                        sIdx[i] = ib;
                        sIdx[partner] = ia;
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    uint64_t ob = topk_out_base(row, kSel);
    for (uint r = tid; r < kSel; r += WG)
    {
        uint j = sIdx[r];
        p.vals[ob + uint64_t(r) * INNER] = xr[uint64_t(j) * INNER];
        p.idx[ob + uint64_t(r) * INNER] = int(j);
    }
}
#endif

#ifdef KERNEL_TOPK_ROWS_SG
// topk_rows for long rows with subgroup operations (#435). A single row of yolov10n (k = 300 of 8400 / 24000) took 31 / 53 us in
// topk_rows: ~140 barriers (Hillis-Steele scans, 45 bitonic stages) and six passes over the row, on one SM. Here (K <= WG):
//  1. Thread t holds the keys of elements t, t + WG, ... (coalesced; with ROW_KEYS = their count, a static LEN, in registers, so the
//     row is read once). One radix pass over the top 11 key bits (2048 bins, WavePrefixSum suffix sums) finds the bin B of the k-th key.
//  2. When the elements of B and of the bins above it number at most WG (B is a quarter octave of the values, so this is the usual
//     case), they are collected in any order; the top k by (key descending, index ascending) of that set are the result.
//     Otherwise the low 21 bits are selected over the whole row (8, 8, 5 bits) and the k elements are collected as in topk_rows
//     (contiguous chunks re-read in index order, so equal keys at the threshold go to the lowest indices).
//  3. Ranks: each subgroup sorts its items (one per thread) by a bitonic network over lanes; every (item, other subgroup's list)
//     pair is a binary search, spread over the workgroup and summed per item. An item's rank is its output position.
// The result is the one of topk_rows (the same elements in the same order, values re-read from x). Three to five barriers
// besides the passes. Macros: those of topk_rows plus SG (subgroup size, a power of two dividing 256) and ROW_KEYS (keys per thread
// kept in registers, 0 = re-read from x).
#ifndef ROW_KEYS
#define ROW_KEYS 0
#endif
#define TKS_WAVES (WG / SG)
#define TKS_BINS0 2048u
#define TKS_SHIFT0 21u
#define TKS_BPT (2048 / WG)
groupshared uint sHist0[TKS_BINS0];
groupshared uint sWaveGt[TKS_WAVES];
groupshared uint sWaveEq[TKS_WAVES];
groupshared uint sBinCount;
groupshared uint sItemCount;
// Collected items (key, index); thread t later stores its subgroup's t-th sorted item at t (it read item t itself first).
groupshared uint2 sItems[WG];
groupshared uint sRank[WG];

// (ka, ia) ranks before (kb, ib): larger key, or the same key and a lower index.
bool tks_better(uint ka, uint ia, uint kb, uint ib)
{
    return ka > kb || (ka == kb && ia < ib);
}

// Exclusive workgroup prefix sums of gt and eq over the threads (tid order). Every thread of the workgroup must call it.
void tks_scan_pair(uint tid, uint gt, uint eq, out uint gtBefore, out uint eqBefore)
{
    uint gtIn = WavePrefixSum(gt);
    uint eqIn = WavePrefixSum(eq);
    if (tid % SG == SG - 1u)
    {
        sWaveGt[tid / SG] = gtIn + gt;
        sWaveEq[tid / SG] = eqIn + eq;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint w = 0u; w < tid / SG; w++)
    {
        gtIn += sWaveGt[w];
        eqIn += sWaveEq[w];
    }
    gtBefore = gtIn;
    eqBefore = eqIn;
}

// The bin of a pass over `bins` (<= 256) counts in sHist0[base, base + bins) that holds the remaining-th best candidate: extends sPrefix
// by it and leaves in sRemaining how many of the bin's elements are still to take. Every thread must call it after the counts' barrier.
void tks_select(uint tid, uint base, uint bins, uint shift, uint prefix, uint remaining)
{
    // Thread t < bins takes bin bins - 1 - t: inclusive sums over t count the candidates in that bin and the ones above it.
    uint c = tid < bins ? sHist0[base + bins - 1u - tid] : 0u;
    uint inclusive = WavePrefixSum(c) + c;
    if (tid < 256u && tid % SG == SG - 1u)
    {
        sWaveGt[tid / SG] = inclusive;
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid < bins)
    {
        for (uint w = 0u; w < tid / SG; w++)
        {
            inclusive += sWaveGt[w];
        }
        uint above = inclusive - c;
        if (above < remaining && inclusive >= remaining)
        {
            sPrefix = prefix | ((bins - 1u - tid) << shift);
            sRemaining = remaining - above;
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

// Ranks of the items of threads [0, n) (n <= WG; the others hold padding (0, ~0), which ranks after every item). The subgroups holding
// items sort them best first by a bitonic network over lanes, so afterwards thread t holds its subgroup's (t % SG)-th item, and the
// returned rank is that item's. Every thread must call it; sRank and sItems are overwritten.
uint tks_rank(uint tid, uint n, inout uint key, inout uint idx)
{
    uint lane = tid % SG;
    uint lists = (n + SG - 1u) / SG;
    if (tid / SG < lists)
    {
        for (uint size = 2u; size <= SG; size <<= 1u)
        {
            for (uint stride = size >> 1u; stride > 0u; stride >>= 1u)
            {
                uint otherKey = WaveReadLaneAt(key, lane ^ stride);
                uint otherIdx = WaveReadLaneAt(idx, lane ^ stride);
                // The lower lane of a pair keeps the better item in a best-first run (every run of the last stage is best first).
                bool bestFirst = (lane & size) == 0u || size == SG;
                bool keepBetter = ((lane & stride) == 0u) == bestFirst;
                if (tks_better(otherKey, otherIdx, key, idx) == keepBetter)
                {
                    key = otherKey;
                    idx = otherIdx;
                }
            }
        }
        sItems[tid] = uint2(key, idx);
        sRank[tid] = lane;
    }
    GroupMemoryBarrierWithGroupSync();
    // Block b = (list i, list o): lane l counts the items of list o better than item l of list i (they are sorted, so a binary search).
    for (uint b = tid / SG; b < lists * lists; b += TKS_WAVES)
    {
        uint i = b / lists;
        uint o = b - i * lists;
        if (o != i)
        {
            uint2 me = sItems[i * SG + lane];
            uint first = o * SG;
            uint count = 0u;
            for (uint step = SG / 2u; step > 0u; step >>= 1u)
            {
                uint2 e = sItems[first + count + step - 1u];
                count += tks_better(e.x, e.y, me.x, me.y) ? step : 0u;
            }
            if (count == SG - 1u)
            {
                uint2 e = sItems[first + SG - 1u];
                count += tks_better(e.x, e.y, me.x, me.y) ? 1u : 0u;
            }
            if (count > 0u)
            {
                InterlockedAdd(sRank[i * SG + lane], count);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    return tid < lists * SG ? sRank[tid] : 0xFFFFFFFFu;
}

// Radix passes over the low 21 bits (8, 8 and 5 bits): pass q counts into sHist0[(q & 1) * 256, ...), clearing the other buffer (read
// by the previous pass's tks_select) for the next pass. Both buffers must be zero on entry. LOOP / KEY: the elements of this thread.
#define TKS_LOW_PASSES(LOOP, KEY)                                                                        \
    for (uint pass = 0u; pass < 3u; pass++)                                                              \
    {                                                                                                    \
        uint width = pass < 2u ? 8u : 5u;                                                                \
        uint shift = pass == 0u ? 13u : (pass == 1u ? 5u : 0u);                                         \
        uint mask = ~((1u << (shift + width)) - 1u);                                                     \
        uint base = (pass & 1u) * 256u;                                                                  \
        uint prefix = sPrefix;                                                                           \
        uint remaining = sRemaining;                                                                     \
        LOOP                                                                                             \
        {                                                                                                \
            uint key = KEY;                                                                              \
            if ((key & mask) == prefix)                                                                  \
            {                                                                                            \
                InterlockedAdd(sHist0[base + ((key >> shift) & ((1u << width) - 1u))], 1u);              \
            }                                                                                            \
        }                                                                                                \
        if (tid < 256u && pass > 0u)                                                                     \
        {                                                                                                \
            sHist0[(base ^ 256u) + tid] = 0u;                                                            \
        }                                                                                                \
        GroupMemoryBarrierWithGroupSync();                                                               \
        tks_select(tid, base, 1u << width, shift, prefix, remaining);                                    \
    }

[shader("compute")]
[numthreads(WG, 1, 1)]
void topk_rows_sg(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform TopKParams p)
{
    uint row = topk_row(gid);
    if (row >= p.rows)
    {
        return;
    }

    uint tid = ltid.x;
    uint len = TOPK_LEN(p);
    uint kSel = TOPK_K(p);
    if (kSel == 0u)
    {
        return;
    }

    float* xr = p.x + topk_in_base(row, len);
    // Elements tid + s * WG, s < count.
    uint count = tid < len ? (len - tid + WG - 1u) / WG : 0u;
#if ROW_KEYS
    uint keys[ROW_KEYS];
    [ForceUnroll]
    for (uint s = 0; s < ROW_KEYS; s++)
    {
        keys[s] = s < count ? topk_key(xr[uint64_t(tid + s * WG) * INNER]) : 0u;
    }
#define TKS_FOR(s) [ForceUnroll] for (uint s = 0; s < ROW_KEYS; s++) if (s < count)
#define TKS_KEY(s) keys[s]
#else
#define TKS_FOR(s) for (uint s = 0; s < count; s++)
#define TKS_KEY(s) topk_key(xr[uint64_t(tid + s * WG) * INNER])
#endif

    // 1. The top 11 bits: bin B of the k-th key. Thread t sums the counts of bins [2048 - (t+1) BPT, 2048 - t BPT) (high to low).
    for (uint b = tid; b < TKS_BINS0; b += WG)
    {
        sHist0[b] = 0u;
    }
    if (tid == 0u)
    {
        sItemCount = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    TKS_FOR(s)
    {
        InterlockedAdd(sHist0[TKS_KEY(s) >> TKS_SHIFT0], 1u);
    }
    GroupMemoryBarrierWithGroupSync();
    {
        uint top = TKS_BINS0 - 1u - tid * TKS_BPT;
        uint counts[TKS_BPT];
        uint sum = 0u;
        [ForceUnroll]
        for (uint i = 0; i < TKS_BPT; i++)
        {
            counts[i] = sHist0[top - i];
            sum += counts[i];
        }
        uint above = WavePrefixSum(sum);
        if (tid % SG == SG - 1u)
        {
            sWaveGt[tid / SG] = above + sum;
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint w = 0u; w < tid / SG; w++)
        {
            above += sWaveGt[w];
        }
        [ForceUnroll]
        for (uint i = 0; i < TKS_BPT; i++)
        {
            if (above < kSel && above + counts[i] >= kSel)
            {
                sPrefix = (top - i) << TKS_SHIFT0;
                sRemaining = kSel - above;
                sBinCount = counts[i];
            }
            above += counts[i];
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint bin = sPrefix >> TKS_SHIFT0;
    uint n = SL_UNIFORM(kSel - sRemaining + sBinCount);   // picks the branch with barriers: workgroup reads, non-uniform to WGSL (#2146)
    uint key = 0u;
    uint idx = 0xFFFFFFFFu;
    if (n <= WG)
    {
        // 2a. Every element of B and above, in any order.
        TKS_FOR(s)
        {
            uint k = TKS_KEY(s);
            if ((k >> TKS_SHIFT0) >= bin)
            {
                uint slot;
                InterlockedAdd(sItemCount, 1u, slot);
                sItems[slot] = uint2(k, tid + s * WG);
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    else
    {
        // 2b. The low 21 bits over the whole row, then the ordered collection of topk_rows: thread t's contiguous chunk of the row,
        //     elements above the threshold into items [0, greater), the first needEq equal to it after them.
        for (uint b = tid; b < 512u; b += WG)
        {
            sHist0[b] = 0u;
        }
        GroupMemoryBarrierWithGroupSync();
        TKS_LOW_PASSES(TKS_FOR(s), TKS_KEY(s))
        uint threshold = sPrefix;
        uint needEq = sRemaining;
        uint greater = kSel - needEq;
        uint chunk = (len + WG - 1u) / WG;
        uint begin = min(tid * chunk, len);
        uint end = min(begin + chunk, len);
        uint gt = 0u;
        uint eq = 0u;
        for (uint j = begin; j < end; j++)
        {
            uint k = topk_key(xr[uint64_t(j) * INNER]);
            gt += k > threshold ? 1u : 0u;
            eq += k == threshold ? 1u : 0u;
        }
        uint gtSlot;
        uint eqRank;
        tks_scan_pair(tid, gt, eq, gtSlot, eqRank);
        if (gt > 0u || (eq > 0u && eqRank < needEq))
        {
            for (uint j = begin; j < end; j++)
            {
                uint k = topk_key(xr[uint64_t(j) * INNER]);
                if (k > threshold)
                {
                    sItems[gtSlot] = uint2(k, j);
                    gtSlot++;
                }
                else if (k == threshold)
                {
                    if (eqRank < needEq)
                    {
                        sItems[greater + eqRank] = uint2(k, j);
                    }
                    eqRank++;
                }
            }
        }
        n = kSel;
        GroupMemoryBarrierWithGroupSync();
    }

    // 3. Ranks of the n items; the first kSel are the output.
    if (tid < n)
    {
        uint2 item = sItems[tid];
        key = item.x;
        idx = item.y;
    }
    uint rank = tks_rank(tid, n, key, idx);
    if (rank < kSel)
    {
        uint64_t o = topk_out_base(row, kSel) + uint64_t(rank) * INNER;
        p.vals[o] = xr[uint64_t(idx) * INNER];
        p.idx[o] = int(idx);
    }
}
#endif

#ifdef KERNEL_TOPK_SUBGROUP
[shader("compute")]
[numthreads(SG, 1, 1)]
void topk_subgroup(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform TopKParams p)
{
    uint row = topk_row(gid);
    if (row >= p.rows)
    {
        return;
    }

    uint lane = ltid.x;
    float* xr = p.x + topk_in_base(row, LEN);

    // Each lane keeps its best K elements (over indices lane, lane + SG, ...) sorted best first; indices arrive in
    // increasing order, so an equal key goes behind the ones already kept.
    uint keys[K];
    uint ids[K];
    for (uint s = 0; s < K; s++)
    {
        keys[s] = 0u;
        ids[s] = 0xFFFFFFFFu;
    }
    uint count = 0u;
    for (uint j = lane; j < LEN; j += SG)
    {
        uint k = topk_key(xr[uint64_t(j) * INNER]);
        if (count == K && k <= keys[K - 1])
        {
            continue;
        }
        uint pos = count < K ? count : K - 1;
        count = min(count + 1u, uint(K));
        while (pos > 0 && keys[pos - 1] < k)
        {
            keys[pos] = keys[pos - 1];
            ids[pos] = ids[pos - 1];
            pos--;
        }
        keys[pos] = k;
        ids[pos] = j;
    }

    // K rounds: the best list head across the subgroup wins and is popped from its lane.
    uint64_t ob = topk_out_base(row, K);
    for (uint r = 0; r < K; r++)
    {
        uint best = WaveActiveMax(keys[0]);
        uint winner = WaveActiveMin(keys[0] == best ? ids[0] : 0xFFFFFFFFu);
        if (ids[0] == winner)
        {
            p.vals[ob + uint64_t(r) * INNER] = xr[uint64_t(winner) * INNER];
            p.idx[ob + uint64_t(r) * INNER] = int(winner);
            for (uint s = 0; s + 1 < K; s++)
            {
                keys[s] = keys[s + 1];
                ids[s] = ids[s + 1];
            }
            keys[K - 1] = 0u;
            ids[K - 1] = 0xFFFFFFFFu;
        }
    }
}
#endif

#ifdef KERNEL_TOPK_SOFTMAX
// Mixture-of-experts routing in one launch: the softmax of a row of LEN router logits (as rows.slang's softmax: same lanes, same
// sums, so the same probabilities), the top K of the probabilities (as topk_subgroup) and, with NORM, the selected probabilities
// divided by NORM_SCALE * their sum + NORM_BIAS (ReduceSum, Scale and Div of the router). One subgroup per row; INNER = 1.
// SELECTED_SOFTMAX (not with NORM): the other order (gpt-oss): the top K of the logits, then the softmax of the K selected logits (as
// rows.slang's softmax of the [rows, K] values: the same lanes hold the same values, so the same sums).
// ROW_SLOTS = LEN / SG (LEN a multiple of SG, at most 32 slots) keeps the row in registers and selects by subgroup argmax rounds, else
// per-lane sorted lists (dynamically indexed, so in local memory: ~15 us for 512 logits on Blackwell). The same result either way.
// Writes vals [rows, K] (normalized with NORM) and idx [rows, K].
#ifndef ROW_SLOTS
#define ROW_SLOTS 0
#endif
#ifndef NORM
#define NORM 0
#endif
#ifndef SELECTED_SOFTMAX
#define SELECTED_SOFTMAX 0
#endif
[shader("compute")]
[numthreads(SG, 1, 1)]
void topk_softmax(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform TopKParams p)
{
    uint row = topk_row(gid);
    if (row >= p.rows)
    {
        return;
    }

    uint lane = ltid.x;
    float* xr = p.x + uint64_t(row) * LEN;
    float picked[K];
    uint pickedIds[K];
#if ROW_SLOTS
    // The row in registers (ROW_SLOTS = LEN / SG values per lane, element lane + s * SG in slot s, statically indexed), the same
    // softmax sums in the same order as the loops below; then K rounds of a subgroup argmax over the lanes' best untaken slots
    // (key descending, index ascending: the order of the per-lane lists below, so the same selection).
    float xv[ROW_SLOTS];
    [ForceUnroll]
    for (uint s = 0; s < ROW_SLOTS; s++)
    {
        xv[s] = xr[lane + s * SG];
    }
#if !SELECTED_SOFTMAX
    float m = -3.4028235e38;
    [ForceUnroll]
    for (uint s = 0; s < ROW_SLOTS; s++)
    {
        m = max(m, xv[s]);
    }
    m = WaveActiveMax(m);
    float sum = 0;
    [ForceUnroll]
    for (uint s = 0; s < ROW_SLOTS; s++)
    {
        sum += exp(xv[s] - m);
    }
    sum = WaveActiveSum(sum);
    float inv = 1.0 / sum;
    [ForceUnroll]
    for (uint s = 0; s < ROW_SLOTS; s++)
    {
        xv[s] = exp(xv[s] - m) * inv;
    }
#endif
    uint kv[ROW_SLOTS];
    [ForceUnroll]
    for (uint s = 0; s < ROW_SLOTS; s++)
    {
        kv[s] = topk_key(xv[s]);
    }
    uint taken = 0u;
    [ForceUnroll]
    for (uint r = 0; r < K; r++)
    {
        bool has = false;
        uint bestKey = 0u;
        uint bestSlot = 0u;
        float bestValue = 0.0;
        [ForceUnroll]
        for (uint s = 0; s < ROW_SLOTS; s++)
        {
            bool better = (taken & (1u << s)) == 0u && (!has || kv[s] > bestKey);
            bestKey = better ? kv[s] : bestKey;
            bestSlot = better ? s : bestSlot;
            bestValue = better ? xv[s] : bestValue;
            has = has || better;
        }
        uint bestId = has ? lane + bestSlot * SG : 0xFFFFFFFFu;
        uint best = WaveActiveMax(has ? bestKey : 0u);
        uint winner = WaveActiveMin(has && bestKey == best ? bestId : 0xFFFFFFFFu);
        bool mine = bestId == winner;
        picked[r] = WaveActiveSum(mine ? bestValue : 0.0);
        pickedIds[r] = winner;
        if (mine)
        {
            taken |= 1u << bestSlot;
        }
    }
#else
#if !SELECTED_SOFTMAX
    float m = -3.4028235e38;
    for (uint j = lane; j < LEN; j += SG) m = max(m, xr[j]);
    m = WaveActiveMax(m);
    float sum = 0;
    for (uint j = lane; j < LEN; j += SG) sum += exp(xr[j] - m);
    sum = WaveActiveSum(sum);
    float inv = 1.0 / sum;
#endif

    uint keys[K];
    uint ids[K];
    float probs[K];
    for (uint s = 0; s < K; s++)
    {
        keys[s] = 0u;
        ids[s] = 0xFFFFFFFFu;
        probs[s] = 0.0;
    }
    uint count = 0u;
    for (uint j = lane; j < LEN; j += SG)
    {
#if SELECTED_SOFTMAX
        float v = xr[j];
#else
        float v = exp(xr[j] - m) * inv;
#endif
        uint k = topk_key(v);
        if (count == K && k <= keys[K - 1])
        {
            continue;
        }
        uint pos = count < K ? count : K - 1;
        count = min(count + 1u, uint(K));
        while (pos > 0 && keys[pos - 1] < k)
        {
            keys[pos] = keys[pos - 1];
            ids[pos] = ids[pos - 1];
            probs[pos] = probs[pos - 1];
            pos--;
        }
        keys[pos] = k;
        ids[pos] = j;
        probs[pos] = v;
    }

    // K rounds: the best list head across the subgroup wins and is popped from its lane; every lane keeps the selected values.
    for (uint r = 0; r < K; r++)
    {
        uint best = WaveActiveMax(keys[0]);
        uint winner = WaveActiveMin(keys[0] == best ? ids[0] : 0xFFFFFFFFu);
        bool mine = ids[0] == winner;
        picked[r] = WaveActiveSum(mine ? probs[0] : 0.0);
        pickedIds[r] = winner;
        if (mine)
        {
            for (uint s = 0; s + 1 < K; s++)
            {
                keys[s] = keys[s + 1];
                ids[s] = ids[s + 1];
                probs[s] = probs[s + 1];
            }
            keys[K - 1] = 0u;
            ids[K - 1] = 0xFFFFFFFFu;
            probs[K - 1] = 0.0;
        }
    }

#endif

    float denominator = 1.0;
#if NORM
    float total = 0.0;
    for (uint r = 0; r < K; r++) total += picked[r];
    denominator = total * NORM_SCALE + NORM_BIAS;
#endif
#if SELECTED_SOFTMAX
    // rows.slang's softmax over the K values, lane r holding the r-th (the other lanes contribute its initial values).
    float selected = picked[0];
    for (uint r = 1; r < K; r++) selected = lane == r ? picked[r] : selected;
    float selectedMax = WaveActiveMax(lane < K ? selected : -3.4028235e38);
    float selectedSum = WaveActiveSum(lane < K ? exp(selected - selectedMax) : 0.0);
    float selectedInv = 1.0 / selectedSum;
#endif
    if (lane < K)
    {
        uint64_t o = uint64_t(row) * K + lane;
        float v = picked[0];
        for (uint r = 1; r < K; r++) v = lane == r ? picked[r] : v;
        uint id = pickedIds[0];
        for (uint r = 1; r < K; r++) id = lane == r ? pickedIds[r] : id;
#if SELECTED_SOFTMAX
        v = exp(v - selectedMax) * selectedInv;
#endif
#if NORM
        p.vals[o] = v / denominator;
#else
        p.vals[o] = v;
#endif
        p.idx[o] = int(id);
    }
}
#endif

#ifdef KERNEL_TOPK_SERIAL
[shader("compute")]
[numthreads(64, 1, 1)]
void topk_serial(uint3 dtid : SV_DispatchThreadID, uniform TopKParams p)
{
    uint row = dtid.x;
    if (row >= p.rows)
    {
        return;
    }

    uint len = TOPK_LEN(p);
    uint kSel = TOPK_K(p);
    float* xr = p.x + topk_in_base(row, len);
    uint64_t ob = topk_out_base(row, kSel);
    // Selection in rank order: round r takes the best element after the previous pick (key descending, index ascending).
    uint previousKey = 0u;
    uint previousIndex = 0u;
    for (uint r = 0u; r < kSel; r++)
    {
        uint bestKey = 0u;
        uint best = 0xFFFFFFFFu;
        for (uint j = 0u; j < len; j++)
        {
            uint k = topk_key(xr[uint64_t(j) * INNER]);
            bool after = r == 0u || k < previousKey || (k == previousKey && j > previousIndex);
            if (after && (best == 0xFFFFFFFFu || k > bestKey))
            {
                bestKey = k;
                best = j;
            }
        }
        p.vals[ob + uint64_t(r) * INNER] = xr[uint64_t(best) * INNER];
        p.idx[ob + uint64_t(r) * INNER] = int(best);
        previousKey = bestKey;
        previousIndex = best;
    }
}
#endif
