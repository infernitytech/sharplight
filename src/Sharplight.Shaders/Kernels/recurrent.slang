// Recurrent-state kernels: causal depthwise conv with carried state, gated delta rule.
//
// ROLLBACK (multi-sequence rollback form, see RecurrentRollback): two more bindings after the runs table, commits [U, 4] i32
// (replay rows, read bank, tentative flag, 0) and records [S, 2, KR, RW] f32. A run first replays the committed rows of the
// slot's last tentative run from the read bank (state update only, no outputs); a tentative run then stores the state as it is
// after the replay, records its own rows into the other bank and leaves the state unchanged by them.
#include "common.slang"

#ifndef ROLLBACK
#define ROLLBACK 0
#endif
// SNAPSHOT (multi-sequence snapshot form, see RecurrentSnapshots): one more binding after the runs table and the rollback bindings,
// snapshots [U, 2] i32 (k, row): a run with k > 0 also stores the state after its first k rows (after a replay) into state row `row`.
#ifndef SNAPSHOT
#define SNAPSHOT 0
#endif
// PAR_MIN (rollback form with the token-parallel conv1d): runs of at least this many rows are computed by conv1d_tokens /
// conv1d_state; conv1d only replays their committed rows first. 0: conv1d serves every run.
#ifndef PAR_MIN
#define PAR_MIN 0
#endif

#if defined(KERNEL_CONV1D) || defined(KERNEL_CONV1D_TOKENS) || defined(KERNEL_CONV1D_STATE)
// ---------------------------------------------------------------------------------------------
// CausalConv1d: x [T, C] (row stride XS), weight [C, KS] f32, state [KS-1, C] f32 (oldest first),
// y dense [T, C]. One thread per channel; walks tokens sequentially and updates the state.
// Macros: C, KS, XS, ACT_SILU, HAS_BIAS (optional bias [C] added before the activation)
struct ConvParams
{
    float* x;
    float* w;
    float* state;
    float* y;
    float* bias;
#if QK_PLANES || QK_ARG
    half* qk;   // the chunked delta rule's q / k planes (conv1d_tokens' QK_PLANES form; QK_ARG: the binding of a form that does not write them)
#endif
#if MULTI_SEQ
    int* runs;   // [U, 4] (slot, first row, row count, first position); grid z = run; state [S, KS-1, C]
#endif
#if ROLLBACK
    int* commits;
    float* records;   // record row: x [C]
#endif
#if SNAPSHOT
    int* snaps;
#endif
    uint T;
#if MULTI_SEQ
    uint U;   // runs in the table (conv1d_tokens looks up the run of each row)
#endif
};

// V16_MIN (#1248, MatrixPrecision.Reduced): from steps of V16_MIN rows (p.T, every run) on, the output channels [V_C0, V_C1) (a delta
// rule's v, read by nothing else) are stored as bf16 (round to nearest even) in the first half of each row's v bytes: channel c of row t at
// 16-bit word 2 t C + V_C0 + c of y, i.e. word 2 t VS0 + (c - V_C0) from v's first element (state16.slang v_load). The other channels
// and smaller steps keep f32. Every conv kernel (the walk, conv1d_tokens) stores through conv_store, so the forms round at one point.
// V16_ALL: at every step (a conv1d_tokens variant the lowering launches only from V16_MIN rows on).
#ifndef V16_MIN
#define V16_MIN 0
#endif
#ifndef V16_ALL
#define V16_ALL 0
#endif
// X16_MIN (#1305, MatrixPrecision.Reduced): from steps of X16_MIN rows (p.T, every run) on, x is bf16 (written so by the in-projection
// GEMM, gemm_fp8_native.cu Y16_MIN): element (t, c) is the 16-bit word t C + c of x's bytes (XS == C). Every conv kernel (the walk with
// its records, conv1d_tokens, conv1d_state) loads through x_load, so the forms see the same values. X16_ALL: at every step (a
// conv1d_tokens variant the lowering launches only from X16_MIN rows on).
#ifndef X16_MIN
#define X16_MIN 0
#endif
#ifndef X16_ALL
#define X16_ALL 0
#endif
#if X16_MIN && XS != C
#error "recurrent.slang: X16_MIN needs a dense x (XS == C)"
#endif
float x_load(ConvParams p, uint t, uint c)
{
#if X16_MIN
    if (X16_ALL || p.T >= X16_MIN) return bf2f(((uint16_t*)p.x)[uint64_t(t) * C + c]);
#endif
    return p.x[uint64_t(t) * XS + c];
}

void conv_store(ConvParams p, uint t, uint c, float s)
{
#if V16_MIN
    if ((V16_ALL || p.T >= V16_MIN) && c >= V_C0 && c < V_C1)
    {
        uint b = asuint(s);
        ((uint16_t*)p.y)[2 * uint64_t(t) * C + V_C0 + c] = (b & 0x7FFFFFFFu) > 0x7F800000u ? uint16_t((b >> 16) | 0x40u) : uint16_t((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
        return;
    }
#endif
    p.y[uint64_t(t) * C + c] = s;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void conv1d(uint3 dtid : SV_DispatchThreadID, uniform ConvParams p)
{
    uint c = dtid.x;
    if (c >= C) return;
#if MULTI_SEQ
    int4 run = int4(p.runs[(dtid.z) * 4], p.runs[(dtid.z) * 4 + 1], p.runs[(dtid.z) * 4 + 2], p.runs[(dtid.z) * 4 + 3]);
    float* state = p.state + uint64_t(run.x) * (KS - 1) * C;
    uint tBeg = uint(run.y), tEnd = uint(run.y + run.z);
    bool fresh = run.w == 0;   // a sequence starting at position 0 starts from zero state
#else
    float* state = p.state;
    uint tBeg = 0, tEnd = p.T;
    bool fresh = false;
#endif
    float win[KS];
    [ForceUnroll] for (int j = 0; j < KS - 1; j++) win[j] = fresh ? 0.0 : state[uint64_t(j) * C + c];
    float wk[KS];
    [ForceUnroll] for (int j = 0; j < KS; j++) wk[j] = p.w[uint64_t(c) * KS + j];
#if ROLLBACK
    int4 cm = int4(p.commits[dtid.z * 4], p.commits[dtid.z * 4 + 1], p.commits[dtid.z * 4 + 2], p.commits[dtid.z * 4 + 3]);
    bool tentative = cm.z != 0;
    float* recIn = p.records + (uint64_t(run.x) * 2 + uint(cm.y)) * KR * RW + c;
    float* recOut = p.records + (uint64_t(run.x) * 2 + uint(1 - cm.y)) * KR * RW + c;
    uint replay = fresh ? 0u : uint(cm.x);
#if PAR_MIN
    // Runs of PAR_MIN rows or more take the token-parallel kernels (after this one): here they only replay their committed
    // rows into the state (never tentative: the lowering keeps PAR_MIN above the record rows).
    if (run.z >= PAR_MIN)
    {
        if (replay == 0) return;
        tEnd = tBeg;
    }
#endif
    for (uint r = 0; r < replay; r++)
    {
        win[KS - 1] = recIn[uint64_t(r) * RW];
        [ForceUnroll] for (int j = 0; j < KS - 1; j++) win[j] = win[j + 1];
    }
    if (tentative)
    {
        [ForceUnroll] for (int j = 0; j < KS - 1; j++) state[uint64_t(j) * C + c] = win[j];
    }
#else
    bool tentative = false;
#endif
#if SNAPSHOT
    int snapK = tentative ? 0 : p.snaps[dtid.z * 2];
    float* snapSt = p.state + uint64_t(p.snaps[dtid.z * 2 + 1]) * (KS - 1) * C;
#endif

    for (uint t = tBeg; t < tEnd; t++)
    {
        win[KS - 1] = x_load(p, t, c);
#if ROLLBACK
        if (tentative) recOut[uint64_t(t - tBeg) * RW] = win[KS - 1];
#endif
        float s = 0;
        [ForceUnroll] for (int j = 0; j < KS; j++) s = fma(win[j], wk[j], s);
#if HAS_BIAS
        s += p.bias[c];
#endif
#if ACT_SILU
        s = s / (1.0 + exp(-s));
#endif
        conv_store(p, t, c, s);
        [ForceUnroll] for (int j = 0; j < KS - 1; j++) win[j] = win[j + 1];
#if SNAPSHOT
        if (snapK > 0 && t + 1 == tBeg + uint(snapK))
        {
            [ForceUnroll] for (int j = 0; j < KS - 1; j++) snapSt[uint64_t(j) * C + c] = win[j];
        }
#endif
    }
    if (!tentative)
    {
        [ForceUnroll] for (int j = 0; j < KS - 1; j++) state[uint64_t(j) * C + c] = win[j];
    }
}

// Token-parallel form for prefill (the loop above walks every token of a run in turn and is latency bound):
// conv1d_tokens computes TOK consecutive outputs of one channel per thread (grid y = token block; single sequence: of the
// whole batch with a sliding window; multi-sequence: of the batch's rows, each looking up its run, so a step with many
// one-row runs launches no empty blocks) from x and the old state; conv1d_state then writes the new state (the last KS-1
// inputs of each run) after a barrier.
#ifndef TOK
#define TOK 8
#endif
// CONV_STATE_LOADS (#1955, multi-sequence conv1d_tokens): every tap of a row loads its input (x inside the row's run, else the run's
// carried state) instead of the windows below, which hold x and the state rows of the block's runs in registers and select each
// tap's carried value over the KS - 1 state rows: TOK x KS x (KS - 1) unrolled selects, ~130K at Evo2's 128-tap HCL filters, which
// Slang did not compile within 20 minutes. Default for filters longer than 16 taps (the short convs of Mamba / delta-net layers keep
// the register windows of #1910).
#ifndef CONV_STATE_LOADS
#define CONV_STATE_LOADS (KS > 16)
#endif

// Input of channel c at run-local index i (negative: from the carried state, zero for a fresh sequence).
float conv_in(ConvParams p, float* state, uint tBeg, bool fresh, int i, uint c)
{
    if (i >= 0) return x_load(p, tBeg + uint(i), c);
    return fresh ? 0.0 : state[uint64_t(KS - 1 + i) * C + c];
}

// QK_PLANES (#1117): the conv also writes the chunked delta rule's q / k operand planes (chunked.slang's qk scratch, which
// delta_chunk_qk writes otherwise): channels [Q_C0, Q_C0 + HK * DK) are q's heads, [K_C0, K_C0 + HK * DK) k's, both multiples of
// DK, and the workgroups are DK wide (CONV_NT), so a q / k workgroup holds one head of every row it computes and L2-normalizes
// it (NORM_Q / EPS_Q, NORM_K / EPS_K, as delta_chunk_qk) before splitting it into PARTS f16 planes of SROWS rows. The grid covers
// 64 rows more than the batch: q / k rows [T, T + 64) are written as zeros (chunk tiles read up to 63 rows past a run's end).
// QK_F32_ROWS > 0: q / k channels keep their f32 outputs only for rows of runs (single sequence: batches) shorter than that, the
// ones the token-by-token delta_rule reads; nothing else reads them.
#ifndef QK_PLANES
#define QK_PLANES 0
#endif
#ifndef CONV_NT
#define CONV_NT 128
#endif
#ifndef QK_F32_ROWS
#define QK_F32_ROWS 0
#endif
#if QK_PLANES
#include "chunk_planes.slang"
#define QK_ROW_PLANE (uint64_t(SROWS) * HK * DK)
groupshared float conv_qk_sum[TOK * (CONV_NT / 32)];
#endif

#if MULTI_SEQ
int4 conv_run_entry(ConvParams p, uint u)
{
    return u < p.U ? int4(p.runs[u * 4], p.runs[u * 4 + 1], p.runs[u * 4 + 2], p.runs[u * 4 + 3]) : int4(0, 0x7FFFFFFF, 0, 0);
}

// The table entries of runs u0 .. u0 + TOK - 1, u0 the run holding row r (runs cover the rows consecutively, in order, the first
// from row 0; entries past the table start at int max). A search in which the lanes of a subgroup test one start each, so U runs
// take ceil(log_lanes U) dependent loads instead of log2 U; the last round loads whole entries, which the lanes then pass on, so
// the block's runs cost no further load level unless they reach past the subgroup's window. Every lane of the subgroup must call
// it with the same r.
// CONV_SUBGROUP 0 (devices without subgroup operations): a binary search, then the entries.
#ifndef CONV_SUBGROUP
#define CONV_SUBGROUP 1
#endif
uint conv_runs_of(ConvParams p, uint r, out int4 rr[TOK])
{
#if !CONV_SUBGROUP
    uint lo = 0, hi = p.U - 1;
    while (lo < hi)
    {
        uint mid = (lo + hi + 1) / 2;
        if (uint(p.runs[mid * 4 + 1]) <= r) lo = mid; else hi = mid - 1;
    }
    [ForceUnroll] for (uint j = 0; j < TOK; j++) rr[j] = conv_run_entry(p, lo + j);
    return lo;
#else
    uint lane = WaveGetLaneIndex(), lanes = WaveGetLaneCount();
    uint lo = 0, n = p.U;
    while (n > lanes)
    {
        uint step = (n + lanes - 1) / lanes;
        bool at = false;
        if (lane * step < n) at = uint(p.runs[(lo + lane * step) * 4 + 1]) <= r;
        // The lanes whose start is at or before r are a prefix (lane 0's start, lo's, always is).
        uint k = WaveActiveCountBits(at) - 1;
        lo += k * step;
        n = min(step, n - k * step);
    }
    int4 mine = conv_run_entry(p, lo + lane);
    uint k = WaveActiveCountBits(lane < n && mine.y <= int(r)) - 1;
    uint u0 = lo + k;
    [ForceUnroll]
    for (uint j = 0; j < TOK; j++)
    {
        if (k + j < lanes)
        {
            rr[j] = WaveReadLaneAt(mine, k + j);
        }
        else
        {
            rr[j] = conv_run_entry(p, u0 + j);
        }
    }
    return u0;
#endif
}
#endif

[shader("compute")]
[numthreads(CONV_NT, 1, 1)]
void conv1d_tokens(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform ConvParams p)
{
    uint c = dtid.x;
#if QK_PLANES
    // 0: not a q / k workgroup, 1: q, 2: k (uniform per workgroup).
    uint c0 = gid.x * CONV_NT;
    uint which = c0 >= Q_C0 && c0 < Q_C0 + HK * DK ? 1u : c0 >= K_C0 && c0 < K_C0 + HK * DK ? 2u : 0u;
#if MULTI_SEQ
    // The run search below is a subgroup operation: only whole workgroups leave before it.
    if (which == 0 && dtid.y * TOK >= p.T) return;
#else
    if (which == 0 && (c >= C || dtid.y * TOK >= p.T)) return;
#endif
#elif !MULTI_SEQ
    if (c >= C) return;
#endif
    float sv[TOK];
    [ForceUnroll] for (uint i = 0; i < TOK; i++) sv[i] = 0.0;
#if MULTI_SEQ
    bool keepRow[TOK];
#endif
#if MULTI_SEQ
    uint r0 = dtid.y * TOK;
    if (r0 < p.T)
    {
        // The runs of the block's rows are u0 .. u0 + TOK - 1 at most (every run has a row). Their table entries, x and the state
        // values the windows need are loaded in at most three levels, all before the first store (#1215: y may alias x as far
        // as the compiler knows, so loads between the stores would wait for them). #1910: walking the runs row by row (next run,
        // then its state) cost two dependent loads per row, ~10 us per launch where a block holds eight one-row decode runs.
        int4 rr[TOK];
        conv_runs_of(p, r0, rr);
        uint cc = min(c, C - 1);   // threads past C (a partial workgroup) compute a copy of the last channel and store nothing
#if CONV_STATE_LOADS
#if HAS_BIAS
        float bias = p.bias[cc];
#endif
        float* wc = p.w + uint64_t(cc) * KS;
#else
        float xw[TOK + KS - 1];   // x rows r0 - (KS - 1) .. r0 + TOK - 1
        [ForceUnroll]
        for (uint j = 0; j < TOK + KS - 1; j++)
        {
            int g = int(r0 + j) - (KS - 1);
            xw[j] = g >= 0 && uint(g) < p.T ? x_load(p, uint(g), cc) : 0.0;
        }
        float wk[KS];
        [ForceUnroll] for (int j = 0; j < KS; j++) wk[j] = p.w[uint64_t(cc) * KS + j];
#if HAS_BIAS
        float bias = p.bias[cc];
#endif
        // Carried-state inputs: only workgroups holding one of a run's first KS - 1 rows read any (uniform per workgroup, which
        // looks up the same runs). They load the state rows of every entry at once, unconditionally (entries past the table read
        // slot 0's; a fresh sequence's are zero), and the rows select theirs; the others (inside one long run) skip them. Of the
        // entries only the starts and row counts stay live.
        bool needState = rr[0].y > int(r0) - (KS - 1);
        [ForceUnroll] for (uint j = 1; j < TOK; j++) needState = needState || rr[j].y < int(r0 + TOK);
        float stv[TOK][KS - 1];
        int start[TOK], count[TOK];
        [ForceUnroll]
        for (uint j = 0; j < TOK; j++)
        {
            start[j] = rr[j].y;
            count[j] = rr[j].z;
            [ForceUnroll] for (int m = 0; m < KS - 1; m++) stv[j][m] = 0.0;
        }
        if (needState)
        {
            [ForceUnroll]
            for (uint j = 0; j < TOK; j++)
            {
                [ForceUnroll]
                for (int m = 0; m < KS - 1; m++)
                {
                    float v = p.state[(uint64_t(rr[j].x) * (KS - 1) + m) * C + cc];
                    stv[j][m] = rr[j].w == 0 ? 0.0 : v;
                }
            }
        }
#endif
        [ForceUnroll]
        for (uint i = 0; i < TOK; i++)
        {
            uint t = r0 + i;
#if CONV_STATE_LOADS
            // The row's run: the last of the block's runs starting at or before it (starts ascend). Rows are the same for every
            // thread of the workgroup, so the taps' branches are uniform.
            int4 run = rr[0];
            [ForceUnroll] for (uint j = 1; j <= i; j++) run = rr[j].y <= int(t) ? rr[j] : run;
            int runRows = run.z;
            float s = 0;
            if (t < p.T)
            {
                float* carried = p.state + uint64_t(run.x) * (KS - 1) * C + cc;
                for (int j = 0; j < KS; j++)
                {
                    // Input row t - (KS - 1) + j: x inside the run, else the run's carried state (zero for a fresh sequence).
                    int g = int(t) - (KS - 1) + j;
                    float v = g >= run.y ? x_load(p, uint(g), cc) : run.w == 0 ? 0.0 : carried[uint64_t(KS - 1 + g - run.y) * C];
                    s = fma(v, wc[j], s);
                }
            }
#else
            // The row's run: the last of the block's runs starting at or before it (starts ascend).
            int runStart = start[0], runRows = count[0];
            float sm[KS - 1] = stv[0];
            [ForceUnroll]
            for (uint j = 1; j <= i; j++)
            {
                bool at = start[j] <= int(t);
                runStart = at ? start[j] : runStart;
                runRows = at ? count[j] : runRows;
                [ForceUnroll] for (int m = 0; m < KS - 1; m++) sm[m] = at ? stv[j][m] : sm[m];
            }
            float s = 0;
            [ForceUnroll]
            for (int j = 0; j < KS; j++)
            {
                // Input row t - (KS - 1) + j: x inside the run, else the run's carried state.
                int g = int(t) - (KS - 1) + j;
                float carried = 0.0;
                [ForceUnroll] for (int m = 0; m < KS - 1; m++) carried = KS - 1 + g - runStart == m ? sm[m] : carried;
                s = fma(g >= runStart ? xw[i + j] : carried, wk[j], s);
            }
#endif
#if HAS_BIAS
            s += bias;
#endif
#if ACT_SILU
            s = s / (1.0 + exp(-s));
#endif
            bool keep = t < p.T && c < C;
#if PAR_MIN
            if (runRows < PAR_MIN)   // walked by conv1d
            {
                keep = false;
                s = 0.0;
            }
#endif
            sv[i] = t < p.T ? s : 0.0;
            keepRow[i] = keep;
#if QK_PLANES && QK_F32_ROWS > 0
            if (which != 0 && runRows >= QK_F32_ROWS) keepRow[i] = false;
#endif
        }
        [ForceUnroll]
        for (uint i = 0; i < TOK; i++)
        {
            if (keepRow[i]) conv_store(p, r0 + i, c, sv[i]);
        }
    }
#else
    float* state = p.state;
    uint tBeg = 0, n = p.T;
    bool fresh = false;
    uint i0 = dtid.y * TOK;
    uint r0 = i0;
    if (i0 < n)
    {
        float win[KS];
        [ForceUnroll] for (int j = 0; j < KS - 1; j++) win[j] = conv_in(p, state, tBeg, fresh, int(i0) - (KS - 1) + j, c);
        float wk[KS];
        [ForceUnroll] for (int j = 0; j < KS; j++) wk[j] = p.w[uint64_t(c) * KS + j];
#if HAS_BIAS
        float bias = p.bias[c];
#endif
#if QK_PLANES && QK_F32_ROWS > 0
        bool keepF32 = which == 0 || n < QK_F32_ROWS;
#else
        bool keepF32 = true;
#endif
        // The block's rows of x before the first store (as in the multi-sequence form).
        float xv[TOK];
        [ForceUnroll] for (uint i = 0; i < TOK; i++) xv[i] = i0 + i < n ? x_load(p, tBeg + i0 + i, c) : 0.0;
        [ForceUnroll]
        for (uint i = 0; i < TOK; i++)
        {
            if (i0 + i >= n) break;
            uint t = tBeg + i0 + i;
            win[KS - 1] = xv[i];
            float s = 0;
            [ForceUnroll] for (int j = 0; j < KS; j++) s = fma(win[j], wk[j], s);
#if HAS_BIAS
            s += bias;
#endif
#if ACT_SILU
            s = s / (1.0 + exp(-s));
#endif
            sv[i] = s;
            if (keepF32) conv_store(p, t, c, s);
            [ForceUnroll] for (int j = 0; j < KS - 1; j++) win[j] = win[j + 1];
        }
    }
#endif
#if QK_PLANES
    if (which == 0) return;
    // One head per workgroup: the squared sums of its rows, per subgroup, then over the subgroups.
    uint lane = ltid.x % 32, sg = ltid.x / 32;
    [ForceUnroll]
    for (uint i = 0; i < TOK; i++)
    {
        float part = WaveActiveSum(sv[i] * sv[i]);
        if (lane == 0) conv_qk_sum[i * (CONV_NT / 32) + sg] = part;
    }
    GroupMemoryBarrierWithGroupSync();
    uint head = (c - (which == 1 ? Q_C0 : K_C0)) / DK;
    uint e = c % DK;
    [ForceUnroll]
    for (uint i = 0; i < TOK; i++)
    {
        uint t = r0 + i;
        if (t >= p.T + 64 || t >= SROWS) break;
        float total = 0;
        [ForceUnroll] for (uint w = 0; w < CONV_NT / 32; w++) total += conv_qk_sum[i * (CONV_NT / 32) + w];
#if NORM_Q
        float qn = rsqrt(total + EPS_Q);
#else
        float qn = 1.0;
#endif
#if NORM_K
        float kn = rsqrt(total + EPS_K);
#else
        float kn = 1.0;
#endif
        float x = t < p.T ? sv[i] * (which == 1 ? qn : kn) : 0.0;
        half xh, xl;
        split_planes(x, PARTS, xh, xl);
        uint64_t off = (uint64_t(which - 1) * SROWS + t) * HK * DK + uint64_t(head) * DK + e;
        p.qk[off] = xh;
#if PARTS > 1
        p.qk[off + 2 * QK_ROW_PLANE] = xl;
#endif
    }
#endif
}

[shader("compute")]
[numthreads(128, 1, 1)]
void conv1d_state(uint3 dtid : SV_DispatchThreadID, uniform ConvParams p)
{
    uint c = dtid.x;
    if (c >= C) return;
#if MULTI_SEQ
    int4 run = int4(p.runs[(dtid.z) * 4], p.runs[(dtid.z) * 4 + 1], p.runs[(dtid.z) * 4 + 2], p.runs[(dtid.z) * 4 + 3]);
    float* state = p.state + uint64_t(run.x) * (KS - 1) * C;
    uint tBeg = uint(run.y), n = uint(run.z);
    bool fresh = run.w == 0;
#if PAR_MIN
    if (run.z < PAR_MIN) return;   // walked by conv1d
#endif
#else
    float* state = p.state;
    uint tBeg = 0, n = p.T;
    bool fresh = false;
#endif
    float win[KS - 1];
#if SNAPSHOT
    int snapK = p.snaps[dtid.z * 2];
    if (snapK > 0)
    {
        // The window after the run's first k rows (read before this thread overwrites its channel of the state).
        float* snapSt = p.state + uint64_t(p.snaps[dtid.z * 2 + 1]) * (KS - 1) * C;
        [ForceUnroll] for (int j = 0; j < KS - 1; j++) win[j] = conv_in(p, state, tBeg, fresh, snapK - (KS - 1) + j, c);
        [ForceUnroll] for (int j = 0; j < KS - 1; j++) snapSt[uint64_t(j) * C + c] = win[j];
    }
#endif
    [ForceUnroll] for (int j = 0; j < KS - 1; j++) win[j] = conv_in(p, state, tBeg, fresh, int(n) - (KS - 1) + j, c);
    [ForceUnroll] for (int j = 0; j < KS - 1; j++) state[uint64_t(j) * C + c] = win[j];
}

#endif

#ifdef KERNEL_DELTA_RULE
// ---------------------------------------------------------------------------------------------
// GatedDeltaRule. One workgroup per value head h; row j (0..DV) of the state matrix M[h][j][i]
// (i over DK) is owned by LPR lanes, each holding DK/LPR elements in registers.
//   M <- exp(g) M;  delta_j = (v_j - M_j . k) * beta;  M_j += delta_j k;  o_j = (M_j . q) * SCALE
// ADDITIVE (gated linear attention, no delta correction): delta_j = v_j * beta.
// q,k: [T, HK, DK] strides (QS0,QS1)/(KS0,KS1); v: [T, HV, DV] strides (VS0, VS1);
// g: dense [T, HV] (time stride G_TS = HV), [HV] (time-invariant, G_TS = 0) or, with CHANNEL_DECAY, [T, HV, DK] (one log decay per
// key channel: M_j <- exp(g) ⊙ M_j); beta: dense [T, HV] (B_TS = HV) or [HV] (B_TS = 0); state [HV, DV, DK] f32 (or 16-bit, STATE_FMT in state16.slang: rounded
// after every token row); out dense [T, HV, DV].
// Macros: HK, HV, DK, DV, QS0, QS1, KS0, KS1, VS0, VS1, SCALE, LPR (lanes per row, power of 2 <= SG),
// DVB (state rows per workgroup; rows are independent, so a head is split over DV/DVB workgroups),
// SEQ_MAX_ROWS (multi-sequence: runs longer than this are left to the chunked form; 0 = serve every run).
#ifndef SEQ_MAX_ROWS
#define SEQ_MAX_ROWS 0
#endif
#ifndef CHANNEL_DECAY
#define CHANNEL_DECAY 0
#endif
#ifndef ADDITIVE
#define ADDITIVE 0
#endif
#ifndef G_TS
#define G_TS HV
#endif
#ifndef B_TS
#define B_TS HV
#endif
#if CHANNEL_DECAY
#define GW DK
#else
#define GW 1
#endif
// Floats per value head in a record row: k [DK], v [DV], g [GW], beta.
#define RH (DK + DV + GW + 1)
#include "state16.slang"
struct DeltaParams
{
    float* q;
    float* k;
    float* v;
    float* g;
    float* beta;
    STATE_T* state;
    float* o;
#if MULTI_SEQ
    int* runs;   // [U, 4] (slot, first row, row count, first position); grid z = run; state [S, HV, DV, DK]
#endif
#if ROLLBACK
    int* commits;
    float* records;   // record row: per value head h at h * RH: k [DK] (as read, before an absorbed L2 norm), v [DV], g [GW], beta
#endif
#if SNAPSHOT
    int* snaps;
#endif
    uint T;
};

#ifndef LPR
#define LPR 4
#endif
#define EPL (DK / LPR)
#ifndef DVB
#define DVB DV
#endif

// Tokens are processed in blocks of TB: q, k, v, g, beta of a block are staged in shared memory with one
// load phase (and, when NORM_Q/NORM_K, the L2 norms computed once per token), then the sequential update
// runs from shared memory.
// NORM_Q / NORM_K: q / k arrive unnormalized and are L2-normalized here (x * rsqrt(sum x^2 + EPS_*)).
#ifndef NORM_Q
#define NORM_Q 0
#endif
#ifndef NORM_K
#define NORM_K 0
#endif
#ifndef TB
#define TB 16
#endif
#define NT (DVB * LPR)

groupshared float sq[TB * DK];
groupshared float sk[TB * DK];
groupshared float sv[TB * DVB];
groupshared float sgd[TB];
#if CHANNEL_DECAY
groupshared float sgc[TB * DK];
#endif
groupshared float sbeta[TB];
groupshared float sqn[TB];
groupshared float skn[TB];

float row_sum(float v)
{
    [ForceUnroll]
    for (uint off = 1; off < LPR; off <<= 1)
        v += WaveReadLaneAt(v, WaveGetLaneIndex() ^ off);
    return v;
}

[shader("compute")]
[numthreads(NT, 1, 1)]
void delta_rule(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform DeltaParams p)
{
    uint h = gid.x;
    uint hk = KEY_HEAD(h);
    uint jl = ltid.x / LPR;                 // state row within this workgroup
    uint j = gid.y * DVB + jl;              // state row (value dim)
    uint part = ltid.x % LPR;               // this lane owns DK elements part + e * LPR (interleaved: conflict-free shared reads)

#if MULTI_SEQ
    int4 run = int4(p.runs[(gid.z) * 4], p.runs[(gid.z) * 4 + 1], p.runs[(gid.z) * 4 + 2], p.runs[(gid.z) * 4 + 3]);
#if SEQ_MAX_ROWS && ROLLBACK
    // Longer runs take the chunked form (chunked.slang), which runs after this kernel: here they only replay their committed
    // rows into the state (never tentative: the lowering keeps SEQ_MAX_ROWS at or above the record rows).
    bool handoff = run.z > SEQ_MAX_ROWS;
    if (handoff && (run.w == 0 || p.commits[gid.z * 4] == 0)) return;
#elif SEQ_MAX_ROWS
    if (run.z > SEQ_MAX_ROWS) return;   // longer runs take the chunked form (chunked.slang)
#endif
    STATE_T* st = p.state + ((uint64_t(run.x) * HV + h) * DV + j) * DK + part;
    uint tBeg = uint(run.y), tEnd = uint(run.y + run.z);
#if SEQ_MAX_ROWS && ROLLBACK
    if (handoff) tEnd = tBeg;
#endif
    bool fresh = run.w == 0;   // a sequence starting at position 0 starts from zero state
#else
    STATE_T* st = p.state + (uint64_t(h) * DV + j) * DK + part;
    uint tBeg = 0, tEnd = p.T;
    bool fresh = false;
#endif
    float M[EPL];
    [ForceUnroll] for (int e = 0; e < EPL; e++) M[e] = fresh ? 0.0 : state_load(st[e * LPR]);
#if ROLLBACK
    // Rows r < replay come from the read bank (replayed, no outputs); row r >= replay is token tBeg + r - replay.
    int4 cm = int4(p.commits[gid.z * 4], p.commits[gid.z * 4 + 1], p.commits[gid.z * 4 + 2], p.commits[gid.z * 4 + 3]);
    uint replay = fresh ? 0u : uint(cm.x);
    bool tentative = cm.z != 0;
    bool recordShared = tentative && gid.y == 0;
    float* recIn = p.records + (uint64_t(run.x) * 2 + uint(cm.y)) * KR * RW + uint64_t(h) * RH;
    float* recOut = p.records + (uint64_t(run.x) * 2 + uint(1 - cm.y)) * KR * RW + uint64_t(h) * RH;
#else
    const uint replay = 0;
    const bool tentative = false;
#endif
    uint rEnd = replay + (tEnd - tBeg);
#if SNAPSHOT
    // In-step snapshot: the state after the run's first k rows (record row index replay + k) into state row snaps[z].y.
    int snapK = tentative ? 0 : p.snaps[gid.z * 2];
    uint snapEnd = snapK > 0 ? replay + uint(snapK) : 0u;
    STATE_T* snapSt = p.state + ((uint64_t(p.snaps[gid.z * 2 + 1]) * HV + h) * DV + j) * DK + part;
#endif

    for (uint r0 = 0; r0 < rEnd; r0 += TB)
    {
        uint nt = min(uint(TB), rEnd - r0);
        GroupMemoryBarrierWithGroupSync();
        for (uint i = ltid.x; i < nt * DK; i += NT)
        {
            uint tt = i / DK, c = i % DK, r = r0 + tt;
#if ROLLBACK
            if (r < replay) { sq[i] = 0.0; sk[i] = recIn[uint64_t(r) * RW + c]; continue; }
#endif
            uint64_t t = tBeg + r - replay;
            sq[i] = p.q[t * QS0 + uint64_t(hk) * QS1 + c];
            sk[i] = p.k[t * KS0 + uint64_t(hk) * KS1 + c];
#if ROLLBACK
            if (recordShared) recOut[uint64_t(r - replay) * RW + c] = sk[i];
#endif
        }
        for (uint i = ltid.x; i < nt * DVB; i += NT)
        {
            uint tt = i / DVB, c = i % DVB, r = r0 + tt;
#if ROLLBACK
            if (r < replay) { sv[i] = recIn[uint64_t(r) * RW + DK + gid.y * DVB + c]; continue; }
#endif
            sv[i] = v_load(p.v, p.T, uint64_t(tBeg + r - replay), uint64_t(h) * VS1 + gid.y * DVB + c);
#if ROLLBACK
            if (tentative) recOut[uint64_t(r - replay) * RW + DK + gid.y * DVB + c] = sv[i];
#endif
        }
#if CHANNEL_DECAY
        for (uint i = ltid.x; i < nt * DK; i += NT)
        {
            uint tt = i / DK, c = i % DK, r = r0 + tt;
            float gc;
#if ROLLBACK
            if (r < replay) gc = recIn[uint64_t(r) * RW + DK + DV + c];
            else
#endif
            {
                gc = p.g[((tBeg + r - replay) * uint64_t(HV) + h) * DK + c];
#if ROLLBACK
                if (recordShared) recOut[uint64_t(r - replay) * RW + DK + DV + c] = gc;
#endif
            }
            sgc[i] = exp(gc);
        }
#endif
        for (uint i = ltid.x; i < nt; i += NT)
        {
            uint r = r0 + i;
            float gr, br;
#if ROLLBACK
            if (r < replay)
            {
#if CHANNEL_DECAY
                gr = 0.0;
#else
                gr = recIn[uint64_t(r) * RW + DK + DV];
#endif
                br = recIn[uint64_t(r) * RW + DK + DV + GW];
            }
            else
#endif
            {
                uint64_t t = tBeg + r - replay;
#if CHANNEL_DECAY
                gr = 0.0;
#else
                gr = p.g[t * G_TS + h];
#endif
                br = p.beta[t * B_TS + h];
#if ROLLBACK
                if (recordShared)
                {
#if !CHANNEL_DECAY
                    recOut[uint64_t(r - replay) * RW + DK + DV] = gr;
#endif
                    recOut[uint64_t(r - replay) * RW + DK + DV + GW] = br;
                }
#endif
            }
            sgd[i] = exp(gr);
            sbeta[i] = br;
        }
        GroupMemoryBarrierWithGroupSync();
#if NORM_Q || NORM_K
        {
            uint lanes = WaveGetLaneCount(), lane = WaveGetLaneIndex();
            uint nsg = (NT + lanes - 1) / lanes, sgi = ltid.x / lanes;
            for (uint tt = sgi; tt < nt; tt += nsg)
            {
                float a = 0, c = 0;
                for (uint i = lane; i < DK; i += lanes) { float x = sq[tt * DK + i], y = sk[tt * DK + i]; a += x * x; c += y * y; }
                a = WaveActiveSum(a); c = WaveActiveSum(c);
                if (lane == 0)
                {
                    sqn[tt] = NORM_Q ? rsqrt(a + EPS_Q) : 1.0;
                    skn[tt] = NORM_K ? rsqrt(c + EPS_K) : 1.0;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
#endif
        for (uint tt = 0; tt < nt; tt++)
        {
#if ROLLBACK
            // A tentative run leaves the slot's state as it is after the replay.
            if (tentative && r0 + tt == replay)
            {
                [ForceUnroll] for (int e = 0; e < EPL; e++) st[e * LPR] = state_store(M[e]);
            }
#endif
#if NORM_Q
            float qn = sqn[tt];
#else
            float qn = 1.0;
#endif
#if NORM_K
            float kn = skn[tt];
#else
            float kn = 1.0;
#endif
            float decay = sgd[tt];
            float b = sbeta[tt];
            float vj = sv[tt * DVB + jl];
            uint base = tt * DK + part;

            // Independent partial sums keep the dependency chains short (the loop is latency-bound).
            float kv[EPL];
            float ka[4] = { 0, 0, 0, 0 };
#if CHANNEL_DECAY
            [ForceUnroll] for (int e = 0; e < EPL; e++) { kv[e] = sk[base + e * LPR]; M[e] *= sgc[base + e * LPR]; ka[e % 4] += M[e] * kv[e]; }
#else
            [ForceUnroll] for (int e = 0; e < EPL; e++) { kv[e] = sk[base + e * LPR]; M[e] *= decay; ka[e % 4] += M[e] * kv[e]; }
#endif
#if ADDITIVE
            float delta = vj * b;
#else
            float kd = row_sum((ka[0] + ka[1]) + (ka[2] + ka[3])) * kn;
            float delta = (vj - kd) * b;
#endif
            float dk = delta * kn;
            float oa[4] = { 0, 0, 0, 0 };
            [ForceUnroll] for (int e = 0; e < EPL; e++) { M[e] += kv[e] * dk; oa[e % 4] += M[e] * sq[base + e * LPR]; }
            float od = row_sum((oa[0] + oa[1]) + (oa[2] + oa[3])) * qn;
#if STATE_FMT
            [ForceUnroll] for (int e = 0; e < EPL; e++) M[e] = state_round(M[e]);
#endif
            if (part == 0 && r0 + tt >= replay) out_store(p.o, p.T, (uint64_t(tBeg + r0 + tt - replay) * HV + h) * DV + j, od * SCALE);
#if SNAPSHOT
            if (r0 + tt + 1 == snapEnd)
            {
                [ForceUnroll] for (int e = 0; e < EPL; e++) snapSt[e * LPR] = state_store(M[e]);
            }
#endif
        }
    }
    if (!tentative)
    {
        [ForceUnroll] for (int e = 0; e < EPL; e++) st[e * LPR] = state_store(M[e]);
    }
}
#endif
