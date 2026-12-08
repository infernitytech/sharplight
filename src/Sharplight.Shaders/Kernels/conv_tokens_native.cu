// Token-parallel causal conv1d with the chunked delta rule's q / k planes (recurrent.slang conv1d_tokens, QK_PLANES form) in CUDA C++
// for the CUDA provider (#2312). Same operands, parameters and results as the Slang kernel; the layout of the work differs:
// - a lane computes CTN_TOK consecutive rows of 4 adjacent channels, so x is loaded as 8-byte bf16 quads (X16) or float4, the f32 outputs
//   are stored as float4 (bf16 v, V16: 8-byte quads) and the f16 planes as 4-half quads. The Slang kernel's thread had one channel: 2-byte
//   loads and 2- / 4-byte stores, ~4x the memory instructions for the same bytes (Qwen3.8-27B at 2,048 rows: 131 us per layer on the
//   RTX PRO 6000 for ~110 MB, mostly from L2);
// - a q / k head of DK channels is DK / 4 lanes of one warp, so its L2 norm is a shuffle reduction: no shared memory and no barrier
//   (in the Slang kernels' order of additions, so the planes are bit-identical to theirs);
// - a block is 4 warps over 4 consecutive row groups of the same 128 channels; each warp looks up the runs of its rows itself.
// The values equal the Slang kernel's bit for bit (same fma order over the taps, the same exp / division in the SiLU, the same order of the
// squared sums, the same roundings).
// The new conv state (and snapshots) stay with conv1d_state, as in the Slang planes form.
// Macros: C KS XS ACT_SILU HAS_BIAS MULTI_SEQ SNAPSHOT CONV_ARRIVALS (bindings only) STATE_FMT X16_ALL V16_ALL V_C0 V_C1 Q_C0 K_C0 HK DK PARTS
// SROWS NORM_Q EPS_Q NORM_K EPS_K QK_F32_ROWS, CTN_TOK (rows per lane). Requirements (GraphLowerer.ConvTokensNative): C, XS, Q_C0, K_C0,
// V_C0, V_C1 multiples of 4; DK 32, 64 or 128; no ROLLBACK, PAR_MIN, STATE_FUSED. X16_MIN / V16_MIN without their _ALL
// forms are not served (the lowering launches the f32 forms below the thresholds).
// Grid: x = ceil(C / 128), y = ceil((T + 64) / (4 * CTN_TOK)); 128 threads.
typedef unsigned short ctn_u16;
typedef unsigned int ctn_u32;
typedef unsigned long long ctn_u64;

#ifndef MULTI_SEQ
#define MULTI_SEQ 0
#endif
#ifndef SNAPSHOT
#define SNAPSHOT 0
#endif
#ifndef CONV_ARRIVALS
#define CONV_ARRIVALS 0
#endif
#ifndef STATE_FMT
#define STATE_FMT 0
#endif
#ifndef HAS_BIAS
#define HAS_BIAS 0
#endif
#ifndef ACT_SILU
#define ACT_SILU 0
#endif
#ifndef X16_ALL
#define X16_ALL 0
#endif
#ifndef V16_ALL
#define V16_ALL 0
#endif
#ifndef NORM_Q
#define NORM_Q 0
#endif
#ifndef NORM_K
#define NORM_K 0
#endif
#ifndef QK_F32_ROWS
#define QK_F32_ROWS 0
#endif
#ifndef CTN_TOK
#define CTN_TOK 8
#endif
#define CTN_WARPS 4
#define CTN_LANES_PER_HEAD (DK / 4)
#define CTN_PLANE_ROWS 64
#define CTN_ROW_PLANE ((ctn_u64)SROWS * HK * DK)

#if C % 4 != 0 || XS % 4 != 0 || Q_C0 % 4 != 0 || K_C0 % 4 != 0
#error "conv_tokens_native.cu: channels, row stride and the q / k offsets must be multiples of 4"
#endif
#if DK != 32 && DK != 64 && DK != 128
#error "conv_tokens_native.cu: DK must be 32, 64 or 128"
#endif
#if V16_ALL && (V_C0 % 4 != 0 || V_C1 % 4 != 0)
#error "conv_tokens_native.cu: the bf16 v channels must start and end at multiples of 4"
#endif

#if STATE_FMT == 0
typedef float ctn_state_t;
#else
typedef ctn_u16 ctn_state_t;
#endif

// The parameters of recurrent.slang's ConvParams for this form (QK_PLANES, no ROLLBACK), in its order.
struct CtnParams
{
    const float* x;
    const float* w;
    ctn_state_t* state;
    float* y;
    const float* bias;
    ctn_u16* qk;
#if MULTI_SEQ
    const int* runs;
#endif
#if SNAPSHOT
    const int* snaps;
#endif
#if CONV_ARRIVALS
    ctn_u32* arrivals;
#endif
    ctn_u32 T;
#if MULTI_SEQ
    ctn_u32 U;
#endif
};

static __device__ __forceinline__ float ctn_bf2f(ctn_u32 b)
{
    return __uint_as_float(b << 16);
}

static __device__ __forceinline__ ctn_u32 ctn_f2bf(float s)
{
    ctn_u32 b = __float_as_uint(s);
    return (b & 0x7FFFFFFFu) > 0x7F800000u ? ((b >> 16) | 0x40u) : ((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
}

// state16.slang: state_round / state_load.
static __device__ __forceinline__ float ctn_round(float x)
{
#if STATE_FMT == 2
    ctn_u32 b = __float_as_uint(x);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u)
    {
        return x;
    }

    return __uint_as_float((b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u);
#elif STATE_FMT == 1
    ctn_u16 h;
    float r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
#else
    return x;
#endif
}

static __device__ __forceinline__ float ctn_state_load(ctn_state_t v)
{
#if STATE_FMT == 2
    return ctn_bf2f(v);
#elif STATE_FMT == 1
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(v));
    return r;
#else
    return v;
#endif
}

// x row g, channels c .. c + 3 (rounded to the state format, as recurrent.slang x_load).
static __device__ __forceinline__ void ctn_load_x(const CtnParams& p, ctn_u32 g, ctn_u32 c, float v[4])
{
#if X16_ALL
    uint2 q = *(const uint2*)((const ctn_u16*)p.x + (ctn_u64)g * C + c);
    v[0] = ctn_bf2f(q.x & 0xFFFFu);
    v[1] = ctn_bf2f(q.x >> 16);
    v[2] = ctn_bf2f(q.y & 0xFFFFu);
    v[3] = ctn_bf2f(q.y >> 16);
#else
    float4 q = *(const float4*)(p.x + (ctn_u64)g * XS + c);
    v[0] = q.x;
    v[1] = q.y;
    v[2] = q.z;
    v[3] = q.w;
#endif
#pragma unroll
    for (int e = 0; e < 4; e++)
    {
        v[e] = ctn_round(v[e]);
    }
}

// Carried state row m of slot `slot`, channels c .. c + 3.
static __device__ __forceinline__ void ctn_load_state(const CtnParams& p, int slot, int m, ctn_u32 c, float v[4])
{
    const ctn_state_t* s = p.state + ((ctn_u64)slot * (KS - 1) + m) * C + c;
#if STATE_FMT == 0
    float4 q = *(const float4*)s;
    v[0] = q.x;
    v[1] = q.y;
    v[2] = q.z;
    v[3] = q.w;
#else
    uint2 q = *(const uint2*)s;
    v[0] = ctn_state_load((ctn_u16)(q.x & 0xFFFFu));
    v[1] = ctn_state_load((ctn_u16)(q.x >> 16));
    v[2] = ctn_state_load((ctn_u16)(q.y & 0xFFFFu));
    v[3] = ctn_state_load((ctn_u16)(q.y >> 16));
#endif
}

// chunk_planes.slang split_planes: the f16 parts of x.
static __device__ __forceinline__ void ctn_split(float x, ctn_u16& hi, ctn_u16& lo)
{
#if PARTS == 1
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hi) : "f"(x));
    lo = 0;
#else
    ctn_u32 u = __float_as_uint(x);
    float h = __uint_as_float((u + 0xFFFu + ((u >> 13) & 1u)) & 0xFFFFE000u);
    h = fabsf(h) < 6.103515625e-5f ? 0.0f : h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hi) : "f"(h));
    float l = __fmul_rn(__fsub_rn(x, h), 2048.0f);
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(lo) : "f"(l));
#endif
}

#if MULTI_SEQ
static __device__ __forceinline__ int4 ctn_entry(const CtnParams& p, ctn_u32 u)
{
    return u < p.U ? *(const int4*)(p.runs + (ctn_u64)u * 4) : make_int4(0, 0x7FFFFFFF, 0, 0);
}
#endif

// The outputs of the lane's rows (after the activation; zero from T on). Edge: some rows' taps reach before their run, into its carried
// state (zero for a fresh sequence); without it every tap reads the x window.
template <bool Edge>
static __device__ __forceinline__ void ctn_rows(const CtnParams& p, ctn_u32 r0, ctn_u32 cc, const float (&xw)[CTN_TOK + KS - 1][4],
    const float (&wk)[KS][4], const int (&runStart)[CTN_TOK], const int (&runSlot)[CTN_TOK], const bool (&runFresh)[CTN_TOK],
    float (&sv)[CTN_TOK][4])
{
#if HAS_BIAS
    float4 bias = *(const float4*)(p.bias + cc);
#endif
#pragma unroll
    for (int i = 0; i < CTN_TOK; i++)
    {
        const ctn_u32 t = r0 + i;
        // Taps before the row's run read the run's carried state (zero for a fresh sequence), loaded where needed: rows near a run start
        // only, branches uniform over the warp. The x window entries stay as loaded: a tap row may belong to another row's run.
        float in[KS][4];
#pragma unroll
        for (int j = 0; j < KS; j++)
        {
            const int g = (int)t - (KS - 1) + j;
            if (Edge && g < runStart[i])
            {
                if (runFresh[i])
                {
#pragma unroll
                    for (int e = 0; e < 4; e++)
                    {
                        in[j][e] = 0.0f;
                    }
                }
                else
                {
                    ctn_load_state(p, runSlot[i], KS - 1 + g - runStart[i], cc, in[j]);
                }
            }
            else
            {
#pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    in[j][e] = xw[i + j][e];
                }
            }
        }

#pragma unroll
        for (int e = 0; e < 4; e++)
        {
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < KS; j++)
            {
                s = fmaf(in[j][e], wk[j][e], s);
            }
#if HAS_BIAS
            s += e == 0 ? bias.x : e == 1 ? bias.y : e == 2 ? bias.z : bias.w;
#endif
#if ACT_SILU
            float ex;
            asm("ex2.approx.f32 %0, %1;" : "=f"(ex) : "f"(__fmul_rn(s, -1.44269502162933349609375f)));
            s = __fdiv_rn(s, __fadd_rn(ex, 1.0f));
#endif
            sv[i][e] = t < p.T ? s : 0.0f;
        }
    }
}

extern "C" __global__ void __launch_bounds__(CTN_WARPS * 32) conv_tokens_native(CtnParams p)
{
    const ctn_u32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const ctn_u32 c = blockIdx.x * 128 + lane * 4;
    const ctn_u32 r0 = (blockIdx.y * CTN_WARPS + warp) * CTN_TOK;
    const ctn_u32 T = p.T;
    // 0: plain channels, 1: q, 2: k (uniform over the lanes of a head).
    const ctn_u32 which = c >= Q_C0 && c < Q_C0 + HK * DK ? 1u : c >= K_C0 && c < K_C0 + HK * DK ? 2u : 0u;
    const bool planeWarp = __any_sync(0xFFFFFFFFu, which != 0 && c < C);
    // Rows past T: only the q / k planes' zero rows.
    if (r0 >= T && (!planeWarp || r0 >= T + CTN_PLANE_ROWS))
    {
        return;
    }

    const ctn_u32 cc = c < C ? c : C - 4;   // lanes past C compute a copy of the last quad and store nothing
    float sv[CTN_TOK][4];
#pragma unroll
    for (int i = 0; i < CTN_TOK; i++)
    {
#pragma unroll
        for (int e = 0; e < 4; e++)
        {
            sv[i][e] = 0.0f;
        }
    }

    // Rows of runs at least QK_F32_ROWS long keep no f32 q / k outputs.
    bool keepF32[CTN_TOK];
    if (r0 < T)
    {
        // x rows r0 - (KS - 1) .. r0 + CTN_TOK - 1, all loaded before the first store and
        // before the run lookup (they do not depend on it).
        float xw[CTN_TOK + KS - 1][4];
#pragma unroll
        for (int j = 0; j < CTN_TOK + KS - 1; j++)
        {
            int g = (int)r0 + j - (KS - 1);
            if (g >= 0 && (ctn_u32)g < T)
            {
                ctn_load_x(p, (ctn_u32)g, cc, xw[j]);
            }
            else
            {
#pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    xw[j][e] = 0.0f;
                }
            }
        }

        // The run of each row: start, rows, slot, fresh (a sequence starting at position 0 starts from zero state).
        int runStart[CTN_TOK], runRows[CTN_TOK], runSlot[CTN_TOK];
        bool runFresh[CTN_TOK];
#if MULTI_SEQ
        // The runs u0 .. u0 + CTN_TOK - 1, u0 the run holding r0 (runs cover the rows in order): the lanes test one start each per round
        // (recurrent.slang conv_runs_of).
        ctn_u32 lo = 0, n = p.U;
        while (n > 32)
        {
            ctn_u32 step = (n + 31) / 32;
            bool at = lane * step < n && (ctn_u32)p.runs[(ctn_u64)(lo + lane * step) * 4 + 1] <= r0;
            ctn_u32 k = __popc(__ballot_sync(0xFFFFFFFFu, at)) - 1;
            lo += k * step;
            n = min(step, n - k * step);
        }

        int4 mine = ctn_entry(p, lo + lane);
        ctn_u32 k = __popc(__ballot_sync(0xFFFFFFFFu, lane < n && mine.y <= (int)r0)) - 1;
        ctn_u32 u0 = lo + k;
        int4 rr[CTN_TOK];
#pragma unroll
        for (int j = 0; j < CTN_TOK; j++)
        {
            int4 shuffled;
            shuffled.x = __shfl_sync(0xFFFFFFFFu, mine.x, (k + j) & 31);
            shuffled.y = __shfl_sync(0xFFFFFFFFu, mine.y, (k + j) & 31);
            shuffled.z = __shfl_sync(0xFFFFFFFFu, mine.z, (k + j) & 31);
            shuffled.w = __shfl_sync(0xFFFFFFFFu, mine.w, (k + j) & 31);
            rr[j] = k + j < 32 ? shuffled : ctn_entry(p, u0 + j);
        }

#pragma unroll
        for (int i = 0; i < CTN_TOK; i++)
        {
            int4 run = rr[0];
#pragma unroll
            for (int j = 1; j <= i; j++)
            {
                run = rr[j].y <= (int)(r0 + i) ? rr[j] : run;
            }

            runStart[i] = run.y;
            runRows[i] = run.z;
            runSlot[i] = run.x;
            runFresh[i] = run.w == 0;
        }
#else
#pragma unroll
        for (int i = 0; i < CTN_TOK; i++)
        {
            runStart[i] = 0;
            runRows[i] = (int)T;
            runSlot[i] = 0;
            runFresh[i] = false;
        }
#endif

        // The taps of the lane's 4 channels: 4 KS consecutive floats (16-byte aligned, cc is a multiple of 4).
        float wk[KS][4];
        const float4* wq = (const float4*)(p.w + (ctn_u64)cc * KS);
#pragma unroll
        for (int q = 0; q < KS; q++)
        {
            float4 v = wq[q];
            wk[(4 * q) % KS][(4 * q) / KS] = v.x;
            wk[(4 * q + 1) % KS][(4 * q + 1) / KS] = v.y;
            wk[(4 * q + 2) % KS][(4 * q + 2) / KS] = v.z;
            wk[(4 * q + 3) % KS][(4 * q + 3) / KS] = v.w;
        }

        // Warps whose rows all lie in one run with every tap inside it (nearly all of a prompt) take the form without the carried-state
        // selects; the others, at a run start, select each tap per row (a uniform branch).
        bool edge = false;
#pragma unroll
        for (int i = 0; i < CTN_TOK; i++)
        {
            edge = edge || (int)(r0 + i) - (KS - 1) < runStart[i];
        }

        if (edge)
        {
            ctn_rows<true>(p, r0, cc, xw, wk, runStart, runSlot, runFresh, sv);
        }
        else
        {
            ctn_rows<false>(p, r0, cc, xw, wk, runStart, runSlot, runFresh, sv);
        }

#pragma unroll
        for (int i = 0; i < CTN_TOK; i++)
        {
            const ctn_u32 t = r0 + i;
            keepF32[i] = t < T && c < C && !(QK_F32_ROWS > 0 && which != 0 && runRows[i] >= QK_F32_ROWS);
        }

#pragma unroll
        for (int i = 0; i < CTN_TOK; i++)
        {
            if (!keepF32[i])
            {
                continue;
            }

            const ctn_u32 t = r0 + i;
#if V16_ALL
            if (c >= V_C0 && c < V_C1)
            {
                uint2 q;
                q.x = ctn_f2bf(sv[i][0]) | (ctn_f2bf(sv[i][1]) << 16);
                q.y = ctn_f2bf(sv[i][2]) | (ctn_f2bf(sv[i][3]) << 16);
                *(uint2*)((ctn_u16*)p.y + 2 * (ctn_u64)t * C + V_C0 + c) = q;
                continue;
            }
#endif
            *(float4*)(p.y + (ctn_u64)t * C + c) = make_float4(sv[i][0], sv[i][1], sv[i][2], sv[i][3]);
        }
    }

    if (!planeWarp)
    {
        return;
    }

    // The q / k planes: each head's L2 norm over its DK / 4 lanes, then the f16 parts (zero rows from T on).
    const ctn_u32 head = which == 1 ? (c - Q_C0) / DK : (c - K_C0) / DK;
    const ctn_u32 e0 = c % DK;
#pragma unroll
    for (int i = 0; i < CTN_TOK; i++)
    {
        const ctn_u32 t = r0 + i;
        // The squared sum in the order of the Slang kernels (conv1d_tokens' QK_PLANES form, delta_chunk_qk), so that the planes are
        // bit-identical whichever kernel writes them (#1117; RecurrentFormInvarianceTests): per 32-channel slice the subgroup
        // reduction's butterfly (xor offsets 16, 8, 4, 2, 1 over the channel index l = 4 j + e of this lane's j and element e: lane
        // offsets 4, 2, 1, then elements 2 and 1), then the slices in order from zero. No contraction (explicit roundings).
        float sq[4];
#pragma unroll
        for (int e = 0; e < 4; e++)
        {
            sq[e] = __fmul_rn(sv[i][e], sv[i][e]);
#pragma unroll
            for (int o = 4; o > 0; o >>= 1)
            {
                sq[e] = __fadd_rn(sq[e], __shfl_xor_sync(0xFFFFFFFFu, sq[e], o));
            }
        }

        const float slice = __fadd_rn(__fadd_rn(sq[0], sq[2]), __fadd_rn(sq[1], sq[3]));
        const ctn_u32 headLane = lane & ~(ctn_u32)(CTN_LANES_PER_HEAD - 1);
        float part = 0.0f;
#pragma unroll
        for (int w = 0; w < DK / 32; w++)
        {
            part = __fadd_rn(part, __shfl_sync(0xFFFFFFFFu, slice, headLane + 8 * w));
        }

        if (which == 0 || c >= C || t >= T + CTN_PLANE_ROWS || t >= SROWS)
        {
            continue;
        }

#if NORM_Q
        float qn;
        asm("rsqrt.approx.f32 %0, %1;" : "=f"(qn) : "f"(__fadd_rn(part, (float)EPS_Q)));
#else
        float qn = 1.0f;
#endif
#if NORM_K
        float kn;
        asm("rsqrt.approx.f32 %0, %1;" : "=f"(kn) : "f"(__fadd_rn(part, (float)EPS_K)));
#else
        float kn = 1.0f;
#endif
        const float scale = which == 1 ? qn : kn;
        ctn_u16 hi[4], lo[4];
#pragma unroll
        for (int e = 0; e < 4; e++)
        {
            ctn_split(t < T ? __fmul_rn(sv[i][e], scale) : 0.0f, hi[e], lo[e]);
        }

        const ctn_u64 off = ((ctn_u64)(which - 1) * SROWS + t) * HK * DK + (ctn_u64)head * DK + e0;
        *(uint2*)(p.qk + off) = make_uint2(hi[0] | ((ctn_u32)hi[1] << 16), hi[2] | ((ctn_u32)hi[3] << 16));
#if PARTS > 1
        *(uint2*)(p.qk + off + 2 * CTN_ROW_PLANE) = make_uint2(lo[0] | ((ctn_u32)lo[1] << 16), lo[2] | ((ctn_u32)lo[3] << 16));
#endif
    }
}
