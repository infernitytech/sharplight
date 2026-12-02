// 2-D convolution kernels.
//  conv_gemm        : implicit-GEMM (weights [OG x K] times im2col(x) [K x N*HO*WO]) per group, shared-memory
//                     tiles, register micro-tiles, fp32 accumulate. Optional split-K (partials to a workspace).
//  conv_splitk_reduce: sums split-K partials and adds bias (YS: also the scaled channels-last form, conv_epilogue.slang).
//  conv_dw          : depthwise / channel-multiplier convolution (groups == C, C/groups == 1; YS: also the scaled channels-last form).
//  conv_narrow      : few output channels (O up to 8, one group): 32 output pixels per workgroup with the input channels
//                     split over 8 subgroups, all O outputs per thread, partial sums reduced in shared memory.
// x [N, C, H, W] with strides (XS_N, XS_C, XS_H, XS_W); w [O, CG, KH, KW] dense (format WFMT); y [N, O, HO, WO] dense per batch item, Y_GAP
// (conv_epilogue.slang) extra elements between items. Common macros: C H W O HO WO CG OG G KH KW SH SW PH PW DH DW XS_* WFMT ROW_BYTES HAS_BIAS NOPAD
#include "common.slang"
#include "conv_epilogue.slang"

#define KHW (KH * KW)
#define KTOT (CG * KH * KW)

#if YS
#define YS_O O
#include "conv_ys.slang"
#endif

#ifdef KERNEL_CONV_GEMM
// Extra macros: BM BN BK TM TN NT (= (BM/TM)*(BN/TN)) A_VEC SPLITK KPS (K elements per split, multiple of BK)
struct ConvParams
{
    float* x;
    uint8_t* w;
    float* bias;
    float* y;
#if EPI_RES
    float* res;
#endif
#if EPI_ARGS > 0
    float* e0;
#endif
#if EPI_ARGS > 1
    float* e1;
#endif
    uint N;
};

groupshared float As[BK][BM + 1];
groupshared float Bs[BK][BN + 1];

float w_scalar(uint8_t* base, uint row, uint k)
{
    uint8_t* r = base + uint64_t(ROW_BYTES) * row;
#if WFMT == FMT_F32
    return ((float*)r)[k];
#elif WFMT == FMT_F16
    return h2f(((uint16_t*)r)[k]);
#elif WFMT == FMT_BF16
    return bf2f(((uint16_t*)r)[k]);
#else
    return 0.0;
#endif
}

[shader("compute")]
[numthreads(NT, 1, 1)]
void conv_gemm(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform ConvParams p)
{
    const uint tid = ltid.x;
    const uint g = gid.z / SPLITK;
    const uint split = gid.z % SPLITK;
    const uint HW = HO * WO;
    const uint NC = p.N * HW;
    const uint mBase = gid.y * BM;
    const uint colBase = gid.x * BN;
    const uint kBeg = split * KPS;
    const uint kEnd = min(uint(KTOT), kBeg + KPS);

    // Per-thread im2col column (fixed for the whole kernel since NT % BN == 0).
    const uint bcol = tid % BN;
    const uint bk0 = tid / BN;
    const uint bj = colBase + bcol;
    const bool bvalid = bj < NC;
    const uint bn = bj / HW;
    const uint bpix = bj - bn * HW;
    const uint boh = bpix / WO;
    const uint bow = bpix - boh * WO;
    const int ih0 = int(boh) * SH - PH;
    const int iw0 = int(bow) * SW - PW;
    float* xb = p.x + uint64_t(bn) * XS_N + uint64_t(g * CG) * XS_C;

    float acc[TM][TN];
    [ForceUnroll] for (int i = 0; i < TM; i++)
        [ForceUnroll] for (int j = 0; j < TN; j++) acc[i][j] = 0.0;

    const uint tx = tid % (BN / TN);
    const uint ty = tid / (BN / TN);

    for (uint k0 = kBeg; k0 < kEnd; k0 += BK)
    {
        // ---- A tile (weights) ----
#if A_VEC
                for (uint i = tid; i < (BM * BK) / 8; i += NT)
        {
            uint m = i % BM;
            uint kg = i / BM;
            uint kk = k0 + kg * 8;
            float v[8];
            if (mBase + m < OG && kk < kEnd) load8(p.w, ROW_BYTES, g * OG + mBase + m, kk / 8, v);
            else { [ForceUnroll] for (int j = 0; j < 8; j++) v[j] = 0.0; }
            [ForceUnroll] for (int j = 0; j < 8; j++) As[kg * 8 + j][m] = v[j];
        }
#else
                for (uint i = tid; i < BM * BK; i += NT)
        {
            uint m = i % BM;
            uint kk = i / BM;
            float v = 0.0;
            if (mBase + m < OG && k0 + kk < kEnd) v = w_scalar(p.w, g * OG + mBase + m, k0 + kk);
            As[kk][m] = v;
        }
#endif
        // ---- B tile (im2col of x) ----
        [ForceUnroll]
        for (uint it = 0; it < (BK * BN) / NT; it++)
        {
            uint kk = bk0 + it * (NT / BN);
            uint k = k0 + kk;
            float v = 0.0;
            if (bvalid && k < kEnd)
            {
#if KHW == 1
                uint c = k;
                int ih = ih0, iw = iw0;
#else
                uint c = k / KHW;
                uint r = k - c * KHW;
                uint kh = r / KW;
                uint kw = r - kh * KW;
                int ih = ih0 + int(kh) * DH;
                int iw = iw0 + int(kw) * DW;
#endif
#if NOPAD
                v = xb[uint64_t(c) * XS_C + ih * XS_H + iw * XS_W];
#else
                if (uint(ih) < uint(H) && uint(iw) < uint(W))
                    v = xb[uint64_t(c) * XS_C + ih * XS_H + iw * XS_W];
#endif
            }
            Bs[kk][bcol] = v;
        }
        GroupMemoryBarrierWithGroupSync();

        [ForceUnroll]
        for (uint kk = 0; kk < BK; kk++)
        {
            float a[TM], b[TN];
            [ForceUnroll] for (int i = 0; i < TM; i++) a[i] = As[kk][ty * TM + i];
            [ForceUnroll] for (int j = 0; j < TN; j++) b[j] = Bs[kk][tx * TN + j];
            [ForceUnroll] for (int i = 0; i < TM; i++)
                [ForceUnroll] for (int j = 0; j < TN; j++) acc[i][j] = fma(a[i], b[j], acc[i][j]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // ---- epilogue ----
    uint64_t outBase = uint64_t(split) * uint64_t(p.N) * (O * HW);
    [ForceUnroll]
    for (int j = 0; j < TN; j++)
    {
        uint col = colBase + tx * TN + j;
        if (col >= NC) continue;
        uint n = col / HW;
        uint pix = col - n * HW;
        [ForceUnroll]
        for (int i = 0; i < TM; i++)
        {
            uint m = mBase + ty * TM + i;
            if (m >= OG) continue;
            uint o = g * OG + m;
            float v = acc[i][j];
            uint64_t idx = outBase + uint64_t(n) * (O * HW) + uint64_t(o) * HW + pix;
#if SPLITK == 1
#if HAS_BIAS
            v += p.bias[o];
#endif
            CONV_EPI(v, idx, o);
#endif
            p.y[idx + uint64_t(n) * Y_GAP] = v;
        }
    }
}
#endif

#ifdef KERNEL_CONV_SPLITK_REDUCE
// Macros: SPLITK O HW HAS_BIAS
struct ReduceParams
{
    float* ws;
    float* bias;
    float* y;
#if EPI_RES
    float* res;
#endif
#if EPI_ARGS > 0
    float* e0;
#endif
#if EPI_ARGS > 1
    float* e1;
#endif
#if YS
    uint4* ys;
    YS_FIELD_E
#endif
    uint total;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void conv_splitk_reduce(uint3 dtid : SV_DispatchThreadID, uniform ReduceParams p)
{
#if YS
    // One output per thread in the tile layout of ys_tile, then the tile's scaled form (#542).
    uint t = dtid.x % 256;
    YsTile tile = ys_tile(dtid.x / 256, HW);
    uint r = tile.r0 + t % YS_PX;
    uint c = t / YS_PX;
    uint n = tile.n;
    uint batch = p.total / (O * HW);
    if (r < HW && n < batch)
    {
        uint o = tile.cg * YS_C + c;
        uint idx = (n * O + o) * HW + r;
        float s = 0.0;
        for (uint k = 0; k < SPLITK; k++) s += p.ws[uint64_t(k) * p.total + idx];
#if HAS_BIAS
        s += p.bias[o];
#endif
        CONV_EPI(s, idx, o);
#if !YS_ONLY
        p.y[uint64_t(idx) + uint64_t(n) * Y_GAP] = s;
#endif
        sYs[c][t % YS_PX] = s;
    }
    ys_pack(t, tile, HW, batch, p.ys YS_ARG_E);
#else
    uint i = dtid.x;
    if (i >= p.total) return;
    float s = 0.0;
    for (uint k = 0; k < SPLITK; k++) s += p.ws[uint64_t(k) * p.total + i];
#if HAS_BIAS
    s += p.bias[(i / HW) % O];
#endif
    CONV_EPI(s, i, (i / HW) % O);
    p.y[uint64_t(i) + uint64_t(i / (O * HW)) * Y_GAP] = s;
#endif
}
#endif

#ifdef KERNEL_CONV_DW
struct DwParams
{
    float* x;
    uint8_t* w;
    float* bias;
    float* y;
#if EPI_RES
    float* res;
#endif
#if EPI_ARGS > 0
    float* e0;
#endif
#if EPI_ARGS > 1
    float* e1;
#endif
#if YS
    uint4* ys;
    YS_FIELD_E
#endif
    uint total;
};

float dw_weight(uint8_t* base, uint idx)
{
#if WFMT == FMT_F32
    return ((float*)base)[idx];
#elif WFMT == FMT_F16
    return h2f(((uint16_t*)base)[idx]);
#else
    return bf2f(((uint16_t*)base)[idx]);
#endif
}

// DW_V consecutive outputs of a row per thread (WO % DW_V == 0): each input row segment and weight is loaded once for all of
// them. p.total counts threads: N * O * HO * WO / DW_V.
#ifndef DW_V
#define DW_V 1
#endif
#define DW_SPAN ((DW_V - 1) * SW + (KW - 1) * DW + 1)

// The DW_V outputs (o, oh, ow0 ..) of batch item n before bias and epilogue.
void dw_outputs(float* x, uint8_t* w, uint n, uint o, uint oh, uint ow0, out float acc[DW_V])
{
    uint c = o / OG;
    float* xp = x + uint64_t(n) * XS_N + uint64_t(c) * XS_C;
    int ih0 = int(oh) * SH - PH;
    int iw0 = int(ow0) * SW - PW;
    [ForceUnroll]
    for (int v = 0; v < DW_V; v++)
    {
        acc[v] = 0.0;
    }
    [ForceUnroll]
    for (int kh = 0; kh < KH; kh++)
    {
        int ih = ih0 + kh * DH;
#if !NOPAD
        if (uint(ih) >= uint(H))
        {
            continue;
        }
#endif
        float row[DW_SPAN];
        [ForceUnroll]
        for (int i = 0; i < DW_SPAN; i++)
        {
            int iw = iw0 + i;
#if NOPAD
            row[i] = xp[ih * XS_H + iw * XS_W];
#else
            row[i] = uint(iw) < uint(W) ? xp[ih * XS_H + clamp(iw, 0, int(W) - 1) * XS_W] : 0.0;
#endif
        }
        [ForceUnroll]
        for (int kw = 0; kw < KW; kw++)
        {
            float wv = dw_weight(w, o * KHW + kh * KW + kw);
            [ForceUnroll]
            for (int v = 0; v < DW_V; v++)
            {
                acc[v] = fma(row[v * SW + kw * DW], wv, acc[v]);
            }
        }
    }
}

#if YS && DW_V != 1
#error "conv_dw: the scaled output form takes one output per thread"
#endif

[shader("compute")]
[numthreads(256, 1, 1)]
void conv_dw(uint3 dtid : SV_DispatchThreadID, uniform DwParams p)
{
#if YS
    // One output per thread in the tile layout of ys_tile (16 or 8 channels of YS_PX pixels per workgroup), then the tile's scaled
    // channels-last form for scaled conv_cl readers (#566); p.total counts N * O * HO * WO.
    uint t = dtid.x % 256;
    YsTile tile = ys_tile(dtid.x / 256, HO * WO);
    uint r = tile.r0 + t % YS_PX;
    uint batch = p.total / (O * HO * WO);
    if (r < HO * WO && tile.n < batch)
    {
        uint n = tile.n;
        uint o = tile.cg * YS_C + t / YS_PX;
        uint oh = r / WO;
        float acc[1];
        dw_outputs(p.x, p.w, n, o, oh, r - oh * WO, acc);
        float v = acc[0];
#if HAS_BIAS
        v += p.bias[o];
#endif
        uint64_t idx = (uint64_t(n) * O + o) * (HO * WO) + r;
        CONV_EPI(v, idx, o);
#if !YS_ONLY
        p.y[idx + uint64_t(n) * Y_GAP] = v;
#endif
        sYs[t / YS_PX][t % YS_PX] = v;
    }
    ys_pack(t, tile, HO * WO, batch, p.ys YS_ARG_E);
#else
    uint idx = dtid.x;
    if (idx >= p.total)
    {
        return;
    }
    uint ow0 = (idx % (WO / DW_V)) * DW_V;
    uint t = idx / (WO / DW_V);
    uint oh = t % HO;
    uint no = t / HO;
    uint o = no % O;
    uint n = no / O;
    float acc[DW_V];
    dw_outputs(p.x, p.w, n, o, oh, ow0, acc);
    uint64_t base = (uint64_t(no) * HO + oh) * WO + ow0;
    [ForceUnroll]
    for (int v = 0; v < DW_V; v++)
    {
        float r = acc[v];
#if HAS_BIAS
        r += p.bias[o];
#endif
        CONV_EPI(r, base + v, o);
        p.y[base + v + uint64_t(n) * Y_GAP] = r;
    }
#endif
}
#endif

#ifdef KERNEL_CONV_NARROW
#define CN_PIX 32
#define CN_PARTS 8
struct NarrowParams
{
    float* x;
    uint8_t* w;
    float* bias;
    float* y;
#if EPI_RES
    float* res;
#endif
#if EPI_ARGS > 0
    float* e0;
#endif
#if EPI_ARGS > 1
    float* e1;
#endif
    uint total;   // N * HO * WO output pixels
};

groupshared float cnPart[CN_PARTS][O][CN_PIX];

float cn_weight(uint8_t* base, uint idx)
{
#if WFMT == FMT_F32
    return ((float*)base)[idx];
#elif WFMT == FMT_F16
    return h2f(((uint16_t*)base)[idx]);
#else
    return bf2f(((uint16_t*)base)[idx]);
#endif
}

[shader("compute")]
[numthreads(CN_PIX * CN_PARTS, 1, 1)]
void conv_narrow(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform NarrowParams p)
{
    const uint HW = HO * WO;
    uint lane = ltid.x % CN_PIX, part = ltid.x / CN_PIX;
    uint pix = gid.x * CN_PIX + lane;
    float acc[O];
    [ForceUnroll] for (uint o = 0; o < O; o++) acc[o] = 0.0;
    if (pix < p.total)
    {
        uint n = pix / HW, q = pix % HW;
        uint oh = q / WO, ow = q % WO;
        int ih0 = int(oh) * SH - PH;
        int iw0 = int(ow) * SW - PW;
        float* xn = p.x + uint64_t(n) * XS_N;
        // The lanes of a subgroup share the channel, so the weight reads are uniform.
        for (uint c = part; c < C; c += CN_PARTS)
        {
            float* xc = xn + uint64_t(c) * XS_C;
            [ForceUnroll]
            for (int kh = 0; kh < KH; kh++)
            {
                int ih = ih0 + kh * DH;
#if !NOPAD
                if (uint(ih) >= uint(H)) continue;
#endif
                [ForceUnroll]
                for (int kw = 0; kw < KW; kw++)
                {
                    int iw = iw0 + kw * DW;
#if !NOPAD
                    if (uint(iw) >= uint(W)) continue;
#endif
                    float v = xc[ih * XS_H + iw * XS_W];
                    uint wk = c * KHW + kh * KW + kw;
                    [ForceUnroll] for (uint o = 0; o < O; o++) acc[o] = fma(v, cn_weight(p.w, o * KTOT + wk), acc[o]);
                }
            }
        }
    }
    [ForceUnroll] for (uint o = 0; o < O; o++) cnPart[part][o][lane] = acc[o];
    GroupMemoryBarrierWithGroupSync();
    for (uint i = ltid.x; i < O * CN_PIX; i += CN_PIX * CN_PARTS)
    {
        uint o = i / CN_PIX, l = i % CN_PIX;
        uint opix = gid.x * CN_PIX + l;
        if (opix >= p.total) continue;
        float s = 0.0;
        [ForceUnroll] for (uint k = 0; k < CN_PARTS; k++) s += cnPart[k][o][l];
#if HAS_BIAS
        s += p.bias[o];
#endif
        uint idx = (opix / HW * O + o) * HW + opix % HW;
        CONV_EPI(s, idx, o);
        p.y[uint64_t(idx) + uint64_t(opix / HW) * Y_GAP] = s;
    }
}
#endif
