// Spatial / data-movement kernels: pooling, padding, resize, general reductions.
// All tensors are f32; inputs may be strided (macros), outputs are dense.
#include "common.slang"

#ifdef KERNEL_POOL
// ---------------------------------------------------------------------------------------------
// 2-D pooling, one thread per output element. x [N, C, H, W] strides (XS_N, XS_C, XS_H, XS_W),
// y dense [N, C, HO, WO]. MODE 0 = max, 1 = avg.
// Macros: C H W HO WO KH KW SH SW PH PW PB PR DH DW XS_* MODE COUNT_PAD
// YS / YS_ONLY (#566): also (or only) y's scaled channels-last form for scaled conv_cl readers (conv_ys.slang; params ys / ye).
#ifndef YS
#define YS 0
#endif
#if YS
#define YS_O C
#include "conv_ys.slang"
#endif
struct PoolParams
{
    float* x;
    float* y;
#if YS
    uint4* ys;
    YS_FIELD_E
#endif
    uint total;
};

// Pooled value of output (n, c, oh, ow).
float pool_output(float* x, uint n, uint c, uint oh, uint ow)
{
    float* xp = x + uint64_t(n) * XS_N + uint64_t(c) * XS_C;
    int hs = int(oh) * SH - PH;
    int ws = int(ow) * SW - PW;
#if MODE == 0
    float acc = -3.4028235e38;
    for (int kh = 0; kh < KH; kh++)
    {
        int ih = hs + kh * DH;
        if (uint(ih) >= uint(H)) continue;
        for (int kw = 0; kw < KW; kw++)
        {
            int iw = ws + kw * DW;
            if (uint(iw) >= uint(W)) continue;
            acc = max(acc, xp[ih * XS_H + iw * XS_W]);
        }
    }
    return acc;
#else
    float acc = 0;
    int cnt = 0;
    for (int kh = 0; kh < KH; kh++)
    {
        int ih = hs + kh * DH;
        if (uint(ih) >= uint(H)) continue;
        for (int kw = 0; kw < KW; kw++)
        {
            int iw = ws + kw * DW;
            if (uint(iw) >= uint(W)) continue;
            acc += xp[ih * XS_H + iw * XS_W];
            cnt++;
        }
    }
#if COUNT_PAD
    // taps inside the padded input (ceil_mode overhang is not counted)
    int th = min(KH, (H + PB - 1 - hs) / DH + 1), tw = min(KW, (W + PR - 1 - ws) / DW + 1);
    float div = float(th * tw);
#else
    float div = float(cnt);
#endif
    return div > 0.0 ? acc / div : 0.0;
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void pool(uint3 dtid : SV_DispatchThreadID, uniform PoolParams p)
{
#if YS
    // Tiles of 16 (8) channels x 16 (32) pixels, then the tile's scaled form (conv_ys.slang); p.total counts N * C * HO * WO.
    uint t = dtid.x % 256;
    YsTile tile = ys_tile(dtid.x / 256, HO * WO);
    uint r = tile.r0 + t % YS_PX;
    uint batch = p.total / (C * HO * WO);
    if (r < HO * WO && tile.n < batch)
    {
        uint c = tile.cg * YS_C + t / YS_PX;
        float v = pool_output(p.x, tile.n, c, r / WO, r % WO);
#if !YS_ONLY
        p.y[(uint64_t(tile.n) * C + c) * (HO * WO) + r] = v;
#endif
        sYs[t / YS_PX][t % YS_PX] = v;
    }
    ys_pack(t, tile, HO * WO, batch, p.ys YS_ARG_E);
#else
    uint idx = dtid.x;
    if (idx >= p.total) return;
    uint ow = idx % WO;
    uint t = idx / WO;
    uint oh = t % HO;
    uint nc = t / HO;
    uint c = nc % C, n = nc / C;
    p.y[idx] = pool_output(p.x, n, c, oh, ow);
#endif
}
#endif

#ifdef KERNEL_PAD
// ---------------------------------------------------------------------------------------------
// Pad: out dense [OSH...], in strided. Per-axis arrays: OSH (out shape), ISH (in shape), IST (in
// strides), PBG (pad begin). MODE 0 = constant (VALUE), 1 = reflect, 2 = edge.
// Macros: RANK, OSH, ISH, IST, PBG (brace-less initializer lists), MODE, VALUE
struct PadParams { float* x; float* y; uint total; };
static const int P_OSH[RANK] = { OSH };
static const int P_ISH[RANK] = { ISH };
static const int P_IST[RANK] = { IST };
static const int P_PBG[RANK] = { PBG };

[shader("compute")]
[numthreads(256, 1, 1)]
void pad(uint3 dtid : SV_DispatchThreadID, uniform PadParams p)
{
    uint idx = dtid.x;
    if (idx >= p.total) return;
    uint rem = idx;
    uint64_t addr = 0;
    bool valid = true;
    [ForceUnroll]
    for (int d = RANK - 1; d >= 0; d--)
    {
        int c;
        if (d > 0) { c = int(rem % uint(P_OSH[d])); rem /= uint(P_OSH[d]); }
        else c = int(rem);
        int s = c - P_PBG[d];
        int n = P_ISH[d];
        if (s < 0 || s >= n)
        {
#if MODE == 0
            valid = false;
#elif MODE == 1
            if (n == 1) s = 0;
            else
            {
                int per = 2 * (n - 1);
                int t = int(uint(abs(s)) % uint(per));
                s = t >= n ? per - t : t;
            }
#else
            s = clamp(s, 0, n - 1);
#endif
        }
        addr += uint64_t(s) * uint64_t(P_IST[d]);
    }
    p.y[idx] = valid ? p.x[addr] : VALUE;
}
#endif

#ifdef KERNEL_RESIZE
// ---------------------------------------------------------------------------------------------
// Resize (nearest / bilinear) following ONNX Runtime semantics (float32 coordinate math).
// x [N, C, H, W] strided, y [N, C, OH, OW] dense per batch index, YS_N elements apart (default C·OH·OW: dense; larger when y
// is a channel slice of a concatenation). Scales are out/in as float.
// Macros: C H W OH OW XS_* LINEAR COORD NEAREST   (COORD: 0 half_pixel 1 align_corners 2 asymmetric 3 pytorch_half_pixel)
//                                                 (NEAREST: 0 round_prefer_floor 1 round_prefer_ceil 2 floor 3 ceil)
//         RIY RIX: nearest source index per output row / column (host-computed, exact ties; the GPU fallback without them
//                  recomputes the coordinates with div_rn)
// YS / YS_ONLY (#573): also (or only) y's scaled channels-last form for scaled conv_cl readers (conv_ys.slang, as pool; params
// ys / ye; y dense).
#ifndef YS
#define YS 0
#endif
#if YS
#define YS_O C
#include "conv_ys.slang"
#endif
struct ResizeParams
{
    float* x;
    float* y;
#if YS
    uint4* ys;
    YS_FIELD_E
#endif
    uint total;
};
#ifndef YS_N
#define YS_N (C * OH * OW)
#endif

// Correctly rounded a / b. Vulkan only guarantees 2.5 ULP for OpFDiv (RADV, the RTX 4090 driver: 3.5 / 0.875 comes out
// as 3.9999998), which moves exact round-half source coordinates off the tie, so nearest picks the wrong neighbour.
// One residual step with an exact fma restores the IEEE quotient the CPU (and ONNX Runtime) computes.
#ifdef RIY
static const int RS_IY[OH] = { RIY };
static const int RS_IX[OW] = { RIX };
#endif

float div_rn(float a, float b)
{
    float q = a / b;
    float r = fma(-q, b, a);
    return fma(r, 1.0 / b, q);
}

float orig_coord(float xr, float scale, float lenR, float lenO)
{
#if COORD == 0
    return div_rn(xr + 0.5, scale) - 0.5;
#elif COORD == 1
    return lenR == 1.0 ? 0.0 : div_rn(xr * (lenO - 1.0), lenR - 1.0);
#elif COORD == 2
    return div_rn(xr, scale);
#else
    return lenR > 1.0 ? div_rn(xr + 0.5, scale) - 0.5 : 0.0;
#endif
}

int nearest_pixel(float v)
{
#if NEAREST == 0
    return (v == floor(v) + 0.5) ? int(floor(v)) : int(round(v));
#elif NEAREST == 1
    return (v == floor(v) + 0.5) ? int(ceil(v)) : int(round(v));
#elif NEAREST == 2
    return int(floor(v));
#else
    return int(ceil(v));
#endif
}

// Resized value of output (n, c, oy, ox).
float resize_output(float* x, uint n, uint c, uint oy, uint ox)
{
    float* xp = x + uint64_t(n) * XS_N + uint64_t(c) * XS_C;
    float sh = div_rn(float(OH), float(H)), sw = div_rn(float(OW), float(W));
    float fy = orig_coord(float(oy), sh, float(OH), float(H));
    float fx = orig_coord(float(ox), sw, float(OW), float(W));
#if LINEAR
    fy = clamp(fy, 0.0, float(H - 1));
    fx = clamp(fx, 0.0, float(W - 1));
    int y0 = int(floor(fy)), x0 = int(floor(fx));
    int y1 = min(y0 + 1, H - 1), x1 = min(x0 + 1, W - 1);
    float dy = fy - float(y0), dx = fx - float(x0);
    float v00 = xp[y0 * XS_H + x0 * XS_W], v01 = xp[y0 * XS_H + x1 * XS_W];
    float v10 = xp[y1 * XS_H + x0 * XS_W], v11 = xp[y1 * XS_H + x1 * XS_W];
    float top = v00 * (1.0 - dx) + v01 * dx;
    float bot = v10 * (1.0 - dx) + v11 * dx;
    return top * (1.0 - dy) + bot * dy;
#elif defined(RIY)
    // Host-computed source indices (exact CPU / ONNX Runtime float math, so round-half ties match; #67).
    return xp[RS_IY[oy] * XS_H + RS_IX[ox] * XS_W];
#else
    int iy = clamp(nearest_pixel(fy), 0, H - 1);
    int ix = clamp(nearest_pixel(fx), 0, W - 1);
    return xp[iy * XS_H + ix * XS_W];
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void resize(uint3 dtid : SV_DispatchThreadID, uniform ResizeParams p)
{
#if YS
    // Tiles of 16 (8) channels x 16 (32) pixels, then the tile's scaled form (conv_ys.slang); p.total counts N * C * OH * OW.
    uint t = dtid.x % 256;
    YsTile tile = ys_tile(dtid.x / 256, OH * OW);
    uint r = tile.r0 + t % YS_PX;
    uint batch = p.total / (C * OH * OW);
    if (r < OH * OW && tile.n < batch)
    {
        uint c = tile.cg * YS_C + t / YS_PX;
        float v = resize_output(p.x, tile.n, c, r / OW, r % OW);
#if !YS_ONLY
        p.y[(uint64_t(tile.n) * C + c) * (OH * OW) + r] = v;
#endif
        sYs[t / YS_PX][t % YS_PX] = v;
    }
    ys_pack(t, tile, OH * OW, batch, p.ys YS_ARG_E);
#else
    uint idx = dtid.x;
    if (idx >= p.total) return;
    uint ox = idx % OW;
    uint t = idx / OW;
    uint oy = t % OH;
    uint nc = t / OH;
    uint c = nc % C, n = nc / C;
    p.y[uint64_t(n) * YS_N + (idx - n * (C * OH * OW))] = resize_output(p.x, n, c, oy, ox);
#endif
}
#endif

#if defined(KERNEL_REDUCE) || defined(KERNEL_REDUCE_MINMAX)
// ---------------------------------------------------------------------------------------------
// General reduction. Input dims are split into kept dims (KN, shapes KSH / strides KST, outermost
// may be symbolic and is then the quotient) and reduced dims (RN, shapes RSH / strides RST).
// Output dense over the kept dims. TPO threads cooperate on one output (SG = subgroup, 256 = workgroup).
// Macros: KN KSH KST RN RSH RST R_TOTAL TPO (R_TOTAL is p.nRed when a reduced axis is symbolic)
//   MODE: 0 sum 1 mean 2 max 3 min 4 prod 5 l1 6 l2 7 sumsquare 8 logsumexp
//   SPLIT (> 1, TPO 256, MODE 2 / 3 only; #1716): SPLIT workgroups share one output, each takes every SPLIT-th run of 256 reduced
//   elements and writes its partial to y[o * SPLIT + part]; a second reduce over the SPLIT partials gives the output (max / min are
//   exact in any order, so the result equals the one-workgroup form).
#ifndef SPLIT
#define SPLIT 1
#endif
struct ReduceParams { float* x; float* y; uint nOut; uint nRed; };
static const int R_KSH[KN] = { KSH };
static const int R_KST[KN] = { KST };
static const int R_RSH[RN] = { RSH };
static const int R_RST[RN] = { RST };

groupshared float sRed[256 / SG];

// CLS: 0 sum, 1 max, 2 min, 3 prod
float wave_cls(float v, int cls)
{
    if (cls == 0) return WaveActiveSum(v);
    if (cls == 1) return WaveActiveMax(v);
    if (cls == 2) return WaveActiveMin(v);
    return WaveActiveProduct(v);
}
float comb_cls(float a, float b, int cls)
{
    if (cls == 0) return a + b;
    if (cls == 1) return max(a, b);
    if (cls == 2) return min(a, b);
    return a * b;
}
float init_cls(int cls)
{
    if (cls == 0) return 0.0;
    if (cls == 1) return -1.0 / 0.0;   // max/min of all -inf (+inf) rows stay infinite (masked attention rows)
    if (cls == 2) return 1.0 / 0.0;
    return 1.0;
}

// Reduces v over the TPO threads of one output; every participating thread gets the result.
float reduce_threads(float v, uint tid, int cls)
{
    v = wave_cls(v, cls);
#if TPO == 256
    if (tid % SG == 0) sRed[tid / SG] = v;
    GroupMemoryBarrierWithGroupSync();
    float r = sRed[0];
    for (uint i = 1; i < 256 / SG; i++) r = comb_cls(r, sRed[i], cls);
    GroupMemoryBarrierWithGroupSync();
    return r;
#else
    return v;
#endif
}

#ifdef KERNEL_REDUCE
[shader("compute")]
[numthreads(256, 1, 1)]
void reduce(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform ReduceParams p)
{
    uint tid = ltid.x;
#if SPLIT > 1
    uint o = gid.x / SPLIT;
    uint part = gid.x % SPLIT;
    uint lane = tid;
#elif TPO == 256
    uint o = gid.x;
    uint lane = tid;
#else
    uint o = gid.x * (256 / TPO) + tid / TPO;
    uint lane = tid % TPO;
#endif
    bool active = o < p.nOut;
    uint64_t base = 0;
    if (active)
    {
        uint rem = o;
        [ForceUnroll]
        for (int d = KN - 1; d >= 0; d--)
        {
            uint c;
            if (d > 0) { c = rem % uint(R_KSH[d]); rem /= uint(R_KSH[d]); } else c = rem;
            base += uint64_t(c) * uint64_t(R_KST[d]);
        }
    }
#if MODE == 2
    const int CLS = 1;
#elif MODE == 3
    const int CLS = 2;
#elif MODE == 4
    const int CLS = 3;
#elif MODE == 8
    const int CLS = 1;
#else
    const int CLS = 0;
#endif
#if MODE == 8
    float M = -3.4028235e38;
    for (int pass = 0; pass < 2; pass++)
#else
    const int pass = 0;
#endif
    {
        float acc = init_cls(pass == 0 ? CLS : 0);   // (logsumexp: pass 0 = max, pass 1 = sum)
        if (active)
        {
#if SPLIT > 1
            for (uint r = part * 256 + lane; r < R_TOTAL; r += SPLIT * 256)
#else
            for (uint r = lane; r < R_TOTAL; r += TPO)
#endif
            {
                uint rem = r;
                uint64_t off = base;
                [ForceUnroll]
                for (int d = RN - 1; d >= 0; d--)
                {
                    uint c = d > 0 ? rem % uint(R_RSH[d]) : rem;
                    if (d > 0) rem /= uint(R_RSH[d]);
                    off += uint64_t(c) * uint64_t(R_RST[d]);
                }
                float v = p.x[off];
#if MODE == 5
                v = abs(v);
#elif MODE == 6 || MODE == 7
                v = v * v;
#elif MODE == 8
                if (pass == 1) v = exp(v - M); else v = v;
#endif
                acc = comb_cls(acc, v, pass == 0 ? CLS : 0);
            }
        }
        acc = reduce_threads(acc, tid, pass == 0 ? CLS : 0);
#if MODE == 8
        if (pass == 0) { M = max(acc, -3.4028235e38); continue; }   // finite shift: an all -inf row gives log(0) = -inf
        acc = M + log(acc);
#endif
#if MODE == 1
        acc /= float(R_TOTAL);
#elif MODE == 6
        acc = sqrt(acc);
#endif
#if SPLIT > 1
        if (tid == 0 && active) p.y[o * SPLIT + part] = acc;
#elif TPO == 256
        if (tid == 0 && active) p.y[o] = acc;
#else
        if (lane == 0 && active) p.y[o] = acc;
#endif
    }
}
#endif

#ifdef KERNEL_REDUCE_MINMAX
// Max and min of the same input over the same axes in one pass (#1726: DynamicQuantizeLinear's whole-tensor Reduce max / min pair).
// Same macros as reduce (MODE unused). Stage 1 (SPLIT > 1, TPO 256): x read once, partials to ymax / ymin[o * SPLIT + part]. Stage 2
// (MM_PAIR): x holds the max partials and x2 the min partials (same layout), reduced to ymax / ymin[o]. Without SPLIT and MM_PAIR it
// is the one-workgroup form. Max / min are exact in any order, so both values equal reduce's.
#ifndef MM_PAIR
#define MM_PAIR 0
#endif
struct ReduceMinMaxParams { float* x; float* x2; float* ymax; float* ymin; uint nOut; uint nRed; };

[shader("compute")]
[numthreads(256, 1, 1)]
void reduce_minmax(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform ReduceMinMaxParams p)
{
    uint tid = ltid.x;
#if SPLIT > 1
    uint o = gid.x / SPLIT;
    uint part = gid.x % SPLIT;
    uint lane = tid;
#elif TPO == 256
    uint o = gid.x;
    uint lane = tid;
#else
    uint o = gid.x * (256 / TPO) + tid / TPO;
    uint lane = tid % TPO;
#endif
    bool active = o < p.nOut;
    uint64_t base = 0;
    if (active)
    {
        uint rem = o;
        [ForceUnroll]
        for (int d = KN - 1; d >= 0; d--)
        {
            uint c;
            if (d > 0) { c = rem % uint(R_KSH[d]); rem /= uint(R_KSH[d]); } else c = rem;
            base += uint64_t(c) * uint64_t(R_KST[d]);
        }
    }
    float hi = init_cls(1);
    float lo = init_cls(2);
    if (active)
    {
#if SPLIT > 1
        for (uint r = part * 256 + lane; r < R_TOTAL; r += SPLIT * 256)
#else
        for (uint r = lane; r < R_TOTAL; r += TPO)
#endif
        {
            uint rem = r;
            uint64_t off = base;
            [ForceUnroll]
            for (int d = RN - 1; d >= 0; d--)
            {
                uint c = d > 0 ? rem % uint(R_RSH[d]) : rem;
                if (d > 0) rem /= uint(R_RSH[d]);
                off += uint64_t(c) * uint64_t(R_RST[d]);
            }
#if MM_PAIR
            hi = max(hi, p.x[off]);
            lo = min(lo, p.x2[off]);
#else
            float v = p.x[off];
            hi = max(hi, v);
            lo = min(lo, v);
#endif
        }
    }
    hi = reduce_threads(hi, tid, 1);
    lo = reduce_threads(lo, tid, 2);
#if SPLIT > 1
    if (tid == 0 && active) { p.ymax[o * SPLIT + part] = hi; p.ymin[o * SPLIT + part] = lo; }
#elif TPO == 256
    if (tid == 0 && active) { p.ymax[o] = hi; p.ymin[o] = lo; }
#else
    if (lane == 0 && active) { p.ymax[o] = hi; p.ymin[o] = lo; }
#endif
}
#endif
#endif

#ifdef KERNEL_SOFTMAX_WSUM
// ---------------------------------------------------------------------------------------------
// Softmax-weighted sum (#425): y[o] = sum_k softmax_k(x[o, k] * SCALE) * v[o, k], the Softmax, the Mul and the ReduceSum over
// the softmax axis of a convex combination (RAFT's mask upsampling) in one pass. One thread per output; dims of extent 1 are
// dropped, the outermost may be symbolic (the quotient). The probabilities and the products are formed as softmax and Mul do,
// the sum runs in k order.
// Macros: WN (output dims), WSH (output shape), WXS / WVS (x / v strides per output dim, 0 = broadcast), WK (softmax length),
//   WXK / WVK (x / v strides along it), SCALE
struct SoftmaxWsumParams { float* x; float* v; float* y; uint nOut; };
static const int W_SH[WN] = { WSH };
static const int W_XS[WN] = { WXS };
static const int W_VS[WN] = { WVS };

[shader("compute")]
[numthreads(256, 1, 1)]
void softmax_wsum(uint3 dtid : SV_DispatchThreadID, uniform SoftmaxWsumParams p)
{
    uint o = dtid.x;
    if (o >= p.nOut) return;
    uint rem = o;
    uint64_t xo = 0, vo = 0;
    [ForceUnroll]
    for (int d = WN - 1; d >= 0; d--)
    {
        uint c;
        if (d > 0) { c = rem % uint(W_SH[d]); rem /= uint(W_SH[d]); } else c = rem;
        xo += uint64_t(c) * uint64_t(W_XS[d]);
        vo += uint64_t(c) * uint64_t(W_VS[d]);
    }
    float xs[WK];
    float m = -3.4028235e38;
    [ForceUnroll]
    for (int k = 0; k < WK; k++)
    {
        xs[k] = p.x[xo + uint64_t(k) * uint64_t(WXK)] * SCALE;
        m = max(m, xs[k]);
    }
    float s = 0;
    [ForceUnroll]
    for (int k = 0; k < WK; k++) s += exp(xs[k] - m);
    float inv = 1.0 / s;
    float acc = 0;
    [ForceUnroll]
    for (int k = 0; k < WK; k++) acc += (exp(xs[k] - m) * inv) * p.v[vo + uint64_t(k) * uint64_t(WVK)];
    p.y[o] = acc;
}
#endif
