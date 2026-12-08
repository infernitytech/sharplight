// Convolutions over channels-last 16-bit activations (reduced precision; fast matrix precision with SCALED).
//  conv_cl       : implicit GEMM on cooperative matrices (16x16x16, f32 accumulate): C[o, pix] = sum_k W[g*OG + o, k] *
//                  im2col(x)[k, pix] per group g, pix over N*HO*WO, the reduction tap-major (k = (kh * KW + kw) * CG + c).
//                  x is channels-last 16-bit (XS_C = 1, f16 or with XBF16 bf16): a staged item of 8 k is 8 channels of one
//                  input pixel, one 16-byte load and one bounds check; w is dense [O][KTOT] of the same type, tap-major. A
//                  workgroup of WARPS_M x WARPS_N subgroups computes (WARPS_M * FRAG_M * 16) o x (WARPS_N * FRAG_N * 16) pix,
//                  the next K step's global loads are in registers during this step's products: TBK = 32 with two shared
//                  buffers (one barrier per step), or TBK = 64 with one (CL_SINGLE, two barriers per step). y [N, O, HO, WO] f32, dense per batch item (Y_GAP, conv_epilogue.slang) (+ bias, fused epilogue), stored along the pixels through
//                  the A tiles; SPLITK > 1 writes partials [SPLITK][N][O][HO*WO] for conv_splitk_reduce (conv.slang).
//                  Needs CG % 8 == 0 and XS_N, XS_H, XS_W multiples of 8 (16-byte aligned items, declared so: LOAD16A /
//                  STORE16A, #468). X_PARTS > 1: x is a channel concatenation read from its parts in place (see ConvParams).
//  conv_cl_stage : converts x [N, C, H, W] (strides XS_*, XFMT f32 / f16 / bf16) to the channels-last 16-bit layout, channel
//                  range [C_OFF, C_OFF + C) of a tensor with strides OS_N, OS_H, OS_W (channel stride 1): one convolution's
//                  input, or one part of a channel concatenation that only convolutions read. Each thread converts V (8 or 16)
//                  channels of one pixel (lanes along the pixels, so the reads coalesce) and stores them as one or two 16-byte
//                  words.
// SCALED = 1 (fast matrix precision, MatrixPrecision.Fast): TF32-like range and precision from f16 operands. conv_cl_stage stores
//                  each 8-channel item scaled by its own power of two 2^(s - 127), s = split_scale's exponent of the item's
//                  largest magnitude (into [2^14, 2^15)), and the byte s per item in a side tensor xe of item planes
//                  [N][C / 8][H][W] (pixels adjacent, so the stage's stores and the conv's loads coalesce; 0xFF never
//                  occurs, 253 marks an all-zero item). Staging one part of a concatenation (C_OFF > 0, #537), CT is the
//                  whole tensor's channel count (the item planes' batch stride). conv_cl reads x's exponent planes with batch stride XE_N
//                  (default C / 8 * H * W; larger when x is a channel range of a concatenation's scaled form, #567). conv_cl then
//                  scales each 16-pixel block per K step like conv_cm's HI_ONLY form (split_b): the block's step exponent is
//                  the smallest s of its items (the largest magnitude); the block keeps its scale exponent across steps while the step's
//                  values fit it (no overflow, the largest above 2^3), and each item is multiplied by 2^(cur - s) in half
//                  arithmetic (exact apart from underflow; items more than 2^-24 below the block's scale are dropped). The
//                  accumulators of a block whose scale moved are multiplied by the factor first (sScB), and the epilogue
//                  undoes the block scale in the accumulators (sInvB) and the weights' row scales ws per value (sInvWs; w = the
//                  hi halves of SplitWeights, tap-major).
//                  The B items are mapped so that a block sits within one subgroup: subgroup sg stages pixels
//                  [sg * B_ITEMS * PPI, (sg + 1) * B_ITEMS * PPI) of the tile, item it of lane l pixel it * PPI + l / KG of
//                  them (PPI = 32 / KG pixels per item), k group l % KG as before; a block is KG / 2 items of every lane (needs
//                  B_ITEMS >= KG / 2), and each block's exponent is one subgroup minimum (WaveActiveMin: one REDUX on NVIDIA;
//                  shuffle trees and blocks of 16 * KG / B_ITEMS adjacent lanes measured slower on CUDA, #434). No X_PARTS.
//                  The lowering gives it TBK = 64 (CL_SINGLE) from 64-value reductions on every target: half the block
//                  rescales per K (#469, benchmarks §249).
#include "common.slang"
#include "conv_epilogue.slang"
using namespace linalg;

#ifndef XBF16
#define XBF16 0
#endif
#ifndef SCALED
#define SCALED 0
#endif
#if SCALED && XBF16
#error "conv_cl: the scaled form is f16"
#endif

// Packs 8 floats into 16-bit operand words (round to nearest even).
uint4 pack16(float v[8])
{
    uint e[8];
    [ForceUnroll]
    for (int j = 0; j < 8; j++)
    {
#if XBF16
        uint u = asuint(v[j]);
        e[j] = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
#else
        e[j] = f32tof16(v[j]);
#endif
    }
    return uint4(e[0] | (e[1] << 16), e[2] | (e[3] << 16), e[4] | (e[5] << 16), e[6] | (e[7] << 16));
}

#ifdef KERNEL_CONV_CL_STAGE
#ifndef CT
#define CT C
#endif
struct StageParams
{
    uint8_t* x;
    uint4* xs;
#if SCALED
    uint8_t* xe;
#endif
    uint pixels;   // N * H * W
    uint total;    // pixels * C / V
};

float stage_load(uint8_t* x, uint64_t index)
{
#if XFMT == FMT_F32
    return ((float*)x)[index];
#elif XFMT == FMT_F16
    return h2f(((uint16_t*)x)[index]);
#else
    return bf2f(((uint16_t*)x)[index]);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void conv_cl_stage(uint3 dtid : SV_DispatchThreadID, uniform StageParams p)
{
    uint i = dtid.x;
    if (i >= p.total)
    {
        return;
    }

    uint pix = i % p.pixels;
    uint c0 = (i / p.pixels) * V;
    uint n = pix / (H * W);
    uint r = pix - n * (H * W);
    uint h = r / W;
    uint w = r - h * W;
    uint64_t src = uint64_t(n) * XS_N + uint64_t(c0) * XS_C + uint64_t(h) * XS_H + uint64_t(w) * XS_W;
    uint64_t dst = (uint64_t(n) * OS_N + uint64_t(h) * OS_H + uint64_t(w) * OS_W + C_OFF + c0) / 8;
    [ForceUnroll]
    for (uint part = 0; part < V / 8; part++)
    {
        float v[8];
        [ForceUnroll]
        for (uint j = 0; j < 8; j++)
        {
            v[j] = stage_load(p.x, src + uint64_t(part * 8 + j) * XS_C);
        }
#if SCALED
        float m = 0;
        [ForceUnroll]
        for (uint j = 0; j < 8; j++)
        {
            m = max(m, abs(v[j]));
        }
        float s = split_scale(m);
        [ForceUnroll]
        for (uint j = 0; j < 8; j++)
        {
            v[j] *= s;
        }
        *(uint8_t*)(uint64_t(p.xe) + uint64_t(n) * (CT / 8 * H * W) + uint64_t((C_OFF + c0) / 8 + part) * (H * W) + r) = uint8_t((asuint(s) >> 23) & 0xFFu);
#endif
        STORE16A(p.xs + dst + part, pack16(v));
    }
}
#endif

#ifdef KERNEL_CONV_CL
#define KHW (KH * KW)
#define KTOT (CG * KH * KW)
#ifndef TBK
#define TBK 32
#endif
// 8-value k groups per K step.
#define KG (TBK / 8)
// Row stride of the shared tiles in 16-bit values: TBK k plus 8 of padding (conflict-free fragment loads).
#define SAS (TBK + 8)
#define NT (WARPS_M * WARPS_N * 32)
#define TBM (WARPS_M * FRAG_M * 16)
#define TBN (WARPS_N * FRAG_N * 16)
#define A_ITEMS (TBM * KG / NT)
#define B_ITEMS (TBN * KG / NT)
#define M_TILES ((OG + TBM - 1) / TBM)
#if SCALED
// Pixels per B item and subgroup, items per 16-pixel block, blocks per subgroup.
#define PPI (32 / KG)
#define IPB (KG / 2)
#define BPS (B_ITEMS / IPB)
#if B_ITEMS < IPB || B_ITEMS % IPB != 0
#error "conv_cl: the scaled form needs every 16-pixel block within one subgroup (B_ITEMS a multiple of KG / 2)"
#endif
#endif
// CL_SINGLE (TBK = 64 within 48 KB of shared memory): one buffer, the next step's loads still in registers during the products,
// two barriers per step. Otherwise two buffers, one barrier per step.
#ifndef CL_SINGLE
#define CL_SINGLE 0
#endif
#if CL_SINGLE
#define NBUF 1
#else
#define NBUF 2
#endif

#if XBF16
typealias Elem = BFloat16;
#else
typealias Elem = half;
#endif
#if SL_TARGET_CUDA
#include "cuda_mma.slang"
#if XBF16
typealias MatA = CuA16bf;
typealias MatB = CuB16bf;
#else
typealias MatA = CuA16;
typealias MatB = CuB16;
#endif
typealias Acc = CuAccF;
#else
typealias MatA = CoopMat<Elem, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias MatB = CoopMat<Elem, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias Acc = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;
#endif

// X_PARTS > 1: x is the channel concatenation of X_PARTS tensors of PART_C channels each with the same strides (x, x1, x2, x3),
// e.g. the stacked frame windows of a causal 3-D convolution, read in place (one group).
#ifndef X_PARTS
#define X_PARTS 1
#endif
#if X_PARTS > 1 && G != 1
#error "conv_cl: a concatenated input takes one group"
#endif
#if X_PARTS > 1 && SCALED
#error "conv_cl: the scaled form takes no concatenated input"
#endif

struct ConvParams
{
    uint4* x;
    uint4* w;
    float* bias;
    float* y;
#if SCALED
    float* ws;     // per output channel: the power-of-two scale of the weights' hi halves
    uint8_t* xe;   // per 8-channel item of x: its scale exponent (see conv_cl_stage)
#endif
#if X_PARTS > 1
    uint4* x1;
#endif
#if X_PARTS > 2
    uint4* x2;
#endif
#if X_PARTS > 3
    uint4* x3;
#endif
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
    uint4* ys;     // y's scaled channels-last form (conv_epilogue.slang)
    YS_FIELD_E
#endif
    uint N;
};
#if YS && SPLITK > 1
#error "conv_cl: the scaled output form is written by conv_splitk_reduce when K is split"
#endif
#ifndef YS_PS
#define YS_PS (O / 8)
#endif
#ifndef YS_EN
#define YS_EN (O / 8 * HW)
#endif
#ifndef XE_N
#define XE_N (C / 8 * H * W)
#endif

// A: weights [o][k] (row-major), B: im2col [pix][k] (column-major B); 8 packed operands per uint4, NBUF buffers each. The epilogue
// reuses the A tiles for one row of f32 results per subgroup (16 x FRAG_N * 16 values).
#if NBUF * TBM * SAS * 2 < WARPS_M * WARPS_N * FRAG_N * 1024
#error "conv_cl: the A tiles cannot hold the epilogue's results"
#endif
groupshared uint4 sA[NBUF * TBM * SAS / 8];
groupshared uint4 sB[NBUF * TBN * SAS / 8];
#if SCALED
groupshared float sScB[NBUF * TBN / 16];   // per buffer and 16-pixel block: the factor converting the block's accumulators
groupshared float sInvB[TBN / 16];         // per block: the inverse of its final scale
groupshared float sInvWs[TBM];             // per tile row: the inverse of its weight scale
#endif

Acc mma(MatA a, MatB b, Acc c) { return coopMatMulAdd<float, false>(a, b, c); }

// The thread's input pixels (B items): image base plus the top-left tap's offset, and that tap's row and column (rows far outside
// the map mark pixels past the batch, so the bounds check rejects them without another flag).
struct Pixels
{
    uint64_t base[B_ITEMS];
    int ih0[B_ITEMS];
    int iw0[B_ITEMS];
#if SCALED
    int ebase[B_ITEMS];   // index of the pixel's top-left tap in xe's item plane 0 (xe has fewer than 2^31 bytes)
#endif
};

// The K step at k0 for the thread's k group q = tid % KG: the address of the input tensor (part) it reads, the element offset of
// the tap and channel within a pixel, the tap's row and column offsets, and whether k0 + 8 q is inside the split.
struct KStep
{
    uint64_t x;
    uint64_t offset;
    int dh;
    int dw;
    bool inside;
    uint c8;   // the item index of the channel within a pixel ((g * CG + c) / 8)
};

KStep k_step(ConvParams p, uint g, uint kq, uint kEnd)
{
    KStep s;
    uint tap = kq / CG;
    uint c = kq - tap * CG;
    uint kh = tap / KW;
    s.dh = int(kh) * DH;
    s.dw = int(tap - kh * KW) * DW;
#if X_PARTS > 1
    uint part = c / PART_C;
    c -= part * PART_C;
    s.x = uint64_t(p.x);
    s.x = part == 1 ? uint64_t(p.x1) : s.x;
#if X_PARTS > 2
    s.x = part == 2 ? uint64_t(p.x2) : s.x;
#endif
#if X_PARTS > 3
    s.x = part == 3 ? uint64_t(p.x3) : s.x;
#endif
#else
    s.x = uint64_t(p.x);
#endif
    s.offset = uint64_t(int64_t(s.dh) * XS_H + int64_t(s.dw) * XS_W) + g * CG + c;
    s.inside = kq < kEnd;
    s.c8 = (g * CG + c) / 8;
    return s;
}

bool a_inside(uint mBase, uint tid, uint it, KStep s)
{
    return s.inside && (OG % TBM == 0 || mBase + (tid + it * NT) / KG < OG);
}

// Index (in uint4s) of A item it's 8 weights.
uint64_t a_index(uint g, uint mBase, uint k0, uint tid, uint it)
{
    return (uint64_t(g * OG + mBase + (tid + it * NT) / KG) * KTOT + k0 + (tid % KG) * 8) / 8;
}

bool b_inside(Pixels px, uint it, KStep s)
{
    int ih = px.ih0[it] + s.dh;
    int iw = px.iw0[it] + s.dw;
#if NOPAD
    return s.inside && px.ih0[it] != 0x40000000;
#else
    return s.inside && uint(ih) < uint(H) && uint(iw) < uint(W);
#endif
}

// Shared index (in uint4s) of item it of buffer buf: A row / B pixel (tid + it * NT) / KG, k group tid % KG.
uint a_slot(uint buf, uint tid, uint it) { return (buf * TBM + (tid + it * NT) / KG) * (SAS / 8) + tid % KG; }
// The tile pixel of B item it.
uint b_pixel(uint tid, uint it)
{
#if SCALED
    return (tid / 32) * (B_ITEMS * PPI) + it * PPI + (tid % 32) / KG;
#else
    return (tid + it * NT) / KG;
#endif
}
uint b_slot(uint buf, uint tid, uint it) { return (buf * TBN + b_pixel(tid, it)) * (SAS / 8) + tid % KG; }

// Global loads of the K step at k0 into registers; zero outside the tensors and at or past kEnd.
// SCALED: also the items' scale exponents be (0xFF outside, neutral for the block minimum).
void fetch(ConvParams p, uint g, uint mBase, uint k0, uint kEnd, uint tid, Pixels px, out uint4 a[A_ITEMS], out uint4 b[B_ITEMS],
    out uint be[B_ITEMS])
{
    KStep s = k_step(p, g, k0 + (tid % KG) * 8, kEnd);
    [ForceUnroll]
    for (uint it = 0; it < A_ITEMS; it++)
    {
        a[it] = 0;
        if (a_inside(mBase, tid, it, s))
        {
            a[it] = LOAD16A(p.w + a_index(g, mBase, k0, tid, it));
        }
    }
    [ForceUnroll]
    for (uint it = 0; it < B_ITEMS; it++)
    {
        b[it] = 0;
        be[it] = 0xFFu;
        if (b_inside(px, it, s))
        {
            b[it] = LOAD16A(s.x + (px.base[it] + s.offset) * 2);
#if SCALED
            be[it] = uint(*(uint8_t*)(uint64_t(p.xe) + uint(px.ebase[it] + (s.dh * W + s.dw) + int(s.c8) * (H * W))));
#endif
        }
    }
}

#if SCALED
// The half power of two 2^d (d <= 0) in both halves of a word; 0 below f16's subnormals (d < -24).
uint half_pow2(int d)
{
    uint h = d >= -14 ? uint(d + 15) << 10 : d >= -24 ? 1u << uint(d + 24) : 0u;
    return h | (h << 16);
}

// Scales the thread's B items of a step into their blocks' scales (see the SCALED remarks): each block's step exponent from the
// thread's items and all lanes of the subgroup (one subgroup minimum per block), the block's scale exponent cur
// (0 before the first nonzero step) moved to it when the step's values would overflow cur or fall below 2^3. Returns the factors
// that convert the blocks' accumulators (2^(new - old); 1 when unchanged). Every lane computes every block of its subgroup.
void scale_b(inout uint4 b[B_ITEMS], uint be[B_ITEMS], uint tid, inout uint cur[BPS], out float factor[BPS])
{
    uint e[BPS];
    [ForceUnroll]
    for (uint lb = 0; lb < BPS; lb++)
    {
        uint m = 0xFFu;
        [ForceUnroll]
        for (uint i = 0; i < IPB; i++)
        {
            m = min(m, be[lb * IPB + i]);
        }
        e[lb] = WaveActiveMin(m);
    }
    [ForceUnroll]
    for (uint lb = 0; lb < BPS; lb++)
    {
        uint m = e[lb];
        factor[lb] = 1.0;
        // 253 and above: every value of the step is zero (or below f32's normal range).
        if (m < 253 && (cur[lb] == 0 || cur[lb] > m || cur[lb] + 11 < m))
        {
            factor[lb] = cur[lb] == 0 ? 1.0 : asfloat(uint(clamp(127 + int(m) - int(cur[lb]), 1, 254)) << 23);
            cur[lb] = m;
        }
    }
    [ForceUnroll]
    for (uint it = 0; it < B_ITEMS; it++)
    {
        uint c = cur[it / IPB];
        half2 f = bit_cast<half2>(c == 0 ? 0u : half_pow2(int(c) - int(be[it])));
        b[it] = uint4(bit_cast<uint>(bit_cast<half2>(b[it].x) * f), bit_cast<uint>(bit_cast<half2>(b[it].y) * f),
                      bit_cast<uint>(bit_cast<half2>(b[it].z) * f), bit_cast<uint>(bit_cast<half2>(b[it].w) * f));
    }
}
#endif

#if !SCALED
#define BPS 1
#endif
void stage(uint buf, uint tid, uint4 a[A_ITEMS], uint4 b[B_ITEMS], uint be[B_ITEMS], inout uint cur[BPS])
{
#if SCALED
    float factor[BPS];
    scale_b(b, be, tid, cur, factor);
    if (tid % 32 < BPS)
    {
        [ForceUnroll]
        for (uint lb = 0; lb < BPS; lb++)
        {
            if (tid % 32 == lb)
            {
                sScB[buf * (TBN / 16) + (tid / 32) * BPS + lb] = factor[lb];
            }
        }
    }
#endif
    [ForceUnroll]
    for (uint it = 0; it < A_ITEMS; it++)
    {
        sA[a_slot(buf, tid, it)] = a[it];
    }
    [ForceUnroll]
    for (uint it = 0; it < B_ITEMS; it++)
    {
        sB[b_slot(buf, tid, it)] = b[it];
    }
}

// The products of the K step in buffer buf.
void products(uint buf, uint wm, uint wn, inout Acc acc[FRAG_M][FRAG_N])
{
#if SCALED
    // Blocks whose scale moved with this step convert their accumulators first (uniform per subgroup).
    [ForceUnroll]
    for (int j = 0; j < FRAG_N; j++)
    {
        float f = sScB[buf * (TBN / 16) + (wn + j * 16) / 16];
        if (f != 1.0)
        {
            [ForceUnroll]
            for (int i = 0; i < FRAG_M; i++)
            {
                acc[i][j] = acc[i][j] * f;
            }
        }
    }
#endif
    [ForceUnroll]
    for (uint kk = 0; kk < TBK; kk += 16)
    {
        MatB bf[FRAG_N];
        [ForceUnroll]
        for (int j = 0; j < FRAG_N; j++)
        {
            bf[j] = MatB.Load<CoopMatMatrixLayout.ColumnMajor>(sB, ((buf * TBN + wn + j * 16) * SAS + kk) / 8, SAS / 8);
        }
        [ForceUnroll]
        for (int i = 0; i < FRAG_M; i++)
        {
            MatA af = MatA.Load<CoopMatMatrixLayout.RowMajor>(sA, ((buf * TBM + wm + i * 16) * SAS + kk) / 8, SAS / 8);
            [ForceUnroll]
            for (int j = 0; j < FRAG_N; j++)
            {
                acc[i][j] = mma(af, bf[j], acc[i][j]);
            }
        }
    }
}

[shader("compute")]
[numthreads(NT, 1, 1)]
void conv_cl(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform ConvParams p)
{
    const uint tid = ltid.x;
    const uint sg = tid / 32;
    const uint g = gid.z / SPLITK;
    const uint split = gid.z % SPLITK;
    const uint HW = HO * WO;
    const uint NC = p.N * HW;
    // The output-channel tiles of a pixel tile are adjacent workgroups, so they read its input while it is in L2.
    const uint mBase = (gid.x % M_TILES) * TBM;
    const uint colBase = (gid.x / M_TILES) * TBN;
    const uint kBeg = split * KPS;
    const uint kEnd = min(uint(KTOT), kBeg + KPS);
    const uint wm = (sg / WARPS_N) * (FRAG_M * 16);
    const uint wn = (sg % WARPS_N) * (FRAG_N * 16);

    Pixels px;
    [ForceUnroll]
    for (uint it = 0; it < B_ITEMS; it++)
    {
        uint bj = colBase + b_pixel(tid, it);
        uint bn = bj / HW;
        uint bpix = bj - bn * HW;
        uint boh = bpix / WO;
        uint bow = bpix - boh * WO;
        bool valid = bj < NC;
        px.ih0[it] = valid ? int(boh) * SH - PH : 0x40000000;
        px.iw0[it] = int(bow) * SW - PW;
        px.base[it] = valid ? uint64_t(bn) * XS_N + uint64_t(int64_t(px.ih0[it]) * XS_H + int64_t(px.iw0[it]) * XS_W) : 0;
#if SCALED
        px.ebase[it] = valid ? int(bn) * XE_N + px.ih0[it] * W + px.iw0[it] : 0;
#endif
    }

    Acc acc[FRAG_M][FRAG_N];
    [ForceUnroll]
    for (int i = 0; i < FRAG_M; i++)
    {
        [ForceUnroll]
        for (int j = 0; j < FRAG_N; j++)
        {
            acc[i][j] = Acc(0.0);
        }
    }

    uint4 a[A_ITEMS];
    uint4 b[B_ITEMS];
    uint be[B_ITEMS];
    uint cur[BPS];   // SCALED: the scale exponents of the subgroup's 16-pixel blocks (see scale_b)
    [ForceUnroll]
    for (uint lb = 0; lb < BPS; lb++)
    {
        cur[lb] = 0;
    }
#if SCALED
    // The inverses of the tile rows' weight scales, for the epilogue (published by the first step's barrier).
    for (uint r = tid; r < TBM; r += NT)
    {
        sInvWs[r] = mBase + r < OG ? asfloat(0x7F000000u - asuint(p.ws[g * OG + mBase + r])) : 1.0;
    }
#endif
    fetch(p, g, mBase, kBeg, kEnd, tid, px, a, b, be);
    stage(0, tid, a, b, be, cur);
    GroupMemoryBarrierWithGroupSync();
    uint buf = 0;
    for (uint k0 = kBeg; k0 < kEnd; k0 += TBK)
    {
        bool more = k0 + TBK < kEnd;
        if (more)
        {
            fetch(p, g, mBase, k0 + TBK, kEnd, tid, px, a, b, be);
        }

        products(buf, wm, wn, acc);
#if CL_SINGLE
        GroupMemoryBarrierWithGroupSync();
        if (more)
        {
            stage(0, tid, a, b, be, cur);
        }
        GroupMemoryBarrierWithGroupSync();
#else
        if (more)
        {
            stage(buf ^ 1, tid, a, b, be, cur);
        }
        GroupMemoryBarrierWithGroupSync();
        buf ^= 1;
#endif
    }

    // ---- epilogue: per row of fragments, each subgroup stages its 16 x (FRAG_N * 16) results in the (now free) A tiles and
    // stores them along the pixels, 32 consecutive outputs per store (+ bias, fused epilogue) ----
#if SCALED
    [ForceUnroll]
    for (uint lb = 0; lb < BPS; lb++)
    {
        if (tid % 32 == lb)
        {
            sInvB[(tid / 32) * BPS + lb] = cur[lb] == 0 ? 1.0 : asfloat((254u - cur[lb]) << 23);
        }
    }
#endif
    GroupMemoryBarrierWithGroupSync();
    uint64_t outBase = uint64_t(split) * uint64_t(p.N) * (O * HW);
    const uint lane = tid % 32;
    const uint slice = sg * (FRAG_N * 256);
    [ForceUnroll]
    for (int i = 0; i < FRAG_M; i++)
    {
        [ForceUnroll]
        for (int j = 0; j < FRAG_N; j++)
        {
#if SCALED
            float invB = sInvB[(wn + j * 16) / 16];
            if (invB != 1.0)
            {
                acc[i][j] = acc[i][j] * invB;
            }
#endif
            acc[i][j].Store<CoopMatMatrixLayout.RowMajor>(sA, (slice + j * 16) / 4, FRAG_N * 4);
        }
        GroupMemoryBarrierWithGroupSync();
        // All loads (staged results, bias, residual) before the first store: the compiler cannot tell that y does not alias them,
        // so a load after a store would wait for it (a fused residual add ran 3.5 x slower with the loads between the stores).
        float v[FRAG_N * 8];
        uint64_t at[FRAG_N * 8];
#if Y_GAP
        uint64_t yGap[FRAG_N * 8];
#endif
        bool inside[FRAG_N * 8];
        [ForceUnroll]
        for (uint e = 0; e < FRAG_N * 8; e++)
        {
            uint w = lane + e * 32;
            uint m = mBase + wm + i * 16 + w / (FRAG_N * 16);
            uint col = colBase + wn + w % (FRAG_N * 16);
            inside[e] = m < OG && col < NC;
            uint n = col / HW;
            uint o = g * OG + m;
            at[e] = outBase + uint64_t(n) * (O * HW) + uint64_t(o) * HW + (col - n * HW);
#if Y_GAP
            yGap[e] = uint64_t(n) * Y_GAP;
#endif
            uint staged = slice + w;
            v[e] = asfloat(sA[staged / 4][staged % 4]);
#if SCALED
            // The weight row's scale (the block's was undone in the accumulators; powers of two: exact).
            v[e] = v[e] * sInvWs[wm + i * 16 + w / (FRAG_N * 16)];
#endif
#if SPLITK == 1 && HAS_BIAS
            v[e] += inside[e] ? p.bias[o] : 0.0;
#endif
#if SPLITK == 1 && EPI && EPI_RES
            v[e] = CONV_EPI_AT(v[e], inside[e] ? p.res[at[e]] : 0.0, inside[e] ? o : 0);
#elif SPLITK == 1 && EPI
            v[e] = CONV_EPI_AT(v[e], 0.0, inside[e] ? o : 0);
#endif
        }
        [ForceUnroll]
        for (uint e = 0; e < FRAG_N * 8; e++)
        {
            if (inside[e] && !YS_ONLY)
            {
#if Y_GAP
                p.y[at[e] + yGap[e]] = v[e];
#else
                p.y[at[e]] = v[e];
#endif
            }
        }
#if YS && FRAG_N % 2 == 0
        // The scaled channels-last form of the stored values (#542). With FRAG_N even, lane l holds all 16 rows of the pixels
        // l + 32 b (b < FRAG_N / 2) of the subgroup's slice: v[row * (FRAG_N / 2) + b]. Each lane packs both 8-channel items of
        // its pixels from registers; its two 16-byte stores per pixel fill one 32-byte sector (as conv_cl_stage's).
        [ForceUnroll]
        for (uint b = 0; b < FRAG_N / 2; b++)
        {
            uint col = colBase + wn + lane + b * 32;
            uint n = col / HW;
            uint r = col - n * HW;
            [ForceUnroll]
            for (uint half8 = 0; half8 < 2; half8++)
            {
                uint m = mBase + wm + i * 16 + half8 * 8;
                if (m < OG && col < NC)
                {
                    float iv[8];
                    [ForceUnroll]
                    for (uint j = 0; j < 8; j++)
                    {
                        iv[j] = v[(half8 * 8 + j) * (FRAG_N / 2) + b];
                    }
                    uint o8 = (g * OG + m) / 8;
                    uint4 packed;
                    uint ex = conv_scaled_item(iv, packed);
                    STORE16A(p.ys + (uint64_t(n) * HW + r) * YS_PS + o8, packed);
                    YS_STORE_E(uint64_t(n) * YS_EN + uint64_t(o8) * HW + r, ex);
                }
            }
        }
#elif YS
        // FRAG_N odd: the values back into the subgroup's slice (16 rows x FRAG_N * 16 pixels), then each lane packs FRAG_N items
        // of 8 output channels of one pixel (lanes along the pixels).
        [ForceUnroll]
        for (uint e = 0; e < FRAG_N * 8; e++)
        {
            uint staged = slice + lane + e * 32;
            // Neighbouring lanes store components of one shared uint4: never in MSL (docs/notes/metal.md "Threadgroup vectors", #2182).
            // conv_cl needs 16x16 f16 / bf16 fragments, which Metal does not have (ChooseConvChannelsLast).
            sA[staged / 4][staged % 4] = asuint(v[e]);
        }
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll]
        for (uint t = 0; t < FRAG_N; t++)
        {
            uint q = lane + t * 32;
            uint px = q % (FRAG_N * 16);
            uint half8 = q / (FRAG_N * 16);
            uint m = mBase + wm + i * 16 + half8 * 8;
            uint col = colBase + wn + px;
            if (m < OG && col < NC)
            {
                float iv[8];
                [ForceUnroll]
                for (uint j = 0; j < 8; j++)
                {
                    uint st = slice + (half8 * 8 + j) * (FRAG_N * 16) + px;
                    iv[j] = asfloat(sA[st / 4][st % 4]);
                }
                uint n = col / HW;
                uint r = col - n * HW;
                uint o8 = (g * OG + m) / 8;
                uint4 packed;
                uint ex = conv_scaled_item(iv, packed);
                STORE16A(p.ys + (uint64_t(n) * HW + r) * YS_PS + o8, packed);
                YS_STORE_E(uint64_t(n) * YS_EN + uint64_t(o8) * HW + r, ex);
            }
        }
#endif
        GroupMemoryBarrierWithGroupSync();
    }
}
#endif
