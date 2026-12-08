// Int8 implicit-GEMM convolution on int8 cooperative matrices for Vulkan (#1723; DeviceFeatures.MatrixInt8, 32-lane subgroups): the
// convolutions of static int8 QDQ files (Conv with the int8_codes attribute: x holds integer codes in [-128, 127], every weight row is
// int8 codes times one scale), y[n, o, oh, ow] = scale[o] * sum_k im2col(x)[pix, k] * W[o, k] (+ bias[o]), then the fused elementwise
// group. The Slang counterpart of conv_int8.cu (CUDA, mma.sync) with the same tensors, parameters and macros.
//
//  conv_int8       : one 16x16x32 int8 MMA (int32 accumulate) per 16 output pixels x 16 output channels x 32 reduction values, exact
//                    integer sums. GEMM view: M = output pixels (n, oh, ow), N = output channels, K tap-major (k = (kh * KW + kw) * CP + c).
//                    x is channels-last int8 [N][H][W][CP] (CP = C padded to CHUNK; the padding channels may hold anything, their weights
//                    are 0), staged by conv_int8_stage or written by its producer; w is [O][KP] int8 (KP = KH * KW * CP rounded up to BK,
//                    zero codes past the taps). A workgroup of WARPS_M x WARPS_N subgroups covers BM = WARPS_M * 32 pixels x
//                    BN = WARPS_N * 32 channels (2 x 2 fragments per subgroup); each K step of BK = 64 values is fetched into registers
//                    (16 bytes per item: 16 / CHUNK input pixel runs, zero outside the image / past the taps / past M or O) during the
//                    previous step's MMAs and staged into the other of two shared buffers (80-byte rows), one barrier per step.
//                    The tile's int32 sums then go through shared memory as [BN][BM] (pixels fast), so the f32 stores of y [N, O, HO, WO]
//                    run along the pixels.
//                    SPLIT > 1 (SPLITK_FUSED, splitk.slang): grid z sums KPS steps each, writes its tile to slice z of part
//                    ([SPLIT][tiles][BN * BM] int32, coherent stores) and counts its arrival in arrivals[tile]; the last workgroup of a
//                    tile adds the other slices (integer sums: the order does not matter), resets the counter and stores.
//                    The store: v = (float)sum * scale[o] (+ bias[o]), then CI8_EPI(v, o, r) when defined (the generated epilogue, defined
//                    before this file with CI8_EPI_FIELDS; r the dense [N, O, HO, WO] index; with CI8_EPI_CODES it takes a fourth argument,
//                    the codes of a value inside the group that CI8_Y8 stores instead of y's), stored into y [N, O, HO, WO] f32
//                    (+ n * Y_GAP) unless CI8_Y is 0, and with CI8_Y8 as the int8 channels-last input of the next int8 convolutions
//                    (y8 [N][HO][WO][O], the value rounded and clamped; through shared memory, 16 bytes per store).
//  conv_int8_stage : x [N, C, H, W] f32 codes (strides XS_*) to the channels-last int8 form [N][H][W][CP], 4 channels per thread
//                    (channels past C are 0).
//
// Macros: C, CP, CHUNK (4, 8 or 16; CP % CHUNK == 0), H, W, O (O % 4 == 0; with CI8_Y8 O % 16 == 0), HO, WO, KH, KW, SH, SW, PH, PW, DH,
// DW, KP, WARPS_M, WARPS_N, SPLIT, KPS, HAS_BIAS, Y_GAP, CI8_Y, CI8_Y8; the stage kernel: KERNEL_CONV_INT8_STAGE, C, CP, H, W, XS_N,
// XS_C, XS_H, XS_W.
#include "common.slang"
using namespace linalg;

uint ci8_byte(float v)
{
    return uint(int(clamp(round(v), -128.0, 127.0))) & 255u;
}

#ifdef KERNEL_CONV_INT8_STAGE
struct StageParams
{
    float* x;
    uint* y8;
    uint pixels;   // N * H * W
    uint total;    // pixels * CP / 4
};

[shader("compute")]
[numthreads(256, 1, 1)]
void conv_int8_stage(uint3 dtid : SV_DispatchThreadID, uniform StageParams p)
{
    uint i = dtid.x;
    if (i >= p.total)
    {
        return;
    }

    uint pix = i % p.pixels;
    uint c0 = (i / p.pixels) * 4u;
    uint n = pix / (H * W);
    uint r = pix - n * (H * W);
    uint h = r / W;
    uint w = r - h * W;
    uint64_t base = uint64_t(n) * XS_N + uint64_t(h) * XS_H + uint64_t(w) * XS_W;
    uint word = 0;
    [ForceUnroll]
    for (uint j = 0; j < 4; j++)
    {
        uint c = c0 + j;
        float v = c < C ? p.x[base + uint64_t(c) * XS_C] : 0.0;
        word |= ci8_byte(v) << (8 * j);
    }

    p.y8[(uint64_t(pix) * CP + c0) / 4] = word;
}
#else

#ifndef CI8_Y
#define CI8_Y 1
#endif
#ifndef CI8_Y8
#define CI8_Y8 0
#endif
#ifndef Y_GAP
#define Y_GAP 0
#endif
#ifndef SPLIT
#define SPLIT 1
#endif
#ifndef CI8_EPI_FIELDS
#define CI8_EPI_FIELDS
#endif
#ifndef CI8_ROTATE
#define CI8_ROTATE 1
#endif

#if SPLIT > 1
#define SPLITK SPLIT
#define SPLITK_FUSED 1
#include "splitk.slang"
#endif

#define CI8_THREADS (WARPS_M * WARPS_N * 32)
#define CI8_BM (WARPS_M * 32)
#define CI8_BN (WARPS_N * 32)
#define CI8_BK 64
// Staged rows of 64 bytes padded by 16 (80 bytes apart: conflict-free fragment loads), in uint4.
#define CI8_RS 5
#define CI8_STAGE ((CI8_BM + CI8_BN) * CI8_RS)
#define CI8_HWO (HO * WO)
#define CI8_TAPS (KH * KW)
#define CI8_STEPS (KP / CI8_BK)
#define CI8_A_ITEMS (CI8_BM * 4 / CI8_THREADS)
#define CI8_B_ITEMS (CI8_BN * 4 / CI8_THREADS)
// The tile's int32 sums [BN][BM] and (CI8_Y8) its codes [BM][BN] bytes, in uint4; they reuse the staging buffers.
#define CI8_TILE (CI8_BM * CI8_BN / 4)
#if CI8_Y8
#define CI8_CODES (CI8_BM * CI8_BN / 16)
#else
#define CI8_CODES 0
#endif
#define CI8_SMEM (2 * CI8_STAGE > CI8_TILE + CI8_CODES ? 2 * CI8_STAGE : CI8_TILE + CI8_CODES)

typealias MatA8 = CoopMat<int8_t, MemoryScope.Subgroup, 16, 32, CoopMatMatrixUse.MatrixA>;
typealias MatB8 = CoopMat<int8_t, MemoryScope.Subgroup, 32, 16, CoopMatMatrixUse.MatrixB>;
typealias AccI = CoopMat<int, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

struct Params
{
    uint8_t* x;
    uint8_t* w;
    float* scale;
    float* bias;
    float* y;
    uint* part;         // SPLIT > 1: the int32 partial tiles
    uint* arrivals;     // SPLIT > 1: one counter per output tile
    uint8_t* y8;        // CI8_Y8: the int8 channels-last output
    CI8_EPI_FIELDS
    uint n;             // batch items
};

groupshared uint4 sMem[CI8_SMEM];

// CHUNK bytes of x at channel-last byte offset `at` (a multiple of CHUNK), as the words of a uint4 from word `first`.
void ci8_fetch_chunk(uint8_t* x, uint64_t at, uint first, inout uint4 v)
{
#if CHUNK == 16
    v = LOAD16A(byteAt(x, at));
#elif CHUNK == 8
    uint2 d = loadAligned<8>((uint2*)byteAt(x, at));
    v[first] = d.x;
    v[first + 1] = d.y;
#else
    v[first] = *(uint*)byteAt(x, at);
#endif
}

// The stored value of output (m, o) from its integer sum s (the scale, the bias and the epilogue), and the value whose codes CI8_Y8 stores.
float ci8_value(Params p, uint m, uint o, int s, out float code)
{
    float v = float(s) * p.scale[o];
#if HAS_BIAS
    v += p.bias[o];
#endif
#ifdef CI8_EPI
    uint n = m / CI8_HWO;
    uint64_t r = (uint64_t(n) * O + o) * CI8_HWO + (m - n * CI8_HWO);
#ifdef CI8_EPI_CODES
    v = CI8_EPI(v, o, r, code);
#else
    v = CI8_EPI(v, o, r);
    code = v;
#endif
#else
    code = v;
#endif
    return v;
}

[shader("compute")]
[numthreads(CI8_THREADS, 1, 1)]
void conv_int8(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
    uint tid = ltid.x;
    uint sg = tid / 32;
    uint wm = sg % WARPS_M, wn = sg / WARPS_M;
    uint M = p.n * CI8_HWO;
    uint m0 = gid.x * CI8_BM, o0 = gid.y * CI8_BN;
    uint s0 = gid.z * KPS;
    uint steps = min(uint(KPS), uint(CI8_STEPS) - s0);
    // Each workgroup starts its K steps at its own offset (and wraps around), as conv_int8.cu: the workgroups of one wave run in step, so
    // without it every workgroup of a column (row) tile requests the same weight (pixel) lines at once. The sums do not depend on the order.
    uint rot = CI8_ROTATE ? (gid.x * 5u + gid.y * 3u) % steps : 0u;

    // The pixel rows this thread fetches (fixed across steps): their input origin and batch offset; rows past M start far outside the image.
    int ih0[CI8_A_ITEMS], iw0[CI8_A_ITEMS];
    uint64_t xb[CI8_A_ITEMS];
    [ForceUnroll]
    for (uint i = 0; i < CI8_A_ITEMS; i++)
    {
        uint idx = tid + i * CI8_THREADS;
        uint m = m0 + idx / 4;
        uint mm = m < M ? m : 0u;
        uint n = mm / CI8_HWO;
        uint rem = mm - n * CI8_HWO;
        uint oh = rem / WO;
        uint ow = rem - oh * WO;
        ih0[i] = m < M ? int(oh * SH) - PH : -(1 << 20);
        iw0[i] = int(ow * SW) - PW;
        xb[i] = uint64_t(n) * (H * W) * CP;
    }

    uint4 xa[CI8_A_ITEMS];
    uint4 wb[CI8_B_ITEMS];
    #define CI8_FETCH(t)                                                                                    \
    {                                                                                                       \
        uint u = (t) + rot;                                                                                 \
        uint step = s0 + (u >= steps ? u - steps : u);                                                      \
        [ForceUnroll]                                                                                       \
        for (uint i = 0; i < CI8_A_ITEMS; i++)                                                              \
        {                                                                                                   \
            uint idx = tid + i * CI8_THREADS;                                                               \
            uint q = idx % 4;                                                                               \
            xa[i] = uint4(0);                                                                               \
            [ForceUnroll]                                                                                   \
            for (uint c8 = 0; c8 < 16 / CHUNK; c8++)                                                        \
            {                                                                                               \
                uint k = step * CI8_BK + q * 16 + c8 * CHUNK;                                               \
                uint tap = k / CP;                                                                          \
                uint c = k - tap * CP;                                                                      \
                uint kh = tap / KW;                                                                         \
                uint kw = tap - kh * KW;                                                                    \
                int ih = ih0[i] + int(kh * DH);                                                             \
                int iw = iw0[i] + int(kw * DW);                                                             \
                if (tap < CI8_TAPS && uint(ih) < H && uint(iw) < W)                                         \
                {                                                                                           \
                    ci8_fetch_chunk(p.x, xb[i] + (uint64_t(uint(ih)) * W + uint(iw)) * CP + c, c8 * CHUNK / 4, xa[i]); \
                }                                                                                           \
            }                                                                                               \
        }                                                                                                   \
        [ForceUnroll]                                                                                       \
        for (uint i = 0; i < CI8_B_ITEMS; i++)                                                              \
        {                                                                                                   \
            uint idx = tid + i * CI8_THREADS;                                                               \
            uint o = o0 + idx / 4;                                                                          \
            wb[i] = o < O ? LOAD16A(byteAt(p.w, uint64_t(o) * KP + step * CI8_BK + (idx % 4) * 16)) : uint4(0); \
        }                                                                                                   \
    }
    #define CI8_STAGE_TO(buf)                                                                               \
    {                                                                                                       \
        [ForceUnroll]                                                                                       \
        for (uint i = 0; i < CI8_A_ITEMS; i++)                                                              \
        {                                                                                                   \
            uint idx = tid + i * CI8_THREADS;                                                               \
            sMem[(buf) * CI8_STAGE + (idx / 4) * CI8_RS + idx % 4] = xa[i];                                 \
        }                                                                                                   \
        [ForceUnroll]                                                                                       \
        for (uint i = 0; i < CI8_B_ITEMS; i++)                                                              \
        {                                                                                                   \
            uint idx = tid + i * CI8_THREADS;                                                               \
            sMem[(buf) * CI8_STAGE + (CI8_BM + idx / 4) * CI8_RS + idx % 4] = wb[i];                        \
        }                                                                                                   \
    }

    AccI acc[2][2];
    [ForceUnroll] for (uint i = 0; i < 2; i++) [ForceUnroll] for (uint j = 0; j < 2; j++) acc[i][j] = AccI(0);

    // The next step's loads are in registers during this step's MMAs, then staged into the other shared buffer (one barrier per step).
    // Deeper register rings (loads of 2-3 steps in flight) measured no faster on the RTX 4090 and spilled at 128 x 64 tiles.
    CI8_FETCH(0)
    CI8_STAGE_TO(0)
    GroupMemoryBarrierWithGroupSync();
    for (uint t = 0; t < steps; t++)
    {
        bool more = t + 1 < steps;
        if (more)
        {
            CI8_FETCH(t + 1)
        }

        uint sa = (t & 1) * CI8_STAGE;
        uint sb = sa + CI8_BM * CI8_RS;
        [ForceUnroll]
        for (uint kk = 0; kk < CI8_BK / 32; kk++)
        {
            MatB8 b[2];
            [ForceUnroll]
            for (uint j = 0; j < 2; j++)
            {
                b[j] = MatB8.Load<CoopMatMatrixLayout.ColumnMajor>(sMem, sb + (wn * 32 + j * 16) * CI8_RS + kk * 2, CI8_RS);
            }

            [ForceUnroll]
            for (uint i = 0; i < 2; i++)
            {
                MatA8 a = MatA8.Load<CoopMatMatrixLayout.RowMajor>(sMem, sa + (wm * 32 + i * 16) * CI8_RS + kk * 2, CI8_RS);
                [ForceUnroll]
                for (uint j = 0; j < 2; j++)
                {
                    acc[i][j] = coopMatMulAdd<int, false>(a, b[j], acc[i][j]);
                }
            }
        }

        if (more)
        {
            // The other buffer was last read in step t - 1, before every subgroup passed the previous barrier.
            CI8_STAGE_TO((t + 1) & 1)
        }

        GroupMemoryBarrierWithGroupSync();
    }
    #undef CI8_FETCH
    #undef CI8_STAGE_TO

    // The tile's sums as [BN][BM] (column-major fragments: a fragment's pixels are contiguous).
    [ForceUnroll]
    for (uint i = 0; i < 2; i++)
    {
        [ForceUnroll]
        for (uint j = 0; j < 2; j++)
        {
            acc[i][j].Store<CoopMatMatrixLayout.ColumnMajor>(sMem, ((wn * 32 + j * 16) * CI8_BM + wm * 32 + i * 16) / 4, CI8_BM / 4);
        }
    }

    GroupMemoryBarrierWithGroupSync();
#if SPLIT > 1
    {
        uint tilesX = (M + CI8_BM - 1) / CI8_BM;
        uint tiles = tilesX * ((O + CI8_BN - 1) / CI8_BN);
        uint tile = gid.y * tilesX + gid.x;
        uint4* slices = (uint4*)p.part;
        for (uint i = tid; i < CI8_TILE; i += CI8_THREADS)
        {
            XWG_STORE(slices + (uint64_t(gid.z) * tiles + tile) * CI8_TILE + i, sMem[i]);
        }

        if (!splitk_arrive(p.arrivals, tile, tid))
        {
            return;
        }

        for (uint z = 0; z < SPLIT; z++)
        {
            if (z == gid.z)
            {
                continue;
            }

            for (uint i = tid; i < CI8_TILE; i += CI8_THREADS)
            {
                sMem[i] += XWG_LOAD(slices + (uint64_t(z) * tiles + tile) * CI8_TILE + i);
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }
#endif

    // Four channels of one pixel per thread (pixels fast: the f32 stores of y run along the pixels); CI8_TILE / CI8_THREADS = 8 items per
    // thread, unrolled so that their scale, bias and epilogue loads overlap.
    [ForceUnroll]
    for (uint it = 0; it < CI8_TILE / CI8_THREADS; it++)
    {
        uint i = tid + it * CI8_THREADS;
        uint ml = i % CI8_BM, oq = i / CI8_BM;
        uint m = m0 + ml, o = o0 + oq * 4;
        if (m < M && o < O)
        {
            uint n = m / CI8_HWO;
            uint pix = m - n * CI8_HWO;
            uint word = 0;
            [ForceUnroll]
            for (uint e = 0; e < 4; e++)
            {
                uint at = (oq * 4 + e) * CI8_BM + ml;
                float code;
                float v = ci8_value(p, m, o + e, int(sMem[at / 4][at % 4]), code);
#if CI8_Y
                p.y[uint64_t(n) * (uint64_t(O) * CI8_HWO + Y_GAP) + uint64_t(o + e) * CI8_HWO + pix] = v;
#endif
                word |= ci8_byte(code) << (8 * e);
            }
#if CI8_Y8
            uint ct = ml * (CI8_BN / 4) + oq;
            // Four threads store the components of one shared uint4: never in MSL (docs/notes/metal.md "Threadgroup vectors", #2182).
            // This kernel is SPIR-V with int8 cooperative matrices only (ConvInt8Vulkan).
            sMem[CI8_TILE + ct / 4][ct % 4] = word;
#endif
        }
    }

#if CI8_Y8
    // The codes 16 channels at a time (O % 16 == 0: whole items).
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (uint it = 0; it < CI8_CODES / CI8_THREADS; it++)
    {
        uint i = tid + it * CI8_THREADS;
        uint ml = i / (CI8_BN / 16), g = i % (CI8_BN / 16);
        uint m = m0 + ml, o = o0 + g * 16;
        if (m < M && o < O)
        {
            STORE16A((uint4*)byteAt(p.y8, uint64_t(m) * O + o), sMem[CI8_TILE + i]);
        }
    }
#endif
}
#endif
