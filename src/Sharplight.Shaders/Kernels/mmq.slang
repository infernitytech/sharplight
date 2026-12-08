// Integer tensor-core GEMM for prefill-sized batches (DeviceFeatures.MatrixInt8): y[t, n] = sum_k x[t, k] * W[n, k].
//
// x arrives q8_1-quantized (quantize_q8_1 in mmvq.slang: per row [K int8 q][K/32 float2 (d, d * sum q)]), the weight
// blocks are unpacked to int8 codes with one scale (and min) per 32 values. Every 32-value K block is one 16x16x32 int8
// MMA into a fresh int32 accumulator, which is scaled into f32 registers:
//     acc[t, n] += d_x[t] * d_w[n] * C[t, n] - s_x[t] * m_w[n]           (m_w: the K-quant min term, d_min * m)
// Q6_K has a scale per 16 values: its block takes a second MMA against the codes of the upper half only,
//     acc[t, n] += d_x[t] * (d_lo[n] * C[t, n] + (d_hi[n] - d_lo[n]) * C_hi[t, n]).
//
// The scaling needs the (row, column) of each accumulator element a lane holds, which the cooperative-matrix API leaves
// to the implementation. The kernel reads it once by loading an index matrix. When the layout is the 2-row x 4-column
// pattern of NVIDIA's mma fragments (checked at run time over the subgroup, see PAIR_LAYOUT) a lane loads the scales of
// 2 rows and 4 columns per fragment and block; otherwise it loads them per element (correct for any layout, slower).
//
// Workgroup = MQ_WM x MQ_WN subgroups, each owning MQ_FM x MQ_FN 16x16 output fragments, i.e. a tile of
// (MQ_WM * MQ_FM * 16) tokens x (MQ_WN * MQ_FN * 16) weight rows. K is walked in stages of MQ_BK values (staged in shared
// memory, the next stage prefetched into registers during the MMAs). SPLITK > 1: workgroup z sums its share of K into
// slice z of y ([SPLITK][T][N], reduced by splitk_reduce in matmul.slang).
//
// MQ_INTEGER (#1704, q8_0r only): the weights' block scales are all 1 and x holds integer codes (block scale 1, quantize_q8_1's
// Q8_INTEGER), so the int32 MMAs chain over all of K into int32 accumulators (no per-block scaling, no scales staged; |sum| < 2^31 for
// K < 2^17) and the store converts once. The integer products of static int8 QDQ files (QuantizedProducts, WeightInfo.UnitBlockScales).
// MM_EPI (mm_epi.slang, SPLITK 1 only): the store applies the generated elementwise group (the scale vector, the output's QDQ, bias, GELU,
// residual) and y is the group's output, dense rows of N; MM_EPI_SCALARS declares the group's one-element constants as float
// parameters after T (c0, c1, ...; MM_EPI_SCALARS_READ passes them), so layers differing only in their scales share one kernel.
// Y_SPLIT (SPLITK 1, MQ_YS; #1747): the store also writes the stored values (after MM_EPI) as block-split rows into ys (common.slang,
// SPLIT_BLOCK_ROW_BYTES; Y_SPLIT_PARTS 1: block-scaled rows, SCALED_BLOCK_ROW_BYTES), the x of an f32-weights split-f16 GEMM reading them
// with X_BLOCKS (gemm_cm2), as matmul.slang's Y_SPLIT store does: 1 = the f32 rows too, 2 = the block-split rows only. Needs even MQ_FN
// and N % 32 == 0 (a subgroup's fragment pair is one 32-column block) and the mma accumulator layout (DeviceFeatures.MatrixMmaLayout: the
// quad lane ^ 1 / ^ 2 holds the rest of a block row). MQ_YS: Params has the ys pointer (every variant of a launch that may write it).
//
// MM_EPI_ARGS up to 6 (#1746: DINOv2's o / down projections read scales, bias, layer-scale gamma and residual). MM_EPI_YSPLIT (#1746): the
// product's column members (a QDQ encoder's merged q / k / v) are stored each through its own group into its own output (y, y1, y2;
// mm_epi.slang); a tile's MQ_BN columns lie in one member (member starts are multiples of MQ_BN).
// Specialization macros: WFMT (q8_0r, q4_k, q5_k, q6_k, iq4_nl, iq4_xs, q4z_g32, q4z_g128), K, N, Y_STRIDE, ROW_BYTES, MQ_WM, MQ_WN, MQ_FM,
// MQ_FN, MQ_BK, SPLITK, MQ_GENERIC_LAYOUT (1: always use the per-element scale loads; tests).
// Requires K % MQ_BK == 0, 32-lane subgroups.
#include "common.slang"
using namespace linalg;

#define QROW (K + K / 4)

#ifndef MQ_WM
#define MQ_WM 2
#endif
#ifndef MQ_WN
#define MQ_WN 4
#endif
#ifndef MQ_FM
#define MQ_FM 4
#endif
#ifndef MQ_FN
#define MQ_FN 2
#endif
#ifndef MQ_BK
#define MQ_BK 64
#endif
#ifndef SPLITK
#define SPLITK 1
#endif
#ifndef MQ_GENERIC_LAYOUT
#define MQ_GENERIC_LAYOUT 0
#endif
#ifndef MQ_INTEGER
#define MQ_INTEGER 0
#endif
// MQ_Y_PAIRS: y rows (Y_STRIDE) and y itself are 8-byte aligned, so the pair layout stores two columns at once.
#ifndef MQ_Y_PAIRS
#define MQ_Y_PAIRS 0
#endif
#ifndef MM_EPI
#define MM_EPI 0
#endif
#ifndef MM_EPI_SCALARS
#define MM_EPI_SCALARS
#endif
#if MQ_INTEGER && WFMT != FMT_Q8_0R
#error "gemm_mmq: MQ_INTEGER needs q8_0r weights"
#endif
#ifndef MM_EPI_YSPLIT
#define MM_EPI_YSPLIT 0
#endif
#if MM_EPI && SPLITK > 1
#error "gemm_mmq: the store epilogue needs SPLITK 1"
#endif
#ifndef MQ_YS
#define MQ_YS 0
#endif
#ifndef Y_SPLIT
#define Y_SPLIT 0
#endif
#ifndef Y_SPLIT_PARTS
#define Y_SPLIT_PARTS 3
#endif
#if Y_SPLIT && (!MQ_YS || SPLITK > 1 || MM_EPI_YSPLIT || MQ_FN % 2 != 0 || N % 32 != 0 || MQ_GENERIC_LAYOUT || (Y_SPLIT == 1 && !MQ_Y_PAIRS))
#error "gemm_mmq: Y_SPLIT needs MQ_YS, SPLITK 1, an even MQ_FN, N % 32 == 0, the pair layout and (Y_SPLIT 1) MQ_Y_PAIRS"
#endif
#if Y_SPLIT_PARTS == 1
#define Y_SPLIT_HALVES 1
#else
#define Y_SPLIT_HALVES 2
#endif
#define Y_SPLIT_ROW_BYTES(n) (2 * Y_SPLIT_HALVES * uint64_t(n) + SPLIT_BLOCK_SCALE_BYTES(n))

#define MQ_THREADS (MQ_WM * MQ_WN * 32)
#define MQ_BM (MQ_WM * MQ_FM * 16)
#define MQ_BN (MQ_WN * MQ_FN * 16)
#define MQ_BLOCKS (MQ_BK / 32)
// Shared int8 rows are padded by 16 bytes (rows 80 or 144 bytes apart: conflict-free fragment loads); sizes in uint4.
#define MQ_RS (MQ_BK / 16 + 1)
// Load items per thread: activation uint4s, activation block scales, weight units (MQ_UB 32-value blocks of one row).
#define MQ_A_ITEMS ((MQ_BM * MQ_BK / 16 + MQ_THREADS - 1) / MQ_THREADS)
#define MQ_AS_ITEMS ((MQ_BM * MQ_BLOCKS + MQ_THREADS - 1) / MQ_THREADS)
#define MQ_B_ITEMS ((MQ_BN * (MQ_BLOCKS / MQ_UB) + MQ_THREADS - 1) / MQ_THREADS)
#define MQ_A_SIZE (MQ_BM * MQ_RS)
#if MM_EPI && MM_EPI_YSPLIT && (MM_EPI_YSPLIT_O1 % MQ_BN != 0 || (MM_EPI_YSPLIT > 2 && MM_EPI_YSPLIT_O2 % MQ_BN != 0))
#error "gemm_mmq: the column members of MM_EPI_YSPLIT must start at multiples of the tile width"
#endif
#define MQ_B_SIZE (MQ_BN * MQ_RS)

#if (WFMT == FMT_Q4_K || WFMT == FMT_Q5_K) && MQ_BK >= 64
// The two 32-value blocks of a K-quant pair share their code bytes (low and high nibbles): one unit loads both.
#define MQ_UB 2
#else
#define MQ_UB 1
#endif
#if WFMT == FMT_Q4_K || WFMT == FMT_Q5_K || WFMT == FMT_Q4Z_G32 || WFMT == FMT_Q4Z_G32C || WFMT == FMT_Q4Z_G128
#define MQ_MIN 1
#else
#define MQ_MIN 0
#endif
#if WFMT == FMT_Q6_K
#define MQ_SPLIT16 1
#else
#define MQ_SPLIT16 0
#endif

struct Params
{
    uint8_t* x;
    uint8_t* w;
    float* y;
#if MM_EPI && MM_EPI_YSPLIT > 1
    float* y1;   // MM_EPI_YSPLIT: the outputs of the second and third column members
#endif
#if MM_EPI && MM_EPI_YSPLIT > 2
    float* y2;
#endif
#if MM_EPI && MM_EPI_YSPLIT && defined(MM_EPI_YSPLIT_H) && (MM_EPI_YSPLIT_H & 1)
    uint8_t* yh0;   // MM_EPI_YSPLIT_H (#1940): the f16 copies of the members of its bits (mm_epi.slang)
#endif
#if MM_EPI && MM_EPI_YSPLIT && defined(MM_EPI_YSPLIT_H) && (MM_EPI_YSPLIT_H & 2)
    uint8_t* yh1;
#endif
#if MM_EPI && MM_EPI_YSPLIT && defined(MM_EPI_YSPLIT_H) && (MM_EPI_YSPLIT_H & 4)
    uint8_t* yh2;
#endif
#if MM_EPI && MM_EPI_ARGS > 0
    float* e0;   // the epilogue's tensors (MM_EPI_ARGS of them)
#endif
#if MM_EPI && MM_EPI_ARGS > 1
    float* e1;
#endif
#if MM_EPI && MM_EPI_ARGS > 2
    float* e2;
#endif
#if MM_EPI && MM_EPI_ARGS > 3
    float* e3;
#endif
#if MM_EPI && MM_EPI_ARGS > 4
    float* e4;
#endif
#if MM_EPI && MM_EPI_ARGS > 5
    float* e5;
#endif
#if MQ_YS
    uint8_t* ys;   // Y_SPLIT: the block-split (or block-scaled) rows of y, Y_SPLIT_ROW_BYTES(N) per row
#endif
    uint T;
    MM_EPI_SCALARS
};
#include "mm_epi.slang"

#if SL_TARGET_CUDA
#include "cuda_mma.slang"
typealias MatA8 = CuA8i;
typealias MatB8 = CuB8i;
typealias AccI = CuAccI;
#else
typealias MatA8 = CoopMat<int8_t, MemoryScope.Subgroup, 16, 32, CoopMatMatrixUse.MatrixA>;
typealias MatB8 = CoopMat<int8_t, MemoryScope.Subgroup, 32, 16, CoopMatMatrixUse.MatrixB>;
typealias AccI = CoopMat<int, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;
#endif

groupshared uint4 sA[MQ_A_SIZE];
groupshared uint4 sB[MQ_B_SIZE];
#if MQ_SPLIT16
groupshared uint4 sBh[MQ_B_SIZE];
#endif
// Block scales, block-major per buffer: [MQ_BLOCKS][rows] pairs. Activations (d, d * sum q); weights (d, min) or Q6_K
// (d_lo, d_hi - d_lo).
#if !MQ_INTEGER
groupshared float2 sAS[MQ_BLOCKS * MQ_BM];
groupshared float2 sBS[MQ_BLOCKS * MQ_BN];
#endif

// 16 bytes from a 2-byte aligned address.
uint4 load16_a2(uint8_t* p)
{
    uint16_t* h = (uint16_t*)p;
    return uint4(uint(h[0]) | (uint(h[1]) << 16), uint(h[2]) | (uint(h[3]) << 16), uint(h[4]) | (uint(h[5]) << 16), uint(h[6]) | (uint(h[7]) << 16));
}


// The int8 codes (K order) of the MQ_UB 32-value blocks from block `b` (K offset 32b) of weight row `row`, and their
// scale pairs: block u is q[2u], q[2u + 1] with scales s[u].
void load_unit(uint8_t* w, uint row, uint b, out uint4 q[2 * MQ_UB], out float2 s[MQ_UB])
{
    uint8_t* r = rowStart(w, ROW_BYTES, row);
#if WFMT == FMT_Q8_0R
    // Repacked Q8_0 row: [K/32 f16 scales][K int8].
    s[0] = float2(h2f(*(uint16_t*)(r + b * 2)), 0);
#if SL_TARGET_CUDA
    q[0] = LOAD_U4_ALIGNED(r + (ROW_BYTES / 17 + b * 32), Q8R_ALIGN);
    q[1] = LOAD_U4_ALIGNED(r + (ROW_BYTES / 17 + b * 32 + 16), Q8R_ALIGN);
#else
    uint4* codes = (uint4*)(r + (ROW_BYTES / 17 + b * 32));
    q[0] = codes[0];
    q[1] = codes[1];
#endif
#elif WFMT == FMT_Q4_K || WFMT == FMT_Q5_K
#if WFMT == FMT_Q4_K
#define KQ_BYTES 144
#define KQ_QS 16
#else
#define KQ_BYTES 176
#define KQ_QS 48
#endif
    // Sub-block j of a super-block: the low (j even) or high nibbles of the 32 qs bytes of pair j / 2.
    uint8_t* blk = r + uint64_t(b >> 3) * KQ_BYTES;
    uint dm = *(uint*)blk;
    uint4* qs = (uint4*)(blk + (KQ_QS + 32 * ((b & 7) >> 1)));
    uint4 c0 = qs[0], c1 = qs[1];
#if WFMT == FMT_Q5_K
    uint4* qh = (uint4*)(blk + 16);
    uint4 h0 = qh[0], h1 = qh[1];
#endif
    [ForceUnroll]
    for (uint u = 0; u < MQ_UB; u++)
    {
        uint j = (b & 7) + u;
        uint shift = 4 * (j & 1);
        q[2 * u] = (c0 >> shift) & 0x0F0F0F0Fu;
        q[2 * u + 1] = (c1 >> shift) & 0x0F0F0F0Fu;
#if WFMT == FMT_Q5_K
        q[2 * u] |= ((h0 >> j) & 0x01010101u) << 4;
        q[2 * u + 1] |= ((h1 >> j) & 0x01010101u) << 4;
#endif
        float sc, mn;
        scale_min_k4(blk + 4, j, sc, mn);
        s[u] = float2(f16tof32(dm & 0xFFFF) * sc, f16tof32(dm >> 16) * mn);
    }
#undef KQ_BYTES
#undef KQ_QS
#elif WFMT == FMT_Q6_K
    // Super-block of 256 = { ql[128]; qh[64]; int8 scales[16]; f16 d } (210 bytes, 2-byte aligned): sub-block b & 7 is
    // quadrant qd of half n; its two 16-value halves have their own scales.
    uint8_t* blk = r + uint64_t(b >> 3) * 210;
    uint j = b & 7;
    uint n = j >> 2, qd = j & 3;
    uint8_t* ql = blk + (n * 64 + (qd & 1) * 32);
    uint8_t* qh = blk + (128 + n * 32);
    uint lshift = 4 * (qd >> 1), hshift = 2 * qd;
    uint4 c0 = ((load16_a2(ql) >> lshift) & 0x0F0F0F0Fu) | (((load16_a2(qh) >> hshift) & 0x03030303u) << 4);
    uint4 c1 = ((load16_a2(ql + 16) >> lshift) & 0x0F0F0F0Fu) | (((load16_a2(qh + 16) >> hshift) & 0x03030303u) << 4);
    // Codes 0..63 minus 32 per byte, without borrows between bytes: (c + 96) ^ 0x80.
    q[0] = (c0 + 0x60606060u) ^ 0x80808080u;
    q[1] = (c1 + 0x60606060u) ^ 0x80808080u;
    float d = h2f(*(uint16_t*)(blk + 208));
    uint sc = uint(*(uint16_t*)(blk + (192 + n * 8 + 2 * qd)));
    float lo = d * float(int(sc << 24) >> 24);
    float hi = d * float(int(sc << 16) >> 24);
    s[0] = float2(lo, hi - lo);
#elif WFMT == FMT_IQ4_NL
    // Blocks of 32 = { f16 d; u8 qs[16] } (18 bytes): values 0..15 are the low nibbles, 16..31 the high nibbles.
    uint8_t* blk = r + uint64_t(b) * 18;
    uint4 qs = load16_a2(blk + 2);
    iq4_codes(qs, q[0], q[1]);
    s[0] = float2(h2f(*(uint16_t*)blk), 0);
#elif WFMT == FMT_IQ4_XS
    // Super-block of 256 = { f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128] } (136 bytes); sub-block ib like IQ4_NL
    // with the 6-bit scale ls - 32.
    uint8_t* blk = r + uint64_t(b >> 3) * 136;
    uint ib = b & 7;
    uint head = *(uint*)blk;
    uint sh = head >> 16;
    uint ls = ((uint(blk[4 + (ib >> 1)]) >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
    // 136-byte blocks are 8-byte aligned.
    uint2* q8 = (uint2*)(blk + (8 + 16 * ib));
    uint4 qs = uint4(q8[0], q8[1]);
    iq4_codes(qs, q[0], q[1]);
    s[0] = float2(f16tof32(head & 0xFFFF) * float(int(ls) - 32), 0);
#elif WFMT == FMT_Q4Z_G32C
    // Q4Z_G32C (#2344): Q4Z_G32 in the compact 148-byte blocks of 8 groups (quant_group.slang), the same d, z and codes.
    uint8_t* blk = r + uint64_t(b >> 3) * 148;
    uint* qs = (uint*)(blk + q4zc_codes_offset(b & 7));
    uint4 c = uint4(qs[0], qs[1], qs[2], qs[3]);
    q[0] = c & 0x0F0F0F0Fu;
    q[1] = (c >> 4) & 0x0F0F0F0Fu;
    float d = f16tof32(uint(*(uint16_t*)(blk + 64 + 2 * (b & 7))));
    s[0] = float2(d, d * float(q4zc_zero(uint64_t(blk), b & 7)));
#elif WFMT == FMT_Q4Z_G32 || WFMT == FMT_Q4Z_G128
    // Q4Z (#1330): { f16 d; f16 z; u8 qs[16 or 64] } (20 / 68 bytes, 4-byte aligned) of 32 / 128 values, value = (q - z) * d; each run
    // of 32 values is 16 code bytes, values 0..15 the low nibbles, 16..31 the high ones. The zero point is the minimum term z * d.
#if WFMT == FMT_Q4Z_G32
    uint* blk = (uint*)(r + uint64_t(b) * 20);
    uint* qs = blk + 1;
#else
    uint* blk = (uint*)(r + uint64_t(b >> 2) * 68);
    uint* qs = blk + (1 + 4 * (b & 3));
#endif
    uint dz = blk[0];
    uint4 c = uint4(qs[0], qs[1], qs[2], qs[3]);
    q[0] = c & 0x0F0F0F0Fu;
    q[1] = (c >> 4) & 0x0F0F0F0Fu;
    float d = f16tof32(dz & 0xFFFF);
    s[0] = float2(d, d * f16tof32(dz >> 16));
#else
#error "gemm_mmq: unsupported weight format"
#endif
}

#if WFMT == FMT_Q8_0R
// The int8 codes of 32-value block `b` of repacked Q8_0 weight row `row` (MQ_INTEGER: no scale).
void load_codes(uint8_t* w, uint row, uint b, out uint4 q[2])
{
    uint8_t* r = rowStart(w, ROW_BYTES, row);
#if SL_TARGET_CUDA
    q[0] = LOAD_U4_ALIGNED(r + (ROW_BYTES / 17 + b * 32), Q8R_ALIGN);
    q[1] = LOAD_U4_ALIGNED(r + (ROW_BYTES / 17 + b * 32 + 16), Q8R_ALIGN);
#else
    uint4* codes = (uint4*)(r + (ROW_BYTES / 17 + b * 32));
    q[0] = codes[0];
    q[1] = codes[1];
#endif
}
#endif

// int32 -> f32 without the slow conversion instruction: the MMAs start from the bias 0x4B400000 (the bits of 1.5 * 2^23), so
// a block product |c| < 2^22 (at most 32 * 128 * 128 = 2^19) sits in the mantissa and one subtraction recovers it.
#define I2F_BIAS 0x4B400000
float i2f(int biased) { return asfloat(biased) - 12582912.0; }

// Adds one scaled int32 block product (and for Q6_K the upper-half product ch) to the f32 accumulators of one element.
void accumulate(inout float acc, int c, int ch, float2 x, float2 w)
{
#if MQ_SPLIT16
    acc += x.x * (i2f(c) * w.x + i2f(ch) * w.y);
#elif MQ_MIN
    acc += i2f(c) * (x.x * w.x) - x.y * w.y;
#else
    acc += i2f(c) * (x.x * w.x);
#endif
}

#if MQ_SPLIT16
#define LOAD_HI(o) MatB8.Load<CoopMatMatrixLayout.ColumnMajor>(sBh, o, MQ_RS)
#else
#define LOAD_HI(o) b[j]
#endif

// The tile loop and the stores. PAIR: the accumulator layout is the pair layout (element e is row r0 + 8 * (e >> 2),
// column c0 + (e & 1) + 8 * ((e >> 1) & 1)), so a lane needs the scales of 2 rows and 4 columns per fragment; otherwise
// every element's row and column come from `index` (row * 16 + column).
void mmq_tile<let PAIR : bool>(uint3 gid, uint tid, Params p, int index[8])
{
    uint sg = tid / 32;
#if defined(GEMM_GROUP) && SPLITK == 1
    gid.xy = grouped_tile(gid.xy, (N + MQ_BN - 1) / MQ_BN, (p.T + MQ_BM - 1) / MQ_BM, GEMM_GROUP);
#endif
    uint n0 = gid.x * MQ_BN;
    uint t0 = gid.y * MQ_BM;
    uint wm = (sg / MQ_WN) * (MQ_FM * 16);
    uint wn = (sg % MQ_WN) * (MQ_FN * 16);
    uint r0 = uint(index[0]) >> 4, c0 = uint(index[0]) & 15;
#if SPLITK > 1
    const uint KS = ((K / MQ_BK + SPLITK - 1) / SPLITK) * MQ_BK;
    uint kBeg = gid.z * KS, kEnd = min(uint(K), kBeg + KS);
    float* yb = p.y + uint64_t(gid.z) * p.T * N;
#else
    uint kBeg = 0, kEnd = K;
    float* yb = p.y;
#endif

#if MQ_INTEGER
    AccI iacc[MQ_FM][MQ_FN];
    [ForceUnroll] for (int i = 0; i < MQ_FM; i++) [ForceUnroll] for (int j = 0; j < MQ_FN; j++) iacc[i][j] = AccI(0);
#else
    float acc[MQ_FM][MQ_FN][8];
    [ForceUnroll] for (int i = 0; i < MQ_FM; i++) [ForceUnroll] for (int j = 0; j < MQ_FN; j++) [ForceUnroll] for (int e = 0; e < 8; e++) acc[i][j][e] = 0;
#endif

    uint4 xa[MQ_A_ITEMS];
    float2 xsc[MQ_AS_ITEMS];
    uint4 wq[MQ_B_ITEMS][2 * MQ_UB];
    float2 wsc[MQ_B_ITEMS][MQ_UB];

    // Rows past T or N are clamped for loading (their results are never stored). MQ_INTEGER loads and stages no block scales.
#if MQ_INTEGER
    #define FETCH_SCALES(k0)
    #define LOAD_UNIT(row, b, q, sc) load_codes(p.w, row, b, q)
    #define STAGE_SCALES()
    #define STAGE_WSCALES()
#else
    #define FETCH_SCALES(k0)                                                                            \
    [ForceUnroll] for (uint it = 0; it < MQ_AS_ITEMS; it++)                                             \
    {                                                                                                   \
        uint idx = tid + it * MQ_THREADS, r = idx % MQ_BM, bl = idx / MQ_BM;                             \
        uint t = min(t0 + r, p.T - 1);                                                                  \
        if (idx < MQ_BM * MQ_BLOCKS) xsc[it] = *(float2*)byteAt(p.x, uint64_t(t) * QROW + K + ((k0) / 32 + bl) * 8); \
    }
    #define LOAD_UNIT(row, b, q, sc) load_unit(p.w, row, b, q, sc)
    #define STAGE_SCALES()                                                                              \
    [ForceUnroll] for (uint it = 0; it < MQ_AS_ITEMS; it++)                                             \
    {                                                                                                   \
        uint idx = tid + it * MQ_THREADS;                                                               \
        if (idx < MQ_BM * MQ_BLOCKS) sAS[idx] = xsc[it];                                                \
    }
    #define STAGE_WSCALES() [ForceUnroll] for (uint u = 0; u < MQ_UB; u++) sBS[(bl + u) * MQ_BN + r] = wsc[it][u];
#endif
    #define FETCH(k0)                                                                                   \
    [ForceUnroll] for (uint it = 0; it < MQ_A_ITEMS; it++)                                              \
    {                                                                                                   \
        uint idx = tid + it * MQ_THREADS, r = idx / (MQ_BK / 16), q = idx % (MQ_BK / 16);                \
        uint t = min(t0 + r, p.T - 1);                                                                  \
        if (idx < MQ_BM * MQ_BK / 16) xa[it] = LOAD_U4_ALIGNED(byteAt(p.x, uint64_t(t) * QROW + (k0) + q * 16), ALIGN_OF(QROW)); \
    }                                                                                                   \
    FETCH_SCALES(k0)                                                                                    \
    [ForceUnroll] for (uint it = 0; it < MQ_B_ITEMS; it++)                                              \
    {                                                                                                   \
        uint idx = tid + it * MQ_THREADS, r = idx / (MQ_BLOCKS / MQ_UB), bl = idx % (MQ_BLOCKS / MQ_UB) * MQ_UB; \
        if (idx < MQ_BN * (MQ_BLOCKS / MQ_UB)) LOAD_UNIT(min(n0 + r, uint(N) - 1), (k0) / 32 + bl, wq[it], wsc[it]); \
    }
#if MQ_SPLIT16
    #define STAGE_HI(o) sBh[o] = uint4(0); sBh[(o) + 1] = wq[it][1];
#else
    #define STAGE_HI(o)
#endif
    #define STAGE()                                                                                       \
    [ForceUnroll] for (uint it = 0; it < MQ_A_ITEMS; it++)                                              \
    {                                                                                                   \
        uint idx = tid + it * MQ_THREADS, r = idx / (MQ_BK / 16), q = idx % (MQ_BK / 16);                \
        if (idx < MQ_BM * MQ_BK / 16) sA[r * MQ_RS + q] = xa[it];                   \
    }                                                                                                   \
    STAGE_SCALES()                                                                                      \
    [ForceUnroll] for (uint it = 0; it < MQ_B_ITEMS; it++)                                              \
    {                                                                                                   \
        uint idx = tid + it * MQ_THREADS, r = idx / (MQ_BLOCKS / MQ_UB), bl = idx % (MQ_BLOCKS / MQ_UB) * MQ_UB; \
        if (idx < MQ_BN * (MQ_BLOCKS / MQ_UB))                                                          \
        {                                                                                               \
            uint o = r * MQ_RS + bl * 2;                                            \
            [ForceUnroll] for (uint u = 0; u < 2 * MQ_UB; u++) sB[o + u] = wq[it][u];                   \
            STAGE_HI(o)                                                                                 \
            STAGE_WSCALES()                                                                             \
        }                                                                                               \
    }

    // The MMAs and the scaling of one staged K step (consumer warps).
#if MQ_INTEGER
    #define COMPUTE()                                                                                     \
    [MaxIters(MQ_BLOCKS)] [loop]                                                                        \
    for (uint bl = 0; bl < MQ_BLOCKS; bl++)                                                             \
    {                                                                                                   \
        MatB8 b[MQ_FN];                                                                                 \
        [ForceUnroll]                                                                                   \
        for (int j = 0; j < MQ_FN; j++)                                                                 \
            b[j] = MatB8.Load<CoopMatMatrixLayout.ColumnMajor>(sB, bl * 2 + (wn + j * 16) * MQ_RS, MQ_RS); \
        [ForceUnroll]                                                                                   \
        for (int i = 0; i < MQ_FM; i++)                                                                 \
        {                                                                                               \
            MatA8 a = MatA8.Load<CoopMatMatrixLayout.RowMajor>(sA, bl * 2 + (wm + i * 16) * MQ_RS, MQ_RS); \
            [ForceUnroll]                                                                               \
            for (int j = 0; j < MQ_FN; j++)                                                             \
                iacc[i][j] = coopMatMulAdd<int, false>(a, b[j], iacc[i][j]);                            \
        }                                                                                               \
    }
#else
    #define COMPUTE()                                                                                     \
    [MaxIters(MQ_BLOCKS)] [loop]                                                                        \
    for (uint bl = 0; bl < MQ_BLOCKS; bl++)                                                             \
    {                                                                                                   \
        uint sa = bl * 2, sb = bl * 2, as = bl * MQ_BM, bs = bl * MQ_BN;                                \
        MatB8 b[MQ_FN];                                                                                 \
        MatB8 bh[MQ_FN];                                                                                \
        float2 ws[MQ_FN][4];                                                                            \
        [ForceUnroll]                                                                                   \
        for (int j = 0; j < MQ_FN; j++)                                                                 \
        {                                                                                               \
            b[j] = MatB8.Load<CoopMatMatrixLayout.ColumnMajor>(sB, sb + (wn + j * 16) * MQ_RS, MQ_RS);  \
            bh[j] = LOAD_HI(sb + (wn + j * 16) * MQ_RS);                                                \
            if (PAIR)                                                                                   \
            {                                                                                           \
                uint base = bs + wn + j * 16 + c0;                                                      \
                ws[j][0] = sBS[base]; ws[j][1] = sBS[base + 1]; ws[j][2] = sBS[base + 8]; ws[j][3] = sBS[base + 9]; \
            }                                                                                           \
        }                                                                                               \
        [ForceUnroll]                                                                                   \
        for (int i = 0; i < MQ_FM; i++)                                                                 \
        {                                                                                               \
            MatA8 a = MatA8.Load<CoopMatMatrixLayout.RowMajor>(sA, sa + (wm + i * 16) * MQ_RS, MQ_RS);  \
            float2 xs[2];                                                                               \
            if (PAIR)                                                                                   \
            {                                                                                           \
                xs[0] = sAS[as + wm + i * 16 + r0];                                               \
                xs[1] = sAS[as + wm + i * 16 + r0 + 8];                                           \
            }                                                                                           \
            [ForceUnroll]                                                                               \
            for (int j = 0; j < MQ_FN; j++)                                                             \
            {                                                                                           \
                AccI c = coopMatMulAdd<int, false>(a, b[j], AccI(I2F_BIAS));                            \
                AccI ch = MQ_SPLIT16 ? coopMatMulAdd<int, false>(a, bh[j], AccI(I2F_BIAS)) : c;         \
                [ForceUnroll]                                                                           \
                for (uint e = 0; e < 8; e++)                                                            \
                {                                                                                       \
                    if (PAIR)                                                                           \
                    {                                                                                   \
                        accumulate(acc[i][j][e], c[e], ch[e], xs[e >> 2], ws[j][e & 3]);                \
                    }                                                                                   \
                    else                                                                                \
                    {                                                                                   \
                        accumulate(acc[i][j][e], c[e], ch[e], sAS[as + wm + i * 16 + (uint(index[e]) >> 4)], \
                                   sBS[bs + wn + j * 16 + (uint(index[e]) & 15)]);                      \
                    }                                                                                   \
                }                                                                                       \
            }                                                                                           \
        }                                                                                               \
    }
#endif

    // The next K step is prefetched into registers during the MMAs and staged once every subgroup is done with the current one.
    // A split-K slice may be empty (K steps not divisible by SPLITK): never prefetch at or past K.
    uint steps = (kEnd - kBeg) / MQ_BK;
    if (steps > 0)
    {
        FETCH(kBeg)
        STAGE()
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 0; s < steps; s++)
    {
        bool more = s + 1 < steps;
        if (more)
        {
            FETCH(kBeg + (s + 1) * MQ_BK)
        }
        COMPUTE()
        GroupMemoryBarrierWithGroupSync();
        if (more)
        {
            STAGE()
            GroupMemoryBarrierWithGroupSync();
        }
    }
    #undef FETCH
    #undef FETCH_SCALES
    #undef LOAD_UNIT
    #undef STAGE_SCALES
    #undef STAGE_WSCALES
    #undef STAGE
    #undef STAGE_HI
    #undef COMPUTE


#if MM_EPI && MM_EPI_YSPLIT
    // The tile's column member (uniform over the workgroup): its output, first column and row width (#1746).
    uint member = mm_member(n0);
    uint cstart = mm_member_start(member);
    uint64_t ystride = mm_member_width(member);
    float* ym = member == 0 ? p.y : p.y1;
#if MM_EPI_YSPLIT > 2
    if (member == 2)
    {
        ym = p.y2;
    }
#endif
#define MQ_STORE(v, t, n) mm_epis(member, v, p, t, (n) - cstart)
#define MQ_Y(t, n) (ym + (uint64_t(t) * ystride + ((n) - cstart)))
// The member's f32 output and / or its f16 copy (MM_EPI_YSPLIT_H, #1940).
#define MQ_PUT(t, n, x) mm_member_put(p, member, uint64_t(t) * ystride + ((n) - cstart), x)
#define MQ_PUT2(t, n, a, b) mm_member_put2(p, member, uint64_t(t) * ystride + ((n) - cstart), a, b)
#else
#define MQ_STORE(v, t, n) MM_STORE(v, t, n)
#define MQ_Y(t, n) (yb + (uint64_t(t) * Y_STRIDE + (n)))
#define MQ_PUT(t, n, x) (*MQ_Y(t, n) = (x))
#define MQ_PUT2(t, n, a, b) (*(float2*)MQ_Y(t, n) = float2(a, b))
#endif

#if Y_SPLIT
    if (PAIR)
    {
        // As matmul.slang's Y_SPLIT store: lane 4 g + c holds, of fragment (i, j), rows g and g + 8 (h) at columns 2 c, 2 c + 1 of each
        // 8-column half; fragments j, j + 1 (j even, wn a multiple of 32) are one 32-column block, whose row the 4 lanes of a quad
        // hold: its largest magnitude by two exchanges, the hi (and lo) words of adjacent pairs (split_h2), lane pairs swapping words
        // so each lane stores 4 adjacent columns as 8 bytes, the f32 pairs too with Y_SPLIT 1, and lane c = 0 the inverse block scale.
        uint lane = tid % 32;
        bool odd = (lane & 1) != 0;
        [ForceUnroll]
        for (int i = 0; i < MQ_FM; i++)
        {
            [ForceUnroll]
            for (uint h = 0; h < 2; h++)
            {
                uint t = t0 + wm + i * 16 + r0 + 8 * h;
                [ForceUnroll]
                for (int j = 0; j < MQ_FN; j += 2)
                {
                    uint nb = n0 + wn + j * 16;
                    bool live = t < p.T && nb < N;
                    float v[8];
                    [ForceUnroll]
                    for (uint q = 0; q < 8; q++)
                    {
                        uint n = nb + 16 * (q >> 2) + 8 * ((q >> 1) & 1) + c0 + (q & 1);
#if MQ_INTEGER
                        float raw = float(iacc[i][j + (q >> 2)][4 * h + (q & 3)]);
#else
                        float raw = acc[i][j + (q >> 2)][4 * h + (q & 3)];
#endif
                        v[q] = live ? MQ_STORE(raw, t, n) : 0.0;
                    }
                    float m = 0;
                    [ForceUnroll] for (uint q = 0; q < 8; q++) m = max(m, abs(v[q]));
                    m = max(m, WaveReadLaneAt(m, lane ^ 1));
                    m = max(m, WaveReadLaneAt(m, lane ^ 2));
                    float sc = split_scale(m);
                    uint hw[4], lw[4];
                    [ForceUnroll] for (uint q = 0; q < 8; q += 2) hw[q / 2] = split_h2(v[q] * sc, v[q + 1] * sc, lw[q / 2]);
                    uint gh[2], gl[2];
                    [ForceUnroll]
                    for (uint f = 0; f < 2; f++)
                    {
                        gh[f] = WaveReadLaneAt(odd ? hw[2 * f] : hw[2 * f + 1], lane ^ 1);
                        gl[f] = WaveReadLaneAt(odd ? lw[2 * f] : lw[2 * f + 1], lane ^ 1);
                    }
                    if (!live) continue;
                    uint64_t row = uint64_t(p.ys) + uint64_t(t) * Y_SPLIT_ROW_BYTES(N);
                    [ForceUnroll]
                    for (uint f = 0; f < 2; f++)
                    {
                        uint n = nb + 16 * f + c0 + (odd ? 6 : 0);
                        *(uint2*)(row + uint64_t(n) * 2) = odd ? uint2(gh[f], hw[2 * f + 1]) : uint2(hw[2 * f], gh[f]);
#if Y_SPLIT_HALVES == 2
                        *(uint2*)(row + (uint64_t(N) + n) * 2) = odd ? uint2(gl[f], lw[2 * f + 1]) : uint2(lw[2 * f], gl[f]);
#endif
                    }
#if Y_SPLIT == 1
                    [ForceUnroll]
                    for (uint q = 0; q < 8; q += 2)
                    {
                        uint n = nb + 16 * (q >> 2) + 8 * ((q >> 1) & 1) + c0;
                        *(float2*)MQ_Y(t, n) = float2(v[q], v[q + 1]);
                    }
#endif
                    if (lane % 4 == 0) *(float*)(row + 2 * Y_SPLIT_HALVES * uint64_t(N) + (nb / 32) * 4) = 1.0 / sc;
                }
            }
        }
        return;
    }
#endif

    [ForceUnroll]
    for (int i = 0; i < MQ_FM; i++)
    {
        [ForceUnroll]
        for (int j = 0; j < MQ_FN; j++)
        {
#if MQ_INTEGER
            float v[8];
            [ForceUnroll] for (uint e = 0; e < 8; e++) v[e] = float(iacc[i][j][e]);
#else
            float v[8] = acc[i][j];
#endif
#if MQ_Y_PAIRS
            if (PAIR)
            {
                // Elements 2u, 2u + 1 are columns c, c + 1 of one row (c even): one 8-byte store.
                [ForceUnroll]
                for (uint u = 0; u < 4; u++)
                {
                    uint t = t0 + wm + i * 16 + (uint(index[2 * u]) >> 4);
                    uint n = n0 + wn + j * 16 + (uint(index[2 * u]) & 15);
                    if (t < p.T && n + 1 < N)
                    {
                        MQ_PUT2(t, n, MQ_STORE(v[2 * u], t, n), MQ_STORE(v[2 * u + 1], t, n + 1));
                    }
                    else if (t < p.T && n < N)
                    {
                        MQ_PUT(t, n, MQ_STORE(v[2 * u], t, n));
                    }
                }
                continue;
            }
#endif
            [ForceUnroll]
            for (uint e = 0; e < 8; e++)
            {
                uint t = t0 + wm + i * 16 + (uint(index[e]) >> 4);
                uint n = n0 + wn + j * 16 + (uint(index[e]) & 15);
                if (t < p.T && n < N) MQ_PUT(t, n, MQ_STORE(v[e], t, n));
            }
        }
    }
#undef MQ_STORE
#undef MQ_Y
#undef MQ_PUT
#undef MQ_PUT2
}

[shader("compute")]
[numthreads(MQ_THREADS, 1, 1)]
void gemm_mmq(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
    uint tid = ltid.x;
    // Element layout of the int32 accumulator: load the matrix whose element (r, c) is r * 16 + c.
    for (uint i = tid; i < 64; i += MQ_THREADS) sB[i] = uint4(4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3);
    GroupMemoryBarrierWithGroupSync();
    AccI probe = AccI.Load<CoopMatMatrixLayout.RowMajor>(sB, 0, 4);
    int index[8];
    [ForceUnroll] for (uint e = 0; e < 8; e++) index[e] = probe[e];
    // The tile loop overwrites the probe in its first stage.
    GroupMemoryBarrierWithGroupSync();
    uint r0 = uint(index[0]) >> 4, c0 = uint(index[0]) & 15;
    bool pairLane = (c0 & 1) == 0 && r0 < 8 && c0 < 8;
    [ForceUnroll]
    for (uint e = 0; e < 8; e++)
        pairLane = pairLane && uint(index[e]) == (r0 + 8 * (e >> 2)) * 16 + c0 + (e & 1) + 8 * ((e >> 1) & 1);
    // Uniform over the workgroup: every subgroup sees the same layout.
    // Y_SPLIT: lowered only for the mma layout (DeviceFeatures.MatrixMmaLayout), which is the pair layout.
    if (Y_SPLIT || (!MQ_GENERIC_LAYOUT && (!MQ_INTEGER || MQ_Y_PAIRS) && WaveActiveAllTrue(pairLane)))
        mmq_tile<true>(gid, tid, p, index);
    else
        mmq_tile<false>(gid, tid, p, index);
}
