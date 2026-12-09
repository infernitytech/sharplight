// y[t, n] = sum_k x[t, k] * W[n, k]      (x: f32 rows with stride X_STRIDE, W: WFMT rows of K values)
// Specialization macros: WFMT, K, N, X_STRIDE, Y_STRIDE, ROW_BYTES, SG
#include "common.slang"
#include "splitk.slang"

// DUAL: two weight matrices of identical shape/format share x; the outputs are combined per element by
// `float epi2(float a, float b)` (defined by the including generated source, e.g. silu(a) * b): the matvecs and gemm_cm2 (X_F16, no K
// split). gemm_cm2's B tile alternates 16-row fragments of w and w2 (fragment 2i: rows of w, 2i + 1: the
// same rows of w2), so a workgroup covers GBN / 2 outputs and each subgroup holds both products of its outputs. With MOE (and
// X_SORTED), w and w2 are the expert matrices of a gate / up pair and the store applies MOE_EPI(m0, m1, e, n) instead, which may read
// per-expert rows of the tables declared by MOE_EPI_FIELDS (e.g. the experts' biases).
#ifndef DUAL
#define DUAL 0
#endif
// MOE (gemm_cm2 only): expert-grouped GEMM of a MatMulId. W holds E experts of N rows (EXPERT_BYTES apart); y gets one row per
// (token, slot) item. Each workgroup row of the grid is one expert tile of the routing scratch built by moe_route (moe.slang):
// [0] = tile count, [1 + 3i ..] = tile i {expert, row offset, rows}, [1 + 3 MAXTILES + o] = item at sorted position o. Item i
// reads activation row PER_SLOT ? i : i / S.
#ifndef MOE
#define MOE 0
#endif
// MOE_BIAS (with MOE, single matrix; gemm_cm2 and gemm_sk): y gets product + moe_bias[expert, n], the routed experts' bias rows.
#ifndef MOE_BIAS
#define MOE_BIAS 0
#endif
#if MOE_BIAS
#define MOE_BIAS_OF(e, n) p.moe_bias[uint64_t(e) * N + (n)]
#else
#define MOE_BIAS_OF(e, n) 0.0
#endif
// MOE_EPI1(m, e, n, t, s) (with MOE, single matrix; defined by the including generated source): an elementwise group applied to
// the product m of expert e, output column n, token t and slot s in the store (it may read per-expert rows and per-slot scalars of
// the tables declared by MOE_EPI_FIELDS), e.g. the down projection's bias and router weight before the slot sum.
#ifdef MOE_EPI1
#define MOE_STORE1(v, e, n, item) MOE_EPI1(v, e, n, (item) / S, (item) % S)
#elif MOE_BIAS
#define MOE_STORE1(v, e, n, item) ((v) + MOE_BIAS_OF(e, n))
#else
#define MOE_STORE1(v, e, n, item) (v)
#endif
// MOE_TILE_MAJOR (with MOE): the grid's x runs over the expert tiles and y over the column tiles (default: the other way round).
#ifndef MOE_TILE_MAJOR
#define MOE_TILE_MAJOR 0
#endif
// SPLIT_W16 (with GEMM_SPLIT): the weights are the plain f16 / bf16 matrix, only the activations are split (see gemm_cm2).
#ifndef SPLIT_W16
#define SPLIT_W16 0
#endif
// W_F32 (gemm_cm2 with GEMM_SPLIT, three products, no GEMM_FRAG8; #1823): p.w is the f32 weight matrix itself (dense rows of K
// values), split into hi / lo parts while staged (split_h2 on each row times p.ws, as the host split rounds) instead of the host's
// split copy (per row K hi halves, then K lo halves). Same bytes per value read; the device holds the f32 weights once instead of
// beside an equally large split copy (the matvec rows read the f32 weights anyway).
#ifndef W_F32
#define W_F32 0
#endif
// MM_EPI (gemm_cm2 with SPLITK 1 (split-f16 or, #1707, f16 activations; with X_RS the row scales are undone before it), its
// slice-sum and fused split-K forms, splitk_reduce): the including generated source defines
// `float mm_epi(float m0, float a0, float a1, float a2)`, an elementwise group applied to each result m0 in the store, which
// reads up to three extra tensors (Params e0 .. e2, access kinds MM_EPI_K0 .. MM_EPI_K2, see mm_epi_arg); y is the group's
// output, dense with Y_STRIDE = N.
#ifndef MM_EPI
#define MM_EPI 0
#endif
// MM_EPI_F16 (gemm_cm2's unsplit MM_EPI store, #1708): the store also writes the group's output rounded to f16 (f32tof16) into yh16,
// dense rows of N halves (N even): the f16 copy the next f16 tensor-core GEMM reads (an encoder's down projection after the up
// projection's bias + GELU) instead of its to_f16_ranged launch. With MM_EPI_F16_RANGE the copy is row-ranged and written unscaled:
// values from 2^15 on raise the row's flag in yh16_flags (atomic max of their magnitude's bits), and f16_range_fixup (FIXUP_FROM_HALF)
// completes those rows. MM_EPI_F16 2 (every reader takes the copy): y keeps only the values whose f16 reaches 2^15 (the fixup reads those).
#ifndef MM_EPI_F16
#define MM_EPI_F16 0
#endif
#ifndef MM_EPI_SCALARS
#define MM_EPI_SCALARS
#endif
#ifndef MM_EPI_YSPLIT
#define MM_EPI_YSPLIT 0
#endif
// MM_EPI_DIRECT (gemm_cm2's unsplit MM_EPI store, #1745): the store applies X_RS and the epilogue on the lane's own accumulator
// elements and writes them from the registers instead of staging each 16x16 accumulator through the subgroup's shared slice. Needs
// the mma accumulator layout: CUDA C++, or SPIR-V on DeviceFeatures.MatrixMmaLayout devices (verified once by ACC_PROBE).
#ifndef MM_EPI_DIRECT
#define MM_EPI_DIRECT 0
#endif
// SPLITK_Y0 (gemm / gemm_wide with GEMM_SPLITK > 1 and splitk_reduce, #2700): K slice 0 stores its raw sums into the output itself
// (the GEMM's yout, rows of Y_STRIDE) and slices 1 .. SPLITK - 1 into the partials [SPLITK - 1][T][N] (the GEMM's y, the reduction's
// x); the reduction starts from y's raw sum, adds the partials in slice order (bit-identical to the sum from zero) and stores y in
// place (each element read and written by one thread). Saves a slice of partials; only the plain store form (no epilogue, block-split,
// f16 copy or multi-output store).
#ifndef SPLITK_Y0
#define SPLITK_Y0 0
#endif
// Y_SPLIT (gemm_cm2 with GEMM_SPLIT and SPLITK 1, splitk_reduce; #429): the store also writes the stored values (after MM_EPI) as
// block-split rows (common.slang, SPLIT_BLOCK_ROW_BYTES) into ys, the x of a split-f16 GEMM reading them with X_BLOCKS; 1 = f32 rows
// too, 2 = the block-split rows only. Needs N % 32 == 0 (gemm_cm2: FRAG_N even, so a subgroup's fragment pair is one block) and,
// for gemm_cm2, the mma accumulator layout: CUDA C++, or SPIR-V on DeviceFeatures.MatrixMmaLayout devices (ACC_PROBE, #834).
#ifndef Y_SPLIT
#define Y_SPLIT 0
#endif
// Y_HALF (gemm_cm2's staged GEMM_SPLIT store with SPLITK 1, gemm_sg's GEMM_TM 2 MM_EPI store (#1797), splitk_reduce; #1705): the store also writes the stored values (after
// MM_EPI) of columns Y_HALF_C0 .. N - 1 rounded to f16 (f32tof16, as attention's own conversion of f32 K / V tiles) into yh, dense
// rows of N - Y_HALF_C0 halves: the K / V rows that encoder attention then reads as an f16 cache (the slices of a fused Q / K / V
// projection). 1 = every f32 column too, 2 = the f32 columns below Y_HALF_F32 only (every reader of the others takes the copy).
// Y_HALF_F32 (default Y_HALF_C0; #1720): when the copy also holds the query columns (from Y_HALF_C0), Y_HALF 2 keeps the f32 columns
// below Y_HALF_F32: the first K / V column at steps whose attention reads f32 queries, Y_HALF_C0 where it reads them from the copy.
#ifndef Y_HALF
#define Y_HALF 0
#endif
#ifndef Y_HALF_C0
#define Y_HALF_C0 0
#endif
#ifndef Y_HALF_F32
#define Y_HALF_F32 Y_HALF_C0
#endif
// Y_SPLIT_PARTS (with Y_SPLIT; #835): 1 writes block-scaled rows (hi halves only, SCALED_BLOCK_ROW_BYTES) for a single-product
// (fast precision, SPLIT_PARTS 1) reader, 3 (default) block-split rows.
#ifndef Y_SPLIT_PARTS
#define Y_SPLIT_PARTS 3
#endif
#if Y_SPLIT_PARTS == 1
#define Y_SPLIT_HALVES 1
#else
#define Y_SPLIT_HALVES 2
#endif
#define Y_SPLIT_ROW_BYTES(n) (2 * Y_SPLIT_HALVES * uint64_t(n) + SPLIT_BLOCK_SCALE_BYTES(n))
// X_BLOCKS (gemm_cm2 with GEMM_SPLIT, f32 weights; CUDA C++, or SPIR-V on DeviceFeatures.MatrixMmaLayout devices, #834): x is block-split (common.slang) instead of row-split; the products
// of each 32-value block sum from zero (the three-product form's slice sums already do) and are multiplied by their rows' inverse
// block scales as they are added to the accumulators. With SPLIT_PARTS 1 (#835) x is block-scaled (hi halves only), read on one
// reference scale per row instead (XB_ROW_REF, #1719).
#ifndef X_BLOCKS
#define X_BLOCKS 0
#endif
// X_SORTED (with MOE and X_F16): x holds the routed rows in expert-sorted order (moe_gather_x16 in moe.slang, X_STRIDE = K), so
// the rows of a tile are the dense rows rowOffset .. rowOffset + rows - 1. With X_RS, x is row-ranged (common.slang,
// f16_range_scale; scale word of sorted row o at byte offset X_RS + 4 o) and the store multiplies each row by its inverse scale.
#ifndef X_SORTED
#define X_SORTED 0
#endif
#if MOE && X_SORTED && defined(X_RS)
#define MOE_RANGED 1
#else
#define MOE_RANGED 0
#endif
// DUAL_Y16 (dual gemm_cm2): also stores y rounded to f16 into y16, the f16 copy the next GEMM reads (the to_f16 conversion,
// round to nearest even, so the copy is identical to a separate conversion). With DUAL_Y16_RANGE the copy is row-ranged
// (common.slang, f16_range_scale): values from 2^15 on raise the row's flag in y16_flags to the bits of their magnitude (atomic
// max, per subgroup tile), and the f16_range_fixup launch after this one converts those rows again with their range scale and
// writes every scale word. DUAL_Y16 2 (dual gemm_sg on tensor operations, #2318; every reader takes the copy): y keeps only the values
// whose f16 reaches 2^15.
#ifndef DUAL_Y16
#define DUAL_Y16 0
#endif
// MOE_Y16 (dual gemm_cm2 with MOE): the store writes the epilogue's values as the expert-sorted f16 rows the next expert GEMM reads
// (y16 + 2 N o for sorted position o, the layout of moe_gather_x16) instead of f32 rows per item into y. MOE_Y16_RS (byte offset of
// the rows' scale words in y16): row-ranged rows, see the store. The CUDA form is gemm_moe_native.cu's NM_Y16.
#ifndef MOE_Y16
#define MOE_Y16 0
#endif
#ifndef DUAL_Y16_RANGE
#define DUAL_Y16_RANGE 0
#endif

struct Params
{
#if HAS_GRID
    uint* grid;
#endif
    float* x;
    uint8_t* w;
#if DUAL
    uint8_t* w2;
#endif
#if MOE
    uint* scratch;
#endif
    float* y;
#if MM_EPI && MM_EPI_YSPLIT > 1
    float* y1;   // splitk_reduce of gemm_mmq with MM_EPI_YSPLIT (#1746): the second and third column members' outputs (mm_epi.slang)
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
#if MOE && MOE_BIAS
    float* moe_bias;   // [E, N]: the bias row of each tile's expert is added in the store
#endif
#if MOE && defined(MOE_EPI_FIELDS)
    MOE_EPI_FIELDS   // tables the expert epilogue reads (e.g. the experts' biases, the router weights)
#endif
#if DUAL_Y16 || MOE_Y16
    uint8_t* y16;   // the f16 copy of y (dense rows of N halves); MOE_Y16: the expert-sorted f16 rows
#endif
#if DUAL_Y16_RANGE
    uint* y16_flags;   // per row: 0, or the bits of the largest magnitude from 2^15 on (f16_range_fixup clears them)
#endif
#if GEMM_SPLIT && !SPLIT_W16
    float* ws;   // per weight row: the power-of-two scale applied before splitting (split_scale)
#endif
#if BIAS
    float* bias;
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
    float* e3;   // splitk_reduce of gemm_mmq's store epilogue (#1746): up to six tensors
#endif
#if MM_EPI && MM_EPI_ARGS > 4
    float* e4;
#endif
#if MM_EPI && MM_EPI_ARGS > 5
    float* e5;
#endif
#if Y_SPLIT
    uint8_t* ys;   // Y_SPLIT: the block-split (or, Y_SPLIT_PARTS 1, block-scaled) rows of y (Y_SPLIT_ROW_BYTES(N) per row)
#endif
#if Y_HALF
    uint8_t* yh;   // Y_HALF: the f16 rows of y's columns Y_HALF_C0 .. N - 1
#ifdef Y_HALF_RT
    uint* yrt;     // Y_HALF_RT: the runtime scalars; row t of the launch is row yrt[Y_HALF_RT] + t of yh (an f16 KV cache)
#endif
#endif
#if MM_EPI_F16
    uint8_t* yh16;   // MM_EPI_F16: the f16 copy of the group's output (dense rows of N halves)
#if MM_EPI_F16_RANGE
    uint* yh16_flags;   // per row: 0, or the bits of the largest magnitude from 2^15 on (f16_range_fixup clears them)
#endif
#endif
#if SPLITK_FUSED || MULTI > 1 || (SPLITK_Y0 && GEMM_SPLITK > 1)
    float* yout;      // gemm_cm2 with SPLITK_FUSED (splitk.slang): the reduced output (y holds the partial slices); gemm / gemm_wide
                      // with SPLITK_Y0: the output, which takes K slice 0's raw sums
#endif
#if SPLITK_FUSED
    uint* arrivals;   // per output tile: the split workgroups arrived so far (zero between launches)
#endif
#if MULTI > 1
    uint8_t* mw1;     // MULTI (splitk.slang): the second and third weight matrices, their outputs and (MULTI_BIAS) the bias rows
#if MULTI > 2
    uint8_t* mw2;
#endif
    float* yout1;
#if MULTI > 2
    float* yout2;
#endif
#if MULTI_BIAS
    float* mb0;
    float* mb1;
#if MULTI > 2
    float* mb2;
#endif
#endif
#endif
    uint T;
    MM_EPI_SCALARS   // splitk_reduce of gemm_mmq's store epilogue (#1746): the group's one-element constants (mm_epi.slang)
};

// Y_HALF_RT (gemm_sg's GEMM_TM 2 MM_EPI store and splitk_reduce, #2426): yh is a single sequence's contiguous f16 KV cache
// ([ctx, N] halves) and the launch's rows go to its rows from runtime scalar Y_HALF_RT (the positions before the step) on, as
// cache_write writes them: the value projection stores the cache rows itself.
#if Y_HALF
#ifdef Y_HALF_RT
#define Y_HALF_PTR(p) ((p).yh + uint64_t((p).yrt[Y_HALF_RT]) * uint64_t(N - Y_HALF_C0) * 2)
#else
#define Y_HALF_PTR(p) ((p).yh)
#endif
#endif
#if Y_HALF
// The store of value v at row t, column n of y (rows of Y_STRIDE) with Y_HALF: the f16 copy of columns from Y_HALF_C0 and, with
// Y_HALF 1 or below Y_HALF_F32, the f32 value.
void y_half_store(float* y, uint8_t* yh, uint64_t t, uint n, float v)
{
    if (n >= Y_HALF_C0)
    {
        *(uint16_t*)(yh + (t * uint64_t(N - Y_HALF_C0) + (n - Y_HALF_C0)) * 2) = uint16_t(f32tof16(v));
    }
    if (Y_HALF == 1 || n < Y_HALF_F32)
    {
        y[t * Y_STRIDE + n] = v;
    }
}
#endif

#include "mm_epi.slang"

// MV_FMA_CHAIN (every matvec of a single matrix but the plain compiles' 2-8-column variants; #284): the products of one 8-weight group in a fixed order of fused multiply-adds, so
// that every compiled variant (any MV_COLS) rounds a row's sum the same way. Otherwise the plain sum, which the driver
// contracts per variant (on the NVIDIA driver mostly, but not always, into this same chain). The dual matvecs keep the
// plain sum, which the driver contracts alike in all of their variants.
float dot8_plain(float w[8], float4 a, float4 b)
{
    return w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w + w[4] * b.x + w[5] * b.y + w[6] * b.z + w[7] * b.w;
}

float dot8_chain(float w[8], float4 a, float4 b)
{
    float s = w[0] * a.x;
    s = fma(w[1], a.y, s);
    s = fma(w[2], a.z, s);
    s = fma(w[3], a.w, s);
    s = fma(w[4], b.x, s);
    s = fma(w[5], b.y, s);
    s = fma(w[6], b.z, s);
    return fma(w[7], b.w, s);
}

// MV_DUAL_FMA (SPIR-V with MV_XSUM): the dual matvecs' plain sum written as NVIDIA's Blackwell Vulkan compiler contracts it (the first two products
// in one fma). With mv_wave_sums in the kernel it would contract the plain sum into dot8_chain instead (#510, benchmarks §283).
float dot8_dual(float w[8], float4 a, float4 b)
{
    float s = fma(w[0], a.x, w[1] * a.y);
    s = fma(w[2], a.z, s);
    s = fma(w[3], a.w, s);
    s = fma(w[4], b.x, s);
    s = fma(w[5], b.y, s);
    s = fma(w[6], b.z, s);
    return fma(w[7], b.w, s);
}

float dot8(float w[8], float4 a, float4 b)
{
#if DUAL && defined(MV_DUAL_FMA)
    return dot8_dual(w, a, b);
#elif DUAL || !defined(MV_FMA_CHAIN)
    return dot8_plain(w, a, b);
#else
    return dot8_chain(w, a, b);
#endif
}

// ---------------------------------------------------------------------------------------------
// Matrix-vector path (small T, memory bound). One subgroup per output row; each lane walks groups
// of 8 weights. Up to MV_COLS tokens share every weight load.
#ifndef MV_COLS
#define MV_COLS 8
#endif
#ifndef MV_ROWS_PER_WG
#define MV_ROWS_PER_WG 4
#endif
#ifndef MV_UNROLL
#define MV_UNROLL 1
#endif

[shader("compute")]
[numthreads(SG * MV_ROWS_PER_WG, 1, 1)]
void matvec(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
    GRID_BIND(p);
    uint lane = ltid.x % SG;
    uint row = gid.x * MV_ROWS_PER_WG + ltid.x / SG;
    if (row >= N) return;

    float acc[MV_COLS];
    [ForceUnroll] for (int c = 0; c < MV_COLS; c++) acc[c] = 0;

#if DUAL
    float acc2[MV_COLS];
    [ForceUnroll] for (int c = 0; c < MV_COLS; c++) acc2[c] = 0;
#endif
#if WFMT == FMT_Q8_0R && MV_Q8R_WIDE && !DUAL
    // Repacked Q8_0: lane l reads 16 consecutive int8 (one 16-byte load, fully coalesced across the
    // subgroup) per iteration; two lanes share a block scale.
    uint8_t* wr = rowStart(p.w, ROW_BYTES, row);
    uint8_t* qbase = wr + ROW_BYTES / 17;
    [unroll(4)]
    for (uint h = lane; h < K / 16; h += SG)
    {
        float d = h2f(*(uint16_t*)(wr + (h >> 1) * 2));
        uint4 q = MV_U4A(qbase + uint64_t(h) * 16, Q8R_ALIGN);
        [ForceUnroll]
        for (int c = 0; c < MV_COLS; c++)
        {
            if (c < p.T)
            {
                float4* xp = (float4*)(p.x + uint64_t(c) * X_STRIDE + h * 16);
                float4 x0 = MV_F4(xp), x1 = MV_F4(xp + 1), x2 = MV_F4(xp + 2), x3 = MV_F4(xp + 3);
                float s = x0.x * float(int(q.x << 24) >> 24) + x0.y * float(int(q.x << 16) >> 24) + x0.z * float(int(q.x << 8) >> 24) + x0.w * float(int(q.x) >> 24)
                        + x1.x * float(int(q.y << 24) >> 24) + x1.y * float(int(q.y << 16) >> 24) + x1.z * float(int(q.y << 8) >> 24) + x1.w * float(int(q.y) >> 24)
                        + x2.x * float(int(q.z << 24) >> 24) + x2.y * float(int(q.z << 16) >> 24) + x2.z * float(int(q.z << 8) >> 24) + x2.w * float(int(q.z) >> 24)
                        + x3.x * float(int(q.w << 24) >> 24) + x3.y * float(int(q.w << 16) >> 24) + x3.z * float(int(q.w << 8) >> 24) + x3.w * float(int(q.w) >> 24);
                acc[c] += d * s;
            }
        }
    }
#else
    [unroll(MV_UNROLL)]
    for (uint g = lane; g < K / 8; g += SG)
    {
        float w[8];
        load8(p.w, ROW_BYTES, row, g, w);
#if DUAL
        float w2[8];
        load8(p.w2, ROW_BYTES, row, g, w2);
#endif
        [ForceUnroll]
        for (int c = 0; c < MV_COLS; c++)
        {
            if (c < p.T)
            {
                float4* xp = (float4*)(p.x + uint64_t(c) * X_STRIDE + g * 8);
                float4 a = MV_F4(xp), b = MV_F4(xp + 1);
                acc[c] += dot8(w, a, b);
#if DUAL
                acc2[c] += dot8(w2, a, b);
#endif
            }
        }
    }
#endif
    [ForceUnroll]
    for (int c = 0; c < MV_COLS; c++)
    {
        if (c < p.T)
        {
            float s = WaveActiveSum(acc[c]);
#if DUAL && !MOE   // (expert-grouped dual kernels store MOE_EPI instead)
            s = epi2(s, WaveActiveSum(acc2[c]));
#endif
            if (lane == 0) p.y[uint64_t(c) * Y_STRIDE + row] = s;
        }
    }
}

#ifdef KERNEL_MATVEC_MMA
// ---------------------------------------------------------------------------------------------
// Few-row matmul on 8x8 f32 simdgroup matrices (Metal; #825), for 3-16 rows of x (MM_RT 8-row tiles of x, #907): the f32 matvec applies every x load to one weight row,
// which leaves Apple GPUs ALU- and load-bound from ~4 rows (Llama-3.1-8B Q4_K_M 8 rows: 2.25x a single row). Here a workgroup of MM_NSG
// SIMD-groups computes 8 * MM_NT weight rows for all (up to 8 * MM_RT) rows of x; the SIMD-groups split K into 64-weight chunks and add their
// partial tiles through threadgroup memory at the end. Per chunk a lane dequantizes 16 consecutive weights of one weight row per tile
// (load8 twice) and loads 8 consecutive values of two x rows; MMA step s (0..7) multiplies the 8x8 A fragment (weight rows x K) with
// the B fragment (K x x rows) whose K index j stands for chunk value 16 (j / 2) + 8 (j % 2) + s (the layout of llama.cpp's
// kernel_mul_mv_mma_gen): lane l holds A row fm, columns fn, fn + 1 (its weights 16 (fn / 2) + s and + 8 + s) and B row fm,
// columns fn, fn + 1 (x rows fn, fn + 1 at value 16 (fm / 2) + 8 (fm % 2) + s). Everything stays f32 (weights, x, products).
// Each chunk's 8 MMA steps start from a zero tile and its sums are added to f32 registers (#907): an 8x8 f32 accumulator carried
// across chunks loses ~1e-3 relative on the Apple M6 from the second chunk on (q4_k K = 1024 with 2 chunks per SIMD-group: 1.2e-2 on
// outputs of ~8.5), so a carried tile made the error grow with the chunks per SIMD-group (K / 64 / MM_NSG). Neutral in speed on Llama-3.1-8B.
// Requires K % 64 == 0. DUAL: both matrices of a pair share the x fragments; epi2 combines the two sums.
using namespace linalg;
#ifndef MM_NSG
#define MM_NSG 8
#endif
#ifndef MM_NT
#define MM_NT 4
#endif
typealias MmA = CoopMat<float, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixA>;
typealias MmB = CoopMat<float, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixB>;
typealias MmC = CoopMat<float, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixAccumulator>;

// The two elements lane l holds of an 8x8 simdgroup matrix: row mm_row(l), columns mm_col(l) and mm_col(l) + 1 (Apple's fixed layout).
uint mm_row(uint l) { return ((l >> 2) & 4) + ((l >> 1) & 3); }
uint mm_col(uint l) { return ((l >> 2) & 2) * 2 + (l & 1) * 2; }

void mm_set_a(inout MmA m, float2 v)
{
    __target_switch { case metal: __intrinsic_asm "(*reinterpret_cast<thread float2*>(&(*($0)).thread_elements())) = ($1)"; }
}
void mm_set_b(inout MmB m, float2 v)
{
    __target_switch { case metal: __intrinsic_asm "(*reinterpret_cast<thread float2*>(&(*($0)).thread_elements())) = ($1)"; }
}
float2 mm_get(MmC m)
{
    __target_switch { case metal: __intrinsic_asm "float2(*reinterpret_cast<thread float2*>(&($0).thread_elements()))"; }
}

#ifndef MM_RT
#define MM_RT 1
#endif
#define MM_RED (MM_NSG * MM_RT * MM_NT * 64)

// MM_BLK (#921; Q4_0, Q8_0, Q4_K, Q6_K, Q8_0R #1256): half A fragments built straight from the raw quants instead of f32 weights from load8, as llama.cpp
// b12774's kernel_mul_mv_mma_blk: per 32-weight (sub-)block, 4 MMA steps of f16 quants (exact: integers below 2048) times f32 x into a zero
// tile, whose sums get the block scale once (fma into the f32 registers; Q4_K folds its 6-bit sub-block scales into the half A, so one tile
// covers a pair of sub-blocks, and subtracts dmin * the mins * the blocks' x sums; Q6_K scales each half of 16 on its own). Layout (llama.cpp's q4_0): a lane holds the 8 quants 2 fn .. 2 fn + 3 (word w0) and 16 + 2 fn .. 16 + 2 fn + 3 (w1) of
// a block as unsigned bytes (quant + MM_BIAS); MMA step s takes bytes s % 2 and s % 2 + 2 of word s / 2, so column j of step s is block value
// 16 (s / 2) + 2 j + s % 2, and B row fm holds x values 2 fm, 2 fm + 1 (steps 0, 1) and 16 + 2 fm, 16 + 2 fm + 1 (steps 2, 3) of the block.
// A byte b becomes the half 1024 + b by setting the exponent bits (0x6400), minus 1024 + MM_BIAS: exact, without integer-to-float
// conversions. The block scale moves from every weight to the block's product, which changes the rounding (not the f32-exact cases).
// Defaults (#949, benchmarks §357; MM_BLK_ONE / MM_BLK_TWO below): the one-tile form (3-8 rows) for Q4_0 (Gemma 4 12B QAT 4 rows -13 %,
// 8 rows -2.4 %) and Q4_K (Llama-3.1-8B Q4_K_M, Qwen3-0.6B -2.4 to -4.3 % per step); the two-tile form (MM_RT 2, 9-16 rows; #921, §324) for
// Q4_0 (Gemma steps -14 %), Q6_K (Llama-3.1-8B -1 to -5 %), Q8_0 (where not repacked to Q8_0R: Qwen3-0.6B Q8_0 with SHARPLIGHT_NO_REPACK
// -4 %) and Q8_0R (Qwen3-0.6B Q8_0 -3 to -4 %, #1256: benchmarks/1256.md). Q8_0R's one-tile form gains nothing at 5-8 rows. Q6_K's one-tile form gains nothing (+0.3-0.6 %), Q4_K's two-tile form stays 3-5 % behind the f32 form (its blocks' x sums: one
// all-ones MMA per block and x tile), Q8_0's few-row steps up to 4 rows take the int-dot matvec. MM_BLK=0 forces the f32 form, MM_BLK=1 the
// per-block form for every listed format and row count (SHARPLIGHT_MV_MACROS / _MV_MMA2_MACROS). MM_BLK_ONE / MM_BLK_TWO: the formats of each
// form's default as bits, 1 Q4_0, 2 Q8_0, 4 Q4_K, 8 Q6_K, 16 Q8_0R (SHARPLIGHT_MV_MACROS=MM_BLK_ONE=n,MM_BLK_TWO=n for measurements).
#ifndef MM_BLK_ONE
#define MM_BLK_ONE 5
#endif
#ifndef MM_BLK_TWO
#define MM_BLK_TWO 27
#endif
#if defined(WFMT) && WFMT == FMT_Q4_0
#define MM_FMT_BIT 1
#elif defined(WFMT) && WFMT == FMT_Q8_0
#define MM_FMT_BIT 2
#elif defined(WFMT) && WFMT == FMT_Q4_K
#define MM_FMT_BIT 4
#elif defined(WFMT) && WFMT == FMT_Q6_K
#define MM_FMT_BIT 8
#elif defined(WFMT) && WFMT == FMT_Q8_0R
#define MM_FMT_BIT 16
#else
#define MM_FMT_BIT 0
#endif
#ifndef MM_BLK
#if (MM_RT > 1 && (MM_BLK_TWO & MM_FMT_BIT)) || (MM_RT == 1 && (MM_BLK_ONE & MM_FMT_BIT))
#define MM_BLK 1
#else
#define MM_BLK 0
#endif
#endif
#if MM_BLK && !(WFMT == FMT_Q4_0 || WFMT == FMT_Q8_0 || WFMT == FMT_Q4_K || WFMT == FMT_Q6_K || WFMT == FMT_Q8_0R)
#undef MM_BLK
#define MM_BLK 0
#endif

#if MM_BLK
typealias MmAh = CoopMat<half, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixA>;
void mm_set_ah(inout MmAh m, half2 v)
{
    __target_switch { case metal: __intrinsic_asm "(*reinterpret_cast<thread half2*>(&(*($0)).thread_elements())) = ($1)"; }
}
half2 mm_h2(uint u)
{
    __target_switch { case metal: __intrinsic_asm "as_type<half2>($0)"; }
}
uint mm_u32(uint8_t* p) { uint16_t* h = (uint16_t*)p; return uint(h[0]) | (uint(h[1]) << 16); }

#if WFMT == FMT_Q4_0
#define MM_BIAS 8
#elif WFMT == FMT_Q8_0 || WFMT == FMT_Q8_0R
#define MM_BIAS 128
#elif WFMT == FMT_Q6_K
#define MM_BIAS 32
#else
#define MM_BIAS 0
#endif

// The two 32-weight (sub-)blocks h of 64-weight chunk ch of a weight row as a lane holds them: words w0 / w1 (see MM_BLK), the scales of
// values 0-15 (s0) and 16-31 (s1) and (Q4_K) the min.
struct MmBlk
{
    uint w0[2];
    uint w1[2];
    float s0[2];
    float s1[2];
    float mn[2];
    float dm;   // Q4_K: dmin (s0 / mn hold the 6-bit scales / mins, s1 d)
};

MmBlk mm_blk_load(uint8_t* r, uint ch, uint fn)
{
    MmBlk q;
#if WFMT == FMT_Q4_0
    [ForceUnroll]
    for (int h = 0; h < 2; h++)
    {
        uint8_t* blk = r + uint64_t(2 * ch + uint(h)) * 18;
        float d = h2f(*(uint16_t*)blk);
        uint w = mm_u32(blk + 2 + 2 * fn);
        q.w0[h] = w & 0x0F0F0F0Fu;
        q.w1[h] = (w >> 4) & 0x0F0F0F0Fu;
        q.s0[h] = d; q.s1[h] = d; q.mn[h] = 0;
    }
#elif WFMT == FMT_Q8_0
    [ForceUnroll]
    for (int h = 0; h < 2; h++)
    {
        uint8_t* blk = r + uint64_t(2 * ch + uint(h)) * 34;
        float d = h2f(*(uint16_t*)blk);
        q.w0[h] = mm_u32(blk + 2 + 2 * fn) ^ 0x80808080u;
        q.w1[h] = mm_u32(blk + 18 + 2 * fn) ^ 0x80808080u;
        q.s0[h] = d; q.s1[h] = d; q.mn[h] = 0;
    }
#elif WFMT == FMT_Q8_0R
    // Repacked: [K / 32 f16 scales][K int8] per row (#1256). K % 64 == 0 makes the row bytes (17 K / 16) and the scale part (K / 16) multiples
    // of 4, so both blocks' scales are one word and the quants word loads (fn even) are aligned.
    uint ds = *(uint*)(r + 4 * ch);
    uint8_t* qs = r + ROW_BYTES / 17 + uint64_t(ch) * 64 + 2 * fn;
    [ForceUnroll]
    for (int h = 0; h < 2; h++)
    {
        float d = h2f(uint16_t(ds >> (16 * h)));
        q.w0[h] = *(uint*)(qs + 32 * h) ^ 0x80808080u;
        q.w1[h] = *(uint*)(qs + 32 * h + 16) ^ 0x80808080u;
        q.s0[h] = d; q.s1[h] = d; q.mn[h] = 0;
    }
#elif WFMT == FMT_Q4_K
    uint8_t* blk = r + uint64_t(ch >> 2) * 144;
    uint pr = ch & 3;
    float d = h2f(*(uint16_t*)blk);
    float dmin = h2f(*(uint16_t*)(blk + 2));
    q.dm = dmin;
    // The 6-bit scales and mins of sub-blocks 2 pr and 2 pr + 1 (ggml get_scale_min_k4) as byte pairs: bytes 2 (pr % 2), + 1 of the three
    // scale words.
    uint sh = 16 * (pr & 1);
    uint s0 = (*(uint*)(blk + 4) >> sh) & 0xFFFFu, s1 = (*(uint*)(blk + 8) >> sh) & 0xFFFFu, s2 = (*(uint*)(blk + 12) >> sh) & 0xFFFFu;
    uint scs = pr < 2 ? s0 & 0x3F3Fu : (s2 & 0x0F0Fu) | ((s0 >> 2) & 0x3030u);
    uint mns = pr < 2 ? s1 & 0x3F3Fu : ((s2 >> 4) & 0x0F0Fu) | ((s1 >> 2) & 0x3030u);
    uint a = *(uint*)(blk + 16 + 32 * pr + 2 * fn);
    uint b = *(uint*)(blk + 32 + 32 * pr + 2 * fn);
    [ForceUnroll]
    for (int h = 0; h < 2; h++)
    {
        float sc = float((scs >> (8 * h)) & 0xFFu), mn = float((mns >> (8 * h)) & 0xFFu);
        q.w0[h] = (a >> (4 * h)) & 0x0F0F0F0Fu;
        q.w1[h] = (b >> (4 * h)) & 0x0F0F0F0Fu;
        q.s0[h] = sc; q.s1[h] = d; q.mn[h] = mn;
    }
#elif WFMT == FMT_Q6_K
    uint8_t* blk = r + uint64_t(ch >> 2) * 210;
    uint c = ch & 3;
    uint n = c >> 1;
    uint hs = c & 1;
    float d = h2f(*(uint16_t*)(blk + 208));
    uint h0 = mm_u32(blk + 128 + 32 * n + 2 * fn);
    uint h1 = mm_u32(blk + 144 + 32 * n + 2 * fn);
    uint16_t* sc = (uint16_t*)(blk + 192 + 8 * n + 4 * hs);
    [ForceUnroll]
    for (int h = 0; h < 2; h++)
    {
        uint qd = 2 * hs + uint(h);
        uint l0 = mm_u32(blk + 64 * n + 32 * uint(h) + 2 * fn);
        uint l1 = mm_u32(blk + 64 * n + 32 * uint(h) + 16 + 2 * fn);
        q.w0[h] = ((l0 >> (4 * hs)) & 0x0F0F0F0Fu) | (((h0 >> (2 * qd)) & 0x03030303u) << 4);
        q.w1[h] = ((l1 >> (4 * hs)) & 0x0F0F0F0Fu) | (((h1 >> (2 * qd)) & 0x03030303u) << 4);
        uint s = uint(sc[h]);
        q.s0[h] = d * float(int(s << 24) >> 24);
        q.s1[h] = d * float(int(s << 16) >> 24);
        q.mn[h] = 0;
    }
#endif
    return q;
}

// The A fragment of MMA step s from a lane's word.
half2 mm_blk_frag(uint w0, uint w1, int s)
{
    uint w = s < 2 ? w0 : w1;
    uint u = ((s & 1) == 0 ? w : w >> 8) & 0x00FF00FFu;
    return mm_h2(u | 0x64006400u) - half2(half(1024 + MM_BIAS));
}

// One weight matrix's chunk for every x tile: c[rt] += the lane's outputs of both blocks.
void mm_blk_chunk(MmBlk q, MmB bm[MM_RT][2][4], float2 xs[MM_RT][2], inout float2 c[MM_RT])
{
#if WFMT == FMT_Q4_K
    // sc · q folded into the half A (at most 63 · 15 = 945, exact), so one tile serves both sub-blocks and d is applied once (#949). The
    // mins: -dmin · (mn_0 · Σx_0 + mn_1 · Σx_1) with the blocks' x sums (xs). Mins as a half A against the lanes' partial sums in a second
    // chained tile (no all-ones MMA) were 9-11 % slower at 12-16 rows (Llama-3.1-8B, benchmarks §357).
    MmC tc[MM_RT];
    [ForceUnroll]
    for (int h = 0; h < 2; h++)
    {
        half2 sc = half2(half(q.s0[h]));
        [ForceUnroll]
        for (int s = 0; s < 4; s++)
        {
            MmAh am;
            mm_set_ah(am, mm_blk_frag(q.w0[h], q.w1[h], s) * sc);
            [ForceUnroll] for (int rt = 0; rt < MM_RT; rt++) tc[rt] = coopMatMulAdd<float, false>(am, bm[rt][h][s], h == 0 && s == 0 ? MmC(0.0) : tc[rt]);
        }
    }
    [ForceUnroll]
    for (int rt = 0; rt < MM_RT; rt++)
    {
        float2 v = mm_get(tc[rt]);
        float2 m = q.mn[0] * xs[rt][0] + q.mn[1] * xs[rt][1];
        c[rt] = float2(fma(q.s1[0], v.x, c[rt].x), fma(q.s1[0], v.y, c[rt].y));
        c[rt] = float2(fma(-q.dm, m.x, c[rt].x), fma(-q.dm, m.y, c[rt].y));
    }
#else
    [ForceUnroll]
    for (int h = 0; h < 2; h++)
    {
        MmC tc[MM_RT];
        [ForceUnroll]
        for (int s = 0; s < 4; s++)
        {
#if WFMT == FMT_Q6_K
            if (s == 2)
            {
                // Values 0-15 and 16-31 have scales of their own.
                [ForceUnroll] for (int rt = 0; rt < MM_RT; rt++) { float2 v = mm_get(tc[rt]); c[rt] = float2(fma(q.s0[h], v.x, c[rt].x), fma(q.s0[h], v.y, c[rt].y)); }
            }
#endif
            MmAh am;
            mm_set_ah(am, mm_blk_frag(q.w0[h], q.w1[h], s));
#if WFMT == FMT_Q6_K
            [ForceUnroll] for (int rt = 0; rt < MM_RT; rt++) tc[rt] = coopMatMulAdd<float, false>(am, bm[rt][h][s], (s & 1) == 0 ? MmC(0.0) : tc[rt]);
#else
            [ForceUnroll] for (int rt = 0; rt < MM_RT; rt++) tc[rt] = coopMatMulAdd<float, false>(am, bm[rt][h][s], s == 0 ? MmC(0.0) : tc[rt]);
#endif
        }
        [ForceUnroll]
        for (int rt = 0; rt < MM_RT; rt++)
        {
            float2 v = mm_get(tc[rt]);
            c[rt] = float2(fma(q.s1[h], v.x, c[rt].x), fma(q.s1[h], v.y, c[rt].y));
        }
    }
#endif
}

// A chunk's x values as a lane loads them (see MM_BLK): per x tile rt and block h, values 2 fm, 2 fm + 1 (a0 / b0) and 16 + 2 fm, + 1
// (a1 / b1) of x rows fn (a) and fn + 1 (b).
struct MmX
{
    float4 a[MM_RT][2];
    float4 b[MM_RT][2];
};

MmX mm_x_load(float* xr0[MM_RT], float* xr1[MM_RT], uint ch)
{
    MmX x;
    [ForceUnroll]
    for (int rt = 0; rt < MM_RT; rt++)
    {
        [ForceUnroll]
        for (int h = 0; h < 2; h++)
        {
            float2 a0 = *(float2*)(xr0[rt] + ch * 64 + 32 * h), a1 = *(float2*)(xr0[rt] + ch * 64 + 32 * h + 16);
            float2 b0 = *(float2*)(xr1[rt] + ch * 64 + 32 * h), b1 = *(float2*)(xr1[rt] + ch * 64 + 32 * h + 16);
            x.a[rt][h] = float4(a0, a1);
            x.b[rt][h] = float4(b0, b1);
        }
    }
    return x;
}

// The B fragments of a chunk's x and (Q4_K) the blocks' x sums.
#if WFMT == FMT_Q4_K
void mm_x_frags(MmX x, out MmB bm[MM_RT][2][4], out float2 xs[MM_RT][2], MmAh ones)
#else
void mm_x_frags(MmX x, out MmB bm[MM_RT][2][4], out float2 xs[MM_RT][2])
#endif
{
    [ForceUnroll]
    for (int rt = 0; rt < MM_RT; rt++)
    {
        [ForceUnroll]
        for (int h = 0; h < 2; h++)
        {
            float4 a = x.a[rt][h], b = x.b[rt][h];
            mm_set_b(bm[rt][h][0], float2(a.x, b.x));
            mm_set_b(bm[rt][h][1], float2(a.y, b.y));
            mm_set_b(bm[rt][h][2], float2(a.z, b.z));
            mm_set_b(bm[rt][h][3], float2(a.w, b.w));
#if WFMT == FMT_Q4_K
            // The lanes' partial sums (B row fm) times an all-ones A: every output row holds the block's sums of x rows fn, fn + 1
            // (3 lane shuffles per sum instead made Q4_K's 8-row launches 40 % slower than the f32 form, #921).
            MmB bs;
            mm_set_b(bs, float2((a.x + a.y) + (a.z + a.w), (b.x + b.y) + (b.z + b.w)));
            xs[rt][h] = mm_get(coopMatMulAdd<float, false>(ones, bs, MmC(0.0)));
#else
            xs[rt][h] = float2(0.0);
#endif
        }
    }
}
#endif
#if DUAL
groupshared float mmRed[2 * MM_RED];
#else
groupshared float mmRed[MM_RED];
#endif

[shader("compute")]
[numthreads(32 * MM_NSG, 1, 1)]
void matvec_mma(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
    GRID_BIND(p);
    uint lane = ltid.x % 32;
    uint sg = ltid.x / 32;
    uint fm = mm_row(lane);
    uint fn = mm_col(lane);
    uint row0 = gid.x * (8 * MM_NT);
    uint T = p.T;
#if MM_BLK
    uint xo = 2 * fm;
#else
    uint xo = 16 * (fm / 2) + 8 * (fm % 2);
#endif
    // MM_RT 8-row tiles of x (#907: 2 for 9-16 rows); every tile multiplies the same dequantized A fragments, so a tile's sums do not
    // depend on MM_RT.
    float* xr0[MM_RT];
    float* xr1[MM_RT];
    [ForceUnroll]
    for (int rt = 0; rt < MM_RT; rt++)
    {
        xr0[rt] = p.x + uint64_t(min(uint(8 * rt) + fn, T - 1)) * X_STRIDE + xo;
        xr1[rt] = p.x + uint64_t(min(uint(8 * rt) + fn + 1, T - 1)) * X_STRIDE + xo;
    }
    uint wr[MM_NT];
    [ForceUnroll] for (int t = 0; t < MM_NT; t++) wr[t] = min(row0 + uint(8 * t) + fm, uint(N) - 1);

    float2 c[MM_RT][MM_NT];
    [ForceUnroll] for (int rt = 0; rt < MM_RT; rt++) [ForceUnroll] for (int t = 0; t < MM_NT; t++) c[rt][t] = float2(0.0);
#if DUAL
    float2 c2[MM_RT][MM_NT];
    [ForceUnroll] for (int rt = 0; rt < MM_RT; rt++) [ForceUnroll] for (int t = 0; t < MM_NT; t++) c2[rt][t] = float2(0.0);
#endif

#if MM_BLK
    uint8_t* wrow[MM_NT];
    [ForceUnroll] for (int t = 0; t < MM_NT; t++) wrow[t] = rowStart(p.w, ROW_BYTES, wr[t]);
#if DUAL
    uint8_t* wrow2[MM_NT];
    [ForceUnroll] for (int t = 0; t < MM_NT; t++) wrow2[t] = rowStart(p.w2, ROW_BYTES, wr[t]);
#endif
#if WFMT == FMT_Q4_K
    MmAh ones;
    mm_set_ah(ones, half2(1.0h));
#endif
    // Loading the next chunk's weight words (and x) before this chunk's MMAs, as llama.cpp double-buffers, was 1-2 % slower (#949, §357).
    for (uint ch = sg; ch < K / 64; ch += MM_NSG)
    {
        MmB bm[MM_RT][2][4];
        float2 xs[MM_RT][2];
#if WFMT == FMT_Q4_K
        mm_x_frags(mm_x_load(xr0, xr1, ch), bm, xs, ones);
#else
        mm_x_frags(mm_x_load(xr0, xr1, ch), bm, xs);
#endif
        [ForceUnroll]
        for (int t = 0; t < MM_NT; t++)
        {
            float2 ct[MM_RT];
            [ForceUnroll] for (int rt = 0; rt < MM_RT; rt++) ct[rt] = c[rt][t];
            mm_blk_chunk(mm_blk_load(wrow[t], ch, fn), bm, xs, ct);
            [ForceUnroll] for (int rt = 0; rt < MM_RT; rt++) c[rt][t] = ct[rt];
#if DUAL
            [ForceUnroll] for (int rt = 0; rt < MM_RT; rt++) ct[rt] = c2[rt][t];
            mm_blk_chunk(mm_blk_load(wrow2[t], ch, fn), bm, xs, ct);
            [ForceUnroll] for (int rt = 0; rt < MM_RT; rt++) c2[rt][t] = ct[rt];
#endif
        }
    }
#else
    for (uint ch = sg; ch < K / 64; ch += MM_NSG)
    {
        MmB bm[MM_RT][8];
        [ForceUnroll]
        for (int rt = 0; rt < MM_RT; rt++)
        {
            float4 a0 = MV_F4((float4*)(xr0[rt] + ch * 64)), a1 = MV_F4((float4*)(xr0[rt] + ch * 64 + 4));
            float4 b0 = MV_F4((float4*)(xr1[rt] + ch * 64)), b1 = MV_F4((float4*)(xr1[rt] + ch * 64 + 4));
            float xa[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
            float xb[8] = { b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w };
            [ForceUnroll] for (int s = 0; s < 8; s++) mm_set_b(bm[rt][s], float2(xa[s], xb[s]));
        }
        uint g = ch * 8 + 2 * (fn / 2);
        [ForceUnroll]
        for (int t = 0; t < MM_NT; t++)
        {
            float w0[8], w1[8];
            load8(p.w, ROW_BYTES, wr[t], g, w0);
            load8(p.w, ROW_BYTES, wr[t], g + 1, w1);
            MmC tc[MM_RT];
            [ForceUnroll]
            for (int s = 0; s < 8; s++)
            {
                MmA am;
                mm_set_a(am, float2(w0[s], w1[s]));
                [ForceUnroll] for (int rt = 0; rt < MM_RT; rt++) tc[rt] = coopMatMulAdd<float, false>(am, bm[rt][s], s == 0 ? MmC(0.0) : tc[rt]);
            }
            [ForceUnroll] for (int rt = 0; rt < MM_RT; rt++) c[rt][t] += mm_get(tc[rt]);
#if DUAL
            load8(p.w2, ROW_BYTES, wr[t], g, w0);
            load8(p.w2, ROW_BYTES, wr[t], g + 1, w1);
            [ForceUnroll]
            for (int s = 0; s < 8; s++)
            {
                MmA am;
                mm_set_a(am, float2(w0[s], w1[s]));
                [ForceUnroll] for (int rt = 0; rt < MM_RT; rt++) tc[rt] = coopMatMulAdd<float, false>(am, bm[rt][s], s == 0 ? MmC(0.0) : tc[rt]);
            }
            [ForceUnroll] for (int rt = 0; rt < MM_RT; rt++) c2[rt][t] += mm_get(tc[rt]);
#endif
        }
    }
#endif

    // Partial tiles of SIMD-group sg at mmRed[sg * MM_RT * MM_NT * 64 + (rt * MM_NT + t) * 64 + 2 * lane + e] (the second matrix of a
    // pair MM_RED further).
    [ForceUnroll]
    for (int rt = 0; rt < MM_RT; rt++)
    {
        [ForceUnroll]
        for (int t = 0; t < MM_NT; t++)
        {
            uint o = (sg * MM_RT * MM_NT + uint(rt * MM_NT + t)) * 64 + 2 * lane;
            float2 v = c[rt][t];
            mmRed[o] = v.x;
            mmRed[o + 1] = v.y;
#if DUAL
            float2 v2 = c2[rt][t];
            mmRed[MM_RED + o] = v2.x;
            mmRed[MM_RED + o + 1] = v2.y;
#endif
        }
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint idx = ltid.x; idx < MM_RT * MM_NT * 64; idx += 32 * MM_NSG)
    {
        float s = 0;
        [ForceUnroll] for (int k = 0; k < MM_NSG; k++) s += mmRed[k * MM_RT * MM_NT * 64 + idx];
#if DUAL
        float s2 = 0;
        [ForceUnroll] for (int k = 0; k < MM_NSG; k++) s2 += mmRed[MM_RED + k * MM_RT * MM_NT * 64 + idx];
        s = epi2(s, s2);
#endif
        uint rt = idx / (MM_NT * 64);
        uint l = (idx % 64) / 2;
        uint r = row0 + 8 * ((idx / 64) % MM_NT) + mm_row(l);
        uint tok = 8 * rt + mm_col(l) + idx % 2;
        if (r < N && tok < T) p.y[uint64_t(tok) * Y_STRIDE + r] = s;
    }
}
#endif

// ---------------------------------------------------------------------------------------------
// The step of the split-K matvecs (matvec_sk, matvec_sk_multi): the weights one thread loads per iteration. MV_STEP_GROUPS 8-weight
// groups per step: 1, or for Q4_0 2 (MV_Q4_HALF): half a block, the 8 code bytes of groups 2j and 2j + 1 holding their low and high
// nibbles, so one load of 8 bytes and one scale load serve 16 weights (benchmarks section 212). CUDA C++ by default, Metal where the GPU family's
// matvec tuning sets it (MatvecTuning.Q4HalfSteps: Apple10, #1051, benchmarks section 332); on NVIDIA's Vulkan driver (RTX 4090) the
// half-block matvecs are 30-45 % slower than the group steps (section 212.5); on CUDA they are 1 % faster (RTX PRO 4500) or equal (RTX 4090). The step's groups are added in order,
// so a row's sum depends only on the step, which every variant of a format shares. MV_Q4_HALF 2 (#2478): the half-block step with the
// codes decoded four at a time as MV_G64_SUB 3 (mv_unorm4: low nibbles q / 255, high nibbles in place 16 q / 255, d * 255 and
// d * 255 / 16 as the groups' scales in mv_step_add) and the -8 d as one offset times the sum of the step's 16 activations
// (mv_step_offset). Rounds differently from 1.
#if defined(WFMT) && WFMT == FMT_Q4_0 && !defined(MV_Q4_HALF)
#if SL_TARGET_CUDA
#define MV_Q4_HALF 1
#else
#define MV_Q4_HALF 0
#endif
#endif
// NVFP4 (MV_FP4_SUB; MatvecTuning.Fp4SubBlockSteps, Metal Apple10, #1311): a step is one whole 16-value sub-block, the low nibbles of its
// 8 code bytes (two aligned 32-bit loads) group 0 and the high ones group 1, so one scale decode and one code load serve 16 weights where
// the 8-weight groups loaded the same bytes and scale twice (byte by byte). The codes decode through half bits (mv_fp4_word); every weight
// equals load8's.
#if defined(WFMT) && (WFMT == FMT_NVFP4 || WFMT == FMT_NVFP4_GS || WFMT == FMT_NVFP4P || WFMT == FMT_NVFP4P_GS) && defined(MV_FP4_SUB) && MV_FP4_SUB
#define MV_FP4_STEPS 1
#else
#define MV_FP4_STEPS 0
#endif
// ggml's grid formats IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S (MV_IQ_SUB; MatvecTuning.GridSubBlockSteps, Metal Apple10, #1298): a step
// is one whole 32-value sub-block (4 groups), so the super-block scale, the sub-block's scale / sign word and its index bytes are loaded
// once for all four groups, and the sub-block scale multiplies each group's sum (mv_step_add) instead of every weight. The blocks (66 / 74
// / 82 / 98 / 110 bytes) are only 2-byte aligned, so load8 assembles every group from 16-bit loads: on the M6 those loads, not the grid
// lookups or the DRAM bytes, bounded the 1-group steps (IQ2_XXS dual [5120→17408]: 481 µs = 95 GB/s; the same loads without the decode
// 523 µs, no weight loads at all 210 µs). The 7-bit sign indices decode by parity (mv_iq_signs) instead of the table.
#if defined(WFMT) && (WFMT == FMT_IQ2_XXS || WFMT == FMT_IQ2_XS || WFMT == FMT_IQ2_S || WFMT == FMT_IQ3_XXS || WFMT == FMT_IQ3_S) && defined(MV_IQ_SUB) && MV_IQ_SUB
#define MV_IQ_STEPS 4
#else
#define MV_IQ_STEPS 0
#endif
// Q4_1_G64 (MV_G64_SUB; MatvecTuning.GroupRunSteps, Metal Apple10, #2465): a step is one 8-byte run of a 64-value block's codes, its low
// nibbles group 0 and its high ones group 1 (values 16 further on), so two 32-bit loads and one load of the block's scale and offset
// serve 16 weights where the 8-weight groups loaded every code byte twice (once per nibble, in two threads) and the scale and offset
// per group. 1: every weight is load8's d * q + m. 2: the codes stay unscaled and the block's scale and offset are applied to the
// sums, acc + d * sum(q x) + m * sum(x) (mv_step_add with ws = d, mv_step_offset with the offset; what MLX's quantized matvec computes
// per 4-bit weight), one multiply-add per weight less; the sum of the 16 activations is shared by the rows (and both matrices of the
// dual form) of a thread. Rounds differently from load8's weights. 3 (#2473, Apple10's default): as 2, the codes decoded four at a time:
// a 32-bit word masked to its low nibbles goes through MSL's unpack_unorm4x8_to_float (four codes as q / 255 in one conversion), the
// word masked to its high nibbles likewise (16 q / 255, no shift), and the groups' scales carry the 255 and the 255 / 16: 2 integer
// operations and 2 conversions per 8 weights where 2 spends a shift, a mask and a conversion on each. q / 255 is rounded, so the sums
// round differently from 2's (one-row decode perplexity of Qwen3-4B 4-bit unchanged, docs/benchmarks/2473.md).
#if defined(WFMT) && WFMT == FMT_Q4_1_G64 && defined(MV_G64_SUB) && MV_G64_SUB
#define MV_G64_STEPS MV_G64_SUB
#else
#define MV_G64_STEPS 0
#endif
// ggml's Q4_K and Q6_K (MV_KQ_SUB; MatvecTuning.KQuantRunSteps, Metal Apple10, #2474). Q4_K: a step is one 8-byte run of a 64-value
// chunk's codes, its low nibbles the values of sub-block 2j (group 0) and its high ones those of sub-block 2j + 1 (group 1, 32 values
// further on): two 32-bit code loads and one decode of the two sub-blocks' 6-bit scales and mins (from the super-block's header as four
// aligned words) serve 16 weights, where the 8-weight groups loaded every code byte twice (once per nibble, in two threads), byte by
// byte, and decoded a scale and a min from byte loads per group. Q6_K: a step is one 8-byte run of a ql chunk, its low nibbles the
// values of quarter c of a 128-value half (group 0) and its high ones those of quarter c + 2 (group 1, 64 values further on), with the
// 8 qh bytes of both and the half's int8 scales as two words. (Steps of 32 weights were measured too, #2474: Q4_K's draw 0.9 W less
// and are 1.7 % slower on the M6, Q6_K's are 0.8 % slower at the same power.) 1: every weight is load8's
// (Q4_K d sc q - dmin mn, Q6_K d sc (q - 32)). 2: the codes stay unscaled (Q6_K: q - 32) and each group's scale multiplies its sum
// (mv_step_add); Q4_K's min times the sum of the group's activations is added per group (mv_step_offset), as MV_G64_SUB 2. Rounds
// differently from load8's weights. 3 (#2478): as 2, the codes decoded four at a time as MV_G64_SUB 3 (mv_unorm4). Q4_K: a code word
// masked to its low nibbles and one masked to its high nibbles (in place, 16 q), 255 and 255 / 16 in the sub-block scales. Q6_K: the
// four 6-bit codes of a word are assembled with word operations as bytes 4 q (the ql nibbles shifted to bits 2..5, the two qh bits to
// bits 6..7), one unpack gives 4 q / 255, and 128 / 255 is subtracted from the four at once (q - 32), 255 / 4 in the scale. 4: Q6_K's
// 32 leaves the weights too and goes through the sum of the group's activations like Q4_K's min (wm = -32 s); Q4_K as 3.
// Q5_K (#2476): Q4_K's step with the 32 qh bytes between header and codes (176-byte super-blocks, 16-byte aligned too): the run's
// code words sit 32 bytes further on, and bit 2j (group 0) / 2j + 1 (group 1) of the qh bytes 8 r .. 8 r + 7 (two more word loads,
// the same bytes for all four chunks) is the codes' bit 4. 3 / 4: both groups as bytes 8 q (the nibbles shifted to bits 3..6, the qh
// bit to bit 7), 255 / 8 in the sub-block scales. MV_Q5K_SUB (a kernel experiment macro, SHARPLIGHT_MTL_MV_MACROS) sets Q5_K's step
// alone, for A/Bs on Q5_K_M files, whose other tensors are Q6_K.
#if defined(WFMT) && WFMT == FMT_Q5_K && defined(MV_Q5K_SUB)
#define MV_KQ_STEPS MV_Q5K_SUB
#elif defined(WFMT) && (WFMT == FMT_Q4_K || WFMT == FMT_Q5_K || WFMT == FMT_Q6_K) && defined(MV_KQ_SUB) && MV_KQ_SUB
#define MV_KQ_STEPS MV_KQ_SUB
#else
#define MV_KQ_STEPS 0
#endif
// Q8_1_G64 / Q8_1B_G64 / Q6_1_G64 (MLX affine 8-bit / 6-bit, group 64; MV_G64B_SUB; MatvecTuning.GroupByteSteps, #2486): the codes
// decoded four at a time as MV_G64_SUB 3 (mv_unorm4) with the block's scale and offset on the sums, acc + d * sum(q x) + m * sum(x),
// where load8 spends a shift, a mask, a conversion and a multiply-add on every weight. 8-bit: a 32-bit code word goes through the unpack
// as it is (q / 255), d * 255 is the scale. 6-bit: the four codes of a word are assembled as bytes 4 q with word operations (the ql
// nibbles shifted to bits 2..5, the two qh bits to bits 6..7, as Q6_K's in MV_KQ_SUB 3), one unpack gives 4 q / 255, d * 255 / 4 is the
// scale. 1: a step is one 8-weight group (load8's group). 2: a step is 16 weights with one load of the block's scale and offset:
// 8-bit two consecutive groups (four code words), 6-bit one 8-byte run of ql, its low nibbles group 0 and its high ones group 1
// (values 32 further on), with the run's 8 qh bytes loaded once for both. Rounds differently from load8's weights.
#if defined(WFMT) && (WFMT == FMT_Q8_1_G64 || WFMT == FMT_Q8_1B_G64 || WFMT == FMT_Q6_1_G64) && defined(MV_G64B_SUB) && MV_G64B_SUB
#define MV_G64B_STEPS MV_G64B_SUB
#else
#define MV_G64B_STEPS 0
#endif
// MV_KQ_MINS: a run step of a format with sub-block mins (Q4_K, Q5_K).
#if MV_KQ_STEPS && (WFMT == FMT_Q4_K || WFMT == FMT_Q5_K)
#define MV_KQ_MINS 1
#else
#define MV_KQ_MINS 0
#endif
// MV_STEP_SCALED: mv_step_add multiplies a group's sum by its scale ws. MV_STEP_OFFSET: a group has an offset per row that multiplies
// the sum of the group's activations (mv_step_offset).
// MV_Q4_UNORM: the Q4_0 half-block step with the codes unpacked four at a time (MV_Q4_HALF 2, #2478).
#if defined(WFMT) && WFMT == FMT_Q4_0 && MV_Q4_HALF == 2
#define MV_Q4_UNORM 1
#else
#define MV_Q4_UNORM 0
#endif
// MV_STEP_ONE_OFFSET: the step's groups share one offset (wm[0]).
#if MV_G64_STEPS || MV_Q4_UNORM || MV_G64B_STEPS == 2
#define MV_STEP_ONE_OFFSET 1
#else
#define MV_STEP_ONE_OFFSET 0
#endif
#if MV_G64_STEPS >= 2 || MV_KQ_STEPS >= 2 && MV_KQ_MINS || MV_KQ_STEPS == 4 || MV_Q4_UNORM || MV_G64B_STEPS
#define MV_STEP_OFFSET 1
#else
#define MV_STEP_OFFSET 0
#endif
#if MV_STEP_OFFSET || MV_KQ_STEPS >= 2
#define MV_STEP_SCALED 1
#else
#define MV_STEP_SCALED 0
#endif
#if defined(WFMT) && WFMT == FMT_Q4_0 && MV_Q4_HALF || MV_FP4_STEPS || MV_G64_STEPS || MV_KQ_STEPS || MV_G64B_STEPS == 2
#define MV_STEP_GROUPS 2
#elif MV_IQ_STEPS
#define MV_STEP_GROUPS MV_IQ_STEPS
#else
#define MV_STEP_GROUPS 1
#endif

#if MV_IQ_STEPS
// Grid values of one 8-value group: IQ2 (one 8-byte entry idx) or IQ3 (two 4-byte entries i1, i2), sign bit j negating value j; load8's
// values before the scale.
#if WFMT == FMT_IQ3_XXS || WFMT == FMT_IQ3_S
void mv_iq_group(uint i1, uint i2, uint signs, out float v[8])
{
    uint g1 = g_grid[i1];
    uint g2 = g_grid[i2];
    [ForceUnroll]
    for (int j = 0; j < 4; j++)
    {
        float x1 = float((g1 >> (8 * j)) & 255);
        float x2 = float((g2 >> (8 * j)) & 255);
        v[j] = ((signs >> j) & 1) != 0 ? -x1 : x1;
        v[j + 4] = ((signs >> (j + 4)) & 1) != 0 ? -x2 : x2;
    }
}
#else
void mv_iq_group(uint idx, uint signs, out float v[8])
{
    [ForceUnroll]
    for (int j = 0; j < 8; j++)
    {
        float x = IQ2_GRID_BYTE(idx, j);
        v[j] = ((signs >> j) & 1) != 0 ? -x : x;
    }
}
#endif

#if WFMT == FMT_IQ2_XXS || WFMT == FMT_IQ2_XS || WFMT == FMT_IQ3_XXS
// The sign byte of 7-bit index i (iq_sign_byte's table: the eighth sign is the parity of the other seven), computed instead of looked up.
uint mv_iq_signs(uint i) { return i | ((countbits(i) & 1u) << 7); }
#endif

// Sub-block u of a row (groups 4u .. 4u + 3), each group's values unscaled in w[i] and its scale in ws[i]; byte runs (at even offsets)
// come as 16-bit loads.
void load_iq_step(uint8_t* base, uint64_t rowBytes, uint row, uint u, out float w[MV_STEP_GROUPS][8], out float ws[MV_STEP_GROUPS])
{
    uint g0 = u * MV_IQ_STEPS;
    uint gg0 = g0 & 31;
    uint ib = gg0 >> 2;
#if WFMT == FMT_IQ2_XXS
    uint8_t* blk = base + rowBytes * row + uint64_t(g0 >> 5) * 66;
    float d = h2f(*(uint16_t*)blk);
    uint w0 = rd32(blk, 2 + 8 * ib);
    uint w1 = rd32(blk, 6 + 8 * ib);
    float db = d * (0.5 + float(w1 >> 28)) * 0.25;
    [ForceUnroll]
    for (uint i = 0; i < MV_IQ_STEPS; i++)
    {
        uint l = i;
        mv_iq_group((w0 >> (8 * l)) & 255, mv_iq_signs((w1 >> (7 * l)) & 127), w[i]);
        ws[i] = db;
    }
#elif WFMT == FMT_IQ2_XS
    uint8_t* blk = base + rowBytes * row + uint64_t(g0 >> 5) * 74;
    float d = h2f(*(uint16_t*)blk);
    uint sc = uint(blk[66 + ib]);
    [ForceUnroll]
    for (uint i = 0; i < MV_IQ_STEPS; i++)
    {
        uint l = i;
        uint q = rd16(blk, 2 + 2 * (gg0 + i));
        float db = d * (0.5 + float(l < 2 ? (sc & 15) : (sc >> 4))) * 0.25;
        mv_iq_group(q & 511, mv_iq_signs(q >> 9), w[i]);
        ws[i] = db;
    }
#elif WFMT == FMT_IQ2_S
    uint8_t* blk = base + rowBytes * row + uint64_t(g0 >> 5) * 82;
    float d = h2f(*(uint16_t*)blk);
    uint sc = uint(blk[74 + ib]);
    uint qh = uint(blk[66 + ib]);
    uint qs[MV_IQ_STEPS / 2];
    uint sg[MV_IQ_STEPS / 2];
    [ForceUnroll]
    for (uint h = 0; h < MV_IQ_STEPS / 2; h++)
    {
        qs[h] = rd16(blk, 2 + gg0 + 2 * h);
        sg[h] = rd16(blk, 34 + gg0 + 2 * h);
    }
    [ForceUnroll]
    for (uint i = 0; i < MV_IQ_STEPS; i++)
    {
        uint l = i;
        float db = d * (0.5 + float(l < 2 ? (sc & 15) : (sc >> 4))) * 0.25;
        uint idx = ((qs[i >> 1] >> (8 * (i & 1))) & 255) | ((qh << (8 - 2 * l)) & 0x300);
        mv_iq_group(idx, (sg[i >> 1] >> (8 * (i & 1))) & 255, w[i]);
        ws[i] = db;
    }
#elif WFMT == FMT_IQ3_XXS
    uint8_t* blk = base + rowBytes * row + uint64_t(g0 >> 5) * 98;
    float d = h2f(*(uint16_t*)blk);
    uint word = rd32(blk, 66 + 4 * ib);
    float db = d * (0.5 + float(word >> 28)) * 0.5;
    [ForceUnroll]
    for (uint i = 0; i < MV_IQ_STEPS; i++)
    {
        uint l = i;
        uint q = rd16(blk, 2 + 8 * ib + 2 * l);
        mv_iq_group(q & 255, q >> 8, mv_iq_signs((word >> (7 * l)) & 127), w[i]);
        ws[i] = db;
    }
#else
    uint8_t* blk = base + rowBytes * row + uint64_t(g0 >> 5) * 110;
    float d = h2f(*(uint16_t*)blk);
    float db = d * float(1 + 2 * ((uint(blk[106 + (ib >> 1)]) >> (4 * (ib & 1))) & 15));
    uint qh = uint(blk[66 + ib]);
    uint sg[MV_IQ_STEPS / 2];
    [ForceUnroll]
    for (uint h = 0; h < MV_IQ_STEPS / 2; h++)
    {
        sg[h] = rd16(blk, 74 + 4 * ib + 2 * h);
    }
    [ForceUnroll]
    for (uint i = 0; i < MV_IQ_STEPS; i++)
    {
        uint l = i;
        uint q = rd16(blk, 2 + 8 * ib + 2 * l);
        mv_iq_group((q & 255) | ((qh << (8 - 2 * l)) & 256), (q >> 8) | ((qh << (7 - 2 * l)) & 256), (sg[i >> 1] >> (8 * (i & 1))) & 255, w[i]);
        ws[i] = db;
    }
#endif
}
#endif

#if MV_FP4_STEPS
// The 8 E2M1 codes of word c (code bytes j..j + 3 of a sub-block, j = at): low nibbles -> lo[at..at + 3], high nibbles -> hi[at..at + 3],
// each times ds = 2^15 * the halved sub-block scale (ue4m3_half). A code's 3 magnitude bits at half bits 9..11 and its sign at bit 15
// make the half E2M1 value * 2^-14 = fp4_value(code) * 2^-15 (subnormals included); the bytes 0 / 2 and 1 / 3 of c are each one half2
// without moving bytes. That half is exact in f32, so the product with ds is load8's fp4_value(code) * d (one rounding).
void mv_fp4_word(uint c, float ds, inout float lo[8], inout float hi[8], int at)
{
    float2 le = float2(bit_cast<half2>(((c & 0x00070007u) << 9) | ((c & 0x00080008u) << 12)));
    float2 lb = float2(bit_cast<half2>(((c & 0x07000700u) << 1) | ((c & 0x08000800u) << 4)));
    float2 he = float2(bit_cast<half2>(((c & 0x00700070u) << 5) | ((c & 0x00800080u) << 8)));
    float2 hb = float2(bit_cast<half2>(((c & 0x70007000u) >> 3) | (c & 0x80008000u)));
    lo[at] = le.x * ds;
    lo[at + 1] = lb.x * ds;
    lo[at + 2] = le.y * ds;
    lo[at + 3] = lb.y * ds;
    hi[at] = he.x * ds;
    hi[at + 1] = hb.x * ds;
    hi[at + 2] = he.y * ds;
    hi[at + 3] = hb.y * ds;
}
#endif

// The weights of step u of a row: groups [MV_STEP_GROUPS][8], each group's products times ws (mv_step_add; 1 but for MV_IQ_STEPS).
// wm: the groups' offsets (MV_STEP_OFFSET; else 0 and unused).
#if MV_G64_STEPS == 3 || MV_KQ_STEPS >= 3 || MV_Q4_UNORM || MV_G64B_STEPS
// The four bytes of v as floats over 255 (MSL's unpack_unorm4x8_to_float: one conversion for four codes).
float4 mv_unorm4(uint v)
{
    __target_switch
    {
    case metal: __intrinsic_asm "unpack_unorm4x8_to_float($0)";
    default: return float4(float(v & 0xFF), float((v >> 8) & 0xFF), float((v >> 16) & 0xFF), float(v >> 24)) * (1.0 / 255.0);
    }
}
#endif

void load_step(uint8_t* base, uint64_t rowBytes, uint row, uint u, out float w[MV_STEP_GROUPS][8], out float ws[MV_STEP_GROUPS], out float wm[MV_STEP_GROUPS])
{
    [ForceUnroll] for (int i = 0; i < MV_STEP_GROUPS; i++) wm[i] = 0.0;
#if !MV_IQ_STEPS
    [ForceUnroll] for (int i = 0; i < MV_STEP_GROUPS; i++) ws[i] = 1.0;
#endif
#if MV_KQ_MINS
    // Run u & 3 of chunk j = (u >> 2) & 3 of super-block u >> 4 (16-byte aligned). Q4_K, 144 bytes: { f16 d; f16 dmin; u8 scales[12];
    // u8 qs[128] }; Q5_K, 176 bytes: { f16 d; f16 dmin; u8 scales[12]; u8 qh[32]; u8 qs[128] }.
#if WFMT == FMT_Q5_K
    uint* hw = (uint*)(base + rowBytes * row + uint64_t(u >> 4) * 176);
#else
    uint* hw = (uint*)(base + rowBytes * row + uint64_t(u >> 4) * 144);
#endif
    uint dm = hw[0];
    float d = f16tof32(dm & 0xFFFFu), dmin = f16tof32(dm >> 16);
    uint j = (u >> 2) & 3;
    // The scale bytes 2 (j & 1), 2 (j & 1) + 1 of scales[0..3], [4..7], [8..11] in the low halves; scale_min_k4 for the sub-blocks
    // 2j and 2j + 1 on both bytes at once.
    uint sh = 16 * (j & 1);
    uint s0 = hw[1] >> sh, s1 = hw[2] >> sh, s2 = hw[3] >> sh;
    uint sc = j < 2 ? (s0 & 0x3F3Fu) : ((s2 & 0x0F0Fu) | ((s0 >> 2) & 0x3030u));
    uint mn = j < 2 ? (s1 & 0x3F3Fu) : (((s2 >> 4) & 0x0F0Fu) | ((s1 >> 2) & 0x3030u));
    float a0 = d * float(sc & 0xFFu), a1 = d * float((sc >> 8) & 0xFFu);
    float b0 = dmin * float(mn & 0xFFu), b1 = dmin * float((mn >> 8) & 0xFFu);
#if WFMT == FMT_Q5_K
    uint c0 = hw[12 + 8 * j + 2 * (u & 3)], c1 = hw[13 + 8 * j + 2 * (u & 3)];
    uint q0 = hw[4 + 2 * (u & 3)], q1 = hw[5 + 2 * (u & 3)];
#if MV_KQ_STEPS >= 3
    // Bytes 8 q for both groups: the nibbles at bits 3..6, the qh bit (2j / 2j + 1 of its byte) at bit 7; what a shift carries in from
    // the neighbouring byte lies outside the masks. The 255 / 8 is in the groups' scales.
    float4 l0 = mv_unorm4(((c0 << 3) & 0x78787878) | ((q0 << (7 - 2 * j)) & 0x80808080));
    float4 l1 = mv_unorm4(((c1 << 3) & 0x78787878) | ((q1 << (7 - 2 * j)) & 0x80808080));
    float4 h0 = mv_unorm4(((c0 >> 1) & 0x78787878) | ((q0 << (6 - 2 * j)) & 0x80808080));
    float4 h1 = mv_unorm4(((c1 >> 1) & 0x78787878) | ((q1 << (6 - 2 * j)) & 0x80808080));
#endif
    [ForceUnroll]
    for (int i = 0; i < 4; i++)
    {
#if MV_KQ_STEPS >= 3
        w[0][i] = l0[i];
        w[0][4 + i] = l1[i];
        w[1][i] = h0[i];
        w[1][4 + i] = h1[i];
#else
        float v00 = float(((c0 >> (8 * i)) & 0xF) | (((q0 >> (8 * i + 2 * j)) & 1) << 4));
        float v01 = float(((c1 >> (8 * i)) & 0xF) | (((q1 >> (8 * i + 2 * j)) & 1) << 4));
        float v10 = float(((c0 >> (8 * i + 4)) & 0xF) | (((q0 >> (8 * i + 2 * j + 1)) & 1) << 4));
        float v11 = float(((c1 >> (8 * i + 4)) & 0xF) | (((q1 >> (8 * i + 2 * j + 1)) & 1) << 4));
#if MV_KQ_STEPS == 2
        w[0][i] = v00;
        w[0][4 + i] = v01;
        w[1][i] = v10;
        w[1][4 + i] = v11;
#else
        w[0][i] = a0 * v00 - b0;
        w[0][4 + i] = a0 * v01 - b0;
        w[1][i] = a1 * v10 - b1;
        w[1][4 + i] = a1 * v11 - b1;
#endif
#endif
    }
#if MV_KQ_STEPS >= 3
    ws[0] = a0 * (255.0 / 8.0);
    ws[1] = a1 * (255.0 / 8.0);
    wm[0] = -b0;
    wm[1] = -b1;
#elif MV_KQ_STEPS == 2
    ws[0] = a0;
    ws[1] = a1;
    wm[0] = -b0;
    wm[1] = -b1;
#endif
#else
    uint c0 = hw[4 + 8 * j + 2 * (u & 3)], c1 = hw[5 + 8 * j + 2 * (u & 3)];
#if MV_KQ_STEPS >= 3
    // Low nibbles q / 255, high nibbles in place 16 q / 255: the 255 and the 16 are in the groups' scales.
    float4 l0 = mv_unorm4(c0 & 0x0F0F0F0F), l1 = mv_unorm4(c1 & 0x0F0F0F0F);
    float4 h0 = mv_unorm4(c0 & 0xF0F0F0F0), h1 = mv_unorm4(c1 & 0xF0F0F0F0);
#endif
    [ForceUnroll]
    for (int i = 0; i < 4; i++)
    {
#if MV_KQ_STEPS >= 3
        w[0][i] = l0[i];
        w[0][4 + i] = l1[i];
        w[1][i] = h0[i];
        w[1][4 + i] = h1[i];
#elif MV_KQ_STEPS == 2
        w[0][i] = float((c0 >> (8 * i)) & 0xF);
        w[0][4 + i] = float((c1 >> (8 * i)) & 0xF);
        w[1][i] = float((c0 >> (8 * i + 4)) & 0xF);
        w[1][4 + i] = float((c1 >> (8 * i + 4)) & 0xF);
#else
        w[0][i] = a0 * float((c0 >> (8 * i)) & 0xF) - b0;
        w[0][4 + i] = a0 * float((c1 >> (8 * i)) & 0xF) - b0;
        w[1][i] = a1 * float((c0 >> (8 * i + 4)) & 0xF) - b1;
        w[1][4 + i] = a1 * float((c1 >> (8 * i + 4)) & 0xF) - b1;
#endif
    }
#if MV_KQ_STEPS >= 3
    ws[0] = a0 * 255.0;
    ws[1] = a1 * (255.0 / 16.0);
    wm[0] = -b0;
    wm[1] = -b1;
#elif MV_KQ_STEPS == 2
    ws[0] = a0;
    ws[1] = a1;
    wm[0] = -b0;
    wm[1] = -b1;
#endif
#endif
#elif MV_KQ_STEPS
    // Q6_K super-block (210 bytes, 2-byte aligned): { u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d }. Run r = u & 3 of ql chunk
    // c = (u >> 2) & 1 of half n = (u >> 3) & 1; value quarter qd = c + 2 i has its low nibbles in nibble i of the run, its high bits at
    // 2 qd of the half's qh bytes 8 r .. 8 r + 7 and its scale (per 16 values) at scales[8 n + 2 qd + (r >> 1)].
    uint n = (u >> 3) & 1, c = (u >> 2) & 1, r = u & 3;
    uint8_t* blk = base + rowBytes * row + uint64_t(u >> 4) * 210;
    float d = h2f(*(uint16_t*)(blk + 208));
    uint ql0 = rd32(blk, n * 64 + c * 32 + 8 * r), ql1 = rd32(blk, n * 64 + c * 32 + 8 * r + 4);
    uint qh0 = rd32(blk, 128 + n * 32 + 8 * r), qh1 = rd32(blk, 132 + n * 32 + 8 * r);
    uint sw0 = rd32(blk, 192 + n * 8), sw1 = rd32(blk, 196 + n * 8);
    [ForceUnroll]
    for (uint i = 0; i < 2; i++)
    {
        uint qd = c + 2 * i;
        uint sbyte = 2 * qd + (r >> 1);
        float s = d * float(int(((sbyte < 4 ? sw0 : sw1) >> (8 * (sbyte & 3))) << 24) >> 24);
        uint hs = 2 * qd;
#if MV_KQ_STEPS >= 3
        // Bytes 4 q: the ql nibbles at bits 2..5, the qh pairs (bits hs, hs + 1 of their bytes) at bits 6..7; what a shift carries in
        // from the neighbouring byte lies outside the masks.
        uint n0 = i == 0 ? ql0 << 2 : ql0 >> 2, n1 = i == 0 ? ql1 << 2 : ql1 >> 2;
        float4 v0 = mv_unorm4((n0 & 0x3C3C3C3C) | ((qh0 << (6 - hs)) & 0xC0C0C0C0));
        float4 v1 = mv_unorm4((n1 & 0x3C3C3C3C) | ((qh1 << (6 - hs)) & 0xC0C0C0C0));
#if MV_KQ_STEPS == 3
        v0 -= 128.0 / 255.0;
        v1 -= 128.0 / 255.0;
#else
        wm[i] = -32.0 * s;
#endif
        [ForceUnroll]
        for (uint k = 0; k < 4; k++)
        {
            w[i][k] = v0[k];
            w[i][4 + k] = v1[k];
        }
        ws[i] = s * (255.0 / 4.0);
#else
        [ForceUnroll]
        for (uint k = 0; k < 4; k++)
        {
            float q0 = float(int(((ql0 >> (8 * k + 4 * i)) & 0xF) | (((qh0 >> (8 * k + hs)) & 3) << 4)) - 32);
            float q1 = float(int(((ql1 >> (8 * k + 4 * i)) & 0xF) | (((qh1 >> (8 * k + hs)) & 3) << 4)) - 32);
#if MV_KQ_STEPS == 2
            w[i][k] = q0;
            w[i][4 + k] = q1;
#else
            w[i][k] = s * q0;
            w[i][4 + k] = s * q1;
#endif
        }
#if MV_KQ_STEPS == 2
        ws[i] = s;
#endif
#endif
    }
#elif MV_G64_STEPS
    // Run u & 3 of block u >> 2: 8 code bytes (the 36-byte blocks keep them 4-byte aligned).
    uint8_t* blk = base + rowBytes * row + uint64_t(u >> 2) * 36;
    float d = h2f(*(uint16_t*)blk), m = h2f(*(uint16_t*)(blk + 2));
    uint* cw = (uint*)(blk + 4 + 8 * (u & 3));
    uint c0 = cw[0], c1 = cw[1];
#if MV_G64_STEPS == 3
    // Low nibbles q / 255, high nibbles in place 16 q / 255: the 255 and the 16 are in the groups' scales.
    float4 l0 = mv_unorm4(c0 & 0x0F0F0F0F), l1 = mv_unorm4(c1 & 0x0F0F0F0F);
    float4 h0 = mv_unorm4(c0 & 0xF0F0F0F0), h1 = mv_unorm4(c1 & 0xF0F0F0F0);
#endif
    [ForceUnroll]
    for (int i = 0; i < 4; i++)
    {
#if MV_G64_STEPS == 3
        w[0][i] = l0[i];
        w[0][4 + i] = l1[i];
        w[1][i] = h0[i];
        w[1][4 + i] = h1[i];
#elif MV_G64_STEPS == 2
        w[0][i] = float((c0 >> (8 * i)) & 0xF);
        w[0][4 + i] = float((c1 >> (8 * i)) & 0xF);
        w[1][i] = float((c0 >> (8 * i + 4)) & 0xF);
        w[1][4 + i] = float((c1 >> (8 * i + 4)) & 0xF);
#else
        w[0][i] = d * float((c0 >> (8 * i)) & 0xF) + m;
        w[0][4 + i] = d * float((c1 >> (8 * i)) & 0xF) + m;
        w[1][i] = d * float((c0 >> (8 * i + 4)) & 0xF) + m;
        w[1][4 + i] = d * float((c1 >> (8 * i + 4)) & 0xF) + m;
#endif
    }
#if MV_G64_STEPS == 3
    ws[0] = d * 255.0;
    ws[1] = d * (255.0 / 16.0);
    wm[0] = m;
#elif MV_G64_STEPS >= 2
    ws[0] = d;
    ws[1] = d;
    wm[0] = m;
#endif
#elif MV_G64B_STEPS
    // Group u & 7 (1) or groups / ql run u & 3 (2) of block u >> 3 / u >> 2 (68 / 52 bytes, 4-byte aligned).
#if WFMT == FMT_Q6_1_G64
    uint8_t* blk = base + rowBytes * row + uint64_t(u / (8 / MV_STEP_GROUPS)) * 52;
#else
    uint8_t* blk = base + rowBytes * row + uint64_t(u / (8 / MV_STEP_GROUPS)) * 68;
#endif
    uint* bw = (uint*)blk;
    uint dm = bw[0];
#if WFMT == FMT_Q8_1B_G64
    float d = asfloat(dm << 16), m = asfloat(dm & 0xFFFF0000);
#else
    float d = f16tof32(dm & 0xFFFF), m = f16tof32(dm >> 16);
#endif
    [ForceUnroll]
    for (uint i = 0; i < MV_STEP_GROUPS; i++)
    {
#if WFMT == FMT_Q6_1_G64
        // Value group s of the block: the low (s < 4) or high nibbles of the ql run s & 3 and the bits 2 (s >> 1) of the qh bytes
        // 8 (s & 1) .. as bytes 4 q; what a shift carries in from the neighbouring byte lies outside the masks.
#if MV_STEP_GROUPS == 2
        uint s = (u & 3) + 4 * i;
#else
        uint s = u & 7;
#endif
        uint ql0 = bw[1 + 2 * (s & 3)], ql1 = bw[2 + 2 * (s & 3)];
        uint qh0 = bw[9 + 2 * (s & 1)], qh1 = bw[10 + 2 * (s & 1)];
        uint hs = 2 * (s >> 1);
        uint n0 = s < 4 ? ql0 << 2 : ql0 >> 2, n1 = s < 4 ? ql1 << 2 : ql1 >> 2;
        float4 v0 = mv_unorm4((n0 & 0x3C3C3C3C) | ((qh0 << (6 - hs)) & 0xC0C0C0C0));
        float4 v1 = mv_unorm4((n1 & 0x3C3C3C3C) | ((qh1 << (6 - hs)) & 0xC0C0C0C0));
        ws[i] = d * (255.0 / 4.0);
#else
        uint g = (u * MV_STEP_GROUPS + i) & 7;
        float4 v0 = mv_unorm4(bw[1 + 2 * g]), v1 = mv_unorm4(bw[2 + 2 * g]);
        ws[i] = d * 255.0;
#endif
        [ForceUnroll]
        for (uint k = 0; k < 4; k++)
        {
            w[i][k] = v0[k];
            w[i][4 + k] = v1[k];
        }
    }
    wm[0] = m;
#elif MV_FP4_STEPS
    // Sub-block u: its scale (times the global scale of the _GS formats) and its 8 code bytes (4-byte aligned in every layout).
#if WFMT == FMT_NVFP4
    uint8_t* blk = base + rowBytes * row + uint64_t(u >> 2) * 36;
    float d = ue4m3_half(uint(blk[u & 3]));
    uint* cw = (uint*)(blk + 4 + 8 * (u & 3));
#elif WFMT == FMT_NVFP4_GS
    uint8_t* blk = base + rowBytes * row + uint64_t(u >> 2) * 40;
    float d = ue4m3_half(uint(blk[4 + (u & 3)])) * asfloat(*(uint*)blk);
    uint* cw = (uint*)(blk + 8 + 8 * (u & 3));
#else
    float d = ue4m3_half(uint(*(uint8_t*)nvfp4p_scale_at(base, rowBytes, row, u))) * nvfp4p_g(base, rowBytes, row);
    uint* cw = (uint*)(nvfp4p_codes(base, rowBytes, row) + uint64_t(u) * 8);
#endif
    uint c0 = cw[0], c1 = cw[1];
    float ds = d * 32768.0;   // ue4m3_half pairs with the doubled codes (fp4_value): 2 * 2^14
    mv_fp4_word(c0, ds, w[0], w[1], 0);
    mv_fp4_word(c1, ds, w[0], w[1], 4);
#elif MV_IQ_STEPS
    load_iq_step(base, rowBytes, row, u, w, ws);
#elif MV_STEP_GROUPS == 2
    uint8_t* blk = base + rowBytes * row + uint64_t(u >> 1) * 18;
    float d = h2f(*(uint16_t*)blk);
    uint16_t* q = (uint16_t*)(blk + 2 + (u & 1) * 8);
    uint w0 = uint(q[0]) | (uint(q[1]) << 16);
    uint w1 = uint(q[2]) | (uint(q[3]) << 16);
#if MV_Q4_UNORM
    float4 l0 = mv_unorm4(w0 & 0x0F0F0F0F), l1 = mv_unorm4(w1 & 0x0F0F0F0F);
    float4 h0 = mv_unorm4(w0 & 0xF0F0F0F0), h1 = mv_unorm4(w1 & 0xF0F0F0F0);
    [ForceUnroll]
    for (int i = 0; i < 4; i++)
    {
        w[0][i] = l0[i];
        w[0][4 + i] = l1[i];
        w[1][i] = h0[i];
        w[1][4 + i] = h1[i];
    }
    ws[0] = d * 255.0;
    ws[1] = d * (255.0 / 16.0);
    wm[0] = -8.0 * d;
#else
    [ForceUnroll]
    for (int i = 0; i < 4; i++)
    {
        w[0][i] = d * (float((w0 >> (8 * i)) & 0xF) - 8.0);
        w[0][4 + i] = d * (float((w1 >> (8 * i)) & 0xF) - 8.0);
        w[1][i] = d * (float((w0 >> (8 * i + 4)) & 0xF) - 8.0);
        w[1][4 + i] = d * (float((w1 >> (8 * i + 4)) & 0xF) - 8.0);
    }
#endif
#else
    load8(base, rowBytes, row, u, w[0]);
#endif
}

// acc + a group's sum of products d: with MV_IQ_STEPS / MV_STEP_SCALED as one fma by the group's scale ws (the steps leave the scale out of the
// weights, one multiply per group instead of one per weight), else a plain add (ws is 1).
float mv_step_add(float acc, float ws, float d)
{
#if MV_IQ_STEPS || MV_STEP_SCALED
    return fma(ws, d, acc);
#else
    return acc + d;
#endif
}

// acc + the groups' offsets wm times the sums sx of the groups' activations (MV_STEP_OFFSET). Q4_1_G64 and Q4_0: one offset (wm[0])
// for the step.
float mv_step_offset(float acc, float wm[MV_STEP_GROUPS], float sx[MV_STEP_GROUPS])
{
#if MV_STEP_ONE_OFFSET
    return fma(wm[0], sx[0] + sx[1], acc);
#else
    [ForceUnroll] for (int i = 0; i < MV_STEP_GROUPS; i++) acc = fma(wm[i], sx[i], acc);
    return acc;
#endif
}

// The sum of 8 activations, in a fixed order.
float mv_sum8(float4 a, float4 b)
{
    float4 s = a + b;
    return (s.x + s.y) + (s.z + s.w);
}

// Index (in values) of group i of step u along K.
uint step_x(uint u, int i)
{
#if MV_KQ_MINS
    return (u >> 2) * 64 + (u & 3) * 8 + uint(i) * 32;
#elif MV_KQ_STEPS
    return (u >> 3) * 128 + ((u >> 2) & 1) * 32 + (u & 3) * 8 + uint(i) * 64;
#elif MV_G64_STEPS
    return (u >> 2) * 64 + ((u >> 1) & 1) * 32 + (u & 1) * 8 + uint(i) * 16;
#elif MV_G64B_STEPS == 2 && WFMT == FMT_Q6_1_G64
    return (u >> 2) * 64 + (u & 3) * 8 + uint(i) * 32;
#elif MV_FP4_STEPS || MV_IQ_STEPS || MV_G64B_STEPS
    return u * (8 * MV_STEP_GROUPS) + uint(i) * 8;
#elif MV_STEP_GROUPS == 2
    return (u >> 1) * 32 + (u & 1) * 8 + uint(i) * 16;
#else
    return u * 8;
#endif
}

// ---------------------------------------------------------------------------------------------
#if SG == 32
#if SL_TARGET_CUDA
float mv_shfl_xor(float v, uint o)
{
    __target_switch { case cuda: __intrinsic_asm "__shfl_xor_sync(0xffffffffu, $0, $1)"; }
}
// Offset of butterfly stage st, and the lanes that hold each of n values once after the butterfly.
#define MV_XSUM_OFFSET(st) (16u >> (st))
#define MV_XSUM_HOLDER(lane, n) (((lane) & (32u / (n) - 1)) == 0)
#else
float mv_shfl_xor(float v, uint o)
{
    return WaveReadLaneAt(v, WaveGetLaneIndex() ^ o);
}
#define MV_XSUM_OFFSET(st) (1u << (st))
#define MV_XSUM_HOLDER(lane, n) ((lane) / (n) == 0)
#endif

// The full-subgroup sums of a thread's XN values (a power of two, 2-32) as one transposed xor butterfly. Slang's CUDA WaveActiveSum
// over a full subgroup is v + shfl_xor(v, o) for o = 16, 8, 4, 2, 1. Here, at each of the first log2(XN) offsets, a lane keeps half of its
// values and sends the other half, so each value still gets exactly the same pairwise sums (both partners add the same pair, and IEEE
// addition is commutative): bit-identical to one WaveActiveSum per value, with XN - 1 + 5 - log2(XN) shuffles instead of 5 XN (the
// row-invariant buckets' matvecs at 4 columns spent their tails there; #77, benchmarks §238). Afterwards xs[0] of a lane holds the sum
// of value idx (returned); the lanes whose low 5 - log2(XN) bits are zero hold each value once.
// SPIR-V uses the offsets 1, 2, 4, 8, 16: the tree NVIDIA's Vulkan driver and RADV give OpGroupNonUniformFAdd over 32 lanes (#510,
// benchmarks §283), so the sums equal WaveActiveSum's there too; then the lanes below XN hold each value once.
uint mv_wave_sums<let XN : int>(inout float xs[XN], uint lane)
{
    uint idx = 0;
    [ForceUnroll]
    for (int st = 0; st < 5; st++)
    {
        const uint o = MV_XSUM_OFFSET(st);
        const int half = XN >> (st + 1);
        if (half >= 1)
        {
            bool hi = (lane & o) != 0;
            [ForceUnroll]
            for (int j = 0; j < half; j++)
            {
                float keep = hi ? xs[j + half] : xs[j];
                float send = hi ? xs[j] : xs[j + half];
                xs[j] = keep + mv_shfl_xor(send, o);
            }
            if (hi) idx += uint(half);
        }
        else
        {
            xs[0] = xs[0] + mv_shfl_xor(xs[0], o);
        }
    }
    return idx;
}
#endif

#if SG == 32 && !SL_TARGET_CUDA && defined(MV_XSUM) && MV_XSUM
float mv_sum1(float v, uint lane)
{
    float xs[1] = { v };
    mv_wave_sums<1>(xs, lane);
    return xs[0];
}
// Values without a transposed form (a count that is no power of two): the same tree one by one, not the driver's.
#define MV_SUM(v, lane) mv_sum1(v, lane)
#else
#define MV_SUM(v, lane) WaveActiveSum(v)
#endif

// Split-K matrix-vector path for small N: one workgroup (8 subgroups) per output row, K spread over
// all 256 threads, partial sums reduced through shared memory. Keeps the GPU busy when N/4 rows
// would give too few workgroups.
#ifdef KERNEL_MATVEC_SK
#ifndef MV_SK_SG
#define MV_SK_SG 8
#endif
// MV_SK_ROWS: output rows per workgroup. Each thread applies every activation value it loads to that many weight rows, so x is
// read from cache once per MV_SK_ROWS rows (in f32 it is up to four times the bytes of the weights it multiplies), and every
// thread keeps MV_SK_ROWS weight loads in flight. A row's sum is the same at every MV_SK_ROWS: thread tid adds the groups tid,
// tid + 256, ... in order, then the subgroup and workgroup sums run in the same order.
#ifndef MV_SK_ROWS
#define MV_SK_ROWS 1
#endif
groupshared float skPart[MV_SK_ROWS][MV_COLS][MV_SK_SG];
#if DUAL
groupshared float skPart2[MV_SK_ROWS][MV_COLS][MV_SK_SG];
#endif
// MV_XSUM (CUDA C++, and SPIR-V on NVIDIA Blackwell; GraphLowerer: SHARPLIGHT_MV_XSUM=0 off): the subgroup sums of a thread's accumulators
// (MV_SK_ROWS x MV_COLS, twice with DUAL) as one transposed xor butterfly (mv_wave_sums, #77, #510) instead of a WaveActiveSum per value.
#if DUAL
#define MV_XSUM_N (2 * MV_SK_ROWS * MV_COLS)
#else
#define MV_XSUM_N (MV_SK_ROWS * MV_COLS)
#endif
#if SG == 32 && defined(MV_XSUM) && MV_XSUM && (!SL_TARGET_CUDA || MV_XSUM_N >= 2) && MV_XSUM_N <= 32 && (MV_XSUM_N & (MV_XSUM_N - 1)) == 0
#define MV_XSUM_ON 1
#else
#define MV_XSUM_ON 0
#endif

[shader("compute")]
[numthreads(SG * MV_SK_SG, 1, 1)]
void matvec_sk(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
    GRID_BIND(p);
    uint tid = ltid.x, lane = tid % SG, sg = tid / SG;
    uint row0 = gid.x * MV_SK_ROWS;
    float acc[MV_SK_ROWS][MV_COLS];
    [ForceUnroll] for (int r = 0; r < MV_SK_ROWS; r++) [ForceUnroll] for (int c = 0; c < MV_COLS; c++) acc[r][c] = 0;
#if DUAL
    float acc2[MV_SK_ROWS][MV_COLS];
    [ForceUnroll] for (int r = 0; r < MV_SK_ROWS; r++) [ForceUnroll] for (int c = 0; c < MV_COLS; c++) acc2[r][c] = 0;
#endif
    [unroll(MV_UNROLL)]
    for (uint u = tid; u < K / (8 * MV_STEP_GROUPS); u += SG * MV_SK_SG)
    {
        float w[MV_SK_ROWS][MV_STEP_GROUPS][8];
        float ws[MV_SK_ROWS][MV_STEP_GROUPS];
        float wm[MV_SK_ROWS][MV_STEP_GROUPS];
#if DUAL
        float w2[MV_SK_ROWS][MV_STEP_GROUPS][8];
        float ws2[MV_SK_ROWS][MV_STEP_GROUPS];
        float wm2[MV_SK_ROWS][MV_STEP_GROUPS];
#endif
        [ForceUnroll]
        for (int r = 0; r < MV_SK_ROWS; r++)
        {
            // Rows past N (N % MV_SK_ROWS != 0) read the last row; their sums are not stored.
            uint row = MV_SK_ROWS == 1 || N % MV_SK_ROWS == 0 ? row0 + r : min(row0 + r, uint(N) - 1);
            load_step(p.w, ROW_BYTES, row, u, w[r], ws[r], wm[r]);
#if DUAL
            load_step(p.w2, ROW_BYTES, row, u, w2[r], ws2[r], wm2[r]);
#endif
        }
        [ForceUnroll]
        for (int c = 0; c < MV_COLS; c++)
        {
            if (c < p.T)
            {
#if MV_STEP_OFFSET
                float sx[MV_STEP_GROUPS];
#endif
                [ForceUnroll]
                for (int i = 0; i < MV_STEP_GROUPS; i++)
                {
                    float4* xp = (float4*)(p.x + uint64_t(c) * X_STRIDE + step_x(u, i));
                    float4 a = MV_F4(xp), b = MV_F4(xp + 1);
#if MV_STEP_OFFSET
                    sx[i] = mv_sum8(a, b);
#endif
                    [ForceUnroll]
                    for (int r = 0; r < MV_SK_ROWS; r++)
                    {
                        acc[r][c] = mv_step_add(acc[r][c], ws[r][i], dot8(w[r][i], a, b));
#if DUAL
                        acc2[r][c] = mv_step_add(acc2[r][c], ws2[r][i], dot8(w2[r][i], a, b));
#endif
                    }
                }
#if MV_STEP_OFFSET
                [ForceUnroll]
                for (int r = 0; r < MV_SK_ROWS; r++)
                {
                    acc[r][c] = mv_step_offset(acc[r][c], wm[r], sx);
#if DUAL
                    acc2[r][c] = mv_step_offset(acc2[r][c], wm2[r], sx);
#endif
                }
#endif
            }
        }
    }
#if MV_XSUM_ON
    // Value v = (d * MV_SK_ROWS + r) * MV_COLS + c (d = 1: acc2).
    float xs[MV_XSUM_N];
    [ForceUnroll]
    for (int r = 0; r < MV_SK_ROWS; r++)
    {
        [ForceUnroll]
        for (int c = 0; c < MV_COLS; c++)
        {
            xs[r * MV_COLS + c] = acc[r][c];
#if DUAL
            xs[(MV_SK_ROWS + r) * MV_COLS + c] = acc2[r][c];
#endif
        }
    }
    uint xi = mv_wave_sums<MV_XSUM_N>(xs, lane);
    if (MV_XSUM_HOLDER(lane, MV_XSUM_N))
    {
        uint xc = xi % MV_COLS, xr = (xi / MV_COLS) % MV_SK_ROWS;
#if DUAL
        if (xi >= MV_SK_ROWS * MV_COLS)
        {
            skPart2[xr][xc][sg] = xs[0];
        }
        else
#endif
        {
            skPart[xr][xc][sg] = xs[0];
        }
    }
#else
    [ForceUnroll]
    for (int r = 0; r < MV_SK_ROWS; r++)
    {
        [ForceUnroll]
        for (int c = 0; c < MV_COLS; c++)
        {
            float s = MV_SUM(acc[r][c], lane);
            if (lane == 0) skPart[r][c][sg] = s;
#if DUAL
            float s2 = MV_SUM(acc2[r][c], lane);
            if (lane == 0) skPart2[r][c][sg] = s2;
#endif
        }
    }
#endif
    GroupMemoryBarrierWithGroupSync();
    if (tid < MV_SK_ROWS * MV_COLS)
    {
        uint r = tid / MV_COLS, c = tid % MV_COLS, row = row0 + r;
        if (c < p.T && row < N)
        {
            float s = 0;
            [ForceUnroll] for (int i = 0; i < MV_SK_SG; i++) s += skPart[r][c][i];
#if DUAL && !MOE
            float s2 = 0;
            [ForceUnroll] for (int i = 0; i < MV_SK_SG; i++) s2 += skPart2[r][c][i];
            s = epi2(s, s2);
#endif
#if BIAS
            s = s + p.bias[row];
#endif
            p.y[uint64_t(c) * Y_STRIDE + row] = s;
        }
    }
}
#endif

// ---------------------------------------------------------------------------------------------
// Rows-per-SIMD-group matvec (#1051, #1104; Metal: the Apple7 default, SHARPLIGHT_MTL_MV_NR elsewhere): llama.cpp's mul_mv layout. Each SIMD-group
// computes MV_NR_R0 whole output rows (no K split across SIMD-groups, so no threadgroup memory and no barrier; one simd_sum per row), MV_NR_SG
// SIMD-groups per workgroup. Every activation value a lane loads is applied to all MV_NR_R0 rows, and every weight it loads to all MV_COLS rows
// of x (1 for single rows; 2-8 in the row-invariant buckets, which serve up to p.T rows). Q4_0 runs llama.cpp's
// kernel_mul_mv_q4_0_f32 step: a lane takes half a block (16 weights: 8 code bytes as four 16-bit loads, low nibbles = values il..il + 7,
// high nibbles = values il + 16..il + 23), multiplies the masked nibbles in place by x pre-scaled by 1 / 16, 1 / 256, 1 / 4096 (exact powers
// of two) and applies the -8 offset once through the sum of x; 16 lanes cover 16 blocks per iteration. Other formats walk 8-weight groups
// (load8) lane by lane. It sums in another order than matvec_sk, so where a compile picks it for a format, its single rows and its
// row-invariant buckets both run this kernel: every product and partial sum is an explicit fma or a plain add (no contraction left to the
// compiler), in the same order at every MV_COLS, so a row of a bucket equals that row alone (RowInvarianceTests with SHARPLIGHT_MTL_MV_NR=all).
#ifdef KERNEL_MATVEC_NR
#ifndef MV_NR_R0
#define MV_NR_R0 4
#endif
#ifndef MV_NR_SG
#define MV_NR_SG 2
#endif
[shader("compute")]
[numthreads(SG * MV_NR_SG, 1, 1)]
void matvec_nr(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
    GRID_BIND(p);
    uint lane = ltid.x % SG, sg = ltid.x / SG;
    uint row0 = (gid.x * MV_NR_SG + sg) * MV_NR_R0;
    if (row0 >= N) return;
    uint rows[MV_NR_R0];
    [ForceUnroll] for (int r = 0; r < MV_NR_R0; r++) rows[r] = min(row0 + uint(r), uint(N) - 1);   // rows past N read the last row, not stored
    float acc[MV_NR_R0][MV_COLS];
    [ForceUnroll] for (int r = 0; r < MV_NR_R0; r++) [ForceUnroll] for (int c = 0; c < MV_COLS; c++) acc[r][c] = 0;
#if DUAL
    float acc2[MV_NR_R0][MV_COLS];
    [ForceUnroll] for (int r = 0; r < MV_NR_R0; r++) [ForceUnroll] for (int c = 0; c < MV_COLS; c++) acc2[r][c] = 0;
#endif
#if WFMT == FMT_Q4_0
    uint ix = lane / 2;          // block of the lane within 16
    uint il = (lane % 2) * 8;    // first value (and code byte) of the lane's half block
    [unroll(MV_UNROLL)]
    for (uint ib = ix; ib < K / 32; ib += SG / 2)
    {
        // yl[c][2i], yl[c][2i + 1]: values il + 2i, il + 2i + 1 of row c of x (low nibbles of 16-bit word i: bits 0-3, 8-11);
        // yl[c][8 + 2i], yl[c][9 + 2i]: values il + 16 + 2i, il + 17 + 2i (high nibbles: bits 4-7, 12-15). Columns past p.T read row 0.
        float sumy[MV_COLS];
        float yl[MV_COLS][16];
        [ForceUnroll]
        for (int c = 0; c < MV_COLS; c++)
        {
            float* xb = p.x + uint64_t(c < p.T ? c : 0) * X_STRIDE + ib * 32 + il;
            float4 x0 = MV_F4((float4*)xb), x1 = MV_F4((float4*)(xb + 4)), x2 = MV_F4((float4*)(xb + 16)), x3 = MV_F4((float4*)(xb + 20));
            sumy[c] = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) + (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
            yl[c][0] = x0.x; yl[c][1] = x0.y / 256.0; yl[c][2] = x0.z; yl[c][3] = x0.w / 256.0;
            yl[c][4] = x1.x; yl[c][5] = x1.y / 256.0; yl[c][6] = x1.z; yl[c][7] = x1.w / 256.0;
            yl[c][8] = x2.x / 16.0; yl[c][9] = x2.y / 4096.0; yl[c][10] = x2.z / 16.0; yl[c][11] = x2.w / 4096.0;
            yl[c][12] = x3.x / 16.0; yl[c][13] = x3.y / 4096.0; yl[c][14] = x3.z / 16.0; yl[c][15] = x3.w / 4096.0;
        }
        [ForceUnroll]
        for (int r = 0; r < MV_NR_R0; r++)
        {
            uint8_t* blk = p.w + ROW_BYTES * rows[r] + uint64_t(ib) * 18;
            float d = h2f(*(uint16_t*)blk);
            uint16_t* qsp = (uint16_t*)(blk + 2 + il);
            uint qs[4];
            [ForceUnroll] for (int i = 0; i < 4; i++) qs[i] = uint(qsp[i]);
#if DUAL
            uint8_t* blk2 = p.w2 + ROW_BYTES * rows[r] + uint64_t(ib) * 18;
            float d2 = h2f(*(uint16_t*)blk2);
            uint16_t* qsp2 = (uint16_t*)(blk2 + 2 + il);
            uint qs2[4];
            [ForceUnroll] for (int i = 0; i < 4; i++) qs2[i] = uint(qsp2[i]);
#endif
            [ForceUnroll]
            for (int c = 0; c < MV_COLS; c++)
            {
                float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                [ForceUnroll]
                for (int i = 0; i < 4; i++)
                {
                    a0 = fma(yl[c][2 * i], float(qs[i] & 0x000Fu), a0);
                    a1 = fma(yl[c][2 * i + 1], float(qs[i] & 0x0F00u), a1);
                    a2 = fma(yl[c][8 + 2 * i], float(qs[i] & 0x00F0u), a2);
                    a3 = fma(yl[c][9 + 2 * i], float(qs[i] & 0xF000u), a3);
                }
                acc[r][c] = fma(d, fma(sumy[c], -8.0, a0) + a1 + a2 + a3, acc[r][c]);
#if DUAL
                float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
                [ForceUnroll]
                for (int i = 0; i < 4; i++)
                {
                    b0 = fma(yl[c][2 * i], float(qs2[i] & 0x000Fu), b0);
                    b1 = fma(yl[c][2 * i + 1], float(qs2[i] & 0x0F00u), b1);
                    b2 = fma(yl[c][8 + 2 * i], float(qs2[i] & 0x00F0u), b2);
                    b3 = fma(yl[c][9 + 2 * i], float(qs2[i] & 0xF000u), b3);
                }
                acc2[r][c] = fma(d2, fma(sumy[c], -8.0, b0) + b1 + b2 + b3, acc2[r][c]);
#endif
            }
        }
    }
#elif MV_G64_STEPS
    // Q4_1_G64 with the split-K matvecs' run step (load_step, #2465), a lane taking every 32nd run of its rows.
    [unroll(MV_UNROLL)]
    for (uint u = lane; u < K / (8 * MV_STEP_GROUPS); u += SG)
    {
        float4 a[MV_COLS][MV_STEP_GROUPS], b[MV_COLS][MV_STEP_GROUPS];
        float sx[MV_COLS][MV_STEP_GROUPS];
        [ForceUnroll]
        for (int c = 0; c < MV_COLS; c++)
        {
            [ForceUnroll]
            for (int i = 0; i < MV_STEP_GROUPS; i++)
            {
                float4* xp = (float4*)(p.x + uint64_t(c < p.T ? c : 0) * X_STRIDE + step_x(u, i));
                a[c][i] = MV_F4(xp);
                b[c][i] = MV_F4(xp + 1);
                sx[c][i] = mv_sum8(a[c][i], b[c][i]);
            }
        }
        [ForceUnroll]
        for (int r = 0; r < MV_NR_R0; r++)
        {
            float w[MV_STEP_GROUPS][8], ws[MV_STEP_GROUPS], wm[MV_STEP_GROUPS];
            load_step(p.w, ROW_BYTES, rows[r], u, w, ws, wm);
#if DUAL
            float w2[MV_STEP_GROUPS][8], ws2[MV_STEP_GROUPS], wm2[MV_STEP_GROUPS];
            load_step(p.w2, ROW_BYTES, rows[r], u, w2, ws2, wm2);
#endif
            [ForceUnroll]
            for (int c = 0; c < MV_COLS; c++)
            {
                [ForceUnroll]
                for (int i = 0; i < MV_STEP_GROUPS; i++)
                {
                    acc[r][c] = mv_step_add(acc[r][c], ws[i], dot8_chain(w[i], a[c][i], b[c][i]));
#if DUAL
                    acc2[r][c] = mv_step_add(acc2[r][c], ws2[i], dot8_chain(w2[i], a[c][i], b[c][i]));
#endif
                }
#if MV_STEP_OFFSET
                acc[r][c] = mv_step_offset(acc[r][c], wm, sx[c]);
#if DUAL
                acc2[r][c] = mv_step_offset(acc2[r][c], wm2, sx[c]);
#endif
#endif
            }
        }
    }
#else
    [unroll(MV_UNROLL)]
    for (uint g = lane; g < K / 8; g += SG)
    {
        float4 a[MV_COLS], b[MV_COLS];
        [ForceUnroll]
        for (int c = 0; c < MV_COLS; c++)
        {
            float4* xp = (float4*)(p.x + uint64_t(c < p.T ? c : 0) * X_STRIDE + g * 8);
            a[c] = MV_F4(xp);
            b[c] = MV_F4(xp + 1);
        }
        [ForceUnroll]
        for (int r = 0; r < MV_NR_R0; r++)
        {
            float w[8];
            load8(p.w, ROW_BYTES, rows[r], g, w);
#if DUAL
            float w2[8];
            load8(p.w2, ROW_BYTES, rows[r], g, w2);
#endif
            [ForceUnroll]
            for (int c = 0; c < MV_COLS; c++)
            {
                acc[r][c] += dot8_chain(w, a[c], b[c]);
#if DUAL
                acc2[r][c] += dot8_chain(w2, a[c], b[c]);
#endif
            }
        }
    }
#endif
    [ForceUnroll]
    for (int r = 0; r < MV_NR_R0; r++)
    {
        [ForceUnroll]
        for (int c = 0; c < MV_COLS; c++)
        {
            float s = WaveActiveSum(acc[r][c]);
#if DUAL && !MOE
            s = epi2(s, WaveActiveSum(acc2[r][c]));
#endif
            if (lane == 0 && row0 + uint(r) < N && c < p.T)
            {
#if BIAS
                s = s + p.bias[row0 + uint(r)];
#endif
                p.y[uint64_t(c) * Y_STRIDE + row0 + uint(r)] = s;
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------------------------
// Multi-output split-K matvec (MULTI 2 or 3; MV_COLS 1, or 2-8 in the row-invariant buckets): the q / k / v projections of a decode step that share x, one
// launch instead of one per matrix (k and v alone are a few hundred workgroups each, latency bound). Workgroups [0, MVM_WG1) compute
// rows of p.w into p.y, [MVM_WG1, MVM_WG2) rows of p.mw1 into p.yout1 and (MULTI 3) [MVM_WG2, ...) rows of p.mw2 into p.yout2; each
// member keeps its own split (MVM_SG<i> subgroups per row team, MVM_R<i> rows per team) and so stores
// exactly the outputs of its own matvec_sk launch (matvec_sk_multi_member.slang); MULTI_BIAS (one row: q / k / v with a bias row) adds
// each member's bias row p.mb<i> as its fused-bias launch does. MVM_N<i>: the members' rows. p.yout is unused.
#ifdef KERNEL_MATVEC_SK_MULTI
// MVM_PART: 8 subgroups x the members' most rows per team x MV_COLS partial sums.
#ifndef MVM_PART
#define MVM_PART 16
#endif
groupshared float skPartM[MVM_PART];

[shader("compute")]
[numthreads(SG * 8, 1, 1)]
void matvec_sk_multi(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
    GRID_BIND(p);
    uint tid = ltid.x, lane = tid % SG, sg = tid / SG;
    if (gid.x < MVM_WG1)
    {
#define MVM_SGN MVM_SG0
#define MVM_RN MVM_R0
#define MVM_NM MVM_N0
#define MVM_YS MVM_YS0
#define MVM_W p.w
#define MVM_Y p.y
#define MVM_B p.mb0
#define MVM_WGI gid.x
#include "matvec_sk_multi_member.slang"
    }
#if MULTI > 2
    else if (gid.x < MVM_WG2)
#else
    else
#endif
    {
#define MVM_SGN MVM_SG1
#define MVM_RN MVM_R1
#define MVM_NM MVM_N1
#define MVM_YS MVM_YS1
#define MVM_W p.mw1
#define MVM_Y p.yout1
#define MVM_B p.mb1
#define MVM_WGI (gid.x - MVM_WG1)
#include "matvec_sk_multi_member.slang"
    }
#if MULTI > 2
    else
    {
#define MVM_SGN MVM_SG2
#define MVM_RN MVM_R2
#define MVM_NM MVM_N2
#define MVM_YS MVM_YS2
#define MVM_W p.mw2
#define MVM_Y p.yout2
#define MVM_B p.mb2
#define MVM_WGI (gid.x - MVM_WG2)
#include "matvec_sk_multi_member.slang"
    }
#endif
}
#endif

// ---------------------------------------------------------------------------------------------
// Tiled GEMM path (prefill). Workgroup computes a BM(tokens) x BN(rows) tile, 256 threads,
// each thread a TM x TN micro tile. K is walked in steps of BK=32 (dequantized into shared memory).
// GEMM_SPLITK > 1: workgroup z sums only its share of K into partials [GEMM_SPLITK][T][N] (see splitk_reduce).
// GEMM_BM: tokens per tile, 64 or 16 (few tokens: less padding work, more workgroups).
#ifndef GEMM_SPLITK
#define GEMM_SPLITK 1
#endif
#ifndef GEMM_BM
#define GEMM_BM 64
#endif
#define BM GEMM_BM
#define BN 64
#define BK 32
#define TM (BM / 16)
#define TN 4

// The store of output (t, n)'s sum v of the workgroup's K range: with SPLITK_Y0, slice 0 into the output (p.yout, rows of Y_STRIDE),
// the others into their partials. Two stores, not a selected pointer: on WGSL a pointer keeps its constant slot (webgpu.md).
#if GEMM_SPLITK > 1 && SPLITK_Y0
#define GEMM_SPLITK_STORE(t, n, v)                                                  \
    {                                                                               \
        if (gid.z == 0) p.yout[uint64_t(t) * Y_STRIDE + (n)] = (v);                 \
        else yb[uint64_t(t) * yStride + (n)] = (v);                                 \
    }
#else
#define GEMM_SPLITK_STORE(t, n, v) { yb[uint64_t(t) * yStride + (n)] = (v); }
#endif

groupshared float sX[BK][BM + 4];
groupshared float sW[BK][BN + 4];

[shader("compute")]
[numthreads(256, 1, 1)]
void gemm(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
    GRID_BIND(p);
    uint tid = ltid.x;
    uint n0 = gid.x * BN;
    uint t0 = gid.y * BM;
    uint tx = tid % (BN / TN);   // 16 threads along N
    uint ty = tid / (BN / TN);   // 16 threads along T

    float acc[TM][TN];
    [ForceUnroll] for (int i = 0; i < TM; i++) [ForceUnroll] for (int j = 0; j < TN; j++) acc[i][j] = 0;

#if GEMM_SPLITK > 1
    const uint kShare = ((K + BK - 1) / BK + GEMM_SPLITK - 1) / GEMM_SPLITK * BK;
    uint kBegin = gid.z * kShare;
    uint kEnd = min(uint(K), kBegin + kShare);
#if SPLITK_Y0
    float* yb = p.y + uint64_t(gid.z == 0 ? 0 : gid.z - 1) * p.T * N;   // slice 0 stores through p.yout (gemm_store)
#else
    float* yb = p.y + uint64_t(gid.z) * p.T * N;
#endif
    const uint yStride = N;
#else
    uint kBegin = 0;
    uint kEnd = K;
    float* yb = p.y;
    const uint yStride = Y_STRIDE;
#endif
    for (uint k0 = kBegin; k0 < kEnd; k0 += BK)
    {
        // W tile: BN rows x BK values = 64 rows * 4 groups of 8 = 256 loads (one per thread).
        {
            uint r = tid / 4, gq = tid % 4;
            float w[8];
            if (n0 + r < N && k0 / 8 + gq < K / 8) load8(p.w, ROW_BYTES, n0 + r, k0 / 8 + gq, w);
            else { [ForceUnroll] for (int i = 0; i < 8; i++) w[i] = 0; }
            [ForceUnroll] for (int i = 0; i < 8; i++) sW[gq * 8 + i][r] = w[i];
        }
        // X tile: BM tokens x BK values, 8 per thread (BM = 64: every thread; BM = 16: the first 64).
        if (tid < BM * 4)
        {
            uint r = tid / 4, gq = tid % 4;
            uint t = t0 + r;
            float4 a = 0, b = 0;
            if (t < p.T && k0 / 8 + gq < K / 8)
            {
                float4* xp = (float4*)(p.x + uint64_t(t) * X_STRIDE + k0 + gq * 8);
                a = xp[0]; b = xp[1];
            }
            sX[gq * 8 + 0][r] = a.x; sX[gq * 8 + 1][r] = a.y; sX[gq * 8 + 2][r] = a.z; sX[gq * 8 + 3][r] = a.w;
            sX[gq * 8 + 4][r] = b.x; sX[gq * 8 + 5][r] = b.y; sX[gq * 8 + 6][r] = b.z; sX[gq * 8 + 7][r] = b.w;
        }
        GroupMemoryBarrierWithGroupSync();

        [ForceUnroll]
        for (int kk = 0; kk < BK; kk++)
        {
            float xa[TM], wb[TN];
            [ForceUnroll] for (int i = 0; i < TM; i++) xa[i] = sX[kk][ty * TM + i];
            [ForceUnroll] for (int j = 0; j < TN; j++) wb[j] = sW[kk][tx * TN + j];
            [ForceUnroll] for (int i = 0; i < TM; i++) [ForceUnroll] for (int j = 0; j < TN; j++) acc[i][j] += xa[i] * wb[j];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [ForceUnroll]
    for (int i = 0; i < TM; i++)
    {
        uint t = t0 + ty * TM + i;
        if (t >= p.T) continue;
        [ForceUnroll]
        for (int j = 0; j < TN; j++)
        {
            uint n = n0 + tx * TN + j;
            if (n < N) GEMM_SPLITK_STORE(t, n, acc[i][j]);
        }
    }
}

#ifdef KERNEL_GEMM_WIDE
// ---------------------------------------------------------------------------------------------
// Wide SIMT GEMM for large f32 grids: 128 tokens x 128 weight rows per workgroup of 256 threads, 8 x 8 outputs per thread
// (two 4-wide strips per axis, 64 apart, so every shared read is a conflict-free float4), K in steps of WBK = 16 through
// two shared buffers: the next step's global loads are in registers while this step's products run, one barrier per step.
// GEMM_SPLITK > 1 as in gemm. Needs K % 8 == 0 (load8 groups).
#define WBM 128
#define WBN 128
#define WBK 16

#if SL_TARGET_METAL
// Scalar tiles in MSL (#2182): the staging stores one value per thread, and neighbouring threads' values share a float4. Stores of
// different components of one threadgroup vector from different threads lose writes on Apple GPUs (docs/notes/metal.md "Threadgroup
// vectors"; every output of the forced kernel was wrong on the M6), so the vector type stays off the shared tiles there.
groupshared float wX[2][WBK][WBM];
groupshared float wW[2][WBK][WBN];
#define WIDE_AT(tile_, r_) tile_[r_]
#define WIDE_GET4(tile_, q_) float4(tile_[(q_) * 4], tile_[(q_) * 4 + 1], tile_[(q_) * 4 + 2], tile_[(q_) * 4 + 3])
#else
groupshared float4 wX[2][WBK][WBM / 4];
groupshared float4 wW[2][WBK][WBN / 4];
#define WIDE_AT(tile_, r_) tile_[(r_) >> 2][(r_) & 3]
#define WIDE_GET4(tile_, q_) tile_[q_]
#endif

#if WFMT == FMT_F32
// f32 weights: thread loads float4 j of the step for tile rows tid / 4 + 64 j, K quad tid % 4: four threads read one row's
// 64 contiguous bytes, so a warp touches 8 rows per load instead of 32.
void wide_fetch(Params p, uint t0, uint n0, uint k0, uint tid, out float xv[8], out float wv[8])
{
    uint q = tid % 4;
    [ForceUnroll]
    for (uint j = 0; j < 2; j++)
    {
        uint r = tid / 4 + 64 * j;
        float4 a = 0, b = 0;
        if (t0 + r < p.T && k0 + q * 4 < K) a = *(float4*)(p.x + uint64_t(t0 + r) * X_STRIDE + k0 + q * 4);
        if (n0 + r < N && k0 + q * 4 < K) b = *(float4*)((float*)p.w + uint64_t(n0 + r) * K + k0 + q * 4);
        xv[j * 4 + 0] = a.x; xv[j * 4 + 1] = a.y; xv[j * 4 + 2] = a.z; xv[j * 4 + 3] = a.w;
        wv[j * 4 + 0] = b.x; wv[j * 4 + 1] = b.y; wv[j * 4 + 2] = b.z; wv[j * 4 + 3] = b.w;
    }
}

void wide_stage(uint buf, uint tid, float xv[8], float wv[8])
{
    uint q = tid % 4;
    [ForceUnroll]
    for (uint j = 0; j < 2; j++)
    {
        uint r = tid / 4 + 64 * j;
        [ForceUnroll] for (uint c = 0; c < 4; c++) { WIDE_AT(wX[buf][q * 4 + c], r) = xv[j * 4 + c]; WIDE_AT(wW[buf][q * 4 + c], r) = wv[j * 4 + c]; }
    }
}
#else
// Other weight formats: thread decodes 8 values (load8 group tid / 128) of tile row tid % 128.
void wide_fetch(Params p, uint t0, uint n0, uint k0, uint tid, out float xv[8], out float wv[8])
{
    uint r = tid % 128, gq = tid / 128;
    uint t = t0 + r;
    [ForceUnroll] for (int i = 0; i < 8; i++) { xv[i] = 0; wv[i] = 0; }
    if (t < p.T && k0 / 8 + gq < K / 8)
    {
        float4* xp = (float4*)(p.x + uint64_t(t) * X_STRIDE + k0 + gq * 8);
        float4 a = xp[0], b = xp[1];
        xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w; xv[4] = b.x; xv[5] = b.y; xv[6] = b.z; xv[7] = b.w;
    }
    if (n0 + r < N && k0 / 8 + gq < K / 8) load8(p.w, ROW_BYTES, n0 + r, k0 / 8 + gq, wv);
}

void wide_stage(uint buf, uint tid, float xv[8], float wv[8])
{
    uint r = tid % 128, gq = tid / 128;
    [ForceUnroll] for (int i = 0; i < 8; i++) { WIDE_AT(wX[buf][gq * 8 + i], r) = xv[i]; WIDE_AT(wW[buf][gq * 8 + i], r) = wv[i]; }
}
#endif

[shader("compute")]
[numthreads(256, 1, 1)]
void gemm_wide(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
    GRID_BIND(p);
    uint tid = ltid.x;
    uint n0 = gid.x * WBN;
    uint t0 = gid.y * WBM;
    uint tx = tid % 16, ty = tid / 16;
#ifndef GEMM_SPLITK
#define GEMM_SPLITK 1
#endif
#if GEMM_SPLITK > 1
    const uint kShare = ((K + WBK - 1) / WBK + GEMM_SPLITK - 1) / GEMM_SPLITK * WBK;
    uint kBegin = gid.z * kShare;
    uint kEnd = min(uint(K), kBegin + kShare);
#if SPLITK_Y0
    float* yb = p.y + uint64_t(gid.z == 0 ? 0 : gid.z - 1) * p.T * N;   // slice 0 stores through p.yout (GEMM_SPLITK_STORE)
#else
    float* yb = p.y + uint64_t(gid.z) * p.T * N;
#endif
    const uint yStride = N;
#else
    uint kBegin = 0;
    uint kEnd = K;
    float* yb = p.y;
    const uint yStride = Y_STRIDE;
#endif
    float acc[8][8];
    [ForceUnroll] for (int i = 0; i < 8; i++) [ForceUnroll] for (int j = 0; j < 8; j++) acc[i][j] = 0;

    float xv[8], wv[8];
    if (kBegin < kEnd)
    {
        wide_fetch(p, t0, n0, kBegin, tid, xv, wv);
        wide_stage(0, tid, xv, wv);
    }
    GroupMemoryBarrierWithGroupSync();
    // Two K steps per iteration so both shared buffers are addressed with constants.
#define WIDE_STEP(CUR)                                                                                       \
    {                                                                                                        \
        bool more = k0 + WBK < kEnd;                                                                         \
        if (more) { wide_fetch(p, t0, n0, k0 + WBK, tid, xv, wv); }                                          \
        [ForceUnroll]                                                                                        \
        for (int kk = 0; kk < WBK; kk++)                                                                     \
        {                                                                                                    \
            float4 a0 = WIDE_GET4(wX[CUR][kk], ty), a1 = WIDE_GET4(wX[CUR][kk], 16 + ty);                    \
            float4 b0 = WIDE_GET4(wW[CUR][kk], tx), b1 = WIDE_GET4(wW[CUR][kk], 16 + tx);                    \
            float a[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };                                 \
            float b[8] = { b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w };                                 \
            [ForceUnroll] for (int i = 0; i < 8; i++) [ForceUnroll] for (int j = 0; j < 8; j++) acc[i][j] += a[i] * b[j]; \
        }                                                                                                    \
        if (more) { wide_stage(1 - CUR, tid, xv, wv); }                                                      \
        GroupMemoryBarrierWithGroupSync();                                                                   \
    }
    for (uint k0 = kBegin; k0 < kEnd; k0 += WBK)
    {
        WIDE_STEP(0)
        k0 += WBK;
        if (k0 >= kEnd)
        {
            break;
        }
        WIDE_STEP(1)
    }
#undef WIDE_STEP

    [ForceUnroll]
    for (int i = 0; i < 8; i++)
    {
        uint t = t0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + i - 4);
        if (t >= p.T) continue;
        [ForceUnroll]
        for (int j = 0; j < 8; j++)
        {
            uint n = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
            if (n < N) GEMM_SPLITK_STORE(t, n, acc[i][j]);
        }
    }
}
#endif

#ifdef KERNEL_GEMM_CM
// ---------------------------------------------------------------------------------------------
// Tensor-core GEMM (VK_KHR_cooperative_matrix, 16x16x16 f16 x f16 + f32). Workgroup = 8 subgroups
// computing a CBM(tokens) x CBN(rows) tile; subgroup (sm, sn) owns a 32x32 block = 2x2 accumulators.
// Per K step of CBK, x (f32) and W (any WFMT, dequantized via load8) are staged into shared memory
// as f16. Requires K % CBK == 0; partial N / T tiles are handled (zero-filled loads, staged stores).
using namespace linalg;
#define CBM 64
#define CBN 128
#define CBK 32
#define SAS (CBK + 8)
#if SL_TARGET_CUDA
#include "cuda_mma.slang"
typealias MatA = CuA16;
typealias MatB = CuB16;
typealias Acc = CuAccF;
#else
typealias MatA = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias MatB = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias Acc = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;
#endif

groupshared half cA[CBM * SAS];
groupshared half cB[CBN * SAS];
groupshared float cC[8 * 256];

[shader("compute")]
[numthreads(256, 1, 1)]
void gemm_cm(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
    GRID_BIND(p);
    uint tid = ltid.x;
    uint sg = tid / 32;
    uint n0 = gid.x * CBN;
    uint t0 = gid.y * CBM;
    uint wm = (sg / 4) * 32;
    uint wn = (sg % 4) * 32;

    Acc acc00 = Acc(0.0), acc01 = Acc(0.0), acc10 = Acc(0.0), acc11 = Acc(0.0);

    for (uint k0 = 0; k0 < K; k0 += CBK)
    {
        // x tile: 64 tokens x 32 = 256 threads x 8 values.
        {
            uint r = tid / 4, q = tid % 4;
            uint t = t0 + r;
            float4 a = 0, b = 0;
            if (t < p.T)
            {
                float4* xp = (float4*)(p.x + uint64_t(t) * X_STRIDE + k0 + q * 8);
                a = xp[0]; b = xp[1];
            }
            uint o = r * SAS + q * 8;
            cA[o + 0] = half(a.x); cA[o + 1] = half(a.y); cA[o + 2] = half(a.z); cA[o + 3] = half(a.w);
            cA[o + 4] = half(b.x); cA[o + 5] = half(b.y); cA[o + 6] = half(b.z); cA[o + 7] = half(b.w);
        }
        // W tile: 128 rows x 32 = 512 groups of 8, two per thread.
        [ForceUnroll]
        for (uint it = 0; it < 2; it++)
        {
            uint idx = tid + it * 256;
            uint r = idx / 4, q = idx % 4;
            float w[8];
            if (N % CBN == 0 || n0 + r < N) load8(p.w, ROW_BYTES, n0 + r, k0 / 8 + q, w);
            else { [ForceUnroll] for (int i = 0; i < 8; i++) w[i] = 0; }
            uint o = r * SAS + q * 8;
            [ForceUnroll] for (int i = 0; i < 8; i++) cB[o + i] = half(w[i]);
        }
        GroupMemoryBarrierWithGroupSync();

        [ForceUnroll]
        for (uint kk = 0; kk < CBK; kk += 16)
        {
            MatA a0 = MatA.Load<CoopMatMatrixLayout.RowMajor>(cA, wm * SAS + kk, SAS);
            MatA a1 = MatA.Load<CoopMatMatrixLayout.RowMajor>(cA, (wm + 16) * SAS + kk, SAS);
            MatB b0 = MatB.Load<CoopMatMatrixLayout.ColumnMajor>(cB, wn * SAS + kk, SAS);
            MatB b1 = MatB.Load<CoopMatMatrixLayout.ColumnMajor>(cB, (wn + 16) * SAS + kk, SAS);
            acc00 = coopMatMulAdd<float, false>(a0, b0, acc00);
            acc01 = coopMatMulAdd<float, false>(a0, b1, acc01);
            acc10 = coopMatMulAdd<float, false>(a1, b0, acc10);
            acc11 = coopMatMulAdd<float, false>(a1, b1, acc11);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (t0 + CBM <= p.T && (N % CBN == 0 || n0 + CBN <= N))
    {
        float* y = p.y + uint64_t(t0 + wm) * Y_STRIDE + n0 + wn;
        acc00.Store<CoopMatMatrixLayout.RowMajor>(y, 0u, Y_STRIDE);
        acc01.Store<CoopMatMatrixLayout.RowMajor>(y + 16, 0u, Y_STRIDE);
        acc10.Store<CoopMatMatrixLayout.RowMajor>(y + 16 * Y_STRIDE, 0u, Y_STRIDE);
        acc11.Store<CoopMatMatrixLayout.RowMajor>(y + 16 * Y_STRIDE + 16, 0u, Y_STRIDE);
        return;
    }
    // Partial token tile: stage each accumulator through shared memory and store guarded.
    [ForceUnroll]
    for (uint f = 0; f < 4; f++)
    {
        Acc c = f == 0 ? acc00 : f == 1 ? acc01 : f == 2 ? acc10 : acc11;
        c.Store<CoopMatMatrixLayout.RowMajor>(cC, sg * 256, 16u);
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll]
        for (uint e = 0; e < 8; e++)
        {
            uint idx = tid + e * 256;
            uint s = idx / 256, w = idx % 256;
            uint t = t0 + (s / 4) * 32 + (f / 2) * 16 + w / 16;
            uint n = n0 + (s % 4) * 32 + (f % 2) * 16 + w % 16;
            if (t < p.T && n < N) p.y[uint64_t(t) * Y_STRIDE + n] = cC[idx];
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
#endif

// 2 of the 4 E2M1 codes in u (bytes 0,1 or 2,3) -> half2 of value * s1 * s2 (gemm_cm2 / gemm_sk's load16h, gemm_sg's NVFP4 staging).
uint fp4_h2(uint u, bool hi, half2 s1, half2 s2)
{
    uint v = hi ? (((u >> 16) & 0xFFu) | ((u >> 8) & 0xFF0000u)) : ((u & 0xFFu) | ((u << 8) & 0xFF0000u));
    return bit_cast<uint>(bit_cast<half2>(((v & 0x00070007u) << 9) | ((v & 0x00080008u) << 12)) * s1 * s2);
}

// 16 consecutive weights of an NVFP4 / NVFP4_GS / NVFP4P / NVFP4P_GS row from K offset 16 g16 as packed halves (lo: first 8): one
// 16-value sub-block, 8 code bytes (value i in the low nibble of byte i, i + 8 in the high one) and its UE4M3 scale, NVFP4_GS times
// the block's f32 global scale (NVFP4P: the planar 128-row groups of common.slang). Shared by gemm_cm2 / gemm_sk (load16h) and the
// tensor-operation staging of gemm_sg (sg_load_w, #1369).
#if defined(WFMT) && (WFMT == FMT_NVFP4 || WFMT == FMT_NVFP4_GS || WFMT == FMT_NVFP4P || WFMT == FMT_NVFP4P_GS)
void nvfp4_load16h(uint8_t* w, uint64_t rowBytes, uint row, uint g16, out uint4 lo, out uint4 hi)
{
#if WFMT == FMT_NVFP4
    addr_t at = uint64_t(rowStart(w, rowBytes, row)) + uint64_t(g16 >> 2) * 36;
    float sc = ue4m3_half(uint(*(uint8_t*)(at + (g16 & 3)))) * 32768.0;
    addr_t codes = at + 4 + 8 * (g16 & 3);
#elif WFMT == FMT_NVFP4_GS
    addr_t at = uint64_t(rowStart(w, rowBytes, row)) + uint64_t(g16 >> 2) * 40;
    float sc = ue4m3_half(uint(*(uint8_t*)(at + 4 + (g16 & 3)))) * asfloat(*(uint*)at) * 32768.0;
    addr_t codes = at + 8 + 8 * (g16 & 3);
#else
    addr_t codes = nvfp4p_codes(w, rowBytes, row) + uint64_t(g16) * 8;
    float sc = ue4m3_half(uint(*(uint8_t*)nvfp4p_scale_at(w, rowBytes, row, g16))) * nvfp4p_g(w, rowBytes, row) * 32768.0;
#endif
    // Doubled E2M1 codes through half bits as MXFP4 (load16h), the block scale split in two factors when it leaves half's range.
    uint c0 = *(uint*)codes;
    uint c1 = *(uint*)(codes + 4);
    uint4 q = uint4(c0 & 0x0F0F0F0Fu, c1 & 0x0F0F0F0Fu, (c0 >> 4) & 0x0F0F0F0Fu, (c1 >> 4) & 0x0F0F0F0Fu);
    half2 s1 = half2(half(min(sc, 32768.0)));
    half2 s2 = half2(half(max(sc / 32768.0, 1.0)));
    lo = uint4(fp4_h2(q.x, false, s1, s2), fp4_h2(q.x, true, s1, s2), fp4_h2(q.y, false, s1, s2), fp4_h2(q.y, true, s1, s2));
    hi = uint4(fp4_h2(q.z, false, s1, s2), fp4_h2(q.z, true, s1, s2), fp4_h2(q.w, false, s1, s2), fp4_h2(q.w, true, s1, s2));
}
#endif

#ifdef KERNEL_GEMM_SG
// ---------------------------------------------------------------------------------------------
// GEMM on 8x8 subgroup matrices (DeviceFeatures.MatrixF16Small: Metal simdgroup_matrix, f16 x f16 + f32). A workgroup computes
// SG_TBM tokens x SG_TBN rows; each SIMD-group owns a 32x32 block = 4x4 accumulators (SG_TBM / 32 x SG_TBN / 32 SIMD-groups). x (f32)
// and W (any WFMT, dequantized via load8; see SG_W16) are staged into shared memory as f16 per K step of 32. Requires K % 32 == 0; partial N / T
// tiles are handled (zero-filled loads, staged stores). GEMM_SPLITK > 1: workgroup z sums only its share of K into partials
// [GEMM_SPLITK][T][N] (see splitk_reduce). X_F16: x is an f16 copy (dense rows of X_STRIDE halves), as a rule the row-ranged one
// (common.slang, f16_range_scale) whose row scales f16_range_unscale (or splitk_reduce with X_RS) undoes after this kernel: converting
// f32 values beyond 65504 here would give infinities (#312).
// The simdgroup-matrix form (#788): 128 x 32 tiles of 4 SIMD-groups stacked over the tokens, so a K step dequantizes 32 weight rows for
// 128 tokens (W staging is the costly part); each 8x8 fragment staged contiguously (SG_LAYOUT 2); two staging buffers with the next
// step's reads issued before and staged after the current step's products (SG_DB), one barrier per step. Against 64 x 128 tiles of 8
// SIMD-groups, padded row-major staging and two barriers per step: 9-12 % faster on the M6 (4.0 -> 4.4 TFLOPS on Llama-3.1-8B's
// Q4_K / Q6_K shapes), every output bit-identical (each output sums its K steps and 8x8 products in the same order for any tile).
// The lowering sets SG_DB=0 on devices without matrix_tensor_ops (#915: on the M1 the second buffer costs ~25 % of the kernel's
// throughput; 128 x 32 tiles with contiguous fragments and one buffer beat both #788's form and the old one there), so SG_DB 1 runs
// only on family-10 GPUs with SHARPLIGHT_GEMM_TM=0.
// Experiments: SHARPLIGHT_GEMM_SG_MACROS=SG_TBM=64,SG_TBN=128,SG_LAYOUT=0,SG_DB=0 is the old form.
using namespace linalg;
#ifndef GEMM_SPLITK
#define GEMM_SPLITK 1
#endif
#ifndef GEMM_TM
#define GEMM_TM 0
#endif
#if GEMM_TM == 1
// The tensor operation reads one row-major staged 64 x 128 tile (SG_LAYOUT 0, no second buffer).
#define SG_TBM 64
#define SG_TBN 128
#define SG_LAYOUT 0
#define SG_DB 0
#elif GEMM_TM == 2
// GEMM_TM 2: 128 tokens x 64 rows on 4 SIMD-groups; only W is staged (row-major), the tensor operation reads x from device memory.
#define SG_TBM 128
// The dual form (two weight matrices) multiplies 128 tokens x 32 rows of each: E4B's gate / up at 2,048 rows 13.0 ms, against 14.1 ms
// for 64 rows of each on 8 SIMD-groups and 19.9 ms on 4 (two sets of 64 accumulators per thread).
#ifndef SG_TM2_BN
#if DUAL
#define SG_TM2_BN 32
#else
#define SG_TM2_BN 64
#endif
#endif
#define SG_TBN SG_TM2_BN
#define SG_LAYOUT 0
#define SG_DB 0
#ifndef SG_TM2_SG
#define SG_TM2_SG 4
#endif
#define SG_THREADS (SG_TM2_SG * 32)
#endif
#ifndef SG_TBM
#define SG_TBM 128
#endif
#ifndef SG_TBN
#define SG_TBN 32
#endif
// Staging layout: 0 = row-major tiles with rows of SGS halves (W fragments load transposed); 2 = each 8x8 fragment contiguous (64
// halves, rows of 8; W row-major, loaded transposed).
#ifndef SG_LAYOUT
#define SG_LAYOUT 2
#endif
#ifndef SG_DB
#define SG_DB 1
#endif
#define SBM SG_TBM
#define SBN SG_TBN
#ifndef SG_TM2_K
#define SG_TM2_K 64
#endif
#ifndef SG_TM2_ORD
#define SG_TM2_ORD 1
#endif
// Token tiles per group of form 2's tile order (see gemm_sg): 2, and 4 for weights of a byte or more per value (#2444: their W tile
// is the larger share of what a tile reads, so more token tiles share one; Q8_0 / bf16 down projections -3 to -5 %, 4-bit ones are
// 3-5 % faster with 2). The split-f16 form of f32 weights (GEMM_SPLIT without SPLIT_W16: x rows of 4K bytes) keeps 2: not measured.
#ifndef SG_TM2_G
#if !SG_TM2_ORD
#define SG_TM2_G 8
#elif defined(ROW_BYTES) && !(GEMM_SPLIT && !SPLIT_W16)
#define SG_TM2_G (uint64_t(ROW_BYTES) >= uint64_t(K) ? 4 : 2)
#else
#define SG_TM2_G 2
#endif
#endif
// SG_ORD (#2444): the same tile order for the forms that stage x (GEMM_TM 1: 64 x 128 tiles; GEMM_TM 0: simdgroup matrices), in groups
// of SG_G token tiles (256 tokens). On for the tensor-operation form 1, which only GPUs with the measured start order run (M6: Qwen3-4B
// ffn_down at 2,048 rows 8.7 -> 7.0 ms). Off for the simdgroup form: what M1-M4 run, whose start order nobody measured (on the M6 its
// launches gain 0-3 %); SHARPLIGHT_GEMM_SG_MACROS=SG_ORD=1 switches it on there.
#ifndef SG_ORD
#if GEMM_TM == 1
#define SG_ORD 1
#else
#define SG_ORD 0
#endif
#endif
#ifndef SG_G
#define SG_G (SBM >= 256 ? 1 : 256 / SBM)
#endif
#if GEMM_TM == 2
#define SBK SG_TM2_K
#else
#define SBK 32
#endif
#define SGS (SBK + 8)
// Block of one SIMD-group in the simdgroup form (GEMM_TM 0): SG_SGM tokens x SG_SGN rows, 32 x 32 (4 x 4 accumulators) by default.
// 16 makes the block smaller with more SIMD-groups per tile (#1260: e.g. SG_TBM=32,SG_TBN=64,SG_SGM=16 is ggml's kernel_mul_mm block,
// 64 weight rows x 32 tokens on 4 SIMD-groups of 32 rows x 16 tokens, 8 accumulators each), for GPUs without dynamic register
// allocation (M1 / M2), where 16 accumulators per thread may cost occupancy. The tensor-operation forms keep 32 x 32.
#if GEMM_TM
#undef SG_SGM
#undef SG_SGN
#endif
#ifndef SG_SGM
#define SG_SGM 32
#endif
#ifndef SG_SGN
#define SG_SGN 32
#endif
#define SG_FM (SG_SGM / 8)
#define SG_FN (SG_SGN / 8)
#define SG_COLS (SBN / SG_SGN)
#ifndef SG_THREADS
#define SG_THREADS (SBM / SG_SGM * SG_COLS * 32)
#endif
// 8-value groups of x and of W per thread and K step (g = tid + i * SG_THREADS: tile row g / 4, K group g % 4).
#define SG_XG (SBM * SBK / 8 / SG_THREADS)
#define SG_WG (SBN * SBK / 8 / SG_THREADS)
#if SBM % 32 != 0 || SBN % 32 != 0 || 128 % SBM != 0 || 128 % SBN != 0 || SG_THREADS > 512 || (SG_LAYOUT != 0 && SG_LAYOUT != 2)
#error gemm_sg tile: SG_TBM and SG_TBN must divide 128 into multiples of 32 (each thread stages whole groups), at most 512 threads
#endif
#if (SG_SGM != 32 && SG_SGM != 16) || (SG_SGN != 32 && SG_SGN != 16) || (SBM * SBK / 8) % SG_THREADS != 0 || (SBN * SBK / 8) % SG_THREADS != 0
#error gemm_sg SIMD-group block: SG_SGM / SG_SGN are 16 or 32, and each thread must stage whole groups of x and of W (SG_XG, SG_WG >= 1)
#endif
typealias SgA = CoopMat<half, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixA>;
typealias SgB = CoopMat<half, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixB>;
typealias SgC = CoopMat<float, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixAccumulator>;

#if SG_LAYOUT == 0
#define SG_ASIZE (SBM * SGS)
#define SG_BSIZE (SBN * SGS)
#define SG_AIDX(r, c) ((r) * SGS + (c))
#define SG_FRAG(r, c) ((r) * SGS + (c))
#define SG_FSTRIDE SGS
#else
#define SG_ASIZE (SBM * SBK)
#define SG_BSIZE (SBN * SBK)
#define SG_AIDX(r, c) ((((r) >> 3) * (SBK / 8) + ((c) >> 3)) * 64 + ((r) & 7) * 8 + ((c) & 7))
#define SG_FRAG(r, c) ((((r) >> 3) * (SBK / 8) + ((c) >> 3)) * 64)
#define SG_FSTRIDE 8
#endif
// GEMM_SPLIT (f32 weights under strict precision, GEMM_TM 2 only; #1318): the split-f16 form of gemm_cm2's GEMM_SPLIT on tensor
// operations. x is split_rows' rows (per row: K hi halves, K lo halves, the f32 inverse row scale; 4K + 16 bytes), W the host-split
// parts (per row K hi halves, then K lo halves; p.ws the row scales). Each K step stages the hi and the lo W tile and runs
// lo·hi, hi·lo, hi·hi as three matmul2d on the f32 accumulators; the store undoes both row scales (and applies MM_EPI without K
// splits). Relative error against float64 at or below the f32 SIMT GEMM's (SplitHalfTensorOpsGemmTests); about 2x its speed on the M6.
// With SPLIT_W16 (f16 / bf16 weights under MatrixPrecision.Full or marked F32Activations; #999) only x is split: W is staged whole
// by sg_load_w (bf16 becomes f16 there, as in gemm_cm2's SPLIT_W16) and each K step runs lo·w, hi·w; the store undoes x's row scale.
// With SPLIT_PARTS 1 (f32 weights under reduced precision, #1457: gemm_cm2's single scaled product) x is split_rows' SPLIT_PARTS 1
// rows (K hi halves, then the inverse row scale; 2K + 16 bytes), W the host's row-scaled hi parts (K halves per row, p.ws the row
// scales), and each K step runs one matmul2d hi·hi. Unlike f32 weights converted to f16 on load, the row scales keep weights far
// below f16's normal range (1e-7) out of its subnormals.
#if GEMM_SPLIT
#if !defined(SPLIT_PARTS)
#define SPLIT_PARTS 3
#endif
#if GEMM_TM != 2 || DUAL || (SPLIT_PARTS != 3 && SPLIT_PARTS != 1) || (SPLIT_PARTS == 1 && SPLIT_W16) || X_BLOCKS || Y_SPLIT || MOE
#error "gemm_sg GEMM_SPLIT is the split-f16 form on GEMM_TM 2 (three products, two with SPLIT_W16, one with SPLIT_PARTS 1; no dual, X_BLOCKS, Y_SPLIT, MOE)"
#endif
#define SG_SPLIT 1
#if SPLIT_W16 || SPLIT_PARTS == 1
#define SG_SPLIT_WLO 0
#else
#define SG_SPLIT_WLO 1
#endif
// Halves per value of a split x row (hi and lo, or hi only with SPLIT_PARTS 1) and the bytes of one row.
#if SPLIT_PARTS == 1
#define SG_SPLIT_XH 1
#else
#define SG_SPLIT_XH 2
#endif
#define SG_SPLIT_ROW (2 * SG_SPLIT_XH * uint64_t(K) + 16)
#else
#define SG_SPLIT 0
#define SG_SPLIT_WLO 0
#endif
#if GEMM_TM == 2
groupshared half sgA[8];
#else
groupshared half sgA[SG_ASIZE * (SG_DB + 1)];
#endif
groupshared half sgB[SG_BSIZE * (SG_DB + 1) * (DUAL + SG_SPLIT_WLO + 1)];
groupshared float sgC[SG_THREADS / 32 * 64];

#if DUAL && (GEMM_TM != 2 || GEMM_SPLITK != 1)
#error "dual gemm_sg needs GEMM_TM 2 without K splits"
#endif
// SPLITK_FUSED (with SPLITK == GEMM_SPLITK > 1; #1436): the partial slices go out with scalar XWG_STORE (per accumulator element on
// GEMM_TM 2, staged through sgC on the simdgroup form; Metal has no XWG_STORE_MATRIX) and the last workgroup of each tile reduces them
// (splitk.slang SPLITK_FINISH: same slice order as splitk_reduce, bit-identical) into p.yout, undoing a row-ranged copy's row scales.
#if SPLITK_FUSED
#if !defined(SPLITK) || SPLITK != GEMM_SPLITK || GEMM_SPLITK < 2 || GEMM_TM == 1 || DUAL || SG_SPLIT || MULTI > 1
#error "fused split-K gemm_sg needs SPLITK == GEMM_SPLITK > 1, GEMM_TM 0 or 2, no DUAL / split-f16 / multi-output form"
#endif
#define SPLITK_STORE(p, s, t, n) { p.yout[uint64_t(t) * Y_STRIDE + (n)] = MM_STORE(s, t, n); }
#ifdef X_RS
#define SPLITK_ROW_SCALE(p, t) f16_range_inverse(*(uint*)(uint64_t(p.x) + X_RS + uint64_t(t) * 4))
#else
#define SPLITK_ROW_SCALE(p, t) 1.0
#endif
#endif
#if GEMM_TM
// GEMM_TM (DeviceFeatures.MatrixTensorOps: Metal 4 mpp::tensor_ops::matmul2d on the M5 / M6 neural accelerators): 64 x 128 tiles of
// 8 SIMD-groups staged row-major in one buffer, split-K as above; each K step's product runs as one matmul2d over the staged threadgroup
// tiles, executed by all 8 SIMD-groups.
// Slang does not model MSL 4 tensors, so the product and the store are prelude functions reached through __intrinsic_asm. The
// destination cooperative tensor lives only inside a step; its elements (SGT_CAP per thread, the same order in every step) are carried in a
// thread array between steps, which Apple's compiler keeps in registers (as fast as a cooperative tensor held across the loop: 12.8 TFLOPS
// on a 512 x 4096 x 4096 f16 GEMM on the M6 against gemm_sg's ~4.4). The pipeline needs Metal language version 4.0 (MetalDevice sets it for
// sources including MetalPerformancePrimitives).
#define SGT_CAP (SBM * SBN / SG_THREADS)
// The template arguments of the prelude calls are SBM, SBN, SBK and SGS (string literals: keep them in step).
#define SGT_PRELUDE R"(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
template <int BM, int BN, int BK, int S>
using sl_tm_op = mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(BM, BN, BK, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), metal::execution_simdgroups<8>>;
template <int BM, int BN, int BK, int S, typename A>
static inline void sl_tm_step(threadgroup half* sA, threadgroup half* sB, thread A& acc)
{
    typedef metal::tensor<threadgroup half, metal::dextents<int32_t, 2>, metal::tensor_inline> T;
    sl_tm_op<BM, BN, BK, S> mm;
    auto tA = T(sA, metal::dextents<int32_t, 2>(BK, BM), metal::array<int, 2>({1, S}));
    auto tB = T(sB, metal::dextents<int32_t, 2>(BK, BN), metal::array<int, 2>({1, S}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (int i = 0; i < c.get_capacity(); i++) c[i] = acc[i];
    mm.run(tA, tB, c);
    for (int i = 0; i < c.get_capacity(); i++) acc[i] = c[i];
}
template <int BM, int BN, int BK, int S, typename A>
static inline void sl_tm_store(thread A& acc, device float* y, int rows, int columns, int stride)
{
    typedef metal::tensor<threadgroup half, metal::dextents<int32_t, 2>, metal::tensor_inline> T;
    sl_tm_op<BM, BN, BK, S> mm;
    auto c = mm.template get_destination_cooperative_tensor<T, T, float>();
    for (int i = 0; i < c.get_capacity(); i++) c[i] = acc[i];
    auto tY = metal::tensor(y, metal::dextents<int32_t, 2>(columns, rows), metal::array<int, 2>({1, stride}));
    c.store(tY);
}
)"
#if GEMM_TM == 2
// GEMM_TM 2: x (f16, rows of xs halves, `tokens` valid rows from x) straight from device memory against the staged W tile(s). The
// prelude templates take the tile (BM tokens x BN rows), the K step BK, the staged row stride S and the SIMD-groups SG; the call strings
// below spell them from SBM, SBN, SBK, SGS and SG_TM2_SG (string literals: keep the cases in step with the macros).
#define SGT2_PRELUDE R"(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
template <int BM, int BN, int BK, int SG>
using sl_tm2_op = mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(BM, BN, BK, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), metal::execution_simdgroups<SG>>;
template <typename XT>
using sl_tm2_x = metal::tensor<device XT, metal::dextents<int32_t, 2>, metal::tensor_inline>;
typedef metal::tensor<threadgroup half, metal::dextents<int32_t, 2>, metal::tensor_inline> sl_tm2_w;
template <int BM, int BN, int BK, int S, int SG, typename XT, typename A>
static inline void sl_tm2_step(device XT* x, int tokens, int xs, threadgroup half* sB, thread A& acc)
{
    sl_tm2_op<BM, BN, BK, SG> mm;
    auto tA = sl_tm2_x<XT>(x, metal::dextents<int32_t, 2>(BK, tokens), metal::array<int, 2>({1, xs}));
    auto tB = sl_tm2_w(sB, metal::dextents<int32_t, 2>(BK, BN), metal::array<int, 2>({1, S}));
    auto c = mm.template get_destination_cooperative_tensor<sl_tm2_x<XT>, sl_tm2_w, float>();
    for (int i = 0; i < c.get_capacity(); i++) c[i] = acc[i];
    mm.run(tA, tB, c);
    for (int i = 0; i < c.get_capacity(); i++) acc[i] = c[i];
}
static inline void sl_tg_store4(threadgroup half* b, int at, float4 v) { *(threadgroup float4*)((threadgroup float*)b + at) = v; }
static inline void sl_tg_store1(threadgroup half* b, int at, float v) { ((threadgroup float*)b)[at] = v; }
static inline float4 sl_tg_load4(threadgroup half* b, int at) { return *(threadgroup float4*)((threadgroup float*)b + at); }
template <int BM, int BN, int BK, int S, int SG, typename XT>
static inline int sl_tm2_at(device XT*, int i)
{
    sl_tm2_op<BM, BN, BK, SG> mm;
    auto c = mm.template get_destination_cooperative_tensor<sl_tm2_x<XT>, sl_tm2_w, float>();
    if (i >= c.get_capacity() || !c.is_valid_element(i)) return -1;
    auto at = c.get_multidimensional_index(i);
    return int(at[1]) * BN + int(at[0]);
}
template <int BM, int BN, int BK, int S, int SG, typename XT, typename A>
static inline void sl_tm2_store(device XT*, thread A& acc, device float* y, int rows, int columns, int stride)
{
    sl_tm2_op<BM, BN, BK, SG> mm;
    auto c = mm.template get_destination_cooperative_tensor<sl_tm2_x<XT>, sl_tm2_w, float>();
    for (int i = 0; i < c.get_capacity(); i++) c[i] = acc[i];
    auto tY = metal::tensor(y, metal::dextents<int32_t, 2>(columns, rows), metal::array<int, 2>({1, stride}));
    c.store(tY);
}
)"
#if SBM == 128 && SBN == 64 && SBK == 64 && SG_TM2_SG == 4
#define SGT2_STEP "sl_tm2_step<128, 64, 64, 72, 4>($0, $1, $2, &(*($3))[$4], *($5))"
#define SGT2_AT "sl_tm2_at<128, 64, 64, 72, 4>($0, $1)"
#define SGT2_STORE "sl_tm2_store<128, 64, 64, 72, 4>($0, $1, $2, $3, $4, $5)"
#elif SBM == 128 && SBN == 64 && SBK == 64 && SG_TM2_SG == 8
#define SGT2_STEP "sl_tm2_step<128, 64, 64, 72, 8>($0, $1, $2, &(*($3))[$4], *($5))"
#define SGT2_AT "sl_tm2_at<128, 64, 64, 72, 8>($0, $1)"
#define SGT2_STORE "sl_tm2_store<128, 64, 64, 72, 8>($0, $1, $2, $3, $4, $5)"
#elif SBM == 128 && SBN == 64 && SBK == 32 && SG_TM2_SG == 4
#define SGT2_STEP "sl_tm2_step<128, 64, 32, 40, 4>($0, $1, $2, &(*($3))[$4], *($5))"
#define SGT2_AT "sl_tm2_at<128, 64, 32, 40, 4>($0, $1)"
#define SGT2_STORE "sl_tm2_store<128, 64, 32, 40, 4>($0, $1, $2, $3, $4, $5)"
#elif SBM == 128 && SBN == 64 && SBK == 32 && SG_TM2_SG == 8
#define SGT2_STEP "sl_tm2_step<128, 64, 32, 40, 8>($0, $1, $2, &(*($3))[$4], *($5))"
#define SGT2_AT "sl_tm2_at<128, 64, 32, 40, 8>($0, $1)"
#define SGT2_STORE "sl_tm2_store<128, 64, 32, 40, 8>($0, $1, $2, $3, $4, $5)"
#elif SBM == 128 && SBN == 32 && SBK == 64 && SG_TM2_SG == 4
#define SGT2_STEP "sl_tm2_step<128, 32, 64, 72, 4>($0, $1, $2, &(*($3))[$4], *($5))"
#define SGT2_AT "sl_tm2_at<128, 32, 64, 72, 4>($0, $1)"
#define SGT2_STORE "sl_tm2_store<128, 32, 64, 72, 4>($0, $1, $2, $3, $4, $5)"
#elif SBM == 128 && SBN == 32 && SBK == 32 && SG_TM2_SG == 4
#define SGT2_STEP "sl_tm2_step<128, 32, 32, 40, 4>($0, $1, $2, &(*($3))[$4], *($5))"
#define SGT2_AT "sl_tm2_at<128, 32, 32, 40, 4>($0, $1)"
#define SGT2_STORE "sl_tm2_store<128, 32, 32, 40, 4>($0, $1, $2, $3, $4, $5)"
#else
// (128 x 32 tiles on 8 SIMD-groups gave NaN outputs: not offered.)
#error "gemm_sg GEMM_TM 2: no prelude call strings for this tile"
#endif
// acc += x (tokens x SBK from device memory) * (the staged W tile from element `at` of b)^T.
#if X_F16 || SG_SPLIT
typealias SgXT = half;
#else
typealias SgXT = float;
#endif
void sg_tm2_step<let NB : int>(SgXT* x, int tokens, int xs, __constref groupshared half[NB] b, int at, inout float acc[SGT_CAP])
{
    __target_switch { case metal: __requirePrelude(SGT2_PRELUDE); __intrinsic_asm SGT2_STEP; }
}
// Tile coordinates of accumulator element i: row * SBN + column, -1 for an element the thread does not hold.
int sg_tm2_at(SgXT* x, int i)
{
    __target_switch { case metal: __requirePrelude(SGT2_PRELUDE); __intrinsic_asm SGT2_AT; }
}
void sg_tm2_store2(SgXT* x, float acc[SGT_CAP], float* y, int rows, int columns, int stride)
{
    __target_switch { case metal: __requirePrelude(SGT2_PRELUDE); __intrinsic_asm SGT2_STORE; }
}
// f32 views of a staged half tile (float index `at`; the store epilogue's staging, #1814).
void sg_tg_store4<let NB : int>(__ref groupshared half[NB] b, int at, float4 v)
{
    __target_switch { case metal: __requirePrelude(SGT2_PRELUDE); __intrinsic_asm "sl_tg_store4(&(*($0))[0], $1, $2)"; }
}
void sg_tg_store1<let NB : int>(__ref groupshared half[NB] b, int at, float v)
{
    __target_switch { case metal: __requirePrelude(SGT2_PRELUDE); __intrinsic_asm "sl_tg_store1(&(*($0))[0], $1, $2)"; }
}
float4 sg_tg_load4<let NB : int>(__constref groupshared half[NB] b, int at)
{
    __target_switch { case metal: __requirePrelude(SGT2_PRELUDE); __intrinsic_asm "sl_tg_load4(&(*($0))[0], $1)"; }
}
#endif
// acc += sgA (64 tokens x 32, row stride SGS) x sgB (128 rows x 32)^T.
void sg_tm_step<let NA : int, let NB : int>(__constref groupshared half[NA] a, __constref groupshared half[NB] b, inout float acc[SGT_CAP])
{
    __target_switch { case metal: __requirePrelude(SGT_PRELUDE); __intrinsic_asm "sl_tm_step<64, 128, 32, 40>(&(*($0))[0], &(*($1))[0], *($2))"; }
}
// y[r * stride + c] = acc for r < rows, c < columns of the 64 x 128 tile.
void sg_tm_store(float acc[SGT_CAP], float* y, int rows, int columns, int stride)
{
    __target_switch { case metal: __requirePrelude(SGT_PRELUDE); __intrinsic_asm "sl_tm_store<64, 128, 32, 40>($0, $1, $2, $3, $4)"; }
}
#endif

// One K step's share of a thread: SG_XG groups of 8 x values (group g = tid + i * SG_THREADS: token g / 4, k group g % 4) and SG_WG of W.
struct SgRegs
{
#if X_F16
    uint4 xv[SG_XG];
#else
    float4 xa[SG_XG], xb[SG_XG];
#endif
    half w[SG_WG][8];
};

void sg_fetch(Params p, uint t0, uint n0, uint k0, uint tid, out SgRegs f)
{
    [ForceUnroll]
    for (uint i = 0; i < SG_XG; i++)
    {
        uint g = tid + i * SG_THREADS;
        uint r = g / 4, q = g % 4;
        uint t = t0 + r;
#if X_F16
        f.xv[i] = 0;
        if (t < p.T) f.xv[i] = *(uint4*)(uint64_t(p.x) + (uint64_t(t) * X_STRIDE + k0 + q * 8) * 2);
#else
        f.xa[i] = 0; f.xb[i] = 0;
        if (t < p.T)
        {
            float4* xp = (float4*)(p.x + uint64_t(t) * X_STRIDE + k0 + q * 8);
            f.xa[i] = xp[0]; f.xb[i] = xp[1];
        }
#endif
    }
    [ForceUnroll]
    for (uint it = 0; it < SG_WG; it++)
    {
        uint g = tid + it * SG_THREADS;
        uint rr = g / 4, qq = g % 4;
        float w[8];
        if (N % SBN == 0 || n0 + rr < N) load8(p.w, ROW_BYTES, n0 + rr, k0 / 8 + qq, w);
        else { [ForceUnroll] for (int i = 0; i < 8; i++) w[i] = 0; }
        [ForceUnroll] for (int i = 0; i < 8; i++) f.w[it][i] = half(w[i]);
    }
}

void sg_stage(uint tid, SgRegs f, uint buf = 0)
{
    uint ao = buf * SG_ASIZE, bo = buf * SG_BSIZE;
    [ForceUnroll]
    for (uint i = 0; i < SG_XG; i++)
    {
        uint g = tid + i * SG_THREADS;
        uint r = g / 4, q = g % 4;
#if X_F16
        uint pw[4] = { f.xv[i].x, f.xv[i].y, f.xv[i].z, f.xv[i].w };
        [ForceUnroll] for (uint pe = 0; pe < 4; pe++) { sgA[ao + SG_AIDX(r, q * 8 + 2 * pe)] = half(f16tof32(pw[pe] & 0xFFFFu)); sgA[ao + SG_AIDX(r, q * 8 + 2 * pe + 1)] = half(f16tof32(pw[pe] >> 16)); }
#else
        float xs[8] = { f.xa[i].x, f.xa[i].y, f.xa[i].z, f.xa[i].w, f.xb[i].x, f.xb[i].y, f.xb[i].z, f.xb[i].w };
        [ForceUnroll] for (int e = 0; e < 8; e++) sgA[ao + SG_AIDX(r, q * 8 + e)] = half(xs[e]);
#endif
    }
    [ForceUnroll]
    for (uint it = 0; it < SG_WG; it++)
    {
        uint g = tid + it * SG_THREADS;
        uint rr = g / 4, qq = g % 4;
        [ForceUnroll] for (int i = 0; i < 8; i++) sgB[bo + SG_AIDX(rr, qq * 8 + i)] = f.w[it][i];
    }
}

// One K step's tiles loaded and staged group by group, nothing held across the groups: the single-buffer form (GEMM_TM, SG_DB 0).
// Same values as sg_fetch + sg_stage; fetching the whole step into SgRegs first cost the GEMM_TM launches ~20 % on the M6 (#909).
void sg_load_stage(Params p, uint t0, uint n0, uint k0, uint tid)
{
    [ForceUnroll]
    for (uint i = 0; i < SG_XG; i++)
    {
        uint g = tid + i * SG_THREADS;
        uint r = g / 4, q = g % 4;
        uint t = t0 + r;
#if X_F16
        uint4 v = 0;
        if (t < p.T) v = *(uint4*)(uint64_t(p.x) + (uint64_t(t) * X_STRIDE + k0 + q * 8) * 2);
        uint pw[4] = { v.x, v.y, v.z, v.w };
        [ForceUnroll] for (uint pe = 0; pe < 4; pe++) { sgA[SG_AIDX(r, q * 8 + 2 * pe)] = half(f16tof32(pw[pe] & 0xFFFFu)); sgA[SG_AIDX(r, q * 8 + 2 * pe + 1)] = half(f16tof32(pw[pe] >> 16)); }
#else
        float4 a = 0, b = 0;
        if (t < p.T)
        {
            float4* xp = (float4*)(p.x + uint64_t(t) * X_STRIDE + k0 + q * 8);
            a = xp[0]; b = xp[1];
        }
        float xs[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        [ForceUnroll] for (int e = 0; e < 8; e++) sgA[SG_AIDX(r, q * 8 + e)] = half(xs[e]);
#endif
    }
    [ForceUnroll]
    for (uint it = 0; it < SG_WG; it++)
    {
        uint g = tid + it * SG_THREADS;
        uint rr = g / 4, qq = g % 4;
        float w[8];
        if (N % SBN == 0 || n0 + rr < N) load8(p.w, ROW_BYTES, n0 + rr, k0 / 8 + qq, w);
        else { [ForceUnroll] for (int i = 0; i < 8; i++) w[i] = 0; }
        [ForceUnroll] for (int i = 0; i < 8; i++) sgB[SG_AIDX(rr, qq * 8 + i)] = half(w[i]);
    }
}

// GEMM_TM 2: stages only W (the tensor operation reads x from device memory).
// SG_W16 (NVFP4 formats, #1369): W is staged 16 values per item from packed halves (nvfp4_load16h, a whole sub-block per call with the
// half-bit E2M1 decode) instead of load8's 8 f32 values converted one by one.
#if defined(WFMT) && (WFMT == FMT_NVFP4 || WFMT == FMT_NVFP4_GS || WFMT == FMT_NVFP4P || WFMT == FMT_NVFP4P_GS) && (SBN * SBK / 16) % SG_THREADS == 0
#define SG_W16 1
#else
#define SG_W16 0
#endif
// Stores 16 packed halves (lo: first 8) at sgB[base ..] (8-value runs contiguous in both staging layouts).
void sg_store16h(uint base, uint4 lo, uint4 hi)
{
    uint wv[8] = { lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w };
    [ForceUnroll]
    for (uint e = 0; e < 8; e++)
    {
        half2 h = bit_cast<half2>(wv[e]);
        uint at = base + (e < 4 ? 2 * e : SG_AIDX(0, 8) - SG_AIDX(0, 0) + 2 * (e - 4));
        sgB[at] = h.x;
        sgB[at + 1] = h.y;
    }
}

void sg_load_w(Params p, uint n0, uint k0, uint tid)
{
#if SG_W16
    [ForceUnroll]
    for (uint it = 0; it < SBN * SBK / 16 / SG_THREADS; it++)
    {
        uint g = tid + it * SG_THREADS;
        uint rr = g / (SBK / 16), qq = g % (SBK / 16);
        uint4 lo = 0, hi = 0;
        if (N % SBN == 0 || n0 + rr < N) nvfp4_load16h(p.w, ROW_BYTES, n0 + rr, k0 / 16 + qq, lo, hi);
        sg_store16h(SG_AIDX(rr, qq * 16), lo, hi);
#if DUAL
        lo = 0;
        hi = 0;
        if (N % SBN == 0 || n0 + rr < N) nvfp4_load16h(p.w2, ROW_BYTES, n0 + rr, k0 / 16 + qq, lo, hi);
        sg_store16h(SG_BSIZE + SG_AIDX(rr, qq * 16), lo, hi);
#endif
    }
#else
    [ForceUnroll]
    for (uint it = 0; it < SG_WG; it++)
    {
        uint g = tid + it * SG_THREADS;
        uint rr = g / (SBK / 8), qq = g % (SBK / 8);
        float w[8];
        if (N % SBN == 0 || n0 + rr < N) load8(p.w, ROW_BYTES, n0 + rr, k0 / 8 + qq, w);
        else { [ForceUnroll] for (int i = 0; i < 8; i++) w[i] = 0; }
        [ForceUnroll] for (int i = 0; i < 8; i++) sgB[SG_AIDX(rr, qq * 8 + i)] = half(w[i]);
#if DUAL
        if (N % SBN == 0 || n0 + rr < N) load8(p.w2, ROW_BYTES, n0 + rr, k0 / 8 + qq, w);
        [ForceUnroll] for (int i = 0; i < 8; i++) sgB[SG_BSIZE + SG_AIDX(rr, qq * 8 + i)] = half(w[i]);
#endif
    }
#endif
}

#if SG_SPLIT && !SPLIT_W16
// GEMM_SPLIT: stages the hi parts of W (sgB) and the lo parts (sgB + SG_BSIZE) of the K step; SPLIT_PARTS 1: the hi parts only
// (rows of K halves).
void sg_load_w_split(Params p, uint n0, uint k0, uint tid)
{
    [ForceUnroll]
    for (uint it = 0; it < SG_WG; it++)
    {
        uint g = tid + it * SG_THREADS;
        uint rr = g / (SBK / 8), qq = g % (SBK / 8);
        uint4 hi = 0, lo = 0;
        if (N % SBN == 0 || n0 + rr < N)
        {
            addr_t a = uint64_t(p.w) + (uint64_t(n0 + rr) * (SG_SPLIT_WLO + 1) * K + k0 + qq * 8) * 2;
            hi = *(uint4*)a;
#if SG_SPLIT_WLO
            lo = *(uint4*)(a + 2 * uint64_t(K));
#endif
        }
        uint hw[4] = { hi.x, hi.y, hi.z, hi.w };
        uint lw[4] = { lo.x, lo.y, lo.z, lo.w };
        [ForceUnroll]
        for (uint e = 0; e < 4; e++)
        {
            half2 h = bit_cast<half2>(hw[e]);
            half2 l = bit_cast<half2>(lw[e]);
            sgB[SG_AIDX(rr, qq * 8 + 2 * e)] = h.x;
            sgB[SG_AIDX(rr, qq * 8 + 2 * e + 1)] = h.y;
#if SG_SPLIT_WLO
            sgB[SG_BSIZE + SG_AIDX(rr, qq * 8 + 2 * e)] = l.x;
            sgB[SG_BSIZE + SG_AIDX(rr, qq * 8 + 2 * e + 1)] = l.y;
#endif
        }
    }
}
#endif

// SG_EPI_STAGED (#1814): the unsplit store epilogue goes through the W staging buffer in passes of SG_ST_ROWS tile rows x 32 columns
// (f32, rows of SG_ST_S floats): each thread writes its destination elements of the pass there, then every thread takes four adjacent
// columns of one row (eight threads per 128-byte row), so the operand loads and the stores cover whole lines, where a SIMD-group's
// runs of four columns (8 rows x 16 columns per access) write 32 bytes of each of 8 rows. On by default with the f16 copy (MM_EPI_F16),
// whose 8-byte runs gain most: ViT-B/16's up projection (bias + GELU + copy) 5-7 % faster on the M6; the bias + residual stores and
// the K / V rows (Y_HALF) measured the same either way (docs/benchmarks/1814.md). SG_EPI_STAGED=0|1 in SHARPLIGHT_GEMM_SG_MACROS forces it.
#ifndef SG_EPI_STAGED
#if MM_EPI_F16
#define SG_EPI_STAGED 1
#else
#define SG_EPI_STAGED 0
#endif
#endif
#define SG_ST_S 36
#if SG_BSIZE * 2 >= 64 * SG_ST_S * 4
#define SG_ST_ROWS 64
#else
#define SG_ST_ROWS 32
#endif
#define SG_EPI_STAGED_ON (SG_EPI_STAGED && GEMM_TM == 2 && N % 4 == 0 && SBN % 32 == 0 && SG_BSIZE * 2 >= 32 * SG_ST_S * 4)
// RES16_IN / RES16_OUT (gemm_sg's unsplit MM_EPI store whose group is the residual Add of #2318; #2427: the bf16 residual stream of
// #1483 on Metal): the residual rows e0 are read / the sum y is written as bf16 words (element (t, n) at 16-bit word t N + n of the
// buffer, rounded to nearest even after the f32 add), the planes the row norm and the next residual store read so. The lowering compiles
// one kernel per row range, so there is no runtime test; e0 and y never overlap with different widths.
#ifndef RES16_IN
#define RES16_IN 0
#endif
#ifndef RES16_OUT
#define RES16_OUT 0
#endif
#if (RES16_IN || RES16_OUT) && (GEMM_TM != 2 || !MM_EPI || MM_EPI_ARGS != 1 || MM_EPI_K0 != 2 || MM_EPI_F16 || Y_HALF || N % 4 != 0 || defined(KERNEL_SPLITK_REDUCE))
#error "RES16_IN / RES16_OUT: gemm_sg's unsplit store with one dense residual operand, no f16 copies, N % 4 == 0"
#endif
#if RES16_OUT
// f32 -> bf16 bits, round to nearest even in integer operations (a NaN keeps its sign and becomes quiet), as state16.slang's out_store.
uint sg_f2bf(float x)
{
    uint b = asuint(x);
    return (b & 0x7FFFFFFFu) > 0x7F800000u ? ((b >> 16) | 0x40u) : ((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
}
#endif
#if GEMM_TM == 2 && MM_EPI && !SG_SPLIT && !DUAL
// gemm_sg's store epilogue (#1757): epilogue operand e for the four outputs (t, n .. n + 3), n % 4 == 0 (mm_epi_arg's kinds).
float4 sg_epi_arg4(float* e, uint kind, uint64_t t, uint n)
{
    return kind == 0 ? float4(e[0]) : kind == 1 ? *(float4*)(e + n) : *(float4*)(e + t * N + n);
}

// One output (t, n) of product s through the store epilogue, with the row-ranged copy's scale undone and the f16 copy (see gemm_sg).
void sg_epi_store(Params p, float* yb, uint yStride, uint t, uint n, float s)
{
#ifdef X_RS
    s *= f16_range_inverse(*(uint*)(uint64_t(p.x) + X_RS + uint64_t(t) * 4));
#endif
    float v = MM_STORE(s, t, n);
#if Y_HALF
    y_half_store(yb, Y_HALF_PTR(p), t, n, v);
    return;
#endif
#if RES16_OUT
    ((uint16_t*)yb)[uint64_t(t) * N + n] = uint16_t(sg_f2bf(v));
    return;
#endif
    float* yr = yb + uint64_t(t) * yStride + n;
#if MM_EPI_F16
    uint h = f32tof16(v);
    *(uint16_t*)(p.yh16 + (uint64_t(t) * N + n) * 2) = uint16_t(h);
#if MM_EPI_F16_RANGE
    if (abs(v) >= 32768.0) InterlockedMax(p.yh16_flags[t], asuint(abs(v)));
#endif
#if MM_EPI_F16 == 2
    if ((h & 0x7FFFu) >= 0x7800u) *yr = v;
#else
    *yr = v;
#endif
#else
    *yr = v;
#endif
}
// The four outputs (t, n .. n + 3) of products s through the store epilogue (n % 4 == 0, n + 3 < N), stored as one float4 / four halves
// with float4 operand loads.
void sg_epi_store4(Params p, float* yb, uint yStride, uint t, uint n, float4 s, float inverse)
{
    float4 a0 = 0, a1 = 0, a2 = 0;
#if MM_EPI_ARGS > 0 && RES16_IN
    uint2 rw = *(uint2*)((uint8_t*)p.e0 + (uint64_t(t) * N + n) * 2);
    a0 = asfloat(uint4(rw.x << 16, rw.x & 0xFFFF0000u, rw.y << 16, rw.y & 0xFFFF0000u));
#elif MM_EPI_ARGS > 0
    a0 = sg_epi_arg4(p.e0, MM_EPI_K0, t, n);
#endif
#if MM_EPI_ARGS > 1
    a1 = sg_epi_arg4(p.e1, MM_EPI_K1, t, n);
#endif
#if MM_EPI_ARGS > 2
    a2 = sg_epi_arg4(p.e2, MM_EPI_K2, t, n);
#endif
    float4 v;
    [ForceUnroll] for (int j = 0; j < 4; j++) v[j] = mm_epi(s[j] * inverse, a0[j], a1[j], a2[j]);
#if RES16_OUT
    *(uint2*)((uint8_t*)yb + (uint64_t(t) * N + n) * 2)
        = uint2(sg_f2bf(v.x) | (sg_f2bf(v.y) << 16), sg_f2bf(v.z) | (sg_f2bf(v.w) << 16));
    return;
#endif
    float* yr = yb + uint64_t(t) * yStride + n;
#if Y_HALF
    // #1797: attention's f16 K / V rows of the columns from Y_HALF_C0 (a multiple of 16, N % 8 == 0: the run lies on one side
    // and its four halves are 8-byte aligned), the f32 values with Y_HALF 1 or below Y_HALF_F32.
    if (n >= Y_HALF_C0)
    {
        *(uint2*)(Y_HALF_PTR(p) + (uint64_t(t) * (N - Y_HALF_C0) + (n - Y_HALF_C0)) * 2)
            = uint2(f32tof16(v.x) | (f32tof16(v.y) << 16), f32tof16(v.z) | (f32tof16(v.w) << 16));
    }
    if (Y_HALF == 1 || n < Y_HALF_F32) *(float4*)yr = v;
#elif MM_EPI_F16
    uint h0 = f32tof16(v.x), h1 = f32tof16(v.y), h2 = f32tof16(v.z), h3 = f32tof16(v.w);
    *(uint2*)(p.yh16 + (uint64_t(t) * N + n) * 2) = uint2(h0 | (h1 << 16), h2 | (h3 << 16));
#if MM_EPI_F16_RANGE
    float big = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
    if (big >= 32768.0) InterlockedMax(p.yh16_flags[t], asuint(big));
#endif
#if MM_EPI_F16 == 2
    if ((h0 & 0x7FFFu) >= 0x7800u) yr[0] = v.x;
    if ((h1 & 0x7FFFu) >= 0x7800u) yr[1] = v.y;
    if ((h2 & 0x7FFFu) >= 0x7800u) yr[2] = v.z;
    if ((h3 & 0x7FFFu) >= 0x7800u) yr[3] = v.w;
#else
    *(float4*)yr = v;
#endif
#else
    *(float4*)yr = v;
#endif
}
#endif
[shader("compute")]
[numthreads(SG_THREADS, 1, 1)]
void gemm_sg(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
    GRID_BIND(p);
    uint tid = ltid.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
#if GEMM_TM == 2
    // Tile order: groups of SG_TM2_G token tiles, the column tiles of a group in turn, its token tiles fastest within each. Running
    // tiles then share x rows and weight rows within a cache-sized set instead of re-reading a token tile's x (2-3 MB at K ~10K) from
    // memory per column tile. The order has to be laid over the order the GPU starts threadgroups in, and the M6 starts them y-fastest
    // (two grid columns at a time, all rows of them; bench/s2435/tg_order.swift), not x-fastest (#2435): SG_TM2_ORD 1 takes
    // gid.x * rows + gid.y as the start index. Until #2435 the index was gid.y * columns + gid.x with groups of 8, which under the
    // real start order ran scattered tiles whose locality depended on the column count (Qwen3-8B's ffn_down [12288→4096] at 2,048
    // rows: 14.0 ms, 11.8 with the start index and groups of 2; [9728→2560] 6.7 → 6.1; groups of 1 / 4 within 2 %, 8 / 16 slower).
    // With K splits (grid depth) the GPU starts all slices of a column pair's tiles, y fastest, then z: the slices of a tile map to the
    // same tile here, and such grids are about as large as what runs at once (~110 threadgroups of 128 threads), so their order does
    // not matter (#2444, benchmarks/2444.md).
    const uint sgGroup = uint(SG_TM2_G);
#if SG_TM2_ORD
    const bool sgStart = true;
#else
    const bool sgStart = false;
#endif
#elif SG_ORD
    const uint sgGroup = uint(SG_G);
    const bool sgStart = true;
#endif
#if GEMM_TM == 2 || SG_ORD
    uint colTiles = (uint(N) + SBN - 1) / SBN, tokTiles = (p.T + SBM - 1) / SBM;
    uint lin = sgStart ? gid.x * tokTiles + gid.y : gid.y * colTiles + gid.x;
    uint grp = lin / (sgGroup * colTiles), rem = lin % (sgGroup * colTiles);
    uint gsize = min(sgGroup, tokTiles - grp * sgGroup);
    uint n0 = (rem / gsize) * SBN;
    uint t0 = (grp * sgGroup + rem % gsize) * SBM;
#else
    uint n0 = gid.x * SBN;
    uint t0 = gid.y * SBM;
#endif
    uint wm = (sg / SG_COLS) * SG_SGM;
    uint wn = (sg % SG_COLS) * SG_SGN;

#if GEMM_TM
    float tacc[SGT_CAP];
    [ForceUnroll] for (int i = 0; i < SGT_CAP; i++) tacc[i] = 0;
#if DUAL
    float tacc2[SGT_CAP];
    [ForceUnroll] for (int i = 0; i < SGT_CAP; i++) tacc2[i] = 0;
#endif
#else
    SgC acc[SG_FM][SG_FN];
    [ForceUnroll] for (int i = 0; i < SG_FM; i++) [ForceUnroll] for (int j = 0; j < SG_FN; j++) acc[i][j] = SgC(0.0);
#endif

#if GEMM_SPLITK > 1
    const uint kShare = ((K + SBK - 1) / SBK + GEMM_SPLITK - 1) / GEMM_SPLITK * SBK;
    uint kBegin = gid.z * kShare;
    uint kEnd = min(uint(K), kBegin + kShare);
    float* yb = p.y + uint64_t(gid.z) * p.T * N;
    const uint yStride = N;
#else
    uint kBegin = 0;
    uint kEnd = K;
    float* yb = p.y;
    const uint yStride = Y_STRIDE;
#endif
#if SG_DB
    SgRegs f;
    if (kBegin < kEnd) sg_fetch(p, t0, n0, kBegin, tid, f);
    // Double-buffered staging: the next step's tiles go into the other buffer after this step's products, one barrier per step.
    if (kBegin < kEnd) sg_stage(tid, f, 0);
    GroupMemoryBarrierWithGroupSync();
    uint cur = 0;
    for (uint k0 = kBegin; k0 < kEnd; k0 += SBK)
    {
        bool more = k0 + SBK < kEnd;
        if (more) sg_fetch(p, t0, n0, k0 + SBK, tid, f);
        [ForceUnroll]
        for (uint kk = 0; kk < SBK; kk += 8)
        {
            SgA a[SG_FM];
            SgB b[SG_FN];
            [ForceUnroll] for (int i = 0; i < SG_FM; i++) a[i] = SgA.Load<CoopMatMatrixLayout.RowMajor>(sgA, cur * SG_ASIZE + SG_FRAG(wm + i * 8, kk), SG_FSTRIDE);
            [ForceUnroll] for (int j = 0; j < SG_FN; j++) b[j] = SgB.Load<CoopMatMatrixLayout.ColumnMajor>(sgB, cur * SG_BSIZE + SG_FRAG(wn + j * 8, kk), SG_FSTRIDE);
            [ForceUnroll] for (int i = 0; i < SG_FM; i++) [ForceUnroll] for (int j = 0; j < SG_FN; j++) acc[i][j] = coopMatMulAdd<float, false>(a[i], b[j], acc[i][j]);
        }
        if (more) sg_stage(tid, f, 1 - cur);
        GroupMemoryBarrierWithGroupSync();
        cur = 1 - cur;
    }
#elif GEMM_TM == 2 && SG_SPLIT
    int tokens = int(min(uint(SBM), p.T - t0));
    SgXT* xt = (SgXT*)(uint64_t(p.x) + uint64_t(t0) * SG_SPLIT_ROW);
#if SPLIT_W16
    for (uint k0 = kBegin; k0 < kEnd; k0 += SBK)
    {
        sg_load_w(p, n0, k0, tid);
        GroupMemoryBarrierWithGroupSync();
        // lo·w, then hi·w: an f16 weight is exact in f16, so two products keep f32 accuracy.
        sg_tm2_step(xt + K + k0, tokens, int(SG_SPLIT_ROW / 2), sgB, 0, tacc);
        sg_tm2_step(xt + k0, tokens, int(SG_SPLIT_ROW / 2), sgB, 0, tacc);
        GroupMemoryBarrierWithGroupSync();
    }
#elif SPLIT_PARTS == 1
    for (uint k0 = kBegin; k0 < kEnd; k0 += SBK)
    {
        sg_load_w_split(p, n0, k0, tid);
        GroupMemoryBarrierWithGroupSync();
        // hi·hi: one product of the row-scaled inputs per multiply-add.
        sg_tm2_step(xt + k0, tokens, int(SG_SPLIT_ROW / 2), sgB, 0, tacc);
        GroupMemoryBarrierWithGroupSync();
    }
#else
    for (uint k0 = kBegin; k0 < kEnd; k0 += SBK)
    {
        sg_load_w_split(p, n0, k0, tid);
        GroupMemoryBarrierWithGroupSync();
        // lo·hi, hi·lo, then hi·hi: three tensor operations on the f32 accumulators (one helper running all three in a destination
        // started from zero and added after the step cost 3x the time: 9.3 against 2.9 ms on [4096→4096] at 512 rows, M6).
        sg_tm2_step(xt + K + k0, tokens, int(SG_SPLIT_ROW / 2), sgB, 0, tacc);
        sg_tm2_step(xt + k0, tokens, int(SG_SPLIT_ROW / 2), sgB, SG_BSIZE, tacc);
        sg_tm2_step(xt + k0, tokens, int(SG_SPLIT_ROW / 2), sgB, 0, tacc);
        GroupMemoryBarrierWithGroupSync();
    }
#endif
#elif GEMM_TM == 2
    int tokens = int(min(uint(SBM), p.T - t0));
    SgXT* xt = (SgXT*)(uint64_t(p.x) + uint64_t(t0) * X_STRIDE * sizeof(SgXT));
    for (uint k0 = kBegin; k0 < kEnd; k0 += SBK)
    {
        sg_load_w(p, n0, k0, tid);
        GroupMemoryBarrierWithGroupSync();
        sg_tm2_step(xt + k0, tokens, int(X_STRIDE), sgB, 0, tacc);
#if DUAL
        sg_tm2_step(xt + k0, tokens, int(X_STRIDE), sgB, SG_BSIZE, tacc2);
#endif
        GroupMemoryBarrierWithGroupSync();
    }
#else
    for (uint k0 = kBegin; k0 < kEnd; k0 += SBK)
    {
        sg_load_stage(p, t0, n0, k0, tid);
        GroupMemoryBarrierWithGroupSync();

#if GEMM_TM
        sg_tm_step(sgA, sgB, tacc);
#else
        [ForceUnroll]
        for (uint kk = 0; kk < SBK; kk += 8)
        {
            SgA a[SG_FM];
            SgB b[SG_FN];
            [ForceUnroll] for (int i = 0; i < SG_FM; i++) a[i] = SgA.Load<CoopMatMatrixLayout.RowMajor>(sgA, SG_FRAG(wm + i * 8, kk), SG_FSTRIDE);
            [ForceUnroll] for (int j = 0; j < SG_FN; j++) b[j] = SgB.Load<CoopMatMatrixLayout.ColumnMajor>(sgB, SG_FRAG(wn + j * 8, kk), SG_FSTRIDE);
            [ForceUnroll] for (int i = 0; i < SG_FM; i++) [ForceUnroll] for (int j = 0; j < SG_FN; j++) acc[i][j] = coopMatMulAdd<float, false>(a[i], b[j], acc[i][j]);
        }
#endif
        GroupMemoryBarrierWithGroupSync();
    }
#endif

#if GEMM_TM == 2 && DUAL
    // The pair's epilogue per element (epi2 of both products), stored as f32 y and with DUAL_Y16 as the f16 copy the next GEMM reads
    // (row-ranged with DUAL_Y16_RANGE: a value from 2^15 on raises its row's flag to the bits of its magnitude, see gemm_cm2).
    [ForceUnroll]
    for (int i = 0; i < SGT_CAP; i++)
    {
        int at = sg_tm2_at(xt, i);
        if (at < 0) continue;
        uint t = t0 + uint(at) / SBN, n = n0 + uint(at) % SBN;
        if (t >= p.T || n >= N) continue;
#ifdef X_RS
        // x is row-ranged: undo the row's scale before the (nonlinear) epilogue, as f16_range_unscale does after a separate GEMM.
        uint rs = *(uint*)(uint64_t(p.x) + X_RS + uint64_t(t) * 4);
        float inv = rs != 0 ? f16_range_inverse(rs) : 1.0;
        float v = rs != 0 ? epi2(tacc[i] * inv, tacc2[i] * inv) : epi2(tacc[i], tacc2[i]);
#else
        float v = epi2(tacc[i], tacc2[i]);
#endif
#if DUAL_Y16
        uint hv = f32tof16(v);
        *(uint16_t*)(p.y16 + (uint64_t(t) * N + n) * 2) = uint16_t(hv);
#if DUAL_Y16_RANGE
        if (abs(v) >= 32768.0) InterlockedMax(p.y16_flags[t], asuint(abs(v)));
#endif
#if DUAL_Y16 == 2
        // #2318: every reader takes the copy, so y keeps only the values whose f16 reaches 2^15 (as MM_EPI_F16 2; f16_range_fixup
        // completes a flagged row from its f16 values and, for those values, from y).
        if ((hv & 0x7FFFu) >= 0x7800u) yb[uint64_t(t) * yStride + n] = v;
#else
        yb[uint64_t(t) * yStride + n] = v;
#endif
#else
        yb[uint64_t(t) * yStride + n] = v;
#endif
    }
#elif GEMM_TM == 2 && SG_SPLIT
    // Undo the row scales of x (split_rows' inverse scale) and of W (1 / p.ws; none with SPLIT_W16) per element; MM_STORE applies the
    // epilogue (none with K splits: the partial slices are reduced by splitk_reduce, which applies it).
    [ForceUnroll]
    for (int i = 0; i < SGT_CAP; i++)
    {
        int at = sg_tm2_at(xt, i);
        if (at < 0) continue;
        uint t = t0 + uint(at) / SBN, n = n0 + uint(at) % SBN;
        if (t >= p.T || n >= N) continue;
        float xr = *(float*)(uint64_t(p.x) + uint64_t(t) * SG_SPLIT_ROW + 2 * SG_SPLIT_XH * uint64_t(K));
#if SPLIT_W16
        yb[uint64_t(t) * yStride + n] = MM_STORE(tacc[i] * xr, t, n);
#else
        yb[uint64_t(t) * yStride + n] = MM_STORE(tacc[i] * xr * (1.0 / p.ws[n]), t, n);
#endif
    }
#elif GEMM_TM == 2 && SPLITK_FUSED
    // Coherent scalar stores of the partial slice (the tensor store is a plain device access), then the tile's reduction.
    [ForceUnroll]
    for (int i = 0; i < SGT_CAP; i++)
    {
        int at = sg_tm2_at(xt, i);
        if (at < 0) continue;
        uint t = t0 + uint(at) / SBN, n = n0 + uint(at) % SBN;
        if (t < p.T && n < N) XWG_STORE(yb + uint64_t(t) * yStride + n, tacc[i]);
    }
    SPLITK_FINISH(p, tid, SG_THREADS, SBM, SBN, gid.y * ((N + SBN - 1) / SBN) + gid.x, t0, n0)
#elif GEMM_TM == 2 && MM_EPI
#if GEMM_SPLITK != 1 || MOE || MULTI > 1
#error "gemm_sg's unsplit store epilogue (MM_EPI on GEMM_TM 2 without GEMM_SPLIT) is the single-matrix form without experts or a K split"
#endif
#if Y_HALF && (MM_EPI_F16 || Y_HALF_C0 % 16 != 0 || N % 8 != 0)
#error "gemm_sg's f16 K / V copy (Y_HALF) takes no MM_EPI_F16 copy and needs Y_HALF_C0 % 16 == 0, N % 8 == 0"
#endif
    // Unsplit with a store epilogue (#1757; f16 / bf16 weights on the M5 / M6 tensor operations, as gemm_cm2's #1707 store): a
    // row-ranged copy's (X_RS) scaled rows undone first (f16_range_unscale does not run after these launches), then the group; with
    // MM_EPI_F16 (#1708) also the f16 copy of the group's output the next f16 GEMM reads (row-ranged with MM_EPI_F16_RANGE: rows
    // reaching 2^15 raise their flag; MM_EPI_F16 2: y keeps only the values whose f16 reaches 2^15). The destination's elements come in
    // runs of four adjacent columns of one row (elements 4j .. 4j + 3 on the M6), stored as one float4 / four halves with float4
    // operand loads; per element where a run is not (sg_epi_store). SG_EPI_STAGED: through the staging buffer (see its macro).
#if SG_EPI_STAGED_ON
    [ForceUnroll]
    for (uint q = 0; q < SBM / SG_ST_ROWS * (SBN / 32); q++)
    {
        uint rb = q / (SBN / 32) * SG_ST_ROWS, cb = q % (SBN / 32) * 32;
        if (q > 0)
        {
            GroupMemoryBarrierWithGroupSync();
        }
        [ForceUnroll]
        for (int i = 0; i < SGT_CAP; i += 4)
        {
            int at = sg_tm2_at(xt, i);
            uint r = uint(at) / SBN - rb, c = uint(at) % SBN - cb;
            if (at >= 0 && r < SG_ST_ROWS && c < 32 && c % 4 == 0 && sg_tm2_at(xt, i + 3) == at + 3)
            {
                sg_tg_store4(sgB, int(r * SG_ST_S + c), float4(tacc[i], tacc[i + 1], tacc[i + 2], tacc[i + 3]));
                continue;
            }
            [ForceUnroll]
            for (int j = 0; j < 4; j++)
            {
                int aj = sg_tm2_at(xt, i + j);
                uint rj = uint(aj) / SBN - rb, cj = uint(aj) % SBN - cb;
                if (aj >= 0 && rj < SG_ST_ROWS && cj < 32) sg_tg_store1(sgB, int(rj * SG_ST_S + cj), tacc[i + j]);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll]
        for (uint u = 0; u < SG_ST_ROWS * 8 / SG_THREADS; u++)
        {
            uint g = tid + u * SG_THREADS;
            uint t = t0 + rb + g / 8, n = n0 + cb + g % 8 * 4;
            if (t >= p.T || n >= N) continue;
#ifdef X_RS
            float inverse = f16_range_inverse(*(uint*)(uint64_t(p.x) + X_RS + uint64_t(t) * 4));
#else
            float inverse = 1.0;
#endif
            sg_epi_store4(p, yb, yStride, t, n, sg_tg_load4(sgB, int(g / 8 * SG_ST_S + g % 8 * 4)), inverse);
        }
    }
#else
    [ForceUnroll]
    for (int i = 0; i < SGT_CAP; i += 4)
    {
        int at = sg_tm2_at(xt, i);
        if (at < 0) continue;
        uint t = t0 + uint(at) / SBN, n = n0 + uint(at) % SBN;
        if (t >= p.T) continue;
#ifdef X_RS
        float inverse = f16_range_inverse(*(uint*)(uint64_t(p.x) + X_RS + uint64_t(t) * 4));
#else
        float inverse = 1.0;
#endif
        if (N % 4 == 0 && n % 4 == 0 && n + 3 < N && sg_tm2_at(xt, i + 3) == at + 3)
        {
            sg_epi_store4(p, yb, yStride, t, n, float4(tacc[i], tacc[i + 1], tacc[i + 2], tacc[i + 3]), inverse);
            continue;
        }
        [ForceUnroll]
        for (int j = 0; j < 4; j++)
        {
            int aj = sg_tm2_at(xt, i + j);
            if (aj < 0) continue;
            uint tj = t0 + uint(aj) / SBN, nj = n0 + uint(aj) % SBN;
            if (tj < p.T && nj < N) sg_epi_store(p, yb, yStride, tj, nj, tacc[i + j]);
        }
    }
#endif
#if SGT_CAP % 4 != 0 || (SG_EPI_STAGED_ON && SG_ST_ROWS * 8 % SG_THREADS != 0)
#error "gemm_sg's store epilogue takes the destination's elements in fours (staged: whole passes per thread)"
#endif
#elif GEMM_TM == 2
    sg_tm2_store2(xt, tacc, yb + uint64_t(t0) * yStride + n0, int(min(uint(SBM), p.T - t0)), int(min(uint(SBN), uint(N) - n0)), int(yStride));
#elif GEMM_TM
    // The tensor store clips the tile to its extents (partial token / row tiles).
    sg_tm_store(tacc, yb + uint64_t(t0) * yStride + n0, int(min(uint(SBM), p.T - t0)), int(min(uint(SBN), uint(N) - n0)), int(yStride));
#else
    // Fused split-K: every tile takes the staged path below (coherent scalar stores) and reaches the reduction.
    if (!SPLITK_FUSED && t0 + SBM <= p.T && (N % SBN == 0 || n0 + SBN <= N))
    {
        float* y = yb + uint64_t(t0 + wm) * yStride + n0 + wn;
        [ForceUnroll] for (int i = 0; i < SG_FM; i++) [ForceUnroll] for (int j = 0; j < SG_FN; j++) acc[i][j].Store<CoopMatMatrixLayout.RowMajor>(y + uint64_t(i * 8) * yStride + j * 8, 0u, yStride);
        return;
    }
    // Partial tile: stage each accumulator through the subgroup's shared slice and store guarded (two values per lane).
    [ForceUnroll]
    for (int i = 0; i < SG_FM; i++)
    {
        [ForceUnroll]
        for (int j = 0; j < SG_FN; j++)
        {
            acc[i][j].Store<CoopMatMatrixLayout.RowMajor>(sgC, sg * 64, 8u);
            GroupMemoryBarrierWithGroupSync();
            [ForceUnroll]
            for (uint e = 0; e < 2; e++)
            {
                uint idx = lane + e * 32;
                uint t = t0 + wm + i * 8 + idx / 8;
                uint n = n0 + wn + j * 8 + idx % 8;
#if SPLITK_FUSED
                if (t < p.T && n < N) XWG_STORE(yb + uint64_t(t) * yStride + n, sgC[sg * 64 + idx]);
#else
                if (t < p.T && n < N) yb[uint64_t(t) * yStride + n] = sgC[sg * 64 + idx];
#endif
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
#if SPLITK_FUSED
    SPLITK_FINISH(p, tid, SG_THREADS, SBM, SBN, gid.y * ((N + SBN - 1) / SBN) + gid.x, t0, n0)
#endif
#endif
}
#endif

#if defined(KERNEL_GEMM_CM2) || defined(KERNEL_GEMM_SK)
// ---------------------------------------------------------------------------------------------
// Large tensor-core GEMM. Workgroup = WARPS_M x WARPS_N subgroups, each owning FRAG_M x FRAG_N 16x16
// accumulators, i.e. a (WARPS_M*FRAG_M*16) tokens x (WARPS_N*FRAG_N*16) rows tile. Shared tiles are
// double buffered; the next K block is prefetched into registers while the current one is multiplied,
// so there is one barrier per K step. Requires K % 32 == 0.
using namespace linalg;
#ifndef WARPS_M
#define WARPS_M 2
#endif
#ifndef WARPS_N
#define WARPS_N 2
#endif
#ifndef FRAG_M
#define FRAG_M 4
#endif
#ifndef FRAG_N
#define FRAG_N 4
#endif
#define GTHREADS (WARPS_M * WARPS_N * 32)
#define GBM (WARPS_M * FRAG_M * 16)
#define GBN (WARPS_N * FRAG_N * 16)
// GBK = 32: double-buffered shared tiles, one barrier per step. GBK = 64: single buffer (fits 48 KB) with twice the
// work between register prefetches, which hides more global-load latency; two barriers per step.
// GEMM_SPLIT (f32 weights): every value is split into f16 hi + lo parts and each product is computed as hi·hi + hi·lo + lo·hi
// (three tensor-core products). Each row of x and of W is first scaled by a power of two that puts its largest magnitude in
// [2^14, 2^15) (split_scale), so neither part over- or underflows f16 and the pair keeps 22-23 significant bits; the
// output undoes both scales. x arrives pre-split by split_rows (per row: K hi halves, K lo halves, the f32 inverse scale);
// W was split the same way on the host (p.w: per row K hi halves, then K lo halves; p.ws: the row scales). The products of each 16-value K slice
// accumulate from zero on the tensor cores and are then added to the f32 accumulators, so the tensor cores' truncating
// accumulation only rounds slice sums. Error against f64 is at or below the f32 SIMT GEMM's. Single buffered (GBK = 32; the
// SPLIT_W16 form also 64).
// SPLIT_W16 (f16 / bf16 weights under MatrixPrecision.Full): an f16 weight is exact in f16, so only x is split and each product is
// hi·w + lo·w (two tensor-core products); W is read in its stored form, without row scales. bf16 weights become f16 when staged,
// as in the single-product GEMM (exact from 2^-17 to f16's largest value).
#ifndef GBK
#define GBK 32
#endif
#ifndef GEMM_SPLIT
#define GEMM_SPLIT 0
#endif
// SPLIT_PARTS = 1 with GEMM_SPLIT (fast matrix precision): the row-scaled hi parts only, one product per multiply-add (11
// significant bits per input, like TF32) accumulated in f32 on the tensor cores; x rows from split_rows with SPLIT_PARTS 1
// (K hi halves, then the inverse scale), W per row K hi halves. Double buffered like the f16 GEMM.
#ifndef SPLIT_PARTS
#define SPLIT_PARTS 3
#endif
#if GEMM_SPLIT && SPLIT_PARTS > 1
#define SPLIT_LO 1
#define SPLIT_HALVES 2
#else
#define SPLIT_LO 0
#define SPLIT_HALVES 1
#endif
// XB_ROW_REF (X_BLOCKS with SPLIT_PARTS 1, #1719): the single product on block-scaled x runs on one reference scale per row, the
// largest of the row's inverse block scales (read once per tile with 16-byte loads). Staging multiplies each 8-value item of a block by its block
// scale over the reference (a power of two <= 1, exact in f16 down to its subnormals), so the MMAs accumulate straight into the
// f32 accumulators and the store multiplies the row's reference back in, as for split_rows' per-row scale. That drops the block
// form's per-block slice sums and their multiply-add into every accumulator element (#1712: up to 6 % of the o projection), at
// split_rows' per-row precision (the reference brings the row's largest values into [2^14, 2^15), so only values more than 2^28
// below them lose bits to f16 subnormals).
// 0: the per-block accumulation (XB_ACC_ADD) of #835.
#ifndef XB_ROW_REF
#if X_BLOCKS && !SPLIT_LO
#define XB_ROW_REF 1
#else
#define XB_ROW_REF 0
#endif
#endif
#if XB_ROW_REF && (!X_BLOCKS || SPLIT_LO)
#error "XB_ROW_REF is the single product (SPLIT_PARTS 1) on block-scaled x (X_BLOCKS)"
#endif
// GNBUF (macro): double-buffer the GBK = 64 tiles too where the shared memory allows it (CUDA's opt-in shared memory).
#ifndef GNBUF
#if GBK == 32 && !SPLIT_LO
#define GNBUF 2
#else
#define GNBUF 1
#endif
#endif
#define GQ (GBK / 8)
// GEMM_X_ALIGN / GEMM_W_ALIGN (macros, 0 or 1): the 16-byte activation / 16-bit weight loads of gemm_cm2 declare their 16-byte
// alignment (LOAD16A) or only the element's (a plain load); quantized weights always declare it. Neither changes a result, only
// the code NVIDIA's Vulkan compiler makes (CUDA C++ loads are the same either way). Measured per format (#160, benchmarks.md
// section 139, RTX PRO 6000): the declared alignment of the activations helps the K-quant tiles a little and slows the f16 / bf16
// ones, that of 16-bit weights helps f16 and slows bf16 [14336 → 4096].
#ifndef GEMM_X_ALIGN
#if WFMT == FMT_Q4_K || WFMT == FMT_Q5_K || WFMT == FMT_Q6_K
#define GEMM_X_ALIGN 1
#else
#define GEMM_X_ALIGN 0
#endif
#endif
#ifndef GEMM_W_ALIGN
#if WFMT == FMT_BF16 && !(MULTI > 1 && (!defined(SPLITK) || SPLITK == 1))
#define GEMM_W_ALIGN 0
#else
#define GEMM_W_ALIGN 1
#endif
#endif
// GEMM_W_BASE: 16-bit weights from one base address per thread instead of one per item (dense GEMMs; the multi-output bf16 tile,
// #202: with the declared alignment 7.8 → 7.3 ms over gpt-oss-20b's 24 layers at 2048 rows, while [4096 → 2880] lost 7 %).
#ifndef GEMM_W_BASE
#if MULTI > 1 && (!defined(SPLITK) || SPLITK == 1) && WFMT == FMT_BF16
#define GEMM_W_BASE 1
#else
#define GEMM_W_BASE 0
#endif
#endif
#if GEMM_X_ALIGN
#define GX_LOAD16(p) LOAD16A(p)
#else
#define GX_LOAD16(p) (*(uint4*)(p))
#endif
#if GEMM_W_ALIGN
#define GW_LOAD16(p) LOAD16A(p)
#else
#define GW_LOAD16(p) (*(uint4*)(p))
#endif
#define GAS (GBK + 8)
#define GA_PER_T (GBM * GBK / 8 / GTHREADS)
// Weights are fetched 16 values per item, or (MXFP4R, when the threads divide the tile evenly) one whole 32-value block per item,
// so that a block's 16 code bytes and its scale are loaded once.
#if WFMT == FMT_MXFP4R && (GBN * GBK / 32) % GTHREADS == 0
#define GW_UNIT 32
#else
#define GW_UNIT 16
#endif
#define GB_PER_T (GBN * GBK / GW_UNIT / GTHREADS)
// Output columns per workgroup.
#if DUAL
#define GBN_OUT (GBN / 2)
#else
#define GBN_OUT GBN
#endif
#if SL_TARGET_CUDA
#include "cuda_mma.slang"
typealias MatA2 = CuA16;
typealias MatB2 = CuB16;
typealias Acc2 = CuAccF;
typealias AccH2 = CuAccH;
#else
typealias MatA2 = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias MatB2 = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias Acc2 = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;
typealias AccH2 = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;
#endif

// GEMM_FRAG8 (with GEMM_SPLIT; DeviceFeatures.MatrixF16Small without MatrixF16: Metal simdgroup_matrix, #263): the split-f16 GEMM on
// 8x8 fragments. Each 16x16 tile of a subgroup is 2 x 2 fragments over K slices of 8; the tiles are staged as half arrays (Slang's
// Metal target cannot load fragments from packed uint4 arrays, see conv_cm's CONV_FRAG8). A K step's products (lo·hi, hi·lo, then
// hi·hi; SPLIT_W16 lo·w, hi·w; SPLIT_PARTS 1 hi·hi) sum from zero in the fragments, and each lane adds its two elements of every
// fragment (simdgroup_matrix::thread_elements, as fm does) to f32 accumulators in its own registers: element-wise fragment arithmetic
// (acc + t) becomes the matrix product on Slang's Metal target, and an f32 simdgroup accumulator carried across K chunks loses ~1e-3
// on the M6 (docs/macos.md). No gC staging, so the 64-token tiles (the largest the lowering gives this form) stay within Metal's
// 32 KiB of threadgroup memory (three-product form: 30 KiB at 64 x 128 with GBK 32).
#ifndef GEMM_FRAG8
#define GEMM_FRAG8 0
#endif
#if GEMM_FRAG8 && (!GEMM_SPLIT || MOE || DUAL || Y_SPLIT || X_BLOCKS || MULTI > 1)
#error "GEMM_FRAG8 is the split-f16 form (GEMM_SPLIT) without experts, dual, multi-output, block-split rows or Y_SPLIT"
#endif
// GEMM_SKIP (gemm_cm2, 0 or 1; #791): the kernel for launches whose last token tile is part-filled. Each subgroup multiplies only its
// fragment rows that hold a row below T (COMPUTE dispatches to an instantiation per count, see there) and the tile's activation rows
// past T are not staged; their stale shared values only reach accumulator rows that are never stored, so every stored output is
// bit-identical to GEMM_SKIP 0, which the launches of whole token tiles take (no dispatch). The single-product f16 form only (not
// GEMM_SPLIT, X_BLOCKS, GEMM_FRAG8 or the expert-grouped tiles).
#ifndef GEMM_SKIP
#define GEMM_SKIP 0
#endif
#if GEMM_SKIP && (GEMM_SPLIT || X_BLOCKS || GEMM_FRAG8 || MOE || DUAL || FRAG_M > 8)
#error "GEMM_SKIP is the single-product f16 gemm_cm2 without experts or dual weights (FRAG_M <= 8)"
#endif
#ifdef KERNEL_GEMM_CM2
#if GEMM_FRAG8
// Tiles of halves (offsets in halves; the staging macros take uint4 indices and write the 8 halves of one).
groupshared half gA[GNBUF * GBM * GAS];
groupshared half gB[GNBUF * GBN * GAS];
#define GSTORE8(arr, i, v) { uint4 gsv = (v); uint gsw[4] = { gsv.x, gsv.y, gsv.z, gsv.w };                \
    [ForceUnroll] for (uint gse = 0; gse < 4; gse++) { half2 gsh = bit_cast<half2>(gsw[gse]); arr[(i) * 8 + 2 * gse] = gsh.x; arr[(i) * 8 + 2 * gse + 1] = gsh.y; } }
#else
// Tiles hold packed halves, 8 per uint4, so staging is one 16-byte store per 8 values (offsets/strides in uint4s).
groupshared uint4 gA[GNBUF * GBM * GAS / 8];
groupshared uint4 gB[GNBUF * GBN * GAS / 8];
#define GSTORE8(arr, i, v) { arr[i] = (v); }
#endif
#if XB_ROW_REF
groupshared float gXR[GBM];   // the reference (largest inverse block) scale of each of the tile's rows (XB_ROW_REF)
#elif X_BLOCKS
groupshared float gXS[GNBUF * (GBK / 32) * GBM];   // the staged steps' inverse block scales of the tile's rows (X_BLOCKS), per buffer and block
#endif
#if SPLIT_LO && GEMM_FRAG8
groupshared half gAl[GBM * GAS];
#if !SPLIT_W16
groupshared half gBl[GBN * GAS];
#endif
#elif SPLIT_LO
groupshared uint4 gAl[GBM * GAS / 8];
#if !SPLIT_W16
groupshared uint4 gBl[GBN * GAS / 8];
#endif
#endif
#if GEMM_FRAG8
typealias G8A = CoopMat<half, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixA>;
typealias G8B = CoopMat<half, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixB>;
typealias G8C = CoopMat<float, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixAccumulator>;
// The two elements lane l holds of an 8x8 simdgroup matrix: row g8_row(l), columns g8_col(l) and g8_col(l) + 1 (attention.slang fm_row / fm_col).
uint g8_row(uint l) { return ((l >> 2) & 4) + ((l >> 1) & 3); }
uint g8_col(uint l) { return ((l >> 2) & 2) * 2 + (l & 1) * 2; }
// thread_elements() returns the matrix's whole storage type (vec<T, 64>) on current Metal compilers; its first two entries are the lane's elements.
float2 g8_get(G8C m)
{
    __target_switch
    {
    case metal: __intrinsic_asm "float2(*reinterpret_cast<thread float2*>(&($0).thread_elements()))";
    }
}
#endif
#endif

uint q8x4_h2(uint u, half2 d, bool hi)
{
    // 2 of the 4 int8 in u (bytes 0,1 or 2,3) -> half2 of q * d
    u ^= 0x80808080u;
    uint v = hi ? (((u >> 16) & 0xFFu) | ((u >> 8) & 0xFF0000u)) : ((u & 0xFFu) | ((u << 8) & 0xFF0000u));
    return bit_cast<uint>((bit_cast<half2>(v | 0x64006400u) - half2(1152.0h, 1152.0h)) * d);
}

// 8 consecutive weights of row `row` from K offset 8g as packed halves.
uint4 load8h(uint8_t* w, uint row, uint g);

// 16 consecutive weights of row `row` from K offset 16g16 as packed halves (lo: first 8).
void load16h(uint8_t* w, uint row, uint g16, out uint4 lo, out uint4 hi)
{
#if WFMT == FMT_Q8_0R
    uint8_t* r = rowStart(w, ROW_BYTES, row);
    uint d16 = uint(*(uint16_t*)(r + (g16 >> 1) * 2));
    half2 d = bit_cast<half2>(d16 * 0x10001u);
    uint4 q = LOAD_U4_ALIGNED(r + ROW_BYTES / 17 + uint64_t(g16) * 16, Q8R_ALIGN);
    lo = uint4(q8x4_h2(q.x, d, false), q8x4_h2(q.x, d, true), q8x4_h2(q.y, d, false), q8x4_h2(q.y, d, true));
    hi = uint4(q8x4_h2(q.z, d, false), q8x4_h2(q.z, d, true), q8x4_h2(q.w, d, false), q8x4_h2(q.w, d, true));
#elif WFMT == FMT_Q4_K || WFMT == FMT_Q5_K
    // One 16-byte load of the 16 codes (144 / 176-byte blocks: 16-byte aligned; the offset is summed before it is added
    // to the pointer, as pointer minus integer miscompiles), then packed-half math: (1024 + q) - 1024
    // is exact, q * scale - min rounds about like the f32 value converted to half (plus the rounding of scale and min).
#if WFMT == FMT_Q4_K
#define KQ_BLOCK 144
#else
#define KQ_BLOCK 176
#endif
    uint8_t* blk = rowStart(w, ROW_BYTES, row) + uint64_t(g16 >> 4) * KQ_BLOCK;
    uint idx = (g16 & 15) * 16, j = idx >> 6, upper = (idx >> 5) & 1, l0 = idx & 31;
    // The block header (f16 d, f16 dmin, 12 scale bytes) as one aligned 16-byte load instead of a word and 2-3 byte loads.
    uint4 head = LOAD16A(blk);
    uint4 q = (LOAD16A(blk + (KQ_BLOCK - 128 + 32 * j + l0)) >> (4 * upper)) & 0x0F0F0F0Fu;
#if WFMT == FMT_Q5_K
    q |= ((LOAD16A(blk + 16 + l0) >> (2 * j + upper)) & 0x01010101u) << 4;
#endif
#undef KQ_BLOCK
    float sc, mn;
    scale_min_k4_words(uint3(head.y, head.z, head.w), 2 * j + upper, sc, mn);
    uint dm = head.x;
    half2 a = half2(half(f16tof32(dm & 0xFFFF) * sc));
    half2 nb = half2(half(-f16tof32(dm >> 16) * mn));
    lo = uint4(codes_h2(q.x, false, 1024.0h, a, nb), codes_h2(q.x, true, 1024.0h, a, nb), codes_h2(q.y, false, 1024.0h, a, nb), codes_h2(q.y, true, 1024.0h, a, nb));
    hi = uint4(codes_h2(q.z, false, 1024.0h, a, nb), codes_h2(q.z, true, 1024.0h, a, nb), codes_h2(q.w, false, 1024.0h, a, nb), codes_h2(q.w, true, 1024.0h, a, nb));
#elif WFMT == FMT_Q6_K
    // 6-bit codes from 16 low-nibble and 16 high-bit bytes (210-byte blocks: 2-byte aligned, so u16 loads);
    // (1024 + q) - 1056 = q - 32 is exact, one rounding for the scaled value besides the scale's own.
    uint8_t* blk = rowStart(w, ROW_BYTES, row) + uint64_t(g16 >> 4) * 210;
    uint idx = (g16 & 15) * 16, n = idx >> 7, qd = (idx & 127) >> 5, l0 = idx & 31;
    uint4 ql = load16_u16(blk + n * 64 + (qd & 1) * 32 + l0);
    uint4 qh = load16_u16(blk + 128 + n * 32 + l0);
    uint4 q = ((ql >> ((qd >> 1) * 4)) & 0x0F0F0F0Fu) | (((qh >> (2 * qd)) & 0x03030303u) << 4);
    float d = h2f(*(uint16_t*)(blk + 208));
    half2 s = half2(half(d * float(int(uint(blk[192 + n * 8 + (l0 >> 4) + 2 * qd]) << 24) >> 24)));
    half2 z = half2(0.0h, 0.0h);
    lo = uint4(codes_h2(q.x, false, 1056.0h, s, z), codes_h2(q.x, true, 1056.0h, s, z), codes_h2(q.y, false, 1056.0h, s, z), codes_h2(q.y, true, 1056.0h, s, z));
    hi = uint4(codes_h2(q.z, false, 1056.0h, s, z), codes_h2(q.z, true, 1056.0h, s, z), codes_h2(q.w, false, 1056.0h, s, z), codes_h2(q.w, true, 1056.0h, s, z));
#elif WFMT == FMT_Q8_0
    // 34-byte blocks { f16 d; i8 qs[32] }, 2-byte aligned: word loads, then the int8 -> half trick of Q8_0R.
    addr_t at = uint64_t(rowStart(w, ROW_BYTES, row)) + uint64_t(g16 >> 1) * 34;
    half2 d = bit_cast<half2>(uint(*(uint16_t*)at) * 0x10001u);
    uint4 q = load16_any(at + (2 + 16 * (g16 & 1)));
    lo = uint4(q8x4_h2(q.x, d, false), q8x4_h2(q.x, d, true), q8x4_h2(q.y, d, false), q8x4_h2(q.y, d, true));
    hi = uint4(q8x4_h2(q.z, d, false), q8x4_h2(q.z, d, true), q8x4_h2(q.w, d, false), q8x4_h2(q.w, d, true));
#elif WFMT == FMT_Q4_0 || WFMT == FMT_Q5_0
    // Q4_0 { f16 d; u8 qs[16] } (18 bytes), Q5_0 { f16 d; u32 qh; u8 qs[16] } (22 bytes): values 0..15 are the low nibbles
    // of qs, 16..31 the high ones (Q5_0: bit 4 of value i is bit i of qh). (1024 + q) - offset is exact, * d rounds once.
#if WFMT == FMT_Q4_0
    addr_t at = uint64_t(rowStart(w, ROW_BYTES, row)) + uint64_t(g16 >> 1) * 18;
    uint4 q = (load16_any(at + 2) >> (4 * (g16 & 1))) & 0x0F0F0F0Fu;
    half offset = 1032.0h;
#else
    addr_t at = uint64_t(rowStart(w, ROW_BYTES, row)) + uint64_t(g16 >> 1) * 22;
    uint4 q = (load16_any(at + 6) >> (4 * (g16 & 1))) & 0x0F0F0F0Fu;
    uint qh = uint(*(uint16_t*)(at + (2 + 2 * (g16 & 1))));
    // Bit j of each nibble group goes to bit 4 of byte j (the four shifted copies of the nibble do not overlap).
    q |= ((uint4(qh, qh >> 4, qh >> 8, qh >> 12) & 0xFu) * 0x00204081u & 0x01010101u) << 4;
    half offset = 1040.0h;
#endif
    half2 d = bit_cast<half2>(uint(*(uint16_t*)at) * 0x10001u);
    half2 z = half2(0.0h, 0.0h);
    lo = uint4(codes_h2(q.x, false, offset, d, z), codes_h2(q.x, true, offset, d, z), codes_h2(q.y, false, offset, d, z), codes_h2(q.y, true, offset, d, z));
    hi = uint4(codes_h2(q.z, false, offset, d, z), codes_h2(q.z, true, offset, d, z), codes_h2(q.w, false, offset, d, z), codes_h2(q.w, true, offset, d, z));
#elif WFMT == FMT_Q4Z_G32C
    // Q4Z_G32 in the compact 148-byte blocks (quant_group.slang): the same codes, d and 1024 + z, so the same values bit for bit.
    addr_t at = uint64_t(rowStart(w, ROW_BYTES, row)) + uint64_t(g16 >> 4) * 148;
    uint i = (g16 >> 1) & 7;
    uint4 q = (load16_any(at + q4zc_codes_offset(i)) >> (4 * (g16 & 1))) & 0x0F0F0F0Fu;
    half2 d = bit_cast<half2>(uint(*(uint16_t*)(at + 64 + 2 * i)) * 0x10001u);
    half offset = bit_cast<half2>(0x6400u | q4zc_zero(at, i)).x;
    half2 z = half2(0.0h, 0.0h);
    lo = uint4(codes_h2(q.x, false, offset, d, z), codes_h2(q.x, true, offset, d, z), codes_h2(q.y, false, offset, d, z), codes_h2(q.y, true, offset, d, z));
    hi = uint4(codes_h2(q.z, false, offset, d, z), codes_h2(q.z, true, offset, d, z), codes_h2(q.w, false, offset, d, z), codes_h2(q.w, true, offset, d, z));
#elif WFMT == FMT_Q4Z_G32 || WFMT == FMT_Q4Z_G128
    // { f16 d; f16 z; u8 qs[16 * runs] } (quant_group.slang), each 32-value run laid out like Q4_0. The zero point is an
    // integer, so 1024 + z is exact in half and (1024 + q) - (1024 + z) = q - z is exact: one rounding, at * d.
#if WFMT == FMT_Q4Z_G32
    addr_t at = uint64_t(rowStart(w, ROW_BYTES, row)) + uint64_t(g16 >> 1) * 20;
    uint4 q = (load16_any(at + 4) >> (4 * (g16 & 1))) & 0x0F0F0F0Fu;
#else
    addr_t at = uint64_t(rowStart(w, ROW_BYTES, row)) + uint64_t(g16 >> 3) * 68;
    uint4 q = (load16_any(at + 4 + ((g16 >> 1) & 3) * 16) >> (4 * (g16 & 1))) & 0x0F0F0F0Fu;
#endif
    uint dz = *(uint*)at;
    half2 d = bit_cast<half2>((dz & 0xFFFFu) * 0x10001u);
    half offset = 1024.0h + bit_cast<half2>(dz).y;
    half2 z = half2(0.0h, 0.0h);
    lo = uint4(codes_h2(q.x, false, offset, d, z), codes_h2(q.x, true, offset, d, z), codes_h2(q.y, false, offset, d, z), codes_h2(q.y, true, offset, d, z));
    hi = uint4(codes_h2(q.z, false, offset, d, z), codes_h2(q.z, true, offset, d, z), codes_h2(q.w, false, offset, d, z), codes_h2(q.w, true, offset, d, z));
#elif WFMT == FMT_NVFP4 || WFMT == FMT_NVFP4_GS || WFMT == FMT_NVFP4P || WFMT == FMT_NVFP4P_GS
    nvfp4_load16h(w, ROW_BYTES, row, g16, lo, hi);
#elif WFMT == FMT_MXFP4R
    // As MXFP4 below, from the aligned split layout (common.slang): one aligned 16-byte load holds both nibble halves of the block.
    uint4 q = (LOAD16A(mxfp4r_codes(w, ROW_BYTES, row) + uint64_t(g16 >> 1) * 16) >> (4 * (g16 & 1))) & 0x0F0F0F0Fu;
    float s = e8m0_half(mxfp4r_scale(w, ROW_BYTES, row, g16 >> 1)) * 32768.0;
    half2 s1 = half2(half(min(s, 32768.0)));
    half2 s2 = half2(half(max(s / 32768.0, 1.0)));
    lo = uint4(fp4_h2(q.x, false, s1, s2), fp4_h2(q.x, true, s1, s2), fp4_h2(q.y, false, s1, s2), fp4_h2(q.y, true, s1, s2));
    hi = uint4(fp4_h2(q.z, false, s1, s2), fp4_h2(q.z, true, s1, s2), fp4_h2(q.w, false, s1, s2), fp4_h2(q.w, true, s1, s2));
#elif WFMT == FMT_MXFP4
    // 16 E2M1 codes (the low or high nibbles of one 17-byte block). A code's
    // 3 magnitude bits at half bits 9..11 and its sign at bit 15 make the half code * 2^-14 (subnormals included), so
    // one multiply by 2^14 * the block scale (a power of two, split in two factors when it exceeds half's range) rounds once.
    addr_t at = uint64_t(rowStart(w, ROW_BYTES, row)) + uint64_t(g16 >> 1) * 17;
    uint4 q = (load16_any(at + 1) >> (4 * (g16 & 1))) & 0x0F0F0F0Fu;
    float s = e8m0_half(uint(*(uint8_t*)at)) * 32768.0;   // e8m0_half pairs with the doubled codes 0..12
    half2 s1 = half2(half(min(s, 32768.0)));
    half2 s2 = half2(half(max(s / 32768.0, 1.0)));
    lo = uint4(fp4_h2(q.x, false, s1, s2), fp4_h2(q.x, true, s1, s2), fp4_h2(q.y, false, s1, s2), fp4_h2(q.y, true, s1, s2));
    hi = uint4(fp4_h2(q.z, false, s1, s2), fp4_h2(q.z, true, s1, s2), fp4_h2(q.w, false, s1, s2), fp4_h2(q.w, true, s1, s2));
#elif defined(WFMT_FP8)
    load16h_fp8(w, ROW_BYTES, row, g16, lo, hi);
#elif WFMT == FMT_F16
    uint4* p16 = (uint4*)(rowStart(w, ROW_BYTES, row) + uint64_t(g16) * 32);
    lo = GW_LOAD16(p16);
    hi = GW_LOAD16(p16 + 1);
#else
    lo = load8h(w, row, g16 * 2);
    hi = load8h(w, row, g16 * 2 + 1);
#endif
}

uint4 load8h(uint8_t* w, uint row, uint g)
{
#if WFMT == FMT_Q8_0R
    // int8 -> f16 via the 0x6400 exponent trick (1024 + (q + 128)), then (h - 1152) * d: both steps exact but the
    // last, which rounds once, exactly like converting the f32 product d * q to half.
    uint8_t* r = rowStart(w, ROW_BYTES, row);
    uint d16 = uint(*(uint16_t*)(r + (g >> 2) * 2));
    half2 d = bit_cast<half2>(d16 * 0x10001u);
    uint2 q = LOAD_U2_ALIGNED(r + ROW_BYTES / 17 + uint64_t(g) * 8, Q8R_ALIGN);
    half2 off = half2(1152.0h, 1152.0h);
    uint4 o;
    uint u = q.x ^ 0x80808080u;
    o.x = bit_cast<uint>((bit_cast<half2>((u & 0xFFu) | ((u << 8) & 0xFF0000u) | 0x64006400u) - off) * d);
    o.y = bit_cast<uint>((bit_cast<half2>(((u >> 16) & 0xFFu) | ((u >> 8) & 0xFF0000u) | 0x64006400u) - off) * d);
    u = q.y ^ 0x80808080u;
    o.z = bit_cast<uint>((bit_cast<half2>((u & 0xFFu) | ((u << 8) & 0xFF0000u) | 0x64006400u) - off) * d);
    o.w = bit_cast<uint>((bit_cast<half2>(((u >> 16) & 0xFFu) | ((u >> 8) & 0xFF0000u) | 0x64006400u) - off) * d);
    return o;
#elif defined(WFMT_FP8)
    return load8h_fp8(w, ROW_BYTES, row, g);
#else
    float v[8];
    load8(w, ROW_BYTES, row, g, v);
    return uint4(f32tof16(v[0]) | (f32tof16(v[1]) << 16), f32tof16(v[2]) | (f32tof16(v[3]) << 16),
                 f32tof16(v[4]) | (f32tof16(v[5]) << 16), f32tof16(v[6]) | (f32tof16(v[7]) << 16));
#endif
}
// 8 bf16 values (packed pairs) as packed halves, the conversion of load8h.
uint4 bf16x8_h(uint4 u)
{
    return uint4(f32tof16(asfloat(u.x << 16)) | (f32tof16(asfloat(u.x & 0xFFFF0000u)) << 16),
                 f32tof16(asfloat(u.y << 16)) | (f32tof16(asfloat(u.y & 0xFFFF0000u)) << 16),
                 f32tof16(asfloat(u.z << 16)) | (f32tof16(asfloat(u.z & 0xFFFF0000u)) << 16),
                 f32tof16(asfloat(u.w << 16)) | (f32tof16(asfloat(u.w & 0xFFFF0000u)) << 16));
}

// Raw weight fetches of gemm_cm2. FETCH only issues the loads of a unit (GW_UNIT weights of one row) into GW_RAW registers;
// the unit is decoded to packed halves when it is staged, after the MMAs of the current step, so the loads stay in flight
// during the MMAs instead of stalling the warp at the decode. The row's base addresses are computed once (WRow). The decode
// is the arithmetic of load16h, so the staged halves are identical. Formats without a raw unit decode at fetch (load16h):
// for the K-quants and Q8_0 the raw units (9-13 registers per 16 values) measured no faster than decoding at fetch.
struct WRow { addr_t a; addr_t b; };
#if GW_UNIT == 32
// MXFP4R: one block per unit, [16 code bytes][scale byte].
#define GW_RAW 5
WRow wrow(uint8_t* w, uint row)
{
    WRow r;
    r.a = mxfp4r_codes(w, ROW_BYTES, row);
    r.b = uint64_t(w) + uint64_t(row >> 4) * 16 * ROW_BYTES + 256 * (ROW_BYTES / 17) + (row & 15);
    return r;
}
void wload(WRow r, uint g32, out uint raw[GW_RAW])
{
    uint4 c = LOAD16A(r.a + uint64_t(g32) * 16);
    raw[0] = c.x; raw[1] = c.y; raw[2] = c.z; raw[3] = c.w;
    raw[4] = uint(*(uint8_t*)(r.b + uint64_t(g32) * 16));
}
void wdecode(uint raw[GW_RAW], out uint4 o[4])
{
    uint4 c = uint4(raw[0], raw[1], raw[2], raw[3]);
    float s = e8m0_half(raw[4]) * 32768.0;
    half2 s1 = half2(half(min(s, 32768.0)));
    half2 s2 = half2(half(max(s / 32768.0, 1.0)));
    [ForceUnroll]
    for (uint h = 0; h < 2; h++)
    {
        uint4 q = (c >> (4 * h)) & 0x0F0F0F0Fu;
        o[2 * h] = uint4(fp4_h2(q.x, false, s1, s2), fp4_h2(q.x, true, s1, s2), fp4_h2(q.y, false, s1, s2), fp4_h2(q.y, true, s1, s2));
        o[2 * h + 1] = uint4(fp4_h2(q.z, false, s1, s2), fp4_h2(q.z, true, s1, s2), fp4_h2(q.w, false, s1, s2), fp4_h2(q.w, true, s1, s2));
    }
}
#endif

#ifdef KERNEL_GEMM_CM2
#if !GEMM_FRAG8
groupshared float gC[WARPS_M * WARPS_N * 256];
#endif
#if MOE
groupshared uint gItem[GBM];
#endif
#if MOE_RANGED
groupshared float gRowInverse[GBM];
#endif

#if SPLITK_FUSED
#if MOE || DUAL || GEMM_SPLIT || !defined(SPLITK) || SPLITK < 2 || (MULTI > 1 && MM_EPI)
#error "the fused split-K reduction of gemm_cm2 needs SPLITK > 1, no MOE / DUAL / GEMM_SPLIT, and MULTI without MM_EPI"
#endif
#if MULTI > 1
#define SPLITK_STORE(p, s, t, n) MULTI_STORE(p, s, t, n)
#else
#define SPLITK_STORE(p, s, t, n) { p.yout[uint64_t(t) * Y_STRIDE + (n)] = MM_STORE(s, t, n); }
#endif
#ifdef X_RS
#define SPLITK_ROW_SCALE(p, t) f16_range_inverse(*(uint*)(uint64_t(p.x) + X_RS + uint64_t(t) * 4))
#else
#define SPLITK_ROW_SCALE(p, t) 1.0
#endif
#endif

[shader("compute")]
[numthreads(GTHREADS, 1, 1)]
void gemm_cm2(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
    GRID_BIND(p);
    uint tid = ltid.x;
    uint sg = tid / 32, lane = tid % 32;
    // GEMM_GROUP: grouped tile order (common.slang) for launches without K splits.
#if DUAL && (GEMM_SPLIT || MM_EPI || !X_F16 || FRAG_N % 2 != 0 || (defined(SPLITK) && SPLITK != 1 && (MOE || DUAL_Y16 || SPLITK_FUSED)) || (MOE && (!X_SORTED || DUAL_Y16)))
#error "the dual gemm_cm2 needs f16 activations, an even FRAG_N and a K split only as two partial sets (no MOE / f16 copy; with MOE: expert-sorted rows, no f16 copy)"
#endif
#if DUAL && !MOE && defined(X_RS) && !(GEMM_SLICES > 1 || DUAL_STAGED || (defined(SPLITK) && SPLITK > 1))
#error "the dual gemm_cm2 undoes a row-ranged copy's row scales only in its staged store (GEMM_SLICES, DUAL_STAGED) or in splitk_reduce_dual"
#endif
#if !MOE && defined(GEMM_GROUP) && (!defined(SPLITK) || SPLITK == 1)
    gid.xy = grouped_tile(gid.xy, (N + GBN_OUT - 1) / GBN_OUT, (p.T + GBM - 1) / GBM, GEMM_GROUP);
#endif
#if MOE && MOE_TILE_MAJOR
    gid.xy = gid.yx;   // expert tiles along gid.x (see gemm_sk)
#endif
    uint n0 = gid.x * GBN_OUT;
#if MOE
    // The tile's expert and items; t indexes the tile's rows (0 .. rows - 1) instead of tokens.
    uint tile = gid.y;
    if (tile >= p.scratch[0]) return;
    uint expert = p.scratch[1 + 3 * tile], rowOff = p.scratch[2 + 3 * tile];
    uint tileRows = p.scratch[3 + 3 * tile];
#ifdef MOE_MIN_ROWS
    if (tileRows < MOE_MIN_ROWS) return;   // left to the half-height launch (MOE_MAX_ROWS)
#endif
#ifdef MOE_MAX_ROWS
    if (tileRows > MOE_MAX_ROWS) return;
#endif
    uint8_t* wbase = rowStart(p.w, EXPERT_BYTES, expert);
#if DUAL
    uint8_t* wbase2 = rowStart(p.w2, EXPERT_BYTES, expert);
#endif
    for (uint r = tid; r < GBM; r += GTHREADS) gItem[r] = r < tileRows ? p.scratch[1 + 3 * MAXTILES + rowOff + r] : 0xFFFFFFFFu;
#if MOE_RANGED
    for (uint r = tid; r < GBM; r += GTHREADS) gRowInverse[r] = r < tileRows ? f16_range_inverse(*(uint*)(uint64_t(p.x) + X_RS + uint64_t(rowOff + r) * 4)) : 1.0;
#endif
    GroupMemoryBarrierWithGroupSync();
    uint t0 = 0;
#if X_SORTED
    #define ROW_OF(t) (rowOff + (t))
#else
    #define ROW_OF(t) (PER_SLOT ? gItem[t] : gItem[t] / S)
#endif
    #define ROWS_LIVE tileRows
#else
    uint t0 = gid.y * GBM;
#if MULTI > 1
    uint8_t* wbase = MULTI_WBASE(p, n0);
#else
    uint8_t* wbase = p.w;
#endif
#if DUAL
    uint8_t* wbase2 = p.w2;
#endif
    #define ROW_OF(t) (t)
    #define ROWS_LIVE p.T
#endif
    uint wm = (sg / WARPS_N) * (FRAG_M * 16);
    uint wn = (sg % WARPS_N) * (FRAG_N * 16);
#if GEMM_SKIP
    // Fragment row i of warp row wmi holds tile rows GEMM_ROW(i): interleaved over the warp rows, so that a part-filled tile spreads its
    // live fragments over all of them (as gemm_mmq_native.cu's MQN_FROW). fragLive: the subgroup's fragment rows holding a row below T
    // (warp-uniform; FRAG_M in every tile but the batch's last; a prefix of i, so COMPUTE runs the first fragLive).
    uint wmi = sg / WARPS_N;
    #define GEMM_ROW(i) ((uint(i) * WARPS_M + wmi) * 16)
    int liveFrags = int((min(uint(GBM), ROWS_LIVE - t0) + 15) / 16) - int(wmi);
    uint fragLive = liveFrags <= 0 ? 0u : min(uint(liveFrags + WARPS_M - 1) / WARPS_M, uint(FRAG_M));
#else
    #define GEMM_ROW(i) (wm + uint(i) * 16)
#endif
#ifndef SPLITK
#define SPLITK 1
#endif
    // SPLITK > 1: gid.z owns a K range and writes partial sums to slice gid.z of p.y ([SPLITK][T][N]).
#if SPLITK > 1
    const uint KS = ((K / GBK + SPLITK - 1) / SPLITK) * GBK;
    uint kBeg = gid.z * KS, kEnd = min(uint(K), kBeg + KS);
    float* yb = p.y + uint64_t(gid.z) * p.T * N;
#else
    uint kBeg = 0, kEnd = K;
    float* yb = p.y;
#endif
    // GEMM_SLICES > 1 (batch-invariant serving, #1484; with SPLITK 1): the arithmetic of a SPLITK = GEMM_SLICES launch and its
    // splitk_reduce inside one workgroup. Each of the GEMM_SLICES K slices (the split-K slices: KS values, the last ones possibly short
    // or empty) runs its MMAs from zeroed accumulators as split-K's slice z does; the slice sums are then added to an f32 running total in
    // slice order (total = ((0 + p0) + p1) + ...), exactly splitk_reduce's sum, and the store applies the reduction's row scale (X_RS)
    // and MM_STORE (epilogue). So rows come out bit-identical to the split-K launch without the partials' round trip through scratch.
#ifndef GEMM_SLICES
#define GEMM_SLICES 1
#endif
#if GEMM_SLICES > 1
#if SPLITK > 1 || SPLITK_FUSED || GEMM_SPLIT || GEMM_FRAG8 || MOE || (DUAL && DUAL_Y16) || MULTI > 1 || Y_SPLIT || X_BLOCKS
#error "GEMM_SLICES is the single-matrix or dual (#1584, no f16 copy) f16 / decoded-weight gemm_cm2 without split-K, split-f16, expert or multi-output forms"
#endif
    const uint KS = ((K / GBK + GEMM_SLICES - 1) / GEMM_SLICES) * GBK;
#endif

#if MM_EPI_DIRECT && !(MM_EPI && !SPLITK_FUSED && !GEMM_SPLIT && !GEMM_FRAG8 && !MOE && !DUAL && MULTI <= 1 && GEMM_SLICES <= 1)
#error "MM_EPI_DIRECT is gemm_cm2's unsplit MM_EPI store (no split-f16, 8x8 fragments, K split, experts, dual, multi-output or slices)"
#endif
#if (Y_SPLIT || (X_BLOCKS && !XB_ROW_REF) || MM_EPI_DIRECT) && !SL_TARGET_CUDA
    // ACC_PROBE (#834): Y_SPLIT's store, MM_EPI_DIRECT's store (#1745) and X_BLOCKS' block scales address accumulator elements by the mma register layout
    // (DeviceFeatures.MatrixMmaLayout, which the lowering requires on SPIR-V). Verified once per workgroup, as matmul_skinny's
    // sk_direct_layout does, through the A tile before its first staging: a wrong detection gives NaN outputs, not wrong ones.
    #define ACC_PROBE 1
    bool accLayoutOk = true;
    {
        for (uint e = tid; e < 64; e += GTHREADS)
        {
            gA[e] = uint4(asuint(float(4 * e)), asuint(float(4 * e + 1)), asuint(float(4 * e + 2)), asuint(float(4 * e + 3)));
        }
        GroupMemoryBarrierWithGroupSync();
        Acc2 probe = Acc2.Load<CoopMatMatrixLayout.RowMajor>(gA, 0, 4);
        [ForceUnroll]
        for (uint e = 0; e < 8; e++)
        {
            accLayoutOk = accLayoutOk && uint(probe[e]) == (lane / 4 + 8 * (e >> 2)) * 16 + 2 * (lane % 4) + (e & 1) + 8 * ((e >> 1) & 1);
        }
        accLayoutOk = WaveActiveAllTrue(accLayoutOk);
        GroupMemoryBarrierWithGroupSync();
    }
#else
    #define ACC_PROBE 0
#endif
#if GEMM_FRAG8
    // Element 2 f + c of 16x16 tile (i, j): fragment (f / 2, f % 2), row g8_row(lane), column g8_col(lane) + c of it.
    float acc8[FRAG_M][FRAG_N][8];
    [ForceUnroll] for (int i = 0; i < FRAG_M; i++) [ForceUnroll] for (int j = 0; j < FRAG_N; j++) [ForceUnroll] for (int e = 0; e < 8; e++) acc8[i][j][e] = 0.0;
#else
    Acc2 acc[FRAG_M][FRAG_N];
    [ForceUnroll] for (int i = 0; i < FRAG_M; i++) [ForceUnroll] for (int j = 0; j < FRAG_N; j++) acc[i][j] = Acc2(0.0);
#endif

    // GPF register sets of prefetched operands: with 2 (single-buffered tiles with raw weight fetches), the loads of step s + 2 are
    // issued before the MMAs of step s and staged after those of step s + 1, so they have two steps to arrive.
#if GNBUF == 1 && defined(GW_RAW) && !defined(GPF)
#define GPF 2
#endif
#ifndef GPF
#define GPF 1
#endif
    uint4 xs[GPF][GA_PER_T];
#ifdef GW_RAW
    uint ws[GPF][GB_PER_T][GW_RAW];
#else
    uint4 ws[GPF][GB_PER_T][2];
#endif
#if SPLIT_LO
    uint4 xsl[GPF][GA_PER_T];   // lo parts (GEMM_SPLIT)
#if !SPLIT_W16
    uint4 wsl[GPF][GB_PER_T][2];
#endif
#endif

    // X_F16: activations were converted to dense f16 rows beforehand (to_f16), halving tile load traffic.
#if GEMM_SPLIT
    // Split mode: x rows from split_rows (SPLIT_ROW_BYTES each: K hi halves, K lo halves, the inverse scale); the lo parts go
    // to `lo` (xsl of FETCH's register set and item). Per-item row addresses as for X_F16.
#if X_BLOCKS
#if SPLIT_W16 || (SPLIT_LO && (GPF != 1 || GBK != 32 || GNBUF != 1))
#error "X_BLOCKS needs the split GEMM on f32 weights (three products: GBK 32, one register set, single-buffered)"
#endif
    #define SPLIT_ROW_BYTES (2 * SPLIT_HALVES * uint64_t(K) + SPLIT_BLOCK_SCALE_BYTES(K))
    // A step holds GBK / 32 blocks: the thread loading a block's first 8 values of a row also loads the row's inverse block scale
    // with them (xss, fetched with the tile) and stages it into gXS, which the block's products read (XB_FETCH / XB_STAGE below).
    float xss[GPF][GA_PER_T];
#else
    #define SPLIT_ROW_BYTES (2 * SPLIT_HALVES * uint64_t(K) + 16)
#endif
    addr_t xrb[GA_PER_T];
    [ForceUnroll] for (uint it = 0; it < GA_PER_T; it++)
    {
        uint t = t0 + (tid + it * GTHREADS) / GQ;
        xrb[it] = uint64_t(p.x) + uint64_t(ROW_OF(t < ROWS_LIVE ? t : t0)) * SPLIT_ROW_BYTES + ((tid + it * GTHREADS) % GQ) * 16;
    }
#if XB_ROW_REF
    // The reference scale of each item's row: the GQ adjacent lanes loading a row each take every GQ-th of its K / 32 block scales
    // (all of K, so that every split-K slice uses the same reference) and combine their maxima. xrr: the item's 1 / reference (0 for
    // rows past the batch, whose items stay 0); the row's first lane writes the reference into gXR for the store (its own barrier:
    // a split-K slice can be empty, with no K loop barrier before the store).
    float xrr[GA_PER_T];
    [ForceUnroll] for (uint it = 0; it < GA_PER_T; it++)
    {
        uint idx = tid + it * GTHREADS, r = idx / GQ, q = idx % GQ;
        float m = 0;
        if (t0 + r < ROWS_LIVE)
        {
            uint64_t sb = xrb[it] - q * 16 + 2 * uint64_t(K);
            [ForceUnroll]
            for (uint vv = 0; vv < (K / 128 + GQ) / GQ; vv++)
            {
                uint v = vv * GQ + q;
                if (v < (K / 32 + 3) / 4)
                {
                    float4 s4 = asfloat(GX_LOAD16(sb + v * 16));
                    m = max(m, s4.x);
                    m = max(m, 4 * v + 1 < K / 32 ? s4.y : 0.0);
                    m = max(m, 4 * v + 2 < K / 32 ? s4.z : 0.0);
                    m = max(m, 4 * v + 3 < K / 32 ? s4.w : 0.0);
                }
            }
        }
        [ForceUnroll] for (uint o = 1; o < GQ; o *= 2) m = max(m, WaveReadLaneAt(m, lane ^ o));
        xrr[it] = m > 0 ? 1.0 / m : 0.0;
        if (q == 0) gXR[r] = m;
    }
    GroupMemoryBarrierWithGroupSync();
#endif
#if SPLIT_LO
    #define GEMM_LOAD_X(t, k, dst, lo)                                                                   \
        { dst = 0; lo = 0; if ((t) < ROWS_LIVE) { dst = GX_LOAD16(xrb[it] + uint64_t(k) * 2); lo = GX_LOAD16(xrb[it] + (uint64_t(K) + (k)) * 2); } }
#else
    #define GEMM_LOAD_X(t, k, dst, lo)                                                                   \
        { dst = 0; if ((t) < ROWS_LIVE) dst = GX_LOAD16(xrb[it] + uint64_t(k) * 2); }
#endif
#elif X_F16 && !MOE && GTHREADS % GQ == 0
    // Dense rows: item it of a thread reads row t0 + tid / GQ + it * (GTHREADS / GQ), so one base address and constant
    // offsets serve every item (rows past the tile are not loaded, so their addresses need no clamp).
    addr_t xrb0 = uint64_t(p.x) + (uint64_t(t0 + tid / GQ) * X_STRIDE + (tid % GQ) * 8) * 2;
    #define GEMM_LOAD_X(t, k, dst, lo)                                                                   \
        { dst = 0; if ((t) < ROWS_LIVE) dst = GX_LOAD16(xrb0 + (uint64_t(it) * (GTHREADS / GQ) * X_STRIDE + (k)) * 2); }
#elif X_F16 && MOE && X_SORTED && GTHREADS % GQ == 0 && !defined(X_ITEM_ADDR)
    // Expert-sorted rows are the tile's rows in sequence (row rowOff + t): as for dense rows, one base address and constant
    // offsets serve every item (rows past the tile's live rows are not loaded). The per-item 64-bit addresses cost registers
    // the 128-row tile (at the 255 limit, spilling) needs: dual MXFP4 gate / up at 2048 rows 1505 → 1435 us (#66).
    addr_t xrb0 = uint64_t(p.x) + (uint64_t(rowOff + tid / GQ) * X_STRIDE + (tid % GQ) * 8) * 2;
    #define GEMM_LOAD_X(t, k, dst, lo)                                                                   \
        { dst = 0; if ((t) < ROWS_LIVE) dst = GX_LOAD16(xrb0 + (uint64_t(it) * (GTHREADS / GQ) * X_STRIDE + (k)) * 2); }
#elif X_F16
    // Per-item row addresses are loop invariant (the row is clamped; rows past the tile load zeros).
    addr_t xrb[GA_PER_T];
    [ForceUnroll] for (uint it = 0; it < GA_PER_T; it++)
    {
        uint t = t0 + (tid + it * GTHREADS) / GQ;
        xrb[it] = uint64_t(p.x) + (uint64_t(ROW_OF(t < ROWS_LIVE ? t : t0)) * X_STRIDE + ((tid + it * GTHREADS) % GQ) * 8) * 2;
    }
    #define GEMM_LOAD_X(t, k, dst, lo)                                                                   \
        { dst = 0; if ((t) < ROWS_LIVE) dst = GX_LOAD16(xrb[it] + uint64_t(k) * 2); }
#else
    #define GEMM_LOAD_X(t, k, dst, lo)                                                                   \
        { float4 a = 0, b = 0;                                                                          \
          if ((t) < ROWS_LIVE) { float4* xp = (float4*)(p.x + uint64_t(ROW_OF(t)) * X_STRIDE + (k)); a = xp[0]; b = xp[1]; } \
          dst = uint4(f32tof16(a.x) | (f32tof16(a.y) << 16), f32tof16(a.z) | (f32tof16(a.w) << 16),       \
                      f32tof16(b.x) | (f32tof16(b.y) << 16), f32tof16(b.z) | (f32tof16(b.w) << 16)); }
#endif
#ifdef GW_RAW
    WRow wr[GB_PER_T];
    [ForceUnroll] for (uint it = 0; it < GB_PER_T; it++)
    {
        uint idx = tid + it * GTHREADS;
#if DUAL
        // Tile row r: row n0 + (r / 32) * 16 + r % 16 of w (fragments 2i) or of w2 (fragments 2i + 1).
        uint r = idx / (GBK / GW_UNIT);
        wr[it] = wrow(((r >> 4) & 1) != 0 ? wbase2 : wbase, min(n0 + (r >> 5) * 16 + (r & 15), uint(N) - 1));
#else
        wr[it] = wrow(wbase, min(n0 + idx / (GBK / GW_UNIT), uint(N) - 1));
#endif
    }
    // Rows past N stage the decode of zero codes, which the stores never read back.
#if DUAL
    #define WLOAD(set, it, row, g)                                                                      \
        { uint tr = (row) - n0;                                                                         \
          [ForceUnroll] for (uint u = 0; u < GW_RAW; u++) ws[set][it][u] = 0;                             \
          if (N % GBN_OUT == 0 || n0 + (tr >> 5) * 16 + (tr & 15) < N) wload(wr[it], g, ws[set][it]); }
#else
    #define WLOAD(set, it, row, g) { [ForceUnroll] for (uint u = 0; u < GW_RAW; u++) ws[set][it][u] = 0; if (N % GBN == 0 || (row) < N) wload(wr[it], g, ws[set][it]); }
#endif
    #define WSTAGE(set, it, ob, row) { uint4 d[GW_UNIT / 8]; wdecode(ws[set][it], d); [ForceUnroll] for (uint u = 0; u < GW_UNIT / 8; u++) gB[(ob) + u] = d[u]; }
#elif GEMM_SPLIT && !SPLIT_W16 && !SPLIT_LO
    #define WLOAD(set, it, row, g)                                                                      \
        { ws[set][it][0] = 0; ws[set][it][1] = 0;                                                       \
          if (N % GBN == 0 || (row) < N)                                                                \
          { uint4* hp = (uint4*)(uint64_t(wbase) + uint64_t(row) * 2 * uint64_t(K) + uint64_t(g) * 32);  \
            ws[set][it][0] = GW_LOAD16(hp); ws[set][it][1] = GW_LOAD16(hp + 1); } }
    #define WSTAGE(set, it, ob, row) { GSTORE8(gB, ob, ws[set][it][0]) GSTORE8(gB, (ob) + 1, ws[set][it][1]) }
#elif GEMM_SPLIT && !SPLIT_W16 && W_F32
#if !SPLIT_LO || GEMM_FRAG8
#error "W_F32 is gemm_cm2's three-product split-f16 form (no SPLIT_PARTS 1, GEMM_FRAG8)"
#endif
    // The 16 f32 values of the group stay raw in the hi / lo prefetch registers (as many words as the host's split parts) with their
    // row's scale and are split when staged, after the MMAs, so the loads stay in flight during them.
    float wsc[GPF][GB_PER_T];
    #define WLOAD(set, it, row, g)                                                                      \
        { ws[set][it][0] = 0; ws[set][it][1] = 0; wsl[set][it][0] = 0; wsl[set][it][1] = 0; wsc[set][it] = 0; \
          if (N % GBN == 0 || (row) < N)                                                                \
          { uint4* fp = (uint4*)(uint64_t(wbase) + uint64_t(row) * 4 * uint64_t(K) + uint64_t(g) * 64);  \
            ws[set][it][0] = GW_LOAD16(fp); ws[set][it][1] = GW_LOAD16(fp + 1);                         \
            wsl[set][it][0] = GW_LOAD16(fp + 2); wsl[set][it][1] = GW_LOAD16(fp + 3); wsc[set][it] = p.ws[row]; } }
    #define WSTAGE(set, it, ob, row)                                                                    \
        { uint4 h0, h1, l0, l1;                                                                         \
          split16_f32(ws[set][it][0], ws[set][it][1], wsl[set][it][0], wsl[set][it][1], wsc[set][it], h0, h1, l0, l1); \
          GSTORE8(gB, ob, h0) GSTORE8(gB, (ob) + 1, h1) GSTORE8(gBl, ob, l0) GSTORE8(gBl, (ob) + 1, l1) }
#elif GEMM_SPLIT && !SPLIT_W16
    #define WLOAD(set, it, row, g)                                                                      \
        { ws[set][it][0] = 0; ws[set][it][1] = 0; wsl[set][it][0] = 0; wsl[set][it][1] = 0;             \
          if (N % GBN == 0 || (row) < N)                                                                \
          { uint4* hp = (uint4*)(uint64_t(wbase) + uint64_t(row) * 4 * uint64_t(K) + uint64_t(g) * 32);  \
            uint4* lp = (uint4*)(uint64_t(hp) + 2 * uint64_t(K));                                       \
            ws[set][it][0] = GW_LOAD16(hp); ws[set][it][1] = GW_LOAD16(hp + 1); wsl[set][it][0] = GW_LOAD16(lp); wsl[set][it][1] = GW_LOAD16(lp + 1); } }
    #define WSTAGE(set, it, ob, row)                                                                    \
        { GSTORE8(gB, ob, ws[set][it][0]) GSTORE8(gB, (ob) + 1, ws[set][it][1]) GSTORE8(gBl, ob, wsl[set][it][0]) GSTORE8(gBl, (ob) + 1, wsl[set][it][1]) }
#elif WFMT == FMT_BF16 || WFMT == FMT_F16
    // 16-bit weights: the 16 raw values stay in the prefetch registers (as many as the decoded halves) and bf16 is converted
    // to halves when staged, after the MMAs, so the loads stay in flight during them (converted at the fetch, the warp waited
    // for its loads before the MMAs: bf16 [4096 → 12288] at 2048 rows 123 → 136 TFLOPS). Same conversion as load16h.
#if DUAL && (GTHREADS / (GBK / 16)) % 32 == 0
    // Item it of a thread reads tile row tid / (GBK / 16) + it * 32k: the same matrix (w or w2) for every item and weight rows
    // 16k apart, so one base address serves all items (dual bf16 [4096 → 12288] x2 at 2048 rows 130 → 143 TFLOPS with the above).
    uint dualTr0 = tid / (GBK / 16);
    uint dualRow0 = n0 + (dualTr0 >> 5) * 16 + (dualTr0 & 15);
    addr_t dualBase = uint64_t(rowStart(((dualTr0 >> 4) & 1) != 0 ? wbase2 : wbase, ROW_BYTES, min(dualRow0, uint(N) - 1)));
    #define WLOAD(set, it, row, g)                                                                      \
        { uint wrow = dualRow0 + it * (GTHREADS / (GBK / 16)) / 2;                                      \
          ws[set][it][0] = 0; ws[set][it][1] = 0;                                                       \
          if (N % GBN_OUT == 0 || wrow < N)                                                             \
          { uint4* hp = (uint4*)(dualBase + uint64_t(it * (GTHREADS / (GBK / 16)) / 2) * ROW_BYTES + uint64_t(g) * 32); \
            ws[set][it][0] = GW_LOAD16(hp); ws[set][it][1] = GW_LOAD16(hp + 1); } }
#elif DUAL
    #define WLOAD(set, it, row, g)                                                                      \
        { uint tr = (row) - n0, wrow = n0 + (tr >> 5) * 16 + (tr & 15);                                 \
          ws[set][it][0] = 0; ws[set][it][1] = 0;                                                       \
          if (N % GBN_OUT == 0 || wrow < N)                                                             \
          { uint4* hp = (uint4*)(rowStart(((tr >> 4) & 1) != 0 ? wbase2 : wbase, ROW_BYTES, wrow) + uint64_t(g) * 32); \
            ws[set][it][0] = GW_LOAD16(hp); ws[set][it][1] = GW_LOAD16(hp + 1); } }
#elif GEMM_W_BASE && GTHREADS % (GBK / 16) == 0
    // Item it of a thread reads row n0 + tid / (GBK / 16) + it * (GTHREADS / (GBK / 16)): one base address serves all items.
    addr_t wb0 = uint64_t(rowStart(wbase, ROW_BYTES, n0 + tid / (GBK / 16)));
    #define WLOAD(set, it, row, g)                                                                      \
        { ws[set][it][0] = 0; ws[set][it][1] = 0;                                                       \
          if (N % GBN == 0 || (row) < N)                                                                \
          { uint4* hp = (uint4*)(wb0 + uint64_t(it * (GTHREADS / (GBK / 16))) * ROW_BYTES + uint64_t(g) * 32); \
            ws[set][it][0] = GW_LOAD16(hp); ws[set][it][1] = GW_LOAD16(hp + 1); } }
#else
    #define WLOAD(set, it, row, g)                                                                      \
        { ws[set][it][0] = 0; ws[set][it][1] = 0;                                                       \
          if (N % GBN == 0 || (row) < N)                                                                \
          { uint4* hp = (uint4*)(rowStart(wbase, ROW_BYTES, row) + uint64_t(g) * 32);                   \
            ws[set][it][0] = GW_LOAD16(hp); ws[set][it][1] = GW_LOAD16(hp + 1); } }
#endif
#if WFMT == FMT_BF16
    #define WSTAGE(set, it, ob, row) { GSTORE8(gB, ob, bf16x8_h(ws[set][it][0])) GSTORE8(gB, (ob) + 1, bf16x8_h(ws[set][it][1])) }
#else
    #define WSTAGE(set, it, ob, row) { GSTORE8(gB, ob, ws[set][it][0]) GSTORE8(gB, (ob) + 1, ws[set][it][1]) }
#endif
#elif DUAL
    // B tile row r: row n0 + (r / 32) * 16 + r % 16 of w (fragments 2i) or of w2 (fragments 2i + 1); `row` is the tile row.
    #define WLOAD(set, it, row, g)                                                                      \
        { uint tr = (row) - n0, wrow = n0 + (tr >> 5) * 16 + (tr & 15);                                 \
          ws[set][it][0] = 0; ws[set][it][1] = 0;                                                       \
          if (N % GBN_OUT == 0 || wrow < N) load16h(((tr >> 4) & 1) != 0 ? wbase2 : wbase, wrow, g, ws[set][it][0], ws[set][it][1]); }
    #define WSTAGE(set, it, ob, row) { gB[ob] = ws[set][it][0]; gB[(ob) + 1] = ws[set][it][1]; }
#else
    #define WLOAD(set, it, row, g) { ws[set][it][0] = 0; ws[set][it][1] = 0; if (N % GBN == 0 || (row) < N) load16h(wbase, row, g, ws[set][it][0], ws[set][it][1]); }
    #define WSTAGE(set, it, ob, row) { gB[ob] = ws[set][it][0]; gB[(ob) + 1] = ws[set][it][1]; }
#endif
#if XB_ROW_REF
    // Every item loads its block's inverse scale (four items share one: cached) and staging multiplies its 8 halves by that scale
    // over the row's reference (a power of two <= 1; below f16's smallest subnormal 0).
    #define XB_FETCH(set, it, q, t, k0)                                                                 \
        { xss[set][it] = 0;                                                                             \
          if ((t) < ROWS_LIVE)                                                                          \
              xss[set][it] = *(float*)(xrb[it] - (q) * 16 + 2 * uint64_t(K) + ((k0) / 32 + (q) / 4) * 4); }
    #define XB_SCALE(set, it)                                                                           \
        { half2 xf = half2(half(xss[set][it] * xrr[it]));                                               \
          uint4 xv = xs[set][it];                                                                       \
          xs[set][it] = uint4(bit_cast<uint>(bit_cast<half2>(xv.x) * xf), bit_cast<uint>(bit_cast<half2>(xv.y) * xf), \
                              bit_cast<uint>(bit_cast<half2>(xv.z) * xf), bit_cast<uint>(bit_cast<half2>(xv.w) * xf)); }
    #define XB_STAGE(set, it, q, r, buf)
#elif X_BLOCKS
    // xrb[it] points at the item's 8 values (q * 16 bytes into the row's step); q % 4 == 0 starts a block.
    #define XB_FETCH(set, it, q, t, k0)                                                                 \
        { xss[set][it] = 0;                                                                             \
          if ((q) % 4 == 0 && (t) < ROWS_LIVE)                                                          \
              xss[set][it] = *(float*)(xrb[it] - (q) * 16 + 2 * SPLIT_HALVES * uint64_t(K) + ((k0) / 32 + (q) / 4) * 4); }
    #define XB_STAGE(set, it, q, r, buf) { if ((q) % 4 == 0) gXS[((buf) * (GBK / 32) + (q) / 4) * GBM + (r)] = xss[set][it]; }
    // acc += t times the inverse scale of each element's row in staged block blk (buffer * GBK / 32 + block; power of two: exact
    // unless it leaves f32's normal range), one multiply-add per element. CUDA: registers t0 / t1 (column blocks) hold rows g
    // (x, y) and g + 8 (z, w). SPIR-V (DeviceFeatures.MatrixMmaLayout, #834): the same elements through cooperative-matrix element
    // access, element e of lane 4 g + c in row g + 8 (e >> 2) (cuda_mma.slang; verified once, ACC_PROBE).
#if SL_TARGET_CUDA
    #define XB_ACC_ADD(t, blk)                                                                          \
        [ForceUnroll] for (int i = 0; i < FRAG_M; i++) [ForceUnroll] for (int j = 0; j < FRAG_N; j++)    \
        {                                                                                               \
            float s0 = gXS[(blk) * GBM + GEMM_ROW(i) + lane / 4], s8 = gXS[(blk) * GBM + GEMM_ROW(i) + lane / 4 + 8]; \
            float4 sv = float4(s0, s0, s8, s8);                                                         \
            acc[i][j].t0 = t[i][j].t0 * sv + acc[i][j].t0;                                              \
            acc[i][j].t1 = t[i][j].t1 * sv + acc[i][j].t1;                                              \
        }
#else
    #define XB_ACC_ADD(t, blk)                                                                          \
        [ForceUnroll] for (int i = 0; i < FRAG_M; i++) [ForceUnroll] for (int j = 0; j < FRAG_N; j++)    \
        {                                                                                               \
            float s0 = gXS[(blk) * GBM + GEMM_ROW(i) + lane / 4], s8 = gXS[(blk) * GBM + GEMM_ROW(i) + lane / 4 + 8]; \
            [ForceUnroll] for (uint e = 0; e < 8; e++) acc[i][j][e] = t[i][j][e] * (e < 4 ? s0 : s8) + acc[i][j][e]; \
        }
#endif
#else
    #define XB_FETCH(set, it, q, t, k0)
    #define XB_STAGE(set, it, q, r, buf)
#endif
#if !XB_ROW_REF
    #define XB_SCALE(set, it)
#endif
#if SPLIT_LO
    #define XS_LO(set, it) xsl[set][it]
    #define STAGE_LO_A(set, it, ia) GSTORE8(gAl, ia, xsl[set][it])
#else
    #define XS_LO(set, it) 0
    #define STAGE_LO_A(set, it, ia)
#endif
#if X_F16 || GEMM_SPLIT
    #define X_K(k0, q) (k0)
#else
    #define X_K(k0, q) ((k0) + (q) * 8)
#endif
    #define FETCH(set, k0)                                                                              \
    [ForceUnroll] for (uint it = 0; it < GA_PER_T; it++)                                                \
    {                                                                                                   \
        uint idx = tid + it * GTHREADS, r = idx / GQ, q = idx % GQ;                                       \
        uint t = t0 + r;                                                                                \
        if (GEMM_EXP != 4 || (k0) == kBeg) GEMM_LOAD_X(t, X_K(k0, q), xs[set][it], XS_LO(set, it))      \
        XB_FETCH(set, it, q, t, k0)                                                                     \
    }                                                                                                   \
    [ForceUnroll] for (uint it = 0; it < GB_PER_T; it++)                                                \
    {                                                                                                   \
        uint idx = tid + it * GTHREADS, r = idx / (GBK / GW_UNIT), q = idx % (GBK / GW_UNIT);           \
        if (GEMM_EXP != 3 || (k0) == kBeg) WLOAD(set, it, n0 + r, (k0) / GW_UNIT + q)                  \
    }
    #define STAGE(set, buf)                                                                             \
    [ForceUnroll] for (uint it = 0; it < GA_PER_T; it++)                                                \
    {                                                                                                   \
        uint idx = tid + it * GTHREADS, r = idx / GQ, q = idx % GQ;                                       \
        uint ia = ((buf) * GBM * GAS + r * GAS + q * 8) / 8;                                            \
        XB_SCALE(set, it)                                                                               \
        if (!GEMM_SKIP || t0 + r < ROWS_LIVE) GSTORE8(gA, ia, xs[set][it])                              \
        STAGE_LO_A(set, it, ia)                                                                         \
        XB_STAGE(set, it, q, r, buf)                                                                    \
    }                                                                                                   \
    [ForceUnroll] for (uint it = 0; it < GB_PER_T; it++)                                                \
    {                                                                                                   \
        uint idx = tid + it * GTHREADS, r = idx / (GBK / GW_UNIT), q = idx % (GBK / GW_UNIT);           \
        uint ob = ((buf) * GBN * GAS + r * GAS + q * GW_UNIT) / 8;                                      \
        WSTAGE(set, it, ob, n0 + r)                                                                     \
    }
#if GEMM_FRAG8
#if SPLIT_LO && !SPLIT_W16
    #define G8_LO_B_DECL G8B bl[2 * FRAG_N];
    #define G8_LO_B_LOAD(j) bl[j] = G8B.Load<CoopMatMatrixLayout.ColumnMajor>(gBl, (wn + (j) * 8) * GAS + kk, GAS);
    #define G8_LO_PRODUCTS(i)                                                                           \
        { G8A al = G8A.Load<CoopMatMatrixLayout.RowMajor>(gAl, (wm + (i) * 8) * GAS + kk, GAS);         \
          [ForceUnroll] for (int j = 0; j < 2 * FRAG_N; j++)                                            \
          { t8[i][j] = coopMatMulAdd<float, false>(al, b[j], t8[i][j]); t8[i][j] = coopMatMulAdd<float, false>(a, bl[j], t8[i][j]); } }
#elif SPLIT_LO
    #define G8_LO_B_DECL
    #define G8_LO_B_LOAD(j)
    #define G8_LO_PRODUCTS(i)                                                                           \
        { G8A al = G8A.Load<CoopMatMatrixLayout.RowMajor>(gAl, (wm + (i) * 8) * GAS + kk, GAS);         \
          [ForceUnroll] for (int j = 0; j < 2 * FRAG_N; j++) t8[i][j] = coopMatMulAdd<float, false>(al, b[j], t8[i][j]); }
#else
    #define G8_LO_B_DECL
    #define G8_LO_B_LOAD(j)
    #define G8_LO_PRODUCTS(i)
#endif
    // A step's products from zero in the 8x8 fragments (small terms first), then each lane adds its elements to its f32 registers.
    #define COMPUTE(buf)                                                                                \
    {                                                                                                   \
        uint ba = (buf) * GBM * GAS, bb = (buf) * GBN * GAS;                                            \
        G8C t8[2 * FRAG_M][2 * FRAG_N];                                                                 \
        [ForceUnroll] for (int i = 0; i < 2 * FRAG_M; i++) [ForceUnroll] for (int j = 0; j < 2 * FRAG_N; j++) t8[i][j] = G8C(0.0); \
        [ForceUnroll]                                                                                   \
        for (uint kk = 0; kk < GBK; kk += 8)                                                            \
        {                                                                                               \
            G8B b[2 * FRAG_N];                                                                          \
            G8_LO_B_DECL                                                                                \
            [ForceUnroll] for (int j = 0; j < 2 * FRAG_N; j++)                                          \
            {                                                                                           \
                b[j] = G8B.Load<CoopMatMatrixLayout.ColumnMajor>(gB, bb + (wn + j * 8) * GAS + kk, GAS); \
                G8_LO_B_LOAD(j)                                                                         \
            }                                                                                           \
            [ForceUnroll]                                                                               \
            for (int i = 0; i < 2 * FRAG_M; i++)                                                        \
            {                                                                                           \
                G8A a = G8A.Load<CoopMatMatrixLayout.RowMajor>(gA, ba + (wm + i * 8) * GAS + kk, GAS);  \
                G8_LO_PRODUCTS(i)                                                                       \
                [ForceUnroll] for (int j = 0; j < 2 * FRAG_N; j++) t8[i][j] = coopMatMulAdd<float, false>(a, b[j], t8[i][j]); \
            }                                                                                           \
        }                                                                                               \
        [ForceUnroll] for (int i = 0; i < FRAG_M; i++) [ForceUnroll] for (int j = 0; j < FRAG_N; j++) [ForceUnroll] for (int f = 0; f < 4; f++) \
        {                                                                                               \
            float2 tv = g8_get(t8[2 * i + f / 2][2 * j + f % 2]);                                       \
            acc8[i][j][2 * f] += tv.x;                                                                  \
            acc8[i][j][2 * f + 1] += tv.y;                                                              \
        }                                                                                               \
    }
#elif SPLIT_LO && SPLIT_W16
    // The two products of a 16-value K slice (lo·w, then hi·w) accumulate on the tensor cores from zero, and the sum of two
    // slices (32 values) is added to the f32 accumulator with an IEEE add, as below.
    #define COMPUTE(buf)                                                                                \
    {                                                                                                   \
        Acc2 t[FRAG_M][FRAG_N];                                                                         \
        [ForceUnroll] for (uint s = 0; s < GBK / 16; s++)                                               \
        {                                                                                               \
            MatB2 b[FRAG_N];                                                                            \
            [ForceUnroll] for (int j = 0; j < FRAG_N; j++)                                              \
                b[j] = MatB2.Load<CoopMatMatrixLayout.ColumnMajor>(gB, ((wn + j * 16) * GAS + s * 16) / 8, GAS / 8); \
            [ForceUnroll] for (int i = 0; i < FRAG_M; i++)                                              \
            {                                                                                           \
                MatA2 al = MatA2.Load<CoopMatMatrixLayout.RowMajor>(gAl, ((GEMM_ROW(i)) * GAS + s * 16) / 8, GAS / 8); \
                [ForceUnroll] for (int j = 0; j < FRAG_N; j++)                                          \
                    t[i][j] = coopMatMulAdd<float, false>(al, b[j], s % 2 == 0 ? Acc2(0.0) : t[i][j]);      \
            }                                                                                           \
            [ForceUnroll] for (int i = 0; i < FRAG_M; i++)                                              \
            {                                                                                           \
                MatA2 a = MatA2.Load<CoopMatMatrixLayout.RowMajor>(gA, ((GEMM_ROW(i)) * GAS + s * 16) / 8, GAS / 8); \
                [ForceUnroll] for (int j = 0; j < FRAG_N; j++)                                          \
                    t[i][j] = coopMatMulAdd<float, false>(a, b[j], t[i][j]);                            \
            }                                                                                           \
            if (s % 2 == 1)                                                                             \
            {                                                                                           \
                [ForceUnroll] for (int i = 0; i < FRAG_M; i++) [ForceUnroll] for (int j = 0; j < FRAG_N; j++) acc[i][j] = acc[i][j] + t[i][j]; \
            }                                                                                           \
        }                                                                                               \
    }
#elif SPLIT_LO
    // The three products of a 16-value K slice (hi·lo, lo·hi, then hi·hi) accumulate on the tensor cores from zero, and the
    // slice sum is added to the f32 accumulator with an IEEE add: the tensor cores' accumulation (truncating alignment)
    // then only rounds 16-term slice sums instead of the whole running sum. GNBUF = 1: the tiles are at offset 0.
    #define COMPUTE(buf)                                                                                \
    {                                                                                                   \
        MatB2 b[2][FRAG_N];                                                                             \
        MatB2 bl[2][FRAG_N];                                                                            \
        [ForceUnroll] for (uint s = 0; s < 2; s++) [ForceUnroll] for (int j = 0; j < FRAG_N; j++)        \
        {                                                                                               \
            b[s][j] = MatB2.Load<CoopMatMatrixLayout.ColumnMajor>(gB, ((wn + j * 16) * GAS + s * 16) / 8, GAS / 8); \
            bl[s][j] = MatB2.Load<CoopMatMatrixLayout.ColumnMajor>(gBl, ((wn + j * 16) * GAS + s * 16) / 8, GAS / 8); \
        }                                                                                               \
        Acc2 t[FRAG_M][FRAG_N];                                                                         \
        [ForceUnroll] for (uint s = 0; s < 2; s++)                                                      \
        {                                                                                               \
            MatA2 a[FRAG_M];                                                                            \
            MatA2 al[FRAG_M];                                                                           \
            [ForceUnroll] for (int i = 0; i < FRAG_M; i++)                                              \
            {                                                                                           \
                a[i] = MatA2.Load<CoopMatMatrixLayout.RowMajor>(gA, ((GEMM_ROW(i)) * GAS + s * 16) / 8, GAS / 8); \
                al[i] = MatA2.Load<CoopMatMatrixLayout.RowMajor>(gAl, ((GEMM_ROW(i)) * GAS + s * 16) / 8, GAS / 8); \
            }                                                                                           \
            [ForceUnroll] for (int i = 0; i < FRAG_M; i++) [ForceUnroll] for (int j = 0; j < FRAG_N; j++) \
                t[i][j] = coopMatMulAdd<float, false>(al[i], b[s][j], s == 0 ? Acc2(0.0) : t[i][j]);    \
            [ForceUnroll] for (int i = 0; i < FRAG_M; i++) [ForceUnroll] for (int j = 0; j < FRAG_N; j++) \
                t[i][j] = coopMatMulAdd<float, false>(a[i], bl[s][j], t[i][j]);                         \
            [ForceUnroll] for (int i = 0; i < FRAG_M; i++) [ForceUnroll] for (int j = 0; j < FRAG_N; j++) \
                t[i][j] = coopMatMulAdd<float, false>(a[i], b[s][j], t[i][j]);                          \
        }                                                                                               \
        SPLIT_ACC_ADD(t)                                                                                \
    }
#if X_BLOCKS
    // The step is one block (GBK 32, single-buffered): its slice sums times the rows' inverse block scales.
    #define SPLIT_ACC_ADD(t) XB_ACC_ADD(t, 0)
#else
    #define SPLIT_ACC_ADD(t)                                                                            \
        [ForceUnroll] for (int i = 0; i < FRAG_M; i++) [ForceUnroll] for (int j = 0; j < FRAG_N; j++) acc[i][j] = acc[i][j] + t[i][j];
#endif
#elif X_BLOCKS && !XB_ROW_REF
    // The single product on block-scaled x (#835): each 32-value block's two slices sum from zero in t, which is added to the
    // accumulators times the rows' inverse block scales (XB_ACC_ADD).
    #define COMPUTE(buf)                                                                                \
    {                                                                                                   \
        uint ba = (buf) * GBM * GAS, bb = (buf) * GBN * GAS;                                            \
        [ForceUnroll]                                                                                   \
        for (uint kb = 0; kb < GBK; kb += 32)                                                           \
        {                                                                                               \
            Acc2 t[FRAG_M][FRAG_N];                                                                     \
            [ForceUnroll]                                                                               \
            for (uint kk = kb; kk < kb + 32; kk += 16)                                                  \
            {                                                                                           \
                MatB2 b[FRAG_N];                                                                        \
                [ForceUnroll] for (int j = 0; j < FRAG_N; j++) b[j] = MatB2.Load<CoopMatMatrixLayout.ColumnMajor>(gB, (bb + (wn + j * 16) * GAS + kk) / 8, GAS / 8); \
                [ForceUnroll]                                                                           \
                for (int i = 0; i < FRAG_M; i++)                                                        \
                {                                                                                       \
                    MatA2 a = MatA2.Load<CoopMatMatrixLayout.RowMajor>(gA, (ba + (GEMM_ROW(i)) * GAS + kk) / 8, GAS / 8); \
                    [ForceUnroll] for (int j = 0; j < FRAG_N; j++) t[i][j] = coopMatMulAdd<float, false>(a, b[j], kk == kb ? Acc2(0.0) : t[i][j]); \
                }                                                                                       \
            }                                                                                           \
            XB_ACC_ADD(t, (buf) * (GBK / 32) + kb / 32)                                                 \
        }                                                                                               \
    }
#else
    // The MMAs of the staged step in buffer `buf` (K order: 16-value slices in sequence) for the subgroup's first NF fragment rows
    // (FRAG_M, or fewer in a part-filled token tile: GEMM_SKIP).
    #define COMPUTE_NF(buf, NF)                                                                         \
    {                                                                                                   \
        uint ba = (buf) * GBM * GAS, bb = (buf) * GBN * GAS;                                            \
        [ForceUnroll]                                                                                   \
        for (uint kk = 0; kk < GBK; kk += 16)                                                           \
        {                                                                                               \
            MatB2 b[FRAG_N];                                                                            \
            [ForceUnroll] for (int j = 0; j < FRAG_N; j++) b[j] = MatB2.Load<CoopMatMatrixLayout.ColumnMajor>(gB, (bb + (wn + j * 16) * GAS + kk) / 8, GAS / 8); \
            [ForceUnroll]                                                                               \
            for (int i = 0; i < (NF); i++)                                                              \
            {                                                                                           \
                MatA2 a = MatA2.Load<CoopMatMatrixLayout.RowMajor>(gA, (ba + (GEMM_ROW(i)) * GAS + kk) / 8, GAS / 8); \
                [ForceUnroll] for (int j = 0; j < FRAG_N; j++) acc[i][j] = coopMatMulAdd<float, false>(a, b[j], acc[i][j]); \
            }                                                                                           \
        }                                                                                               \
    }
#if GEMM_SKIP
    // One straight-line instantiation per count of live fragment rows, chosen per subgroup (warp-uniform): a subgroup whose rows are
    // all past the batch only stages and syncs. A run-time test per fragment in the unrolled loop cost 40 % (#612, int8 GEMM).
    #define GEMM_NF_CLAMP(n) ((n) < FRAG_M ? (n) : FRAG_M)
    #define COMPUTE(buf)                                                                                \
    {                                                                                                   \
        if (fragLive >= FRAG_M) COMPUTE_NF(buf, FRAG_M)                                                 \
        else if (fragLive == 1) COMPUTE_NF(buf, 1)                                                      \
        else if (FRAG_M > 2 && fragLive == 2) COMPUTE_NF(buf, GEMM_NF_CLAMP(2))                         \
        else if (FRAG_M > 3 && fragLive == 3) COMPUTE_NF(buf, GEMM_NF_CLAMP(3))                         \
        else if (FRAG_M > 4 && fragLive == 4) COMPUTE_NF(buf, GEMM_NF_CLAMP(4))                         \
        else if (FRAG_M > 5 && fragLive == 5) COMPUTE_NF(buf, GEMM_NF_CLAMP(5))                         \
        else if (FRAG_M > 6 && fragLive == 6) COMPUTE_NF(buf, GEMM_NF_CLAMP(6))                         \
        else if (FRAG_M > 7 && fragLive == 7) COMPUTE_NF(buf, GEMM_NF_CLAMP(7))                         \
    }
#else
    #define COMPUTE(buf) COMPUTE_NF(buf, FRAG_M)
#endif
#endif

    // GEMM_FETCH_ALWAYS (macro, 0 or 1; the default K loop below): issue the prefetch of every step unconditionally, the last step
    // re-reading its own K block (STAGE stays conditional, so the results are the same). Without it the prefetch and the staging share
    // one predicate, and ptxas places the loads and the weight decode in one block before the MMAs. The lowering sets it where that
    // measured faster (GraphLowerer.FetchAlways, benchmarks.md section 241).
#ifndef GEMM_FETCH_ALWAYS
#define GEMM_FETCH_ALWAYS 0
#endif
    // GEMM_EXP (diagnostic, wrong results): 1 no loads after the first step, 2 no MMAs, 3 no weight loads, 4 no activation loads.
#ifndef GEMM_EXP
#define GEMM_EXP 0
#endif
#if GEMM_SLICES > 1
    Acc2 sliceTotal[FRAG_M][FRAG_N];
    [ForceUnroll] for (int i = 0; i < FRAG_M; i++) [ForceUnroll] for (int j = 0; j < FRAG_N; j++) sliceTotal[i][j] = Acc2(0.0);
    for (uint slice = 0; slice < GEMM_SLICES; slice++)
    {
    kBeg = min(uint(K), slice * KS);
    kEnd = min(uint(K), kBeg + KS);
    [ForceUnroll] for (int i = 0; i < FRAG_M; i++) [ForceUnroll] for (int j = 0; j < FRAG_N; j++) acc[i][j] = Acc2(0.0);
#endif
#if GPF == 2 && GNBUF == 2
    // Double-buffered tiles with two register sets: entering step s, buffer s % 2 holds step s, register set (s + 1) % 2 the
    // loads of step s + 1 and set s % 2 those of step s + 2. Step s multiplies its buffer, stages step s + 1 into the other one
    // (last read by step s - 1, which every subgroup finished before the previous barrier), syncs once and issues the loads of
    // step s + 3 into the set it just staged, so every load has two steps of MMAs to arrive. The loop is unrolled by two to keep
    // the register sets static.
    uint steps = (kEnd - kBeg) / GBK;
    if (steps > 0)
    {
        FETCH(0, kBeg)
        STAGE(0, 0u)
    }
    if (steps > 1) { FETCH(1, kBeg + GBK) }
    if (steps > 2) { FETCH(0, kBeg + 2 * GBK) }
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 0; s < steps; s += 2)
    {
        COMPUTE(0u)
        if (s + 1 >= steps) break;
        STAGE(1, 1u)
        GroupMemoryBarrierWithGroupSync();
        if (s + 3 < steps) { FETCH(1, kBeg + (s + 3) * GBK) }
        COMPUTE(1u)
        if (s + 2 >= steps) break;
        STAGE(0, 0u)
        GroupMemoryBarrierWithGroupSync();
        if (s + 4 < steps) { FETCH(0, kBeg + (s + 4) * GBK) }
    }
#elif GPF == 2
    // Two register sets, the loop unrolled by two so that the sets stay static: entering step s, smem holds step s and set
    // (s + 1) % 2 the loads of step s + 1.
    uint steps = (kEnd - kBeg) / GBK;
    if (steps > 0)
    {
        FETCH(0, kBeg)
        STAGE(0, 0u)
    }
    if (steps > 1) { FETCH(1, kBeg + GBK) }
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 0; s < steps; s += 2)
    {
        if (s + 2 < steps) { FETCH(0, kBeg + (s + 2) * GBK) }
        COMPUTE(0u)
        GroupMemoryBarrierWithGroupSync();
        if (s + 1 >= steps) break;
        STAGE(1, 0u)
        GroupMemoryBarrierWithGroupSync();
        if (s + 3 < steps) { FETCH(1, kBeg + (s + 3) * GBK) }
        COMPUTE(0u)
        GroupMemoryBarrierWithGroupSync();
        if (s + 2 < steps)
        {
            STAGE(0, 0u)
            GroupMemoryBarrierWithGroupSync();
        }
    }
#elif GPF > 2 && GNBUF == 1
    // GPF register sets for a single-buffered tile: set j holds the loads of the steps j mod GPF, so the loads of step t + GPF
    // are issued right after step t + 1 was staged from the same set and have GPF - 1 steps of MMAs to arrive (more bytes in
    // flight for tiles with few weight units per thread). The loop is unrolled by GPF to keep the register sets static.
    uint steps = (kEnd - kBeg) / GBK;
    if (steps > 0)
    {
        FETCH(0, kBeg)
        STAGE(0, 0u)
    }
    [ForceUnroll] for (uint q = 1; q <= GPF; q++) { if (steps > q) { FETCH(q % GPF, kBeg + q * GBK) } }
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 0; s < steps; s += GPF)
    {
        [ForceUnroll]
        for (uint u = 0; u < GPF; u++)
        {
            uint t = s + u;
            if (t < steps)
            {
                COMPUTE(0u)
                GroupMemoryBarrierWithGroupSync();
                if (t + 1 < steps)
                {
                    STAGE((u + 1) % GPF, 0u)
                    GroupMemoryBarrierWithGroupSync();
                    if (t + 1 + GPF < steps) { FETCH((u + 1) % GPF, kBeg + (t + 1 + GPF) * GBK) }
                }
            }
        }
    }
#else
    // A split-K slice may be empty (K steps not divisible by SPLITK): never prefetch at or past K.
    if (kBeg < kEnd)
    {
        FETCH(0, kBeg)
        STAGE(0, 0u)
    }
    GroupMemoryBarrierWithGroupSync();

    uint cur = 0;
    for (uint k0 = kBeg; k0 < kEnd; k0 += GBK)
    {
        bool more = k0 + GBK < kEnd && GEMM_EXP != 1;
#if GEMM_FETCH_ALWAYS
        FETCH(0, more ? k0 + GBK : k0)
#else
        if (more) { FETCH(0, k0 + GBK) }
#endif
#if GEMM_EXP != 2
        COMPUTE(cur)
#endif
#if GNBUF == 2
        if (more) { STAGE(0, cur ^ 1) }
        GroupMemoryBarrierWithGroupSync();
        cur ^= 1;
#else
        GroupMemoryBarrierWithGroupSync();
        if (more) { STAGE(0, 0u) }
        GroupMemoryBarrierWithGroupSync();
#endif
    }
#endif
#if GEMM_SLICES > 1
    // The slice's sums into the running total (an empty slice adds zeros, as its split-K partial does); the barrier keeps the next
    // slice's first staging behind every subgroup's last MMAs of this one (the unrolled loops may leave without one).
    [ForceUnroll] for (int i = 0; i < FRAG_M; i++) [ForceUnroll] for (int j = 0; j < FRAG_N; j++) sliceTotal[i][j] = sliceTotal[i][j] + acc[i][j];
    GroupMemoryBarrierWithGroupSync();
    }
#endif
    #undef COMPUTE
#ifdef COMPUTE_NF
    #undef COMPUTE_NF
#endif
    #undef X_K
    #undef FETCH
    #undef STAGE
    #undef GEMM_LOAD_X
    #undef STAGE_LO_A
    #undef XS_LO
    #undef XB_FETCH
    #undef XB_STAGE
    #undef XB_SCALE
    #undef XB_ACC_ADD
    #undef ROW_OF
    #undef ROWS_LIVE
#if GEMM_FRAG8
    #undef G8_LO_B_DECL
    #undef G8_LO_B_LOAD
    #undef G8_LO_PRODUCTS
#endif

#if ACC_PROBE
    if (!accLayoutOk)
    {
        [ForceUnroll] for (int i = 0; i < FRAG_M; i++) [ForceUnroll] for (int j = 0; j < FRAG_N; j++) acc[i][j] = Acc2(SL_NAN);
    }
#endif
    #undef ACC_PROBE
#if Y_HALF && (!GEMM_SPLIT || Y_SPLIT || GEMM_FRAG8 || SPLITK != 1 || MOE || DUAL || MULTI > 1 || SPLITK_FUSED || GEMM_SLICES > 1 || defined(Y_HALF_RT))
#error "gemm_cm2 with Y_HALF is the staged split-f16 store (no K split, block-split rows, 8x8 fragments, experts, dual, multi-output or slices)"
#endif
#if GEMM_SPLIT
#if Y_SPLIT
#if FRAG_N % 2 != 0 || N % 32 != 0 || SPLITK != 1 || MOE || DUAL || MULTI > 1
#error "Y_SPLIT needs an even FRAG_N, N % 32 == 0, no K split, experts, dual or multi-output form"
#endif
    // Straight from the accumulator registers (cuda_mma.slang; on SPIR-V the cooperative-matrix elements of DeviceFeatures.
    // MatrixMmaLayout devices, verified once by ACC_PROBE, #834): lane 4 g + c holds, of fragment (i, j), rows g and g + 8 (h) at
    // columns 2 c, 2 c + 1 of each 8-column half (element 4 h + 2 half + odd). Fragments j, j + 1 (j even; wn is a multiple of 32) are one 32-column
    // block, of which a lane holds 8 values per row and the 4 lanes c of a quad the whole row: its largest magnitude by two
    // exchanges, then each lane's adjacent pairs as one hi and one lo word (split_h2, split_rows' rounding), the f32 pairs too with
    // Y_SPLIT 1, and lane c = 0 the inverse block scale. No shared-memory staging: the staged store (16 lanes per row, 16-lane
    // maxima) cost [96 → 384] at 25088 rows 123 → 179 us against the f32 store, this one 123 → 140 us before the 8-byte stores.
    // The inverse weight row scales of the lane's columns, once for all rows.
    float wrs[FRAG_N / 2][8];
    [ForceUnroll]
    for (int j = 0; j < FRAG_N; j += 2)
    {
        [ForceUnroll]
        for (uint q = 0; q < 8; q++)
        {
#if SPLIT_W16
            wrs[j / 2][q] = 1.0;
#else
            uint n = n0 + wn + j * 16 + 16 * (q >> 2) + 8 * ((q >> 1) & 1) + 2 * (lane % 4) + (q & 1);
            wrs[j / 2][q] = n < N ? 1.0 / p.ws[n] : 0.0;
#endif
        }
    }
#if MM_EPI
    // Epilogue operands over the output columns (kind 1, a bias), likewise loaded once: per element they were reloaded for every
    // row (the block stores between them may alias), 4 us of a 45 us [384 → 1536] GELU GEMM at 1568 rows (#835).
    float ysa[3][FRAG_N / 2][8];
    [ForceUnroll]
    for (int j = 0; j < FRAG_N; j += 2)
    {
        [ForceUnroll]
        for (uint q = 0; q < 8; q++)
        {
            uint n = min(n0 + wn + j * 16 + 16 * (q >> 2) + 8 * ((q >> 1) & 1) + 2 * (lane % 4) + (q & 1), uint(N) - 1);
            ysa[0][j / 2][q] = 0; ysa[1][j / 2][q] = 0; ysa[2][j / 2][q] = 0;
#if MM_EPI_ARGS > 0
            if (MM_EPI_K0 == 1) ysa[0][j / 2][q] = p.e0[n];
#endif
#if MM_EPI_ARGS > 1
            if (MM_EPI_K1 == 1) ysa[1][j / 2][q] = p.e1[n];
#endif
#if MM_EPI_ARGS > 2
            if (MM_EPI_K2 == 1) ysa[2][j / 2][q] = p.e2[n];
#endif
        }
    }
    #define YS_ARG(e, kind, a, jj, q, t, n) ((kind) == 1 ? ysa[a][jj][q] : mm_epi_arg(p.e, kind, t, n))
#if MM_EPI_ARGS > 2
    #define YS_STORE(v, t, n, jj, q) mm_epi(v, YS_ARG(e0, MM_EPI_K0, 0, jj, q, t, n), YS_ARG(e1, MM_EPI_K1, 1, jj, q, t, n), YS_ARG(e2, MM_EPI_K2, 2, jj, q, t, n))
#elif MM_EPI_ARGS > 1
    #define YS_STORE(v, t, n, jj, q) mm_epi(v, YS_ARG(e0, MM_EPI_K0, 0, jj, q, t, n), YS_ARG(e1, MM_EPI_K1, 1, jj, q, t, n), 0.0)
#elif MM_EPI_ARGS > 0
    #define YS_STORE(v, t, n, jj, q) mm_epi(v, YS_ARG(e0, MM_EPI_K0, 0, jj, q, t, n), 0.0, 0.0)
#else
    #define YS_STORE(v, t, n, jj, q) mm_epi(v, 0.0, 0.0, 0.0)
#endif
#else
    #define YS_STORE(v, t, n, jj, q) (v)
#endif
    [ForceUnroll]
    for (int i = 0; i < FRAG_M; i++)
    {
        [ForceUnroll]
        for (uint h = 0; h < 2; h++)
        {
            uint t = t0 + GEMM_ROW(i) + lane / 4 + 8 * h;
#if XB_ROW_REF
            float xr = gXR[GEMM_ROW(i) + lane / 4 + 8 * h];
#elif X_BLOCKS
            float xr = 1.0;
#else
            float xr = t < p.T ? *(float*)(uint64_t(p.x) + uint64_t(t) * SPLIT_ROW_BYTES + 2 * SPLIT_HALVES * uint64_t(K)) : 0.0;
#endif
            [ForceUnroll]
            for (int j = 0; j < FRAG_N; j += 2)
            {
                uint nb = n0 + wn + j * 16;
                bool live = t < p.T && nb < N;
                float v[8];
                [ForceUnroll]
                for (uint q = 0; q < 8; q++)
                {
                    uint n = nb + 16 * (q >> 2) + 8 * ((q >> 1) & 1) + 2 * (lane % 4) + (q & 1);
                    float raw = acc[i][j + (q >> 2)][4 * h + (q & 3)];
                    v[q] = live ? YS_STORE(raw * xr * wrs[j / 2][q], t, n, j / 2, q) : 0.0;
                }
                float m = 0;
                [ForceUnroll] for (uint q = 0; q < 8; q++) m = max(m, abs(v[q]));
                m = max(m, WaveReadLaneAt(m, lane ^ 1));
                m = max(m, WaveReadLaneAt(m, lane ^ 2));
                float sc = split_scale(m);
                uint hw[4], lw[4];
                [ForceUnroll] for (uint q = 0; q < 8; q += 2) hw[q / 2] = split_h2(v[q] * sc, v[q + 1] * sc, lw[q / 2]);
                // Lane pairs swap words so that each lane stores 4 adjacent columns as 8 bytes (whole 32-byte sectors per quad): the
                // even lane columns 2 c .. 2 c + 3 of each fragment's first half, the odd lane 2 c + 6 .. 2 c + 9 of its second half.
                bool odd = (lane & 1) != 0;
                uint gh[2], gl[2];
                [ForceUnroll]
                for (uint f = 0; f < 2; f++)
                {
                    gh[f] = WaveReadLaneAt(odd ? hw[2 * f] : hw[2 * f + 1], lane ^ 1);
                    gl[f] = WaveReadLaneAt(odd ? lw[2 * f] : lw[2 * f + 1], lane ^ 1);
                }
                if (!live) continue;
                addr_t row = uint64_t(p.ys) + uint64_t(t) * Y_SPLIT_ROW_BYTES(N);
                [ForceUnroll]
                for (uint f = 0; f < 2; f++)
                {
                    uint n = nb + 16 * f + 2 * (lane % 4) + (odd ? 6 : 0);
                    *(uint2*)(row + uint64_t(n) * 2) = odd ? uint2(gh[f], hw[2 * f + 1]) : uint2(hw[2 * f], gh[f]);
#if Y_SPLIT_HALVES == 2
                    *(uint2*)(row + (uint64_t(N) + n) * 2) = odd ? uint2(gl[f], lw[2 * f + 1]) : uint2(lw[2 * f], gl[f]);
#endif
                }
#if Y_SPLIT == 1
                [ForceUnroll]
                for (uint q = 0; q < 8; q += 2)
                {
                    uint n = nb + 16 * (q >> 2) + 8 * ((q >> 1) & 1) + 2 * (lane % 4);
                    *(float2*)(yb + uint64_t(t) * Y_STRIDE + n) = float2(v[q], v[q + 1]);
                }
#endif
                if (lane % 4 == 0) *(float*)(row + 2 * Y_SPLIT_HALVES * uint64_t(N) + (nb / 32) * 4) = 1.0 / sc;
            }
        }
    }
#elif GEMM_FRAG8
    // Undo the row scales of x and W on the lane's own accumulator elements (two adjacent columns of 8 rows per 16x16 tile).
    uint fr = g8_row(lane), fc = g8_col(lane);
    [ForceUnroll]
    for (int i = 0; i < FRAG_M; i++)
    {
        float xr[2];
        [ForceUnroll]
        for (uint ii = 0; ii < 2; ii++)
        {
            uint t = t0 + GEMM_ROW(i) + ii * 8 + fr;
            xr[ii] = t < p.T ? *(float*)(uint64_t(p.x) + uint64_t(t) * SPLIT_ROW_BYTES + 2 * SPLIT_HALVES * uint64_t(K)) : 0.0;
        }
        [ForceUnroll]
        for (int j = 0; j < FRAG_N; j++)
        {
            [ForceUnroll]
            for (uint jj = 0; jj < 2; jj++)
            {
                [ForceUnroll]
                for (uint c = 0; c < 2; c++)
                {
                    uint n = n0 + wn + j * 16 + jj * 8 + fc + c;
#if SPLIT_W16
                    const float wr = 1.0;
#else
                    float wr = n < N ? 1.0 / p.ws[n] : 0.0;
#endif
                    [ForceUnroll]
                    for (uint ii = 0; ii < 2; ii++)
                    {
                        uint t = t0 + GEMM_ROW(i) + ii * 8 + fr;
                        if (t < p.T && n < N) yb[uint64_t(t) * Y_STRIDE + n] = MM_STORE(acc8[i][j][2 * (2 * ii + jj) + c] * xr[ii] * wr, t, n);
                    }
                }
            }
        }
    }
#else
    // Undo the row scales of x (and W; X_BLOCKS: the GEMM undid x's block scales): each subgroup stages its accumulators through
    // its own shared slice.
    [ForceUnroll]
    for (int i = 0; i < FRAG_M; i++)
    {
        float xr[8];
        [ForceUnroll]
        for (uint e = 0; e < 8; e++)
        {
            uint t = t0 + GEMM_ROW(i) + (lane + e * 32) / 16;
#if XB_ROW_REF
            xr[e] = gXR[GEMM_ROW(i) + (lane + e * 32) / 16];
#elif X_BLOCKS
            xr[e] = 1.0;
#else
            xr[e] = t < p.T ? *(float*)(uint64_t(p.x) + uint64_t(t) * SPLIT_ROW_BYTES + 2 * SPLIT_HALVES * uint64_t(K)) : 0.0;
#endif
        }
        [ForceUnroll]
        for (int j = 0; j < FRAG_N; j++)
        {
            uint n = n0 + wn + j * 16 + lane % 16;
#if SPLIT_W16
            const float wr = 1.0;
#else
            float wr = n < N ? 1.0 / p.ws[n] : 0.0;
#endif
            acc[i][j].Store<CoopMatMatrixLayout.RowMajor>(gC, sg * 256, 16u);
            GroupMemoryBarrierWithWaveSync();
#if Y_HALF
            if (n0 + wn + j * 16 >= Y_HALF_C0)
            {
                // A fragment of the f16 copy's columns (Y_HALF_C0 % 16 == 0, N % 8 == 0): the values as above (lane: column n of rows
                // 2 e + lane / 16), rounded to f16; lane pairs (adjacent columns) swap halves so that the even lane stores the column pair
                // of rows 4 m + lane / 16 and the odd lane that of rows 4 m + 2 + lane / 16 as one 32-bit word each (one half per lane
                // and element cost ViT-B/16's [768 → 2304] at 1576 rows 58.4 → 61.4 us, RTX 4090).
                uint hv[8];
                [ForceUnroll]
                for (uint e = 0; e < 8; e++)
                {
                    uint w = lane + e * 32;
                    uint t = t0 + GEMM_ROW(i) + w / 16;
                    float val = MM_STORE(gC[sg * 256 + w] * xr[e] * wr, t, n);
                    hv[e] = f32tof16(val);
#if Y_HALF == 1
                    if (t < p.T && n < N) yb[uint64_t(t) * Y_STRIDE + n] = val;
#elif Y_HALF_F32 > Y_HALF_C0
                    // Y_HALF 2 with f32 query columns (Y_HALF_F32, #1720): those below the K / V columns too.
                    if (t < p.T && n < Y_HALF_F32) yb[uint64_t(t) * Y_STRIDE + n] = val;
#endif
                }
                bool odd = (lane & 1) != 0;
                [ForceUnroll]
                for (uint m = 0; m < 4; m++)
                {
                    uint x = WaveReadLaneAt(odd ? hv[2 * m] : hv[2 * m + 1], lane ^ 1);
                    uint t = t0 + GEMM_ROW(i) + 2 * (odd ? 2 * m + 1 : 2 * m) + lane / 16;
                    uint nc = n & ~1u;
                    uint word = odd ? x | (hv[2 * m + 1] << 16) : hv[2 * m] | (x << 16);
                    if (t < p.T && nc < N) *(uint*)(p.yh + (uint64_t(t) * (N - Y_HALF_C0) + (nc - Y_HALF_C0)) * 2) = word;
                }
                GroupMemoryBarrierWithWaveSync();
                continue;
            }
#endif
            [ForceUnroll]
            for (uint e = 0; e < 8; e++)
            {
                uint w = lane + e * 32;
                uint t = t0 + GEMM_ROW(i) + w / 16;
                if (t < p.T && n < N) yb[uint64_t(t) * Y_STRIDE + n] = MM_STORE(gC[sg * 256 + w] * xr[e] * wr, t, n);
            }
            GroupMemoryBarrierWithWaveSync();
        }
    }
#endif
    #undef SPLIT_ROW_BYTES
    #undef YS_STORE
    #undef YS_ARG
    return;
#endif
#if !GEMM_FRAG8   // (GEMM_FRAG8 returned above; the forms below keep 16x16 accumulators)
#if DUAL && MOE
    // Expert-grouped: fragments j and j + 1 hold the products of w and w2 for the same 16 outputs, columns n0 + (wn + j * 16) / 2,
    // of the tile's rows (items gItem). Both pass through the subgroup's shared slice, so each lane knows the row and column of
    // its values; ranged rows are unscaled before the epilogue MOE_EPI(m0, m1, e, n) (defined by the including source).
    [ForceUnroll]
    for (int i = 0; i < FRAG_M; i++)
    {
        [ForceUnroll]
        for (int j = 0; j < FRAG_N; j += 2)
        {
            uint tRow = GEMM_ROW(i), nCol = n0 + (wn + j * 16) / 2;
            float m0[8];
            acc[i][j].Store<CoopMatMatrixLayout.RowMajor>(gC, sg * 256, 16u);
            GroupMemoryBarrierWithWaveSync();
            [ForceUnroll] for (uint e = 0; e < 8; e++) m0[e] = gC[sg * 256 + lane + e * 32];
            GroupMemoryBarrierWithWaveSync();
            acc[i][j + 1].Store<CoopMatMatrixLayout.RowMajor>(gC, sg * 256, 16u);
            GroupMemoryBarrierWithWaveSync();
            [ForceUnroll]
            for (uint e = 0; e < 8; e++)
            {
                uint w = lane + e * 32, t = tRow + w / 16, n = nCol + w % 16;
                float m1 = gC[sg * 256 + w];
                if (t < tileRows && n < N)
                {
#if MOE_RANGED
                    float inv = gRowInverse[t];
                    float v = MOE_EPI(m0[e] * inv, m1 * inv, expert, n);
#else
                    float v = MOE_EPI(m0[e], m1, expert, n);
#endif
#if MOE_Y16
                    // The sorted store (as gemm_moe_native.cu's NM_Y16): the value as the next expert GEMM's input, f16 at the
                    // row's sorted position. MOE_Y16_RS (row-ranged rows): a value of 2^15 or more is stored as an f16 infinity
                    // with its f32 value at y[o, n], and the row's scale word set to 1 for moe_range_fixup.
                    uint64_t o = uint64_t(rowOff + t);
                    uint h = f32tof16(v);
#ifdef MOE_Y16_RS
                    if (abs(v) >= 32768.0)
                    {
                        h = 0x7C00u;
                        yb[o * N + n] = v;
                        *(uint*)(p.y16 + MOE_Y16_RS + o * 4) = 1u;
                    }
#endif
                    *(uint16_t*)(p.y16 + (o * N + n) * 2) = uint16_t(h);
#else
                    yb[uint64_t(gItem[t]) * N + n] = v;
#endif
                }
            }
            GroupMemoryBarrierWithWaveSync();
        }
    }
    return;
#elif DUAL && SPLITK > 1
    // Batch-invariant pairs, split-K (#1584): fragments j and j + 1 hold the partial sums of w and w2 over slice gid.z for the same 16 outputs,
    // columns n0 + (wn + j * 16) / 2: those of w into slice gid.z of the partials [SPLITK][T][N] (yb), those of w2 into slice gid.z of the second
    // [SPLITK][T][N] after them. splitk_reduce_dual sums each set as splitk_reduce does and applies epi2 on the two sums.
    float* yb2 = yb + uint64_t(SPLITK) * p.T * N;
    [ForceUnroll]
    for (int i = 0; i < FRAG_M; i++)
    {
        [ForceUnroll]
        for (int j = 0; j < FRAG_N; j += 2)
        {
            uint tRow = t0 + GEMM_ROW(i), nCol = n0 + (wn + j * 16) / 2;
            if (nCol >= N)
            {
                continue;   // a tile past the last output (N not a multiple of GBN_OUT)
            }
            if (tRow + 16 <= p.T && nCol + 16 <= N)
            {
                acc[i][j].Store<CoopMatMatrixLayout.RowMajor>(yb + uint64_t(tRow) * N + nCol, 0u, N);
                acc[i][j + 1].Store<CoopMatMatrixLayout.RowMajor>(yb2 + uint64_t(tRow) * N + nCol, 0u, N);
                continue;
            }
            acc[i][j].Store<CoopMatMatrixLayout.RowMajor>(gC, sg * 256, 16u);
            GroupMemoryBarrierWithWaveSync();
            [ForceUnroll]
            for (uint e = 0; e < 8; e++)
            {
                uint w = lane + e * 32, t = tRow + w / 16, n = nCol + w % 16;
                if (t < p.T && n < N) yb[uint64_t(t) * N + n] = gC[sg * 256 + w];
            }
            GroupMemoryBarrierWithWaveSync();
            acc[i][j + 1].Store<CoopMatMatrixLayout.RowMajor>(gC, sg * 256, 16u);
            GroupMemoryBarrierWithWaveSync();
            [ForceUnroll]
            for (uint e = 0; e < 8; e++)
            {
                uint w = lane + e * 32, t = tRow + w / 16, n = nCol + w % 16;
                if (t < p.T && n < N) yb2[uint64_t(t) * N + n] = gC[sg * 256 + w];
            }
            GroupMemoryBarrierWithWaveSync();
        }
    }
    return;
#elif DUAL && (GEMM_SLICES > 1 || DUAL_STAGED)
    // Batch-invariant pairs (#1584): the sums of w (fragment j) and w2 (fragment j + 1) for the same 16 outputs, columns n0 + (wn + j * 16) / 2 —
    // with GEMM_SLICES the slice totals (as splitk_reduce sums the split-K partials), else the unsplit products — pass through the subgroup's
    // shared slice, so each lane knows its row: the row-ranged copy's inverse row scale (X_RS) is applied to both, as splitk_reduce or
    // f16_range_unscale does after the separate products, then epi2, the elementwise group's expression, into rows of Y_STRIDE.
#if GEMM_SLICES > 1
    #define DUAL_SUM sliceTotal
#else
    #define DUAL_SUM acc
#endif
    [ForceUnroll]
    for (int i = 0; i < FRAG_M; i++)
    {
        [ForceUnroll]
        for (int j = 0; j < FRAG_N; j += 2)
        {
            uint tRow = t0 + GEMM_ROW(i), nCol = n0 + (wn + j * 16) / 2;
            if (nCol >= N)
            {
                continue;   // a tile past the last output (N not a multiple of GBN_OUT)
            }
            float m0[8];
            DUAL_SUM[i][j].Store<CoopMatMatrixLayout.RowMajor>(gC, sg * 256, 16u);
            GroupMemoryBarrierWithWaveSync();
            [ForceUnroll] for (uint e = 0; e < 8; e++) m0[e] = gC[sg * 256 + lane + e * 32];
            GroupMemoryBarrierWithWaveSync();
            DUAL_SUM[i][j + 1].Store<CoopMatMatrixLayout.RowMajor>(gC, sg * 256, 16u);
            GroupMemoryBarrierWithWaveSync();
            [ForceUnroll]
            for (uint e = 0; e < 8; e++)
            {
                uint w = lane + e * 32, t = tRow + w / 16, n = nCol + w % 16;
                float m1 = gC[sg * 256 + w];
                if (t < p.T && n < N)
                {
                    float s0 = m0[e];
#ifdef X_RS
                    float inv = f16_range_inverse(*(uint*)(uint64_t(p.x) + X_RS + uint64_t(t) * 4));
                    s0 *= inv;
                    m1 *= inv;
#endif
                    yb[uint64_t(t) * Y_STRIDE + n] = epi2(s0, m1);
                }
            }
            GroupMemoryBarrierWithWaveSync();
        }
    }
    #undef DUAL_SUM
    return;
#elif DUAL
    // Fragments j and j + 1 hold the products of w and w2 for the same 16 outputs, columns n0 + (wn + j * 16) / 2.
#if DUAL_Y16_RANGE
    // The largest magnitude of the subgroup's outputs: from 2^15 on, it raises the flags of all the subgroup's rows (a bound
    // of each such row's largest value, which is all the fixup needs).
    float rangeMax = 0;
#endif
    [ForceUnroll]
    for (int i = 0; i < FRAG_M; i++)
    {
        [ForceUnroll]
        for (int j = 0; j < FRAG_N; j += 2)
        {
            Acc2 r = Acc2(0.0);
            [ForceUnroll] for (uint e = 0; e < 8; e++) r[e] = epi2(acc[i][j][e], acc[i][j + 1][e]);
            uint tRow = t0 + GEMM_ROW(i), nCol = n0 + (wn + j * 16) / 2;
            if (nCol >= N)
            {
                continue;   // a tile past the last output (N not a multiple of GBN_OUT)
            }
#if DUAL_Y16
#if DUAL_Y16_RANGE
            [ForceUnroll] for (uint e = 0; e < 8; e++) rangeMax = max(rangeMax, abs(r[e]));
#endif
            if (tRow + 16 <= p.T && nCol + 16 <= N)
            {
                AccH2 h = AccH2(r);
                h.Store<CoopMatMatrixLayout.RowMajor>((half*)p.y16 + uint64_t(tRow) * N + nCol, 0u, N);
            }
            else
            {
                r.Store<CoopMatMatrixLayout.RowMajor>(gC, sg * 256, 16u);
                GroupMemoryBarrierWithWaveSync();
                [ForceUnroll]
                for (uint e = 0; e < 8; e++)
                {
                    uint w = lane + e * 32, t = tRow + w / 16, n = nCol + w % 16;
                    if (t < p.T && n < N) *(uint16_t*)(p.y16 + (uint64_t(t) * N + n) * 2) = uint16_t(f32tof16(gC[sg * 256 + w]));
                }
                GroupMemoryBarrierWithWaveSync();
            }
#endif
            if (tRow + 16 <= p.T && nCol + 16 <= N)
            {
                r.Store<CoopMatMatrixLayout.RowMajor>(yb + uint64_t(tRow) * Y_STRIDE + nCol, 0u, Y_STRIDE);
                continue;
            }
            r.Store<CoopMatMatrixLayout.RowMajor>(gC, sg * 256, 16u);
            GroupMemoryBarrierWithWaveSync();
            [ForceUnroll]
            for (uint e = 0; e < 8; e++)
            {
                uint w = lane + e * 32;
                uint t = tRow + w / 16;
                uint n = nCol + w % 16;
                if (t < p.T && n < N) yb[uint64_t(t) * Y_STRIDE + n] = gC[sg * 256 + w];
            }
            GroupMemoryBarrierWithWaveSync();
        }
    }
#if DUAL_Y16_RANGE
    if (WaveActiveAnyTrue(rangeMax >= 32768.0))
    {
        rangeMax = WaveActiveMax(rangeMax);
        for (uint r = lane; r < FRAG_M * 16; r += 32)
        {
            if (t0 + wm + r < p.T) InterlockedMax(p.y16_flags[t0 + wm + r], asuint(rangeMax));
        }
    }
#endif
    return;
#endif
#if MULTI > 1 && SPLITK == 1
    // Unsplit multi-output form (splitk.slang MULTI without SPLITK): the tile's columns are columns n0 - nBase of one member's dense
    // rows of nMember. With MULTI_BIAS its bias row is replicated into a 16 x 16 tile per fragment column and added on the accumulators.
    float* my = p.yout;
    uint nBase = 0, nMember = MULTI_N0;
#if MULTI_BIAS
    float* mb = p.mb0;
#endif
    if (n0 >= MULTI_O1)
    {
        my = p.yout1; nBase = MULTI_O1; nMember = MULTI_N1;
#if MULTI_BIAS
        mb = p.mb1;
#endif
    }
#if MULTI > 2
    if (n0 >= MULTI_O2)
    {
        my = p.yout2; nBase = MULTI_O2; nMember = MULTI_N2;
#if MULTI_BIAS
        mb = p.mb2;
#endif
    }
#endif
    [ForceUnroll]
    for (int j = 0; j < FRAG_N; j++)
    {
        uint nCol = n0 - nBase + wn + j * 16;
#if MULTI_BIAS
        [ForceUnroll]
        for (uint e = 0; e < 8; e++)
        {
            uint c = nCol + (lane + e * 32) % 16;
            gC[sg * 256 + lane + e * 32] = c < nMember ? mb[c] : 0.0;
        }
        GroupMemoryBarrierWithWaveSync();
        Acc2 bm = Acc2.Load<CoopMatMatrixLayout.RowMajor>(gC, sg * 256, 16u);
        GroupMemoryBarrierWithWaveSync();
#endif
        [ForceUnroll]
        for (int i = 0; i < FRAG_M; i++)
        {
            uint tRow = t0 + GEMM_ROW(i);
#if MULTI_BIAS
            acc[i][j] = bm + acc[i][j];
#endif
            if (tRow + 16 <= p.T && nCol + 16 <= nMember)
            {
                acc[i][j].Store<CoopMatMatrixLayout.RowMajor>(my + uint64_t(tRow) * nMember + nCol, 0u, nMember);
                continue;
            }
            acc[i][j].Store<CoopMatMatrixLayout.RowMajor>(gC, sg * 256, 16u);
            GroupMemoryBarrierWithWaveSync();
            [ForceUnroll]
            for (uint e = 0; e < 8; e++)
            {
                uint w = lane + e * 32, t = tRow + w / 16, n = nCol + w % 16;
                if (t < p.T && n < nMember) my[uint64_t(t) * nMember + n] = gC[sg * 256 + w];
            }
            GroupMemoryBarrierWithWaveSync();
        }
    }
    return;
#endif
#if GEMM_SLICES > 1
    // The reduction's store (splitk_reduce): the total times the row-ranged copy's inverse row scale (X_RS), then MM_STORE, into rows of
    // Y_STRIDE; staged through the subgroup's shared slice.
    [ForceUnroll]
    for (int i = 0; i < FRAG_M; i++)
    {
        [ForceUnroll]
        for (int j = 0; j < FRAG_N; j++)
        {
            sliceTotal[i][j].Store<CoopMatMatrixLayout.RowMajor>(gC, sg * 256, 16u);
            GroupMemoryBarrierWithWaveSync();
            [ForceUnroll]
            for (uint e = 0; e < 8; e++)
            {
                uint w = lane + e * 32;
                uint t = t0 + GEMM_ROW(i) + w / 16;
                uint n = n0 + wn + j * 16 + w % 16;
                if (t < p.T && n < N)
                {
                    float s = gC[sg * 256 + w];
#ifdef X_RS
                    s *= f16_range_inverse(*(uint*)(uint64_t(p.x) + X_RS + uint64_t(t) * 4));
#endif
                    p.y[uint64_t(t) * Y_STRIDE + n] = MM_STORE(s, t, n);
                }
            }
            GroupMemoryBarrierWithWaveSync();
        }
    }
    return;
#endif
#if MM_EPI && !SPLITK_FUSED
#if MOE || SPLITK != 1
#error "gemm_cm2's unsplit store epilogue (MM_EPI without GEMM_SPLIT) is the single-matrix form without experts or a K split"
#endif
#if MM_EPI_F16 && N % 2 != 0
#error "gemm_cm2's f16 copy (MM_EPI_F16) needs an even N"
#endif
#if MM_EPI_DIRECT
    // Unsplit with a store epilogue on the accumulator registers (#1745; cuda_mma.slang, on SPIR-V the cooperative-matrix elements of
    // DeviceFeatures.MatrixMmaLayout devices, verified once by ACC_PROBE): element e of lane 4 g + c is, of fragment (i, j), row
    // g + 8 (e >> 2), column 2 c + (e & 1) + 8 ((e >> 1) & 1). The row-ranged copy's (X_RS) inverse row scale and the group apply to
    // each element as in the staged form below (same arithmetic, same results), in place; whole 16x16 tiles then leave with the
    // cooperative-matrix stores (the f16 copy as a half accumulator of the same f32tof16 bits), edge tiles element by element. The
    // staged form cost ViT-B/16 fp16 b8 (RTX 4090, Vulkan) [768 -> 2304] + bias 1 us and [768 -> 3072] + GELU + f16 copy 1 us
    // (docs/benchmarks/1745.md). Epilogue operands over the output columns (kind 1, a bias) are loaded once for all rows (as ysa).
    float eda[3][FRAG_N][4];
    [ForceUnroll]
    for (int j = 0; j < FRAG_N; j++)
    {
        [ForceUnroll]
        for (uint q = 0; q < 4; q++)
        {
            uint n = min(n0 + wn + j * 16 + 8 * (q >> 1) + 2 * (lane % 4) + (q & 1), uint(N) - 1);
            eda[0][j][q] = 0; eda[1][j][q] = 0; eda[2][j][q] = 0;
#if MM_EPI_ARGS > 0
            if (MM_EPI_K0 == 1) eda[0][j][q] = p.e0[n];
#endif
#if MM_EPI_ARGS > 1
            if (MM_EPI_K1 == 1) eda[1][j][q] = p.e1[n];
#endif
#if MM_EPI_ARGS > 2
            if (MM_EPI_K2 == 1) eda[2][j][q] = p.e2[n];
#endif
        }
    }
    // The f16 copy's whole tiles as a half accumulator need 16-byte rows (N % 8 == 0); otherwise element by element.
#if MM_EPI_F16 && N % 8 != 0
    #define ED_WHOLE_H 0
#else
    #define ED_WHOLE_H 1
#endif
    #define ED_ARG(e, kind, a, j, q, t, n) ((kind) == 1 ? eda[a][j][q] : mm_epi_arg(p.e, kind, t, n))
#if MM_EPI_ARGS > 2
    #define ED_STORE(v, t, n, j, q) mm_epi(v, ED_ARG(e0, MM_EPI_K0, 0, j, q, t, n), ED_ARG(e1, MM_EPI_K1, 1, j, q, t, n), ED_ARG(e2, MM_EPI_K2, 2, j, q, t, n) MM_EPI_SCALARS_READ)
#elif MM_EPI_ARGS > 1
    #define ED_STORE(v, t, n, j, q) mm_epi(v, ED_ARG(e0, MM_EPI_K0, 0, j, q, t, n), ED_ARG(e1, MM_EPI_K1, 1, j, q, t, n), 0.0 MM_EPI_SCALARS_READ)
#elif MM_EPI_ARGS > 0
    #define ED_STORE(v, t, n, j, q) mm_epi(v, ED_ARG(e0, MM_EPI_K0, 0, j, q, t, n), 0.0, 0.0 MM_EPI_SCALARS_READ)
#else
    #define ED_STORE(v, t, n, j, q) mm_epi(v, 0.0, 0.0, 0.0 MM_EPI_SCALARS_READ)
#endif
    [ForceUnroll]
    for (int i = 0; i < FRAG_M; i++)
    {
        uint tRow = t0 + GEMM_ROW(i);
        // The lane's rows g and g + 8, clamped for the operand reads of rows past the batch (whose values are not stored).
        uint tc[2] = { min(tRow + lane / 4, p.T - 1), min(tRow + lane / 4 + 8, p.T - 1) };
#ifdef X_RS
        float inverse[2] = { f16_range_inverse(*(uint*)(uint64_t(p.x) + X_RS + uint64_t(tc[0]) * 4)),
                             f16_range_inverse(*(uint*)(uint64_t(p.x) + X_RS + uint64_t(tc[1]) * 4)) };
#endif
#if MM_EPI_F16_RANGE
        float big[2] = { 0.0, 0.0 };
#endif
        [ForceUnroll]
        for (int j = 0; j < FRAG_N; j++)
        {
            uint nCol = n0 + wn + j * 16;
            bool whole = ED_WHOLE_H && tRow + 16 <= p.T && nCol + 16 <= N;
#if MM_EPI_F16
            AccH2 hv = AccH2(0.0h);
#endif
            [ForceUnroll]
            for (uint e = 0; e < 8; e++)
            {
                uint t = tRow + lane / 4 + 8 * (e >> 2), n = nCol + 8 * ((e >> 1) & 1) + 2 * (lane % 4) + (e & 1);
                float s = acc[i][j][e];
#ifdef X_RS
                s *= inverse[e >> 2];
#endif
                float v = ED_STORE(s, tc[e >> 2], min(n, uint(N) - 1), j, e & 3);
                acc[i][j][e] = v;
#if MM_EPI_F16
                uint hb = f32tof16(v);
                hv[e] = asfloat16(uint16_t(hb));
                bool live = t < p.T && n < N;
#if MM_EPI_F16_RANGE
                if (live) big[e >> 2] = max(big[e >> 2], abs(v));
#endif
#if MM_EPI_F16 == 2
                // Only the values whose f16 reaches 2^15 (f16_range_fixup reads those from y).
                if (live && (hb & 0x7FFFu) >= 0x7800u) yb[uint64_t(t) * Y_STRIDE + n] = v;
#endif
#endif
            }
            if (whole)
            {
#if MM_EPI_F16
                hv.Store<CoopMatMatrixLayout.RowMajor>((half*)(p.yh16 + (uint64_t(tRow) * N + nCol) * 2), 0u, N);
#endif
#if MM_EPI_F16 != 2
                acc[i][j].Store<CoopMatMatrixLayout.RowMajor>(yb + uint64_t(tRow) * Y_STRIDE + nCol, 0u, Y_STRIDE);
#endif
                continue;
            }
            [ForceUnroll]
            for (uint e = 0; e < 8; e++)
            {
                uint t = tRow + lane / 4 + 8 * (e >> 2), n = nCol + 8 * ((e >> 1) & 1) + 2 * (lane % 4) + (e & 1);
                if (t < p.T && n < N)
                {
#if MM_EPI_F16
                    *(uint16_t*)(p.yh16 + (uint64_t(t) * N + n) * 2) = asuint16(hv[e]);
#endif
#if MM_EPI_F16 != 2
                    yb[uint64_t(t) * Y_STRIDE + n] = acc[i][j][e];
#endif
                }
            }
        }
#if MM_EPI_F16_RANGE
        [ForceUnroll]
        for (uint h = 0; h < 2; h++)
        {
            if (big[h] >= 32768.0) InterlockedMax(p.yh16_flags[tRow + lane / 4 + 8 * h], asuint(big[h]));
        }
#endif
    }
    #undef ED_STORE
    #undef ED_ARG
    #undef ED_WHOLE_H
#else
    // Unsplit with a store epilogue (#1707; the f16-activation GEMM of f16 / bf16 weights): each subgroup stages its accumulators
    // through its own shared slice, so each lane knows its row and column. A row-ranged copy's (X_RS) scaled rows are undone first,
    // as splitk_reduce does (f16_range_unscale does not run after these launches): the group must see the unscaled products.
#if MM_EPI_F16
    // With the f16 copy (#1708) each lane takes two adjacent columns of a row (one f16 word, one 8-byte f32 store).
    [ForceUnroll]
    for (int i = 0; i < FRAG_M; i++)
    {
        [ForceUnroll]
        for (int j = 0; j < FRAG_N; j++)
        {
            acc[i][j].Store<CoopMatMatrixLayout.RowMajor>(gC, sg * 256, 16u);
            GroupMemoryBarrierWithWaveSync();
            [ForceUnroll]
            for (uint e = 0; e < 4; e++)
            {
                uint w = (lane + e * 32) * 2;
                uint t = t0 + GEMM_ROW(i) + w / 16;
                uint n = n0 + wn + j * 16 + w % 16;
                if (t < p.T && n < N)
                {
                    float s0 = gC[sg * 256 + w], s1 = gC[sg * 256 + w + 1];
#ifdef X_RS
                    float inverse = f16_range_inverse(*(uint*)(uint64_t(p.x) + X_RS + uint64_t(t) * 4));
                    s0 *= inverse;
                    s1 *= inverse;
#endif
                    float v0 = MM_STORE(s0, t, n), v1 = MM_STORE(s1, t, n + 1);
                    uint h0 = f32tof16(v0), h1 = f32tof16(v1);
                    *(uint*)(p.yh16 + (uint64_t(t) * N + n) * 2) = h0 | (h1 << 16);
#if MM_EPI_F16_RANGE
                    float big = max(abs(v0), abs(v1));
                    if (big >= 32768.0) InterlockedMax(p.yh16_flags[t], asuint(big));
#endif
                    float* yr = yb + uint64_t(t) * Y_STRIDE + n;
#if MM_EPI_F16 == 2
                    // Only the values whose f16 reaches 2^15 (f16_range_fixup reads those from y).
                    if ((h0 & 0x7FFFu) >= 0x7800u) yr[0] = v0;
                    if ((h1 & 0x7FFFu) >= 0x7800u) yr[1] = v1;
#else
                    *(float2*)yr = float2(v0, v1);
#endif
                }
            }
            GroupMemoryBarrierWithWaveSync();
        }
    }
#else
    [ForceUnroll]
    for (int i = 0; i < FRAG_M; i++)
    {
        [ForceUnroll]
        for (int j = 0; j < FRAG_N; j++)
        {
            acc[i][j].Store<CoopMatMatrixLayout.RowMajor>(gC, sg * 256, 16u);
            GroupMemoryBarrierWithWaveSync();
            [ForceUnroll]
            for (uint e = 0; e < 8; e++)
            {
                uint w = lane + e * 32;
                uint t = t0 + GEMM_ROW(i) + w / 16;
                uint n = n0 + wn + j * 16 + w % 16;
                if (t < p.T && n < N)
                {
                    float s = gC[sg * 256 + w];
#ifdef X_RS
                    s *= f16_range_inverse(*(uint*)(uint64_t(p.x) + X_RS + uint64_t(t) * 4));
#endif
                    yb[uint64_t(t) * Y_STRIDE + n] = MM_STORE(s, t, n);
                }
            }
            GroupMemoryBarrierWithWaveSync();
        }
    }
#endif
#endif
    return;
#endif
#if SPLITK_FUSED
    // The partial slices are dense rows of N (the reduction reads them so); the last workgroup of the tile reduces it.
    #define GEMM_PART_STRIDE N
    #define GEMM_PART_STORE(ptr, value) XWG_STORE(ptr, value)
    #define GEMM_PART_STORE_MATRIX(m, ptr) XWG_STORE_MATRIX(m, ptr, GEMM_PART_STRIDE)
    #define GEMM_FINISH SPLITK_FINISH(p, tid, GTHREADS, GBM, GBN, gid.y * ((N + GBN - 1) / GBN) + gid.x, t0, n0)
#else
    #define GEMM_PART_STRIDE Y_STRIDE
    #define GEMM_PART_STORE(ptr, value) *(ptr) = (value)
    #define GEMM_PART_STORE_MATRIX(m, ptr) (m).Store<CoopMatMatrixLayout.RowMajor>(ptr, 0u, GEMM_PART_STRIDE)
    #define GEMM_FINISH
#endif
    if (!MOE && t0 + GBM <= p.T && (N % GBN == 0 || n0 + GBN <= N))
    {
        [ForceUnroll] for (int i = 0; i < FRAG_M; i++) [ForceUnroll] for (int j = 0; j < FRAG_N; j++)
            GEMM_PART_STORE_MATRIX(acc[i][j], yb + uint64_t(t0 + GEMM_ROW(i)) * GEMM_PART_STRIDE + n0 + wn + j * 16);
        GEMM_FINISH
        return;
    }
    // Partial tile: each subgroup stages its accumulators through its own shared slice.
    [ForceUnroll]
    for (int i = 0; i < FRAG_M; i++)
    {
        [ForceUnroll]
        for (int j = 0; j < FRAG_N; j++)
        {
            acc[i][j].Store<CoopMatMatrixLayout.RowMajor>(gC, sg * 256, 16u);
            GroupMemoryBarrierWithGroupSync();
            [ForceUnroll]
            for (uint e = 0; e < 8; e++)
            {
                uint w = lane + e * 32;
                uint t = t0 + GEMM_ROW(i) + w / 16;
                uint n = n0 + wn + j * 16 + w % 16;
#if MOE
#if MOE_RANGED
                if (t < tileRows && n < N) yb[uint64_t(gItem[t]) * N + n] = MOE_STORE1(gC[sg * 256 + w] * gRowInverse[t], expert, n, gItem[t]);
#else
                if (t < tileRows && n < N) yb[uint64_t(gItem[t]) * N + n] = MOE_STORE1(gC[sg * 256 + w], expert, n, gItem[t]);
#endif
#else
                if (t < p.T && n < N) GEMM_PART_STORE(yb + uint64_t(t) * GEMM_PART_STRIDE + n, gC[sg * 256 + w]);
#endif
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
    GEMM_FINISH
    #undef GEMM_FINISH
    #undef GEMM_PART_STRIDE
    #undef GEMM_PART_STORE
    #undef GEMM_PART_STORE_MATRIX
#endif   // !GEMM_FRAG8
}
#undef GEMM_ROW
#endif   // KERNEL_GEMM_CM2 entry
#include "matmul_skinny.slang"
#endif

#ifdef KERNEL_SPLITK_REDUCE
// Sums the SPLITK partial results of gemm_cm2 (x = partials [SPLITK][T][N]) into y. With X_RS, w is the row-ranged f16 copy the
// GEMM read, whose row scales are undone here.
[shader("compute")]
[numthreads(256, 1, 1)]
void splitk_reduce(uint3 dtid : SV_DispatchThreadID, uniform Params p)
{
    uint64_t i = dtid.x, total = uint64_t(p.T) * N;
#if Y_HALF && (Y_SPLIT || MULTI > 1)
#error "splitk_reduce with Y_HALF takes no block-split rows and no multi-output form"
#endif
#if SPLITK_Y0 && Y_SPLIT
#error "splitk_reduce with SPLITK_Y0 takes only the plain store"
#endif
#if Y_SPLIT
#if N % 32 != 0 || MULTI > 1 || defined(X_RS)
#error "splitk_reduce with Y_SPLIT needs N % 32 == 0, no multi-output form and no row-ranged x"
#endif
    // Four adjacent columns per thread (the lowering launches T N / 4 threads), so 8 consecutive lanes are one 32-column block of a
    // row (N % 32 == 0): its largest magnitude by three exchanges, then each thread's hi (and lo) halves as one 8-byte store each.
    // One column per thread (32 lanes per block, five exchanges and a lane-pair swap) cost 9.0 against 6.4 us for the f32 reduction
    // of convnext-tiny's [768 → 3072] GELU at 392 rows (RTX 4090, #835).
    i *= 4;
    bool live = i < total;
    float4 s4 = 0;
    if (live)
    {
        [ForceUnroll] for (uint z = 0; z < SPLITK; z++) s4 += *(float4*)(p.x + z * total + i);
    }
    uint lane = WaveGetLaneIndex();
    uint64_t t = i / N, n = i % N;
    float v[4] = { 0, 0, 0, 0 };
    if (live)
    {
        v[0] = MM_STORE(s4.x, t, uint(n)); v[1] = MM_STORE(s4.y, t, uint(n + 1)); v[2] = MM_STORE(s4.z, t, uint(n + 2)); v[3] = MM_STORE(s4.w, t, uint(n + 3));
    }
#if Y_SPLIT == 1
    if (live) *(float4*)(p.y + t * Y_STRIDE + n) = float4(v[0], v[1], v[2], v[3]);
#endif
    float m = max(max(abs(v[0]), abs(v[1])), max(abs(v[2]), abs(v[3])));
    [ForceUnroll] for (uint d = 1; d < 8; d <<= 1) m = max(m, WaveReadLaneAt(m, lane ^ d));
    if (!live) return;
    float sc = split_scale(m);
    uint lo0, lo1;
    uint hi0 = split_h2(v[0] * sc, v[1] * sc, lo0), hi1 = split_h2(v[2] * sc, v[3] * sc, lo1);
    addr_t row = uint64_t(p.ys) + t * Y_SPLIT_ROW_BYTES(N);
    *(uint2*)(row + n * 2) = uint2(hi0, hi1);
#if Y_SPLIT_HALVES == 2
    *(uint2*)(row + (uint64_t(N) + n) * 2) = uint2(lo0, lo1);
#endif
    if (n % 32 == 0) *(float*)(row + 2 * Y_SPLIT_HALVES * uint64_t(N) + (n / 32) * 4) = 1.0 / sc;
#else
    if (i >= total) return;
#if SPLITK_Y0
#if MULTI > 1 || MM_EPI || Y_HALF || MM_EPI_F16 || defined(X_RS)
#error "splitk_reduce with SPLITK_Y0 takes only the plain store"
#endif
    // Slice 0's raw sum is in y (#2700), the partials hold slices 1 .. SPLITK - 1: 0 + s0 is s0, so the sum is the one from zero.
    float s = p.y[(i / N) * Y_STRIDE + i % N];
    [ForceUnroll] for (uint z = 0; z + 1 < SPLITK; z++) s += p.x[z * total + i];
#else
    float s = 0;
    [ForceUnroll] for (uint z = 0; z < SPLITK; z++) s += p.x[z * total + i];
#endif
#ifdef X_RS
    // The GEMM read a row-ranged f16 copy of its activations (common.slang, f16_range_scale), bound as w here.
    s *= f16_range_inverse(*(uint*)(uint64_t(p.w) + X_RS + (i / N) * 4));
#endif
#if MULTI > 1
    // The partials of a multi-output GEMM (splitk.slang): each column goes to its matrix's output, with its bias.
    MULTI_STORE(p, s, i / N, uint(i % N))
#elif MM_EPI && MM_EPI_YSPLIT
    // gemm_mmq's column members (#1746): each column through its member's group into the member's output.
    mm_store_split(p, i / N, uint(i % N), s);
#elif Y_HALF
    y_half_store(p.y, Y_HALF_PTR(p), i / N, uint(i % N), MM_STORE(s, i / N, uint(i % N)));
#elif MM_EPI_F16
    // The group's output also as the next f16 GEMM's copy (#1748, as gemm_cm2's unsplit MM_EPI_F16 store): dense rows of N halves,
    // with MM_EPI_F16_RANGE unscaled + the row's flag from 2^15 on; MM_EPI_F16 2 keeps only the f32 values whose f16 reaches 2^15.
    {
        uint64_t t = i / N;
        uint n = uint(i % N);
        float v = MM_STORE(s, t, n);
        uint h = f32tof16(v);
        *(uint16_t*)(p.yh16 + i * 2) = uint16_t(h);
#if MM_EPI_F16_RANGE
        if (abs(v) >= 32768.0) InterlockedMax(p.yh16_flags[t], asuint(abs(v)));
#endif
        if (MM_EPI_F16 == 1 || (h & 0x7FFFu) >= 0x7800u) p.y[t * Y_STRIDE + n] = v;
    }
#else
    p.y[(i / N) * Y_STRIDE + i % N] = MM_STORE(s, i / N, uint(i % N));
#endif
#endif   // Y_SPLIT
}
#endif

#ifdef KERNEL_SPLITK_REDUCE_DUAL
// Batch-invariant gate / up pairs (#1584): sums the two partial sets of the split-K dual gemm_cm2 (x = partials [2][SPLITK][T][N]: w's,
// then w2's) each as splitk_reduce does (from zero, in slice order), undoes the row-ranged copy's row scale (X_RS; w is that copy then)
// on both sums and stores epi2 (the elementwise group's expression, defined by the including source) into rows of Y_STRIDE.
[shader("compute")]
[numthreads(256, 1, 1)]
void splitk_reduce_dual(uint3 dtid : SV_DispatchThreadID, uniform Params p)
{
#if !DUAL || !defined(SPLITK) || Y_SPLIT || MULTI > 1 || MM_EPI
#error "splitk_reduce_dual needs DUAL and SPLITK, no Y_SPLIT, multi-output form or matmul epilogue"
#endif
    uint64_t i = dtid.x, total = uint64_t(p.T) * N;
    if (i >= total) return;
    float s0 = 0, s1 = 0;
    [ForceUnroll] for (uint z = 0; z < SPLITK; z++) s0 += p.x[z * total + i];
    [ForceUnroll] for (uint z = 0; z < SPLITK; z++) s1 += p.x[(SPLITK + z) * total + i];
#ifdef X_RS
    float inv = f16_range_inverse(*(uint*)(uint64_t(p.w) + X_RS + (i / N) * 4));
    s0 *= inv;
    s1 *= inv;
#endif
    p.y[(i / N) * Y_STRIDE + i % N] = epi2(s0, s1);
}
#endif

#ifdef KERNEL_GEMM_NV2
// ---------------------------------------------------------------------------------------------
// Large GEMM on workgroup-scope cooperative matrices (DeviceFeatures.MatrixWorkgroup, VK_NV_cooperative_matrix2).
// The device loads the operand tiles itself through tensor layouts: activations as f16 rows (X_F16, X_STRIDE),
// weights with a transposed view and, for block formats, a decode function. Out-of-range rows/columns are
// clamped to zero on load and dropped on store, so partial tiles need no special path.
// Workgroup: 256 invocations computing NV_BT tokens x NV_BN rows of y. SPLITK as in gemm_cm2.
// Weight formats: f16, q8_0, q8_0r. Requires K % NV_BK == 0.
using namespace linalg;
#ifndef NV_BT
#define NV_BT 128
#endif
#ifndef NV_BN
#define NV_BN 256
#endif
#ifndef NV_BK
#define NV_BK 64
#endif
typealias NvA = CoopMat<half, MemoryScope.Workgroup, NV_BT, NV_BK, CoopMatMatrixUse.MatrixA>;
typealias NvB = CoopMat<half, MemoryScope.Workgroup, NV_BK, NV_BN, CoopMatMatrixUse.MatrixB>;
typealias NvC = CoopMat<float, MemoryScope.Workgroup, NV_BT, NV_BN, CoopMatMatrixUse.MatrixAccumulator>;

#if WFMT == FMT_Q8_0R
// One repacked row is one block: [K/32 f16 scales][K int8].
struct NvWBlock { uint16_t d[K / 32]; int8_t q[K]; };
half nv_decode(NvWBlock* b, uint32_t blockCoord[2], uint32_t c[2])
{
    return bit_cast<half>(b.d[c[1] >> 5]) * half(b.q[c[1]]);
}
#define NV_BLOCK K
#elif WFMT == FMT_Q8_0
struct NvWBlock { uint16_t d; int8_t q[32]; };
half nv_decode(NvWBlock* b, uint32_t blockCoord[2], uint32_t c[2])
{
    return bit_cast<half>(b.d) * half(b.q[c[1]]);
}
#define NV_BLOCK 32
#endif

[shader("compute")]
[numthreads(256, 1, 1)]
void gemm_nv2(uint3 gid : SV_GroupID, uniform Params p)
{
#ifdef GEMM_GROUP
    gid.xy = grouped_tile(gid.xy, (N + NV_BN - 1) / NV_BN, (p.T + NV_BT - 1) / NV_BT, GEMM_GROUP);
#endif
    uint n0 = gid.x * NV_BN, t0 = gid.y * NV_BT;
#ifndef SPLITK
#define SPLITK 1
#endif
#if SPLITK > 1
    const uint KS = ((K / NV_BK + SPLITK - 1) / SPLITK) * NV_BK;
    uint kBeg = gid.z * KS, kEnd = min(uint(K), kBeg + KS);
    float* yb = p.y + uint64_t(gid.z) * p.T * N;
#else
    uint kBeg = 0, kEnd = K;
    float* yb = p.y;
#endif
    var lx = TensorLayout<2, CoopMatClampMode.Constant>().Dimension(p.T, K).Stride(X_STRIDE, 1);
#if WFMT == FMT_F16
    var lw = TensorLayout<2, CoopMatClampMode.Constant>().Dimension(N, K).Stride(K, 1);
#else
    // Strides count blocks: one block per row for q8_0r, K/32 per row for q8_0.
    var lw = TensorLayout<2, CoopMatClampMode.Constant>().Dimension(N, K).Stride(K / NV_BLOCK, 1).BlockSize(1, NV_BLOCK);
#endif
    var wT = TensorView<2, false, 1, 0>();   // W is [N, K]; the B operand is its transpose
    NvC acc = NvC(0.0);
    for (uint k0 = kBeg; k0 < kEnd; k0 += NV_BK)
    {
        NvA a = NvA.Load((half*)p.x, NvA(0.0), lx.Slice(t0, NV_BT, k0, NV_BK));
#if WFMT == FMT_F16
        NvB b = NvB.Load((half*)p.w, NvB(0.0), lw.Slice(n0, NV_BN, k0, NV_BK), wT);
#else
        NvB b = NvB.Load((NvWBlock*)p.w, NvB(0.0), lw.Slice(n0, NV_BN, k0, NV_BK), wT, nv_decode);
#endif
        acc = coopMatMulAdd<float, false>(a, b, acc);
    }
    var ly = TensorLayout<2, CoopMatClampMode.Constant>().Dimension(p.T, N).Stride(Y_STRIDE, 1);
    acc.Store(yb, ly.Slice(t0, NV_BT, n0, NV_BN));
}
#endif
