// Expert-indexed matrix product (MatMulId): y[item, n] = sum_k x[row(item), k] * W[ids[item], n, k]
// where item = t * S + s, row(item) = PER_SLOT ? item : t (x: f32 rows with stride X_STRIDE), y dense [T*S, N].
// Specialization macros: WFMT, K, N, E (experts), S (slots), PER_SLOT, X_STRIDE, ROW_BYTES, EXPERT_BYTES, SG, plus
// per kernel: MAXTILES / TILE_M (routing), tile layout macros (grouped GEMMs).
//
// Small batches run a per-item matvec. Larger batches first group the items by expert (moe_route builds a list of
// expert tiles of up to TILE_M items plus the items sorted by expert), then one GEMM tile processes the rows of
// one expert with a single pass over that expert's weights.
//
// Routing scratch (uint): [0] = tile count, [1 + 3 i .. 3 i + 3] = tile i {expert, row offset, rows},
// [ROW_BASE + o] = item index at sorted position o. ROW_BASE = 1 + 3 * MAXTILES.
#include "common.slang"

#define ROW_BASE (1 + 3 * MAXTILES)

float dot8m(float w[8], float4 a, float4 b)
{
    return w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w + w[4] * b.x + w[5] * b.y + w[6] * b.z + w[7] * b.w;
}

#ifdef KERNEL_MOE_MATVEC
struct MvParams
{
#if HAS_GRID
    uint* grid;
#endif
    float* x;
    uint8_t* w;
    uint* ids;
    float* y;
    uint T;
};

#ifndef MV_ROWS_PER_WG
#define MV_ROWS_PER_WG 4
#endif
#ifndef MV_UNROLL
#define MV_UNROLL 2
#endif

// One subgroup per output row of one (token, slot) item.
[shader("compute")]
[numthreads(SG * MV_ROWS_PER_WG, 1, 1)]
void moe_matvec(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform MvParams p)
{
    GRID_BIND(p);
    uint lane = ltid.x % SG;
    uint row = gid.x * MV_ROWS_PER_WG + ltid.x / SG;
    uint item = gid.y;
    if (row >= N) return;
    uint e = p.ids[item];
    if (e >= E)
    {
        if (lane == 0) p.y[uint64_t(item) * N + row] = 0.0;
        return;
    }
    uint8_t* wb = rowStart(p.w, EXPERT_BYTES, e);
    float* xp = p.x + uint64_t(PER_SLOT ? item : item / S) * X_STRIDE;
    float acc = 0;
    [unroll(MV_UNROLL)]
    for (uint g = lane; g < K / 8; g += SG)
    {
        float w[8];
        load8(wb, ROW_BYTES, row, g, w);
        acc += dot8m(w, MV_F4(xp + g * 8), MV_F4(xp + g * 8 + 4));
    }
    float s = WaveActiveSum(acc);
    if (lane == 0) p.y[uint64_t(item) * N + row] = s;
}
#endif

#ifdef KERNEL_MOE_ROUTE
struct RouteParams
{
    uint* ids;
    uint* scratch;
    uint T;
};

#define RT_THREADS 256
groupshared uint rCnt[E];
groupshared uint rStart[E];
groupshared uint rCur[E];
groupshared uint rTileBase[E];

// Groups the T*S items by expert. One workgroup.
[shader("compute")]
[numthreads(RT_THREADS, 1, 1)]
void moe_route(uint3 ltid : SV_GroupThreadID, uniform RouteParams p)
{
    uint tid = ltid.x;
    uint items = p.T * S;
    for (uint e = tid; e < E; e += RT_THREADS) { rCnt[e] = 0; rCur[e] = 0; }
    GroupMemoryBarrierWithGroupSync();
    for (uint i = tid; i < items; i += RT_THREADS)
    {
        uint e = p.ids[i];
        if (e < E) { uint o; InterlockedAdd(rCnt[e], 1u, o); }
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0)
    {
        uint off = 0, t = 0;
        for (uint e = 0; e < E; e++)
        {
            uint c = rCnt[e];
            rStart[e] = off;
            rTileBase[e] = t;
            t += (c + TILE_M - 1) / TILE_M;
            off += c;
        }
        p.scratch[0] = t;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint e = tid; e < E; e += RT_THREADS)
    {
        uint c = rCnt[e];
        uint nt = (c + TILE_M - 1) / TILE_M;
        for (uint j = 0; j < nt; j++)
        {
            uint o = 1 + 3 * (rTileBase[e] + j);
            p.scratch[o] = e;
            p.scratch[o + 1] = rStart[e] + j * TILE_M;
            p.scratch[o + 2] = min(uint(TILE_M), c - j * TILE_M);
        }
    }
    for (uint i = tid; i < items; i += RT_THREADS)
    {
        uint e = p.ids[i];
        if (e < E)
        {
            uint o;
            InterlockedAdd(rCur[e], 1u, o);
            p.scratch[ROW_BASE + rStart[e] + o] = i;
        }
    }
}
#endif

#ifdef KERNEL_MOE_GATHER_X16
struct GatherParams
{
    float* x;
    uint* scratch;
    uint16_t* xs;
    uint T;
};

#ifdef Y_RS
// Row-ranged form (common.slang, f16_range_scale; Y_RS = byte offset of the scale words in xs): the activations of the grouped
// GEMMs need not be bounded (a gated FFN's product feeding the down projection), so a row whose largest magnitude reaches 2^15 is
// stored scaled and its sorted position o gets the scale word Y_RS + 4 o, which gemm_cm2 (X_SORTED with X_RS) multiplies into
// the row's outputs. Other rows are stored exactly as by the plain gather. One workgroup per sorted row (grid: x = row of the
// tile, TILE_M; y = tile).
#include "f16_range_row.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void moe_gather_x16(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform GatherParams p)
{
    uint tile = gid.y, r = gid.x, tid = ltid.x;
    if (tile >= SL_UNIFORM(p.scratch[0]) || r >= SL_UNIFORM(p.scratch[3 + 3 * tile])) return;   // before barriers (WGSL uniformity, #2146)
    uint o = p.scratch[2 + 3 * tile] + r;
    uint item = p.scratch[ROW_BASE + o];
    uint word = f16_range_row(p.x + uint64_t(PER_SLOT ? item : item / S) * X_STRIDE, uint64_t(p.xs) + uint64_t(o) * K * 2, tid);
    if (tid == 0) *(uint*)(uint64_t(p.xs) + Y_RS + uint64_t(o) * 4) = word;
}
#else
// Gathers the activation rows of the routed items in expert-sorted order as f16: xs[o, :] = half(x[row(item_o), :]) for every
// sorted position o of every expert tile (grid: y = tile, x = TILE_M * K / 8 threads of 8 values). The grouped GEMMs then read
// dense f16 rows (rowOffset + r) instead of gathering and converting f32 rows in every column tile.
[shader("compute")]
[numthreads(256, 1, 1)]
void moe_gather_x16(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform GatherParams p)
{
    uint tile = gid.y;
    if (tile >= p.scratch[0]) return;
    uint g = gid.x * 256 + ltid.x;
    uint r = g / (K / 8), c = (g % (K / 8)) * 8;
    if (r >= p.scratch[3 + 3 * tile]) return;
    uint o = p.scratch[2 + 3 * tile] + r;
    uint item = p.scratch[ROW_BASE + o];
    float* xp = p.x + uint64_t(PER_SLOT ? item : item / S) * X_STRIDE + c;
    float4 a = CV_F4(xp), b = CV_F4(xp + 4);
    CV_ST16(p.xs + uint64_t(o) * K + c, uint4(f32tof16(a.x) | (f32tof16(a.y) << 16), f32tof16(a.z) | (f32tof16(a.w) << 16),
                                              f32tof16(b.x) | (f32tof16(b.y) << 16), f32tof16(b.z) | (f32tof16(b.w) << 16)));
}
#endif
#endif

#ifdef KERNEL_MOE_RANGE_FIXUP
// The rows of the hand-written grouped GEMM's sorted f16 store (gemm_moe_native.cu NM_Y16 with NM_Y16_RS) brought to the form of
// the ranged moe_gather_x16: each sorted row o < T * S whose scale word (byte Y_RS + 4 o of xs) the store set to 1 holds values of
// 2^15 or more as f16 infinities with their f32 values at spill[o, :]; such a row is stored scaled by f16_range_scale of its
// largest magnitude with its scale word, every other row's word becomes 0 (it may hold the previous layer's). The f16 values of
// a scaled row are the stored f16 values times the (power-of-two) scale, rounded to f16: the gather rounds the scaled f32 values
// once, which differs only where the scaled values fall below f16's normal range. 256 rows per workgroup (grid: x = ceil(T S / 256)).
struct FixupParams
{
    uint16_t* xs;
    float* spill;
    uint T;
};

groupshared uint gFixRows[256];
groupshared uint gFixCount;
groupshared float gFixMax[8];

float fixup_value(uint16_t* row, float* spill, uint c)
{
    uint h = uint(row[c]);
    return (h & 0x7FFFu) == 0x7C00u ? spill[c] : f16tof32(h);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void moe_range_fixup(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform FixupParams p)
{
    uint tid = ltid.x, o = gid.x * 256 + tid;
    if (tid == 0) gFixCount = 0;
    GroupMemoryBarrierWithGroupSync();
    if (o < p.T * S)
    {
        uint* word = (uint*)(uint64_t(p.xs) + Y_RS + uint64_t(o) * 4);
        uint v = *word;
        if (v == 1u)
        {
            uint slot;
            InterlockedAdd(gFixCount, 1u, slot);
            gFixRows[slot] = o;
        }
        else if (v != 0u)
        {
            *word = 0u;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint count = gFixCount;
    for (uint f = 0; f < count; f++)
    {
        uint r = gFixRows[f];
        uint16_t* row = p.xs + uint64_t(r) * K;
        float* spill = p.spill + uint64_t(r) * K;
        float m = 0;
        for (uint c = tid; c < K; c += 256)
        {
            m = max(m, abs(fixup_value(row, spill, c)));
        }
        m = WaveActiveMax(m);
        if (tid % 32 == 0) gFixMax[tid / 32] = m;
        GroupMemoryBarrierWithGroupSync();
        m = max(max(max(gFixMax[0], gFixMax[1]), max(gFixMax[2], gFixMax[3])), max(max(gFixMax[4], gFixMax[5]), max(gFixMax[6], gFixMax[7])));
        float s = f16_range_scale(m);
        // Every thread has read its values of the row (the maximum's barrier) before any is rewritten.
        for (uint c = tid; c < K; c += 256)
        {
            float x = fixup_value(row, spill, c);
            row[c] = uint16_t(f32tof16(x * s));
        }
        if (tid == 0) *(uint*)(uint64_t(p.xs) + Y_RS + uint64_t(r) * 4) = s == 1.0 ? 0u : asuint(1.0 / s);
        GroupMemoryBarrierWithGroupSync();
    }
}
#endif

// DUAL (moe_gemm_cm with MOE_TM, #1141): w and w2 are the expert matrices of a gate / up pair (same shape and format, EXPERT_BYTES apart
// per expert) and the store writes MOE_EPI(m0, m1, e, n) of both products (defined by the including generated source, as for matmul.slang's
// expert-grouped gemm_cm2). MOE_EPI1(m, e, n, t, s) (moe_gemm_cm, single matrix): the store writes the group over the product of expert e,
// column n, token t and slot s instead (e.g. the down projection's router weight). Both may read the tables of MOE_EPI_FIELDS.
// MOE_Y16 (DUAL, #1423): the store writes the group's values as the expert-sorted f16 rows the down projection reads (y16 + 2 N o for
// sorted position o, as matmul.slang's dual gemm_cm2 MOE_Y16) instead of f32 rows per item into y, so the down projection skips its
// moe_gather_x16. MOE_Y16_RS (byte offset of the rows' scale words in y16): a value of 2^15 or more is stored as an f16 infinity with
// its f32 value at y[o, n] and the row's scale word set to 1; moe_range_fixup then brings the rows to the ranged gather's form.
#ifndef DUAL
#define DUAL 0
#endif
#ifndef MOE_Y16
#define MOE_Y16 0
#endif
#if MOE_Y16 && !DUAL
#error "moe_gemm_cm's sorted f16 store (MOE_Y16) is a form of the dual store"
#endif
struct GemmParams
{
#if HAS_GRID
    uint* grid;
#endif
    float* x;
    uint8_t* w;
#if DUAL
    uint8_t* w2;
#endif
    uint* scratch;
    float* y;
#ifdef MOE_EPI_FIELDS
    MOE_EPI_FIELDS   // tables the expert epilogue reads (e.g. the experts' biases, the router weights)
#endif
#if MOE_Y16
    uint8_t* y16;   // MOE_Y16: the expert-sorted f16 rows the down projection reads (layout of moe_gather_x16)
#endif
    uint T;
};

#ifdef KERNEL_MOE_GEMM
// Scalar tiled GEMM: 64 items x 64 rows per workgroup, 256 threads, 4x4 micro tiles.
#define BM 64
#define BN 64
#define BK 32
#define TM 4
#define TN 4
groupshared float sX[BK][BM + 4];
groupshared float sW[BK][BN + 4];
groupshared uint sItem[BM];

[shader("compute")]
[numthreads(256, 1, 1)]
void moe_gemm(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform GemmParams p)
{
    GRID_BIND(p);
    uint tid = ltid.x;
    uint tile = gid.y;
    if (tile >= SL_UNIFORM(p.scratch[0])) return;   // tiles of the routing: before barriers (WGSL uniformity, #2146)
    uint e = p.scratch[1 + 3 * tile], rowOff = p.scratch[2 + 3 * tile], nrows = p.scratch[3 + 3 * tile];
    uint n0 = gid.x * BN;
    uint8_t* wb = rowStart(p.w, EXPERT_BYTES, e);
    if (tid < BM) sItem[tid] = tid < nrows ? p.scratch[ROW_BASE + rowOff + tid] : 0xFFFFFFFFu;
    GroupMemoryBarrierWithGroupSync();
    uint tx = tid % (BN / TN);
    uint ty = tid / (BN / TN);

    float acc[TM][TN];
    [ForceUnroll] for (int i = 0; i < TM; i++) [ForceUnroll] for (int j = 0; j < TN; j++) acc[i][j] = 0;

    for (uint k0 = 0; k0 < K; k0 += BK)
    {
        {
            uint r = tid / 4, gq = tid % 4;
            float w[8];
            if (n0 + r < N && k0 / 8 + gq < K / 8) load8(wb, ROW_BYTES, n0 + r, k0 / 8 + gq, w);
            else { [ForceUnroll] for (int i = 0; i < 8; i++) w[i] = 0; }
            [ForceUnroll] for (int i = 0; i < 8; i++) sW[gq * 8 + i][r] = w[i];
        }
        {
            uint r = tid / 4, gq = tid % 4;
            uint item = sItem[r];
            float4 a = 0, b = 0;
            if (item != 0xFFFFFFFFu && k0 / 8 + gq < K / 8)
            {
                float4* xp = (float4*)(p.x + uint64_t(PER_SLOT ? item : item / S) * X_STRIDE + k0 + gq * 8);
                a = xp[0]; b = xp[1];
            }
            sX[gq * 8 + 0][r] = a.x; sX[gq * 8 + 1][r] = a.y; sX[gq * 8 + 2][r] = a.z; sX[gq * 8 + 3][r] = a.w;
            sX[gq * 8 + 4][r] = b.x; sX[gq * 8 + 5][r] = b.y; sX[gq * 8 + 6][r] = b.z; sX[gq * 8 + 7][r] = b.w;
        }
        GroupMemoryBarrierWithGroupSync();

        [ForceUnroll]
        for (int kk = 0; kk < BK; kk++)
        {
            float xa[TM], wv[TN];
            [ForceUnroll] for (int i = 0; i < TM; i++) xa[i] = sX[kk][ty * TM + i];
            [ForceUnroll] for (int j = 0; j < TN; j++) wv[j] = sW[kk][tx * TN + j];
            [ForceUnroll] for (int i = 0; i < TM; i++) [ForceUnroll] for (int j = 0; j < TN; j++) acc[i][j] += xa[i] * wv[j];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [ForceUnroll]
    for (int i = 0; i < TM; i++)
    {
        uint item = sItem[ty * TM + i];
        if (item == 0xFFFFFFFFu) continue;
        [ForceUnroll]
        for (int j = 0; j < TN; j++)
        {
            uint n = n0 + tx * TN + j;
            if (n < N) p.y[uint64_t(item) * N + n] = acc[i][j];
        }
    }
}
#endif

#ifdef KERNEL_MOE_GEMM_CM
// Tensor-core grouped GEMM (16x16x16 f16 -> f32). Workgroup = WARPS_M x WARPS_N subgroups, each owning FRAG_M x FRAG_N
// accumulators: a GBM items x GBN rows tile of one expert (GBM = TILE_M of the routing). Shared tiles are double
// buffered with register prefetch (one barrier per K step); results are staged through shared memory and scattered
// to the item rows. Requires K % 32 == 0.
// X_F16 (with X_SORTED, X_STRIDE = K): x holds the routed rows in expert-sorted f16 (moe_gather_x16), row rowOff + r of each tile;
// with X_RS they are row-ranged (common.slang, f16_range_scale) and the store multiplies each row by its inverse scale, so
// activations beyond f16's range stay finite (#312). Without X_F16 the f32 rows of the items are converted while loading.
using namespace linalg;
#ifndef X_F16
#define X_F16 0
#endif
#if X_F16 && !defined(X_SORTED)
#error "moe_gemm_cm reads f16 activations only as expert-sorted rows (X_SORTED)"
#endif
#define GBM (WARPS_M * FRAG_M * 16)
#define GBN (WARPS_N * FRAG_N * 16)
#define GTHREADS (WARPS_M * WARPS_N * 32)
// Output columns per workgroup: the B tile's rows, or (DUAL) half of them: the B tile holds GBO rows of w, then the same rows of w2.
#if DUAL
#define GBO (GBN / 2)
#if !MOE_TM || !X_F16
#error "moe_gemm_cm's dual form runs on the tensor operations (MOE_TM) over expert-sorted f16 rows"
#endif
#if GBO % (GTHREADS / 4) != 0
#error "moe_gemm_cm DUAL: each B fetch step must stay within one matrix"
#endif
#else
#define GBO GBN
#endif
#define GBK 32
#define GQ (GBK / 8)
#define GAS (GBK + 8)
#define GA_PER_T (GBM * GBK / 8 / GTHREADS)
#define GB_PER_T (GBN * GBK / 8 / GTHREADS)
#if SL_TARGET_CUDA
#include "cuda_mma.slang"
typealias MatA2 = CuA16;
typealias MatB2 = CuB16;
typealias Acc2 = CuAccF;
#else
typealias MatA2 = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias MatB2 = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias Acc2 = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;
#endif
// MOE_FRAG8 (DeviceFeatures.MatrixF16Small, Metal simdgroup_matrix): each 16x16 accumulator is 2 x 2 fragments of 8x8 over K steps
// of 8, and the tiles are staged as half arrays (Slang's Metal target cannot load fragments from packed uint4 arrays).
// #892 gave it gemm_sg's #788 staging: each 8x8 fragment staged contiguously (MOE_LAYOUT 2) and, besides 32 x 128 tiles, 64 x 64 ones
// for experts that see many items (both 16 8x8 accumulators per SIMD-group); the double-buffered K loop with one barrier per step was
// already there. OLMoE-1B-7B Q4_K_M prefill on the M6 (simdgroup path): 512 rows +7.7 %, 2048 rows +10 % (benchmarks §339). Every
// output sums its K steps and 8x8 products in the same order for any layout and tile, so the results are bit-identical.
// Experiments: SHARPLIGHT_GEMM_MACROS=MOE_LAYOUT=0 is the old padded row-major staging.
#ifndef MOE_FRAG8
#define MOE_FRAG8 0
#endif
#ifndef MOE_TM
#define MOE_TM 0
#endif
#if MOE_FRAG8
typealias Mat8A = CoopMat<half, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixA>;
typealias Mat8B = CoopMat<half, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixB>;
typealias Acc8 = CoopMat<float, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixAccumulator>;
// Staging layout of the simdgroup form (#892, as gemm_sg's SG_LAYOUT): 2 = each 8x8 fragment contiguous (64 halves, rows of 8; a staged
// group of 8 values is one fragment row), 0 = row-major tiles with rows of GAS halves. MOE_TM's tensors read the row-major tiles.
#ifndef MOE_LAYOUT
#define MOE_LAYOUT 2
#endif
#if MOE_TM
#undef MOE_LAYOUT
#define MOE_LAYOUT 0
#endif
#if MOE_LAYOUT == 2
#define GA_SIZE (GBM * GBK)
#define GB_SIZE (GBN * GBK)
// Offset of the 8x8 fragment holding (r, c) of a tile, and of element (r, c).
#define GFRAG(r, c) ((((r) >> 3) * GQ + ((c) >> 3)) * 64)
#define GIDX(r, c) (GFRAG(r, c) + ((r) & 7) * 8 + ((c) & 7))
#define GFSTRIDE 8
#elif MOE_LAYOUT == 0
#define GA_SIZE (GBM * GAS)
#define GB_SIZE (GBN * GAS)
#define GFRAG(r, c) ((r) * GAS + (c))
#define GIDX(r, c) ((r) * GAS + (c))
#define GFSTRIDE GAS
#else
#error "MOE_LAYOUT is 0 or 2"
#endif
groupshared half gA[2 * GA_SIZE];
groupshared half gB[2 * GB_SIZE];
// 8 packed halves into a half array at `index`.
#define PUT8H(arr, index, v) \
    { uint4 pv = (v); uint pw[4] = { pv.x, pv.y, pv.z, pv.w }; \
      [ForceUnroll] for (uint pe = 0; pe < 4; pe++) { arr[(index) + 2 * pe] = half(f16tof32(pw[pe] & 0xFFFFu)); arr[(index) + 2 * pe + 1] = half(f16tof32(pw[pe] >> 16)); } }
#else
groupshared uint4 gA[2 * GBM * GAS / 8];
groupshared uint4 gB[2 * GBN * GAS / 8];
#endif
// MOE_TM (DeviceFeatures.MatrixTensorOps, on top of MOE_FRAG8's half staging; #855): each K step's GBM x GBN x 32 product runs as one
// Metal 4 mpp::tensor_ops::matmul2d over the staged tiles, executed by all SIMD-groups, as gemm_sg's GEMM_TM (matmul.slang SGT_PRELUDE):
// the destination cooperative tensor lives only inside a step, its elements (MTM_CAP per thread, the same order in every step) carried in
// a thread array between steps. The store scatters each element to its item row by its coordinates in the tile (no shared staging), which
// leaves room for 64-item tiles (64 x 128 on 8 SIMD-groups, as gemm_sg; 2.5x the simdgroup products on the M6, benchmarks §337).
#ifndef MOE_TM
#define MOE_TM 0
#endif
#if MOE_TM && !MOE_FRAG8
#error "MOE_TM multiplies the half tiles MOE_FRAG8 stages"
#endif
#if !MOE_TM
groupshared float gC[WARPS_M * WARPS_N * 256];
#endif
groupshared uint sItem[GBM];
#ifdef X_RS
groupshared float gRowInverse[GBM];
#endif

#if MOE_TM
// Accumulators per thread of each product (DUAL: two products of GBM x GBO).
#define MTM_CAP (GBM * GBO / GTHREADS)
// Template arguments of the prelude calls: GBM, GBO, GBK, GAS and the SIMD-group count (string literals: keep them in step).
// MTM_STEP2 / MTM_COORD serve the dual form and the epilogue stores (#1141).
#if GBM == 32 && GBO == 128 && GTHREADS == 128
#define MTM_STEP "sl_moe_tm_step<32, 128, 32, 40, 4>(&(*($0))[0] + $1, &(*($2))[0] + $3, *($4))"
#define MTM_STORE "sl_moe_tm_store<32, 128, 32, 40, 4>($0, $1, &(*($2))[0], $3, $4)"
#define MTM_STORE_RS "sl_moe_tm_store_rs<32, 128, 32, 40, 4>($0, $1, &(*($2))[0], &(*($3))[0], $4, $5)"
#define MTM_COORD "sl_moe_tm_coord<32, 128, 32, 40, 4>($0)"
#elif GBM == 64 && GBO == 128 && GTHREADS == 128
#define MTM_STEP "sl_moe_tm_step<64, 128, 32, 40, 4>(&(*($0))[0] + $1, &(*($2))[0] + $3, *($4))"
#define MTM_STORE "sl_moe_tm_store<64, 128, 32, 40, 4>($0, $1, &(*($2))[0], $3, $4)"
#define MTM_STORE_RS "sl_moe_tm_store_rs<64, 128, 32, 40, 4>($0, $1, &(*($2))[0], &(*($3))[0], $4, $5)"
#define MTM_COORD "sl_moe_tm_coord<64, 128, 32, 40, 4>($0)"
#elif GBM == 64 && GBO == 128 && GTHREADS == 256
#define MTM_STEP "sl_moe_tm_step<64, 128, 32, 40, 8>(&(*($0))[0] + $1, &(*($2))[0] + $3, *($4))"
#define MTM_STORE "sl_moe_tm_store<64, 128, 32, 40, 8>($0, $1, &(*($2))[0], $3, $4)"
#define MTM_STORE_RS "sl_moe_tm_store_rs<64, 128, 32, 40, 8>($0, $1, &(*($2))[0], &(*($3))[0], $4, $5)"
#define MTM_COORD "sl_moe_tm_coord<64, 128, 32, 40, 8>($0)"
#elif GBM == 32 && GBO == 64 && GTHREADS == 128
#define MTM_STEP2 "sl_moe_tm_step2<32, 64, 32, 40, 4>(&(*($0))[0] + $1, &(*($2))[0] + $3, *($4), *($5))"
#define MTM_COORD "sl_moe_tm_coord<32, 64, 32, 40, 4>($0)"
#elif GBM == 64 && GBO == 64 && GTHREADS == 128
#define MTM_STEP2 "sl_moe_tm_step2<64, 64, 32, 40, 4>(&(*($0))[0] + $1, &(*($2))[0] + $3, *($4), *($5))"
#define MTM_COORD "sl_moe_tm_coord<64, 64, 32, 40, 4>($0)"
#elif GBM == 64 && GBO == 64 && GTHREADS == 256
#define MTM_STEP2 "sl_moe_tm_step2<64, 64, 32, 40, 8>(&(*($0))[0] + $1, &(*($2))[0] + $3, *($4), *($5))"
#define MTM_COORD "sl_moe_tm_coord<64, 64, 32, 40, 8>($0)"
#else
#error "MOE_TM: no prelude arguments for this tile"
#endif
#define MTM_PRELUDE R"(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
template <int BM, int BN, int BK, int SG>
using sl_moe_tm_op = mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(BM, BN, BK, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), metal::execution_simdgroups<SG>>;
typedef metal::tensor<threadgroup half, metal::dextents<int32_t, 2>, metal::tensor_inline> sl_moe_tm_tile;
template <int BM, int BN, int BK, int S, int SG, typename A>
static inline void sl_moe_tm_step(threadgroup half* sA, threadgroup half* sB, thread A& acc)
{
    sl_moe_tm_op<BM, BN, BK, SG> mm;
    auto tA = sl_moe_tm_tile(sA, metal::dextents<int32_t, 2>(BK, BM), metal::array<int, 2>({1, S}));
    auto tB = sl_moe_tm_tile(sB, metal::dextents<int32_t, 2>(BK, BN), metal::array<int, 2>({1, S}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (int i = 0; i < c.get_capacity(); i++) c[i] = acc[i];
    mm.run(tA, tB, c);
    for (int i = 0; i < c.get_capacity(); i++) acc[i] = c[i];
}
// The dual form's step: acc += sA x (the first BN rows of sB)^T, acc2 += sA x (the next BN rows)^T. Both destinations have one descriptor,
// so element i of a thread is the same (row, column) in either.
template <int BM, int BN, int BK, int S, int SG, typename A>
static inline void sl_moe_tm_step2(threadgroup half* sA, threadgroup half* sB, thread A& acc, thread A& acc2)
{
    sl_moe_tm_step<BM, BN, BK, S, SG>(sA, sB, acc);
    sl_moe_tm_step<BM, BN, BK, S, SG>(sA, sB + BN * S, acc2);
}
// Tile coordinates of a thread's destination element i: row << 16 | column, or ~0 for an element the thread does not hold.
template <int BM, int BN, int BK, int S, int SG>
static inline uint sl_moe_tm_coord(int i)
{
    sl_moe_tm_op<BM, BN, BK, SG> mm;
    auto c = mm.template get_destination_cooperative_tensor<sl_moe_tm_tile, sl_moe_tm_tile, float>();
    if (!c.is_valid_element(i)) return 0xFFFFFFFFu;
    auto at = c.get_multidimensional_index(i);
    return (uint(at[1]) << 16) | uint(at[0]);
}
template <int BM, int BN, int BK, int S, int SG, typename A>
static inline void sl_moe_tm_store_rs(thread A& acc, device float* y, threadgroup uint* items, threadgroup float* inverse, uint n0, uint N)
{
    sl_moe_tm_op<BM, BN, BK, SG> mm;
    auto c = mm.template get_destination_cooperative_tensor<sl_moe_tm_tile, sl_moe_tm_tile, float>();
    for (int i = 0; i < c.get_capacity(); i++)
    {
        if (!c.is_valid_element(i)) continue;
        auto at = c.get_multidimensional_index(i);
        uint r = uint(at[1]), n = n0 + uint(at[0]);
        uint item = items[r];
        if (item != 0xFFFFFFFFu && n < N) y[ulong(item) * N + n] = inverse ? acc[i] * inverse[r] : acc[i];
    }
}
template <int BM, int BN, int BK, int S, int SG, typename A>
static inline void sl_moe_tm_store(thread A& acc, device float* y, threadgroup uint* items, uint n0, uint N)
{
    sl_moe_tm_store_rs<BM, BN, BK, S, SG>(acc, y, items, (threadgroup float*)nullptr, n0, N);
}
)"
#if !DUAL
// acc += gA[ao..] (GBM items x 32, row stride GAS) x gB[bo..] (GBN rows x 32)^T.
void moe_tm_step<let NA : int, let NB : int>(__constref groupshared half[NA] a, uint ao, __constref groupshared half[NB] b, uint bo, inout float acc[MTM_CAP])
{
    __target_switch { case metal: __requirePrelude(MTM_PRELUDE); __intrinsic_asm MTM_STEP; }
}
#else
// acc += gA[ao..] x (gB rows bo .. bo + GBO)^T, acc2 += gA[ao..] x (the next GBO rows)^T.
void moe_tm_step2<let NA : int, let NB : int>(__constref groupshared half[NA] a, uint ao, __constref groupshared half[NB] b, uint bo,
    inout float acc[MTM_CAP], inout float acc2[MTM_CAP])
{
    __target_switch { case metal: __requirePrelude(MTM_PRELUDE); __intrinsic_asm MTM_STEP2; }
}
#endif
// The tile coordinates of accumulator element i (row << 16 | column; ~0 when the thread does not hold it).
uint moe_tm_coord(int i)
{
    __target_switch { case metal: __requirePrelude(MTM_PRELUDE); __intrinsic_asm MTM_COORD; }
}
#if !DUAL
// y[items[r] * N + n0 + c] = acc (r, c) for valid items and n0 + c < N.
void moe_tm_store(float acc[MTM_CAP], float* y, __constref groupshared uint[GBM] items, uint n0, uint n)
{
    __target_switch { case metal: __requirePrelude(MTM_PRELUDE); __intrinsic_asm MTM_STORE; }
}
// The same, each row multiplied by its inverse range scale (X_RS).
void moe_tm_store_rs(float acc[MTM_CAP], float* y, __constref groupshared uint[GBM] items, __constref groupshared float[GBM] inverse, uint n0, uint n)
{
    __target_switch { case metal: __requirePrelude(MTM_PRELUDE); __intrinsic_asm MTM_STORE_RS; }
}
#endif
#endif

uint4 load8h(uint8_t* w, uint row, uint g)
{
#if WFMT == FMT_Q4_K || WFMT == FMT_Q5_K || WFMT == FMT_Q6_K
    return load8h_kquant(w, ROW_BYTES, row, g);
#elif defined(WFMT_FP8)
    return load8h_fp8(w, ROW_BYTES, row, g);
#else
    float v[8];
    load8(w, ROW_BYTES, row, g, v);
    return uint4(f32tof16(v[0]) | (f32tof16(v[1]) << 16), f32tof16(v[2]) | (f32tof16(v[3]) << 16),
                 f32tof16(v[4]) | (f32tof16(v[5]) << 16), f32tof16(v[6]) | (f32tof16(v[7]) << 16));
#endif
}

[shader("compute")]
[numthreads(GTHREADS, 1, 1)]
void moe_gemm_cm(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform GemmParams p)
{
    GRID_BIND(p);
    uint tid = ltid.x;
    uint sg = tid / 32, lane = tid % 32;
    uint tile = gid.y;
    if (tile >= SL_UNIFORM(p.scratch[0])) return;   // tiles of the routing: before barriers (WGSL uniformity, #2146)
    uint e = p.scratch[1 + 3 * tile], rowOff = p.scratch[2 + 3 * tile], nrows = p.scratch[3 + 3 * tile];
    uint n0 = gid.x * GBO;
    uint wm = (sg / WARPS_N) * (FRAG_M * 16);
    uint wn = (sg % WARPS_N) * (FRAG_N * 16);
    uint8_t* wbase = rowStart(p.w, EXPERT_BYTES, e);
#if DUAL
    uint8_t* wbase2 = rowStart(p.w2, EXPERT_BYTES, e);
#endif
    for (uint r = tid; r < GBM; r += GTHREADS) sItem[r] = r < nrows ? p.scratch[ROW_BASE + rowOff + r] : 0xFFFFFFFFu;
#ifdef X_RS
    for (uint r = tid; r < GBM; r += GTHREADS) gRowInverse[r] = r < nrows ? f16_range_inverse(*(uint*)(uint64_t(p.x) + X_RS + uint64_t(rowOff + r) * 4)) : 1.0;
#endif
    GroupMemoryBarrierWithGroupSync();

#if MOE_TM
    float tacc[MTM_CAP];
    [ForceUnroll] for (int i = 0; i < MTM_CAP; i++) tacc[i] = 0;
#if DUAL
    float tacc2[MTM_CAP];
    [ForceUnroll] for (int i = 0; i < MTM_CAP; i++) tacc2[i] = 0;
#endif
#elif MOE_FRAG8
    Acc8 acc[2 * FRAG_M][2 * FRAG_N];
    [ForceUnroll] for (int i = 0; i < 2 * FRAG_M; i++) [ForceUnroll] for (int j = 0; j < 2 * FRAG_N; j++) acc[i][j] = Acc8(0.0);
#else
    Acc2 acc[FRAG_M][FRAG_N];
    [ForceUnroll] for (int i = 0; i < FRAG_M; i++) [ForceUnroll] for (int j = 0; j < FRAG_N; j++) acc[i][j] = Acc2(0.0);
#endif

    uint4 xs[GA_PER_T];
    uint4 ws[GB_PER_T];

#if X_F16
    #define FETCH_X(k0)                                                                                 \
    [ForceUnroll] for (uint it = 0; it < GA_PER_T; it++)                                                \
    {                                                                                                   \
        uint idx = tid + it * GTHREADS, r = idx / GQ, q = idx % GQ;                                     \
        xs[it] = 0;                                                                                     \
        if (r < nrows) xs[it] = *(uint4*)(uint64_t(p.x) + (uint64_t(rowOff + r) * X_STRIDE + (k0) + q * 8) * 2); \
    }
#else
    #define FETCH_X(k0)                                                                                 \
    [ForceUnroll] for (uint it = 0; it < GA_PER_T; it++)                                                \
    {                                                                                                   \
        uint idx = tid + it * GTHREADS, r = idx / GQ, q = idx % GQ;                                     \
        uint item = sItem[r];                                                                           \
        float4 a = 0, b = 0;                                                                            \
        if (item != 0xFFFFFFFFu)                                                                        \
        {                                                                                               \
            float4* xp = (float4*)(p.x + uint64_t(PER_SLOT ? item : item / S) * X_STRIDE + (k0) + q * 8); \
            a = xp[0]; b = xp[1];                                                                       \
        }                                                                                               \
        xs[it] = uint4(f32tof16(a.x) | (f32tof16(a.y) << 16), f32tof16(a.z) | (f32tof16(a.w) << 16),    \
                       f32tof16(b.x) | (f32tof16(b.y) << 16), f32tof16(b.z) | (f32tof16(b.w) << 16));   \
    }
#endif
#if DUAL
    // B tile rows 0 .. GBO - 1 are rows n0 .. of w, rows GBO .. the same rows of w2 (which matrix is fixed per step `it`).
    #define FETCH(k0)                                                                                   \
    FETCH_X(k0)                                                                                         \
    [ForceUnroll] for (uint it = 0; it < GB_PER_T; it++)                                                \
    {                                                                                                   \
        uint idx = tid + it * GTHREADS, r = idx / GQ % GBO, q = idx % GQ;                               \
        ws[it] = 0;                                                                                     \
        if (N % GBO == 0 || n0 + r < N) ws[it] = load8h(it * GTHREADS / GQ < GBO ? wbase : wbase2, n0 + r, (k0) / 8 + q); \
    }
#else
    #define FETCH(k0)                                                                                   \
    FETCH_X(k0)                                                                                         \
    [ForceUnroll] for (uint it = 0; it < GB_PER_T; it++)                                                \
    {                                                                                                   \
        uint idx = tid + it * GTHREADS, r = idx / GQ, q = idx % GQ;                                     \
        ws[it] = 0;                                                                                     \
        if (N % GBN == 0 || n0 + r < N) ws[it] = load8h(wbase, n0 + r, (k0) / 8 + q);                   \
    }
#endif
#if MOE_FRAG8
    #define STAGE(buf)                                                                                  \
    [ForceUnroll] for (uint it = 0; it < GA_PER_T; it++)                                                \
    {                                                                                                   \
        uint idx = tid + it * GTHREADS, r = idx / GQ, q = idx % GQ;                                     \
        PUT8H(gA, (buf) * GA_SIZE + GIDX(r, q * 8), xs[it])                                             \
    }                                                                                                   \
    [ForceUnroll] for (uint it = 0; it < GB_PER_T; it++)                                                \
    {                                                                                                   \
        uint idx = tid + it * GTHREADS, r = idx / GQ, q = idx % GQ;                                     \
        PUT8H(gB, (buf) * GB_SIZE + GIDX(r, q * 8), ws[it])                                             \
    }
#else
    #define STAGE(buf)                                                                                  \
    [ForceUnroll] for (uint it = 0; it < GA_PER_T; it++)                                                \
    {                                                                                                   \
        uint idx = tid + it * GTHREADS, r = idx / GQ, q = idx % GQ;                                     \
        gA[((buf) * GBM * GAS + r * GAS + q * 8) / 8] = xs[it];                                         \
    }                                                                                                   \
    [ForceUnroll] for (uint it = 0; it < GB_PER_T; it++)                                                \
    {                                                                                                   \
        uint idx = tid + it * GTHREADS, r = idx / GQ, q = idx % GQ;                                     \
        gB[((buf) * GBN * GAS + r * GAS + q * 8) / 8] = ws[it];                                         \
    }
#endif

    FETCH(0u)
    STAGE(0u)
    GroupMemoryBarrierWithGroupSync();

    uint cur = 0;
    for (uint k0 = 0; k0 < K; k0 += GBK)
    {
        bool more = k0 + GBK < K;
        if (more) { FETCH(k0 + GBK) }
#if MOE_FRAG8
        uint ba = cur * GA_SIZE, bb = cur * GB_SIZE;
#else
        uint ba = cur * GBM * GAS, bb = cur * GBN * GAS;
#endif
#if MOE_TM && DUAL
        moe_tm_step2(gA, ba, gB, bb, tacc, tacc2);
#elif MOE_TM
        moe_tm_step(gA, ba, gB, bb, tacc);
#elif MOE_FRAG8
        [ForceUnroll]
        for (uint kk = 0; kk < GBK; kk += 8)
        {
            Mat8B b[2 * FRAG_N];
            [ForceUnroll] for (int j = 0; j < 2 * FRAG_N; j++) b[j] = Mat8B.Load<CoopMatMatrixLayout.ColumnMajor>(gB, bb + GFRAG(wn + j * 8, kk), GFSTRIDE);
            [ForceUnroll]
            for (int i = 0; i < 2 * FRAG_M; i++)
            {
                Mat8A a = Mat8A.Load<CoopMatMatrixLayout.RowMajor>(gA, ba + GFRAG(wm + i * 8, kk), GFSTRIDE);
                [ForceUnroll] for (int j = 0; j < 2 * FRAG_N; j++) acc[i][j] = coopMatMulAdd<float, false>(a, b[j], acc[i][j]);
            }
        }
#else
        [ForceUnroll]
        for (uint kk = 0; kk < GBK; kk += 16)
        {
            MatB2 b[FRAG_N];
            [ForceUnroll] for (int j = 0; j < FRAG_N; j++) b[j] = MatB2.Load<CoopMatMatrixLayout.ColumnMajor>(gB, (bb + (wn + j * 16) * GAS + kk) / 8, GAS / 8);
            [ForceUnroll]
            for (int i = 0; i < FRAG_M; i++)
            {
                MatA2 a = MatA2.Load<CoopMatMatrixLayout.RowMajor>(gA, (ba + (wm + i * 16) * GAS + kk) / 8, GAS / 8);
                [ForceUnroll] for (int j = 0; j < FRAG_N; j++) acc[i][j] = coopMatMulAdd<float, false>(a, b[j], acc[i][j]);
            }
        }
#endif
        if (more) { STAGE(cur ^ 1) }
        GroupMemoryBarrierWithGroupSync();
        cur ^= 1;
    }
    #undef FETCH
    #undef FETCH_X
    #undef STAGE

#if MOE_TM && (DUAL || defined(MOE_EPI1))
    // The epilogue stores (#1141): each element by its tile coordinates, ranged rows unscaled before the group.
    [ForceUnroll]
    for (int i = 0; i < MTM_CAP; i++)
    {
        uint at = moe_tm_coord(i);
        if (at == 0xFFFFFFFFu) continue;
        uint r = at >> 16, n = n0 + (at & 0xFFFFu);
        uint item = sItem[r];
        if (item == 0xFFFFFFFFu || n >= N) continue;
#ifdef X_RS
        float inv = gRowInverse[r];
#else
        float inv = 1.0;
#endif
#if DUAL && MOE_Y16
        float v = MOE_EPI(tacc[i] * inv, tacc2[i] * inv, e, n);
        uint64_t o = uint64_t(rowOff + r);
        uint h = f32tof16(v);
#ifdef MOE_Y16_RS
        if (abs(v) >= 32768.0)
        {
            h = 0x7C00u;
            p.y[o * N + n] = v;
            *(uint*)(uint64_t(p.y16) + MOE_Y16_RS + o * 4) = 1u;
        }
#endif
        *(uint16_t*)(uint64_t(p.y16) + (o * N + n) * 2) = uint16_t(h);
#elif DUAL
        p.y[uint64_t(item) * N + n] = MOE_EPI(tacc[i] * inv, tacc2[i] * inv, e, n);
#else
        p.y[uint64_t(item) * N + n] = MOE_EPI1(tacc[i] * inv, e, n, item / S, item % S);
#endif
    }
#elif MOE_TM
#ifdef X_RS
    moe_tm_store_rs(tacc, p.y, sItem, gRowInverse, n0, N);
#else
    moe_tm_store(tacc, p.y, sItem, n0, N);
#endif
#else
    // Each subgroup stages its accumulators through its own shared slice and scatters the rows.
    [ForceUnroll]
    for (int i = 0; i < FRAG_M; i++)
    {
        [ForceUnroll]
        for (int j = 0; j < FRAG_N; j++)
        {
#if MOE_FRAG8
            [ForceUnroll] for (int ii = 0; ii < 2; ii++) [ForceUnroll] for (int jj = 0; jj < 2; jj++)
                acc[2 * i + ii][2 * j + jj].Store<CoopMatMatrixLayout.RowMajor>(gC, sg * 256 + ii * 8 * 16 + jj * 8, 16u);
#else
            acc[i][j].Store<CoopMatMatrixLayout.RowMajor>(gC, sg * 256, 16u);
#endif
            GroupMemoryBarrierWithGroupSync();
            [ForceUnroll]
            for (uint q = 0; q < 8; q++)
            {
                uint w = lane + q * 32;
                uint item = sItem[wm + i * 16 + w / 16];
                uint n = n0 + wn + j * 16 + w % 16;
#ifdef X_RS
                float v = gC[sg * 256 + w] * gRowInverse[wm + i * 16 + w / 16];
#else
                float v = gC[sg * 256 + w];
#endif
#ifdef MOE_EPI1
                if (item != 0xFFFFFFFFu && n < N) p.y[uint64_t(item) * N + n] = MOE_EPI1(v, e, n, item / S, item % S);
#else
                if (item != 0xFFFFFFFFu && n < N) p.y[uint64_t(item) * N + n] = v;
#endif
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
#endif
}
#endif
