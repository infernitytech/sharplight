// FP8 decode GEMM written in CUDA C++ for the CUDA provider (DeviceFeatures.NativeGemmFp8): y[t, n] = sum_k x[t, k] * W[n, k] for
// batches of a few rows (at most 8 * F8D_NT), E4M3 activations and weights in 128-value scale groups along K. At these sizes the
// product is bound by how fast the weights stream from memory, so the kernel has no shared-memory stages and no block barrier in
// its main loop: every warp reads its own weight rows straight into registers (16-byte loads, F8D_DEPTH K blocks ahead) and runs
// the m16n8k32 E4M3 MMAs with the weights as the A operand (16 weight rows per fragment) and the activation rows as B (8 tokens
// per fragment).
//
// The product of a K block does not depend on the order of its 128 values, so both operands use the same permutation of K inside
// each 64-value chunk: lane (g, c) of a warp loads 16 contiguous bytes at chunk offset 16 c of weight rows g and g + 8 and of
// token g, and their 4-byte words fill the fragments of the chunk's two MMAs (words 0, 1 the first MMA's k 4c..4c+3 and
// 16+4c..16+4c+3, words 2, 3 the second's).
//
// Operands:
//  * x: the rows of quantize_fp8 ([K codes][K / 128 f32 scales] per row, row stride K + K / 32).
//  * W (and W2): the 128-row groups of WeightRepack.Fp8B128Grouped (f8e4m3_b128g): per group [128 rows of K codes][K / 128 blocks
//    of 128 f32 scales]. Requires N % 128 == 0.
//
// Work split: a warp owns F8D_RF fragments of 16 weight rows (DUAL: F8D_RF / 2 of w and the same rows of w2, so that it holds both
// results of an output and stores F8D_EPI2(a, b), the generated epilogue) over 1 / F8D_KS of K; the F8D_KS warps of one row tile
// add their sums through shared memory in a fixed order (ascending K ranges). A block runs F8D_RT row tiles. Per K block a warp
// sums the block's MMAs in a fresh accumulator and adds it scaled by sx[t, block] * sw[n, block], as gemm_fp8_native.cu does.
//
// MULTI (2 or 3, not with DUAL): the multi-output form over the concatenated rows of two or three matrices of one K (q / k / v), each
// with its own output (dense rows of its width), as in gemm_fp8_native.cu: rows [0, MULTI_O1) are w's into y, [MULTI_O1, MULTI_O2)
// w_1's into y_1, the rest w_2's into y_2. MULTI_O1 and MULTI_O2 are multiples of 128, so a warp's rows lie in one matrix and each
// output sums its K blocks exactly as the member's own launch of the same configuration does.
//
// Blocks walk the block tiles (F8D_RT row tiles) from blockIdx.x in steps of gridDim.x, so a grid of the GPU's resident blocks
// runs as one wave. The weights do not depend on earlier launches: launched as a programmatic dependent, a block loads its first
// F8D_DEPTH K blocks of weights (and asks L2 for the next F8D_L2 K blocks of its rows) before griddepcontrol.wait, so the weight
// stream starts while the launch that writes x still runs.
//
// F8D_SMEM (#2193): the weights go through a ring of F8D_STAGES stages in the warp's own part of the dynamic shared memory instead of
// straight into registers. A stage holds F8D_SB K blocks of the warp's rows (and their scales), copied with 16-byte cp.async so that
// one copy instruction reads F8D_SB * 128 contiguous bytes of each of 4 / F8D_SB weight rows (8 F8D_SB lanes per row) instead of
// 64 bytes of each of 8 rows, which is what keeps DRAM streaming: copy-only, the fragment pattern reads [5120 → 2 x 17408] at
// 1.26-1.32 TB/s on the RTX PRO 6000, whole 512-byte row pieces at 1.58-1.62 TB/s. The lanes then read the same fragment words from
// shared memory that the register path loads from memory (rows padded by 64 bytes, so a quarter warp's two rows fall on different
// banks), so both paths give the same bits. No block barrier: each warp waits for its own copies (cp.async.wait_group, __syncwarp).
// The ring needs F8D_DYN_BYTES of dynamic shared memory.
//
// F8D_QSTORE (#2348; DUAL only): besides the f32 outputs, the down projection's E4M3 activation rows of them at q (QCAP rows,
// quantize_fp8's layout with the dense scale copy), written by the block that completes each 128-value group (fp8_group_store.cu, placed
// in front of this file; counters at qarr, one per group, zero before the launch): quantize_fp8's codes and scales bit for bit.
//
// F8D_MOE (#2767): the expert-grouped form of a MatMulId with block-scaled E4M3 expert stacks in the split row layout
// (WeightRepack.Fp8B128Split, f8e4m3_b128r: per row [K codes][K / 128 f32 scales], EXPERT_BYTES per expert) for batched decode, where each
// expert sees a few rows. Each block takes one routing tile of moe_route (moe.slang: [0] = tile count, [1 + 3 i ..] = tile i {expert, row
// offset, rows}, [1 + 3 MAXTILES + o] = item at sorted position o; at most 8 F8D_NT rows) by blockIdx.y and one block tile of the expert's
// weight rows by blockIdx.x, so every touched expert's weights stream once per routing tile, whatever the batch. The token fragments' rows
// are the tile's items' E4M3 rows of x (quantize_fp8 per token with X_TOKEN, item / S, else per item); fragments past the tile's rows run no
// MMAs (a block-uniform test). The store writes item rows of y (Y_STRIDE apart) through NM_EPI2(m0, m1, e, n) (DUAL) or NM_EPI1(m0, e, n, t, s)
// when defined (gemm_moe_native.cu's generated epilogues over NM_EPI_FIELDS), else the product. Each output sums its K blocks in the order
// of the dense form of the same configuration, so an item's row does not depend on the batch or its place in the routing.
// With F8D_SMEM the ring copies the split rows' codes as the grouped ones and their scales as 4-byte copies (a row's scales are not next
// to the other rows' there). Not with MULTI, F8D_QSTORE or F8D_L2.
//
// Specialization macros: K, N (all rows with MULTI), Y_STRIDE, DUAL, F8D_EPI2 (DUAL), MULTI, MULTI_O1, MULTI_O2, F8D_NT (token fragments: 1, 2 or 4), F8D_RF, F8D_KS, F8D_RT,
// F8D_DEPTH (K blocks in flight per warp), F8D_L2 (K blocks prefetched to L2 before the wait, 0 for none), F8D_SMEM, F8D_SB, F8D_STAGES,
// F8D_QSTORE, QCAP (F8D_QSTORE), F8D_MOE with EXPERT_BYTES, S, MAXTILES, X_TOKEN and NM_EPI2 / NM_EPI1 / NM_EPI_FIELDS.
// Requires K % (128 * F8D_KS) == 0 (with F8D_SMEM: K % (128 * F8D_KS * F8D_SB) == 0), N % 128 == 0, N % F8D_TILE_ROWS == 0. Grid: x = at
// most the block tiles (F8D_MOE: x = the block tiles, y = routing tiles; blocks past the tile count return).
#ifndef DUAL
#define DUAL 0
#endif
#ifndef MULTI
#define MULTI 0
#endif
#if MULTI && DUAL
#error "gemm_fp8_decode: MULTI with DUAL"
#endif
#ifndef F8D_NT
#define F8D_NT 2
#endif
#ifndef F8D_RF
#define F8D_RF 2
#endif
#ifndef F8D_KS
#define F8D_KS 1
#endif
#ifndef F8D_RT
#define F8D_RT 4
#endif
#ifndef F8D_DEPTH
#define F8D_DEPTH 1
#endif
#ifndef F8D_L2
#define F8D_L2 0
#endif
#ifndef F8D_MOE
#define F8D_MOE 0
#endif
#ifndef X_TOKEN
#define X_TOKEN 0
#endif
#if F8D_MOE && (MULTI || F8D_L2 > 0)
#error "gemm_fp8_decode: F8D_MOE with MULTI or F8D_L2"
#endif
#if DUAL && (F8D_RF % 2) != 0
#error "gemm_fp8_decode: DUAL needs an even F8D_RF"
#endif
#define F8D_THREADS (F8D_RT * F8D_KS * 32)
#define F8D_RS ((unsigned long long)K + K / 32)
#define F8D_GROUP_BYTES (128ull * F8D_RS)
#define F8D_NKB (K / 128 / F8D_KS)
// Weight layout: F8D_WRS bytes from a weight row's codes to the next row's, F8D_WSKB from a row's K block scale to the next block's, F8D_WSH
// from row g's scale to row g + 8's (the 128-row groups of f8e4m3_b128g, or the split rows of f8e4m3_b128r with F8D_MOE).
#if F8D_MOE
#define F8D_WRS F8D_RS
#define F8D_WSKB 4
#define F8D_WSH (8 * F8D_RS)
#else
#define F8D_WRS ((unsigned long long)K)
#define F8D_WSKB 512
#define F8D_WSH 32
#endif
#if DUAL
#define F8D_OUT_FRAGS (F8D_RF / 2)
#else
#define F8D_OUT_FRAGS F8D_RF
#endif
// Outputs (weight rows of w) per warp and per block tile.
#define F8D_ROWS (16 * F8D_OUT_FRAGS)
#define F8D_TILE_ROWS (F8D_ROWS * F8D_RT)
#define F8D_TILES (N / F8D_TILE_ROWS)
#ifndef F8D_QSTORE
#define F8D_QSTORE 0
#endif
#if F8D_MOE && F8D_QSTORE
#error "gemm_fp8_decode: F8D_MOE with F8D_QSTORE"
#endif
#if F8D_QSTORE && (!DUAL || (F8D_TILE_ROWS % 128 != 0 && 128 % F8D_TILE_ROWS != 0))
#error "gemm_fp8_decode: F8D_QSTORE needs DUAL and block tiles that are whole 128-value groups or parts of one"
#endif
#ifndef F8D_SMEM
#define F8D_SMEM 0
#endif
#if F8D_SMEM
#ifndef F8D_SB
#define F8D_SB 2
#endif
#ifndef F8D_STAGES
#define F8D_STAGES 3
#endif
#if F8D_SB != 1 && F8D_SB != 2 && F8D_SB != 4
#error "gemm_fp8_decode: F8D_SB must be 1, 2 or 4"
#endif
#if F8D_STAGES < 1
#error "gemm_fp8_decode: F8D_STAGES must be at least 1"
#endif
#if F8D_NKB % F8D_SB != 0
#error "gemm_fp8_decode: the K range of a warp must split into F8D_SB-block stages"
#endif
// Shared row stride of a stage (64 bytes of padding: rows g and g + 1 of a quarter warp's 16-byte reads fall on different banks), the
// weight codes and the scales of one stage, one warp's ring and the block's dynamic shared memory.
#define F8D_SRS (F8D_SB * 128 + 64)
#define F8D_SW_BYTES (F8D_RF * 16 * F8D_SRS)
#define F8D_STAGE_BYTES (F8D_SW_BYTES + F8D_SB * F8D_RF * 64)
#define F8D_WARP_BYTES (F8D_STAGES * F8D_STAGE_BYTES)
#define F8D_DYN_BYTES (F8D_RT * F8D_KS * F8D_WARP_BYTES)
#define F8D_NST (F8D_NKB / F8D_SB)
#else
#define F8D_DYN_BYTES 0
#endif

typedef unsigned char f8d_u8;
typedef unsigned int f8d_u32;
typedef unsigned long long f8d_u64;

struct F8dParams
{
    const f8d_u8* x;
    const f8d_u8* w;
#if DUAL
    const f8d_u8* w2;
#endif
#if F8D_MOE
    const f8d_u32* scratch;
#endif
    float* y;
#if MULTI
    const f8d_u8* w_1;
#if MULTI > 2
    const f8d_u8* w_2;
#endif
    float* y_1;
#if MULTI > 2
    float* y_2;
#endif
#endif
#if F8D_QSTORE
    f8d_u8* q;
    f8d_u32* qarr;
#endif
#if F8D_MOE && defined(NM_EPI_FIELDS)
    NM_EPI_FIELDS
#endif
    f8d_u32 T;
};

// A weight load: read once, kept out of L1.
// Predicated global stores (live: store, else nothing; #1274, #1636): the epilogue writes through these instead of branching on each
// lane's row, so ptxas has no per-lane branch to sink the accumulators' last mma.sync into (docs/notes/cuda.md, "Never branch on a
// per-lane condition ..."; gemm_fp4_native.cu's f4n_st2). st2: two f32 (8-byte aligned), st1: one f32.
static __device__ __forceinline__ void f8d_st2(float* a, float v0, float v1, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %3, 0;\n @q st.global.v2.f32 [%0], {%1, %2};\n}\n"
                 :: "l"(a), "f"(v0), "f"(v1), "r"((f8d_u32)live) : "memory");
}

static __device__ __forceinline__ void f8d_st1(float* a, float v, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q st.global.f32 [%0], %1;\n}\n" :: "l"(a), "f"(v), "r"((f8d_u32)live) : "memory");
}

static __device__ __forceinline__ uint4 f8d_ldw(const f8d_u8* p)
{
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// A weight scale load: read once, kept out of L1 like f8d_ldw. Every non-coherent load of a dependent kernel carries
// L1::no_allocate and reads weights (data no launch of a step writes): Cuda.Tests BatchedDecodeRowsTests checks the PTX for it.
static __device__ __forceinline__ float f8d_ldws(const f8d_u8* p)
{
    float v;
    asm volatile("ld.global.nc.L1::no_allocate.f32 %0, [%1];\n" : "=f"(v) : "l"(p));
    return v;
}

// An activation load: every warp of the K range reads the same rows. Through L2 only (ld.global.cg), never the non-coherent L1 path:
// launched as a programmatic dependent, this grid starts while earlier launches still run on its SMs, and an L1 line of x cached
// there before the launch that writes x finished would survive griddepcontrol.wait (stale rows: garbage text at 9-16 decode rows).
static __device__ __forceinline__ uint4 f8d_ldx(const f8d_u8* p)
{
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

// An activation scale load, through L2 only like f8d_ldx.
static __device__ __forceinline__ float f8d_ldxs(const f8d_u8* p)
{
    return __ldcg((const float*)p);
}

static __device__ __forceinline__ void f8d_mma(float* c, f8d_u32 a0, f8d_u32 a1, f8d_u32 a2, f8d_u32 a3, f8d_u32 b0, f8d_u32 b1)
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Waits for the launch this one depends on (its completion and memory); a no-op without a programmatic dependency.
static __device__ __forceinline__ void f8d_wait_previous()
{
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

static __device__ __forceinline__ void f8d_prefetch_l2(const void* p, f8d_u32 bytes)
{
#if __CUDA_ARCH__ >= 900
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(p), "r"(bytes) : "memory");
#endif
}

#if F8D_SMEM
// A 16-byte copy of weights into the warp's ring, through L2 only (cp.async.cg).
static __device__ __forceinline__ void f8d_cp16(void* dst, const f8d_u8* src)
{
    const f8d_u32 d = (f8d_u32)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src) : "memory");
}

// A 4-byte copy (the split rows' scales of F8D_MOE).
static __device__ __forceinline__ void f8d_cp4(void* dst, const f8d_u8* src)
{
    const f8d_u32 d = (f8d_u32)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(d), "l"(src) : "memory");
}

static __device__ __forceinline__ void f8d_cp_commit()
{
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

// Waits until at most Pending of this thread's copy groups are in flight.
template <int Pending>
static __device__ __forceinline__ void f8d_cp_wait()
{
    asm volatile("cp.async.wait_group %0;\n" :: "n"(Pending) : "memory");
}

static __device__ __forceinline__ uint4 f8d_lds(const f8d_u8* p)
{
    return *(const uint4*)p;
}
#endif

// One K block's operands of a lane: weight rows g and g + 8 of each fragment and token g + 8 j, both 64-value chunks; the scales of
// rows g, g + 8 and of tokens 2 c, 2 c + 1 (+ 8 j).
struct F8dStage
{
    uint4 w[F8D_RF][2][2];
    uint4 x[F8D_NT][2];
    float sw[F8D_RF][2];
    float sx[F8D_NT][2];
};

extern "C" __global__ void __launch_bounds__(F8D_THREADS) gemm_fp8_decode(F8dParams p)
{
    const f8d_u32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const f8d_u32 rt = warp / F8D_KS, ks = warp % F8D_KS;
    const f8d_u32 g = lane >> 2, c = lane & 3;
    const f8d_u32 kb0 = ks * F8D_NKB;

#if F8D_MOE
    // The routing tile (written by moe_route, the launch before): its expert, its first sorted position and its rows. Read through L2 only
    // (f8d_ldx's reason) after the wait for that launch.
    f8d_wait_previous();
    if (blockIdx.y >= __ldcg(p.scratch))
    {
        return;
    }

    const f8d_u32 expert = __ldcg(p.scratch + 1 + 3 * blockIdx.y), tileRows = __ldcg(p.scratch + 3 + 3 * blockIdx.y);
    const f8d_u32* const tileItems = p.scratch + 1 + 3 * MAXTILES + __ldcg(p.scratch + 2 + 3 * blockIdx.y);
    // The item at row t of the tile (rows past it: the last one's), and the row of x it reads.
    auto itemAt = [&](f8d_u32 t) { return __ldcg(tileItems + min(t, tileRows - 1)); };
    auto xRow = [&](f8d_u32 t) { return X_TOKEN ? itemAt(t) / S : itemAt(t); };
    // Token fragments holding rows of the tile (the others run no MMAs).
    const f8d_u32 liveFragments = (tileRows + 7) / 8;
    const f8d_u8* const wExpert = p.w + (f8d_u64)expert * EXPERT_BYTES;
#if DUAL
    const f8d_u8* const w2Expert = p.w2 + (f8d_u64)expert * EXPERT_BYTES;
#endif
#endif

    // Per fragment: the code and scale pointers of row g of the block's current tile (row g + 8: K and 32 bytes further).
    const f8d_u8* wc[F8D_RF];
    const f8d_u8* wsc[F8D_RF];
    // The warp's matrix, output and output row stride, and its first row in that matrix (MULTI: the member its rows lie in).
    const f8d_u8* wb = p.w;
    float* yb = p.y;
    f8d_u32 ys = Y_STRIDE, nw = 0;
    auto rows = [&](f8d_u32 tile) {
        f8d_u32 n0 = (tile * F8D_RT + rt) * F8D_ROWS;
#if MULTI
        wb = p.w;
        yb = p.y;
        ys = MULTI_O1;
        if (n0 >= MULTI_O1)
        {
#if MULTI > 2
            const bool third = n0 >= MULTI_O2;
            wb = third ? p.w_2 : p.w_1;
            yb = third ? p.y_2 : p.y_1;
            ys = third ? N - MULTI_O2 : MULTI_O2 - MULTI_O1;
            n0 -= third ? MULTI_O2 : MULTI_O1;
#else
            wb = p.w_1;
            yb = p.y_1;
            ys = N - MULTI_O1;
            n0 -= MULTI_O1;
#endif
        }
#endif
        nw = n0;
#pragma unroll
        for (int f = 0; f < F8D_RF; f++)
        {
#if DUAL && F8D_MOE
            const f8d_u8* w = f < F8D_OUT_FRAGS ? wExpert : w2Expert;
            const f8d_u32 n = n0 + (f % F8D_OUT_FRAGS) * 16 + g;
#elif DUAL
            const f8d_u8* w = f < F8D_OUT_FRAGS ? p.w : p.w2;
            const f8d_u32 n = n0 + (f % F8D_OUT_FRAGS) * 16 + g;
#elif F8D_MOE
            const f8d_u8* w = wExpert;
            const f8d_u32 n = n0 + f * 16 + g;
#else
            const f8d_u8* w = wb;
            const f8d_u32 n = n0 + f * 16 + g;
#endif
#if F8D_MOE
            // Split rows: row n's codes, then its K / 128 scales.
            wc[f] = w + (f8d_u64)n * F8D_RS + c * 16;
            wsc[f] = w + (f8d_u64)n * F8D_RS + K;
#else
            const f8d_u8* group = w + (n >> 7) * F8D_GROUP_BYTES;
            wc[f] = group + (f8d_u64)(n & 127) * K + c * 16;
            wsc[f] = group + 128ull * K + (n & 127) * 4;
#endif
        }
    };

    const f8d_u8* xc[F8D_NT];
    const f8d_u8* xsc[F8D_NT][2];
#pragma unroll
    for (int j = 0; j < F8D_NT; j++)
    {
#if F8D_MOE
        xc[j] = p.x + (f8d_u64)xRow(g + j * 8) * F8D_RS + c * 16;
        xsc[j][0] = p.x + (f8d_u64)xRow(2 * c + j * 8) * F8D_RS + K;
        xsc[j][1] = p.x + (f8d_u64)xRow(2 * c + 1 + j * 8) * F8D_RS + K;
#else
        xc[j] = p.x + (f8d_u64)min(g + j * 8, p.T - 1) * F8D_RS + c * 16;
        xsc[j][0] = p.x + (f8d_u64)min(2 * c + j * 8, p.T - 1) * F8D_RS + K;
        xsc[j][1] = p.x + (f8d_u64)min(2 * c + 1 + j * 8, p.T - 1) * F8D_RS + K;
#endif
    }

    auto loadW = [&](F8dStage& s, f8d_u32 kb) {
#pragma unroll
        for (int f = 0; f < F8D_RF; f++)
        {
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                s.w[f][h][0] = f8d_ldw(wc[f] + h * 8 * F8D_WRS + kb * 128);
                s.w[f][h][1] = f8d_ldw(wc[f] + h * 8 * F8D_WRS + kb * 128 + 64);
            }
            s.sw[f][0] = f8d_ldws(wsc[f] + kb * F8D_WSKB);
            s.sw[f][1] = f8d_ldws(wsc[f] + kb * F8D_WSKB + F8D_WSH);
        }
    };
    auto loadX = [&](F8dStage& s, f8d_u32 kb) {
#pragma unroll
        for (int j = 0; j < F8D_NT; j++)
        {
            s.x[j][0] = f8d_ldx(xc[j] + kb * 128);
            s.x[j][1] = f8d_ldx(xc[j] + kb * 128 + 64);
            s.sx[j][0] = f8d_ldxs(xsc[j][0] + kb * 4);
            s.sx[j][1] = f8d_ldxs(xsc[j][1] + kb * 4);
        }
    };

#if F8D_KS > 1
    __shared__ float red[F8D_RT][F8D_KS - 1][F8D_RF * F8D_NT * 4][32];
#endif
    float acc[F8D_RF][F8D_NT][4];
    // The MMAs of one K block (weights, x and scales in s), added to acc scaled by sx[t, block] * sw[n, block].
    auto consume = [&](const F8dStage& s) {
        float part[F8D_RF][F8D_NT][4];
#pragma unroll
        for (int f = 0; f < F8D_RF; f++)
        {
#pragma unroll
            for (int j = 0; j < F8D_NT; j++)
            {
#pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    part[f][j][e] = 0.0f;
                }
#if F8D_MOE
                if (j > 0 && j >= liveFragments)
                {
                    continue;
                }
#endif
#pragma unroll
                for (int ch = 0; ch < 2; ch++)
                {
                    const uint4 lo = s.w[f][0][ch], hi = s.w[f][1][ch], xv = s.x[j][ch];
                    f8d_mma(part[f][j], lo.x, hi.x, lo.y, hi.y, xv.x, xv.y);
                    f8d_mma(part[f][j], lo.z, hi.z, lo.w, hi.w, xv.z, xv.w);
                }
            }
        }
#pragma unroll
        for (int f = 0; f < F8D_RF; f++)
        {
#pragma unroll
            for (int j = 0; j < F8D_NT; j++)
            {
                acc[f][j][0] = fmaf(part[f][j][0], s.sx[j][0] * s.sw[f][0], acc[f][j][0]);
                acc[f][j][1] = fmaf(part[f][j][1], s.sx[j][1] * s.sw[f][0], acc[f][j][1]);
                acc[f][j][2] = fmaf(part[f][j][2], s.sx[j][0] * s.sw[f][1], acc[f][j][2]);
                acc[f][j][3] = fmaf(part[f][j][3], s.sx[j][1] * s.sw[f][1], acc[f][j][3]);
            }
        }
    };

#if F8D_SMEM
    extern __shared__ __align__(16) f8d_u8 f8d_ring[];
    f8d_u8* const ring = f8d_ring + warp * F8D_WARP_BYTES;
    // Copy lanes: lane l copies bytes [16 (l % (8 F8D_SB)), +16) of the stage's K range of rows l / (8 F8D_SB) + 4 / F8D_SB i.
    constexpr f8d_u32 rowLanes = 8 * F8D_SB, rowsPerCopy = 32 / rowLanes;
    const f8d_u32 cr = lane / rowLanes, cb = (lane % rowLanes) * 16;
    // Stage st's copies (K blocks kb0 + F8D_SB st ...) into ring slot st % F8D_STAGES, one commit group (empty past the range, so that
    // the wait counts stay uniform).
    auto issue = [&](f8d_u32 stage) {
        if (stage < F8D_NST)
        {
            f8d_u8* buf = ring + (stage % F8D_STAGES) * F8D_STAGE_BYTES;
            const f8d_u32 kb = kb0 + stage * F8D_SB;
#pragma unroll
            for (int f = 0; f < F8D_RF; f++)
            {
                // Row 0 of fragment f (wc[f] points at row g, byte 16 c).
                const f8d_u8* w0 = wc[f] - (f8d_u64)g * F8D_WRS - c * 16 + (f8d_u64)kb * 128 + cb;
#pragma unroll
                for (int i = 0; i < 16 / rowsPerCopy; i++)
                {
                    const f8d_u32 r = i * rowsPerCopy + cr;
                    f8d_cp16(buf + (f * 16 + r) * F8D_SRS + cb, w0 + (f8d_u64)r * F8D_WRS);
                }
            }
#if F8D_MOE
            // The scales of row r of fragment f in K block j (4 bytes after its row's codes), to the grouped layout's place in the stage.
#pragma unroll
            for (f8d_u32 i = lane; i < F8D_SB * F8D_RF * 16; i += 32)
            {
                const f8d_u32 j = i / (F8D_RF * 16), f = (i / 16) % F8D_RF, r = i % 16;
                f8d_cp4(buf + F8D_SW_BYTES + (j * F8D_RF + f) * 64 + r * 4, wsc[f] - (f8d_u64)g * F8D_RS + (f8d_u64)r * F8D_RS + (kb + j) * 4);
            }
#else
            if (lane < F8D_SB * F8D_RF * 4)
            {
                // The scales of the 16 rows of fragment f in K block j: 64 contiguous bytes of the group's scale block.
                const f8d_u32 j = lane / (F8D_RF * 4), f = (lane / 4) % F8D_RF, q = lane % 4;
                f8d_cp16(buf + F8D_SW_BYTES + (j * F8D_RF + f) * 64 + q * 16, wsc[f] - g * 4 + (kb + j) * 512 + q * 16);
            }
#endif
        }
        f8d_cp_commit();
    };
    F8dStage cur[F8D_SB], next[F8D_SB];
#else
    F8dStage st[F8D_DEPTH];
#endif
    bool first = true;
    for (f8d_u32 tile = blockIdx.x; tile < F8D_TILES; tile += gridDim.x)
    {
        rows(tile);
#if F8D_SMEM
#pragma unroll
        for (int s = 0; s < F8D_STAGES - 1; s++)
        {
            issue(s);
        }
#else
#pragma unroll
        for (int d = 0; d < F8D_DEPTH; d++)
        {
            if (d < F8D_NKB)
            {
                loadW(st[d], kb0 + d);
            }
        }
#endif
        if (first)
        {
#if F8D_L2 > 0 && !F8D_SMEM
            // Lane l < 16 F8D_RF asks L2 for K blocks [F8D_DEPTH, F8D_DEPTH + F8D_L2) of its range of weight row l of the warp.
            if (lane < 16 * F8D_RF && F8D_NKB > F8D_DEPTH)
            {
                const f8d_u32 f = lane >> 4, r = lane & 15;
                const f8d_u32 kbs = min(F8D_L2, F8D_NKB - F8D_DEPTH);
                f8d_prefetch_l2(wc[f] - (g * K + c * 16) + (f8d_u64)r * K + (kb0 + F8D_DEPTH) * 128, kbs * 128);
            }
#endif
#if !F8D_MOE
            f8d_wait_previous();
#endif
            first = false;
        }

#pragma unroll
        for (int f = 0; f < F8D_RF; f++)
        {
#pragma unroll
            for (int j = 0; j < F8D_NT; j++)
            {
#pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    acc[f][j][e] = 0.0f;
                }
            }
        }

#if F8D_SMEM
#pragma unroll
        for (int b = 0; b < F8D_SB; b++)
        {
            loadX(cur[b], kb0 + b);
        }
        for (f8d_u32 s = 0; s < F8D_NST; s++)
        {
            issue(s + F8D_STAGES - 1);
            if (s + 1 < F8D_NST)
            {
#pragma unroll
                for (int b = 0; b < F8D_SB; b++)
                {
                    loadX(next[b], kb0 + (s + 1) * F8D_SB + b);
                }
            }
            f8d_cp_wait<F8D_STAGES - 1>();
            __syncwarp();
            const f8d_u8* buf = ring + (s % F8D_STAGES) * F8D_STAGE_BYTES;
#pragma unroll
            for (int b = 0; b < F8D_SB; b++)
            {
#pragma unroll
                for (int f = 0; f < F8D_RF; f++)
                {
#pragma unroll
                    for (int h = 0; h < 2; h++)
                    {
                        const f8d_u8* row = buf + (f * 16 + g + 8 * h) * F8D_SRS + b * 128 + c * 16;
                        cur[b].w[f][h][0] = f8d_lds(row);
                        cur[b].w[f][h][1] = f8d_lds(row + 64);
                        cur[b].sw[f][h] = *(const float*)(buf + F8D_SW_BYTES + (b * F8D_RF + f) * 64 + (g + 8 * h) * 4);
                    }
                }
                consume(cur[b]);
            }
            // Every lane has read the slot before the next iteration's copies overwrite it.
            __syncwarp();
#pragma unroll
            for (int b = 0; b < F8D_SB; b++)
            {
                cur[b] = next[b];
            }
        }
#else
#pragma unroll
        for (int d = 0; d < F8D_DEPTH; d++)
        {
            if (d < F8D_NKB)
            {
                loadX(st[d], kb0 + d);
            }
        }
        for (f8d_u32 i = 0; i < F8D_NKB; i += F8D_DEPTH)
        {
#pragma unroll
            for (int d = 0; d < F8D_DEPTH; d++)
            {
                if (i + d < F8D_NKB)
                {
                    F8dStage& s = st[d];
                    consume(s);
                    if (i + d + F8D_DEPTH < F8D_NKB)
                    {
                        loadW(s, kb0 + i + d + F8D_DEPTH);
                        loadX(s, kb0 + i + d + F8D_DEPTH);
                    }
                }
            }
        }
#endif
#if F8D_KS > 1
        // The K split's partial sums, added in ascending K order by the row tile's first warp.
        if (ks > 0)
        {
#pragma unroll
            for (int f = 0; f < F8D_RF; f++)
            {
#pragma unroll
                for (int j = 0; j < F8D_NT; j++)
                {
#pragma unroll
                    for (int e = 0; e < 4; e++)
                    {
                        red[rt][ks - 1][(f * F8D_NT + j) * 4 + e][lane] = acc[f][j][e];
                    }
                }
            }
        }
        __syncthreads();
        if (ks == 0)
        {
#pragma unroll
            for (int q = 0; q < F8D_KS - 1; q++)
            {
#pragma unroll
                for (int f = 0; f < F8D_RF; f++)
                {
#pragma unroll
                    for (int j = 0; j < F8D_NT; j++)
                    {
#pragma unroll
                        for (int e = 0; e < 4; e++)
                        {
                            acc[f][j][e] += red[rt][q][(f * F8D_NT + j) * 4 + e][lane];
                        }
                    }
                }
            }
        }
#endif

        // Lane outputs per fragment f, token fragment j: (row g, tokens 2 c, 2 c + 1) and (row g + 8, the same tokens).
        if (ks == 0)
        {
            const f8d_u32 n0 = nw;
#pragma unroll
            for (int f = 0; f < F8D_OUT_FRAGS; f++)
            {
#pragma unroll
                for (int j = 0; j < F8D_NT; j++)
                {
#pragma unroll
                    for (int e = 0; e < 4; e++)
                    {
                        const f8d_u32 n = n0 + f * 16 + g + (e >> 1) * 8, t = j * 8 + 2 * c + (e & 1);
#if F8D_MOE
                        // The tile's rows store into their items' rows; rows past the tile store nothing (predicated, as below).
                        const bool live = t < tileRows;
                        const f8d_u32 item = itemAt(t);
                        float* y = yb + (f8d_u64)item * ys + n;
#if DUAL
                        f8d_st1(y, NM_EPI2(acc[f][j][e], acc[f + F8D_OUT_FRAGS][j][e], expert, n), live);
#elif defined(NM_EPI1)
                        f8d_st1(y, NM_EPI1(acc[f][j][e], expert, n, item / S, item % S), live);
#else
                        f8d_st1(y, acc[f][j][e], live);
#endif
#else
                        // Tokens past the batch store nothing (predicated at the last token's row: no per-lane branch, f8d_st1).
                        const bool live = t < p.T;
                        float* y = yb + (f8d_u64)(live ? t : p.T - 1) * ys + n;
#if DUAL
                        f8d_st1(y, F8D_EPI2(acc[f][j][e], acc[f + F8D_OUT_FRAGS][j][e]), live);
#else
                        f8d_st1(y, acc[f][j][e], live);
#endif
#endif
                    }
                }
            }
        }
#if F8D_QSTORE
        // The E4M3 rows of the tile's 128-value groups, by the block completing each (its block barriers also order the reuse of red).
#if F8D_TILE_ROWS >= 128
#pragma unroll 1
        for (f8d_u32 gi = 0; gi < F8D_TILE_ROWS / 128; gi++)
        {
            f8q_group_store<F8D_THREADS / 32, (8 * F8D_NT + F8D_THREADS / 32 - 1) / (F8D_THREADS / 32)>(p.y, Y_STRIDE, p.q, p.qarr, tile * (F8D_TILE_ROWS / 128) + gi, 1, p.T);
        }
#else
        f8q_group_store<F8D_THREADS / 32, (8 * F8D_NT + F8D_THREADS / 32 - 1) / (F8D_THREADS / 32)>(p.y, Y_STRIDE, p.q, p.qarr, tile / (128 / F8D_TILE_ROWS), 128 / F8D_TILE_ROWS, p.T);
#endif
#endif
#if F8D_KS > 1
        // The next tile's partial sums reuse red.
        __syncthreads();
#endif
    }
}
