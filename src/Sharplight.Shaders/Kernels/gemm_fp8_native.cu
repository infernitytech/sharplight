// FP8 GEMM written in CUDA C++ for the CUDA provider (DeviceFeatures.NativeGemmFp8, compute capability 8.9 and later):
// y[t, n] = sum_k x[t, k] * W[n, k] with E4M3 activations and weights in 128-value scale groups along K. Compiled by NVRTC from
// this file, not by Slang: it uses what the Slang kernels cannot express on CUDA, cp.async copies into a three-stage ring of
// 32 KB K blocks in dynamic shared memory (96 KB, above the 48 KB static limit), with a 128-byte XOR swizzle so that ldmatrix
// reads and the copies are free of bank conflicts.
//
// Operands, both with the scales of a K block for consecutive rows next to each other, so that a tile's scales are a few
// 16-byte copies per K block instead of one 4-byte load from a separate line per row:
//  * x: the rows of quantize_fp8 ([K codes][K / 128 f32 scales] per row, row capacity XCAP), followed by the dense copy of the
//    scales that quantize_fp8 writes with DENSE_SCALES: [K / 128][XCAP] f32 at byte XCAP * (K + K / 32).
//  * W (and W2): the 128-row groups of WeightRepack.Fp8B128Grouped (f8e4m3_b128g): per group [128 rows of K codes][K / 128
//    blocks of 128 f32 scales], the same bytes per row as f8e4m3_b128r. Requires N % 128 == 0.
//
// Tile: F8N_BM (128 or 64) tokens x F8N_BN weight rows per block of F8N_WM x F8N_WN warps; a warp owns (F8N_BM / F8N_WM) x (F8N_BN / F8N_WN)
// outputs as m16n8k32 E4M3 fragments with f32 accumulation. Per 128-value K block the warp loads its B fragments once and
// then, one 16-row fragment at a time, sums the block's MMAs in a fresh accumulator and adds it scaled by
// sx[t, block] * sw[n, block] (one fused multiply-add per output per block, as gemm_fp8.slang).
//
// DUAL: two weight matrices of the same shape (w, w2; gate and up) share x; the B tile's 8-row groups alternate between them so
// each thread holds both results of an output and stores F8N_EPI2(a, b) (the generated epilogue); a block covers F8N_BN / 2
// outputs.
//
// MULTI (2 or 3, not with DUAL): the multi-output form over the concatenated rows of two or three matrices of one K (q / k / v), each
// with its own output (dense rows of its width): rows [0, MULTI_O1) are w's into y, [MULTI_O1, MULTI_O2) w_1's into y_1, the rest w_2's
// into y_2; a block's weight tile lies in one matrix (MULTI_O1, MULTI_O2 multiples of 128), so each output sums its K blocks as the
// matrix's own launch would.
//
// Y16_MIN (#1247; single-matrix form only): at steps of Y16_MIN rows or more, y is stored as bf16 (rounded to nearest even) in the first
// half of its bytes, element e as 16-bit word e (Y_STRIDE == N), for the fused row norm that loads it so (RowNormKernelSource.Bf16Inputs).
// Y16_ALL: at every step (the lowering launches it only for steps from Y16_MIN rows on, so the kernel has no f32 store path).
//
// F8N_RES (#1149; single-matrix f32 form only): the store adds res[t, n] (rows of Y_STRIDE, the residual stream a following row norm
// reads): y = res + product, one round-to-nearest f32 add (no contraction), the Add the row norm's group computed before; y may be res.
// RES16_IN / RES16_OUT (with F8N_RES, #1483: a bf16 residual stream): at steps of that many rows or more (1: every step, no runtime test;
// 0: never) res is read / y is written as bf16 words (element (t, n) as 16-bit word t Y_STRIDE + n, rounded to nearest even after the
// add), as gemm_f16_native.cu's RES16_IN / RES16_OUT.
//
// F8N_KS (#1508; single-matrix f32 form: not with DUAL, MULTI, Y16_MIN, F8N_RES or F8N_SLICES): a K split of F8N_KS equal slices of
// whole 128-value K blocks ((K / 128) % F8N_KS == 0). Block z of the grid sums slice z (its K blocks as above, from a fresh total) into
// partials [F8N_KS][T][N] at y (Y_STRIDE == N), then counts itself in arrivals[tile] (the tile's slot, zero before the launch); the last
// block of a tile resets it and adds the tile's partials in slice order, ((0 + p0) + p1) + ... (as matmul.slang's splitk_reduce), into
// yout (dense rows of N).
// DUAL with F8N_KS (#1958): the partials of slice z are rows of 2 F8N_PN floats (w's sums of outputs F8N_PN0 + c in column c, w2's in
// F8N_PN + c); the fix-up adds both matrices' slices in slice order and stores F8N_EPI2 of the totals into yout (rows of Y_STRIDE).
// F8N_KSW (#1958; DUAL with F8N_KS, one token tile, a 1-D grid of F8N_KSW + (tiles - F8N_KSW) F8N_KS blocks): the tail split. Blocks
// [0, F8N_KSW) take weight tile blockIdx.x whole (all K blocks, F8N_EPI2 stored into yout as without a split); the tiles after them are
// split into F8N_KS slices, block F8N_KSW + q taking slice q % F8N_KS of tile F8N_KSW + q / F8N_KS, with the split's partials (F8N_PN0 =
// F8N_KSW (F8N_BN / 2)) and fix-up. The hardware hands blocks out in index order, so the whole tiles fill the full waves and the slices
// the last, short one (one block per SM: its blocks would otherwise leave most SMs idle, while each SM streams its tile at the pace of
// one block). The split tiles' outputs round differently from the whole tiles' (f32 slices added at the end), the same run to run.
// F8N_SLICES (#1508; same restrictions except F8N_RES (#1648: the store adds the residual to the total), not with F8N_KS): the same slices in one block: the K blocks of each slice are summed into
// fresh accumulators, which are then added to a running total in slice order, ((0 + s0) + s1) + ..., and the total is stored: the
// split launch and its reduction's result bit for bit, without the partials (batch-invariant serving: one split for every row count).
//
// F8N_BLOCK_SCALED (#1507; DeviceFeatures.BlockScaledFp8, compute capability 12.x, compiled for compute_XYf with SL_FAMILY_ARCH): the
// block-scaled MMA of gemm_fp8_tma.cu's F8N_BLOCK_SCALED on the same power-of-two scales (activation rows with E4M3_UE8M0, weights of
// WeightRepack.Fp8B128GroupedUe8m0): the scales' exponent fields go to mma ... kind::mxf8f6f4.block_scale as UE8M0 scale vectors and every
// MMA adds into the output's running accumulator (no fresh accumulator and no promotion per K block), K block by K block and within a
// block K step by K step, as gemm_fp8_tma.cu's 128- and 256-row tiles do; then the weight rows' mantissa factors (f8n_residuals, #1339)
// multiply the sums once all K blocks are in, before F8N_EPI2 and the stores. So every tile form here and the block-scaled tiles of
// gemm_fp8_tma.cu give an output the same bits (batch-invariant serving keeps the block-scaled mode). With F8N_SLICES the slices' sums
// (each from a fresh accumulator) are added in slice order and the factor multiplies the total; with F8N_KS the partials are stored
// unscaled and the fix-up multiplies its sums: the same results. F8N_KADD (#1361 measurement switch) as gemm_fp8_tma.cu's.
//
// F8N_QSTORE (#2348; DUAL in one token tile (T <= F8N_BM), without F8N_KS or with the tail split F8N_KSW): besides the f32 outputs (y, or
// yout with F8N_KSW), the down projection's E4M3 activation rows of them at q (QCAP rows, quantize_fp8's layout with the dense scale copy):
// quantize_fp8's codes and scales bit for bit, so the readers' quantize_fp8 launch goes. A 128-value group spans F8N_QPARTS tiles; one
// designated block per group, dispatched after the group's other blocks, waits for their signals (counters at qarr, one per group, zero
// before the launch) and quantizes the group from the f32 rows in L2 (fp8_group_store.cu, placed in front of this file; #2421): the plain
// tiles and the tail split's split groups by the group's last tile (its fix-up), the tail split's groups of whole tiles by the split blocks
// of the last wave. The other blocks signal and leave without waiting for the counter's return.
//
// F8N_MOE (#2772): the expert-grouped form of a MatMulId with block-scaled E4M3 expert stacks in the split row layout
// (WeightRepack.Fp8B128Split, f8e4m3_b128r: per row [K codes][K / 128 f32 scales], EXPERT_BYTES per expert) for prompt-sized batches, where
// an expert sees tens of rows or more: gemm_fp8_decode.cu's F8D_MOE (#2767) streams the weights for a few rows per expert, this form tiles
// them. Each block takes one routing tile of moe_route (moe.slang: [0] = tile count, [1 + 3 i ..] = tile i {expert, row offset, rows},
// [1 + 3 MAXTILES + o] = item at sorted position o; at most F8N_BM rows) by blockIdx.y and F8N_BN weight rows of the tile's expert by
// blockIdx.x. Activation row r of the tile is the E4M3 row of x (quantize_fp8's rows, [K codes][K / 128 f32 scales], row stride K + K / 32;
// no dense scale copy) of its item: item / S with X_TOKEN (x per token), else the item. The ring copies the codes as the dense form does and
// the rows' scales (activation rows and the split weight rows: not next to each other) as 4-byte copies; rows past the tile copy nothing,
// and with F8N_FSKIP the warps skip the MMAs of their 16-row fragments past the tile's rows (warp-uniform). The store writes item rows
// of y (Y_STRIDE apart) through NM_EPI2(m0, m1, e, n) (DUAL) or NM_EPI1(m, e, n, t, s) when defined (gemm_moe_native.cu's generated
// epilogues over NM_EPI_FIELDS), else the product. Each output sums its K blocks as the dense form does (fresh accumulator per K block,
// scaled by sx * sw), so an item's row does not depend on the batch or its place in the routing. Parameters: x, w, (w2), scratch, y,
// NM_EPI_FIELDS, T. Not with MULTI, Y16_MIN, F8N_RES, F8N_KS, F8N_SLICES, F8N_BLOCK_SCALED or F8N_QSTORE.
//
// Specialization macros: K, N (all rows with MULTI), Y_STRIDE, XCAP, F8N_BM (default 128), F8N_BN, DUAL, F8N_EPI2 (DUAL), MULTI, MULTI_O1,
// MULTI_O2, Y16_MIN, F8N_RES, F8N_KS, F8N_SLICES, F8N_BLOCK_SCALED, F8N_KADD, F8N_QSTORE, QCAP (F8N_QSTORE), F8N_MOE with EXPERT_BYTES, S,
// MAXTILES, X_TOKEN, F8N_FSKIP and NM_EPI2 / NM_EPI1 / NM_EPI_FIELDS. Requires K % 512 == 0 (16-byte aligned rows of K + K / 32 bytes),
// N % 128 == 0 (F8N_MOE: N % F8N_BOUT == 0), XCAP % 128 == 0 and an even Y_STRIDE. Grid: x = token tiles, y = weight tiles (F8N_MOE: x = weight
// tiles, y = routing tiles; blocks past the tile count return).
#ifndef DUAL
#define DUAL 0
#endif
#ifndef F8N_BM
#define F8N_BM 128
#endif
#ifndef F8N_MOE
#define F8N_MOE 0
#endif
#ifndef X_TOKEN
#define X_TOKEN 0
#endif
#ifndef F8N_FSKIP
#define F8N_FSKIP 0
#endif
#ifndef MULTI
#define MULTI 0
#endif
// K blocks of each weight row the block asks L2 for before the wait for the previous launch (0: none).
#ifndef F8N_L2
#define F8N_L2 0
#endif
#if MULTI && DUAL
#error "gemm_fp8_native: MULTI with DUAL"
#endif
#ifndef Y16_MIN
#define Y16_MIN 0
#endif
#ifndef Y16_ALL
#define Y16_ALL 0
#endif
#if Y16_MIN && (MULTI || DUAL)
#error "gemm_fp8_native: Y16_MIN with MULTI or DUAL"
#endif
#ifndef F8N_RES
#define F8N_RES 0
#endif
#if F8N_RES && (MULTI || DUAL || Y16_MIN)
#error "gemm_fp8_native: F8N_RES with MULTI, DUAL or Y16_MIN"
#endif
#ifndef RES16_IN
#define RES16_IN 0
#endif
#ifndef RES16_OUT
#define RES16_OUT 0
#endif
#if (RES16_IN || RES16_OUT) && !F8N_RES
#error "gemm_fp8_native: RES16_IN / RES16_OUT without F8N_RES"
#endif
#ifndef F8N_KS
#define F8N_KS 1
#endif
#ifndef F8N_SLICES
#define F8N_SLICES 1
#endif
#if (F8N_KS > 1 || F8N_SLICES > 1) && (MULTI || Y16_MIN || (F8N_SLICES > 1 && DUAL) || (F8N_KS > 1 && (F8N_RES || F8N_SLICES > 1)))
#error "gemm_fp8_native: F8N_KS / F8N_SLICES only in the f32 forms without MULTI (F8N_SLICES not with DUAL), one of them (F8N_RES with F8N_SLICES only)"
#endif
#if (K / 128) % F8N_KS != 0 || (K / 128) % F8N_SLICES != 0
#error "gemm_fp8_native: F8N_KS / F8N_SLICES must divide the K blocks"
#endif
#ifndef F8N_BLOCK_SCALED
#define F8N_BLOCK_SCALED 0
#endif
#ifndef F8N_KADD
#define F8N_KADD 0
#endif
#ifdef F8N_KSW
#if F8N_KS < 2 || !DUAL || F8N_BLOCK_SCALED
#error "gemm_fp8_native: F8N_KSW needs F8N_KS and DUAL, not F8N_BLOCK_SCALED"
#endif
// The K split's partials cover the outputs from F8N_PN0 on, F8N_PN of each matrix (F8N_KSW: the tiles after the whole ones).
#define F8N_PN0 (F8N_KSW * (F8N_BN / 2))
#else
#define F8N_PN0 0
#endif
#define F8N_PN (N - F8N_PN0)
#ifndef F8N_QSTORE
#define F8N_QSTORE 0
#endif
// Weight rows per block: 128, or 64 for decode batches (twice the blocks for the same weights, so the last wave is shorter).
#ifndef F8N_BN
#define F8N_BN 128
#endif
#if F8N_MOE && (MULTI || Y16_MIN || F8N_RES || F8N_KS > 1 || F8N_SLICES > 1 || F8N_BLOCK_SCALED || F8N_QSTORE || defined(F8N_KSW))
#error "gemm_fp8_native: F8N_MOE without MULTI, Y16_MIN, F8N_RES, F8N_KS, F8N_SLICES, F8N_BLOCK_SCALED, F8N_QSTORE or F8N_KSW"
#endif
#if F8N_FSKIP && !F8N_MOE
#error "gemm_fp8_native: F8N_FSKIP is an F8N_MOE form"
#endif
// 64-row tiles (batches of 65 to a few hundred rows: twice the blocks) keep four stages in the same 99 KB.
// F8N_STAGES (#1638): the lowering's deeper rings for the fewest rows (one block per SM; the same sums in the same order; F8N_MOE: set
// by the lowering for each routing tile height).
#ifndef F8N_STAGES
#if F8N_BM == 64
#define F8N_STAGES 4
#else
#define F8N_STAGES 3
#endif
#endif
#define F8N_WM 2
#define F8N_WN 4
#define F8N_THREADS (F8N_WM * F8N_WN * 32)
#define F8N_TM (F8N_BM / F8N_WM)
#define F8N_TN (F8N_BN / F8N_WN)
#define F8N_FM (F8N_TM / 16)
#define F8N_FN (F8N_TN / 8)
#define F8N_STAGE_BYTES ((F8N_BM + F8N_BN) * 128 + (F8N_BM + F8N_BN) * 4)
#define F8N_RS ((unsigned long long)K + K / 32)
#define F8N_GROUP_BYTES (128ull * F8N_RS)
// Bytes from a weight row's codes to the next row's: the 128-row groups (K), or the split rows of the expert stacks (F8N_MOE).
#if F8N_MOE
#define F8N_WRS F8N_RS
#else
#define F8N_WRS ((unsigned long long)K)
#endif
#if DUAL
#define F8N_BOUT (F8N_BN / 2)
#else
#define F8N_BOUT F8N_BN
#endif
#if F8N_QSTORE && (!DUAL || (F8N_KS > 1 && !defined(F8N_KSW)) || 128 % F8N_BOUT != 0)
#error "gemm_fp8_native: F8N_QSTORE needs DUAL, tiles within a 128-value group and no K split but the tail split"
#endif

typedef unsigned char f8n_u8;
typedef unsigned int f8n_u32;
typedef unsigned long long f8n_u64;

struct F8nParams
{
    const f8n_u8* x;
    const f8n_u8* w;
#if DUAL
    const f8n_u8* w2;
#endif
#if F8N_MOE
    const f8n_u32* scratch;
#endif
    float* y;
#if F8N_KS > 1
    float* yout;
    f8n_u32* arrivals;
#endif
#if F8N_RES
    const float* res;
#endif
#if F8N_QSTORE
    f8n_u8* q;
    f8n_u32* qarr;
#endif
#if MULTI
    const f8n_u8* w_1;
#if MULTI > 2
    const f8n_u8* w_2;
#endif
    float* y_1;
#if MULTI > 2
    float* y_2;
#endif
#endif
#if F8N_MOE && defined(NM_EPI_FIELDS)
    NM_EPI_FIELDS
#endif
    f8n_u32 T;
};

static __device__ __forceinline__ f8n_u32 f8n_smem(const void* p)
{
    return (f8n_u32)__cvta_generic_to_shared(p);
}

static __device__ __forceinline__ void f8n_cp16(f8n_u32 dst, const void* src)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}

// A 4-byte copy (F8N_MOE: the scales of the activation rows and of the split weight rows).
static __device__ __forceinline__ void f8n_cp4(f8n_u32 dst, const void* src)
{
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src));
}

static __device__ __forceinline__ void f8n_prefetch_l2(const void* p, f8n_u32 bytes)
{
#if __CUDA_ARCH__ >= 900
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(p), "r"(bytes) : "memory");
#endif
}

static __device__ __forceinline__ void f8n_commit()
{
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int Pending>
static __device__ __forceinline__ void f8n_wait()
{
    asm volatile("cp.async.wait_group %0;\n" :: "n"(Pending));
}

static __device__ __forceinline__ void f8n_ldsm4(f8n_u32 addr, f8n_u32& r0, f8n_u32& r1, f8n_u32& r2, f8n_u32& r3)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

#if F8N_BLOCK_SCALED
// c += (A * 2^(sa - 127)) (B * 2^(sb - 127)): the block-scaled E4M3 MMA of sm_120 as gemm_fp8_tma.cu issues it (kind::mxf8f6f4,
// scale_vec::1X, byte 0 of the scale registers, thread pairs 0 / 1 of each quad).
static __device__ __forceinline__ void f8n_mma_bs(float* c, const f8n_u32* a, f8n_u32 b0, f8n_u32 b1, f8n_u32 sa, f8n_u32 sb)
{
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                   "r"(sa), "h"((unsigned short)0), "h"((unsigned short)0), "r"(sb), "h"((unsigned short)0), "h"((unsigned short)0));
}

// The block-scaled MMA into the running accumulator, or (F8N_KADD) into zeroed registers whose sums f32 adds put into it, as gemm_fp8_tma.cu's.
static __device__ __forceinline__ void f8n_mma_acc(float* c, const f8n_u32* a, f8n_u32 b0, f8n_u32 b1, f8n_u32 sa, f8n_u32 sb)
{
#if F8N_KADD
    float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    f8n_mma_bs(part, a, b0, b1, sa, sb);
#pragma unroll
    for (int e = 0; e < 4; e++)
    {
        c[e] += part[e];
    }
#else
    f8n_mma_bs(c, a, b0, b1, sa, sb);
#endif
}
#else
static __device__ __forceinline__ void f8n_mma(float* c, const f8n_u32* a, f8n_u32 b0, f8n_u32 b1)
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// Predicated global stores (live: store, else nothing; #1274, #1636): the epilogue writes through these instead of branching on each
// lane's row, so ptxas has no per-lane branch to sink the accumulators' last mma.sync into (docs/notes/cuda.md, "Never branch on a
// per-lane condition ..."; gemm_fp4_native.cu's f4n_st2). st2: two f32 (8-byte aligned), st1: one f32.
static __device__ __forceinline__ void f8n_st2(float* a, float v0, float v1, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %3, 0;\n @q st.global.v2.f32 [%0], {%1, %2};\n}\n"
                 :: "l"(a), "f"(v0), "f"(v1), "r"((f8n_u32)live) : "memory");
}

static __device__ __forceinline__ void f8n_st1(float* a, float v, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q st.global.f32 [%0], %1;\n}\n" :: "l"(a), "f"(v), "r"((f8n_u32)live) : "memory");
}

#if RES16_OUT
static __device__ __forceinline__ void f8n_stw1(void* a, f8n_u32 w, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q st.global.b32 [%0], %1;\n}\n" :: "l"(a), "r"(w), "r"((f8n_u32)live) : "memory");
}
#endif

#if Y16_MIN || RES16_OUT
// Two 32-bit words (8-byte aligned).
static __device__ __forceinline__ void f8n_stw2(void* a, f8n_u32 w0, f8n_u32 w1, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %3, 0;\n @q st.global.v2.b32 [%0], {%1, %2};\n}\n"
                 :: "l"(a), "r"(w0), "r"(w1), "r"((f8n_u32)live) : "memory");
}

// One 16-bit value (the low half of v).
static __device__ __forceinline__ void f8n_sth(void* a, f8n_u32 v, bool live)
{
    asm volatile("{\n .reg .pred q;\n .reg .b16 h;\n setp.ne.u32 q, %2, 0;\n cvt.u16.u32 h, %1;\n @q st.global.b16 [%0], h;\n}\n"
                 :: "l"(a), "r"(v), "r"((f8n_u32)live) : "memory");
}
#endif

#if Y16_MIN || RES16_OUT
// f32 -> bf16, rounded to nearest even (PTX: NVRTC compiles this file without the fp16 headers).
static __device__ __forceinline__ f8n_u32 f8n_f2bf(float x)
{
    unsigned short r;
    asm("{ .reg .b16 t; cvt.rn.bf16.f32 t, %1; mov.b16 %0, t; }" : "=h"(r) : "f"(x));
    return r;
}
#endif

// Byte offset of 16-byte chunk c of row r in a stage tile of 128-byte rows (chunk c ^ (r % 8): conflict-free ldmatrix and copies).
static __device__ __forceinline__ f8n_u32 f8n_swz(f8n_u32 r, f8n_u32 c)
{
    return r * 128u + ((c ^ (r & 7u)) << 4);
}

// Codes of weight row n in the 128-row groups (F8N_MOE: of split row n).
static __device__ __forceinline__ const f8n_u8* f8n_wcodes(const f8n_u8* w, f8n_u32 n)
{
#if F8N_MOE
    return w + (f8n_u64)n * F8N_RS;
#else
    return w + (n >> 7) * F8N_GROUP_BYTES + (f8n_u64)(n & 127) * K;
#endif
}

// Scale of weight row n for K block kb (the 128 rows of a group are adjacent per block).
static __device__ __forceinline__ const f8n_u8* f8n_wscales(const f8n_u8* w, f8n_u32 n, f8n_u32 kb)
{
    return w + (n >> 7) * F8N_GROUP_BYTES + 128ull * K + kb * 512u + (n & 127) * 4u;
}

#if F8N_BLOCK_SCALED
// Epilogue factor of weight row n (#1339, gemm_fp8_tma.cu's f8n_wres): its K-block-0 scale with a zero exponent field, the mantissa in
// [1, 2) of a row kept with one exact non-power-of-two scale (1 for requantized rows, which multiplies exactly).
static __device__ __forceinline__ float f8n_wres(const f8n_u8* w, f8n_u32 n)
{
    return __uint_as_float((__ldg((const f8n_u32*)f8n_wscales(w, n, 0)) & 0x7FFFFFu) | 0x3F800000u);
}
#endif

// Weight matrix and row of B tile row r of the block's matrix w (DUAL: and w2; rows past its n rows are clamped: their outputs are never
// stored).
static __device__ __forceinline__ const f8n_u8* f8n_wrow(const f8n_u8* w, const f8n_u8* w2, f8n_u32 n, f8n_u32 n0, f8n_u32 r)
{
#if DUAL
    w = ((r >> 3) & 1) ? w2 : w;
    f8n_u32 row = min(n0 + (r >> 4) * 8 + (r & 7), n - 1);
#else
    (void)w2;
    f8n_u32 row = min(n0 + r, n - 1);
#endif
    return f8n_wcodes(w, row);
}

#if F8N_QSTORE
// Tiles per 128-value group and rows per warp of the group pass (fp8_group_store.cu).
#define F8N_QPARTS (128 / F8N_BOUT)
#define F8N_QROWS ((F8N_BM + F8N_THREADS / 32 - 1) / (F8N_THREADS / 32))
#ifdef F8N_KSW
// The tail split's deferred groups (#2421): the groups all of whose tiles run whole, [0, F8N_QDEFER). Their whole tiles only signal; split
// block j (blockIdx.x - F8N_KSW, F8N_QSPLIT of them) quantizes groups j, j + F8N_QSPLIT, ... while its first stages' copies are in flight:
// the whole tiles ran in the earlier waves, so the wait is short, and the passes spread over the last wave's blocks. (After the slice the
// passes lengthened the last wave; keeping them off the slices of groups' last tiles, which run the split groups' passes, gained nothing.)
#define F8N_QDEFER (F8N_KSW / F8N_QPARTS)
#define F8N_QSPLIT ((N / F8N_BOUT - F8N_KSW) * F8N_KS)
static __device__ __forceinline__ void f8n_deferred_passes(const F8nParams& p)
{
#pragma unroll 1
    for (f8n_u32 g = blockIdx.x - F8N_KSW; g < F8N_QDEFER; g += F8N_QSPLIT)
    {
        f8q_wait_pass<F8N_THREADS / 32, F8N_QROWS>(p.yout, Y_STRIDE, p.q, p.qarr, g, F8N_QPARTS, p.T);
    }
}
#endif
#endif

extern "C" __global__ void __launch_bounds__(F8N_THREADS, 1) gemm_fp8_native(F8nParams p)
{
    extern __shared__ __align__(128) f8n_u8 smem[];
    const f8n_u32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const f8n_u32 wm = warp / F8N_WN, wn = warp % F8N_WN;
    // Blocks in groups of 16 token tiles that walk all weight tiles: the group's activations stay in L2 while the weights stream.
    const f8n_u32 id = blockIdx.y * gridDim.x + blockIdx.x, groupBlocks = 16 * gridDim.y;
    const f8n_u32 first = id / groupBlocks * 16, groupRows = min(gridDim.x - first, 16u);
#if F8N_MOE
    // The routing tile (written by moe_route, an earlier launch): its expert, its first sorted position and its rows, read through L2 only
    // after the wait for the launch before (the weight copies cannot start earlier: the expert comes from the routing).
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    if (blockIdx.y >= __ldcg(p.scratch))
    {
        return;
    }

    const f8n_u32 expert = __ldcg(p.scratch + 1 + 3 * blockIdx.y), tileRows = __ldcg(p.scratch + 3 + 3 * blockIdx.y);
    const f8n_u32* const tileItems = p.scratch + 1 + 3 * MAXTILES + __ldcg(p.scratch + 2 + 3 * blockIdx.y);
    // The row of x that tile row r reads (rows past the tile: the last one's).
    auto xRow = [&](f8n_u32 r) {
        const f8n_u32 item = __ldcg(tileItems + min(r, tileRows - 1));
        return X_TOKEN ? item / S : item;
    };
    const f8n_u32 t0 = 0;
    f8n_u32 n0 = blockIdx.x * F8N_BOUT;
    (void)id;
    (void)first;
    (void)groupRows;
#elif defined(F8N_KSW)
    // Tail split (one token tile): blocks [0, F8N_KSW) take weight tile blockIdx.x whole; the others the K slices of the tiles after them,
    // F8N_KS blocks per tile (slice z = (blockIdx.x - F8N_KSW) % F8N_KS).
    const bool skWhole = blockIdx.x < F8N_KSW;
    const f8n_u32 skTile = skWhole ? blockIdx.x : F8N_KSW + (blockIdx.x - F8N_KSW) / F8N_KS;
    const f8n_u32 skZ = skWhole ? 0 : (blockIdx.x - F8N_KSW) % F8N_KS;
    const f8n_u32 t0 = 0;
    f8n_u32 n0 = skTile * F8N_BOUT;
    (void)id;
    (void)first;
    (void)groupRows;
#else
    const f8n_u32 t0 = (first + id % groupBlocks % groupRows) * F8N_BM;
    f8n_u32 n0 = id % groupBlocks / groupRows * F8N_BOUT;
#endif
    // The block's matrix, output, outputs and output row stride (MULTI: the member its weight tile lies in).
    const f8n_u8* wb = p.w;
#if DUAL
    const f8n_u8* w2b = p.w2;
#else
    const f8n_u8* w2b = nullptr;
#endif
#if F8N_MOE
    wb += (f8n_u64)expert * EXPERT_BYTES;
#if DUAL
    w2b += (f8n_u64)expert * EXPERT_BYTES;
#endif
#endif
    float* yb = p.y;
    f8n_u32 nb = N, ys = Y_STRIDE;
#if MULTI
    if (n0 >= MULTI_O1)
    {
#if MULTI > 2
        const bool third = n0 >= MULTI_O2;
        wb = third ? p.w_2 : p.w_1;
        yb = third ? p.y_2 : p.y_1;
        nb = third ? N - MULTI_O2 : MULTI_O2 - MULTI_O1;
        n0 -= third ? MULTI_O2 : MULTI_O1;
#else
        wb = p.w_1;
        yb = p.y_1;
        nb = N - MULTI_O1;
        n0 -= MULTI_O1;
#endif
    }
    else
    {
        nb = MULTI_O1;
    }
    ys = nb;
#endif
    // The block's K blocks: kbase .. kbase + nk - 1 (F8N_KS: slice blockIdx.z, whose partials start at y + z T N).
#ifdef F8N_KSW
    const f8n_u32 nk = skWhole ? K / 128 : K / 128 / F8N_KS;
    const f8n_u32 kbase = skZ * (K / 128 / F8N_KS);
    if (skWhole)
    {
        yb = p.yout;
    }
    else
    {
        ys = 2 * F8N_PN;
        yb += (f8n_u64)skZ * p.T * 2 * F8N_PN;
    }
#elif F8N_KS > 1
    const f8n_u32 nk = K / 128 / F8N_KS;
    const f8n_u32 kbase = blockIdx.z * nk;
#if DUAL
    // DUAL: slice z's partials of both matrices, rows of 2 N (w's sums in columns [0, N), w2's in [N, 2 N)).
    ys = 2 * F8N_PN;
    yb += (f8n_u64)blockIdx.z * p.T * 2 * F8N_PN;
#else
    yb += (f8n_u64)blockIdx.z * p.T * N;
#endif
#else
    const f8n_u32 nk = K / 128;
    const f8n_u32 kbase = 0;
#endif
#if F8N_MOE
    // The activation rows this thread copies (the codes: rows (tid + i F8N_THREADS) / 8; the scales: row tid).
    const f8n_u8* xr[F8N_BM * 8 / F8N_THREADS];
#pragma unroll
    for (int i = 0; i < F8N_BM * 8 / F8N_THREADS; i++)
    {
        xr[i] = p.x + (f8n_u64)xRow((tid + i * F8N_THREADS) >> 3) * F8N_RS;
    }
    const f8n_u8* const xsr = p.x + (f8n_u64)xRow(min(tid, (f8n_u32)F8N_BM - 1)) * F8N_RS + K;
#else
    const f8n_u8* sx = p.x + (f8n_u64)XCAP * F8N_RS;
#endif

    // Copies of K block kb into stage s: codes of both tiles (16 bytes per thread and item), then the scales: 128 of x and the
    // tile's 128 weight scales (DUAL: 64 of w, then 64 of w2), 16 bytes per copy.
    // Copies of the weight codes of K block kb into stage s (they do not depend on earlier launches).
    auto loadW = [&](f8n_u32 s, f8n_u32 kb) {
        f8n_u32 base = f8n_smem(smem + s * F8N_STAGE_BYTES);
        kb += kbase;
        const f8n_u32 k0 = kb * 128;
#pragma unroll
        for (f8n_u32 i = 0; i < F8N_BN * 8 / F8N_THREADS; i++)
        {
            f8n_u32 idx = tid + i * F8N_THREADS, r = idx >> 3, c = idx & 7;
            f8n_cp16(base + F8N_BM * 128 + f8n_swz(r, c), f8n_wrow(wb, w2b, nb, n0, r) + k0 + c * 16);
        }
    };
    // The rest of K block kb: the activation codes, then the scales.
    auto loadX = [&](f8n_u32 s, f8n_u32 kb) {
        f8n_u32 base = f8n_smem(smem + s * F8N_STAGE_BYTES);
        kb += kbase;
        const f8n_u32 k0 = kb * 128;
#if F8N_MOE
        // The tile's rows (rows past it are not copied, as the dense form's rows past the batch), then the scales of its rows and of the
        // weight rows (DUAL: F8N_BN / 2 of w, then of w2), one 4-byte copy each.
#pragma unroll
        for (f8n_u32 i = 0; i < F8N_BM * 8 / F8N_THREADS; i++)
        {
            f8n_u32 idx = tid + i * F8N_THREADS, r = idx >> 3, c = idx & 7;
            if (r < tileRows)
            {
                f8n_cp16(base + f8n_swz(r, c), xr[i] + k0 + c * 16);
            }
        }
        f8n_u32 scales = base + (F8N_BM + F8N_BN) * 128;
        if (tid < F8N_BM)
        {
            if (tid < tileRows)
            {
                f8n_cp4(scales + tid * 4, xsr + kb * 4);
            }
        }
        else if (tid < F8N_BM + F8N_BN)
        {
            f8n_u32 q = tid - F8N_BM;
#if DUAL
            const f8n_u8* w = q < F8N_BN / 2 ? wb : w2b;
            f8n_u32 n = n0 + q % (F8N_BN / 2);
#else
            const f8n_u8* w = wb;
            f8n_u32 n = n0 + q;
#endif
            f8n_cp4(scales + F8N_BM * 4 + q * 4, f8n_wcodes(w, n) + K + kb * 4);
        }
#else
#pragma unroll
        for (f8n_u32 i = 0; i < F8N_BM * 8 / F8N_THREADS; i++)
        {
            f8n_u32 idx = tid + i * F8N_THREADS, r = idx >> 3, c = idx & 7;
            // Rows past the batch are not copied (#1638): their stage rows keep whatever they hold, and since an MMA's output rows
            // depend only on their own A rows, only the outputs of those rows see it, which are never stored. At 1 row of a 32-row
            // tile, 31 copies of the same 128 bytes per K block cost Qwen3-8B's dual gate / up 137 -> 116 us on the RTX 4090.
            if (t0 + r < p.T)
            {
                f8n_cp16(base + f8n_swz(r, c), p.x + (f8n_u64)(t0 + r) * F8N_RS + k0 + c * 16);
            }
        }
        f8n_u32 scales = base + (F8N_BM + F8N_BN) * 128;
        if (tid < F8N_BM / 4)
        {
            f8n_cp16(scales + tid * 16, sx + ((f8n_u64)kb * XCAP + t0 + tid * 4) * 4);
        }
        else if (tid < (F8N_BM + F8N_BN) / 4)
        {
            f8n_u32 q = tid - F8N_BM / 4;
#if DUAL
            const f8n_u8* w = q < F8N_BN / 8 ? wb : p.w2;
            f8n_u32 n = n0 + (q % (F8N_BN / 8)) * 4;
#else
            const f8n_u8* w = wb;
            f8n_u32 n = n0 + q * 4;
#endif
            f8n_cp16(scales + F8N_BM * 4 + q * 16, f8n_wscales(w, n, kb));
        }
#endif
    };
    auto load = [&](f8n_u32 s, f8n_u32 kb) {
        loadW(s, kb);
        loadX(s, kb);
    };

    float acc[F8N_FM][F8N_FN][4];
#pragma unroll
    for (int i = 0; i < F8N_FM; i++)
    {
#pragma unroll
        for (int j = 0; j < F8N_FN; j++)
        {
#pragma unroll
            for (int e = 0; e < 4; e++)
            {
                acc[i][j][e] = 0.0f;
            }
        }
    }

    // The first stages' weight codes are copied before the wait for the launch that wrote x (griddepcontrol.wait; a no-op unless
    // this one is its programmatic dependent), so the weight stream starts while that launch still runs. They join the first
    // stage's commit group, which the first K block waits for anyway. With F8N_L2, the block also asks L2 for the next F8N_L2
    // K blocks of its weight rows.
#pragma unroll
    for (int s = 0; s < F8N_STAGES - 1; s++)
    {
        if (s < (int)nk)
        {
            loadW(s, s);
        }
    }
#if F8N_L2 > 0
    if (tid < F8N_BN && nk > F8N_STAGES - 1)
    {
        f8n_prefetch_l2(f8n_wrow(wb, w2b, nb, n0, tid) + (kbase + F8N_STAGES - 1) * 128, min((f8n_u32)F8N_L2, nk - (F8N_STAGES - 1)) * 128);
    }
#endif
#if __CUDA_ARCH__ >= 900 && !F8N_MOE
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
#pragma unroll
    for (int s = 0; s < F8N_STAGES - 1; s++)
    {
        if (s < (int)nk)
        {
            loadX(s, s);
        }
        f8n_commit();
    }
#if F8N_QSTORE && defined(F8N_KSW)
    // The deferred groups' passes of a split block, while its first stages' copies are in flight.
    if (!skWhole)
    {
        f8n_deferred_passes(p);
    }
#endif

#if F8N_SLICES > 1
    float total[F8N_FM][F8N_FN][4];
#pragma unroll
    for (int i = 0; i < F8N_FM; i++)
    {
#pragma unroll
        for (int j = 0; j < F8N_FN; j++)
        {
#pragma unroll
            for (int e = 0; e < 4; e++)
            {
                total[i][j][e] = 0.0f;
            }
        }
    }
#endif

    const f8n_u32 g = lane >> 2, c4 = lane & 3;
    for (f8n_u32 kb = 0; kb < nk; kb++)
    {
        f8n_wait<F8N_STAGES - 2>();
        __syncthreads();
        f8n_u32 next = kb + F8N_STAGES - 1;
        if (next < nk)
        {
            load(next % F8N_STAGES, next);
        }
        f8n_commit();

        const f8n_u8* stage = smem + (kb % F8N_STAGES) * F8N_STAGE_BYTES;
        const f8n_u32 sa = f8n_smem(stage), sb = sa + F8N_BM * 128;
        const float* xs = (const float*)(stage + (F8N_BM + F8N_BN) * 128);
        const float* ws = xs + F8N_BM;
        f8n_u32 b[4][F8N_FN][2];
#pragma unroll
        for (int kk = 0; kk < 4; kk++)
        {
#pragma unroll
            for (int j = 0; j < F8N_FN; j += 2)
            {
                f8n_u32 r = wn * F8N_TN + j * 8 + (lane & 7) + ((lane >> 4) << 3);
                f8n_ldsm4(sb + f8n_swz(r, kk * 2 + ((lane >> 3) & 1)), b[kk][j][0], b[kk][j][1], b[kk][j + 1][0], b[kk][j + 1][1]);
            }
        }
#if F8N_BLOCK_SCALED
        // UE8M0 scales: the exponent fields of the power-of-two f32 scales. A: lanes 4g, 4g + 2 give row g, 4g + 1, 4g + 3 row g + 8 of
        // a fragment; B: every lane of quad g column g (tile row wn * F8N_TN + j * 8 + g).
        f8n_u32 xe[F8N_FM], we[F8N_FN];
#pragma unroll
        for (int i = 0; i < F8N_FM; i++)
        {
            xe[i] = __float_as_uint(xs[wm * F8N_TM + i * 16 + g + (c4 & 1) * 8]) >> 23;
        }
#pragma unroll
        for (int j = 0; j < F8N_FN; j++)
        {
            f8n_u32 r = wn * F8N_TN + j * 8 + g;
#if DUAL
            f8n_u32 at = ((r >> 3) & 1) * (F8N_BN / 2) + (r >> 4) * 8 + (r & 7);
#else
            f8n_u32 at = r;
#endif
            we[j] = __float_as_uint(ws[at]) >> 23;
        }
#pragma unroll
        for (int i = 0; i < F8N_FM; i++)
        {
#pragma unroll
            for (int kk = 0; kk < 4; kk++)
            {
                f8n_u32 a[4];
                f8n_u32 r = wm * F8N_TM + i * 16 + (lane & 15);
                f8n_ldsm4(sa + f8n_swz(r, kk * 2 + (lane >> 4)), a[0], a[1], a[2], a[3]);
#pragma unroll
                for (int j = 0; j < F8N_FN; j++)
                {
                    f8n_mma_acc(acc[i][j], a, b[kk][j][0], b[kk][j][1], xe[i], we[j]);
                }
            }
        }
#else
        float wb[F8N_FN][2];
#pragma unroll
        for (int j = 0; j < F8N_FN; j++)
        {
            f8n_u32 r = wn * F8N_TN + j * 8 + c4 * 2;
#if DUAL
            // Tile row r: matrix (r / 8) % 2, output (r / 16) * 8 + r % 8 of the block's F8N_BN / 2.
            f8n_u32 at = ((r >> 3) & 1) * (F8N_BN / 2) + (r >> 4) * 8 + (r & 7);
#else
            f8n_u32 at = r;
#endif
            wb[j][0] = ws[at];
            wb[j][1] = ws[at + 1];
        }
#pragma unroll
        for (int i = 0; i < F8N_FM; i++)
        {
#if F8N_FSKIP
            // A fragment wholly past the routing tile's rows (warp-uniform): no MMAs, its outputs are never stored.
            if (wm * F8N_TM + i * 16 >= tileRows)
            {
                continue;
            }
#endif
            float part[F8N_FN][4];
#pragma unroll
            for (int j = 0; j < F8N_FN; j++)
            {
#pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    part[j][e] = 0.0f;
                }
            }
#pragma unroll
            for (int kk = 0; kk < 4; kk++)
            {
                f8n_u32 a[4];
                f8n_u32 r = wm * F8N_TM + i * 16 + (lane & 15);
                f8n_ldsm4(sa + f8n_swz(r, kk * 2 + (lane >> 4)), a[0], a[1], a[2], a[3]);
#pragma unroll
                for (int j = 0; j < F8N_FN; j++)
                {
                    f8n_mma(part[j], a, b[kk][j][0], b[kk][j][1]);
                }
            }
            float x0 = xs[wm * F8N_TM + i * 16 + g], x1 = xs[wm * F8N_TM + i * 16 + g + 8];
#pragma unroll
            for (int j = 0; j < F8N_FN; j++)
            {
                acc[i][j][0] = fmaf(part[j][0], x0 * wb[j][0], acc[i][j][0]);
                acc[i][j][1] = fmaf(part[j][1], x0 * wb[j][1], acc[i][j][1]);
                acc[i][j][2] = fmaf(part[j][2], x1 * wb[j][0], acc[i][j][2]);
                acc[i][j][3] = fmaf(part[j][3], x1 * wb[j][1], acc[i][j][3]);
            }
        }
#endif
#if F8N_SLICES > 1
        // The slice's last K block: its sums join the running total (no contraction: a plain round-to-nearest add, as splitk_reduce's).
        if ((kb + 1) % (nk / F8N_SLICES) == 0)
        {
#pragma unroll
            for (int i = 0; i < F8N_FM; i++)
            {
#pragma unroll
                for (int j = 0; j < F8N_FN; j++)
                {
#pragma unroll
                    for (int e = 0; e < 4; e++)
                    {
                        total[i][j][e] = __fadd_rn(total[i][j][e], acc[i][j][e]);
                        acc[i][j][e] = 0.0f;
                    }
                }
            }
        }
#endif
    }
    f8n_wait<0>();
#if F8N_SLICES > 1
#pragma unroll
    for (int i = 0; i < F8N_FM; i++)
    {
#pragma unroll
        for (int j = 0; j < F8N_FN; j++)
        {
#pragma unroll
            for (int e = 0; e < 4; e++)
            {
                acc[i][j][e] = total[i][j][e];
            }
        }
    }
#endif
#if F8N_BLOCK_SCALED && F8N_KS == 1
    // The weight rows' mantissa factors once all K blocks are summed (F8N_KS: in the fix-up, after the slices' sum).
#pragma unroll
    for (int j = 0; j < F8N_FN; j++)
    {
#if DUAL
        // Fragment j holds rows of w (j even) or w2 (j odd), output columns n0 + wn * F8N_TN / 2 + (j / 2) * 8 + 2 c4 (+1).
        const f8n_u8* wj = (j & 1) ? p.w2 : wb;
        const f8n_u32 n = n0 + (wn * F8N_TN) / 2 + (j >> 1) * 8 + c4 * 2;
#else
        const f8n_u8* wj = wb;
        const f8n_u32 n = n0 + wn * F8N_TN + j * 8 + c4 * 2;
#endif
        const float r0 = f8n_wres(wj, min(n, nb - 1)), r1 = f8n_wres(wj, min(n + 1, nb - 1));
#pragma unroll
        for (int i = 0; i < F8N_FM; i++)
        {
            acc[i][j][0] *= r0;
            acc[i][j][1] *= r1;
            acc[i][j][2] *= r0;
            acc[i][j][3] *= r1;
        }
    }
#endif

#if F8N_MOE
    // The tile's rows store into their items' rows of y (rows past the tile store nothing: predicated stores, f8n_st2).
    (void)yb;
    (void)ys;
    (void)nb;
    (void)t0;
#pragma unroll
    for (int i = 0; i < F8N_FM; i++)
    {
#pragma unroll
        for (int h = 0; h < 2; h++)
        {
            const f8n_u32 t = wm * F8N_TM + i * 16 + g + h * 8;
            const bool live = t < tileRows;
            const f8n_u32 item = __ldcg(tileItems + min(t, tileRows - 1));
            float* yr = p.y + (f8n_u64)item * Y_STRIDE;
#if DUAL
#pragma unroll
            for (int j = 0; j < F8N_FN; j += 2)
            {
                const f8n_u32 n = n0 + (wn * F8N_TN) / 2 + (j / 2) * 8 + c4 * 2;
                const float v0 = NM_EPI2(acc[i][j][h * 2], acc[i][j + 1][h * 2], expert, n);
                const float v1 = NM_EPI2(acc[i][j][h * 2 + 1], acc[i][j + 1][h * 2 + 1], expert, n + 1);
                f8n_st2(yr + n, v0, v1, live);
            }
#else
#pragma unroll
            for (int j = 0; j < F8N_FN; j++)
            {
                const f8n_u32 n = n0 + wn * F8N_TN + j * 8 + c4 * 2;
#ifdef NM_EPI1
                const float v0 = NM_EPI1(acc[i][j][h * 2], expert, n, item / S, item % S);
                const float v1 = NM_EPI1(acc[i][j][h * 2 + 1], expert, n + 1, item / S, item % S);
#else
                const float v0 = acc[i][j][h * 2], v1 = acc[i][j][h * 2 + 1];
#endif
                f8n_st2(yr + n, v0, v1, live);
            }
#endif
        }
    }
#else
#if Y16_MIN
    if (Y16_ALL || p.T >= Y16_MIN)
    {
        // The quad of lanes holding a row's two 8-column fragments j, j + 1 (a pair of columns each) trades pairs so that lane c4 holds
        // columns 4 c4 .. 4 c4 + 3 of the 16: each row's 32 bytes are one 8-byte store per lane (a full sector), not two 16-byte halves.
        unsigned short* yh = (unsigned short*)yb;
        const f8n_u32 s1 = (lane & ~3u) | ((c4 * 2) & 3u), s2 = s1 | 1u;
#pragma unroll
        for (int i = 0; i < F8N_FM; i++)
        {
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                // Rows past the batch store nothing: predicated stores, no per-lane branch around the accumulator reads (f8n_st2).
                const f8n_u32 t = t0 + wm * F8N_TM + i * 16 + g + h * 8;
                const bool live = t < p.T;
                unsigned short* yr = yh + (f8n_u64)(live ? t : p.T - 1) * ys;
#pragma unroll
                for (int j = 0; j < F8N_FN; j += 2)
                {
                    f8n_u32 a = f8n_f2bf(acc[i][j][h * 2]) | (f8n_f2bf(acc[i][j][h * 2 + 1]) << 16);
                    f8n_u32 b = f8n_f2bf(acc[i][j + 1][h * 2]) | (f8n_f2bf(acc[i][j + 1][h * 2 + 1]) << 16);
                    f8n_u32 a1 = __shfl_sync(0xffffffffu, a, s1), b1 = __shfl_sync(0xffffffffu, b, s1);
                    f8n_u32 a2 = __shfl_sync(0xffffffffu, a, s2), b2 = __shfl_sync(0xffffffffu, b, s2);
                    f8n_u32 lo = c4 < 2 ? a1 : b1, hi = c4 < 2 ? a2 : b2;
                    f8n_u32 n = n0 + wn * F8N_TN + j * 8 + c4 * 4;
                    f8n_stw2(yr + n, lo, hi, live && n + 3 < nb);
                    const f8n_u32 v[4] = { lo & 0xffffu, lo >> 16, hi & 0xffffu, hi >> 16 };
#pragma unroll
                    for (int e = 0; e < 4; e++)
                    {
                        f8n_sth(yr + n + e, v[e], live && n + 3 >= nb && n + e < nb);
                    }
                }
            }
        }

        return;
    }
#endif

#if RES16_IN
    // Block-uniform (1: every step, no test).
    const bool res16 = RES16_IN == 1 || p.T >= RES16_IN;
#endif
#if RES16_OUT
    const bool out16 = RES16_OUT == 1 || p.T >= RES16_OUT;
#endif
#pragma unroll
    for (int i = 0; i < F8N_FM; i++)
    {
#if F8N_RES
        // The fragment's residual pairs, loaded before any of its stores (y may be res: a load after a store waits to be issued).
        float2 rv[2][F8N_FN];
#pragma unroll
        for (int h = 0; h < 2; h++)
        {
            const f8n_u64 rrow = (f8n_u64)min(t0 + wm * F8N_TM + i * 16 + g + h * 8, p.T - 1) * ys;
            const float* rr = p.res + rrow;
#if RES16_IN
            const unsigned short* rr16 = (const unsigned short*)p.res + rrow;
#endif
#pragma unroll
            for (int j = 0; j < F8N_FN; j++)
            {
                const f8n_u32 n = n0 + wn * F8N_TN + j * 8 + c4 * 2;
#if RES16_IN
                if (res16)
                {
                    // Two bf16 words (4-byte aligned: n and Y_STRIDE are even).
                    const f8n_u32 w = n + 1 < nb ? *(const f8n_u32*)(rr16 + n) : (f8n_u32)rr16[min(n, nb - 1)];
                    rv[h][j] = make_float2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
                    continue;
                }
#endif
                rv[h][j] = n + 1 < nb ? *(const float2*)(rr + n) : make_float2(rr[min(n, nb - 1)], 0.0f);
            }
        }
#endif
#pragma unroll
        for (int h = 0; h < 2; h++)
        {
            // Rows past the batch store nothing: predicated stores, no per-lane branch around the accumulator reads (f8n_st2).
            const f8n_u32 t = t0 + wm * F8N_TM + i * 16 + g + h * 8;
            const bool live = t < p.T;
            float* yr = yb + (f8n_u64)(live ? t : p.T - 1) * ys;
#if DUAL
#pragma unroll
            for (int j = 0; j < F8N_FN; j += 2)
            {
                f8n_u32 n = n0 + (wn * F8N_TN) / 2 + (j / 2) * 8 + c4 * 2;
#if F8N_KS > 1
                // The slice's partial sums of both matrices; the fix-up applies F8N_EPI2 to the totals (N is a multiple of 128: no odd tail).
#ifdef F8N_KSW
                if (!skWhole)
#endif
                {
                    f8n_st2(yr + (n - F8N_PN0), acc[i][j][h * 2], acc[i][j][h * 2 + 1], live);
                    f8n_st2(yr + F8N_PN + (n - F8N_PN0), acc[i][j + 1][h * 2], acc[i][j + 1][h * 2 + 1], live);
                    continue;
                }
#endif
                float v0 = F8N_EPI2(acc[i][j][h * 2], acc[i][j + 1][h * 2]);
                float v1 = F8N_EPI2(acc[i][j][h * 2 + 1], acc[i][j + 1][h * 2 + 1]);
#else
#pragma unroll
            for (int j = 0; j < F8N_FN; j++)
            {
                f8n_u32 n = n0 + wn * F8N_TN + j * 8 + c4 * 2;
                float v0 = acc[i][j][h * 2], v1 = acc[i][j][h * 2 + 1];
#if F8N_RES
                v0 = __fadd_rn(rv[h][j].x, v0);
                v1 = __fadd_rn(rv[h][j].y, v1);
#endif
#endif
#if RES16_OUT
                if (out16)
                {
                    unsigned short* yr16 = (unsigned short*)yb + (f8n_u64)(live ? t : p.T - 1) * ys;
                    f8n_stw1(yr16 + n, f8n_f2bf(v0) | (f8n_f2bf(v1) << 16), live && n + 1 < nb);
                    f8n_sth(yr16 + n, f8n_f2bf(v0), live && n + 1 == nb);
                    continue;
                }
#endif
                f8n_st2(yr + n, v0, v1, live && n + 1 < nb);
                f8n_st1(yr + n, v0, live && n + 1 == nb);
            }
        }
    }
#if F8N_QSTORE
    // The E4M3 rows of the tile's 128-value group (#2421): a whole tile signals its stores (the deferred groups' passes run in the split
    // blocks, the others' in the fix-up of the group's last tile); a plain decode tile signals, or, the group's last tile, waits and quantizes.
#ifdef F8N_KSW
    if (skWhole)
    {
        f8q_signal(p.qarr, n0 / 128);
    }
#else
    if ((n0 / F8N_BOUT) % F8N_QPARTS != F8N_QPARTS - 1)
    {
        f8q_signal(p.qarr, n0 / 128);
    }
    else
    {
        f8q_wait_pass<F8N_THREADS / 32, F8N_QROWS>(yb, ys, p.q, p.qarr, n0 / 128, F8N_QPARTS - 1, p.T);
    }
#endif
#endif
#if F8N_KS > 1
    // The split's fix-up: the last block of the output tile to arrive sums its slices (the stores above made visible first).
    __shared__ f8n_u32 f8nLast;
#ifdef F8N_KSW
    if (skWhole)
    {
        return;
    }
#endif
    __threadfence();
    __syncthreads();
    if (tid == 0)
    {
#ifdef F8N_KSW
        const f8n_u32 tile = skTile;
#else
        const f8n_u32 tile = blockIdx.y * gridDim.x + blockIdx.x;
#endif
        const bool last = atomicAdd(p.arrivals + tile, 1u) + 1 == F8N_KS;
        if (last)
        {
            p.arrivals[tile] = 0;
        }
        f8nLast = last ? 1u : 0u;
    }
    __syncthreads();
    if (f8nLast == 0)
    {
        return;
    }

    __threadfence();
#if DUAL
    // Both matrices' slices summed in slice order, then F8N_EPI2 into yout (rows of Y_STRIDE).
    const f8n_u64 sliceElems = (f8n_u64)p.T * 2 * F8N_PN;
    for (f8n_u32 i = tid; i < F8N_BM * F8N_BOUT / 4; i += F8N_THREADS)
    {
        const f8n_u32 t = t0 + i / (F8N_BOUT / 4), n = n0 + (i % (F8N_BOUT / 4)) * 4;
        if (t < p.T && n < N)
        {
            const f8n_u64 o = (f8n_u64)t * 2 * F8N_PN + (n - F8N_PN0);
            float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f), b = a;
#pragma unroll
            for (int z = 0; z < F8N_KS; z++)
            {
                const float4 qa = __ldcg((const float4*)(p.y + z * sliceElems + o));
                const float4 qb = __ldcg((const float4*)(p.y + z * sliceElems + o + F8N_PN));
                a.x = __fadd_rn(a.x, qa.x);
                a.y = __fadd_rn(a.y, qa.y);
                a.z = __fadd_rn(a.z, qa.z);
                a.w = __fadd_rn(a.w, qa.w);
                b.x = __fadd_rn(b.x, qb.x);
                b.y = __fadd_rn(b.y, qb.y);
                b.z = __fadd_rn(b.z, qb.z);
                b.w = __fadd_rn(b.w, qb.w);
            }
#if F8N_BLOCK_SCALED
            a.x *= f8n_wres(p.w, n);
            a.y *= f8n_wres(p.w, n + 1);
            a.z *= f8n_wres(p.w, n + 2);
            a.w *= f8n_wres(p.w, n + 3);
            b.x *= f8n_wres(p.w2, n);
            b.y *= f8n_wres(p.w2, n + 1);
            b.z *= f8n_wres(p.w2, n + 2);
            b.w *= f8n_wres(p.w2, n + 3);
#endif
            *(float4*)(p.yout + (f8n_u64)t * Y_STRIDE + n) = make_float4(F8N_EPI2(a.x, b.x), F8N_EPI2(a.y, b.y), F8N_EPI2(a.z, b.z), F8N_EPI2(a.w, b.w));
        }
    }
#if F8N_QSTORE
    // The group's last tile waits for the others (whole tiles' and fix-ups' signals) and quantizes the group; the others signal.
    if (skTile % F8N_QPARTS != F8N_QPARTS - 1)
    {
        f8q_signal(p.qarr, n0 / 128);
    }
    else
    {
        f8q_wait_pass<F8N_THREADS / 32, F8N_QROWS>(p.yout, Y_STRIDE, p.q, p.qarr, n0 / 128, F8N_QPARTS - 1, p.T);
    }
#endif
#else
    const f8n_u64 sliceElems = (f8n_u64)p.T * N;
    for (f8n_u32 i = tid; i < F8N_BM * F8N_BN / 4; i += F8N_THREADS)
    {
        const f8n_u32 t = t0 + i / (F8N_BN / 4), n = n0 + (i % (F8N_BN / 4)) * 4;
        if (t < p.T && n < N)
        {
            const f8n_u64 o = (f8n_u64)t * N + n;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int z = 0; z < F8N_KS; z++)
            {
                const float4 q = __ldcg((const float4*)(p.y + z * sliceElems + o));
                v.x = __fadd_rn(v.x, q.x);
                v.y = __fadd_rn(v.y, q.y);
                v.z = __fadd_rn(v.z, q.z);
                v.w = __fadd_rn(v.w, q.w);
            }
#if F8N_BLOCK_SCALED
            v.x *= f8n_wres(p.w, n);
            v.y *= f8n_wres(p.w, n + 1);
            v.z *= f8n_wres(p.w, n + 2);
            v.w *= f8n_wres(p.w, n + 3);
#endif
            *(float4*)(p.yout + o) = v;
        }
    }
#endif
#endif
#endif
}
