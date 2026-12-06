// FP8 GEMM written in CUDA C++ for the CUDA provider with tensor copies (DeviceFeatures.NativeGemmFp8 and TensorCopies, compute
// capability 9.0 and later): y[t, n] = sum_k x[t, k] * W[n, k] with E4M3 activations and weights in 128-value scale groups along K,
// on the operands of gemm_fp8_native.cu (x: quantize_fp8 rows followed by the dense scale copy; W, W2: the 128-row groups of
// WeightRepack.Fp8B128Grouped). Persistent and warp-specialized:
//  * gridDim.x blocks (at most one per SM) walk the 128 x 128 output tiles blockIdx.x, + gridDim.x, ... in the grouped order of
//    gemm_fp8_native.cu (groups of 16 token tiles walk all weight tiles), so the copies of a tile's first K blocks overlap the
//    previous tile's last blocks and its stores.
//  * A producer warp (warp 8, one lane) issues the copies: per 128-value K block one tensor copy of the 128 activation rows and one
//    (DUAL: two of 64 rows) of the weight rows, 128-byte swizzled by the copy engine into a three-stage ring of 32 KB, and bulk
//    copies of the block's 128 activation and 128 weight scales into a two-slot ring. Full barriers (transaction counts) tell the
//    consumers a stage has landed; empty barriers (one arrival per consumer warp) tell the producer a stage is free. No block-wide
//    barrier in the main loop: the consumer warps drift freely within the ring's slack.
//  * Eight consumer warps (2 x 4) compute the tile as gemm_fp8_native.cu does: per K block the B fragments once, then per 16-row
//    fragment the block's MMAs in a fresh accumulator, added with one fused multiply-add scaled by sx * sw. The results equal
//    gemm_fp8_native.cu's bit for bit.
//
// The tensor maps (CUtensorMap, 128 bytes each) follow the pointers and the row count in the parameter struct; the provider encodes
// them from the header line "sharplight-tensormaps" that the lowering adds (unsigned 8-bit elements, 128-byte swizzle):
//  * mx over x: [XCAP rows][K bytes] with row stride K + K / 32, box 128 x 128;
//  * mw (and mw2) over W: [N / 128 groups][128 rows][K bytes] with strides K and 128 (K + K / 32), box 128 bytes x 128 rows (DUAL: 64).
// DUAL: the B tile holds 64 rows of w, then the same 64 rows of w2; fragment j of a warp column reads w (j even) or w2 (j odd), so
// each thread holds both results of an output and stores F8N_EPI2(a, b).
//
// F8N_BLOCK_SCALED (DeviceFeatures.BlockScaledFp8, compute capability 12.x, compiled for the family-specific architecture
// compute_XYf, SL_FAMILY_ARCH): every scale must be a power of two (the activation rows of quantize_fp8 / the E4M3-writing norms with
// E4M3_UE8M0, the weights of WeightRepack.Fp8B128GroupedUe8m0). The consumer warps pass the scales' exponent fields as UE8M0 scale
// vectors to the block-scaled MMA (mma.sync ... kind::mxf8f6f4.block_scale.scale_vec::1X: one scale per 32 values of K for each row of
// A and each column of B; ours repeat per 128), which applies them in the tensor core, so the products of the whole K range accumulate
// in one f32 accumulator per output: no fresh accumulator and no multiply-add promotion per K block. The scale's exponent field is
// all the MMA takes, so a weight row kept with its exact non-power-of-two scale s (rows whose blocks share one scale: per-channel /
// per-tensor checkpoints, Fp8PowerOfTwoScales.Requantize, #1339) gets the rest, s's mantissa in [1, 2), as a factor per output column
// once all K blocks are summed (f8n_residuals: before F8N_EPI2, QOUT's maxima, the stores; after the stream-K fix-up). Requantized
// rows' factor is 1.
//
// QOUT (DUAL only): instead of f32 outputs, y points to E4M3 activation rows of the outputs as quantize_fp8 writes them
// ([QCAP rows of N codes + N / 32 bytes of f32 scales][N / 128][QCAP] dense scales), the next FP8 GEMM's x: the codes and scales
// quantize_fp8 would compute from the f32 outputs, bit for bit (amax / 448, or with F8N_BLOCK_SCALED its power-of-two rounding as
// E4M3_UE8M0 gives it). A 128-value scale group spans two 64-output tiles, so a block walks pairs of tiles (n0, n0 + 64) of one token
// tile back to back: the first tile's outputs stay in registers, each row's absolute maximum is combined in shared memory (two
// barriers of the computing warps per pair), and the second tile stores both. The lowering uses it with F8N_BLOCK_SCALED or F8N_WG:
// with the promotion's accumulators the 32 held outputs exceed the 168 registers of a 288-thread block and spill.
//
// F8N_WG (DeviceFeatures.RegisterReallocation, setmaxnreg, compiled for compute_XYf with SL_FAMILY_ARCH): the copy warp is a whole
// warpgroup (warps 8-11, 384 threads; one lane issues the copies, the others exit) that gives up its registers (setmaxnreg.dec to
// F8N_COPY_REGS) to the computing warps (setmaxnreg.inc to F8N_MMA_REGS): 232 registers instead of 168, since a block's registers are
// split by the warps per scheduler (9 warps take 3 slots on one, like 12). The budget must balance what the block was given at launch
// (384 x 168 = 128 x 40 + 256 x 232), or the increase waits for registers that are never released. Same results bit for bit.
//
// F8N_WIDE (#1341; F8N_BLOCK_SCALED and F8N_WG, not QOUT, F8N_SK or F8N_PARTIAL): 256 x 128 tiles. The copy warp fills two stages of
// 256 activation rows (two tensor copies of the 128-row box) and 128 weight rows of 128 codes (96 KB of the 99 KB), and the computing
// warps (4 x 2, 64 x 64 outputs each: 128 accumulators per thread in the 232 registers) read the K block's scales from global memory
// one block ahead instead of a shared-memory ring (no room for it). Per output tile it copies 3/4 of the bytes of the 128 x 128 tile
// from L2 and its warps load 2/3 of the fragments, which decides the speed at a power cap (docs/benchmarks/1341.md). Each output sums
// the same MMAs in the same order (K block by K block, K step by K step): the same results bit for bit.
//
// F8N_WUNI: the weight scales are uniform over each 128-row group per K block (128 x 128 block checkpoints): the promotion multiplies
// by one product of the row's activation scale and the group's weight scale (the same product as the per-row form, bit for bit).
//
// MULTI (2 or 3, not with DUAL or QOUT): the multi-output form over the concatenated rows of two or three matrices of one K (q / k / v),
// as gemm_fp8_native.cu's: rows [0, MULTI_O1) are w's into y, [MULTI_O1, MULTI_O2) w_1's into y_1, the rest w_2's into y_2 (dense rows
// of each member's width; N all rows, MULTI_O1 and MULTI_O2 multiples of 128), each with its own tensor map (mw_1, mw_2): a tile lies
// in one member, so each output is the product the member's own launch computes.
//
// F8N_PARTIAL: a warp whose rows of a token tile hold at most 32 rows of the batch runs a form of the consumer loop that multiplies
// only its fragments with rows (one or two of four; none: it only waits for the stages and releases them), for batches a few rows
// past a token tile, whose last tile otherwise costs a full tile's MMAs. Every output's products are the same, so results do not
// change. A separate kernel: the extra loop forms make the full form spill registers, so batches whose last tile is full or nearly
// full keep the kernel without them.
//
// F8N_SK (not with QOUT): stream-K for launches whose tiles do not fill whole waves of the gridDim.x blocks. The tiles past the
// last full wave but one (all of them below two waves) are not walked tile by tile: their K blocks, tile after tile, are cut into
// gridDim.x equal ranges, one per block, after the block's tiles of the full waves (one slot of 128 x 128 floats per block in part,
// in the consumer threads' register order, and a flag per block in flags; every launch leaves the flags zero):
//  * At least gridDim.x shared tiles (chain): a range spans a tile's K blocks or more, so a tile is cut at most once. A block first
//    multiplies the first K blocks of the tile its range ends in, leaves the accumulators in its slot and raises its flag
//    (release); then its whole tiles; last, the K blocks of the tile its range starts in, from the previous block's accumulators
//    (its flag, acquire). Each output sums its K blocks in the order of the walk without stream-K: the same results bit for bit.
//  * Fewer: a block whose range starts inside a tile leaves the f32 partial sums of the K blocks it covers and raises its flag;
//    the block holding the tile's first K block waits for the flags of the following blocks that share the tile, adds their sums
//    in block order to its own, clears the flags and stores. The same results run to run, a different rounding than without it.
// A block waits only for work its partners do before their wait (the chain's heads come first, the partial sums of a range that
// starts inside a tile too), and all blocks are resident at once (at most one per SM), so the waits end.
//
// Y16_MIN (#1300; not with DUAL or QOUT): at steps of Y16_MIN rows or more, y is stored as bf16 (rounded to nearest even) in the first
// half of its bytes, element e as 16-bit word e (dense rows: Y_STRIDE == N, MULTI: each member's width), for the fused row norm or the
// causal conv that loads it so, as gemm_fp8_native.cu's Y16_MIN. 0: never, 1: at every step (no runtime test; the lowering sets it
// when no step the launch serves has fewer rows). MULTI: Y16_MIN is member 0's (y), Y16_MIN_1 member 1's (y_1), Y16_MIN_2 member 2's
// (y_2), so only the members whose reader loads bf16 store it. The tile epilogue is the stream-K fix-up's too: both store so.
//
// F8N_RES (#1149; single-matrix f32 form: not with DUAL, MULTI, QOUT or Y16_MIN): the store (the tile epilogue and the stream-K fix-up's)
// adds res[t, n] (rows of Y_STRIDE, the residual stream a following row norm reads): y = res + product, one round-to-nearest f32 add (no
// contraction), the Add the row norm's group computed before; y may be res (in place). RES16_IN / RES16_OUT (#1483: a bf16 residual
// stream): at steps of that many rows or more (1: every step; 0: never) res is read / y is written as bf16 words (element (t, n) as 16-bit
// word t Y_STRIDE + n, rounded to nearest even after the add), as gemm_f16_native.cu's RES16_IN / RES16_OUT.
//
// F8N_SLICES (#1640; not with DUAL, QOUT, F8N_SK or F8N_WIDE; (K / 128) % F8N_SLICES == 0): gemm_fp8_native.cu's F8N_SLICES on the 128-row
// tiles (batch-invariant products with a fixed K split, #1508): the K blocks of each of F8N_SLICES equal slices are summed into fresh
// accumulators (promoting: the per-block multiply-adds; F8N_BLOCK_SCALED: the running MMA accumulation), which join a running total in
// slice order with one round-to-nearest add each, ((0 + s0) + s1) + ...; the total is the tile's result (F8N_BLOCK_SCALED: then the rows'
// mantissa factors). So a split product's outputs here equal gemm_fp8_native.cu's sliced tiles and its split launch bit for bit. The total
// holds another 64 floats per thread: the lowering runs it with F8N_WG only (232 registers).
//
// Specialization macros: K, N, Y_STRIDE, XCAP, DUAL, F8N_EPI2 (DUAL), F8N_BLOCK_SCALED, F8N_WG, F8N_WIDE, F8N_WUNI, MULTI, MULTI_O1, MULTI_O2, QOUT, QCAP, F8N_PARTIAL, F8N_SK, F8N_KADD and
// Y16_MIN (Y16_MIN_1, Y16_MIN_2), F8N_RES, F8N_SLICES. Requires K % 512 == 0, N % 128 == 0, XCAP % 128 == 0 and an
// even Y_STRIDE. Grid: x = persistent blocks (at most the number of tiles), 288 threads (F8N_WG: 384), F8N_SHARED bytes of dynamic shared memory.
//
// SL_NVRTC_SASS: NVRTC also compiles this kernel to machine code for the GPU (compute capability 12.x), which the device loads instead
// of the driver's compilation of the PTX: on the RTX PRO 4500 the shipped NVRTC's code takes 3-5 % less time per prompt step than the
// CUDA 13.2 driver's (NvrtcTranslator.CompilesSass, benchmarks.md section 92).
#define SL_NVRTC_SASS 1
#ifndef DUAL
#define DUAL 0
#endif
#ifndef F8N_BLOCK_SCALED
#define F8N_BLOCK_SCALED 0
#endif
#ifndef F8N_WUNI
#define F8N_WUNI 0
#endif
#ifndef MULTI
#define MULTI 0
#endif
#ifndef F8N_PARTIAL
#define F8N_PARTIAL 0
#endif
#if MULTI && (DUAL || QOUT)
#error "gemm_fp8_tma: MULTI with DUAL or QOUT"
#endif
#ifndef F8N_SK
#define F8N_SK 0
#endif
#if F8N_SK && QOUT
#error "gemm_fp8_tma: F8N_SK with QOUT"
#endif
#ifndef Y16_MIN
#define Y16_MIN 0
#endif
#ifndef Y16_MIN_1
#define Y16_MIN_1 0
#endif
#ifndef Y16_MIN_2
#define Y16_MIN_2 0
#endif
#define F8N_Y16 (Y16_MIN || Y16_MIN_1 || Y16_MIN_2)
#if F8N_Y16 && (DUAL || QOUT)
#error "gemm_fp8_tma: Y16_MIN with DUAL or QOUT"
#endif
#ifndef F8N_RES
#define F8N_RES 0
#endif
#if F8N_RES && (DUAL || MULTI || QOUT || F8N_Y16)
#error "gemm_fp8_tma: F8N_RES with DUAL, MULTI, QOUT or Y16_MIN"
#endif
#ifndef RES16_IN
#define RES16_IN 0
#endif
#ifndef RES16_OUT
#define RES16_OUT 0
#endif
#if (RES16_IN || RES16_OUT) && !F8N_RES
#error "gemm_fp8_tma: RES16_IN / RES16_OUT without F8N_RES"
#endif
#if (Y16_MIN_1 && MULTI < 2) || (Y16_MIN_2 && MULTI < 3)
#error "gemm_fp8_tma: Y16_MIN_1 / Y16_MIN_2 without that member"
#endif
// True when a step of p.T rows stores bf16 for threshold m (0: never, 1: always, folded by the compiler).
#define F8N_Y16_AT(m) ((m) == 1 || ((m) > 1 && p.T >= (m)))
#ifndef F8N_WIDE
#define F8N_WIDE 0
#endif
#if F8N_WIDE && (!F8N_BLOCK_SCALED || !F8N_WG || QOUT || F8N_SK || F8N_PARTIAL)
#error "gemm_fp8_tma: F8N_WIDE needs F8N_BLOCK_SCALED and F8N_WG, not QOUT, F8N_SK or F8N_PARTIAL"
#endif
#ifndef F8N_SLICES
#define F8N_SLICES 1
#endif
#if F8N_SLICES > 1 && (DUAL || QOUT || F8N_SK || F8N_WIDE)
#error "gemm_fp8_tma: F8N_SLICES with DUAL, QOUT, F8N_SK or F8N_WIDE"
#endif
#if (K / 128) % F8N_SLICES != 0
#error "gemm_fp8_tma: F8N_SLICES must divide the K blocks"
#endif
#if F8N_WIDE
// 256 x 128 tiles: two stages of 48 KB (no room for a scale ring: the computing warps read the scales from global memory), 4 x 2
// computing warps of 64 x 64 outputs.
#define F8N_BM 256
#define F8N_STAGES 2
#define F8N_WM 4
#define F8N_WN 2
#else
#define F8N_BM 128
#define F8N_STAGES 3
#define F8N_WM 2
#define F8N_WN 4
#endif
#define F8N_BN 128
#define F8N_CONSUMERS (F8N_WM * F8N_WN * 32)
#ifndef F8N_WG
#define F8N_WG 0
#endif
#if F8N_WG
// A copy warpgroup (warps 8-11) gives its registers to the computing warps (setmaxnreg).
#define F8N_THREADS (F8N_CONSUMERS + 128)
#define F8N_COPY_REGS 40
#define F8N_MMA_REGS 232
#else
#define F8N_THREADS (F8N_CONSUMERS + 32)
#endif
#define F8N_TM (F8N_BM / F8N_WM)
#define F8N_TN (F8N_BN / F8N_WN)
#define F8N_FM (F8N_TM / 16)
#define F8N_FN (F8N_TN / 8)
#define F8N_STAGE_BYTES ((F8N_BM + F8N_BN) * 128)
#if F8N_WIDE
#define F8N_SCALE_BYTES 0
#else
#define F8N_SCALE_BYTES ((F8N_BM + F8N_BN) * 4)
#endif
// The code stages, two scale slots (F8N_WIDE: none) and the barriers: full[F8N_STAGES], empty[F8N_STAGES], scales[2].
#define F8N_BAR_BYTES (8 * (2 * F8N_STAGES + 2))
#ifndef QOUT
#define QOUT 0
#endif
#if QOUT
// The rows' absolute maxima of a tile pair (128 floats) after the barriers.
#define F8N_SHARED (F8N_STAGES * F8N_STAGE_BYTES + 2 * F8N_SCALE_BYTES + F8N_BAR_BYTES + 512)
// A tile pair covers 128 outputs: the walk's unit.
#define F8N_WALK 128
#define F8N_QRS ((unsigned long long)N + N / 32)
#else
#define F8N_SHARED (F8N_STAGES * F8N_STAGE_BYTES + 2 * F8N_SCALE_BYTES + F8N_BAR_BYTES)
#define F8N_WALK F8N_BOUT
#endif
#define F8N_RS ((unsigned long long)K + K / 32)
#define F8N_GROUP_BYTES (128ull * F8N_RS)
#define F8N_TILE_ORDER 16
#if DUAL
#define F8N_BOUT (F8N_BN / 2)
#else
#define F8N_BOUT F8N_BN
#endif

typedef unsigned char f8n_u8;
typedef unsigned int f8n_u32;
typedef unsigned long long f8n_u64;

struct __align__(64) F8nTensorMap
{
    f8n_u64 opaque[16];
};

struct F8nParams
{
    const f8n_u8* x;
    const f8n_u8* w;
#if DUAL
    const f8n_u8* w2;
#endif
    float* y;
#if F8N_RES
    const float* res;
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
#if F8N_SK
    float* part;
    f8n_u32* flags;
#endif
    f8n_u32 T;
    F8nTensorMap mx;
    F8nTensorMap mw;
#if DUAL
    F8nTensorMap mw2;
#endif
#if MULTI
    F8nTensorMap mw_1;
#if MULTI > 2
    F8nTensorMap mw_2;
#endif
#endif
};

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

// One 32-bit word.
static __device__ __forceinline__ void f8n_stw1(void* a, f8n_u32 w, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q st.global.b32 [%0], %1;\n}\n" :: "l"(a), "r"(w), "r"((f8n_u32)live) : "memory");
}

#if F8N_Y16 || RES16_OUT
// f32 -> bf16, rounded to nearest even (PTX: NVRTC compiles this file without the fp16 headers).
static __device__ __forceinline__ f8n_u32 f8n_f2bf(float x)
{
    unsigned short r;
    asm("{ .reg .b16 t; cvt.rn.bf16.f32 t, %1; mov.b16 %0, t; }" : "=h"(r) : "f"(x));
    return r;
}
#endif

// The member of a MULTI launch whose rows hold output column n0 of the concatenation: its index, first column and width.
static __device__ __forceinline__ f8n_u32 f8n_member(f8n_u32 n0, f8n_u32& first, f8n_u32& width)
{
#if MULTI
    if (n0 >= MULTI_O1)
    {
#if MULTI > 2
        if (n0 >= MULTI_O2)
        {
            first = MULTI_O2;
            width = N - MULTI_O2;
            return 2;
        }

        first = MULTI_O1;
        width = MULTI_O2 - MULTI_O1;
        return 1;
#else
        first = MULTI_O1;
        width = N - MULTI_O1;
        return 1;
#endif
    }

    first = 0;
    width = MULTI_O1;
    return 0;
#else
    first = 0;
    width = N;
    return 0;
#endif
}

// A compiler constant as a type (the fragment count of the consumer loop's forms).
template <int V>
struct f8n_int
{
    static constexpr int value = V;
};

static __device__ __forceinline__ f8n_u32 f8n_smem(const void* p)
{
    return (f8n_u32)__cvta_generic_to_shared(p);
}

static __device__ __forceinline__ void f8n_ldsm4(f8n_u32 addr, f8n_u32& r0, f8n_u32& r1, f8n_u32& r2, f8n_u32& r3)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

#if F8N_BLOCK_SCALED
// c += (A * 2^(sa - 127)) (B * 2^(sb - 127)): the block-scaled E4M3 MMA of sm_120 (kind::mxf8f6f4, one UE8M0 scale per 32 values
// of K for each row of A and each column of B; scale_vec::1X, byte 0 of the scale registers, thread pairs 0 / 1 of each quad).
static __device__ __forceinline__ void f8n_mma(float* c, const f8n_u32* a, f8n_u32 b0, f8n_u32 b1, f8n_u32 sa, f8n_u32 sb)
{
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                   "r"(sa), "h"((unsigned short)0), "h"((unsigned short)0), "r"(sb), "h"((unsigned short)0), "h"((unsigned short)0));
}

#ifndef F8N_KADD
#define F8N_KADD 0
#endif
// F8N_KADD (#1361, measurement switch SHARPLIGHT_FP8_MMA_ADD=1): every block-scaled MMA multiplies into zeroed registers and its
// 32-value sums are added to the accumulators by f32 adds (round to nearest) instead of keeping the whole K in the tensor-core
// accumulator (benchmarks/1361.md). Off by default.
static __device__ __forceinline__ void f8n_mma_acc(float* c, const f8n_u32* a, f8n_u32 b0, f8n_u32 b1, f8n_u32 sa, f8n_u32 sb)
{
#if F8N_KADD
    float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    f8n_mma(part, a, b0, b1, sa, sb);
#pragma unroll
    for (int e = 0; e < 4; e++)
    {
        c[e] += part[e];
    }
#else
    f8n_mma(c, a, b0, b1, sa, sb);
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

static __device__ __forceinline__ void f8n_mbar_init(f8n_u32 bar, f8n_u32 count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count));
}

static __device__ __forceinline__ void f8n_mbar_expect(f8n_u32 bar, f8n_u32 bytes)
{
    asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(bytes) : "memory");
}

static __device__ __forceinline__ void f8n_mbar_arrive(f8n_u32 bar)
{
    asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}

static __device__ __forceinline__ void f8n_mbar_wait(f8n_u32 bar, f8n_u32 parity)
{
    asm volatile("{\n .reg .pred p;\n F8N_WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra F8N_WAIT_%=;\n}\n"
                 :: "r"(bar), "r"(parity) : "memory");
}

// Destination space of the bulk and tensor copies: the block's own shared memory (PTX 8.6, CUDA 12.8). The cluster form that older
// compilers take makes ptxas check at run time that the address is the block's, with a fallback call that needs local memory.
#if __CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8)
#define F8N_DST "shared::cta"
#else
#define F8N_DST "shared::cluster"
#endif

static __device__ __forceinline__ void f8n_tma2(f8n_u32 dst, const F8nTensorMap* map, int c0, int c1, f8n_u32 bar)
{
    asm volatile("cp.async.bulk.tensor.2d." F8N_DST ".global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                 :: "r"(dst), "l"((f8n_u64)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}

static __device__ __forceinline__ void f8n_tma3(f8n_u32 dst, const F8nTensorMap* map, int c0, int c1, int c2, f8n_u32 bar)
{
    asm volatile("cp.async.bulk.tensor.3d." F8N_DST ".global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"
                 :: "r"(dst), "l"((f8n_u64)map), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}

static __device__ __forceinline__ void f8n_bulk(f8n_u32 dst, const void* src, f8n_u32 bytes, f8n_u32 bar)
{
    asm volatile("{\n .reg .u64 g;\n cvta.to.global.u64 g, %1;\n cp.async.bulk." F8N_DST ".global.mbarrier::complete_tx::bytes [%0], [g], %2, [%3];\n}\n"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}

// Byte offset of 16-byte chunk c of row r in a stage tile of 128-byte rows, as the 128-byte swizzle of the tensor copies places it
// (chunk c ^ (r % 8); the tiles are 1024-byte aligned).
static __device__ __forceinline__ f8n_u32 f8n_swz(f8n_u32 r, f8n_u32 c)
{
    return r * 128u + ((c ^ (r & 7u)) << 4);
}

// A 32-bit word of a weight stream (codes or scales; no launch of a step writes them): non-coherent and L1::no_allocate, the convention
// for weight streams in dependent launches (BatchedDecodeRowsTests.DependentKernelsReadEarlierOutputsCoherently, #1381). Activations
// (and their scales) are read with plain coherent loads: an earlier launch of the step may still write them when this grid starts.
static __device__ __forceinline__ f8n_u32 f8n_ldw(const void* p)
{
    f8n_u32 v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

// Scales of weight row n at K block 0 (the 128 rows of a group are adjacent per block, blocks 512 bytes apart).
static __device__ __forceinline__ const f8n_u8* f8n_wscales(const f8n_u8* w, f8n_u32 n)
{
    return w + (n >> 7) * F8N_GROUP_BYTES + 128ull * K + (n & 127) * 4u;
}

#if F8N_BLOCK_SCALED
// Epilogue factor of weight row n (#1339): its K-block-0 scale with a zero exponent field. The MMA applied the scale's exponent field
// (2^floor(log2(s))); rows whose blocks share one scale s (per-channel / per-tensor checkpoints, kept exactly at load) need s's
// mantissa on top, in [1, 2). Requantized rows have power-of-two scales: 1, which multiplies exactly.
static __device__ __forceinline__ float f8n_wres(const f8n_u8* w, f8n_u32 n)
{
    return __uint_as_float((f8n_ldw(f8n_wscales(w, n)) & 0x7FFFFFu) | 0x3F800000u);
}

// Multiplies a tile's accumulators (outputs n0 + ... of the launch's columns) by their weight rows' factors (f8n_wres) once all of
// their K blocks are summed: before DUAL's F8N_EPI2, QOUT's maxima and every store (the stream-K fix-up's sums too).
static __device__ __forceinline__ void f8n_residuals(const F8nParams& p, float (&acc)[F8N_FM][F8N_FN][4], f8n_u32 n0, f8n_u32 wn, f8n_u32 c4)
{
    const f8n_u8* w = p.w;
    f8n_u32 base = n0;
#if MULTI
    {
        f8n_u32 first, width;
        const f8n_u32 mi = f8n_member(n0, first, width);
        w = mi == 0 ? p.w : p.w_1;
#if MULTI > 2
        w = mi == 2 ? p.w_2 : w;
#endif
        base = n0 - first;
    }
#endif
#pragma unroll
    for (int j = 0; j < F8N_FN; j++)
    {
#if DUAL
        // Fragment j holds rows of w (j even) or w2 (j odd), output columns n0 + wn * 16 + (j / 2) * 8 + 2 c4 (+1).
        const f8n_u8* wj = (j & 1) ? p.w2 : w;
        const f8n_u32 n = base + wn * (F8N_TN / 2) + (j >> 1) * 8 + c4 * 2;
#else
        const f8n_u8* wj = w;
        const f8n_u32 n = base + wn * F8N_TN + j * 8 + c4 * 2;
#endif
        const float r0 = f8n_wres(wj, n), r1 = f8n_wres(wj, n + 1);
#pragma unroll
        for (int i = 0; i < F8N_FM; i++)
        {
            acc[i][j][0] *= r0;
            acc[i][j][1] *= r1;
            acc[i][j][2] *= r0;
            acc[i][j][3] *= r1;
        }
    }
}
#endif

// Token-tile and weight-tile origin of tile id (groups of F8N_TILE_ORDER token tiles walk all weight tiles).
static __device__ __forceinline__ void f8n_tile(f8n_u32 id, f8n_u32 tilesX, f8n_u32& t0, f8n_u32& n0)
{
    const f8n_u32 tilesY = N / F8N_WALK, groupBlocks = F8N_TILE_ORDER * tilesY;
    const f8n_u32 first = id / groupBlocks * F8N_TILE_ORDER, groupRows = min(tilesX - first, (f8n_u32)F8N_TILE_ORDER);
    t0 = (first + id % groupBlocks % groupRows) * F8N_BM;
    n0 = id % groupBlocks / groupRows * F8N_WALK;
}

// Origin of this block's local tile v: tile blockIdx.x + v gridDim.x of the walk, or (QOUT) half v % 2 of tile pair v / 2.
static __device__ __forceinline__ void f8n_local(f8n_u32 v, f8n_u32 tilesX, f8n_u32& t0, f8n_u32& n0)
{
#if QOUT
    f8n_tile(blockIdx.x + (v >> 1) * gridDim.x, tilesX, t0, n0);
    n0 += (v & 1) * F8N_BOUT;
#else
    f8n_tile(blockIdx.x + v * gridDim.x, tilesX, t0, n0);
#endif
}

#if F8N_SK
// The stream-K walk of a block (F8N_SK): dpTiles tiles in full waves (walk tile blockIdx.x + v gridDim.x for v < dpTiles / gridDim.x),
// then the K blocks [begin, end) of the remaining tiles (global K-block indices tile * nk + kb of the walk's tiles, f8n_walk_tile).
// With at least gridDim.x shared tiles (chain: every range spans a tile's K blocks or more) a tile is cut at most once, and the
// range is walked head first: the first K blocks of the tile it ends in [head, end), then its whole tiles, then the last K blocks
// of the tile it starts in [begin, tail) as its last work, continuing the accumulators of the previous block's head.
struct F8nWalk
{
    f8n_u32 dpIters;
    f8n_u32 begin;
    f8n_u32 end;
    f8n_u32 skTiles;
    f8n_u32 dpTiles;
    bool chain;
    f8n_u32 head;
    f8n_u32 tail;
};

// Start of block b's stream-K range (global K-block index).
static __device__ __forceinline__ f8n_u32 f8n_sk_begin(f8n_u32 b, f8n_u32 dpTiles, f8n_u32 skTiles, f8n_u32 nk)
{
    return dpTiles * nk + (f8n_u32)((f8n_u64)skTiles * nk * b / gridDim.x);
}

static __device__ __forceinline__ F8nWalk f8n_walk(f8n_u32 tiles, f8n_u32 nk)
{
    F8nWalk w;
    // Full waves but the last (all below two waves) are walked tile by tile.
    w.dpTiles = tiles >= 2 * gridDim.x ? (tiles / gridDim.x - 1) * gridDim.x : 0;
    w.skTiles = tiles - w.dpTiles;
    w.dpIters = w.dpTiles / gridDim.x * nk;
    w.begin = f8n_sk_begin(blockIdx.x, w.dpTiles, w.skTiles, nk);
    w.end = f8n_sk_begin(blockIdx.x + 1, w.dpTiles, w.skTiles, nk);
    w.chain = w.skTiles >= gridDim.x;
    // Chain: the head [head, end) (empty when the range ends on a tile) and the tail [begin, tail) (empty when it starts on one).
    w.head = w.end % nk != 0 ? w.end / nk * nk : w.end;
    w.tail = w.begin % nk != 0 ? (w.begin / nk + 1) * nk : w.begin;
    return w;
}

// The tile of the walk's tile index (its position in the walk): the full waves' tiles in the grouped order, the shared tiles token
// tile by token tile. With gridDim.x a multiple of the token tiles (at most F8N_TILE_ORDER: the grouped order then walks each weight
// tile's token tiles in turn) the shared tiles are whole weight tiles; ordered token tile by token tile, the blocks that read the same
// weight tile's K block for different token tiles, gridDim.x / tilesX apart, read it at the same step, so it is fetched once.
static __device__ __forceinline__ f8n_u32 f8n_walk_tile(const F8nWalk& w, f8n_u32 tile, f8n_u32 tilesX)
{
    if (tile < w.dpTiles || tilesX > F8N_TILE_ORDER || gridDim.x % tilesX != 0)
    {
        return tile;
    }

    const f8n_u32 s = tile - w.dpTiles, columns = w.skTiles / tilesX;
    return (w.dpTiles / tilesX + s % columns) * tilesX + s / columns;
}

// Global K-block index of the block's iteration m past its full-wave tiles (chain: head, whole tiles, tail).
static __device__ __forceinline__ f8n_u32 f8n_walk_global(const F8nWalk& w, f8n_u32 m)
{
    if (!w.chain)
    {
        return w.begin + m;
    }

    const f8n_u32 headLength = w.end - w.head, middle = w.head - w.tail;
    return m < headLength ? w.head + m : m < headLength + middle ? w.tail + (m - headLength) : w.begin + (m - headLength - middle);
}

// Tile and K block of the block's iteration m.
static __device__ __forceinline__ void f8n_walk_at(const F8nWalk& w, f8n_u32 m, f8n_u32 nk, f8n_u32& tile, f8n_u32& kb)
{
    if (m < w.dpIters)
    {
        tile = blockIdx.x + m / nk * gridDim.x;
        kb = m % nk;
    }
    else
    {
        const f8n_u32 g = f8n_walk_global(w, m - w.dpIters);
        tile = g / nk;
        kb = g % nk;
    }
}

// The segment of the walk at the block's iteration m: its tile and K blocks [kbBegin, kbEnd).
static __device__ __forceinline__ void f8n_walk_segment(const F8nWalk& w, f8n_u32 m, f8n_u32 nk, f8n_u32 total, f8n_u32& tile, f8n_u32& kbBegin,
    f8n_u32& kbEnd)
{
    f8n_walk_at(w, m, nk, tile, kbBegin);
    kbEnd = min(nk, kbBegin + (total - m));
    if (w.chain && m >= w.dpIters && m - w.dpIters < w.end - w.head)
    {
        kbEnd = w.end - w.head;
    }
}
#endif

#if QOUT
// Scale of a 128-value group with absolute maximum amax as e4m3_group_scale computes it (e4m3.slang): amax / 448, or with
// F8N_BLOCK_SCALED (E4M3_UE8M0) 2^ceil(log2(amax / 448)) with 1 for an all-zero group.
static __device__ __forceinline__ float f8n_qscale(float amax)
{
#if F8N_BLOCK_SCALED
    if (!(amax > 0.0f))
    {
        return 1.0f;
    }

    const f8n_u32 bits = __float_as_uint(amax / 448.0f);
    const f8n_u32 e = ((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0 ? 1u : 0u);
    return __uint_as_float(min(max(e, 1u), 254u) << 23);
#else
    return amax / 448.0f;
#endif
}

// e4m3_code of e4m3.slang: the E4M3 code of |v| <= 448 (subnormals below 2^-6 rounded as round() does there), saturated at 448.
static __device__ __forceinline__ f8n_u32 f8n_e4m3(float v)
{
    const f8n_u32 sign = v < 0.0f ? 0x80u : 0u;
    const float a = fabsf(v);
    f8n_u32 code;
    if (a < 0.015625f)
    {
        code = (f8n_u32)roundf(a * 512.0f);
    }
    else
    {
        f8n_u32 bits = __float_as_uint(a);
        bits += 0x7FFFFu + ((bits >> 20) & 1u);
        code = min((bits >> 20) - (120u << 3), 0x7Eu);
    }

    return sign | code;
}

// The codes of a and b (a in the low byte).
static __device__ __forceinline__ unsigned short f8n_e4m3x2(float a, float b)
{
    return (unsigned short)(f8n_e4m3(a) | (f8n_e4m3(b) << 8));
}
#endif

// B tile row of the first row of fragment j of warp column wn.
static __device__ __forceinline__ f8n_u32 f8n_brow(f8n_u32 wn, f8n_u32 j)
{
#if DUAL
    return (j & 1) * (F8N_BN / 2) + wn * (F8N_TN / 2) + (j >> 1) * 8;
#else
    return wn * F8N_TN + j * 8;
#endif
}

#if F8N_WIDE
// F8N_WIDE: the scales of K block 0 for this thread's fragments, read from global memory (the dense activation scale copy: rows
// clamped to XCAP - 1, rows past the batch are never stored; the weight scales of the tile's first row of w and of w2).
struct F8nWideScales
{
    const f8n_u32* x;
    f8n_u32 row;
    const f8n_u8* w;
#if DUAL
    const f8n_u8* w2;
#endif
};

static __device__ __forceinline__ F8nWideScales f8n_wide_scales(const F8nParams& p, const f8n_u8* sx, f8n_u32 t0, f8n_u32 n0, f8n_u32 wm, f8n_u32 g,
    f8n_u32 c4)
{
    F8nWideScales r;
    r.x = (const f8n_u32*)sx;
    r.row = t0 + wm * F8N_TM + g + (c4 & 1) * 8;
#if DUAL
    r.w = f8n_wscales(p.w, n0);
    r.w2 = f8n_wscales(p.w2, n0);
#elif MULTI
    f8n_u32 first, width;
    const f8n_u32 mi = f8n_member(n0, first, width);
    const f8n_u8* w = mi == 0 ? p.w : p.w_1;
#if MULTI > 2
    w = mi == 2 ? p.w_2 : w;
#endif
    r.w = f8n_wscales(w, n0 - first);
#else
    r.w = f8n_wscales(p.w, n0);
#endif
    return r;
}

// The raw f32 scales of K block kb: xr[i] of fragment i's row (as the ring form's xs index), wr[j] of fragment j's column g.
static __device__ __forceinline__ void f8n_wide_load(const F8nWideScales& sc, f8n_u32 kb, f8n_u32 wn, f8n_u32 g, f8n_u32 (&xr)[F8N_FM],
    f8n_u32 (&wr)[F8N_FN])
{
#pragma unroll
    for (int i = 0; i < F8N_FM; i++)
    {
        xr[i] = sc.x[kb * XCAP + min(sc.row + i * 16, (f8n_u32)XCAP - 1)];
    }
#pragma unroll
    for (int j = 0; j < F8N_FN; j++)
    {
#if DUAL
        const f8n_u8* b = (j & 1) ? sc.w2 : sc.w;
        const f8n_u32 row = wn * (F8N_TN / 2) + (j >> 1) * 8 + g;
#else
        const f8n_u8* b = sc.w;
        const f8n_u32 row = f8n_brow(wn, j) + g;
#endif
        wr[j] = f8n_ldw(b + kb * 512u + row * 4u);
    }
}
#endif

extern "C" __global__ void __launch_bounds__(F8N_THREADS, 1) gemm_fp8_tma(const __grid_constant__ F8nParams p)
{
    extern __shared__ __align__(1024) f8n_u8 smem[];
    const f8n_u32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const f8n_u32 tilesX = (p.T + F8N_BM - 1) / F8N_BM, tiles = tilesX * (N / F8N_WALK);
    const f8n_u32 nk = K / 128;
#if F8N_SK
    const F8nWalk walk = f8n_walk(tiles, nk);
    const f8n_u32 total = walk.dpIters + (walk.end - walk.begin);
#else
    const f8n_u32 myTiles = (blockIdx.x < tiles ? (tiles - blockIdx.x + gridDim.x - 1) / gridDim.x : 0) * (QOUT ? 2 : 1);
    const f8n_u32 total = myTiles * nk;
#endif
    const f8n_u8* sx = p.x + (f8n_u64)XCAP * F8N_RS;
    const f8n_u32 scaleRing = f8n_smem(smem + F8N_STAGES * F8N_STAGE_BYTES);
    // full[s] at bars + 8 s, empty[s] at emptyBars + 8 s, scales[s] at scaleBars + 8 s.
    const f8n_u32 bars = scaleRing + 2 * F8N_SCALE_BYTES, emptyBars = bars + 8 * F8N_STAGES, scaleBars = emptyBars + 8 * F8N_STAGES;
    if (tid == 0)
    {
        for (int s = 0; s < F8N_STAGES; s++)
        {
            f8n_mbar_init(bars + s * 8, 1);
            f8n_mbar_init(emptyBars + s * 8, F8N_CONSUMERS / 32);
        }
        f8n_mbar_init(scaleBars, 1);
        f8n_mbar_init(scaleBars + 8, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
#if QOUT
    float* rowMax = (float*)(smem + F8N_STAGES * F8N_STAGE_BYTES + 2 * F8N_SCALE_BYTES + F8N_BAR_BYTES);
    if (tid < F8N_BM)
    {
        rowMax[tid] = 0.0f;
    }
#endif
    __syncthreads();

    if (warp >= F8N_WM * F8N_WN)
    {
#if F8N_WG
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(F8N_COPY_REGS));
#endif
        if (warp != F8N_WM * F8N_WN || lane != 0)
        {
            return;
        }

        // Producer: the codes of iteration m once iteration m - 3 released its stage, with them the scales of iteration m - 1
        // (their slot was last read in iteration m - 3 as well).
        f8n_u32 ct0 = 0, cn0 = 0, codeLt = 0, codeKb = 0, st0 = 0, sn0 = 0, scaleLt = 0, scaleKb = 0;
        for (f8n_u32 m = 0; m <= total; m++)
        {
            if (m >= F8N_STAGES)
            {
                f8n_mbar_wait(emptyBars + (m % F8N_STAGES) * 8, ((m / F8N_STAGES) - 1) & 1);
            }

            if (m < total)
            {
#if F8N_SK
                {
                    f8n_u32 tile;
                    f8n_walk_at(walk, m, nk, tile, codeKb);
                    f8n_tile(f8n_walk_tile(walk, tile, tilesX), tilesX, ct0, cn0);
                }
#else
                if (codeKb == 0)
                {
                    f8n_local(codeLt, tilesX, ct0, cn0);
                }
#endif

                const f8n_u32 s = m % F8N_STAGES, dst = f8n_smem(smem + s * F8N_STAGE_BYTES), bar = bars + s * 8;
                f8n_mbar_expect(bar, F8N_STAGE_BYTES);
                f8n_tma2(dst, &p.mx, codeKb * 128, ct0, bar);
#if F8N_WIDE
                // The tensor map's box is 128 rows: the second half of the 256 rows (rows past the map are filled with zeros).
                f8n_tma2(dst + 128 * 128, &p.mx, codeKb * 128, ct0 + 128, bar);
#endif
#if DUAL
                f8n_tma3(dst + F8N_BM * 128, &p.mw, codeKb * 128, cn0 & 127, cn0 >> 7, bar);
                f8n_tma3(dst + (F8N_BM + F8N_BN / 2) * 128, &p.mw2, codeKb * 128, cn0 & 127, cn0 >> 7, bar);
#elif MULTI
                {
                    f8n_u32 first, width;
                    const f8n_u32 mi = f8n_member(cn0, first, width);
                    const F8nTensorMap* map = mi == 0 ? &p.mw : &p.mw_1;
#if MULTI > 2
                    map = mi == 2 ? &p.mw_2 : map;
#endif
                    f8n_tma3(dst + F8N_BM * 128, map, codeKb * 128, 0, (cn0 - first) >> 7, bar);
                }
#else
                f8n_tma3(dst + F8N_BM * 128, &p.mw, codeKb * 128, 0, cn0 >> 7, bar);
#endif
                if (++codeKb == nk)
                {
                    codeKb = 0;
                    codeLt++;
                }
            }

            if (m >= 1 && !F8N_WIDE)
            {
#if F8N_SK
                {
                    f8n_u32 tile;
                    f8n_walk_at(walk, m - 1, nk, tile, scaleKb);
                    f8n_tile(f8n_walk_tile(walk, tile, tilesX), tilesX, st0, sn0);
                }
#else
                if (scaleKb == 0)
                {
                    f8n_local(scaleLt, tilesX, st0, sn0);
                }
#endif

                const f8n_u32 slot = (m - 1) & 1, dst = scaleRing + slot * F8N_SCALE_BYTES, bar = scaleBars + slot * 8;
                f8n_mbar_expect(bar, F8N_SCALE_BYTES);
                f8n_bulk(dst, sx + ((f8n_u64)scaleKb * XCAP + st0) * 4, F8N_BM * 4, bar);
#if DUAL
                f8n_bulk(dst + F8N_BM * 4, f8n_wscales(p.w, sn0) + scaleKb * 512, F8N_BN * 2, bar);
                f8n_bulk(dst + F8N_BM * 4 + F8N_BN * 2, f8n_wscales(p.w2, sn0) + scaleKb * 512, F8N_BN * 2, bar);
#elif MULTI
                {
                    f8n_u32 first, width;
                    const f8n_u32 mi = f8n_member(sn0, first, width);
                    const f8n_u8* wp = mi == 0 ? p.w : p.w_1;
#if MULTI > 2
                    wp = mi == 2 ? p.w_2 : wp;
#endif
                    f8n_bulk(dst + F8N_BM * 4, f8n_wscales(wp, sn0 - first) + scaleKb * 512, F8N_BN * 4, bar);
                }
#else
                f8n_bulk(dst + F8N_BM * 4, f8n_wscales(p.w, sn0) + scaleKb * 512, F8N_BN * 4, bar);
#endif
                if (++scaleKb == nk)
                {
                    scaleKb = 0;
                    scaleLt++;
                }
            }
        }

        return;
    }

#if F8N_WG
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(F8N_MMA_REGS));
#endif
    const f8n_u32 wm = warp / F8N_WN, wn = warp % F8N_WN;
    const f8n_u32 g = lane >> 2, c4 = lane & 3;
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

#if F8N_SLICES > 1
    // The running total of the slices' sums (zero at each tile's start: reset where the tile's result leaves it).
    float sliceSum[F8N_FM][F8N_FN][4];
#pragma unroll
    for (int i = 0; i < F8N_FM; i++)
    {
#pragma unroll
        for (int j = 0; j < F8N_FN; j++)
        {
#pragma unroll
            for (int e = 0; e < 4; e++)
            {
                sliceSum[i][j][e] = 0.0f;
            }
        }
    }
#endif
#if QOUT
    // The first tile's outputs of the current pair.
    float held[F8N_FM][2][F8N_FN / 2][2];
#endif
#if F8N_SK
    // Segments of the walk: a tile's K blocks [kbBegin, kbEnd) at the block's iterations itBase + kb.
    for (f8n_u32 m = 0; m < total;)
    {
        f8n_u32 tile, kbBegin, kbEnd;
        f8n_walk_segment(walk, m, nk, total, tile, kbBegin, kbEnd);
        const f8n_u32 itBase = m - kbBegin;
        m += kbEnd - kbBegin;
        f8n_u32 t0, n0;
        f8n_tile(f8n_walk_tile(walk, tile, tilesX), tilesX, t0, n0);
#define F8N_KB_BEGIN kbBegin
#define F8N_KB_END kbEnd
#define F8N_IT(kb) (itBase + (kb))
#else
    for (f8n_u32 lt = 0; lt < myTiles; lt++)
    {
        f8n_u32 t0, n0;
        f8n_local(lt, tilesX, t0, n0);
#define F8N_KB_BEGIN 0
#define F8N_KB_END nk
#define F8N_IT(kb) (lt * nk + (kb))
#endif
#if F8N_SK
        if (walk.chain && kbBegin > 0)
        {
            // The tile's last K blocks: continue the accumulators of the previous block's head (its first work), so every output
            // sums its K blocks in the order of the walk without stream-K.
            if (tid == 0)
            {
                f8n_u32 ready = 0;
                do
                {
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(ready) : "l"(p.flags + blockIdx.x - 1) : "memory");
                } while (ready == 0);
                p.flags[blockIdx.x - 1] = 0;
            }

            asm volatile("bar.sync 1, %0;\n" :: "r"(F8N_CONSUMERS) : "memory");
            const float4* previous = (const float4*)p.part + (f8n_u64)(blockIdx.x - 1) * (F8N_FM * F8N_FN * F8N_CONSUMERS);
#pragma unroll
            for (int i = 0; i < F8N_FM; i++)
            {
#pragma unroll
                for (int j = 0; j < F8N_FN; j++)
                {
                    const float4 v = __ldcg(previous + (i * F8N_FN + j) * F8N_CONSUMERS + tid);
                    acc[i][j][0] = v.x;
                    acc[i][j][1] = v.y;
                    acc[i][j][2] = v.z;
                    acc[i][j][3] = v.w;
                }
            }
        }

#endif
        // FA: the fragments of this warp's rows that the loop multiplies (a compiler constant; F8N_PARTIAL: fewer for a warp with at
        // most 32 rows of the batch in this tile, none for a warp without rows).
#if F8N_PARTIAL
        auto kLoop = [&](auto active)
        {
            constexpr int FA = decltype(active)::value;
#else
        {
            constexpr int FA = F8N_FM;
#endif
#if F8N_WIDE
            const F8nWideScales wsc = f8n_wide_scales(p, sx, t0, n0, wm, g, c4);
            f8n_u32 xr[F8N_FM], wr[F8N_FN];
            f8n_wide_load(wsc, F8N_KB_BEGIN, wn, g, xr, wr);
#endif
            for (f8n_u32 kb = F8N_KB_BEGIN; kb < F8N_KB_END; kb++)
            {
                const f8n_u32 it = F8N_IT(kb);
#if F8N_WIDE
                // UE8M0 scales of this K block (loaded one block ahead), then the next block's.
                f8n_u32 xe[F8N_FM], we[F8N_FN];
#pragma unroll
                for (int i = 0; i < F8N_FM; i++)
                {
                    xe[i] = xr[i] >> 23;
                }
#pragma unroll
                for (int j = 0; j < F8N_FN; j++)
                {
                    we[j] = wr[j] >> 23;
                }
                if (kb + 1 < F8N_KB_END)
                {
                    f8n_wide_load(wsc, kb + 1, wn, g, xr, wr);
                }

                const f8n_u32 s = it % F8N_STAGES;
                f8n_mbar_wait(bars + s * 8, (it / F8N_STAGES) & 1);
                const f8n_u32 sa = f8n_smem(smem + s * F8N_STAGE_BYTES), sb = sa + F8N_BM * 128;
                // K step by K step (each output still sums its MMAs in K order): the B fragments of the warp's 64 columns, then per
                // 16-row fragment its A fragment and the MMAs.
#pragma unroll
                for (int kk = 0; kk < 4; kk++)
                {
                    f8n_u32 b[F8N_FN][2];
#pragma unroll
                    for (int j = 0; j < F8N_FN; j += 2)
                    {
                        f8n_u32 r = f8n_brow(wn, j + (lane >> 4)) + (lane & 7);
                        f8n_ldsm4(sb + f8n_swz(r, kk * 2 + ((lane >> 3) & 1)), b[j][0], b[j][1], b[j + 1][0], b[j + 1][1]);
                    }
#pragma unroll
                    for (int i = 0; i < FA; i++)
                    {
                        f8n_u32 a[4];
                        f8n_u32 r = wm * F8N_TM + i * 16 + (lane & 15);
                        f8n_ldsm4(sa + f8n_swz(r, kk * 2 + (lane >> 4)), a[0], a[1], a[2], a[3]);
#pragma unroll
                        for (int j = 0; j < F8N_FN; j++)
                        {
                            f8n_mma_acc(acc[i][j], a, b[j][0], b[j][1], xe[i], we[j]);
                        }
                    }
                }

                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                __syncwarp();
                if (lane == 0)
                {
                    f8n_mbar_arrive(emptyBars + s * 8);
                }
#else
                f8n_mbar_wait(scaleBars + (it & 1) * 8, (it >> 1) & 1);
                const float* xs = (const float*)(smem + F8N_STAGES * F8N_STAGE_BYTES + (it & 1) * F8N_SCALE_BYTES);
                const float* ws = xs + F8N_BM;
#if F8N_BLOCK_SCALED
                // UE8M0 scales: the exponent fields of the power-of-two f32 scales. A: lanes 4g, 4g + 2 give row g, 4g + 1, 4g + 3 row
                // g + 8 of a fragment; B: every lane of quad g column g.
                f8n_u32 xe[F8N_FM], we[F8N_FN];
#pragma unroll
                for (int i = 0; i < FA; i++)
                {
                    xe[i] = __float_as_uint(xs[wm * F8N_TM + i * 16 + g + (c4 & 1) * 8]) >> 23;
                }
#pragma unroll
                for (int j = 0; j < F8N_FN; j++)
                {
                    we[j] = __float_as_uint(ws[f8n_brow(wn, j) + g]) >> 23;
                }

#elif F8N_WUNI
                // One weight scale per 128 rows and K block (and per matrix of the pair): the promotion's factors are per row of x.
                float xw[F8N_FM][2][1 + DUAL];
#pragma unroll
                for (int i = 0; i < FA; i++)
                {
#pragma unroll
                    for (int h = 0; h < 2; h++)
                    {
                        const float xh = xs[wm * F8N_TM + i * 16 + g + h * 8];
#pragma unroll
                        for (int d = 0; d <= DUAL; d++)
                        {
                            xw[i][h][d] = xh * ws[d * (F8N_BN / 2)];
                        }
                    }
                }

#else
                float xv[F8N_FM][2];
                float2 wv[F8N_FN];
#pragma unroll
                for (int i = 0; i < FA; i++)
                {
                    xv[i][0] = xs[wm * F8N_TM + i * 16 + g];
                    xv[i][1] = xs[wm * F8N_TM + i * 16 + g + 8];
                }
#pragma unroll
                for (int j = 0; j < F8N_FN; j++)
                {
#if DUAL
                    wv[j] = *(const float2*)(ws + (j & 1) * (F8N_BN / 2) + wn * (F8N_TN / 2) + (j >> 1) * 8 + c4 * 2);
#else
                    wv[j] = *(const float2*)(ws + wn * F8N_TN + j * 8 + c4 * 2);
#endif
                }

#endif
                const f8n_u32 s = it % F8N_STAGES;
                f8n_mbar_wait(bars + s * 8, (it / F8N_STAGES) & 1);
                const f8n_u32 sa = f8n_smem(smem + s * F8N_STAGE_BYTES), sb = sa + F8N_BM * 128;
                f8n_u32 b[4][F8N_FN][2];
#pragma unroll
                for (int kk = 0; kk < (FA > 0 ? 4 : 0); kk++)
                {
#pragma unroll
                    for (int j = 0; j < F8N_FN; j += 2)
                    {
                        f8n_u32 r = f8n_brow(wn, j + (lane >> 4)) + (lane & 7);
                        f8n_ldsm4(sb + f8n_swz(r, kk * 2 + ((lane >> 3) & 1)), b[kk][j][0], b[kk][j][1], b[kk][j + 1][0], b[kk][j + 1][1]);
                    }
                }

#if F8N_BLOCK_SCALED
#pragma unroll
                for (int i = 0; i < FA; i++)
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
#pragma unroll
                for (int i = 0; i < FA; i++)
                {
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
#if F8N_WUNI
#pragma unroll
                    for (int j = 0; j < F8N_FN; j++)
                    {
                        const int d = DUAL ? (j & 1) : 0;
                        acc[i][j][0] = fmaf(part[j][0], xw[i][0][d], acc[i][j][0]);
                        acc[i][j][1] = fmaf(part[j][1], xw[i][0][d], acc[i][j][1]);
                        acc[i][j][2] = fmaf(part[j][2], xw[i][1][d], acc[i][j][2]);
                        acc[i][j][3] = fmaf(part[j][3], xw[i][1][d], acc[i][j][3]);
                    }
#else
#pragma unroll
                    for (int j = 0; j < F8N_FN; j++)
                    {
                        acc[i][j][0] = fmaf(part[j][0], xv[i][0] * wv[j].x, acc[i][j][0]);
                        acc[i][j][1] = fmaf(part[j][1], xv[i][0] * wv[j].y, acc[i][j][1]);
                        acc[i][j][2] = fmaf(part[j][2], xv[i][1] * wv[j].x, acc[i][j][2]);
                        acc[i][j][3] = fmaf(part[j][3], xv[i][1] * wv[j].y, acc[i][j][3]);
                    }
#endif
                }

#endif
                // Stage s and scale slot it % 2 are read (the fragments and scales are in registers). The reads are the generic proxy's
                // and the producer's next copies into the stage write through the async proxy: without the proxy fence the release does
                // not order them, and a copy can land before a late read of this warp (one 16-byte row of codes, benchmarks.md section 93).
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                __syncwarp();
                if (lane == 0)
                {
                    f8n_mbar_arrive(emptyBars + s * 8);
                }
#if F8N_SLICES > 1
                // The slice's last K block: its sums join the running total (no contraction: a plain round-to-nearest add, as
                // gemm_fp8_native.cu's F8N_SLICES and splitk_reduce).
                if ((kb + 1) % (nk / F8N_SLICES) == 0)
                {
#pragma unroll
                    for (int i = 0; i < FA; i++)
                    {
#pragma unroll
                        for (int j = 0; j < F8N_FN; j++)
                        {
#pragma unroll
                            for (int e = 0; e < 4; e++)
                            {
                                sliceSum[i][j][e] = __fadd_rn(sliceSum[i][j][e], acc[i][j][e]);
                                acc[i][j][e] = 0.0f;
                            }
                        }
                    }
                }
#endif
#endif
            }
#if F8N_PARTIAL
        };
        const int rowsLeft = (int)p.T - (int)(t0 + wm * F8N_TM);
        if (rowsLeft > 32)
        {
            kLoop(f8n_int<F8N_FM>{});
        }
        else if (rowsLeft > 16)
        {
            kLoop(f8n_int<2>{});
        }
        else if (rowsLeft > 0)
        {
            kLoop(f8n_int<1>{});
        }
        else
        {
            kLoop(f8n_int<0>{});
        }
#else
        }
#endif

#if F8N_SLICES > 1
        // The tile's result is the slices' total (the fragments the partial loop skipped hold zeros in both).
#pragma unroll
        for (int i = 0; i < F8N_FM; i++)
        {
#pragma unroll
            for (int j = 0; j < F8N_FN; j++)
            {
#pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    acc[i][j][e] = sliceSum[i][j][e];
                    sliceSum[i][j][e] = 0.0f;
                }
            }
        }
#endif
#if F8N_BLOCK_SCALED && !F8N_SK
        f8n_residuals(p, acc, n0, wn, c4);
#endif
#if QOUT
        // The tile's outputs (half lt % 2 of the pair) and each row's absolute maximum over them, combined across the quad and the
        // warp columns in rowMax.
        float out[F8N_FM][2][F8N_FN / 2][2];
#pragma unroll
        for (int i = 0; i < F8N_FM; i++)
        {
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                float m = 0.0f;
#pragma unroll
                for (int j = 0; j < F8N_FN; j += 2)
                {
                    out[i][h][j / 2][0] = F8N_EPI2(acc[i][j][h * 2], acc[i][j + 1][h * 2]);
                    out[i][h][j / 2][1] = F8N_EPI2(acc[i][j][h * 2 + 1], acc[i][j + 1][h * 2 + 1]);
                    m = fmaxf(m, fmaxf(fabsf(out[i][h][j / 2][0]), fabsf(out[i][h][j / 2][1])));
                    acc[i][j][h * 2] = acc[i][j][h * 2 + 1] = acc[i][j + 1][h * 2] = acc[i][j + 1][h * 2 + 1] = 0.0f;
                }

                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                if (c4 == 0)
                {
                    atomicMax((unsigned int*)&rowMax[wm * F8N_TM + i * 16 + g + h * 8], __float_as_uint(m));
                }
            }
        }

        if ((lt & 1) == 0)
        {
#pragma unroll
            for (int i = 0; i < F8N_FM; i++)
            {
#pragma unroll
                for (int h = 0; h < 2; h++)
                {
#pragma unroll
                    for (int jj = 0; jj < F8N_FN / 2; jj++)
                    {
                        held[i][h][jj][0] = out[i][h][jj][0];
                        held[i][h][jj][1] = out[i][h][jj][1];
                    }
                }
            }

            continue;
        }

        // Both halves' maxima are in (the first half's atomics precede every warp's second), then read; the next pair's first
        // half cannot reach its atomics before every warp has passed this pair's stores (its K loop needs the stages they free).
        asm volatile("bar.sync 1, %0;\n" :: "r"(F8N_CONSUMERS) : "memory");
        float scale[F8N_FM][2];
#pragma unroll
        for (int i = 0; i < F8N_FM; i++)
        {
            scale[i][0] = f8n_qscale(rowMax[wm * F8N_TM + i * 16 + g]);
            scale[i][1] = f8n_qscale(rowMax[wm * F8N_TM + i * 16 + g + 8]);
        }

        asm volatile("bar.sync 1, %0;\n" :: "r"(F8N_CONSUMERS) : "memory");
        if (tid < F8N_BM)
        {
            rowMax[tid] = 0.0f;
        }

        const f8n_u32 pair0 = n0 - F8N_BOUT;
        f8n_u8* q = (f8n_u8*)p.y;
#pragma unroll
        for (int i = 0; i < F8N_FM; i++)
        {
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                // Rows past the batch store nothing: predicated stores at the last row, no per-lane branch around the outputs (f8n_st2).
                f8n_u32 t = t0 + wm * F8N_TM + i * 16 + g + h * 8;
                const bool live = t < p.T;
                t = live ? t : p.T - 1;
                f8n_u8* qr = q + (f8n_u64)t * F8N_QRS;
                const float inv = scale[i][h] > 0.0f ? 1.0f / scale[i][h] : 0.0f;
#pragma unroll
                for (int jj = 0; jj < F8N_FN / 2; jj++)
                {
                    const f8n_u32 n = wn * (F8N_TN / 2) + jj * 8 + c4 * 2;
                    f8n_sth(qr + pair0 + n, f8n_e4m3x2(held[i][h][jj][0] * inv, held[i][h][jj][1] * inv), live);
                    f8n_sth(qr + n0 + n, f8n_e4m3x2(out[i][h][jj][0] * inv, out[i][h][jj][1] * inv), live);
                }

                const bool scaleLane = live && wn == 0 && c4 == 0;
                f8n_st1((float*)(qr + N + (pair0 / 128) * 4), scale[i][h], scaleLane);
                f8n_st1((float*)(q + (f8n_u64)QCAP * F8N_QRS + ((f8n_u64)(pair0 / 128) * QCAP + t) * 4), scale[i][h], scaleLane);
            }
        }
#else
#if F8N_SK
        // A range that starts inside the tile: its partial sums for the block that holds the tile's first K block.
        float4* slot = (float4*)p.part + (f8n_u64)blockIdx.x * (F8N_FM * F8N_FN * F8N_CONSUMERS);
        // Without chain: a range that starts inside the tile leaves its partial sums; chain: the head leaves its accumulators.
        if (walk.chain ? kbBegin == 0 && kbEnd < nk : kbBegin > 0)
        {
#pragma unroll
            for (int i = 0; i < F8N_FM; i++)
            {
#pragma unroll
                for (int j = 0; j < F8N_FN; j++)
                {
                    __stcg(slot + (i * F8N_FN + j) * F8N_CONSUMERS + tid, make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]));
                    acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
                }
            }

            __threadfence();
            asm volatile("bar.sync 1, %0;\n" :: "r"(F8N_CONSUMERS) : "memory");
            if (tid == 0)
            {
                asm volatile("st.release.gpu.global.u32 [%0], %1;\n" :: "l"(p.flags + blockIdx.x), "r"(1u) : "memory");
            }

            continue;
        }

        if (!walk.chain && kbEnd < nk)
        {
            // The tile's other K blocks: the partial sums of the following blocks whose ranges start inside it, in block order.
            const f8n_u32 tileEnd = (tile + 1) * nk;
            f8n_u32 last = blockIdx.x + 1;
            while (last + 1 < gridDim.x && f8n_sk_begin(last + 1, walk.dpTiles, walk.skTiles, nk) < tileEnd)
            {
                last++;
            }

            if (tid == 0)
            {
                for (f8n_u32 c = blockIdx.x + 1; c <= last; c++)
                {
                    f8n_u32 ready = 0;
                    do
                    {
                        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(ready) : "l"(p.flags + c) : "memory");
                    } while (ready == 0);
                    p.flags[c] = 0;
                }
            }

            asm volatile("bar.sync 1, %0;\n" :: "r"(F8N_CONSUMERS) : "memory");
            for (f8n_u32 c = blockIdx.x + 1; c <= last; c++)
            {
                const float4* other = (const float4*)p.part + (f8n_u64)c * (F8N_FM * F8N_FN * F8N_CONSUMERS);
#pragma unroll
                for (int i = 0; i < F8N_FM; i++)
                {
#pragma unroll
                    for (int j = 0; j < F8N_FN; j++)
                    {
                        const float4 v = __ldcg(other + (i * F8N_FN + j) * F8N_CONSUMERS + tid);
                        acc[i][j][0] += v.x;
                        acc[i][j][1] += v.y;
                        acc[i][j][2] += v.z;
                        acc[i][j][3] += v.w;
                    }
                }
            }
        }

        // All K blocks are summed (a range's partial sums and a chain's head left above, unscaled).
#if F8N_BLOCK_SCALED
        f8n_residuals(p, acc, n0, wn, c4);
#endif
#endif
        // The output and its row stride (MULTI: the member the tile's columns lie in, dense rows of its width).
        float* yb = p.y;
        f8n_u32 ys = Y_STRIDE;
#if F8N_Y16
        bool y16 = F8N_Y16_AT(Y16_MIN);
        // The member's first column of the concatenation (yb is offset by it in floats; the bf16 rows need it in 16-bit words).
        f8n_u32 col0 = 0;
#endif
#if MULTI
        {
            f8n_u32 first, width;
            const f8n_u32 mi = f8n_member(n0, first, width);
            yb = mi == 0 ? p.y : p.y_1;
#if MULTI > 2
            yb = mi == 2 ? p.y_2 : yb;
#endif
            yb -= first;
            ys = width;
#if F8N_Y16
            y16 = mi == 0 ? y16 : mi == 1 ? F8N_Y16_AT(Y16_MIN_1) : F8N_Y16_AT(Y16_MIN_2);
            col0 = first;
#endif
        }
#endif
#if F8N_Y16
        if (y16)
        {
            // The quad of lanes holding a row's two 8-column fragments j, j + 1 (a pair of columns each) trades pairs so that lane c4
            // holds columns 4 c4 .. 4 c4 + 3 of the 16: each row's 32 bytes are one 8-byte store per lane (gemm_fp8_native.cu's store).
            // The shuffles run in every lane; only the store is per row. Tiles lie inside a member's columns (multiples of 128).
            unsigned short* yh = (unsigned short*)(yb + col0) - col0;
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
                        const f8n_u32 a = f8n_f2bf(acc[i][j][h * 2]) | (f8n_f2bf(acc[i][j][h * 2 + 1]) << 16);
                        const f8n_u32 b = f8n_f2bf(acc[i][j + 1][h * 2]) | (f8n_f2bf(acc[i][j + 1][h * 2 + 1]) << 16);
                        const f8n_u32 a1 = __shfl_sync(0xffffffffu, a, s1), b1 = __shfl_sync(0xffffffffu, b, s1);
                        const f8n_u32 a2 = __shfl_sync(0xffffffffu, a, s2), b2 = __shfl_sync(0xffffffffu, b, s2);
                        const f8n_u32 lo = c4 < 2 ? a1 : b1, hi = c4 < 2 ? a2 : b2;
                        const f8n_u32 n = n0 + wn * F8N_TN + j * 8 + c4 * 4;
                        f8n_stw2(yr + n, lo, hi, live);
                    }

#pragma unroll
                    for (int j = 0; j < F8N_FN; j++)
                    {
                        acc[i][j][h * 2] = 0.0f;
                        acc[i][j][h * 2 + 1] = 0.0f;
                    }
                }
            }

            continue;
        }
#endif
#pragma unroll
        for (int i = 0; i < F8N_FM; i++)
        {
#if F8N_RES
            // The fragment's residual pairs, loaded before any of its stores (y may be res: a load after a store waits to be issued).
            float2 rv[2][F8N_FN];
#if RES16_IN
            // Block-uniform (1: every step, no test).
            const bool res16 = RES16_IN == 1 || p.T >= RES16_IN;
#endif
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                const f8n_u64 rrow = (f8n_u64)min(t0 + wm * F8N_TM + i * 16 + g + h * 8, p.T - 1) * ys;
                const float* rr = p.res + rrow;
#pragma unroll
                for (int j = 0; j < F8N_FN; j++)
                {
                    const f8n_u32 n = n0 + wn * F8N_TN + j * 8 + c4 * 2;
#if RES16_IN
                    if (res16)
                    {
                        // Two bf16 words (4-byte aligned: n and Y_STRIDE are even).
                        const f8n_u32 w = *(const f8n_u32*)((const unsigned short*)p.res + rrow + n);
                        rv[h][j] = make_float2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
                        continue;
                    }
#endif
                    rv[h][j] = *(const float2*)(rr + n);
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
                    const f8n_u32 n = n0 + wn * (F8N_TN / 2) + (j / 2) * 8 + c4 * 2;
                    f8n_st2(yr + n, F8N_EPI2(acc[i][j][h * 2], acc[i][j + 1][h * 2]), F8N_EPI2(acc[i][j][h * 2 + 1], acc[i][j + 1][h * 2 + 1]), live);
                }
#else
#pragma unroll
                for (int j = 0; j < F8N_FN; j++)
                {
                    const f8n_u32 n = n0 + wn * F8N_TN + j * 8 + c4 * 2;
#if F8N_RES
                    const float s0 = __fadd_rn(rv[h][j].x, acc[i][j][h * 2]), s1 = __fadd_rn(rv[h][j].y, acc[i][j][h * 2 + 1]);
#if RES16_OUT
                    if (RES16_OUT == 1 || p.T >= RES16_OUT)
                    {
                        unsigned short* yr16 = (unsigned short*)yb + (f8n_u64)(live ? t : p.T - 1) * ys;
                        f8n_stw1(yr16 + n, f8n_f2bf(s0) | (f8n_f2bf(s1) << 16), live);
                    }
                    else
#endif
                    {
                        f8n_st2(yr + n, s0, s1, live);
                    }
#else
                    f8n_st2(yr + n, acc[i][j][h * 2], acc[i][j][h * 2 + 1], live);
#endif
                }
#endif

#pragma unroll
                for (int j = 0; j < F8N_FN; j++)
                {
                    acc[i][j][h * 2] = 0.0f;
                    acc[i][j][h * 2 + 1] = 0.0f;
                }
            }
        }
#endif
    }
}
