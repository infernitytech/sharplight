// f16 GEMM written in CUDA C++ for the CUDA provider (DeviceFeatures.NativeGemmF16, compute capability 8.0 and later):
// y[t, n] = sum_k x[t, k] * W[n, k] with f16 activations and weights (the operands of the library GEMM: the generated GEMMs' f16
// copy of x and bf16 weights stored as f16), f32 accumulation and output. Compiled by NVRTC from this file: cp.async copies into
// a ring of 64-value K steps (128-byte rows, XOR swizzle) in dynamic shared memory, ldmatrix and mma.sync.m16n8k16.
//
// Tiles (H_CFG): 0 = 128 tokens x 256 weight rows, 2 x 4 warps of 64 x 64 outputs, two stages (96 KB); 1 = 128 x 128, 2 x 2 warps
// of 64 x 64, three stages (96 KB), for grids that the wide tile would fill in few waves; 3 = 64 x 256, 2 x 4 warps of 32 x 64, two
// stages (80 KB), for batches whose last 128-row token tile would be mostly empty (benchmarks.md section 102); 4 = 64 x 128, 2 x 2 warps of
// 32 x 64, four stages (96 KB; #2887: narrow or short products whose larger tiles fill few SMs, e.g. [2048 -> 512] at 1,000 rows; H_C4BM,
// H_C4BN, H_C4STAGES change it for bench/s2887's sweeps); 2 = the decode form for batches of at
// most 64 rows: 64 tokens x H_DBN (default 64) weight rows, 2 x (H_DBN / 16) warps of 32 x 16 outputs, four stages, no K split (one
// launch where the generated GEMMs split K and reduce). Blocks are rasterized in groups of H_GROUP token tiles that walk all weight
// tiles, so a group's activations stay in L2 while the weights stream through.
//
// DUAL: two weight matrices of the same shape (w, w2; gate and up) share x; the B tile's 8-row groups alternate between them, each
// thread holds both results of an output and stores H_EPI2(a, b) (the generated epilogue); a block covers half its weight rows of
// outputs.
//
// H_MIX (2, 4 or 8; single matrix, prompt tiles, #2819): the stream mix of gated hyper-connections in the store. w holds H_MIX
// stream blocks of N rows each ([H_MIX N, K], stream-major: row s N + n is stream s's output n); the B tile's 8-row groups cycle through
// the streams (with H_TMA: H_MIX boxes of H_BOUT = H_BN / H_MIX rows, box s from row s N + n0), so each thread holds all H_MIX products of
// its output columns and stores H_MIX_EPI2(m0, m1, t, n) (the lowering's source, a float2: m0 / m1 the H_MIX products of columns n / n + 1,
// n even, after H_XRS), reading
// H_EPI_ARGS (0-3) f32 tensors e0 .. e2: one [T, N] output instead of the [T, H_MIX N] product the mix's own launch read back.
//
// MULTI (2 or 3, not with DUAL): the multi-output form over the concatenated rows of two or three matrices of one K (q / k / v),
// each with its own output (dense rows of its width) and, with H_BIAS, its own bias: rows [0, MULTI_O1) are w's into y, [MULTI_O1,
// MULTI_O2) w_1's into y_1, the rest w_2's into y_2. A block's weight tile lies in one matrix (MULTI_O1, MULTI_O2 multiples of the
// tile's weight rows), and each output sums its K steps in the order of the matrix's own launch.
//
// H_BIAS (single matrix): the store adds bias[n] (a projection's bias row). H_RES (single matrix, #1149): the store adds res[t, n]
// (rows of Y_STRIDE, the residual stream a following row norm reads): y = res + product, one round-to-nearest f32 add (no
// contraction), the Add the row norm's group computed before; y may be res (in place). RES16_IN / RES16_OUT (with H_RES, #1483: a bf16
// residual stream): at steps of that many rows or more (1: every step, no runtime test; 0: never) res is read / y is written as bf16 words
// (element (t, n) as 16-bit word t Y_STRIDE + n of the buffer, rounded to nearest even after the add), the planes the row norm and the
// next residual store read so (RowNormKernelSource.Bf16Inputs). y and res never overlap with different widths. H_XRS: x is a row-ranged f16 copy whose scale words
// start at byte H_XRS of x (common.slang, f16_range_scale); the store multiplies each row's products by the inverse of its scale
// (before the bias; exact: a power of two), as the unscale launch (and the Add) would.
//
// H_EPI1 (single matrix, #1691): the store applies the generated elementwise group H_EPI1(v, t, n) (the lowering's source, after H_XRS;
// bias + GELU of an encoder's up projection, bias + residual of its down projection) reading H_EPI_ARGS (0-3) f32 tensors e0 .. e2
// (each a scalar, a row over the outputs or rows of the output's shape; the source indexes them with t and n).
//
// H_EPI_F16 (with H_EPI1, #1708): the store also writes the group's output as the f16 copy y16 (rows of Y_STRIDE halves, rounded to nearest
// even) that the next f16 tensor-core GEMM reads (an encoder's down projection after its up projection's bias + GELU), instead of that
// GEMM's to_f16_ranged launch reading the f32 rows back. With H_EPI_F16_RANGE the copy is row-ranged (common.slang, f16_range_scale)
// and written unscaled: rows with a value of 2^15 or more raise rflags[t] to the bits of their largest magnitude (atomic max), and
// f16_range_fixup (FIXUP_FROM_HALF) completes them after this launch. H_EPI_F16 2 (every reader takes the copy): y keeps only the
// values whose f16 reaches 2^15 (those the fixup reads), the other f32 stores are left out. H_EPI_F16_FIX (with H_DKS, #2362): that
// fix-up runs at the end of this launch instead: the tiles' last blocks count their finished stores in flags[H_EPI_F16_FIX] and the
// last of them completes the flagged rows and writes every row's scale word (byte H_EPI_F16_FIX_RS of y16).
//
// Y16_MIN (#1301; prompt tiles, not with DUAL or H_RES): at steps of Y16_MIN rows or more, y is stored as bf16 (rounded to nearest
// even, after H_XRS and H_BIAS) in the first half of its bytes, element (t, c) as 16-bit word t N + c (Y_STRIDE == N; MULTI: the
// member's width), for the fused row norm that loads it so (RowNormKernelSource.Bf16Inputs; gemm_fp8_native.cu's Y16_MIN). 0: never,
// 1: at every step (no runtime test; the lowering sets it when no step the launch serves has fewer rows). MULTI: Y16_MIN is member 0's
// (y), Y16_MIN_1 member 1's (y_1), Y16_MIN_2 member 2's (y_2). The quad of lanes holding a row's two 8-column fragments trades column
// pairs, so each lane stores 4 adjacent values as one 8-byte word (a row's 32 bytes one full sector). Requires even fragment counts
// (every configuration) and widths that are multiples of 4.
//
// H_KADD (prompt tiles, #1358): every MMA multiplies into zeroed registers and its 16-value sums are added to the accumulators by f32
// adds (round to nearest), so the error no longer grows with K: against exact sums 4-7e-9 rms instead of 0.8-3.2e-7 over K = 2,048
// to 17,408 (a whole K in one MMA accumulator), at 3-9 % of the GEMM's time on the RTX 4090 (benchmarks/1358.md). Off by default:
// the drift is far below the f16 rounding of the activations, and model outputs do not change beyond rounding (Llama-3.2-1B PPL).
// The stream-K chain still sums every output in the tile walk's order.
//
// H_KCHUNK (decode form; the narrow form of prompt batches, #1349): the tensor cores' f32 accumulator sums only H_KCHUNK K steps
// (64 values each) before its values are added to f32 totals (round to nearest). The MMA's accumulation does not round to nearest,
// so one accumulator over a long K drifts (a [2048 -> 128] router: 7x the rms error of gemm_cm2's split-K against exact sums); with
// chunks of 4 the error is split-K's, and where split-K's K ranges are whole chunks the results are its results bit for bit.
//
// H_DKS (decode form, #1960): a K split of the decode form for products whose weight tiles fill few SMs (Gemma 4's per-layer-input
// gate [2560 -> 256]: 8 tiles of 32 rows). Block z of the grid (gridDim.z == H_DKS) multiplies the K steps [z nk / H_DKS,
// (z + 1) nk / H_DKS) of its tile (H_KCHUNK chunks still count from K step 0) and leaves its accumulators in its slot of part (one
// slot of H_BM x H_BN floats per block of the tile, in the threads' register order), then counts itself in flags[tile] (zero before
// the launch); the last block of the tile resets the count, adds the tile's slots in slice order, ((0 + s0) + s1) + ... (as
// splitk_reduce adds the generated GEMM's partials), and runs the store (H_XRS, H_BIAS, H_EPI1, H_EPI_F16) on the totals: one launch
// where the generated GEMMs launch the split GEMM, its reduction and, without a store epilogue, the row-scale undo.
//
// A token tile past the last row (the last tile of a batch that is not a multiple of H_BM rows) runs a partial main loop: a warp
// multiplies only its 16-row fragments that hold rows of the batch, and no block copies x rows past the last such fragment. The
// block still streams its whole weight tile, but its MMAs (what a full tile's time is) shrink with its rows, so a batch a few rows
// past a tile boundary no longer pays a whole tile of tensor work (benchmarks.md section 102). Full tiles run the loop unchanged.
//
// H_SK (prompt tiles, H_CFG 0, 1, 3 or 4): stream-K for batches whose tiles do not fill whole waves of the gridDim.x blocks (a 1-D grid,
// at most one block per SM), as gemm_fp8_tma.cu's F8N_SK: the tiles past the last full wave but one (all of them below two waves)
// share their K steps evenly, one range per block after its tiles of the full waves; a range that starts inside a tile leaves its
// partial sums (part: one slot of H_BM x H_BN floats per block, in the threads' register order) and raises its flag (flags[blockIdx.x]);
// the block holding the tile's first K step adds the following blocks' partial sums in block order, clears their flags and stores:
// the same results run to run, a different rounding than the tile-by-tile grid. With at least gridDim.x shared tiles (chain) a tile
// is cut at most once and its first K steps come first: a block multiplies the head of the tile its range ends in before its whole
// tiles and leaves the accumulators, and finishes the tile its range starts in last from the previous block's accumulators, so
// every output sums its K steps in the grid's order: the same results bit for bit.
// The decode form (H_CFG 2, batches of at most 64 rows: one token tile) takes the same walk (#2847; not with H_KCHUNK or H_DKS) for
// weight tiles a few past a whole number of waves of one block per SM (Qwen4-35B-A3B's GDN in_proj: 193 tiles on 188 SMs, where five
// SMs streamed two tiles each): its blocks keep one cp.async ring across their segments (the next segment's first K steps load under
// the current one's last products and store), and every tile is cut at most once (chain), so the results are the grid's bit for bit.
//
// H_TMA (prompt tiles; DeviceFeatures.TensorCopies, compute capability 9.0 and later; benchmarks.md section 270): the stages are filled by
// the copy engine (one thread issues a 128-byte swizzled tensor copy per operand and stage, full barriers count its bytes) instead of
// cp.async copies of every thread, and gridDim.x persistent blocks (a 1-D grid, at most one per SM; H_SK: its walk) keep the ring running
// across their tiles, so a tile's first stages load under the previous tile's last products and stores. A stage is refilled as
// soon as every warp has loaded its last fragments from it (the block barrier sits after the last ldmatrix of a K step, not after
// its MMAs). The products and the order of every sum are those of the form without it: the same results bit for bit. The tensor maps
// (CUtensorMap, "sharplight-tensormaps") follow the row count in the parameters: mx over x [rows][2 K bytes] with boxes of H_BM rows, mw (mw2,
// mw_1, mw_2) over each weight matrix with boxes of H_BOUT rows (DUAL: the B tile holds H_BN / 2 rows of w, then those of w2); rows
// past a matrix's end are filled with zeros, and their outputs are never stored.
//
// H_CB (prompt tiles without H_TMA, #1321): the weights are additive codebook (AQLM 1x16) products decoded while the weight tile is
// staged: w (w2, w_1, w_2) point to each matrix's 2-byte codes ([rows, K / 8], one per 8 weights), cb_books (cb_books2, ...) to its
// codebook ([CB_S, 8] f16, or bf16 with CB_BF16) and cb_scales to its per-row scales (CB_SCALE 0 f32, 1 f16, 2 bf16). Each thread
// owns one weight row of the tile (H_BN == H_THREADS): during K step kb it loads the codes of step kb + H_STAGES and the codebook
// rows of step kb + H_STAGES - 1 (whose codes arrived a step ago), and after the step's products it writes the decoded f16 values
// into that step's stage. The values are codebook.slang's codebook_decode's (0 + entry, times the scale rounded to the codebook type,
// bf16 products rounded to bf16, then to f16 to nearest even), so the products are those of the GEMM on the decoded panel bit for bit.
//
// Specialization macros: K, N (all rows with MULTI; outputs with H_MIX), Y_STRIDE, H_CFG, H_DBN (H_CFG 2), DUAL, H_EPI2 (DUAL), H_MIX, H_MIX_EPI2, MULTI, MULTI_O1,
// MULTI_O2, H_BIAS, H_RES, H_EPI1, H_EPI_ARGS, H_XRS, H_SK, H_DKS, H_TMA, H_KCHUNK, H_KADD, Y16_MIN (Y16_MIN_1, Y16_MIN_2), H_CB (CB_S, CB_BF16, CB_SCALE). Requires K % 64 == 0, 16-byte aligned operands and an even Y_STRIDE (MULTI: even widths). Grid:
// x = token tiles, y = weight tiles (H_DKS: z = K slices).
#ifndef DUAL
#define DUAL 0
#endif
#ifndef H_CFG
#define H_CFG 0
#endif
#ifndef H_BIAS
#define H_BIAS 0
#endif
#ifndef H_RES
#define H_RES 0
#endif
#ifndef RES16_IN
#define RES16_IN 0
#endif
#ifndef RES16_OUT
#define RES16_OUT 0
#endif
#if (RES16_IN || RES16_OUT) && !H_RES
#error "gemm_f16_native: RES16_IN / RES16_OUT without H_RES"
#endif
#ifndef H_EPI_ARGS
#define H_EPI_ARGS 0
#endif
#ifndef H_PARTIAL
#define H_PARTIAL 1
#endif
#ifndef MULTI
#define MULTI 0
#endif
#ifndef H_SK
#define H_SK 0
#endif
#ifndef H_TMA
#define H_TMA 0
#endif
#ifndef H_KCHUNK
#define H_KCHUNK 0
#endif
#ifndef H_KADD
#define H_KADD 0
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
#define H_Y16 (Y16_MIN || Y16_MIN_1 || Y16_MIN_2)
#if H_Y16 && (DUAL || H_RES || H_CFG == 2)
#error "gemm_f16_native: Y16_MIN with DUAL, H_RES or the decode form"
#endif
#if (Y16_MIN_1 && MULTI < 2) || (Y16_MIN_2 && MULTI < 3)
#error "gemm_f16_native: Y16_MIN_1 / Y16_MIN_2 without that member"
#endif
#if H_KCHUNK && H_CFG != 2
#error "gemm_f16_native: H_KCHUNK is for the decode form"
#endif
#if H_KADD && H_KCHUNK
#error "gemm_f16_native: H_KADD with H_KCHUNK"
#endif
#if H_TMA && H_CFG == 2
#error "gemm_f16_native: H_TMA with the decode form"
#endif
#if H_SK && H_CFG == 2 && (H_KCHUNK || H_DKS > 1)
#error "gemm_f16_native: H_SK in the decode form with H_KCHUNK or H_DKS"
#endif
// Stream-K in the decode form (#2847): one token tile, one ring across the walk's segments.
#define H_DSK (H_SK && H_CFG == 2)
#ifndef H_DKS
#define H_DKS 1
#endif
#if H_DKS > 1 && (H_CFG != 2 || DUAL || MULTI || H_RES)
#error "gemm_f16_native: H_DKS is for the decode form of single matrices without a residual"
#endif
#ifndef H_CB
#define H_CB 0
#endif
#if H_CB && (H_TMA || H_CFG == 2)
#error "gemm_f16_native: H_CB with tensor copies or the decode form"
#endif
#if H_BIAS && DUAL
#error "the bias epilogue is for single matrices"
#endif
#if MULTI && DUAL
#error "gemm_f16_native: MULTI with DUAL"
#endif
#if H_RES && (DUAL || MULTI || H_BIAS)
#error "gemm_f16_native: H_RES is for single matrices without a bias"
#endif
#if defined(H_EPI1) && (DUAL || MULTI || H_BIAS || H_RES || H_Y16)
#error "gemm_f16_native: H_EPI1 is for single matrices without a bias, residual or bf16 store"
#endif
#ifndef H_EPI_F16
#define H_EPI_F16 0
#endif
#ifndef H_MIX
#define H_MIX 0
#endif
#if H_MIX && (DUAL || MULTI || H_BIAS || H_RES || H_Y16 || defined(H_EPI1) || H_EPI_F16 || H_CB || H_CFG == 2 || H_DKS > 1 || !defined(H_MIX_EPI2))
#error "gemm_f16_native: H_MIX is for single matrices of the prompt tiles with H_MIX_EPI2 and no other store"
#endif
#if H_EPI_F16 && !defined(H_EPI1)
#error "gemm_f16_native: H_EPI_F16 is for H_EPI1"
#endif
#if defined(H_EPI_F16_FIX) && (H_DKS < 2 || !H_EPI_F16 || !defined(H_EPI_F16_RANGE))
#error "gemm_f16_native: H_EPI_F16_FIX is for the K split's ranged f16 copy"
#endif
#if H_CFG == 0
#define H_BM 128
#define H_BN 256
#define H_WN 4
#define H_STAGES 2
#elif H_CFG == 1
#define H_BM 128
#define H_BN 128
#define H_WN 2
#define H_STAGES 3
#elif H_CFG == 3
#define H_BM 64
#define H_BN 256
#define H_WN 4
#define H_STAGES 2
#elif H_CFG == 4
#ifndef H_C4BM
#define H_C4BM 64
#endif
#ifndef H_C4BN
#define H_C4BN 128
#endif
#ifndef H_C4STAGES
#define H_C4STAGES 4
#endif
#define H_BM H_C4BM
#define H_BN H_C4BN
#define H_WN 2
#define H_STAGES H_C4STAGES
#else
#ifndef H_DBN
#define H_DBN 64
#endif
#define H_BM 64
#define H_BN H_DBN
#define H_WN (H_DBN / 16)
#define H_STAGES 4
#endif
#define H_WM 2
#define H_GROUP 16
#define H_THREADS (H_WM * H_WN * 32)
#define H_TM (H_BM / H_WM)
#define H_TN (H_BN / H_WN)
#define H_FM (H_TM / 16)
#define H_FN (H_TN / 8)
#define H_STAGE_BYTES ((H_BM + H_BN) * 128)
#define H_RS ((unsigned long long)K * 2)
#if DUAL
#define H_BOUT (H_BN / 2)
#elif H_MIX
#define H_BOUT (H_BN / H_MIX)
#if H_FN % H_MIX != 0
#error "gemm_f16_native: H_MIX must divide a warp's 8-column fragments"
#endif
#else
#define H_BOUT H_BN
#endif

typedef unsigned int h_u32;
typedef unsigned long long h_u64;

// A compile-time flag passed to the main loop (full or partial token tile).
template <bool B>
struct h_flag
{
    static constexpr bool value = B;
};

#if H_TMA
struct __align__(64) HTensorMap
{
    h_u64 opaque[16];
};
#endif

struct HParams
{
    const unsigned char* x;
    const unsigned char* w;
#if DUAL
    const unsigned char* w2;
#endif
    float* y;
#if H_BIAS
    const float* bias;
#endif
#if H_RES
    const float* res;
#endif
#if H_EPI_ARGS > 0
    const float* e0;
#endif
#if H_EPI_ARGS > 1
    const float* e1;
#endif
#if H_EPI_ARGS > 2
    const float* e2;
#endif
#if H_EPI_F16
    unsigned short* y16;
#ifdef H_EPI_F16_RANGE
    h_u32* rflags;
#endif
#endif
#if MULTI
    const unsigned char* w_1;
#if MULTI > 2
    const unsigned char* w_2;
#endif
    float* y_1;
#if MULTI > 2
    float* y_2;
#endif
#if H_BIAS
    const float* bias_1;
#if MULTI > 2
    const float* bias_2;
#endif
#endif
#endif
#if H_CB
    const unsigned short* cb_books;
    const unsigned char* cb_scales;
#if DUAL
    const unsigned short* cb_books2;
    const unsigned char* cb_scales2;
#endif
#if MULTI
    const unsigned short* cb_books_1;
    const unsigned char* cb_scales_1;
#if MULTI > 2
    const unsigned short* cb_books_2;
    const unsigned char* cb_scales_2;
#endif
#endif
#endif
#if H_SK || H_DKS > 1
    float* part;
    h_u32* flags;
#endif
    h_u32 T;
#if H_TMA
    HTensorMap mx;
    HTensorMap mw;
#if DUAL
    HTensorMap mw2;
#endif
#if MULTI
    HTensorMap mw_1;
#if MULTI > 2
    HTensorMap mw_2;
#endif
#endif
#endif
};

// The matrix a block's weight tile lies in (MULTI: its member's), with that member's output, bias, row count and first row.
struct HMember
{
    const unsigned char* w;
    float* y;
#if H_BIAS
    const float* bias;
#endif
    h_u32 rows;
#if H_Y16
    // The member's Y16_MIN (0: f32 store).
    h_u32 y16;
#endif
#if H_CB
    // The member's codebook and scales (H_CB; w holds its codes).
    const unsigned short* books;
    const unsigned char* scales;
#endif
};

static __device__ __forceinline__ void h_cp16(h_u32 dst, const void* src)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}

// h_cp16 of x row t of a T-row batch: rows past the batch (t >= T, inside the last 16-row fragment that holds rows of the batch)
// are zero-filled instead of copying row T - 1 again (#2847: up to 15 threads of a warp copying the same 16 bytes cost a decode
// GEMM of 33 or 17 rows 20-40 % over 32 or 16 rows). Their products are never stored.
static __device__ __forceinline__ void h_cp16_row(h_u32 dst, const unsigned char* x, h_u32 t, h_u32 T, h_u32 offset)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(x + (h_u64)min(t, T - 1) * H_RS + offset),
        "r"(t < T ? 16 : 0));
}

#if H_TMA
static __device__ __forceinline__ void h_bar_wait(h_u32 bar, h_u32 parity)
{
    asm volatile("{\n .reg .pred p;\n H_WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra H_WAIT_%=;\n}\n"
                 :: "r"(bar), "r"(parity) : "memory");
}

// Destination space of the tensor copies: the block's own shared memory (PTX 8.6, CUDA 12.8; see gemm_fp8_tma.cu F8N_DST).
#if __CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8)
#define H_DST "shared::cta"
#else
#define H_DST "shared::cluster"
#endif

static __device__ __forceinline__ void h_tma2(h_u32 dst, const HTensorMap* map, int c0, int c1, h_u32 bar)
{
    asm volatile("cp.async.bulk.tensor.2d." H_DST ".global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                 :: "r"(dst), "l"((h_u64)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
#endif

static __device__ __forceinline__ void h_ldsm4(h_u32 addr, h_u32& r0, h_u32& r1, h_u32& r2, h_u32& r3)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

static __device__ __forceinline__ void h_mma(float* c, const h_u32* a, h_u32 b0, h_u32 b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Predicated global stores (live: store, else nothing; #1274, #1636): the epilogue writes through these instead of branching on each lane's
// row, so ptxas has no per-lane branch to sink the accumulators' last mma.sync into (docs/notes/cuda.md, "Never branch on a per-lane
// condition ..."). st2: two f32 (8-byte aligned), st1: one f32, stw2: two 32-bit words (8-byte aligned), sth: one 16-bit value.
static __device__ __forceinline__ void h_st2(float* a, float v0, float v1, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %3, 0;\n @q st.global.v2.f32 [%0], {%1, %2};\n}\n"
                 :: "l"(a), "f"(v0), "f"(v1), "r"((h_u32)live) : "memory");
}

static __device__ __forceinline__ void h_st1(float* a, float v, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q st.global.f32 [%0], %1;\n}\n" :: "l"(a), "f"(v), "r"((h_u32)live) : "memory");
}

#if RES16_OUT
static __device__ __forceinline__ void h_stw1(void* a, h_u32 w, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q st.global.b32 [%0], %1;\n}\n" :: "l"(a), "r"(w), "r"((h_u32)live) : "memory");
}
#endif

#if H_Y16 || H_EPI_F16 || RES16_OUT
static __device__ __forceinline__ void h_stw2(void* a, h_u32 w0, h_u32 w1, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %3, 0;\n @q st.global.v2.b32 [%0], {%1, %2};\n}\n"
                 :: "l"(a), "r"(w0), "r"(w1), "r"((h_u32)live) : "memory");
}

static __device__ __forceinline__ void h_sth(unsigned short* a, h_u32 v, bool live)
{
    asm volatile("{\n .reg .pred q;\n .reg .b16 h;\n setp.ne.u32 q, %2, 0;\n cvt.u16.u32 h, %1;\n @q st.global.b16 [%0], h;\n}\n"
                 :: "l"(a), "r"(v), "r"((h_u32)live) : "memory");
}
#endif

#if H_Y16 || RES16_OUT
// f32 -> bf16, rounded to nearest even (PTX: NVRTC compiles this file without the fp16 headers).
static __device__ __forceinline__ h_u32 h_f2bf(float x)
{
    unsigned short r;
    asm("{ .reg .b16 t; cvt.rn.bf16.f32 t, %1; mov.b16 %0, t; }" : "=h"(r) : "f"(x));
    return r;
}
#endif

#if H_EPI_F16
// f32 -> f16, rounded to nearest even (PTX, as h_f2bf).
static __device__ __forceinline__ h_u32 h_f2h(float x)
{
    unsigned short r;
    asm("{ .reg .b16 t; cvt.rn.f16.f32 t, %1; mov.b16 %0, t; }" : "=h"(r) : "f"(x));
    return r;
}

#ifdef H_EPI_F16_FIX
// f16 -> f32 (exact).
static __device__ __forceinline__ float h_h2f(unsigned short x)
{
    float r;
    asm("{ cvt.f32.f16 %0, %1; }" : "=f"(r) : "h"(x));
    return r;
}
#endif

// Predicated atomic max (no per-lane branch: h_st2).
static __device__ __forceinline__ void h_redmax(h_u32* a, h_u32 v, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q red.global.max.u32 [%0], %1;\n}\n" :: "l"(a), "r"(v), "r"((h_u32)live) : "memory");
}
#endif

// Byte offset of 16-byte chunk c of row r in a stage tile of 128-byte rows (chunk c ^ (r % 8)).
static __device__ __forceinline__ h_u32 h_swz(h_u32 r, h_u32 c)
{
    return r * 128u + ((c ^ (r & 7u)) << 4);
}

// Weight row of B tile row r (rows past the matrix's are clamped: their outputs are never stored).
static __device__ __forceinline__ const unsigned char* h_wrow(const HParams& p, const HMember& m, h_u32 n0, h_u32 r)
{
#if DUAL
    const unsigned char* w = ((r >> 3) & 1) ? p.w2 : p.w;
    h_u32 n = min(n0 + (r >> 4) * 8 + (r & 7), m.rows - 1);
#elif H_MIX
    // 8-row group g of the tile: stream g % H_MIX, outputs n0 + (g / H_MIX) 8 ..; stream s's rows start at row s N.
    const h_u32 g = r >> 3;
    const unsigned char* w = m.w + (h_u64)(g % H_MIX) * N * H_RS;
    h_u32 n = min(n0 + (g / H_MIX) * 8 + (r & 7), m.rows - 1);
#else
    const unsigned char* w = m.w;
    h_u32 n = min(n0 + r, m.rows - 1);
#endif
    return w + (h_u64)n * H_RS;
}

#if H_CB
#if H_BN != H_THREADS
#error "gemm_f16_native: H_CB needs one weight row per thread"
#endif
#ifndef CB_S
#define CB_S 65536
#endif
#ifndef CB_BF16
#define CB_BF16 0
#endif
#ifndef CB_SCALE
#define CB_SCALE 0
#endif

// Codebook value h as f32 (codebook.slang's cb_book).
static __device__ __forceinline__ float h_cb_book(h_u32 h)
{
#if CB_BF16
    return __uint_as_float(h << 16);
#else
    float f;
    asm("{ .reg .b16 t; cvt.u16.u32 t, %1; cvt.f32.f16 %0, t; }" : "=f"(f) : "r"(h));
    return f;
#endif
}

// v rounded to the codebook type, ties to even, by its bits (codebook.slang's cb_round).
static __device__ __forceinline__ float h_cb_round(float v)
{
    const h_u32 bits = __float_as_uint(v);
#if CB_BF16
    return __uint_as_float((bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u);
#else
    return fabsf(v) < 6.103515625e-5f ? rintf(v * 16777216.0f) / 16777216.0f : __uint_as_float((bits + 0x0FFFu + ((bits >> 13) & 1u)) & 0xFFFFE000u);
#endif
}

// f32 -> f16 bits, rounded to nearest even.
static __device__ __forceinline__ h_u32 h_cb_half(float x)
{
    unsigned short r;
    asm("{ .reg .b16 t; cvt.rn.f16.f32 t, %1; mov.b16 %0, t; }" : "=h"(r) : "f"(x));
    return r;
}

// One decoded weight as codebook_decode stores it: (0 + entry) times the rounded scale (bf16 codebooks: rounded to bf16), as f16.
static __device__ __forceinline__ h_u32 h_cb_value(h_u32 h, float scale)
{
    float sum = 0.0f;
    sum += h_cb_book(h);
#if CB_BF16
    return h_cb_half(h_cb_round(__fmul_rn(sum, scale)));
#else
    return h_cb_half(__fmul_rn(sum, scale));
#endif
}

// The rounded scale of weight row n (codebook.slang's cb_scale).
static __device__ __forceinline__ float h_cb_scale(const unsigned char* scales, h_u32 n)
{
#if CB_SCALE == 0
    const float s = ((const float*)scales)[n];
#elif CB_SCALE == 1
    float s;
    asm("{ .reg .b16 t; ld.global.nc.b16 t, [%1]; cvt.f32.f16 %0, t; }" : "=f"(s) : "l"(scales + 2ull * n));
#else
    const float s = __uint_as_float((h_u32)((const unsigned short*)scales)[n] << 16);
#endif
    return h_cb_round(s);
}
#endif

// The member of weight row n0 (a tile's first), and n0 made relative to it.
static __device__ __forceinline__ HMember h_member(const HParams& p, h_u32& n0)
{
#if H_BIAS
    HMember m = { p.w, p.y, p.bias, (h_u32)N };
#else
    HMember m = { p.w, p.y, (h_u32)N };
#endif
#if H_Y16
    m.y16 = Y16_MIN;
#endif
#if H_CB
    m.books = p.cb_books;
    m.scales = p.cb_scales;
#endif
#if MULTI
    m.rows = MULTI_O1;
    if (n0 >= MULTI_O1)
    {
#if MULTI > 2
        const bool third = n0 >= MULTI_O2;
        m.w = third ? p.w_2 : p.w_1;
        m.y = third ? p.y_2 : p.y_1;
#if H_BIAS
        m.bias = third ? p.bias_2 : p.bias_1;
#endif
        m.rows = third ? N - MULTI_O2 : MULTI_O2 - MULTI_O1;
        n0 -= third ? MULTI_O2 : MULTI_O1;
#if H_CB
        m.books = third ? p.cb_books_2 : p.cb_books_1;
        m.scales = third ? p.cb_scales_2 : p.cb_scales_1;
#endif
#if H_Y16
        m.y16 = third ? Y16_MIN_2 : Y16_MIN_1;
#endif
#else
        m.w = p.w_1;
        m.y = p.y_1;
#if H_BIAS
        m.bias = p.bias_1;
#endif
        m.rows = N - MULTI_O1;
        n0 -= MULTI_O1;
#if H_CB
        m.books = p.cb_books_1;
        m.scales = p.cb_scales_1;
#endif
#if H_Y16
        m.y16 = Y16_MIN_1;
#endif
#endif
    }
#endif
    return m;
}

#if H_SK
// The stream-K walk of a block: dpTiles tiles in full waves (tile blockIdx.x + v gridDim.x for v < dpTiles / gridDim.x), then the
// K steps [begin, end) of the remaining tiles (global K-step indices tile * nk + kb); with chain (at least gridDim.x shared tiles),
// head first: [head, end), the whole tiles [tail, head), then [begin, tail) (gemm_fp8_tma.cu's F8nWalk).
struct HWalk
{
    h_u32 dpIters;
    h_u32 begin;
    h_u32 end;
    h_u32 skTiles;
    h_u32 dpTiles;
};

// Chain: at least gridDim.x shared tiles. Its head [h_head, end) (empty when the range ends on a tile) and tail [begin, h_tail)
// (empty when the range starts on one).
static __device__ __forceinline__ bool h_chain(const HWalk& w)
{
    return w.skTiles >= gridDim.x;
}

static __device__ __forceinline__ h_u32 h_head(const HWalk& w)
{
    return w.end / (K / 64) * (K / 64);
}

static __device__ __forceinline__ h_u32 h_tail(const HWalk& w)
{
    return (w.begin + K / 64 - 1) / (K / 64) * (K / 64);
}

// Start of block b's stream-K range (global K-step index).
static __device__ __forceinline__ h_u32 h_sk_begin(h_u32 b, h_u32 dpTiles, h_u32 skTiles, h_u32 nk)
{
    return dpTiles * nk + (h_u32)((h_u64)skTiles * nk * b / gridDim.x);
}

// The grid's tile of the walk's tile index: the full waves' tiles in the rasterized order, the shared tiles token tile by token tile.
// With gridDim.x a multiple of the token tiles (at most H_GROUP: the raster then walks each weight tile's token tiles in turn) the
// shared tiles are whole weight tiles; ordered token tile by token tile, the blocks that read the same weight tile's K step for
// different token tiles, gridDim.x / tilesX apart, read it at the same step, so it is fetched once.
static __device__ __forceinline__ h_u32 h_walk_tile(const HWalk& w, h_u32 tile, h_u32 tilesX)
{
    if (tile < w.dpTiles || tilesX > H_GROUP || gridDim.x % tilesX != 0)
    {
        return tile;
    }

    const h_u32 s = tile - w.dpTiles, columns = w.skTiles / tilesX;
    return (w.dpTiles / tilesX + s % columns) * tilesX + s / columns;
}

static __device__ __forceinline__ HWalk h_walk(h_u32 tiles, h_u32 nk)
{
    HWalk w;
    w.dpTiles = tiles >= 2 * gridDim.x ? (tiles / gridDim.x - 1) * gridDim.x : 0;
    w.skTiles = tiles - w.dpTiles;
    w.dpIters = w.dpTiles / gridDim.x * nk;
    w.begin = h_sk_begin(blockIdx.x, w.dpTiles, w.skTiles, nk);
    w.end = h_sk_begin(blockIdx.x + 1, w.dpTiles, w.skTiles, nk);
    return w;
}

// Global K-step index of the block's step m past its full-wave tiles (chain: head, whole tiles, tail).
static __device__ __forceinline__ h_u32 h_walk_global(const HWalk& w, h_u32 m)
{
    if (!h_chain(w))
    {
        return w.begin + m;
    }

    const h_u32 head = h_head(w), tail = h_tail(w), headLength = w.end - head, middle = head - tail;
    return m < headLength ? head + m : m < headLength + middle ? tail + (m - headLength) : w.begin + (m - headLength - middle);
}
#endif

// One opening brace for both forms: the translator puts the wait for the previous launch after the entry's first brace
// (NvrtcTranslator.WaitForPrevious), so a second one under #else would leave that form without it. That instruction's name must not
// appear in this file either: the translator takes a source that has it for one that waits itself.
#if H_TMA
#define H_PARAM const __grid_constant__ HParams
#define H_SMEM_ALIGN 1024
#else
#define H_PARAM HParams
#define H_SMEM_ALIGN 128
#endif

extern "C" __global__ void __launch_bounds__(H_THREADS, H_CFG == 2 ? 2 : 1) gemm_f16_native(H_PARAM p)
{
    extern __shared__ __align__(H_SMEM_ALIGN) unsigned char smem[];
    const h_u32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const h_u32 wm = warp / H_WN, wn = warp % H_WN;
    const h_u32 nk = K / 64;
#if H_SK
    // Tiles of the grid the tile-by-tile form would launch, rasterized the same way; a segment is a tile's K steps [kbBegin, kbEnd).
    const h_u32 tilesX = (p.T + H_BM - 1) / H_BM, tilesY = (N + H_BOUT - 1) / H_BOUT;
    const HWalk walk = h_walk(tilesX * tilesY, nk);
    const h_u32 total = walk.dpIters + (walk.end - walk.begin);
#elif H_TMA
    const h_u32 tilesX = (p.T + H_BM - 1) / H_BM, tilesY = (N + H_BOUT - 1) / H_BOUT, tiles = tilesX * tilesY;
    const h_u32 total = (blockIdx.x < tiles ? (tiles - blockIdx.x + gridDim.x - 1) / gridDim.x : 0) * nk;
#endif
#if H_TMA
    const h_u32 ring = (h_u32)__cvta_generic_to_shared(smem), bars = ring + H_STAGES * H_STAGE_BYTES;
    if (tid == 0)
    {
        for (int s = 0; s < H_STAGES; s++)
        {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bars + s * 8), "r"(1));
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    // Thread 0: the copies of the block's ring step (its tile's origin is kept until the tile changes).
    h_u32 copyTile = ~0u, copyT0 = 0, copyN0 = 0, copyMember = 0;
    auto issue = [&](h_u32 ringStep) {
#if H_SK
        h_u32 id, kb;
        if (ringStep < walk.dpIters)
        {
            id = blockIdx.x + ringStep / nk * gridDim.x;
            kb = ringStep % nk;
        }
        else
        {
            const h_u32 g = h_walk_global(walk, ringStep - walk.dpIters);
            id = g / nk;
            kb = g % nk;
        }
#else
        const h_u32 id = blockIdx.x + ringStep / nk * gridDim.x, kb = ringStep % nk;
#endif
        if (id != copyTile)
        {
            copyTile = id;
#if H_SK
            const h_u32 t = h_walk_tile(walk, id, tilesX);
#else
            const h_u32 t = id;
#endif
            const h_u32 groupBlocks = H_GROUP * tilesY, first = t / groupBlocks * H_GROUP, groupRows = min(tilesX - first, (h_u32)H_GROUP);
            copyT0 = (first + t % groupBlocks % groupRows) * H_BM;
            copyN0 = t % groupBlocks / groupRows * H_BOUT;
#if MULTI
            copyMember = copyN0 < MULTI_O1 ? 0 : 1;
            copyN0 -= copyMember ? MULTI_O1 : 0;
#if MULTI > 2
            if (copyMember && copyN0 >= MULTI_O2 - MULTI_O1)
            {
                copyMember = 2;
                copyN0 -= MULTI_O2 - MULTI_O1;
            }
#endif
#endif
        }

        const h_u32 s = ringStep % H_STAGES, dst = ring + s * H_STAGE_BYTES, bar = bars + s * 8;
        asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(H_STAGE_BYTES) : "memory");
        h_tma2(dst, &p.mx, kb * 128, copyT0, bar);
        const HTensorMap* map = &p.mw;
#if MULTI
        map = copyMember == 0 ? map : &p.mw_1;
#if MULTI > 2
        map = copyMember == 2 ? &p.mw_2 : map;
#endif
#endif
        h_tma2(dst + H_BM * 128, map, kb * 128, copyN0, bar);
#if DUAL
        h_tma2(dst + (H_BM + H_BOUT) * 128, &p.mw2, kb * 128, copyN0, bar);
#elif H_MIX
        // Box s holds stream s's rows (the first box above is stream 0's).
#pragma unroll
        for (h_u32 st = 1; st < H_MIX; st++)
        {
            h_tma2(dst + (H_BM + st * H_BOUT) * 128, map, kb * 128, st * N + copyN0, bar);
        }
#endif
    };
    if (tid == 0)
    {
        for (h_u32 m = 0; m < min(total, (h_u32)H_STAGES); m++)
        {
            issue(m);
        }
    }

#endif
#if H_DSK
    // The decode form's walk (batches of at most H_BM rows: every tile is token tile 0, so the x rows of a K step are the same in
    // every tile) keeps one cp.async ring running across its segments: ring step r (the walk's r-th K step) is staged in stage
    // r % H_STAGES, and the step H_STAGES - 1 ahead is copied while a step is multiplied, also when it lies in the next segment's
    // tile. A segment's first steps thus load under the previous segment's last products and its store, instead of the ring
    // draining and refilling at every tile boundary of the walk (a block's range cuts at most two tiles).
    const h_u32 dskRows = (min(p.T, (h_u32)H_BM) + 15u) & ~15u;
    auto ringLoad = [&](h_u32 r) {
        h_u32 id, kb;
        if (r < walk.dpIters)
        {
            id = blockIdx.x + r / nk * gridDim.x;
            kb = r % nk;
        }
        else
        {
            const h_u32 g = h_walk_global(walk, r - walk.dpIters);
            id = g / nk;
            kb = g % nk;
        }

        h_u32 n0 = h_walk_tile(walk, id, tilesX) * H_BOUT;
        const HMember m = h_member(p, n0);
        const h_u32 base = (h_u32)__cvta_generic_to_shared(smem + (r % H_STAGES) * H_STAGE_BYTES), k0 = kb * 128;
#pragma unroll
        for (h_u32 i = 0; i < H_BM * 8 / H_THREADS; i++)
        {
            const h_u32 idx = tid + i * H_THREADS, row = idx >> 3, c = idx & 7;
            if (row < dskRows)
            {
                h_cp16_row(base + h_swz(row, c), p.x, row, p.T, k0 + c * 16);
            }
        }
#pragma unroll
        for (h_u32 i = 0; i < H_BN * 8 / H_THREADS; i++)
        {
            const h_u32 idx = tid + i * H_THREADS, row = idx >> 3, c = idx & 7;
            h_cp16(base + H_BM * 128 + h_swz(row, c), h_wrow(p, m, n0, row) + k0 + c * 16);
        }
    };
#pragma unroll
    for (h_u32 r = 0; r < H_STAGES - 1; r++)
    {
        if (r < total)
        {
            ringLoad(r);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    }
#endif
#if H_SK
    for (h_u32 step = 0; step < total;)
    {
        h_u32 id, kbBegin;
        if (step < walk.dpIters)
        {
            id = blockIdx.x + step / nk * gridDim.x;
            kbBegin = 0;
        }
        else
        {
            const h_u32 g = h_walk_global(walk, step - walk.dpIters);
            id = g / nk;
            kbBegin = g % nk;
        }

        const bool head = h_chain(walk) && step >= walk.dpIters && step - walk.dpIters < walk.end - h_head(walk);
        const h_u32 kbEnd = head ? walk.end - h_head(walk) : min(nk, kbBegin + (total - step));
#if H_TMA || H_DSK
        // Ring step of the segment's K step kb: ringBase + kb.
        const h_u32 ringBase = step - kbBegin;
#endif
        step += kbEnd - kbBegin;
#if !H_TMA && !H_DSK
        // The previous segment's last stage reads are done before this one's copies.
        __syncthreads();
#endif
        const h_u32 tile = id;
        id = h_walk_tile(walk, id, tilesX);
        const h_u32 groupBlocks = H_GROUP * tilesY;
        const h_u32 first = id / groupBlocks * H_GROUP, groupRows = min(tilesX - first, (h_u32)H_GROUP);
#define H_KB0 kbBegin
#define H_KB1 kbEnd
#elif H_TMA
    for (h_u32 ringBase = 0; ringBase < total; ringBase += nk)
    {
        const h_u32 id = blockIdx.x + ringBase / nk * gridDim.x, groupBlocks = H_GROUP * tilesY;
        const h_u32 first = id / groupBlocks * H_GROUP, groupRows = min(tilesX - first, (h_u32)H_GROUP);
#define H_KB0 0
#define H_KB1 nk
#else
    {
        const h_u32 id = blockIdx.y * gridDim.x + blockIdx.x, groupBlocks = H_GROUP * gridDim.y;
        const h_u32 first = id / groupBlocks * H_GROUP, groupRows = min(gridDim.x - first, (h_u32)H_GROUP);
#if H_DKS > 1
        // K slice blockIdx.z of the tile.
        const h_u32 kbBegin = blockIdx.z * nk / H_DKS, kbEnd = (blockIdx.z + 1) * nk / H_DKS;
#define H_KB0 kbBegin
#define H_KB1 kbEnd
#else
#define H_KB0 0
#define H_KB1 nk
#endif
#endif
        const h_u32 t0 = (first + id % groupBlocks % groupRows) * H_BM;
        h_u32 n0 = id % groupBlocks / groupRows * H_BOUT;
        const HMember m = h_member(p, n0);

        // Rows of the batch in this token tile, the tile rows the fragments with such rows cover (multiples of 16), and how many of
        // this warp's fragments hold rows of the batch (warp-uniform).
        const h_u32 tileRows = min(p.T - t0, (h_u32)H_BM), usedRows = (tileRows + 15u) & ~15u;
        const h_u32 warpRow = wm * H_TM, fragments = usedRows > warpRow ? min((usedRows - warpRow) / 16u, (h_u32)H_FM) : 0u;

#if !H_TMA
        auto load = [&](h_u32 s, h_u32 kb, auto partial) {
            h_u32 base = (h_u32)__cvta_generic_to_shared(smem + s * H_STAGE_BYTES);
            const h_u32 k0 = kb * 128;
#pragma unroll
            for (h_u32 i = 0; i < H_BM * 8 / H_THREADS; i++)
            {
                h_u32 idx = tid + i * H_THREADS, r = idx >> 3, c = idx & 7;
                if constexpr (decltype(partial)::value)
                {
                    if (r < usedRows)
                    {
                        h_cp16_row(base + h_swz(r, c), p.x, t0 + r, p.T, k0 + c * 16);
                    }
                }
                else
                {
                    h_cp16(base + h_swz(r, c), p.x + (h_u64)min(t0 + r, p.T - 1) * H_RS + k0 + c * 16);
                }
            }
#if !H_CB
#pragma unroll
            for (h_u32 i = 0; i < H_BN * 8 / H_THREADS; i++)
            {
                h_u32 idx = tid + i * H_THREADS, r = idx >> 3, c = idx & 7;
                h_cp16(base + H_BM * 128 + h_swz(r, c), h_wrow(p, m, n0, r) + k0 + c * 16);
            }
#endif
        };
#endif
#if H_CB
        // This thread's weight row of the tile (H_BN == H_THREADS): its codes (16 bytes per K step), codebook and rounded scale.
#if DUAL
        const unsigned short* cbBooks = ((tid >> 3) & 1) ? p.cb_books2 : p.cb_books;
        const unsigned char* cbScales = ((tid >> 3) & 1) ? p.cb_scales2 : p.cb_scales;
        const h_u32 cbRow = min(n0 + (tid >> 4) * 8 + (tid & 7), m.rows - 1);
#else
        const unsigned short* cbBooks = m.books;
        const unsigned char* cbScales = m.scales;
        const h_u32 cbRow = min(n0 + tid, m.rows - 1);
#endif
#if DUAL
        const unsigned char* cbBase = ((tid >> 3) & 1) ? p.w2 : p.w;
#else
        const unsigned char* cbBase = m.w;
#endif
        const uint4* cbCodes = (const uint4*)(cbBase + (h_u64)cbRow * (K / 4));
        const float cbScale = h_cb_scale(cbScales, cbRow);
        // The codebook rows of K step kb's eight groups (code g of the step's 16 bytes).
        auto cbFetch = [&](const uint4& codes, uint4* e) {
            const h_u32 words[4] = { codes.x, codes.y, codes.z, codes.w };
#pragma unroll
            for (int g = 0; g < 8; g++)
            {
                const h_u32 code = (words[g >> 1] >> ((g & 1) * 16)) & (h_u32)(CB_S - 1);
                e[g] = __ldg((const uint4*)(cbBooks + (h_u64)code * 8));
            }
        };
        // The decoded values of e into the B tile of stage s.
        auto cbStore = [&](h_u32 s, const uint4* e) {
            const h_u32 base = (h_u32)__cvta_generic_to_shared(smem + s * H_STAGE_BYTES) + H_BM * 128;
#pragma unroll
            for (int g = 0; g < 8; g++)
            {
                const h_u32 v[4] = { e[g].x, e[g].y, e[g].z, e[g].w };
                h_u32 o[4];
#pragma unroll
                for (int q = 0; q < 4; q++)
                {
                    o[q] = h_cb_value(v[q] & 0xFFFFu, cbScale) | (h_cb_value(v[q] >> 16, cbScale) << 16);
                }
                asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(base + h_swz(tid, g)), "r"(o[0]), "r"(o[1]), "r"(o[2]), "r"(o[3]) : "memory");
            }
        };
#endif

        float acc[H_FM][H_FN][4];
#pragma unroll
        for (int i = 0; i < H_FM; i++)
        {
#pragma unroll
            for (int j = 0; j < H_FN; j++)
            {
#pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    acc[i][j][e] = 0.0f;
                }
            }
        }
#if H_KCHUNK
        // Sums of the finished K chunks (H_KCHUNK): the tensor cores' accumulator only ever adds one chunk's products.
        float total[H_FM][H_FN][4];
#pragma unroll
        for (int i = 0; i < H_FM; i++)
        {
#pragma unroll
            for (int j = 0; j < H_FN; j++)
            {
#pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    total[i][j][e] = 0.0f;
                }
            }
        }

        auto flush = [&]() {
#pragma unroll
            for (int i = 0; i < H_FM; i++)
            {
#pragma unroll
                for (int j = 0; j < H_FN; j++)
                {
#pragma unroll
                    for (int e = 0; e < 4; e++)
                    {
                        total[i][j][e] += acc[i][j][e];
                        acc[i][j][e] = 0.0f;
                    }
                }
            }
        };
#endif
#if H_SK
        if (h_chain(walk) && kbBegin > 0)
        {
            // The tile's last K steps: continue the accumulators of the previous block's head (its first work), so every output
            // sums its K steps in the order of the grid without stream-K.
            if (tid == 0)
            {
                h_u32 ready = 0;
                do
                {
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(ready) : "l"(p.flags + blockIdx.x - 1) : "memory");
                } while (ready == 0);
                p.flags[blockIdx.x - 1] = 0;
            }

            __syncthreads();
            const float4* previous = (const float4*)p.part + (h_u64)(blockIdx.x - 1) * (H_FM * H_FN * H_THREADS);
#pragma unroll
            for (int i = 0; i < H_FM; i++)
            {
#pragma unroll
                for (int j = 0; j < H_FN; j++)
                {
                    const float4 v = __ldcg(previous + (i * H_FN + j) * H_THREADS + tid);
                    acc[i][j][0] = v.x;
                    acc[i][j][1] = v.y;
                    acc[i][j][2] = v.z;
                    acc[i][j][3] = v.w;
                }
            }
        }
#endif

        auto mainLoop = [&](auto partial) {
            constexpr bool Partial = decltype(partial)::value;
#if H_TMA
            // Every warp has read the ring step's stage (its last fragments are in registers): thread 0 refills it. The reads are the
            // generic proxy's (ldmatrix) and the refill writes through the async proxy (tensor copy): the block barrier alone does not
            // order them, so a copy could land before a late ldmatrix of another warp, which then multiplied the next K step's values
            // (#1438: whole 16 x 32 output fragments wrong now and then where other kernels share the SMs, e.g. Gemma 4 26B-A4B's dense
            // MLP beside its experts). The proxy fence (MEMBAR.ALL.CTA: waits for the thread's outstanding loads) orders them, as in
            // gemm_fp8_tma.cu and gemm_fp4_native.cu (benchmarks.md sections 93 and 348).
            auto release = [&](h_u32 ringStep) {
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                __syncthreads();
                if (tid == 0 && ringStep + H_STAGES < total)
                {
                    issue(ringStep + H_STAGES);
                }
            };
#elif !H_DSK
#pragma unroll
            for (int s = 0; s < H_STAGES - 1; s++)
            {
                if (s < (int)(H_KB1 - H_KB0))
                {
                    load(s, H_KB0 + s, partial);
#if H_CB
                    uint4 e[8];
                    cbFetch(__ldg(cbCodes + H_KB0 + s), e);
                    cbStore(s, e);
#endif
                }
                asm volatile("cp.async.commit_group;\n" ::);
            }
#if H_CB
            // The codes of the first K step the loop decodes.
            uint4 cbNext = make_uint4(0, 0, 0, 0);
            if (H_KB0 + H_STAGES - 1 < H_KB1)
            {
                cbNext = __ldg(cbCodes + H_KB0 + H_STAGES - 1);
            }
#endif
#endif

            for (h_u32 kb = H_KB0; kb < H_KB1; kb++)
            {
#if H_TMA
                const h_u32 ringStep = ringBase + kb, s = ringStep % H_STAGES;
                if constexpr (Partial)
                {
                    if (fragments == 0)
                    {
                        release(ringStep);
                        continue;
                    }
                }

                h_bar_wait(bars + s * 8, (ringStep / H_STAGES) & 1);
                const h_u32 sa = ring + s * H_STAGE_BYTES, sb = sa + H_BM * 128;
#else
                asm volatile("cp.async.wait_group %0;\n" :: "n"(H_STAGES - 2));
                __syncthreads();
#if H_DSK
                const h_u32 ringStep = ringBase + kb;
                if (ringStep + H_STAGES - 1 < total)
                {
                    ringLoad(ringStep + H_STAGES - 1);
                }
#else
                h_u32 next = kb + H_STAGES - 1;
                if (next < H_KB1)
                {
                    load((next - H_KB0) % H_STAGES, next, partial);
                }
#endif
                asm volatile("cp.async.commit_group;\n" ::);
#if H_CB
                // K step next's codebook rows load under this step's products; its codes were loaded a step ago.
                const bool cbDecode = next < H_KB1;
                uint4 cbRows[8];
                if (cbDecode)
                {
                    cbFetch(cbNext, cbRows);
                    if (next + 1 < H_KB1)
                    {
                        cbNext = __ldg(cbCodes + next + 1);
                    }
                }
#endif
                if constexpr (Partial)
                {
                    if (fragments == 0)
                    {
#if H_CB
                        if (cbDecode)
                        {
                            cbStore((next - H_KB0) % H_STAGES, cbRows);
                        }
#endif
                        continue;
                    }
                }

#if H_DSK
                const h_u32 sa = (h_u32)__cvta_generic_to_shared(smem + (ringStep % H_STAGES) * H_STAGE_BYTES), sb = sa + H_BM * 128;
#else
                const h_u32 sa = (h_u32)__cvta_generic_to_shared(smem + ((kb - H_KB0) % H_STAGES) * H_STAGE_BYTES), sb = sa + H_BM * 128;
#endif
#endif
#pragma unroll
                for (h_u32 kk = 0; kk < 4; kk++)
                {
                    h_u32 a[H_FM][4], b[H_FN][2];
#pragma unroll
                    for (int i = 0; i < H_FM; i++)
                    {
                        if (!Partial || (h_u32)i < fragments)
                        {
                            h_u32 r = wm * H_TM + i * 16 + (lane & 15);
                            h_ldsm4(sa + h_swz(r, kk * 2 + (lane >> 4)), a[i][0], a[i][1], a[i][2], a[i][3]);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < H_FN; j += 2)
                    {
#if H_TMA && DUAL
                        // The B tile's halves are w's and w2's rows; fragment j reads w (even) or w2 (odd).
                        h_u32 r = (lane >> 4) * H_BOUT + wn * (H_TN / 2) + j * 4 + (lane & 7);
#elif H_TMA && H_MIX
                        // The B tile's boxes are the streams' rows; fragment j reads stream j % H_MIX (lanes 16-31: fragment j + 1's).
                        h_u32 r = (j % H_MIX + (lane >> 4)) * H_BOUT + wn * (H_TN / H_MIX) + (j / H_MIX) * 8 + (lane & 7);
#else
                        h_u32 r = wn * H_TN + j * 8 + (lane & 7) + ((lane >> 4) << 3);
#endif
                        h_ldsm4(sb + h_swz(r, kk * 2 + ((lane >> 3) & 1)), b[j][0], b[j][1], b[j + 1][0], b[j + 1][1]);
                    }
#if H_TMA
                    if (kk == 3)
                    {
                        release(ringStep);
                    }
#endif
#pragma unroll
                    for (int i = 0; i < H_FM; i++)
                    {
                        if (!Partial || (h_u32)i < fragments)
                        {
#pragma unroll
                            for (int j = 0; j < H_FN; j++)
                            {
#if H_KADD
                                float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                h_mma(part, a[i], b[j][0], b[j][1]);
#pragma unroll
                                for (int e = 0; e < 4; e++)
                                {
                                    acc[i][j][e] += part[e];
                                }
#else
                                h_mma(acc[i][j], a[i], b[j][0], b[j][1]);
#endif
                            }
                        }
                    }
                }
#if H_CB
                if (cbDecode)
                {
                    cbStore((next - H_KB0) % H_STAGES, cbRows);
                }
#endif
#if H_KCHUNK
                if ((kb + 1) % H_KCHUNK == 0)
                {
                    flush();
                }
#endif
            }
        };
        if (!H_PARTIAL || tileRows == H_BM)
        {
            mainLoop(h_flag<false>{});
        }
        else
        {
            mainLoop(h_flag<true>{});
        }
#if !H_TMA && !H_DSK
        asm volatile("cp.async.wait_group 0;\n" ::);
#endif
#if H_KCHUNK
        flush();
#pragma unroll
        for (int i = 0; i < H_FM; i++)
        {
#pragma unroll
            for (int j = 0; j < H_FN; j++)
            {
#pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    acc[i][j][e] = total[i][j][e];
                }
            }
        }
#endif

#if H_SK
        if (h_chain(walk) ? head : kbBegin > 0)
        {
            // A range that starts inside the tile (chain: the head) leaves its partial sums (its accumulators) for the block that
            // holds the tile's first K step (that continues the tile).
            float4* slot = (float4*)p.part + (h_u64)blockIdx.x * (H_FM * H_FN * H_THREADS);
#pragma unroll
            for (int i = 0; i < H_FM; i++)
            {
#pragma unroll
                for (int j = 0; j < H_FN; j++)
                {
                    __stcg(slot + (i * H_FN + j) * H_THREADS + tid, make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]));
                }
            }

            __threadfence();
            __syncthreads();
            if (tid == 0)
            {
                asm volatile("st.release.gpu.global.u32 [%0], %1;\n" :: "l"(p.flags + blockIdx.x), "r"(1u) : "memory");
            }

            continue;
        }

        if (!h_chain(walk) && kbEnd < nk)
        {
            // The tile's other K steps: the partial sums of the following blocks whose ranges start inside it, in block order.
            const h_u32 tileEnd = (tile + 1) * nk;
            h_u32 last = blockIdx.x + 1;
            while (last + 1 < gridDim.x && h_sk_begin(last + 1, walk.dpTiles, walk.skTiles, nk) < tileEnd)
            {
                last++;
            }

            if (tid == 0)
            {
                for (h_u32 c = blockIdx.x + 1; c <= last; c++)
                {
                    h_u32 ready = 0;
                    do
                    {
                        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(ready) : "l"(p.flags + c) : "memory");
                    } while (ready == 0);
                    p.flags[c] = 0;
                }
            }

            __syncthreads();
            for (h_u32 c = blockIdx.x + 1; c <= last; c++)
            {
                const float4* other = (const float4*)p.part + (h_u64)c * (H_FM * H_FN * H_THREADS);
#pragma unroll
                for (int i = 0; i < H_FM; i++)
                {
#pragma unroll
                    for (int j = 0; j < H_FN; j++)
                    {
                        const float4 v = __ldcg(other + (i * H_FN + j) * H_THREADS + tid);
                        acc[i][j][0] += v.x;
                        acc[i][j][1] += v.y;
                        acc[i][j][2] += v.z;
                        acc[i][j][3] += v.w;
                    }
                }
            }
        }
#endif

#if H_DKS > 1
        {
            // The K split's fix-up: every block leaves its slice's sums; the last of the tile to arrive adds them in slice order.
            const h_u32 tileSlot = blockIdx.y * gridDim.x + blockIdx.x;
            float4* slots = (float4*)p.part + (h_u64)tileSlot * H_DKS * (H_FM * H_FN * H_THREADS);
            float4* own = slots + (h_u64)blockIdx.z * (H_FM * H_FN * H_THREADS);
#pragma unroll
            for (int i = 0; i < H_FM; i++)
            {
#pragma unroll
                for (int j = 0; j < H_FN; j++)
                {
                    __stcg(own + (i * H_FN + j) * H_THREADS + tid, make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]));
                }
            }

            __shared__ h_u32 hLast;
            __threadfence();
            __syncthreads();
            if (tid == 0)
            {
                const bool last = atomicAdd(p.flags + tileSlot, 1u) + 1 == H_DKS;
                if (last)
                {
                    p.flags[tileSlot] = 0;
                }
                hLast = last ? 1u : 0u;
            }
            __syncthreads();
            if (hLast == 0)
            {
                return;
            }

            __threadfence();
#pragma unroll
            for (int i = 0; i < H_FM; i++)
            {
#pragma unroll
                for (int j = 0; j < H_FN; j++)
                {
                    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    for (int z = 0; z < H_DKS; z++)
                    {
                        const float4 v = __ldcg(slots + (h_u64)z * (H_FM * H_FN * H_THREADS) + (i * H_FN + j) * H_THREADS + tid);
                        sum.x = __fadd_rn(sum.x, v.x);
                        sum.y = __fadd_rn(sum.y, v.y);
                        sum.z = __fadd_rn(sum.z, v.z);
                        sum.w = __fadd_rn(sum.w, v.w);
                    }
                    acc[i][j][0] = sum.x;
                    acc[i][j][1] = sum.y;
                    acc[i][j][2] = sum.z;
                    acc[i][j][3] = sum.w;
                }
            }
        }
#endif

        const h_u32 g = lane >> 2, c4 = lane & 3;
#if H_MIX
        {
            // Every mix of the thread first, then the stores: the stores (asm volatile, memory clobber) keep the operands' loads behind
            // them, so a mix computed between two stores waits for its loads' whole latency (16 times per thread on 128 x 256 tiles).
            float mv[H_FM][2][H_FN / H_MIX][2];
#pragma unroll
            for (int i = 0; i < H_FM; i++)
            {
#pragma unroll
                for (int h = 0; h < 2; h++)
                {
                    const h_u32 tr = t0 + wm * H_TM + i * 16 + g + h * 8;
                    const h_u32 t = tr < p.T ? tr : p.T - 1;
#ifdef H_XRS
                    const h_u32 scaleWord = *(const h_u32*)(p.x + H_XRS + (h_u64)t * 4);
                    const float rowInverse = scaleWord == 0 ? 1.0f : __uint_as_float(scaleWord);
#endif
#pragma unroll
                    for (int q = 0; q < H_FN / H_MIX; q++)
                    {
                        // Fragments q H_MIX .. q H_MIX + H_MIX - 1 hold the streams' products of the same output columns n, n + 1.
                        const h_u32 n = n0 + (wn * H_TN) / H_MIX + q * 8 + c4 * 2;
                        float m0[H_MIX], m1[H_MIX];
#pragma unroll
                        for (int st = 0; st < H_MIX; st++)
                        {
                            m0[st] = acc[i][q * H_MIX + st][h * 2];
                            m1[st] = acc[i][q * H_MIX + st][h * 2 + 1];
#ifdef H_XRS
                            m0[st] *= rowInverse;
                            m1[st] *= rowInverse;
#endif
                        }

                        const float2 v = H_MIX_EPI2(m0, m1, t, n);
                        mv[i][h][q][0] = v.x;
                        mv[i][h][q][1] = v.y;
                    }
                }
            }

#pragma unroll
            for (int i = 0; i < H_FM; i++)
            {
#pragma unroll
                for (int h = 0; h < 2; h++)
                {
                    const h_u32 tr = t0 + wm * H_TM + i * 16 + g + h * 8;
                    const bool live = tr < p.T;
                    float* yr = m.y + (h_u64)(live ? tr : p.T - 1) * Y_STRIDE;
#pragma unroll
                    for (int q = 0; q < H_FN / H_MIX; q++)
                    {
                        const h_u32 n = n0 + (wn * H_TN) / H_MIX + q * 8 + c4 * 2;
                        h_st2(yr + n, mv[i][h][q][0], mv[i][h][q][1], live && n + 1 < m.rows);
                        h_st1(yr + n, mv[i][h][q][0], live && n + 1 == m.rows);
                    }
                }
            }
        }
#endif
#if RES16_IN
        // Block-uniform (1: every step, no test).
        const bool res16 = RES16_IN == 1 || p.T >= RES16_IN;
#endif
#if RES16_OUT
        const bool out16 = RES16_OUT == 1 || p.T >= RES16_OUT;
#endif
#if H_Y16
        // Block-uniform: the member's threshold (1: every step, no test).
        const bool y16 = m.y16 == 1u || (m.y16 != 0u && p.T >= m.y16);
#endif
#pragma unroll
        for (int i = 0; i < (H_MIX ? 0 : H_FM); i++)
        {
#if H_RES
            // The fragment's residual pairs, loaded before any of its stores: y may be res, so a load after a store would wait to be
            // issued until the store is, one load latency per pair.
            float2 rv[2][H_FN];
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                const h_u64 rrow = (h_u64)min(t0 + wm * H_TM + i * 16 + g + h * 8, p.T - 1) * Y_STRIDE;
                const float* rr = p.res + rrow;
#if RES16_IN
                const unsigned short* rr16 = (const unsigned short*)p.res + rrow;
#endif
#pragma unroll
                for (int j = 0; j < H_FN; j++)
                {
                    const h_u32 n = n0 + wn * H_TN + j * 8 + c4 * 2;
#if RES16_IN
                    if (res16)
                    {
                        // Two bf16 words (4-byte aligned: n and Y_STRIDE are even).
                        const h_u32 w = n + 1 < m.rows ? *(const h_u32*)(rr16 + n) : (h_u32)rr16[min(n, m.rows - 1)];
                        rv[h][j] = make_float2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
                        continue;
                    }
#endif
                    rv[h][j] = n + 1 < m.rows ? *(const float2*)(rr + n) : make_float2(rr[min(n, m.rows - 1)], 0.0f);
                }
            }
#endif
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                h_u32 t = t0 + wm * H_TM + i * 16 + g + h * 8;
                // Rows past the batch compute with the last row's tables and store nothing: no per-lane branch around the accumulator
                // reads (h_st2, #1636).
                const bool live = t < p.T;
#if H_Y16
                if (y16)
                {
                    // Every lane takes part in the quad's shuffles (rows past the batch only skip their stores): lane c4 ends up with
                    // columns 4 c4 .. 4 c4 + 3 of fragments j, j + 1 (as gemm_fp8_native.cu's Y16_MIN store).
                    const h_u32 tc = min(t, p.T - 1);
                    unsigned short* yr16 = (unsigned short*)m.y + (h_u64)tc * m.rows;
#ifdef H_XRS
                    const h_u32 scaleWord16 = *(const h_u32*)(p.x + H_XRS + (h_u64)tc * 4);
                    const float rowInverse16 = scaleWord16 == 0 ? 1.0f : __uint_as_float(scaleWord16);
#endif
                    const h_u32 s1 = (lane & ~3u) | ((c4 * 2) & 3u), s2 = s1 | 1u;
#pragma unroll
                    for (int j = 0; j < H_FN; j += 2)
                    {
                        const h_u32 nj = n0 + wn * H_TN + j * 8 + c4 * 2;
                        float u[4] = { acc[i][j][h * 2], acc[i][j][h * 2 + 1], acc[i][j + 1][h * 2], acc[i][j + 1][h * 2 + 1] };
#pragma unroll
                        for (int e = 0; e < 4; e++)
                        {
#ifdef H_XRS
                            u[e] *= rowInverse16;
#endif
#if H_BIAS
                            u[e] += m.bias[min(nj + (e >> 1) * 8 + (e & 1), m.rows - 1)];
#endif
                        }

                        const h_u32 a = h_f2bf(u[0]) | (h_f2bf(u[1]) << 16), b = h_f2bf(u[2]) | (h_f2bf(u[3]) << 16);
                        const h_u32 a1 = __shfl_sync(0xffffffffu, a, s1), b1 = __shfl_sync(0xffffffffu, b, s1);
                        const h_u32 a2 = __shfl_sync(0xffffffffu, a, s2), b2 = __shfl_sync(0xffffffffu, b, s2);
                        const h_u32 lo = c4 < 2 ? a1 : b1, hi = c4 < 2 ? a2 : b2;
                        const h_u32 n = n0 + wn * H_TN + j * 8 + c4 * 4;
                        // Rows past the batch store nothing (predicated, no branch on the lane's row: h_st2).
                        h_stw2(yr16 + n, lo, hi, live && n + 3 < m.rows);
                        const h_u32 v[4] = { lo & 0xffffu, lo >> 16, hi & 0xffffu, hi >> 16 };
#pragma unroll
                        for (int e = 0; e < 4; e++)
                        {
                            h_sth(yr16 + n + e, v[e], live && n + 3 >= m.rows && n + e < m.rows);
                        }
                    }

                    continue;
                }
#endif
                t = live ? t : p.T - 1;
#if MULTI
                float* yr = m.y + (h_u64)t * m.rows;
#else
                float* yr = m.y + (h_u64)t * Y_STRIDE;
#endif
#ifdef H_XRS
                const h_u32 scaleWord = *(const h_u32*)(p.x + H_XRS + (h_u64)t * 4);
                const float rowInverse = scaleWord == 0 ? 1.0f : __uint_as_float(scaleWord);
#endif
#if H_EPI_F16
                {
                    // The f16 copy as the Y16_MIN store writes bf16: the quad trades column pairs, so lane c4 stores columns
                    // 4 c4 .. 4 c4 + 3 of fragments j, j + 1 as one 8-byte word (a row's 32 bytes one sector).
                    unsigned short* yh = p.y16 + (h_u64)t * Y_STRIDE;
                    const h_u32 s1 = (lane & ~3u) | ((c4 * 2) & 3u), s2 = s1 | 1u;
                    float largest = 0.0f;
#pragma unroll
                    for (int j = 0; j < H_FN; j += 2)
                    {
                        const h_u32 nj = n0 + wn * H_TN + j * 8 + c4 * 2;
                        float u[4] = { acc[i][j][h * 2], acc[i][j][h * 2 + 1], acc[i][j + 1][h * 2], acc[i][j + 1][h * 2 + 1] };
#pragma unroll
                        for (int e = 0; e < 4; e++)
                        {
#ifdef H_XRS
                            u[e] *= rowInverse;
#endif
                            u[e] = H_EPI1(u[e], t, nj + (e >> 1) * 8 + (e & 1));
                            largest = fmaxf(largest, fabsf(u[e]));
                        }

                        const h_u32 a = h_f2h(u[0]) | (h_f2h(u[1]) << 16), b = h_f2h(u[2]) | (h_f2h(u[3]) << 16);
#if H_EPI_F16 == 2
                        // Only the values whose f16 reaches 2^15 (f16_range_fixup reads those from y).
                        const bool keepA = (a & 0x7fffu) >= 0x7800u || ((a >> 16) & 0x7fffu) >= 0x7800u;
                        const bool keepB = (b & 0x7fffu) >= 0x7800u || ((b >> 16) & 0x7fffu) >= 0x7800u;
#else
                        const bool keepA = true, keepB = true;
#endif
                        h_st2(yr + nj, u[0], u[1], live && keepA && nj + 1 < m.rows);
                        h_st1(yr + nj, u[0], live && keepA && nj + 1 == m.rows);
                        h_st2(yr + nj + 8, u[2], u[3], live && keepB && nj + 9 < m.rows);
                        h_st1(yr + nj + 8, u[2], live && keepB && nj + 9 == m.rows);
                        const h_u32 a1 = __shfl_sync(0xffffffffu, a, s1), b1 = __shfl_sync(0xffffffffu, b, s1);
                        const h_u32 a2 = __shfl_sync(0xffffffffu, a, s2), b2 = __shfl_sync(0xffffffffu, b, s2);
                        const h_u32 lo = c4 < 2 ? a1 : b1, hi = c4 < 2 ? a2 : b2;
                        const h_u32 n = n0 + wn * H_TN + j * 8 + c4 * 4;
                        h_stw2(yh + n, lo, hi, live && n + 3 < m.rows);
                        const h_u32 hv[4] = { lo & 0xffffu, lo >> 16, hi & 0xffffu, hi >> 16 };
#pragma unroll
                        for (int e = 0; e < 4; e++)
                        {
                            h_sth(yh + n + e, hv[e], live && n + 3 >= m.rows && n + e < m.rows);
                        }
                    }
#ifdef H_EPI_F16_RANGE
                    h_redmax(p.rflags + t, __float_as_uint(largest), live && largest >= 32768.0f);
#endif
                }

                continue;
#endif
#if DUAL
#pragma unroll
                for (int j = 0; j < H_FN; j += 2)
                {
                    h_u32 n = n0 + (wn * H_TN) / 2 + (j / 2) * 8 + c4 * 2;
                    float v0 = H_EPI2(acc[i][j][h * 2], acc[i][j + 1][h * 2]);
                    float v1 = H_EPI2(acc[i][j][h * 2 + 1], acc[i][j + 1][h * 2 + 1]);
#else
#pragma unroll
                for (int j = 0; j < H_FN; j++)
                {
                    h_u32 n = n0 + wn * H_TN + j * 8 + c4 * 2;
                    float v0 = acc[i][j][h * 2], v1 = acc[i][j][h * 2 + 1];
#ifdef H_XRS
                    v0 *= rowInverse;
                    v1 *= rowInverse;
#endif
#if H_BIAS
                    v0 += m.bias[min(n, m.rows - 1)];
                    v1 += m.bias[min(n + 1, m.rows - 1)];
#endif
#if H_RES
                    v0 = __fadd_rn(rv[h][j].x, v0);
                    v1 = __fadd_rn(rv[h][j].y, v1);
#endif
#ifdef H_EPI1
                    v0 = H_EPI1(v0, t, n);
                    v1 = H_EPI1(v1, t, n + 1);
#endif
#endif
#if RES16_OUT
                    if (out16)
                    {
                        // The sum as bf16 words (the row's element t Y_STRIDE + n as 16-bit word t Y_STRIDE + n).
                        unsigned short* yr16 = (unsigned short*)m.y + (h_u64)t * Y_STRIDE;
                        h_stw1(yr16 + n, h_f2bf(v0) | (h_f2bf(v1) << 16), live && n + 1 < m.rows);
                        h_sth(yr16 + n, h_f2bf(v0), live && n + 1 == m.rows);
                        continue;
                    }
#endif
                    h_st2(yr + n, v0, v1, live && n + 1 < m.rows);
                    h_st1(yr + n, v0, live && n + 1 == m.rows);
                }
            }
        }
    }

#if H_DKS > 1 && defined(H_EPI_F16_FIX)
    {
        // The copy's range fix-up in the launch (#2362): after its store, every tile's last block counts itself in flags[H_EPI_F16_FIX]
        // (zero before the launch); the last to arrive resets the count and completes the flagged rows as f16_range_fixup
        // (FIXUP_FROM_HALF) did in a launch of its own after this one: rows with a flag are scaled from their f16 values (those reaching
        // 2^15 from y), every row gets its scale word (at byte H_EPI_F16_FIX_RS of y16) and the flags are cleared.
        __shared__ h_u32 hFixLast;
        __threadfence();
        __syncthreads();
        if (tid == 0)
        {
            const bool last = atomicAdd(p.flags + H_EPI_F16_FIX, 1u) + 1 == gridDim.x * gridDim.y;
            if (last)
            {
                p.flags[H_EPI_F16_FIX] = 0;
            }
            hFixLast = last ? 1u : 0u;
        }
        __syncthreads();
        if (hFixLast == 0)
        {
            return;
        }

        __threadfence();
        // A row per lane (all flags read at once; nearly all rows have none and only get their zero scale word), then the flagged rows
        // of the warp's 32 one after another by the whole warp.
        for (h_u32 base = warp * 32; base < p.T; base += H_THREADS)
        {
            const h_u32 own = base + lane;
            const h_u32 ownFlag = own < p.T ? __ldcg(p.rflags + own) : 0u;
            if (own < p.T && ownFlag == 0)
            {
                *(h_u32*)((unsigned char*)p.y16 + H_EPI_F16_FIX_RS + (h_u64)own * 4) = 0u;
            }

            for (h_u32 flagged = __ballot_sync(0xffffffffu, ownFlag != 0); flagged != 0; flagged &= flagged - 1)
            {
                const h_u32 l = __ffs(flagged) - 1, t = base + l;
                const h_u32 flag = __shfl_sync(0xffffffffu, ownFlag, l);
                // f16_range_scale of the row's largest magnitude (from 2^15 on: split_scale, a power of two).
                const float s = __uint_as_float((h_u32)min(max(268 - (int)((flag >> 23) & 0xffu), 1), 253) << 23);
                unsigned short* yh = p.y16 + (h_u64)t * Y_STRIDE;
                const float* yr = p.y + (h_u64)t * Y_STRIDE;
                for (h_u32 c = lane * 2; c < N; c += 64)
                {
                    const h_u32 pair = __ldcg((const unsigned int*)(yh + c));
                    float v0 = h_h2f((unsigned short)(pair & 0xffffu));
                    float v1 = h_h2f((unsigned short)(pair >> 16));
                    v0 = fabsf(v0) >= 32768.0f ? __ldcg(yr + c) : v0;
                    v1 = fabsf(v1) >= 32768.0f ? __ldcg(yr + c + 1) : v1;
                    *(unsigned int*)(yh + c) = h_f2h(v0 * s) | (h_f2h(v1 * s) << 16);
                }

                if (lane == 0)
                {
                    *(h_u32*)((unsigned char*)p.y16 + H_EPI_F16_FIX_RS + (h_u64)t * 4) = s == 1.0f ? 0u : __float_as_uint(1.0f / s);
                    p.rflags[t] = 0u;
                }
            }
        }
    }
#endif
}
