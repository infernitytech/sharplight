// FP4 GEMM written in CUDA C++ for the CUDA provider (DeviceFeatures.BlockScaledFp4, compute capability 12.x, compiled for the
// family-specific compute_XYf with SL_FAMILY_ARCH): y[t, n] = sum_k x[t, k] * W[n, k] with both operands in E2M1 codes and a
// UE4M3 scale per 16 values, multiplied by the block-scaled MMA (mma.sync ... kind::mxf4nvf4.block_scale.scale_vec::4X m16n8k64:
// the tensor cores apply the 16-value scales of both operands and accumulate all of K in f32), times a per-row f32 factor of each
// operand (the activation row's global scale and the weight row's second-level scale) in the store.
//
// x: the FP4 activation rows of quantize_fp4.cu in groups of 128 rows (per group the rows' K / 2 code bytes, a scale plane with a 1 KB
// block of the rows' 8 UE4M3 scales per 128 values of K, then the rows' f32 global scales; each 16-value group's code bytes hold value i
// in the low nibble of byte i and value i + 8 in the high one, the layout of the weights' sub-blocks). W as NVFP4 blocks { u8 d[4]; u8 qs[32] } (36 bytes per 64 values) or, with F4_GS,
//    NVFP4_GS blocks { f32 g; u8 d[4]; u8 qs[32] } (40 bytes; g is the same in every block of a row and is read once per row).
//    Requires K % 256 == 0.
//
// Tile (cp.async form): F4_BM tokens x F4_BN weight rows per block of F4_WM x F4_WN warps, F4_STAGES stages of one 256-value K step:
// [F4_BM rows of 128 code bytes, 16-byte chunks XOR-swizzled by row for ldmatrix][the rows' scales: F4_XS16 per 128-value half the
// F4_BM rows' 8 bytes, else F4_BM rows of 16 bytes][F4_BN rows of 160 weight bytes]. Copies keep the two 16-byte halves of every
// 32-byte global sector in one 32-byte granule of shared memory (benchmarks.md section 97): activation codes are sector-aligned,
// NVFP4_GS steps (160 bytes) too, and NVFP4 steps (144 bytes, which start on either half of a sector) land 16 bytes into their row
// when they start on the second half. A warp owns
// (F4_BM / F4_WM) x (F4_BN / F4_WN) outputs as m16n8k64 fragments: A by ldmatrix, B and both scale words by 32-bit shared loads.
//
// DUAL: two weight matrices of the same shape (w, w2; gate and up) share x; the B tile's 8-row groups alternate between them, so each
// thread holds both results of an output and stores F4N_EPI2(a, b) (the generated epilogue); a block covers F4_BN / 2 outputs.
//
// Activation codes are read with cp.async.cg (through L2, coherent with the launch that wrote them), their scales (8 bytes per 128
// values, in the scale plane; F4_XS16, the dense forms: two adjacent rows' per 16-byte copy, #1268; else one row's per 8-byte copy;
// both cp.async.ca: every block of a decode batch reads the same rows, so L1 serves its SM's other blocks) and the per-row factors
// with plain loads, all after griddepcontrol.wait; the weight codes are copied before the wait (no launch of a step writes them).
//
// F4_PERSIST: gridDim.x persistent blocks (a 1-D grid of at most the tile count) walk the tiles blockIdx.x, + gridDim.x, ... as one
// pipeline over all their K steps, so a tile's first stages load under the previous tile's last products and store. Without it a block
// computes one tile in a plain loop over its K steps and stores after it: the persistent scaffolding (copy position, tile walk, store in
// the loop) is compiled out (#1176). Activation rows past T are not copied (their products are never stored).
//
// F4_TMA (implies F4_PERSIST; prompt tiles, DeviceFeatures.TensorCopies, benchmarks.md sections 338 and 348): one thread of an extra
// copy warp fills the stages by tensor copies (cp.async.bulk.tensor) instead of cp.async copies of every thread, and a stage holds 128
// values of K, so four fit (21 KB at 128 x 128): per stage one box of the tile's activation codes (64-byte rows, 64-byte swizzle: the
// ldmatrix reads XOR a 16-byte chunk's index with bits 1-2 of its row), one bulk copy of the tile's part of the step's scale block, and
// one box of each weight matrix's step (96-byte rows from the 32-byte boundary at or before the step's 72 or 80 bytes: an NVFP4 or
// NVFP4_GS step lands 0, 8, 16 or 24 bytes into its row). TMA rows of 16, 80 or 112 bytes copy at a fraction of the rate of whole-sector
// rows (1.8 / 4.2 / 5.5 against 7.0-7.3 TB/s), hence the 96-byte weight rows. A stage's full barrier counts the bytes; each computing
// warp arrives on its empty barrier (after a proxy fence) once it holds its last fragments of the stage, and the copy thread refills it
// after all of them, so the computing warps never wait for each other. The tensor maps (CUtensorMap, "sharplight-tensormaps") follow the
// row count in the parameters: mx over x's codes (3-D: K / 2 bytes, 128 rows, groups) with boxes of 64 bytes x F4_BM rows, mw (mw2,
// mw_1, mw_2) over each weight matrix with unswizzled boxes of 96 bytes x F4_BOUT rows (DUAL: the B tile holds F4_BOUT rows of w, then
// those of w2); rows past a matrix's end are filled with zeros and never stored. The products and the order of every sum are those of
// the cp.async form: the same results bit for bit.
// #1340 (docs/benchmarks/1340.md): F4_WG makes the copy warp the first of a producer warpgroup that hands its registers to the computing
// warps (setmaxnreg), and the 256 x 128 tile (F4_BM = 256: one box of two activation groups, one scale copy per group) needs them for its
// 128 accumulators per thread. At the power cap of the RTX PRO 6000 Max-Q the GEMM's largest energy cost is the tensor copies from L2,
// and the 256-row tile copies 3/4 of the 128-row tile's bytes per output; the order of every sum stays the same.
//
// F4_WP (#1188, benchmarks.md section 361; with F4_MOE #1267): W in the planar 128-row groups of WeightRepack.Nvfp4Planar / Nvfp4GsPlanar
// (groups F4_WGB bytes apart: 128 * F4_WRB for NVFP4, 128 * (K / 2 + K / 16 + 4) for NVFP4_GS, #1269; each [128 rows of K / 2 code bytes][a 1 KB block of the rows' 8 UE4M3 scales
// per 128 values of K][F4_GS: the rows' f32 g], the offsets of x's groups; N % 128 == 0). The B tile is then copied and read like the A
// tile: 64 (tensor copies) or 128 code bytes per row, swizzled, and 8 scale bytes per row per 128 values (with tensor copies one box of the
// codes and one bulk copy of the tile's part of the scale block per matrix; else 16-byte copies of the tile's rows' adjacent scales), and
// B fragments by ldmatrix.x4 per two fragments instead of three 32-bit loads each. 72 instead of 96 bytes per weight row per 128 values
// with tensor copies (CUTLASS's 64 codes + 8 scales), and NVFP4_GS streams 36 instead of 40 bytes per 64 values. The same products in the
// same order: the same results bit for bit. With F4_MOE each expert's [N, K] matrix is repacked on its own (N % 128 == 0, EXPERT_BYTES =
// N / 128 group strides apart): the cp.async copies address the expert's base t.wb / t.wb2, the tensor copies the stacks as E x N rows in 128-row
// groups, and with tensor copies the stage's activation part and the stage are rounded up to 512 bytes for the B box's swizzle.
//
// F4_MOE: the expert-grouped form of a MatMulId with NVFP4 expert stacks [E, N, K] (EXPERT_BYTES per expert): each block computes one
// routing tile of moe_route (moe.slang; S slots, MAXTILES) against F4_BN weight rows of the tile's expert, reading the FP4 rows of its
// items' tokens (X_TOKEN: row item / S) or of the items themselves, and stores y[item, n]; with NM_EPI1(m, e, n, t, s) (the single-product
// epilogue of gemm_moe_native.cu over the tables NM_EPI_FIELDS after y: expert bias rows, router weights per token t and slot s) it
// stores that instead of the product (not with DUAL). With F4_TMA (#1160) the grouped form runs persistent blocks over the (routing tile,
// weight tile) pairs, waiting for the routing words once per block: the copy warp's lane 0 copies the expert's weight steps by tensor copies
// over the stacks as one matrix of E x N rows (mw / mw2; rows past an expert's N belong to the next expert and are never stored), and its 32
// lanes gather the routed activation rows by cp.async into the layout of the dense form's swizzled box (each lane's copies arrive on the full
// barrier through cp.async.mbarrier.arrive.noinc, 33 arrivals per stage). The products and the order of every sum are those of the
// cp.async form: the same results bit for bit.
//
// F4_QOUT (DUAL, 128-column tiles: a warp holds 16 consecutive outputs of each of its rows, one 16-value scale group; #1126; with F4_MOE one
// FP4 row per item, the down projection's x, #1160):
// instead of f32 rows, y receives the FP4 activation rows of the products' readers (the layout of x, with N values per row) and ys the
// groups' scales (f32, N / 16 per row): since the row's maximum spans tiles, each group is coded against its own exact scale, amax / 6
// or amax / 4 (of the two the one with the smaller squared error, as quantize_fp4.cu chooses; the quad sums the difference of both
// candidates' errors in units of their scales, and the epilogue runs in phases over all the lane's rows so their shuffles and conversions
// overlap: 591-597 → 570-575 µs per dual [4096 → 12288] x 2 at 2,048 rows, the plain f32 store ~560; #1209, benchmarks.md section 366).
// fp4_rescale (fp4_rescale.cu) then sets
// the row's global scale gx = max scale / 448 (quantize_fp4's amax(row) / 2688) and rounds each scale / gx to E4M3: the row's largest
// group keeps its exact scale 448, as with quantize_fp4; the others' scales are off by the E4M3 rounding (at most 1/16) against the
// scale their codes were chosen for (quantize_fp4 codes against the rounded scale). Power-of-two global scales with codes against the
// rounded scales instead cost 0.6 % PPL on Qwen3-8B-FP4 (benchmarks.md section 352): the row maximum is no longer exact.
//
// Y_BF16 (a single product, #1354; or the DUAL form, dense #1572 and expert-grouped #1840): y receives the outputs as bf16 (rounded to
// nearest even), element e of row t as the 16-bit word t * Y_STRIDE + e of y's bytes (the bf16 planes of the lowering; with F4_MOE t is
// the item, yrow's output row): the down projection's per-item rows of an MoE layer, which the fused residual Add + RmsNorm sums over the
// slots, at half the bytes; the gate / up pair's SiLU·mul product (per token, or per item with F4_MOE) under MatrixPrecision.Reduced,
// which quantize_fp4 (Q4N_BF16) codes into the down projection's FP4 rows.
// With MULTI (#1963) every member's output is stored so, each in rows of the member's own width (element e of row t as the 16-bit word
// t * width + e of that member's y): the q / k / v planes rope_qkv (Q16_MIN / K16_MIN / V16_MIN) and the output gate's elementwise
// group load as bf16, as the FP8 GEMMs' Y16_MIN stores them.
//
// F4_RES (#1554; a dense single product with an f32 store: not DUAL, F4_QOUT, MULTI, Y_BF16 or F4_MOE): the store adds res[t, n] (rows of
// Y_STRIDE, the residual stream a following row norm reads; the argument after y): y = res + product, one round-to-nearest f32 add (no
// contraction), the Add the row norm's group computed before (#1149's F8N_RES / H_RES for the FP4 GEMM); y may be res. A fragment's
// residual pairs are loaded before any of its stores (in place, a load issued after a store waits for it).
// RES16_IN / RES16_OUT (with F4_RES, #1944: the bf16 residual stream of #1483): at steps of that many rows or more (1: every step, no
// runtime test; 0: never) res is read / y is written as bf16 words (element (t, n) as 16-bit word t Y_STRIDE + n, rounded to nearest even
// after the f32 add), as gemm_fp8_native.cu's RES16_IN / RES16_OUT.
//
// F4_SK (#1961, docs/benchmarks/1961.md; the dense form with tensor copies): a stream-K tail without a change of any sum. Persistent
// blocks walking whole tiles leave SMs idle in the last round when the tile count is not a multiple of the grid (256 tiles of 256 x 128
// on 170 SMs: 2 rounds for 1.51 rounds of work; on 188: 1.36). Where the whole tiles would take at most F4_SKROUNDS rounds and leave at
// least F4_SKIDLE % of the last round's blocks idle, the blocks walk all but the last (tiles mod G) + G tiles as before and split the
// K steps of those evenly: block b takes the range [b U / G, (b + 1) U / G) of their U steps (split points within F4_SKMIN steps of a
// tile's edge move onto it where every block keeps more than one tile's steps), so a tile is split between at most two adjacent blocks.
// The block holding a tile's first steps (its head) computes them before the range's whole tiles and stores the raw f32 accumulators
// (skw, slot = that block: F4_BM x F4_BN floats in the fragment order, one float4 per accumulator quad and thread) and raises one flag per
// warp (skf, F4_CWARPS per slot); the block holding the tile's last steps (its tail) computes them last, starting its accumulators from the
// partial (each warp waits for its flag and resets it, so every launch leaves the flags zero), drops the partial's L2 lines without a
// write-back (discard.global.L2) and stores the tile. The MMA chain over K is the same as a whole tile's, with the f32 partial as the
// accumulator in between: the same results bit for bit (also row-invariant: no sum depends on the batch). Heads never wait, so every
// tail's head completes (the grid is at most one block per SM, all resident). F4_SKRECOMP (default: the dual form) recomputes the
// schedule from the grid at each change of item instead of holding it in registers.
//
// MULTI (2 or 3): the q / k / v group sharing x as one launch over the concatenated rows of its matrices (N all rows, MULTI_O1 /
// MULTI_O2 the members' first rows, multiples of F4_BN), each block's weight tile in one member, stored to that member's output.
//
// #1426 (docs/benchmarks/1426.md; the grouped single product with tensor copies, Qwen3-30B-A3B's down projection): F4_WHINT gives the
// weight copies an L2 evict-first policy, F4_YV stores bf16 rows by 16-byte stores, F4_FSKIP skips the 16-row fragments past a routing
// tile's rows, F4_ARES keeps a routing tile's activation rows resident while a block walks a range of consecutive tile ids, and F4_PP
// (with F4_ARES) runs two groups of computing warps in turn over those tiles. Each keeps the products and their sums: the same bits.
// #1953 (docs/benchmarks/1953.md): F4_EROWS (with F4_ARES and F4_YV) keeps the epilogue's row metadata across the weight tiles of a
// routing tile and computes all of a lane's rows (NM_EPI1's table loads) before the first store; the same bits.
// #1954 (docs/benchmarks/1954.md): F4_YT permutes the B fragments' weight rows so a lane's accumulators are consecutive columns of the
// bf16 rows (no quad transpose before the store), F4_EPIROW loads the epilogue's per-row operands (NM_EPI1R) once per routing tile.
// #1965 (docs/benchmarks/1965.md): F4_RLOADS releases a weight stage after the warp's last fragment loads of it instead of after its last
// products (the resident-row forms; partial routing tiles wait on the ring's turnaround); the same bits.
//
// Specialization macros: K, N, Y_STRIDE, F4_BM, F4_BN, F4_WM, F4_WN, F4_STAGES, F4_GS, F4_WP, DUAL, F4N_EPI2 (DUAL), F4_MINB, F4_MOE (with
// EXPERT_BYTES, S, MAXTILES, X_TOKEN, NM_EPI1, NM_EPI_FIELDS), MULTI, MULTI_O1, MULTI_O2, F4_PERSIST, F4_TMA, F4_QOUT, Y_BF16, F4_RES, F4_KADD,
// F4_WHINT, F4_YV, F4_FSKIP, F4_ARES, F4_PP, F4_EROWS, F4_EPIROW (NM_EPI_ROWS, NM_EPI_ROW, NM_EPI1R), F4_YT,
// F4_RLOADS. Grid: x = token tiles,
// y = weight tiles; F4_MOE: x = weight tiles, y = routing tiles (blocks past the tile count return); F4_PERSIST: x = blocks (at most the
// tiles); F4_TMA: (F4_WM x F4_WN x F4_PP + 1) warps.
#define SL_FAMILY_ARCH 1
#define SL_NVRTC_SASS 1

typedef unsigned char f4n_u8;
typedef unsigned short f4n_u16;
typedef unsigned int f4n_u32;
typedef unsigned long long f4n_u64;

// The FP4 activation rows of quantize_fp4.cu in groups of 128 rows: per group the rows' code bytes (K / 2 each), the scale plane (per
// 128 values of K a 1 KB block of the group's rows' 8 scale bytes) and the rows' f32 global scales; groups are F4_XGB bytes apart.
#define F4_XG 128u
#define F4_XGB ((f4n_u64)F4_XG * (K / 2 + K / 16 + 4))
#define F4_XSO ((f4n_u64)F4_XG * (K / 2))
#define F4_XGO ((f4n_u64)F4_XG * (K / 2 + K / 16))

#ifndef DUAL
#define DUAL 0
#endif
#ifndef F4_GS
#define F4_GS 0
#endif
#ifndef F4_MINB
#define F4_MINB 1
#endif
#ifndef F4_MOE
#define F4_MOE 0
#endif
#ifndef X_TOKEN
#define X_TOKEN 0
#endif
#ifndef MULTI
#define MULTI 0
#endif
#ifndef F4_QOUT
#define F4_QOUT 0
#endif
#ifndef F4_TMA
#define F4_TMA 0
#endif
#ifndef F4_PERSIST
#define F4_PERSIST F4_TMA
#endif
#ifndef Y_BF16
#define Y_BF16 0
#endif
#if Y_BF16 && F4_QOUT
#error "gemm_fp4_native: Y_BF16 without F4_QOUT"
#endif
#ifndef F4_RES
#define F4_RES 0
#endif
#if F4_RES && (DUAL || F4_QOUT || MULTI || Y_BF16 || F4_MOE)
#error "gemm_fp4_native: F4_RES needs a dense single product with an f32 store"
#endif
#ifndef RES16_IN
#define RES16_IN 0
#endif
#ifndef RES16_OUT
#define RES16_OUT 0
#endif
#if (RES16_IN || RES16_OUT) && !F4_RES
#error "gemm_fp4_native: RES16_IN / RES16_OUT without F4_RES"
#endif
// F4_SKARGS (the dense forms' launches, #1961): the parameters hold skw / skf (the stream-K partials and their flags) before T, in every
// variant of a launch, whether its tile takes the stream-K tail (F4_SK) or not.
#ifndef F4_SKARGS
#define F4_SKARGS 0
#endif
#ifndef F4_SK
#define F4_SK 0
#endif
#if F4_SK && !(F4_SKARGS && F4_TMA && !F4_MOE)
#error "gemm_fp4_native: F4_SK needs F4_SKARGS and the dense form with tensor copies"
#endif
// F4_SKMIN: the shortest piece of a split tile in K steps of F4_KS values (a split point closer to a tile's edge moves onto it).
#ifndef F4_SKMIN
#define F4_SKMIN ((K / 128) / 8 > 0 ? (K / 128) / 8 : 1)
#endif
// F4_SKROUNDS: the split applies where the whole tiles take at most this many rounds of the grid (F4_SKROUNDS - 1 whole ones). Beyond, the last round's idle SMs are a
// small part and the partials' traffic costs more than they gain (RTX 5090, dual [4096 -> 12288] x 2 at 3,072 rows, 14 rounds: 506 -> 518 µs).
#ifndef F4_SKROUNDS
#define F4_SKROUNDS 10
#endif
// F4_SKIDLE: ... and where at least this percentage of the last round's blocks would idle (dual [4096 -> 12288] x 2 at 1,536 rows, 6.8
// rounds: 252 -> 262 µs with the split; at 512 rows, 2.26 rounds: 100 -> 92).
#ifndef F4_SKIDLE
#define F4_SKIDLE 30
#endif
// F4_SKRECOMP: the schedule is recomputed at each change of item instead of held in registers (default: the dual form, see below).
#ifndef F4_SKRECOMP
#define F4_SKRECOMP DUAL
#endif
#ifndef F4_WP
#define F4_WP 0
#endif
// The cp.async form's activation scales by 16-byte copies of two adjacent rows' (#1268; the dense forms, whose tiles are adjacent rows of
// one group; the grouped form gathers its rows and copies 8 bytes per row). 0 keeps the 8-byte copies (A/B in the harness).
#ifndef F4_XS16
#define F4_XS16 (!F4_MOE && !F4_TMA)
#endif
#if F4_XS16 && F4_MOE
#error "gemm_fp4_native: F4_XS16 needs the dense forms' adjacent rows"
#endif
#if F4_WP && N % 128 != 0
#error "gemm_fp4_native: F4_WP needs N % 128 == 0"
#endif
#if MULTI && (DUAL || F4_MOE)
#error "gemm_fp4_native: MULTI with DUAL or F4_MOE"
#endif
#if defined(NM_EPI1) && (DUAL || !F4_MOE)
#error "gemm_fp4_native: NM_EPI1 needs F4_MOE without DUAL"
#endif
#if F4_PERSIST && F4_MOE && !F4_TMA
#error "gemm_fp4_native: F4_PERSIST with F4_MOE needs F4_TMA"
#endif
#if F4_TMA && !F4_PERSIST
#error "gemm_fp4_native: F4_TMA without F4_PERSIST"
#endif
// F4_WG (F4_TMA, computing warps a multiple of 4): the copy warp is the first of a whole producer warpgroup, which gives its registers to
// the computing warps (setmaxnreg: 40 / F4_WG_REGS per thread). Registers are allocated per SM sub-partition (16 K each, a CTA's warps
// round-robin over the four): with one copy warp, nine warps put three on one sub-partition and ptxas caps every thread at 168, which
// the 256 x 128 tile (128 accumulators per thread) exceeds; #1340.
#ifndef F4_WG
#define F4_WG 0
#endif
#if F4_WG && (!F4_TMA || F4_WM * F4_WN % 4 != 0)
#error "gemm_fp4_native: F4_WG needs F4_TMA and whole warpgroups of computing warps"
#endif
#ifndef F4_FSKIP
#define F4_FSKIP 0
#endif
// F4_EROWS (#1953, with F4_ARES and F4_YV): the single product's bf16 store (F4_YV) (1) loads the output rows and activation global scales
// of the lane's rows once per routing tile instead of once per tile (a block walks the routing tile's weight tiles; the rows are the
// same), and (2) computes the epilogue values of all the lane's rows before the first store, so NM_EPI1's table loads (the router
// weight of each row) are issued together instead of each after the previous row's stores. Qwen3-30B-A3B's down projection at 2,048
// tokens (harness of #1426, lognormal expert loads): 145 -> 130 µs per launch. The same operations: the same results bit for bit.
// F4_EPIROW (#1954, with F4_EROWS): the generated single-product epilogue's per-row operands (router weights: tables indexed by token and
// slot only) are loaded once per routing tile with the row metadata instead of once per weight tile: NM_EPI_ROWS operands NM_EPI_ROW(i,
// t, s), applied by NM_EPI1R(m0, e, n, r) (r: the row's operands), which computes the same as NM_EPI1.
#ifndef F4_EROWS
#define F4_EROWS 0
#endif
#ifndef F4_WG_REGS
#define F4_WG_REGS 232
#endif
#ifndef F4_WG_PREGS
#define F4_WG_PREGS 40
#endif
// Warps computing the tile; F4_TMA adds a copy warp (F4_WG: a producer warpgroup whose first warp copies).
// F4_PP (#1426, with F4_ARES): F4_PP groups of F4_WM x F4_WN computing warps take turns over the block's tiles (group g the tiles
// g, g + F4_PP, ... of its range), so one group's store overlaps the other's products ("ping-pong"); each tile is F4_BM x F4_BN, and
// each group has its own F4_STAGES / F4_PP stages, which the copy warp fills in the order of the tiles.
#ifndef F4_PP
#define F4_PP 1
#endif
#if F4_PP > 1 && !F4_ARES
#error "gemm_fp4_native: F4_PP needs F4_ARES"
#endif
#define F4_GWARPS (F4_WM * F4_WN)
// Stages per group: each group has its own ring (a waiter must never be two phases ahead of a stage, which one ring shared by groups
// walking different tiles allows).
#define F4_SG (F4_STAGES / F4_PP)
#if F4_STAGES % F4_PP != 0
#error "gemm_fp4_native: F4_STAGES must be a multiple of F4_PP"
#endif
#define F4_CWARPS (F4_GWARPS * F4_PP)
#define F4_THREADS ((F4_CWARPS + (F4_WG ? 4 : F4_TMA)) * 32)
#define F4_TM (F4_BM / F4_WM)
#define F4_TN (F4_BN / F4_WN)
#define F4_FM (F4_TM / 16)
#define F4_FN (F4_TN / 8)
// Weight block bytes, bytes of a 256-value step of a weight row, of a weight row, and the shared-memory stride of a B tile row.
#if F4_GS
#define F4_WBB 40
#else
#define F4_WBB 36
#endif
#define F4_WSTEP (F4_KS / 64 * F4_WBB)
#define F4_WRB ((f4n_u64)(K / 64) * F4_WBB)
// K values per stage (F4_TMA: 128, else 256), bytes of an activation row's part of a stage (its codes, swizzled, then the scales of all
// rows) and the stride of a B tile row (F4_TMA: 96 bytes from the 32-byte boundary at or before the step's 72 or 80; else 160).
#if F4_TMA
#define F4_KS 128
#define F4_XROW 72
#if F4_WP
#define F4_BROW 72
#else
#define F4_BROW 96
#endif
#else
#define F4_KS 256
#define F4_XROW 144
#if F4_WP
#define F4_BROW 144
#else
#define F4_BROW 160
#endif
#endif
#define F4_XCODES (F4_KS / 2)
// Bytes of a stage's activation part (the B tile follows) and of a stage. F4_TMA with F4_MOE and F4_WP: the B tile's code box lands
// with the 64-byte swizzle, whose pattern follows bits 7-8 of the shared-memory address, so the activation part and the stage are
// rounded up to 512 bytes (16- and 32-row routing tiles: 1,152 / 2,304 bytes of activations).
// F4_ARES (#1426; the grouped form with tensor copies): a routing tile's activation steps stay in shared memory (F4_AREG bytes before
// the ring: K / 128 steps of F4_XBYTES) while the block walks its weight tiles, so the stages hold only weight steps (F4_SX = 0).
#ifndef F4_ARES
#define F4_ARES 0
#endif
#if F4_ARES && !(F4_MOE && F4_TMA)
#error "gemm_fp4_native: F4_ARES needs the grouped form with tensor copies"
#endif
#if F4_TMA && F4_MOE && F4_WP
#define F4_XBYTES ((F4_BM * F4_XROW + 511) / 512 * 512)
#else
#define F4_XBYTES (F4_BM * F4_XROW)
#endif
// F4_YV (#1426): the single product's bf16 rows by 16-byte stores. A quad's four lanes hold the bf16 pairs of columns 8j + 2 c4 of a row
// (fragment j); four rotations of shuffles transpose each group of four fragments, so lane c4 holds columns 32q + 8 c4 .. + 7 and a quad
// writes 64 contiguous bytes of the row (two whole sectors) instead of 4-byte words that each fill half a sector per instruction. The same
// bf16 words.
#ifndef F4_YV
#define F4_YV (Y_BF16 && !DUAL && !F4_QOUT && F4_FN % 4 == 0 && N % 32 == 0 && Y_STRIDE % 8 == 0)
#endif
#if F4_EROWS && !(F4_ARES && F4_YV)
// Without resident rows or the 16-byte bf16 store, F4_EROWS has nothing to do.
#undef F4_EROWS
#define F4_EROWS 0
#endif
#ifndef F4_EPIROW
#define F4_EPIROW 1
#endif
#if F4_EPIROW && !(F4_EROWS && defined(NM_EPI1R))
#undef F4_EPIROW
#define F4_EPIROW 0
#endif
// F4_YT (#1954, F4_YV with planar weights from tensor copies, single product): the B fragments' 8 weight rows are permuted so that a
// lane's accumulators of the 4 fragments of a 32-column group are 8 consecutive columns (fragment j's local row x is column
// 32 (j / 4) + 8 (x / 2) + 2 (j % 4) + x % 2 of the warp's slice): the 16-byte bf16 store then takes each lane's own words, without
// the quad's word transpose (3 shuffles and ~13 selects per row). F4_YT = 2: 4 consecutive columns per pair of fragments (fragment j's
// local row x is column 32 (j / 4) + 16 ((j % 4) / 2) + 4 (x / 2) + 2 (j % 2) + x % 2), two 8-byte stores per row: the weight rows a
// fragment reads then fall into two of the 64-byte swizzle's four 16-byte columns instead of one (2-way instead of 4-way bank conflicts
// of the ldmatrix). Every output is the same product of the same operands: the same bits.
#ifndef F4_YT
#define F4_YT 0
#endif
#if F4_YT && !(F4_YV && F4_WP && F4_TMA && !DUAL)
// Without the 16-byte bf16 store, planar weights from tensor copies or with two products, F4_YT has nothing to do.
#undef F4_YT
#define F4_YT 0
#endif
#if F4_YT == 2
#define F4_BR(j, x) (wn * F4_TN + ((j) / 4) * 32 + (((j) % 4) >> 1) * 16 + ((x) >> 1) * 4 + ((j) & 1) * 2 + ((x) & 1))
#define F4_JC(j) (((j) / 4) * 32 + (((j) % 4) >> 1) * 16 + c4 * 4 + ((j) & 1) * 2)
#elif F4_YT
// Tile row of local row x of fragment j (the B side), and the column of the lane's first output of fragment j in the warp's slice.
#define F4_BR(j, x) (wn * F4_TN + ((j) / 4) * 32 + ((x) >> 1) * 8 + ((j) % 4) * 2 + ((x) & 1))
#define F4_JC(j) (((j) / 4) * 32 + c4 * 8 + ((j) % 4) * 2)
#else
#define F4_BR(j, x) (brow[j] + (x))
#define F4_JC(j) ((j) * 8 + c4 * 2)
#endif
// F4_RLOADS (#1965, F4_ARES with tensor copies): a stage is released after the warp's last fragment loads of it instead of after its
// last products. The resident-row forms' partial routing tiles have few products per stage, so their steps wait on the ring's
// turnaround (release, refill, landing); the release no longer waits for the stage's last MMAs.
#ifndef F4_RLOADS
#define F4_RLOADS F4_ARES
#endif
#if F4_RLOADS && !(F4_ARES && F4_TMA)
#undef F4_RLOADS
#define F4_RLOADS 0
#endif
#if F4_ARES
#define F4_SX 0
#define F4_AREG ((K / F4_KS) * F4_XBYTES)
#else
#define F4_SX F4_XBYTES
#define F4_AREG 0
#endif
// F4_EWS (#1953; F4_EROWS with planar NVFP4_GS weights, not DUAL): the last step's stage of a tile also holds the tile's weight rows' f32
// global scales (F4_BN floats after the weight step), copied with the step, so the store reads them from shared memory instead of
// loading them from the weight groups after the tile's products.
#ifndef F4_EWS
#define F4_EWS (F4_EROWS && F4_WP && F4_GS && !DUAL)
#endif
#if F4_EWS && !(F4_EROWS && F4_WP && F4_GS && !DUAL)
#error "gemm_fp4_native: F4_EWS needs F4_EROWS, planar NVFP4_GS weights and a single product"
#endif
#if F4_TMA && F4_MOE && F4_WP
#define F4_STAGE_BYTES ((F4_SX + F4_BN * F4_BROW + F4_EWS * F4_BN * 4 + 511) / 512 * 512)
#else
#define F4_STAGE_BYTES (F4_SX + F4_BN * F4_BROW)
#endif
#if F4_TMA && !F4_MOE && F4_STAGE_BYTES % 512 != 0
#error "gemm_fp4_native: F4_TMA stages must keep the 64-byte swizzle's 512-byte alignment"
#endif
#if F4_TMA && F4_MOE && (F4_STAGE_BYTES % 128 != 0 || F4_XBYTES % 128 != 0)
#error "gemm_fp4_native: F4_TMA with F4_MOE needs 128-byte aligned stages and weight boxes"
#endif
#if DUAL
#define F4_BOUT (F4_BN / 2)
#else
#define F4_BOUT F4_BN
#endif
#if F4_QOUT && (!DUAL || F4_TN != 32 || N % 256 != 0)
#error "gemm_fp4_native: F4_QOUT needs DUAL, 32 weight rows per warp and N % 256 == 0"
#endif
#if F4_FM < 1 || F4_FN < 1 || (DUAL && F4_TN % 16 != 0)
#error "gemm_fp4_native: tile too small for the warps"
#endif

#if F4_TMA
struct __align__(64) F4nTensorMap
{
    f4n_u64 opaque[16];
};
#endif

struct F4nParams
{
    const f4n_u8* x;
    const f4n_u8* w;
#if DUAL
    const f4n_u8* w2;
#endif
#if F4_MOE
    const f4n_u32* route;
#endif
    float* y;
#if F4_QOUT
    float* ys;
#endif
#if F4_RES
    const float* res;
#endif
#if F4_MOE && defined(NM_EPI_FIELDS)
    NM_EPI_FIELDS
#endif
#if MULTI
    const f4n_u8* w_1;
#if MULTI > 2
    const f4n_u8* w_2;
#endif
    float* y_1;
#if MULTI > 2
    float* y_2;
#endif
#endif
#if F4_SKARGS
    float* skw;
    f4n_u32* skf;
#endif
    f4n_u32 T;
#if F4_TMA
#if !F4_MOE
    F4nTensorMap mx;
#endif
    F4nTensorMap mw;
#if DUAL
    F4nTensorMap mw2;
#endif
#if MULTI
    F4nTensorMap mw_1;
#if MULTI > 2
    F4nTensorMap mw_2;
#endif
#endif
#endif
};

static __device__ __forceinline__ f4n_u32 f4n_smem(const void* p)
{
    return (f4n_u32)__cvta_generic_to_shared(p);
}

static __device__ __forceinline__ void f4n_cp16(f4n_u32 dst, const void* src)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}

static __device__ __forceinline__ void f4n_cp16ca(f4n_u32 dst, const void* src)
{
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}

static __device__ __forceinline__ void f4n_cp8(f4n_u32 dst, const void* src)
{
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(dst), "l"(src));
}

// The code bytes of activation row r, the 8 scale bytes of its 128-value step s, and its global scale (F4_XG-row groups, above).
static __device__ __forceinline__ const f4n_u8* f4n_xcodes(const f4n_u8* x, f4n_u32 r)
{
    return x + (f4n_u64)(r / F4_XG) * F4_XGB + (f4n_u64)(r % F4_XG) * (K / 2);
}

static __device__ __forceinline__ const f4n_u8* f4n_xscales(const f4n_u8* x, f4n_u32 r, f4n_u32 s)
{
    return x + (f4n_u64)(r / F4_XG) * F4_XGB + F4_XSO + (f4n_u64)s * (F4_XG * 8) + (r % F4_XG) * 8;
}

static __device__ __forceinline__ float f4n_xscale(const f4n_u8* x, f4n_u32 r)
{
    return *(const float*)(x + (f4n_u64)(r / F4_XG) * F4_XGB + F4_XGO + (r % F4_XG) * 4);
}

static __device__ __forceinline__ void f4n_commit()
{
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int Pending>
static __device__ __forceinline__ void f4n_wait()
{
    asm volatile("cp.async.wait_group %0;\n" :: "n"(Pending));
}

static __device__ __forceinline__ void f4n_ldsm4(f4n_u32 addr, f4n_u32* r)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

static __device__ __forceinline__ f4n_u32 f4n_lds(f4n_u32 addr)
{
    f4n_u32 v;
    asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr));
    return v;
}

// Predicated global stores of two (8-byte aligned) or one f32 (live: store, else nothing). The f32 store writes through these instead
// of branching on each lane's row (#1274): ptxas moved the tile's last mma.sync of a fragment into both sides of such a branch (the
// accumulators are read only there), and on a partial tile the lanes of a warp split there, so each half-warp ran its own copy of the
// warp-collective MMA (garbage products, or a hang at its WARPSYNC). The 128 x 128 grouped tile with 2 x 4 warps and NVFP4_GS
// (K = 256, one K step) did that on partial routing tiles (Fp4GemmTests.RoutedExperts); with predicated stores there is no branch.
static __device__ __forceinline__ void f4n_st2(float* a, float v0, float v1, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %3, 0;\n @q st.global.v2.f32 [%0], {%1, %2};\n}\n"
                 :: "l"(a), "f"(v0), "f"(v1), "r"((f4n_u32)live) : "memory");
}

static __device__ __forceinline__ void f4n_st1(float* a, float v, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q st.global.f32 [%0], %1;\n}\n" :: "l"(a), "f"(v), "r"((f4n_u32)live) : "memory");
}

#if Y_BF16 || RES16_OUT
// Y_BF16 / RES16_OUT: v0, v1 rounded to bf16 (to nearest even) as one 32-bit word, v0 in the low half (element n, then n + 1).
static __device__ __forceinline__ void f4n_sth2(f4n_u16* a, float v0, float v1, bool live)
{
    asm volatile("{\n .reg .pred q;\n .reg .b32 h;\n setp.ne.u32 q, %3, 0;\n cvt.rn.bf16x2.f32 h, %2, %1;\n @q st.global.b32 [%0], h;\n}\n"
                 :: "l"(a), "f"(v0), "f"(v1), "r"((f4n_u32)live) : "memory");
}

static __device__ __forceinline__ void f4n_sth1(f4n_u16* a, float v, bool live)
{
    asm volatile("{\n .reg .pred q;\n .reg .b16 h;\n setp.ne.u32 q, %2, 0;\n cvt.rn.bf16.f32 h, %1;\n @q st.global.b16 [%0], h;\n}\n"
                 :: "l"(a), "f"(v), "r"((f4n_u32)live) : "memory");
}

// v0, v1 rounded to bf16 (to nearest even) as one 32-bit word, v0 in the low half (as f4n_sth2).
static __device__ __forceinline__ f4n_u32 f4n_bf16x2(float v0, float v1)
{
    f4n_u32 h;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(h) : "f"(v0), "f"(v1));
    return h;
}

// A predicated 8-byte global store (8-byte aligned; F4_YT = 2), as f4n_st4.
static __device__ __forceinline__ void f4n_st2w(void* a, f4n_u32 w0, f4n_u32 w1, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %3, 0;\n @q st.global.v2.b32 [%0], {%1, %2};\n}\n" :: "l"(a), "r"(w0), "r"(w1), "r"((f4n_u32)live));
}

// A predicated 16-byte global store (16-byte aligned). No memory clobber: nothing in the kernel reads y, so the loads of later rows'
// epilogue tables may be issued before it (#1426).
static __device__ __forceinline__ void f4n_st4(void* a, f4n_u32 w0, f4n_u32 w1, f4n_u32 w2, f4n_u32 w3, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %5, 0;\n @q st.global.v4.b32 [%0], {%1, %2, %3, %4};\n}\n"
                 :: "l"(a), "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"((f4n_u32)live));
}
#endif

#if F4_QOUT
// Bytes between the groups of 128 FP4 rows of y (rows of N values).
#define F4_QGB ((f4n_u64)F4_XG * (N / 2 + N / 16 + 4))

// The byte of two E2M1 codes (round to nearest even, saturating): lo in the low nibble, hi in the high one.
static __device__ __forceinline__ f4n_u32 f4n_e2m1x2(float lo, float hi)
{
    f4n_u16 r;
    asm("{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %1, %2;\ncvt.u16.u8 %0, t;\n}" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
}

// The values of the two E2M1 codes of byte c (low nibble first; cvt.rn.f16x2.e2m1x2: exact in f16).
static __device__ __forceinline__ float2 f4n_e2m1x2_value(f4n_u32 c)
{
    float lo, hi;
    asm("{\n.reg .b8 t;\n.reg .b32 h;\n.reg .b16 l, u;\ncvt.u8.u32 t, %2;\ncvt.rn.f16x2.e2m1x2 h, t;\nmov.b32 {l, u}, h;\n"
        "cvt.f32.f16 %0, l;\ncvt.f32.f16 %1, u;\n}" : "=f"(lo), "=f"(hi) : "r"(c));
    return make_float2(lo, hi);
}

// One lane's part of a group's choice between the scales amax / 6 and amax / 4 (i6 = 6 / amax, i4 = 4 / amax): the code bytes of its
// values a0, b0 (byte 2 c4: values 2 c4, 2 c4 + 8) and a1, b1 (byte 2 c4 + 1) at both scales (c6, c4: the two bytes, low first), and
// 4 s6 - 9 s4 of their squared errors in units of each scale. Every operation is explicit (no contraction left to the compiler):
// quantize_fp4.cu (Q4N_EXACT) codes the rows of the steps without this store with this very function, bit for bit (#1476), and
// attn_prefill_native.cu's FN_F4OUT store holds the same text as fn_qerr (#1900): change the three together.
static __device__ __forceinline__ float f4n_qerr(float a0, float b0, float a1, float b1, float i6, float i4, f4n_u32& c6, f4n_u32& c4)
{
    const f4n_u32 p0 = f4n_e2m1x2(__fmul_rn(a0, i6), __fmul_rn(b0, i6)), p1 = f4n_e2m1x2(__fmul_rn(a1, i6), __fmul_rn(b1, i6));
    const f4n_u32 q0 = f4n_e2m1x2(__fmul_rn(a0, i4), __fmul_rn(b0, i4)), q1 = f4n_e2m1x2(__fmul_rn(a1, i4), __fmul_rn(b1, i4));
    const float2 v0 = f4n_e2m1x2_value(p0), v1 = f4n_e2m1x2_value(p1), u0 = f4n_e2m1x2_value(q0), u1 = f4n_e2m1x2_value(q1);
    const float d0 = fmaf(a0, i6, -v0.x), d1 = fmaf(b0, i6, -v0.y), d2 = fmaf(a1, i6, -v1.x), d3 = fmaf(b1, i6, -v1.y);
    const float e0 = fmaf(a0, i4, -u0.x), e1 = fmaf(b0, i4, -u0.y), e2 = fmaf(a1, i4, -u1.x), e3 = fmaf(b1, i4, -u1.y);
    const float s6 = fmaf(d3, d3, fmaf(d2, d2, fmaf(d1, d1, __fmul_rn(d0, d0))));
    const float s4 = fmaf(e3, e3, fmaf(e2, e2, fmaf(e1, e1, __fmul_rn(e0, e0))));
    c6 = p0 | (p1 << 8);
    c4 = q0 | (q1 << 8);
    return fmaf(4.0f, s6, __fmul_rn(-9.0f, s4));
}
#endif

// c += A * B with the 16-value scales sa (this lane's row of A: lanes 4g + 0 / 4g + 1 give rows g / g + 8) and sb (lane 4n: column n).
static __device__ __forceinline__ void f4n_mma(float* c, const f4n_u32* a, f4n_u32 b0, f4n_u32 b1, f4n_u32 sa, f4n_u32 sb)
{
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

#ifndef F4_KADD
#define F4_KADD 0
#endif

// F4_KADD (#1361, measurement switch SHARPLIGHT_NATIVE_FP4_MMA_ADD=1): every MMA multiplies into zeroed registers and its 64-value
// sums are added to the accumulators by f32 adds (round to nearest) instead of keeping the whole K in the tensor-core accumulator
// (benchmarks/1361.md: against exact sums the error stops growing with K, at +17-42 % of the GEMM's time on the RTX 5090). Off by default.
static __device__ __forceinline__ void f4n_mma_acc(float* c, const f4n_u32* a, f4n_u32 b0, f4n_u32 b1, f4n_u32 sa, f4n_u32 sb)
{
#if F4_KADD
    float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    f4n_mma(part, a, b0, b1, sa, sb);
#pragma unroll
    for (int e = 0; e < 4; e++)
    {
        c[e] += part[e];
    }
#else
    f4n_mma(c, a, b0, b1, sa, sb);
#endif
}

// Byte offset of 16-byte code chunk c of activation row r in a stage (chunk c ^ (r % 8): conflict-free ldmatrix; a sector's two
// chunks 2j, 2j + 1 stay a pair).
static __device__ __forceinline__ f4n_u32 f4n_swz(f4n_u32 r, f4n_u32 c)
{
    return r * 128u + ((c ^ (r & 7u)) << 4);
}

#if F4_TMA
static __device__ __forceinline__ void f4n_bar_wait(f4n_u32 bar, f4n_u32 parity)
{
    asm volatile("{\n .reg .pred p;\n F4N_WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra F4N_WAIT_%=;\n}\n"
                 :: "r"(bar), "r"(parity) : "memory");
}

// Destination space of the tensor copies: the block's own shared memory (PTX 8.6, CUDA 12.8; see gemm_fp8_tma.cu F8N_DST).
#if __CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8)
#define F4N_DST "shared::cta"
#else
#define F4N_DST "shared::cluster"
#endif

static __device__ __forceinline__ void f4n_tma2(f4n_u32 dst, const F4nTensorMap* map, int c0, int c1, f4n_u32 bar)
{
    asm volatile("cp.async.bulk.tensor.2d." F4N_DST ".global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                 :: "r"(dst), "l"((f4n_u64)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}

static __device__ __forceinline__ void f4n_tma3(f4n_u32 dst, const F4nTensorMap* map, int c0, int c1, int c2, f4n_u32 bar)
{
    asm volatile("cp.async.bulk.tensor.3d." F4N_DST ".global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"
                 :: "r"(dst), "l"((f4n_u64)map), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}

// F4_WHINT (#1426): the weight copies of the tensor-copy form carry an L2 evict-first policy. A launch streams its weights once (an MoE
// layer's expert stacks: 114 MB on Qwen3-30B-A3B's down projection, nearly the whole 128 MB L2), so without the hint they evict the rows
// the launch stores and its reader then loads them from DRAM; with it the stored rows stay in L2 for the reader (and the next layer's
// store to the same arena rows finds them there).
#ifndef F4_WHINT
#define F4_WHINT 0
#endif

static __device__ __forceinline__ f4n_u64 f4n_evict_first()
{
    f4n_u64 pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
}

static __device__ __forceinline__ void f4n_tma3h(f4n_u32 dst, const F4nTensorMap* map, int c0, int c1, int c2, f4n_u32 bar, f4n_u64 pol)
{
    asm volatile("cp.async.bulk.tensor.3d." F4N_DST ".global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                 :: "r"(dst), "l"((f4n_u64)map), "r"(c0), "r"(c1), "r"(c2), "r"(bar), "l"(pol) : "memory");
}

static __device__ __forceinline__ void f4n_tma2h(f4n_u32 dst, const F4nTensorMap* map, int c0, int c1, f4n_u32 bar, f4n_u64 pol)
{
    asm volatile("cp.async.bulk.tensor.2d." F4N_DST ".global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
                 :: "r"(dst), "l"((f4n_u64)map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}

static __device__ __forceinline__ void f4n_bulkh(f4n_u32 dst, const void* src, f4n_u32 bytes, f4n_u32 bar, f4n_u64 pol)
{
    asm volatile("cp.async.bulk." F4N_DST ".global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                 :: "r"(dst), "l"((f4n_u64)src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}

#if F4_WHINT
// The weight copies with the evict-first policy pol (issueW).
#define F4_WTMA3(dst, map, c0, c1, c2, bar) f4n_tma3h(dst, map, c0, c1, c2, bar, pol)
#define F4_WTMA2(dst, map, c0, c1, bar) f4n_tma2h(dst, map, c0, c1, bar, pol)
#define F4_WBULK(dst, src, bytes, bar) f4n_bulkh(dst, src, bytes, bar, pol)
#else
#define F4_WTMA3(dst, map, c0, c1, c2, bar) f4n_tma3(dst, map, c0, c1, c2, bar)
#define F4_WTMA2(dst, map, c0, c1, bar) f4n_tma2(dst, map, c0, c1, bar)
#define F4_WBULK(dst, src, bytes, bar) f4n_bulk(dst, src, bytes, bar)
#endif

// A bulk copy of bytes (a multiple of 16) from 16-byte aligned global memory, counted by bar.
static __device__ __forceinline__ void f4n_bulk(f4n_u32 dst, const void* src, f4n_u32 bytes, f4n_u32 bar)
{
    asm volatile("cp.async.bulk." F4N_DST ".global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"(dst), "l"((f4n_u64)src), "r"(bytes), "r"(bar) : "memory");
}
#endif

#if F4_WP
// The position of B tile row r in a stage's planar scales (8 bytes per row per 128 values, F4_BN rows per 128 values): the tile's rows of
// w, then (DUAL) those of w2. The tensor copies' B tile is in that order; the cp.async form's DUAL tile alternates 8-row groups.
static __device__ __forceinline__ f4n_u32 f4n_wsi(f4n_u32 r)
{
#if DUAL && !F4_TMA
    return ((r >> 3) & 1) * F4_BOUT + (r >> 4) * 8 + (r & 7);
#else
    return r;
#endif
}

// Planar weights (WeightRepack.Nvfp4Planar): groups of 128 rows F4_WGB bytes apart, each [codes][scale plane][F4_GS: the rows' f32 g]
// with the offsets of the activation groups. NVFP4P: the source blocks' bytes (128 * F4_WRB); NVFP4P_GS: the activation groups' size
// 128 * (K / 2 + K / 16 + 4), not the source's 40 bytes per 64 values (#1269).
#if F4_GS
#define F4_WGB F4_XGB
#else
#define F4_WGB ((f4n_u64)F4_XG * F4_WRB)
#endif

static __device__ __forceinline__ const f4n_u8* f4n_wcodes(const f4n_u8* w, f4n_u32 n)
{
    return w + (f4n_u64)(n / F4_XG) * F4_WGB + (f4n_u64)(n % F4_XG) * (K / 2);
}

static __device__ __forceinline__ const f4n_u8* f4n_wscales(const f4n_u8* w, f4n_u32 n, f4n_u32 s)
{
    return w + (f4n_u64)(n / F4_XG) * F4_WGB + F4_XSO + (f4n_u64)s * (F4_XG * 8) + (n % F4_XG) * 8;
}
#endif

// Weight matrix row of B tile row r of the block's matrices w / w2 (rows past the matrix are clamped: their outputs are never stored).
static __device__ __forceinline__ const f4n_u8* f4n_wrow(const f4n_u8* w, const f4n_u8* w2, f4n_u32 n0, f4n_u32 r, f4n_u32 nb)
{
#if DUAL
    w = ((r >> 3) & 1) ? w2 : w;
    f4n_u32 row = min(n0 + (r >> 4) * 8 + (r & 7), nb - 1);
#else
    f4n_u32 row = min(n0 + r, nb - 1);
#endif
    return w + (f4n_u64)row * F4_WRB;
}

// The second-level scale of weight row n of w (1 for NVFP4).
static __device__ __forceinline__ float f4n_wscale(const f4n_u8* w, f4n_u32 n)
{
#if F4_WP && F4_GS
    return *(const float*)(w + (f4n_u64)(n / F4_XG) * F4_WGB + F4_XGO + (n % F4_XG) * 4);
#elif F4_WP
    return 1.0f;
#elif F4_GS
    return *(const float*)(w + (f4n_u64)n * F4_WRB);
#else
    return 1.0f;
#endif
}

// The tile a block computes: token rows from t0 (F4_MOE: the routing tile's rows in xrows / yrows), weight rows from n0 of the member
// matrices wb / wb2 (nb rows), outputs into yb (ys floats per row).
struct F4nTile
{
    f4n_u32 t0, n0, nb, ys;
#if F4_MOE
    // The routing tile's expert, first sorted position and rows (moe_route).
    f4n_u32 expert, offset, rows;
#endif
    const f4n_u8* wb;
    const f4n_u8* wb2;
    float* yb;
};

#if F4_MOE
// Sorted item list of the routing words (moe_route: [0] tile count, [1 + 3i] {expert, offset, rows}, [F4_ROWBASE + o] item).
#define F4_ROWBASE (1 + 3 * MAXTILES)

// Tile id of gx routing tiles x gy weight tiles (F4_PERSIST): groups of 16 routing tiles walk all weight tiles, as f4n_tile.
static __device__ __forceinline__ F4nTile f4n_moe_tile(const F4nParams& p, f4n_u32 id, f4n_u32 gx, f4n_u32 gy)
{
#if F4_ARES
    // F4_ARES: the weight tiles of a routing tile are consecutive ids (blocks walk ranges of ids and keep the routing tile's rows).
    const f4n_u32 rt = id / gy;
    F4nTile t;
    t.t0 = 0;
    t.n0 = id % gy * F4_BOUT;
#else
    const f4n_u32 groupBlocks = 16 * gy;
    const f4n_u32 first = id / groupBlocks * 16, groupRows = min(gx - first, 16u);
    const f4n_u32 rt = first + id % groupBlocks % groupRows;
    F4nTile t;
    t.t0 = 0;
    t.n0 = id % groupBlocks / groupRows * F4_BOUT;
#endif
    t.nb = N;
    t.ys = Y_STRIDE;
    t.yb = p.y;
    t.expert = p.route[1 + 3 * rt];
    t.offset = p.route[2 + 3 * rt];
    t.rows = p.route[3 + 3 * rt];
    t.wb = p.w + (f4n_u64)t.expert * EXPERT_BYTES;
#if DUAL
    t.wb2 = p.w2 + (f4n_u64)t.expert * EXPERT_BYTES;
#else
    t.wb2 = t.wb;
#endif
    return t;
}
#endif

#if !F4_MOE
// Tile id of gx token tiles x gy weight tiles: groups of 16 token tiles walk all weight tiles, so the group's activations stay in L2
// while the weights stream.
static __device__ __forceinline__ F4nTile f4n_tile(const F4nParams& p, f4n_u32 id, f4n_u32 gx, f4n_u32 gy)
{
    const f4n_u32 groupBlocks = 16 * gy;
    const f4n_u32 first = id / groupBlocks * 16, groupRows = min(gx - first, 16u);
    F4nTile t;
    t.t0 = (first + id % groupBlocks % groupRows) * F4_BM;
    f4n_u32 n0 = id % groupBlocks / groupRows * F4_BOUT, nb = N, ys = Y_STRIDE;
    const f4n_u8* wb = p.w;
    float* yb = p.y;
#if MULTI
    // The member matrix the weight tile lies in: rows [0, MULTI_O1) of w into y, [MULTI_O1, MULTI_O2) of w_1 into y_1, the rest of
    // w_2 into y_2 (dense rows of each member's width).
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
    t.n0 = n0;
    t.nb = nb;
    t.ys = ys;
    t.wb = wb;
#if DUAL
    t.wb2 = p.w2;
#else
    t.wb2 = wb;
#endif
    t.yb = yb;
    return t;
}
#endif

#if F4_TMA
#define F4_PARAM const __grid_constant__ F4nParams
#define F4_SMEM_ALIGN 1024
#else
#define F4_PARAM F4nParams
#define F4_SMEM_ALIGN 128
#endif

extern "C" __global__ void __launch_bounds__(F4_THREADS, F4_MINB) gemm_fp4_native(F4_PARAM p)
{
    extern __shared__ __align__(F4_SMEM_ALIGN) f4n_u8 smem[];
    const f4n_u32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // The warp's position in its group's tile (F4_PP: groups of F4_GWARPS warps, group pg).
    const f4n_u32 pg = warp / F4_GWARPS, wm = warp % F4_GWARPS / F4_WN, wn = warp % F4_WN;
    const f4n_u32 nk = K / F4_KS;
    F4nTile ct;
#if F4_MOE && F4_PERSIST
    // Persistent blocks over (routing tile, weight tile): the routing words come from the launch before, so the tile count, the
    // experts and the item rows are known only after the wait. The rows of a tile are read from the sorted item list where needed.
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    const f4n_u32 gx = p.route[0], gy = (N + F4_BOUT - 1) / F4_BOUT, tiles = gx * gy;
#if F4_ARES
    // A range of consecutive ids per block (whole routing tiles' weight tiles, so the block's activation rows change rarely).
    const f4n_u32 stride = 1, tend = (f4n_u32)((f4n_u64)tiles * (blockIdx.x + 1) / gridDim.x);
    f4n_u32 cid = (f4n_u32)((f4n_u64)tiles * blockIdx.x / gridDim.x);
#else
    const f4n_u32 stride = gridDim.x, tend = tiles;
    f4n_u32 cid = blockIdx.x;
#endif
    if (cid >= tend)
    {
        return;
    }

    ct = f4n_moe_tile(p, cid, gx, gy);
    auto xrow = [&](const F4nTile& t, f4n_u32 r) {
        f4n_u32 item = p.route[F4_ROWBASE + t.offset + min(r, t.rows - 1)];
        return X_TOKEN ? item / S : item;
    };
    // Rows past the routing tile's rows are not copied (#1688, as the dense forms' rows past T, #1176): they are never stored, and at
    // decode most experts get 1-few rows, so the clamped copies fetched the tile's last row F4_BM - rows times. xrow keeps its clamp for
    // the epilogue's scale reads.
    auto xlive = [&](const F4nTile& t, f4n_u32 r) { return r < t.rows; };
    auto yrow = [&](const F4nTile& t, f4n_u32 r) { return r < t.rows ? p.route[F4_ROWBASE + t.offset + r] : ~0u; };
#elif F4_MOE
    // Activation row read by each tile row, and output row it stores (~0u: none).
    __shared__ f4n_u32 xrows[F4_BM], yrows[F4_BM];
    // Grid x = weight tiles, y = routing tiles (moe_route: [0] tile count, [1 + 3i] {expert, offset, rows}, [1 + 3 MAXTILES + o] item).
    // The routing words come from the launch before, so this block waits for it before anything else.
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    if (blockIdx.y >= p.route[0])
    {
        return;
    }

    const f4n_u32 expert = p.route[1 + 3 * blockIdx.y], offset = p.route[2 + 3 * blockIdx.y], tileRows = p.route[3 + 3 * blockIdx.y];
    ct.t0 = 0;
    ct.expert = expert;
    ct.offset = offset;
    ct.rows = tileRows;
    ct.n0 = blockIdx.x * F4_BOUT;
    ct.nb = N;
    ct.ys = Y_STRIDE;
    ct.yb = p.y;
    ct.wb = p.w + (f4n_u64)expert * EXPERT_BYTES;
#if DUAL
    ct.wb2 = p.w2 + (f4n_u64)expert * EXPERT_BYTES;
#else
    ct.wb2 = ct.wb;
#endif
    for (f4n_u32 r = tid; r < F4_BM; r += F4_THREADS)
    {
        f4n_u32 item = p.route[1 + 3 * MAXTILES + offset + min(r, tileRows - 1)];
        xrows[r] = X_TOKEN ? item / S : item;
        yrows[r] = r < tileRows ? item : ~0u;
    }
    __syncthreads();
    // One tile per block.
    auto xrow = [&](const F4nTile&, f4n_u32 r) { return xrows[r]; };
    // Rows past the routing tile's rows are not copied (#1688; xrows keeps the clamp for the epilogue's scale reads).
    auto xlive = [&](const F4nTile& t, f4n_u32 r) { return r < t.rows; };
    auto yrow = [&](const F4nTile&, f4n_u32 r) { return yrows[r]; };
#else
#if F4_PERSIST
    // Persistent blocks (a 1-D grid of at most the tile count) walk the tiles blockIdx.x, + gridDim.x, ...; the copies of a block's
    // next tile run under the current tile's last step and its store.
    const f4n_u32 gx = (p.T + F4_BM - 1) / F4_BM, gy = (N + F4_BOUT - 1) / F4_BOUT, tiles = gx * gy, stride = gridDim.x, tend = tiles;
    f4n_u32 cid = blockIdx.x;
    if (cid >= tiles)
    {
        return;
    }
#else
    // Grid x = token tiles, y = weight tiles; one tile per block.
    const f4n_u32 gx = gridDim.x, gy = gridDim.y, cid = blockIdx.y * gridDim.x + blockIdx.x;
#endif
#if F4_SK
    // The stream-K schedule (F4_SK): skd whole tiles cid, cid + G, ..., then the steps [slo, shi) of the tiles from skBase: the head of
    // tile skBase + shi / nk (its steps before shi % nk), the whole tiles, the tail of tile skBase + slo / nk (its steps from slo % nk).
    // Without a split (tiles a multiple of the grid, or too few for whole pieces) every tile is whole, as without F4_SK.
#if F4_SKRECOMP
    // The schedule's words (skd whole tiles, skBase, slo, shi) are recomputed from the grid at each change of item (a few per block)
    // instead of living in registers through the products: the grid's size and index come from volatile reads, which the compiler
    // cannot hoist. With them in registers the dual form's FP4 row store spilled 128 instead of 16 bytes and ran 1-2 % slower also unsplit.
    auto skSched = [&](f4n_u32& skd, f4n_u32& skBase, f4n_u32& slo, f4n_u32& shi) {
        f4n_u32 G, b;
        asm volatile("mov.u32 %0, %%nctaid.x;\n" : "=r"(G));
        asm volatile("mov.u32 %0, %%ctaid.x;\n" : "=r"(b));
        const f4n_u32 n = ((p.T + F4_BM - 1) / F4_BM) * ((N + F4_BOUT - 1) / F4_BOUT), q = n / G, rem = n % G;
        skd = (n - 1 - b) / G + 1;
        skBase = slo = shi = 0;
        if (rem != 0 && q >= 1 && q < F4_SKROUNDS && (G - rem) * 100 >= G * F4_SKIDLE)
        {
            // The last round's tiles and one round more: at least one tile's steps per block (U > G nk), and the split points move onto
            // a tile's edge within F4_SKMIN steps only where every block keeps more than nk steps.
            const f4n_u32 units = (rem + G) * nk, minp = units >= G * (nk + 2 * F4_SKMIN) ? F4_SKMIN : 1;
            auto snap = [&](f4n_u32 u) {
                const f4n_u32 k = u % nk;
                return k < minp ? u - k : nk - k < minp ? u - k + nk : u;
            };
            skd = q - 1;
            skBase = skd * G;
            slo = snap((f4n_u32)((f4n_u64)units * b / G));
            shi = snap((f4n_u32)((f4n_u64)units * (b + 1) / G));
        }
    };
    // Items of the block: skd whole tiles, the head, the range's whole tiles, the tail.
    auto skItems = [&]() {
        f4n_u32 skd, skBase, slo, shi;
        skSched(skd, skBase, slo, shi);
        const f4n_u32 skTail = slo % nk != 0 ? 1u : 0u;
        return skd + (shi % nk != 0 ? 1u : 0u) + (shi / nk - slo / nk - skTail) + skTail;
    };
    // Item i of the block: its tile id, first and end step, and kind (0 a whole tile, 1 a head: store the partial, 2 a tail: start from
    // the partial of the block before).
    auto skItem = [&](f4n_u32 i, f4n_u32& id, f4n_u32& k0, f4n_u32& k1, f4n_u32& kind) {
        f4n_u32 skd, skBase, slo, shi;
        skSched(skd, skBase, slo, shi);
        const f4n_u32 skHead = shi % nk != 0 ? 1u : 0u, skTail = slo % nk != 0 ? 1u : 0u, skFirst = slo / nk + skTail;
        k0 = 0;
        k1 = nk;
        kind = 0;
        if (i < skd)
        {
            id = cid + i * stride;
            return;
        }
        i -= skd;
        if (skHead)
        {
            if (i == 0)
            {
                id = skBase + shi / nk;
                k1 = shi % nk;
                kind = 1;
                return;
            }
            i--;
        }
        if (i < shi / nk - skFirst)
        {
            id = skBase + skFirst + i;
            return;
        }
        id = skBase + slo / nk;
        k0 = slo % nk;
        kind = 2;
    };
#else
    // F4_SKRECOMP 0: the schedule's words in registers (the single and multi-output forms: recomputing them cost [4096 -> 4096] at 8,192
    // rows 289 -> 336 µs, RTX 5090).
    f4n_u32 skd = (tiles - 1 - cid) / stride + 1, skBase = 0, slo = 0, shi = 0;
    {
        const f4n_u32 q = tiles / stride, rem = tiles % stride;
        if (rem != 0 && q >= 1 && q < F4_SKROUNDS && (stride - rem) * 100 >= stride * F4_SKIDLE)
        {
            // The last round's tiles and one round more: at least one tile's steps per block (U > G nk), and the split points move onto
            // a tile's edge within F4_SKMIN steps only where every block keeps more than nk steps.
            const f4n_u32 units = (rem + stride) * nk, minp = units >= stride * (nk + 2 * F4_SKMIN) ? F4_SKMIN : 1;
            auto snap = [&](f4n_u32 u) {
                const f4n_u32 k = u % nk;
                return k < minp ? u - k : nk - k < minp ? u - k + nk : u;
            };
            skd = q - 1;
            skBase = skd * stride;
            slo = snap((f4n_u32)((f4n_u64)units * cid / stride));
            shi = snap((f4n_u32)((f4n_u64)units * (cid + 1) / stride));
        }
    }
    const f4n_u32 skHead = shi % nk != 0 ? 1u : 0u, skTail = slo % nk != 0 ? 1u : 0u, skFirst = slo / nk + skTail;
    const f4n_u32 skWhole = shi / nk - skFirst, items = skd + skHead + skWhole + skTail;
    auto skItems = [&]() { return items; };
    // Item i of the block: its tile id, first and end step, and kind (0 a whole tile, 1 a head: store the partial, 2 a tail: start from
    // the partial of the block before).
    auto skItem = [&](f4n_u32 i, f4n_u32& id, f4n_u32& k0, f4n_u32& k1, f4n_u32& kind) {
        k0 = 0;
        k1 = nk;
        kind = 0;
        if (i < skd)
        {
            id = cid + i * stride;
            return;
        }
        i -= skd;
        if (skHead)
        {
            if (i == 0)
            {
                id = skBase + shi / nk;
                k1 = shi % nk;
                kind = 1;
                return;
            }
            i--;
        }
        if (i < skWhole)
        {
            id = skBase + skFirst + i;
            return;
        }
        id = skBase + slo / nk;
        k0 = slo % nk;
        kind = 2;
    };
#endif
    // The computing side's item: index cit, tile id cti, steps [ckb, cke), kind ckind.
    f4n_u32 cit = 0, cti, ckb0, cke, ckind;
    skItem(0, cti, ckb0, cke, ckind);
    ct = f4n_tile(p, cti, gx, gy);
#else
    ct = f4n_tile(p, cid, gx, gy);
#endif
    auto xrow = [&](const F4nTile& t, f4n_u32 r) { return min(t.t0 + r, p.T - 1); };
    // Rows past T are not copied (#1176): their products are never stored (each output row depends on its own A row only), and every
    // block copying the clamped last row makes its bytes an L2 hot spot (dual [4096 -> 12288] x 2 in 16-row tiles of 32 weight rows,
    // RTX PRO 6000: 9 rows 54.1 -> 41.8 µs, 12 rows 46.7 -> 42.0).
    auto xlive = [&](const F4nTile& t, f4n_u32 r) { return t.t0 + r < p.T; };
    auto yrow = [&](const F4nTile& t, f4n_u32 r) { return t.t0 + r < p.T ? t.t0 + r : ~0u; };
#endif
#if F4_PERSIST
    // Steps of all this block's tiles: one pipeline over them.
#if F4_SK
    f4n_u32 total;
    {
#if F4_SKRECOMP
        f4n_u32 skd, skBase, slo, shi;
        skSched(skd, skBase, slo, shi);
#endif
        total = skd * nk + (shi - slo);
    }
#else
    const f4n_u32 total = ((tend - 1 - cid) / stride + 1) * nk;
#endif
#endif

    // The weight bytes of step kb of tile t into stage s: 9 (NVFP4) or 10 (NVFP4_GS) 16-byte chunks per row. An NVFP4 step starting on
    // the second half of a sector lands 16 bytes into its row, so sector halves share a granule.
    auto loadW = [&](f4n_u32 s, f4n_u32 kb, const F4nTile& t) {
        const f4n_u32 base = f4n_smem(smem + s * F4_STAGE_BYTES) + F4_XBYTES;
#if F4_WP
        // Planar weights: 8 code chunks per row (swizzled, as the activations'), then per 128-value half of the step the tile's rows'
        // scales, which lie together in the scale plane (rows n0 .. n0 + F4_BOUT - 1 of each matrix: whole 16-byte chunks, as the
        // planar layout needs N % 128 == 0): at half h, matrix m, row i of the matrix's tile rows (F4_WP's scale order).
#pragma unroll
        for (f4n_u32 i = 0; i < (F4_BN * 9 + F4_THREADS - 1) / F4_THREADS; i++)
        {
            f4n_u32 idx = tid + i * F4_THREADS;
            if (idx < F4_BN * 8)
            {
                f4n_u32 r = idx >> 3, c = idx & 7;
#if DUAL
                const f4n_u8* w = ((r >> 3) & 1) ? t.wb2 : t.wb;
                f4n_u32 row = t.n0 + (r >> 4) * 8 + (r & 7);
#else
                const f4n_u8* w = t.wb;
                f4n_u32 row = t.n0 + r;
#endif
                f4n_cp16(base + f4n_swz(r, c), f4n_wcodes(w, row) + kb * 128 + c * 16);
            }
            else if (idx < F4_BN * 9)
            {
                const f4n_u32 q = idx - F4_BN * 8, h = q / (F4_BN / 2), i2 = (q % (F4_BN / 2)) * 2;
                const f4n_u8* w = DUAL && i2 >= F4_BOUT ? t.wb2 : t.wb;
                f4n_cp16(base + F4_BN * 128 + h * (F4_BN * 8) + i2 * 8, f4n_wscales(w, t.n0 + i2 % F4_BOUT, kb * 2 + h));
            }
        }
#else
#if F4_GS
        constexpr f4n_u32 chunks = 10;
#else
        constexpr f4n_u32 chunks = 9;
#endif
#pragma unroll
        for (f4n_u32 i = 0; i < (F4_BN * chunks + F4_THREADS - 1) / F4_THREADS; i++)
        {
            f4n_u32 idx = tid + i * F4_THREADS;
            if (idx < F4_BN * chunks)
            {
                f4n_u32 r = idx / chunks, c = idx % chunks;
                const f4n_u8* src = f4n_wrow(t.wb, t.wb2, t.n0, r, t.nb) + (f4n_u64)kb * F4_WSTEP;
#if F4_GS
                f4n_u32 shift = 0;
#else
                f4n_u32 shift = (f4n_u32)((f4n_u64)src >> 4) & 1u;
#endif
                f4n_cp16(base + r * F4_BROW + (shift + c) * 16, src + c * 16);
            }
        }
#endif
    };
    // The activation bytes of step kb of tile t into stage s: 8 code chunks (swizzled) and the 8 scale bytes of each of the step's two
    // 128-value halves.
    auto loadX = [&](f4n_u32 s, f4n_u32 kb, const F4nTile& t) {
        const f4n_u32 base = f4n_smem(smem + s * F4_STAGE_BYTES);
#if F4_XS16
        // The tile's rows are adjacent in one activation group (tiles never cross one), so their scales are too: per 128-value half h of
        // the step, 16-byte copies of two rows' scales into [half][row] (F4_XS16), as the planar weights' (#1268). The second row of a
        // pair past T lies inside the group's allocation (buffers hold whole groups); its products are never stored. Through L1 (.ca) as
        // the 8-byte form: .cg cost the 2-stage dual 32 x 64 tiles 2 % (RTX 5090).
#pragma unroll
        for (f4n_u32 i = 0; i < (F4_BM * 9 + F4_THREADS - 1) / F4_THREADS; i++)
        {
            f4n_u32 idx = tid + i * F4_THREADS;
            if (idx < F4_BM * 8)
            {
                f4n_u32 r = idx >> 3, c = idx & 7;
                if (xlive(t, r))
                {
                    f4n_cp16(base + f4n_swz(r, c), f4n_xcodes(p.x, t.t0 + r) + kb * 128 + c * 16);
                }
            }
            else if (idx < F4_BM * 9)
            {
                const f4n_u32 q = idx - F4_BM * 8, h = q / (F4_BM / 2), r2 = (q % (F4_BM / 2)) * 2;
                if (xlive(t, r2))
                {
                    f4n_cp16ca(base + F4_BM * 128 + h * (F4_BM * 8) + r2 * 8, f4n_xscales(p.x, t.t0 + r2, kb * 2 + h));
                }
            }
        }
#else
#pragma unroll
        for (f4n_u32 i = 0; i < (F4_BM * 10 + F4_THREADS - 1) / F4_THREADS; i++)
        {
            f4n_u32 idx = tid + i * F4_THREADS;
            if (idx < F4_BM * 10 && xlive(t, idx / 10))
            {
                f4n_u32 r = idx / 10, c = idx % 10, xr = xrow(t, r);
                if (c < 8)
                {
                    f4n_cp16(base + f4n_swz(r, c), f4n_xcodes(p.x, xr) + kb * 128 + c * 16);
                }
                else
                {
                    f4n_cp8(base + F4_BM * 128 + r * 16 + (c - 8) * 8, f4n_xscales(p.x, xr, kb * 2 + c - 8));
                }
            }
        }
#endif
    };

#if F4_PERSIST
    // The copy side's position: tile lt (id lid), step lkb.
    F4nTile lt = ct;
#if F4_SK
    // F4_SK: item lit of the block, steps [lkb, lke).
    f4n_u32 lit = 0, lid, lkb, lke, lkind;
    skItem(0, lid, lkb, lke, lkind);
    auto advance = [&]() {
        if (++lkb == lke && ++lit < skItems())
        {
            skItem(lit, lid, lkb, lke, lkind);
            lt = f4n_tile(p, lid, gx, gy);
        }
    };
#else
    f4n_u32 lid = cid, lkb = 0;
    auto advance = [&]() {
        if (++lkb == nk)
        {
            lkb = 0;
            lid += stride;
#if F4_MOE && F4_PERSIST
            if (lid < tend)
            {
                lt = f4n_moe_tile(p, lid, gx, gy);
            }
#elif !F4_MOE
            if (lid < tend)
            {
                lt = f4n_tile(p, lid, gx, gy);
            }
#endif
        }
    };
#endif
#endif

    float acc[F4_FM][F4_FN][4];
#pragma unroll
    for (int i = 0; i < F4_FM; i++)
    {
#pragma unroll
        for (int j = 0; j < F4_FN; j++)
        {
#pragma unroll
            for (int e = 0; e < 4; e++)
            {
                acc[i][j][e] = 0.0f;
            }
        }
    }

#if F4_TMA
    // A copy warp (the last; one thread) fills every stage of the ring by tensor copies (activation records: unswizzled 160-byte rows; weight
    // steps), counted by the stage's full barrier; the computing warps arrive on its empty barrier as soon as they hold their last
    // fragments of the stage, and the copy thread refills it after all of them. The weight copies of the first stages are issued
    // before the wait for the launch that wrote x. F4_MOE: the routed rows are gathered, so all 32 lanes of the copy warp copy the
    // activation bytes (cp.async into the layout the tensor copies would write) and each lane's copies arrive on the full barrier
    // (cp.async.mbarrier.arrive.noinc: 32 arrivals besides the weight copies' one); the weights' tensor copies start after the wait
    // (the expert comes from the routing words).
    const f4n_u32 ring = f4n_smem(smem) + F4_AREG, full = ring + F4_STAGES * F4_STAGE_BYTES, empty = full + F4_STAGES * 8;
#if F4_ARES
    const f4n_u32 afree = empty + F4_STAGES * 8;
    // The block's first tile id (its range starts at cid).
    const f4n_u32 lo = cid;
#endif
    if (tid == 0)
    {
        for (int s = 0; s < F4_STAGES; s++)
        {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full + s * 8), "r"(F4_MOE ? 33 : 1));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(empty + s * 8), "r"(F4_GWARPS));
        }
#if F4_ARES
        // The resident rows' release: every computing warp arrives twice per change of the routing tile (the group of the tile before
        // the change after its last products, the group of the tile after it before its first; F4_PP = 1: the same warps).
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(afree), "r"(2 * F4_GWARPS));
#endif
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
#if F4_WG
    // The producer warpgroup keeps 40 registers per thread and only its first warp copies; the computing warps take the rest.
    if (warp >= F4_CWARPS)
    {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(F4_WG_PREGS) : "memory");
        if (warp != F4_CWARPS)
        {
            return;
        }
    }
    else
    {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(F4_WG_REGS) : "memory");
    }
#endif
    if (warp == F4_CWARPS)
    {
        auto issueW = [&](f4n_u32 s, f4n_u32 kb, const F4nTile& t) {
            const f4n_u32 dst = ring + s * F4_STAGE_BYTES + F4_SX, bar = full + s * 8;
#if F4_WHINT
            const f4n_u64 pol = f4n_evict_first();
#endif
#if F4_WP
            // Planar weights (the activation layout with the matrix's rows): step kb's codes of the tile's rows (64-byte rows, 64-byte
            // swizzle) and their part of the step's scale block; DUAL: those of w, then those of w2. F4_MOE: the expert stacks as one
            // matrix of E x N rows in 128-row groups (N % 128 == 0, so an expert's groups are its own), the tile's rows from the expert's
            // first; the bulk copies address the scale block from the expert's base (t.wb / t.wb2). The gathered activation rows arrive
            // by the copy warp's lanes, so the weights' bytes are the transaction count.
#if F4_MOE
#if F4_EWS
            // F4_EWS: the tile's last step also brings the weight rows' global scales (F4_BOUT contiguous floats of the rows' 128-row group).
            const bool lastStep = kb == nk - 1;
            asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n"
                         :: "r"(bar), "r"(F4_BN * F4_BROW + (lastStep ? F4_BOUT * 4 : 0)) : "memory");
            if (lastStep)
            {
                F4_WBULK(dst + F4_BN * F4_BROW, t.wb + (f4n_u64)(t.n0 / F4_XG) * F4_WGB + F4_XGO + (t.n0 % F4_XG) * 4, F4_BOUT * 4, bar);
            }
#else
            asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(F4_BN * F4_BROW) : "memory");
#endif
            const f4n_u32 r0 = t.expert * N + t.n0;
#else
            asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(F4_STAGE_BYTES) : "memory");
            const f4n_u32 r0 = t.n0;
#endif
            const F4nTensorMap* map = &p.mw;
#if MULTI
            map = t.wb == p.w_1 ? &p.mw_1 : map;
#if MULTI > 2
            map = t.wb == p.w_2 ? &p.mw_2 : map;
#endif
#endif
            F4_WTMA3(dst, map, kb * F4_XCODES, r0 % F4_XG, r0 / F4_XG, bar);
            F4_WBULK(dst + F4_BN * F4_XCODES, f4n_wscales(t.wb, t.n0, kb), F4_BOUT * 8, bar);
#if DUAL
            F4_WTMA3(dst + F4_BOUT * F4_XCODES, &p.mw2, kb * F4_XCODES, r0 % F4_XG, r0 / F4_XG, bar);
            F4_WBULK(dst + F4_BN * F4_XCODES + F4_BOUT * 8, f4n_wscales(t.wb2, t.n0, kb), F4_BOUT * 8, bar);
#endif
#else
            // Step kb's 72 (NVFP4) or 80 (NVFP4_GS) weight bytes per row from the 32-byte boundary at or before them: 96-byte rows of
            // whole sectors.
            const int c0 = (int)(kb * F4_WSTEP) & ~31;
#if F4_MOE
            // The expert stacks as one matrix of E x N rows: the tile's rows from the expert's first.
            asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(F4_BN * F4_BROW) : "memory");
            const int r0 = (int)(t.expert * N + t.n0);
#else
            asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(F4_STAGE_BYTES) : "memory");
            const int r0 = (int)t.n0;
#endif
            const F4nTensorMap* map = &p.mw;
#if MULTI
            map = t.wb == p.w_1 ? &p.mw_1 : map;
#if MULTI > 2
            map = t.wb == p.w_2 ? &p.mw_2 : map;
#endif
#endif
            F4_WTMA2(dst, map, c0, r0, bar);
#if DUAL
            F4_WTMA2(dst + F4_BOUT * F4_BROW, &p.mw2, c0, r0, bar);
#endif
#endif
        };
#if F4_MOE
        // Activation row of each tile row of the copy side's tile (tile id xid).
        __shared__ f4n_u32 cxrows[F4_BM];
        f4n_u32 xid = ~0u;
        // Step kb's activation codes of the tile's gathered rows (64 bytes each, as the 64-byte swizzle of the dense form's box) and their
        // 8 scale bytes, copied by every lane; the lane's copies then arrive on the stage's full barrier.
#if F4_ARES
        // F4_ARES: at the first step of a tile whose routing tile differs from the resident one, the lanes wait until the computing warps
        // have released the resident rows (afree) and gather all K / 128 steps of the new rows;
        // every other step only arrives. The gathered copies complete on the full barrier of the tile's first stage.
        f4n_u32 xrt = ~0u, changes = 0;
        auto issueX = [&](f4n_u32 s, f4n_u32 kb, const F4nTile& t, f4n_u32 li) {
            const f4n_u32 bar = full + s * 8, rt = lid / gy;
            if (kb == 0 && rt != xrt)
            {
                if (li > 0)
                {
                    f4n_bar_wait(afree, changes & 1);
                    changes++;
                }
                __syncwarp();
                for (f4n_u32 r = lane; r < F4_BM; r += 32)
                {
                    cxrows[r] = xrow(t, r);
                }
                __syncwarp();
                xrt = rt;
                const f4n_u32 dst0 = f4n_smem(smem);
                for (f4n_u32 k = 0; k < nk; k++)
                {
                    const f4n_u32 dst = dst0 + k * F4_XBYTES;
#pragma unroll
                    for (f4n_u32 i = lane; i < F4_BM * 4; i += 32)
                    {
                        const f4n_u32 r = i >> 2, c = i & 3;
                        if (xlive(t, r))
                        {
                            f4n_cp16(dst + r * 64 + ((c ^ ((r >> 1) & 3u)) << 4), f4n_xcodes(p.x, cxrows[r]) + k * F4_XCODES + c * 16);
                        }
                    }
#pragma unroll
                    for (f4n_u32 r = lane; r < F4_BM; r += 32)
                    {
                        if (xlive(t, r))
                        {
                            f4n_cp8(dst + F4_BM * F4_XCODES + r * 8, f4n_xscales(p.x, cxrows[r], k));
                        }
                    }
                }
            }
            asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(bar) : "memory");
        };
#else
        auto issueX = [&](f4n_u32 s, f4n_u32 kb, const F4nTile& t, f4n_u32) {
            if (xid != lid)
            {
                __syncwarp();
                for (f4n_u32 r = lane; r < F4_BM; r += 32)
                {
                    cxrows[r] = xrow(t, r);
                }
                __syncwarp();
                xid = lid;
            }
            const f4n_u32 dst = ring + s * F4_STAGE_BYTES, bar = full + s * 8;
#pragma unroll
            for (f4n_u32 i = lane; i < F4_BM * 4; i += 32)
            {
                const f4n_u32 r = i >> 2, c = i & 3;
                if (xlive(t, r))
                {
                    f4n_cp16(dst + r * 64 + ((c ^ ((r >> 1) & 3u)) << 4), f4n_xcodes(p.x, cxrows[r]) + kb * F4_XCODES + c * 16);
                }
            }
#pragma unroll
            for (f4n_u32 r = lane; r < F4_BM; r += 32)
            {
                if (xlive(t, r))
                {
                    f4n_cp8(dst + F4_BM * F4_XCODES + r * 8, f4n_xscales(p.x, cxrows[r], kb));
                }
            }
            // Every lane arrives, with or without copies (#1688): noinc arrivals count lanes (33 per stage with the weights' one), and a
            // lane's arrival waits only for its own copies.
            asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(bar) : "memory");
        };
#endif
        // Everything after the wait (prologue above); all lanes walk the same positions.
        for (f4n_u32 li = 0; li < total; li++)
        {
#if F4_PP > 1
            // Tile li / nk goes to the ring of group (li / nk) % F4_PP, as its step u (F4_SG stages per ring).
            const f4n_u32 jr = li / nk, u = jr / F4_PP * nk + li % nk, s = jr % F4_PP * F4_SG + u % F4_SG;
            if (u >= F4_SG)
            {
                f4n_bar_wait(empty + s * 8, (u / F4_SG - 1) & 1);
            }
#else
            const f4n_u32 s = li % F4_STAGES;
            if (li >= F4_STAGES)
            {
                f4n_bar_wait(empty + s * 8, (li / F4_STAGES - 1) & 1);
            }
#endif
            if (lane == 0)
            {
                issueW(s, lkb, lt);
            }
            issueX(s, lkb, lt, li);
            advance();
        }
        f4n_wait<0>();
        return;
#else
        // Step kb's activation codes (64-byte rows, 64-byte swizzle) and its 1 KB scale block's part of the tile's rows.
        auto issueX = [&](f4n_u32 s, f4n_u32 kb, const F4nTile& t) {
            const f4n_u32 dst = ring + s * F4_STAGE_BYTES, bar = full + s * 8;
            f4n_tma3(dst, &p.mx, kb * F4_XCODES, t.t0 % F4_XG, t.t0 / F4_XG, bar);
#if F4_BM > F4_XG
            // A tile of several activation groups (one box of F4_BM / 128 groups; groups past the buffer's last are filled with zeros):
            // each group's part of the step's scale block, a group past the last one from the last (its rows are past T, never stored).
#pragma unroll
            for (f4n_u32 gi = 0; gi < F4_BM / F4_XG; gi++)
            {
                const f4n_u32 r = min(t.t0 + gi * F4_XG, (p.T - 1) / F4_XG * F4_XG);
                f4n_bulk(dst + F4_BM * F4_XCODES + gi * (F4_XG * 8), f4n_xscales(p.x, r, kb), F4_XG * 8, bar);
            }
#else
            f4n_bulk(dst + F4_BM * F4_XCODES, f4n_xscales(p.x, t.t0, kb), F4_BM * 8, bar);
#endif
        };
        const f4n_u32 first = min(total, (f4n_u32)F4_STAGES);
        if (lane == 0)
        {
            for (f4n_u32 s = 0; s < first; s++)
            {
                issueW(s, lkb, lt);
                advance();
            }
            lt = ct;
#if F4_SK
            lit = 0;
            skItem(0, lid, lkb, lke, lkind);
#else
            lid = cid;
            lkb = 0;
#endif
        }
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
        if (lane == 0)
        {
            for (f4n_u32 s = 0; s < first; s++)
            {
                issueX(s, lkb, lt);
                advance();
            }
            for (f4n_u32 li = F4_STAGES; li < total; li++)
            {
                const f4n_u32 s = li % F4_STAGES;
                f4n_bar_wait(empty + s * 8, (li / F4_STAGES - 1) & 1);
                issueW(s, lkb, lt);
                issueX(s, lkb, lt);
                advance();
            }
        }
        return;
#endif
    }
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#else
    // The first stages' weight bytes are copied before the wait for the launch that wrote x (griddepcontrol.wait; a no-op unless this
    // one is its programmatic dependent); they join the first stage's commit group.
#pragma unroll
    for (int s = 0; s < F4_STAGES - 1; s++)
    {
#if F4_PERSIST
        if (s < (int)total)
        {
            loadW(s, lkb, lt);
        }
        advance();
#else
        if (s < (int)nk)
        {
            loadW(s, s, ct);
        }
#endif
    }
#if F4_PERSIST
    lt = ct;
    lid = cid;
    lkb = 0;
#endif
#if !F4_MOE
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
#pragma unroll
    for (int s = 0; s < F4_STAGES - 1; s++)
    {
#if F4_PERSIST
        if (s < (int)total)
        {
            loadX(s, lkb, lt);
        }
        advance();
#else
        if (s < (int)nk)
        {
            loadX(s, s, ct);
        }
#endif
        f4n_commit();
    }

#endif

    const f4n_u32 g = lane >> 2, c4 = lane & 3;
    // F4_FSKIP (#1426, the grouped form): a warp skips the products of its 16-row fragments past the routing tile's rows (warp-uniform:
    // the tile's row count and the warp's rows), whose outputs are never stored; the partial routing tiles of each expert (Qwen3-30B-A3B
    // at 2,048 tokens: ~40 % of the 128-row tiles' rows) then cost their rows' products only, in steps of 16.
#if F4_MOE && F4_FSKIP
#define F4_ROWS16(i) (wm * F4_TM + (i) * 16 < ct.rows)
#else
#define F4_ROWS16(i) true
#endif
    // The products of step ckb of the current tile ct from stage st.
#if F4_EWS
    // F4_EWS: the weight rows' global scales of this lane's outputs of the current tile (read at its last step).
    float wsr[F4_FN][2];
#endif
    auto products = [&](f4n_u32 st, f4n_u32 ckb) {
#if F4_ARES
        // The resident activation step ckb, the stage's weight step.
        const f4n_u32 sa = f4n_smem(smem) + ckb * F4_XBYTES, sb = f4n_smem(smem) + F4_AREG + st * F4_STAGE_BYTES;
#else
        const f4n_u32 sa = f4n_smem(smem + st * F4_STAGE_BYTES), sb = sa + F4_XBYTES;
#endif
        const f4n_u32 sx = sa + F4_BM * F4_XCODES;
        // Shared-memory offsets of this lane's B rows within the stage's B tile (the NVFP4 shift is the same in every step of a row when
        // the row's bytes per step are a multiple of 32, and alternates otherwise; it is recomputed per step from the source address).
        f4n_u32 brow[F4_FN];
#if F4_WP
        // Planar B: the tile's rows' codes (swizzled like A's), then their scales (8 bytes per 128 values per row). brow[j] is the B
        // tile row of fragment j's first row (tensor copies, DUAL: F4_BOUT rows of w, then those of w2; else 8-row groups alternate).
        const f4n_u32 sbs = sb + F4_BN * F4_XCODES;
#pragma unroll
        for (int j = 0; j < F4_FN; j++)
        {
#if DUAL && F4_TMA
            brow[j] = (j & 1) * F4_BOUT + (wn * F4_TN) / 2 + (j / 2) * 8;
#else
            brow[j] = wn * F4_TN + j * 8;
#endif
        }
#else
#pragma unroll
        for (int j = 0; j < F4_FN; j++)
        {
#if F4_TMA
            // The B tile's rows as copied: DUAL holds F4_BOUT rows of w, then those of w2 (fragment j: w for even j, w2 for odd).
#if DUAL
            brow[j] = sb + ((j & 1) * F4_BOUT + (wn * F4_TN) / 2 + (j / 2) * 8 + g) * F4_BROW;
#else
            brow[j] = sb + (wn * F4_TN + j * 8 + g) * F4_BROW;
#endif
            brow[j] += (ckb * F4_WSTEP) & 31;
#elif F4_GS
            f4n_u32 r = wn * F4_TN + j * 8 + g;
            brow[j] = sb + r * F4_BROW;
#else
            f4n_u32 r = wn * F4_TN + j * 8 + g;
            f4n_u32 shift = (f4n_u32)((f4n_u64)(f4n_wrow(ct.wb, ct.wb2, ct.n0, r, ct.nb) + (f4n_u64)ckb * F4_WSTEP) >> 4) & 1u;
            brow[j] = sb + r * F4_BROW + shift * 16;
#endif
        }
#endif
#pragma unroll
        for (int kk = 0; kk < F4_KS / 64; kk++)
        {
            f4n_u32 b[F4_FN][3];
#if F4_WP
            // ldmatrix.x4 per two fragments: matrices (fragment j, chunk lo / hi), (fragment j + 1, lo / hi); lanes 8m..8m + 7 address
            // row (lane & 7) of matrix m. An odd last fragment reads its rows twice.
#pragma unroll
            for (int j = 0; j < F4_FN; j += 2)
            {
                const int j1 = j + 1 < F4_FN ? j + 1 : j;
                const f4n_u32 r = (lane >> 4) ? F4_BR(j1, lane & 7) : F4_BR(j, lane & 7), c = kk * 2 + ((lane >> 3) & 1);
                f4n_u32 q[4];
#if F4_TMA
                f4n_ldsm4(sb + r * 64 + ((c ^ ((r >> 1) & 3u)) << 4), q);
#else
                f4n_ldsm4(sb + f4n_swz(r, c), q);
#endif
                b[j][0] = q[0];
                b[j][1] = q[1];
                b[j][2] = f4n_lds(sbs + f4n_wsi(F4_BR(j, g)) * 8 + (kk >> 1) * (F4_BN * 8) + (kk & 1) * 4);
                if (j + 1 < F4_FN)
                {
                    b[j1][0] = q[2];
                    b[j1][1] = q[3];
                    b[j1][2] = f4n_lds(sbs + f4n_wsi(F4_BR(j1, g)) * 8 + (kk >> 1) * (F4_BN * 8) + (kk & 1) * 4);
                }
            }
#else
#pragma unroll
            for (int j = 0; j < F4_FN; j++)
            {
#if F4_GS
                f4n_u32 block = brow[j] + kk * 40 + 4;
#else
                f4n_u32 block = brow[j] + kk * 36;
#endif
                b[j][0] = f4n_lds(block + 4 + c4 * 4);
                b[j][1] = f4n_lds(block + 20 + c4 * 4);
                b[j][2] = f4n_lds(block);
            }
#endif
            f4n_u32 a[F4_FM][4], scaleA[F4_FM];
#pragma unroll
            for (int i = 0; i < F4_FM; i++)
            {
                f4n_u32 r = wm * F4_TM + i * 16 + (lane & 15);
#if F4_TMA
                // The codes as copied: 64-byte rows whose 16-byte chunks the 64-byte swizzle XORs with bits 1-2 of the row.
                f4n_ldsm4(sa + r * 64 + (((kk * 2 + (lane >> 4)) ^ ((r >> 1) & 3u)) << 4), a[i]);
                scaleA[i] = f4n_lds(sx + (wm * F4_TM + i * 16 + g + (c4 & 1) * 8) * 8 + kk * 4);
#elif F4_XS16
                f4n_ldsm4(sa + f4n_swz(r, kk * 2 + (lane >> 4)), a[i]);
                scaleA[i] = f4n_lds(sx + (kk >> 1) * (F4_BM * 8) + (wm * F4_TM + i * 16 + g + (c4 & 1) * 8) * 8 + (kk & 1) * 4);
#else
                f4n_ldsm4(sa + f4n_swz(r, kk * 2 + (lane >> 4)), a[i]);
                scaleA[i] = f4n_lds(sx + (wm * F4_TM + i * 16 + g + (c4 & 1) * 8) * 16 + kk * 4);
#endif
            }
#if F4_TMA
            if (kk == F4_KS / 64 - 1 && F4_RLOADS)
            {
                // The warp has issued the products of its last fragments of the stage (F4_RLOADS: its last fragment loads). Its reads (generic proxy) are ordered before the
                // copy thread's next tensor copies into the stage (async proxy) by a proxy fence: without it, deeper rings (three or four
                // stages) read stale steps now and then (benchmarks.md section 348). The fence compiles to MEMBAR.ALL.CTA, which waits for
                // the warp's outstanding memory operations, so it follows the stage's products instead of preceding them: 256 x 128 tile at
                // 8,192 rows on the RTX 5090, dual [4096 -> 12288] x 2 1,188 -> 1,167 µs, [4096 -> 4096] -1.5 % sustained (#1553). Measured
                // and not kept (#1564, docs/benchmarks/1564.md): releasing after the last fragment loads, CUTLASS's named barrier over the
                // computing warps with one arrive (1-3 % slower), loading the next stage's fragments before the last products (2-3 % slower).
                // F4_RLOADS (#1965): the resident-row forms release the stage after its last fragment loads (the MEMBAR then waits for those
                // loads, whose values are in registers), so the copy warp refills it while the warp issues the stage's last products.
#if F4_EWS
                // F4_EWS: the tile's last step: this lane's weight rows' global scales from the stage, before its release.
                if (ckb == nk - 1)
                {
#pragma unroll
                    for (int j = 0; j < F4_FN; j++)
                    {
                        const f4n_u32 c = wn * F4_TN + F4_JC(j);
                        asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(wsr[j][0]), "=f"(wsr[j][1]) : "r"(sb + F4_BN * F4_BROW + c * 4));
                    }
                }
#endif
                __syncwarp();
                if (lane == 0)
                {
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                    asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(empty + st * 8) : "memory");
                }
            }
#endif
#pragma unroll
            for (int i = 0; i < F4_FM; i++)
            {
                if (!F4_ROWS16(i))
                {
                    continue;
                }
#pragma unroll
                for (int j = 0; j < F4_FN; j++)
                {
                    f4n_mma_acc(acc[i][j], a[i], b[j][0], b[j][1], scaleA[i], b[j][2]);
                }
            }
#if F4_TMA
            if (kk == F4_KS / 64 - 1 && !F4_RLOADS)
            {
                // The warp has issued the products of its last fragments of the stage (F4_RLOADS: its last fragment loads). Its reads (generic proxy) are ordered before the
                // copy thread's next tensor copies into the stage (async proxy) by a proxy fence: without it, deeper rings (three or four
                // stages) read stale steps now and then (benchmarks.md section 348). The fence compiles to MEMBAR.ALL.CTA, which waits for
                // the warp's outstanding memory operations, so it follows the stage's products instead of preceding them: 256 x 128 tile at
                // 8,192 rows on the RTX 5090, dual [4096 -> 12288] x 2 1,188 -> 1,167 µs, [4096 -> 4096] -1.5 % sustained (#1553). Measured
                // and not kept (#1564, docs/benchmarks/1564.md): releasing after the last fragment loads, CUTLASS's named barrier over the
                // computing warps with one arrive (1-3 % slower), loading the next stage's fragments before the last products (2-3 % slower).
                // F4_RLOADS (#1965): the resident-row forms release the stage after its last fragment loads (the MEMBAR then waits for those
                // loads, whose values are in registers), so the copy warp refills it while the warp issues the stage's last products.
#if F4_EWS
                // F4_EWS: the tile's last step: this lane's weight rows' global scales from the stage, before its release.
                if (ckb == nk - 1)
                {
#pragma unroll
                    for (int j = 0; j < F4_FN; j++)
                    {
                        const f4n_u32 c = wn * F4_TN + F4_JC(j);
                        asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(wsr[j][0]), "=f"(wsr[j][1]) : "r"(sb + F4_BN * F4_BROW + c * 4));
                    }
                }
#endif
                __syncwarp();
                if (lane == 0)
                {
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                    asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(empty + st * 8) : "memory");
                }
            }
#endif
        }

    };
#if F4_YV
    // The output rows and activation global scales of the lane's rows of the current tile (F4_YV's store), loaded for all rows before
    // any is stored. (Loading them before the tile's last step instead measured the same, #1426.)
    constexpr int F4_YR = F4_FM * 2;
    f4n_u32 rt[F4_YR];
    float rg[F4_YR];
#if F4_EROWS
    // F4_EROWS: the routing tile (its first sorted position) whose rows rt / rg hold.
    f4n_u32 metaOffset = ~0u;
#endif
#if F4_EPIROW
    // F4_EPIROW: the epilogue's per-row operands (NM_EPI_ROW i of each of the lane's rows), loaded with the row metadata.
    float rsc[F4_YR][NM_EPI_ROWS];
#endif
    auto rowmeta = [&]() {
#if F4_EROWS
        if (ct.offset == metaOffset)
        {
            return;
        }
        metaOffset = ct.offset;
#endif
#pragma unroll
        for (int q = 0; q < F4_YR; q++)
        {
            const f4n_u32 r = wm * F4_TM + (q / 2) * 16 + g + (q % 2) * 8;
            rt[q] = yrow(ct, r);
            rg[q] = f4n_xscale(p.x, xrow(ct, r));
#if F4_EPIROW
            const f4n_u32 t = rt[q] != ~0u ? rt[q] : 0u;
#pragma unroll
            for (int i = 0; i < NM_EPI_ROWS; i++)
            {
                rsc[q][i] = NM_EPI_ROW(i, t / S, t % S);
            }
#endif
        }
    };
#endif
    // The store of the current tile ct.
    auto store = [&]() {
        // The weight rows' second-level scales of this thread's outputs.
        float ws[F4_FN][2];
#pragma unroll
        for (int j = 0; j < F4_FN; j++)
        {
#if DUAL
            f4n_u32 n = ct.n0 + (wn * F4_TN) / 2 + (j / 2) * 8 + c4 * 2;
            const f4n_u8* w = (j & 1) ? ct.wb2 : ct.wb;
#else
            f4n_u32 n = ct.n0 + wn * F4_TN + F4_JC(j);
            const f4n_u8* w = ct.wb;
#endif
#if F4_EWS
            ws[j][0] = wsr[j][0];
            ws[j][1] = wsr[j][1];
#else
            ws[j][0] = f4n_wscale(w, min(n, ct.nb - 1));
            ws[j][1] = f4n_wscale(w, min(n + 1, ct.nb - 1));
#endif
        }

#if F4_QOUT
        // The warp's 16 outputs of a row are one scale group: this lane holds values 2 c4, 2 c4 + 1 (a0, a1) and 2 c4 + 8, 2 c4 + 9 (b0, b1)
        // of each of its F4_FM x 2 rows, i.e. the group's code bytes 2 c4 and 2 c4 + 1. The group's lanes (one quad) agree on the scale.
        // In phases over all the lane's rows (the products, the quads' maxima, the codes and both candidates' errors, the quads' choices,
        // the stores), so the shuffles and conversions of different rows overlap instead of running one row after the other (#1209).
        // Rows past T take part in the shuffles but store nothing.
        constexpr int F4_QR = F4_FM * 2;
        float qa0[F4_QR], qa1[F4_QR], qb0[F4_QR], qb1[F4_QR], qm[F4_QR];
#pragma unroll
        for (int q = 0; q < F4_QR; q++)
        {
            const int i = q / 2, h = q % 2;
            const float gx = f4n_xscale(p.x, xrow(ct, wm * F4_TM + i * 16 + g + h * 8));
            qa0[q] = F4N_EPI2(acc[i][0][h * 2] * (gx * ws[0][0]), acc[i][1][h * 2] * (gx * ws[1][0]));
            qa1[q] = F4N_EPI2(acc[i][0][h * 2 + 1] * (gx * ws[0][1]), acc[i][1][h * 2 + 1] * (gx * ws[1][1]));
            qb0[q] = F4N_EPI2(acc[i][2][h * 2] * (gx * ws[2][0]), acc[i][3][h * 2] * (gx * ws[3][0]));
            qb1[q] = F4N_EPI2(acc[i][2][h * 2 + 1] * (gx * ws[2][1]), acc[i][3][h * 2 + 1] * (gx * ws[3][1]));
            qm[q] = fmaxf(fmaxf(fabsf(qa0[q]), fabsf(qa1[q])), fmaxf(fabsf(qb0[q]), fabsf(qb1[q])));
        }
#pragma unroll
        for (int o = 1; o <= 2; o <<= 1)
        {
#pragma unroll
            for (int q = 0; q < F4_QR; q++)
            {
                qm[q] = fmaxf(qm[q], __shfl_xor_sync(0xFFFFFFFFu, qm[q], o));
            }
        }
        // Both candidates in one pass: the values in units of each scale (amax / 6, amax / 4), their codes and squared errors in those
        // units (s6, s4). The group's error at amax / 6 is s6 amax^2 / 36, at amax / 4 s4 amax^2 / 16, so amax / 4 has the smaller one
        // when 9 s4 < 4 s6: the quad sums 4 s6 - 9 s4 (two shuffles instead of two per candidate) and takes amax / 4 when it is positive
        // (ties keep amax / 6, as quantize_fp4.cu). Each lane stores its own two code bytes (no gathers: the quad's four 2-byte stores
        // fill the group's 8 bytes).
        f4n_u32 qc6[F4_QR], qc4[F4_QR];
        float qd[F4_QR];
#pragma unroll
        for (int q = 0; q < F4_QR; q++)
        {
            const float ra = qm[q] > 0.0f ? __frcp_rn(qm[q]) : 0.0f;
            const float i6 = __fmul_rn(ra, 6.0f), i4 = __fmul_rn(ra, 4.0f);
            qd[q] = f4n_qerr(qa0[q], qb0[q], qa1[q], qb1[q], i6, i4, qc6[q], qc4[q]);
        }
#pragma unroll
        for (int o = 1; o <= 2; o <<= 1)
        {
#pragma unroll
            for (int q = 0; q < F4_QR; q++)
            {
                qd[q] += __shfl_xor_sync(0xFFFFFFFFu, qd[q], o);
            }
        }
        const f4n_u32 group = (ct.n0 + wn * 16) / 16;
#pragma unroll
        for (int q = 0; q < F4_QR; q++)
        {
            const f4n_u32 t = yrow(ct, wm * F4_TM + (q / 2) * 16 + g + (q % 2) * 8);
            if (t != ~0u)
            {
                const bool four = qd[q] > 0.0f;
                f4n_u8* qr = (f4n_u8*)ct.yb + (f4n_u64)(t / F4_XG) * F4_QGB + (f4n_u64)(t % F4_XG) * (N / 2);
                *(f4n_u16*)(qr + group * 8 + c4 * 2) = (f4n_u16)(four ? qc4[q] : qc6[q]);
                if (c4 == 0)
                {
                    p.ys[(f4n_u64)t * (N / 16) + group] = __fmul_rn(qm[q], four ? 0.25f : (1.0f / 6.0f));
                }
            }
        }
#elif F4_YV
        // The rows' output rows and activation global scales first, for all the lane's rows (moe: route words, then the scales they
        // index), so these dependent loads overlap instead of following each row's stores.
        rowmeta();
        // The bf16 pairs of fragment j of the lane's row q (F4_EROWS: all rows' before the first store, else each row's before its stores).
        auto rowvalues = [&](int q, f4n_u32* wv) {
            const int i = q / 2, h = q % 2;
            const f4n_u32 t = rt[q] != ~0u ? rt[q] : 0u;
            const float gx = rg[q];
#pragma unroll
            for (int j = 0; j < F4_FN; j++)
            {
                f4n_u32 n = ct.n0 + wn * F4_TN + F4_JC(j);
                float v0 = acc[i][j][h * 2] * (gx * ws[j][0]), v1 = acc[i][j][h * 2 + 1] * (gx * ws[j][1]);
#if F4_EPIROW
                v0 = NM_EPI1R(v0, ct.expert, min(n, ct.nb - 1), rsc[q]);
                v1 = NM_EPI1R(v1, ct.expert, min(n + 1, ct.nb - 1), rsc[q]);
#elif defined(NM_EPI1)
                v0 = NM_EPI1(v0, ct.expert, min(n, ct.nb - 1), t / S, t % S);
                v1 = NM_EPI1(v1, ct.expert, min(n + 1, ct.nb - 1), t / S, t % S);
#endif
                wv[j] = f4n_bf16x2(v0, v1);
            }
        };
#if F4_EROWS
        f4n_u32 wq[F4_YR][F4_FN];
#pragma unroll
        for (int q = 0; q < F4_YR; q++)
        {
            rowvalues(q, wq[q]);
        }
#endif
#pragma unroll
        for (int q = 0; q < F4_YR; q++)
        {
            const bool live = rt[q] != ~0u;
            const f4n_u32 t = rt[q] != ~0u ? rt[q] : 0u;
            f4n_u16* yh = (f4n_u16*)ct.yb + (f4n_u64)t * ct.ys;
#if F4_EROWS
            const f4n_u32* wv = wq[q];
#else
            f4n_u32 wv[F4_FN];
            rowvalues(q, wv);
#endif
#pragma unroll
            for (int gq = 0; gq < F4_FN / 4; gq++)
            {
                f4n_u32 o[4];
#if F4_YT
                // F4_YT: the lane's words of fragments 4 gq .. 4 gq + 3 are its columns already (1: 32 gq + 8 c4 .. + 7).
                o[0] = wv[4 * gq];
                o[1] = wv[4 * gq + 1];
                o[2] = wv[4 * gq + 2];
                o[3] = wv[4 * gq + 3];
#else
                // Rotation k: lane c4 sends its word of fragment 4 gq + (c4 - k) % 4 and receives lane (c4 + k) % 4's word of fragment
                // 4 gq + c4, i.e. columns 32 gq + 8 c4 + 2 ((c4 + k) % 4) of the warp's slice.
                o[0] = o[1] = o[2] = o[3] = 0;
#pragma unroll
                for (int k = 0; k < 4; k++)
                {
                    const f4n_u32 si = (c4 - k) & 3u, src = (c4 + k) & 3u;
                    const f4n_u32 send = si == 0 ? wv[4 * gq] : si == 1 ? wv[4 * gq + 1] : si == 2 ? wv[4 * gq + 2] : wv[4 * gq + 3];
                    const f4n_u32 r = k == 0 ? send : __shfl_sync(0xFFFFFFFFu, send, (lane & ~3u) | src);
                    o[0] = src == 0 ? r : o[0];
                    o[1] = src == 1 ? r : o[1];
                    o[2] = src == 2 ? r : o[2];
                    o[3] = src == 3 ? r : o[3];
                }
#endif
                const bool full = live && ct.n0 + wn * F4_TN + gq * 32 + 32 <= ct.nb;
#if F4_YT == 2
                // F4_YT = 2: columns 32 gq + 4 c4 .. + 3 (fragments 4 gq, 4 gq + 1) and 16 columns on (fragments 4 gq + 2, 4 gq + 3).
                const f4n_u32 n = ct.n0 + wn * F4_TN + gq * 32 + c4 * 4;
                f4n_st2w(yh + n, o[0], o[1], full);
                f4n_st2w(yh + n + 16, o[2], o[3], full);
#else
                const f4n_u32 n = ct.n0 + wn * F4_TN + gq * 32 + c4 * 8;
                f4n_st4(yh + n, o[0], o[1], o[2], o[3], full);
#endif
            }
        }
#else
#if RES16_OUT
        // The sum as bf16 from that step's rows on (block-uniform; 1: every step).
        const bool out16 = RES16_OUT == 1 || p.T >= RES16_OUT;
#endif
#pragma unroll
        for (int i = 0; i < F4_FM; i++)
        {
#if F4_RES
            // The fragment's residual pairs, loaded before any of its stores (y may be res: a load after a store waits to be issued). Rows
            // without an output read row 0's (in bounds) and store nothing. RES16_IN: as bf16 pairs from that step's rows on (block-uniform).
#if RES16_IN
            const bool res16 = RES16_IN == 1 || p.T >= RES16_IN;
#endif
            float2 rv[2][F4_FN];
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                const f4n_u32 rt = yrow(ct, wm * F4_TM + i * 16 + g + h * 8);
                const f4n_u64 rrow = (f4n_u64)(rt != ~0u ? rt : 0u) * ct.ys;
                const float* rr = p.res + rrow;
#if RES16_IN
                const f4n_u16* rr16 = (const f4n_u16*)p.res + rrow;
#endif
#pragma unroll
                for (int j = 0; j < F4_FN; j++)
                {
                    const f4n_u32 n = ct.n0 + wn * F4_TN + j * 8 + c4 * 2;
#if RES16_IN
                    if (res16)
                    {
                        // Two bf16 words (4-byte aligned: n and Y_STRIDE are even), widened exactly.
                        const f4n_u32 w = n + 1 < ct.nb ? *(const f4n_u32*)(rr16 + n) : (f4n_u32)rr16[min(n, ct.nb - 1)];
                        rv[h][j] = make_float2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
                        continue;
                    }
#endif
                    rv[h][j] = n + 1 < ct.nb ? *(const float2*)(rr + n) : make_float2(rr[min(n, ct.nb - 1)], 0.0f);
                }
            }
#endif
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                // Rows without an output (past T, past the routing tile's rows) compute with row 0's output row (the epilogue's tables
                // stay in bounds) and store nothing: no branch on the lane's row (f4n_st2).
                f4n_u32 r = wm * F4_TM + i * 16 + g + h * 8;
                f4n_u32 t = yrow(ct, r);
                const bool live = t != ~0u;
                t = live ? t : 0u;
                const float gx = f4n_xscale(p.x, xrow(ct, r));
#if Y_BF16
                f4n_u16* yh = (f4n_u16*)ct.yb + (f4n_u64)t * ct.ys;
#else
                float* yr = ct.yb + (f4n_u64)t * ct.ys;
#endif
#if DUAL
#pragma unroll
                for (int j = 0; j < F4_FN; j += 2)
                {
                    f4n_u32 n = ct.n0 + (wn * F4_TN) / 2 + (j / 2) * 8 + c4 * 2;
                    float v0 = F4N_EPI2(acc[i][j][h * 2] * (gx * ws[j][0]), acc[i][j + 1][h * 2] * (gx * ws[j + 1][0]));
                    float v1 = F4N_EPI2(acc[i][j][h * 2 + 1] * (gx * ws[j][1]), acc[i][j + 1][h * 2 + 1] * (gx * ws[j + 1][1]));
#else
#pragma unroll
                for (int j = 0; j < F4_FN; j++)
                {
                    f4n_u32 n = ct.n0 + wn * F4_TN + j * 8 + c4 * 2;
                    float v0 = acc[i][j][h * 2] * (gx * ws[j][0]), v1 = acc[i][j][h * 2 + 1] * (gx * ws[j][1]);
#if F4_RES
                    v0 = __fadd_rn(rv[h][j].x, v0);
                    v1 = __fadd_rn(rv[h][j].y, v1);
#endif
#endif
#ifdef NM_EPI1
                    // Columns past the matrix read the clamped last ones' tables.
                    const f4n_u32 n1 = min(n + 1, ct.nb - 1);
                    v0 = NM_EPI1(v0, ct.expert, min(n, ct.nb - 1), t / S, t % S);
                    v1 = NM_EPI1(v1, ct.expert, n1, t / S, t % S);
#endif
#if Y_BF16
                    f4n_sth2(yh + n, v0, v1, live && n + 1 < ct.nb);
                    f4n_sth1(yh + n, v0, live && n + 1 == ct.nb);
#else
#if RES16_OUT
                    if (out16)
                    {
                        f4n_u16* yh16 = (f4n_u16*)ct.yb + (f4n_u64)t * ct.ys;
                        f4n_sth2(yh16 + n, v0, v1, live && n + 1 < ct.nb);
                        f4n_sth1(yh16 + n, v0, live && n + 1 == ct.nb);
                        continue;
                    }
#endif
                    f4n_st2(yr + n, v0, v1, live && n + 1 < ct.nb);
                    f4n_st1(yr + n, v0, live && n + 1 == ct.nb);
#endif
                }
            }
        }
#endif
    };

#if F4_ARES
    // Group pg's tiles lo + pg, lo + pg + F4_PP, ... (relative index jr; its steps are jr * nk + k of the block's one ring). Around a change
    // of the routing tile the warps release the resident rows (afree): after the last products of the tile before it, before the first
    // of the tile after it.
    auto releaseRows = [&]() {
        __syncwarp();
        if (lane == 0)
        {
            asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(afree) : "memory");
        }
    };
    // F4_PP > 1: a group reaches the next change of the routing tile only after the products of a tile whose rows the change before
    // gathered, so the release barrier's phases never mix; that needs two weight tiles per routing tile.
    static_assert(F4_PP == 1 || (N + F4_BOUT - 1) / F4_BOUT >= 2, "gemm_fp4_native: F4_PP needs two weight tiles per routing tile");
    for (f4n_u32 id = lo + pg; id < tend; id += F4_PP)
    {
        const f4n_u32 jr = id - lo;
        ct = f4n_moe_tile(p, id, gx, gy);
        if (jr >= 1 && id / gy != (id - 1) / gy)
        {
            releaseRows();
        }
        for (f4n_u32 k = 0; k < nk; k++)
        {
            // Step u of the group's own ring (F4_SG stages from stage pg * F4_SG).
            const f4n_u32 u = jr / F4_PP * nk + k, st = pg * F4_SG + u % F4_SG;
            f4n_bar_wait(full + st * 8, (u / F4_SG) & 1);
            products(st, k);
        }
        if (id + 1 < tend && (id + 1) / gy != id / gy)
        {
            releaseRows();
        }
        store();
#pragma unroll
        for (int i = 0; i < F4_FM; i++)
        {
#pragma unroll
            for (int j = 0; j < F4_FN; j++)
            {
#pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    acc[i][j][e] = 0.0f;
                }
            }
        }
    }

#elif F4_SK
    // F4_SK: a head's raw accumulators into this block's slot of skw (one float4 per quad and thread, coalesced), then the warp's flag; a
    // tail's accumulators from the slot of the block before, after its warp's flag (reset for the next launch). Plain loads would read
    // the partials through L1, which is not coherent with the other SM's stores: L2 (.cg) loads and stores.
    const f4n_u32 ctid = warp * 32 + lane;
    auto skSave = [&]() {
        float4* dst = (float4*)(p.skw + (f4n_u64)blockIdx.x * (F4_BM * F4_BN)) + ctid;
#pragma unroll
        for (int i = 0; i < F4_FM; i++)
        {
#pragma unroll
            for (int j = 0; j < F4_FN; j++)
            {
                __stcg(dst + (i * F4_FN + j) * (F4_CWARPS * 32), make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]));
            }
        }
        __threadfence();
        __syncwarp();
        if (lane == 0)
        {
            asm volatile("st.release.gpu.global.u32 [%0], %1;\n" :: "l"(p.skf + blockIdx.x * F4_CWARPS + warp), "r"(1u) : "memory");
        }
    };
    auto skLoad = [&]() {
        f4n_u32* flag = p.skf + (blockIdx.x - 1) * F4_CWARPS + warp;
        f4n_u32 ready;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(ready) : "l"(flag) : "memory");
        while (ready == 0)
        {
            __nanosleep(64);
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(ready) : "l"(flag) : "memory");
        }
        __syncwarp();
        if (lane == 0)
        {
            asm volatile("st.relaxed.gpu.global.u32 [%0], %1;\n" :: "l"(flag), "r"(0u) : "memory");
        }
        const float4* src = (const float4*)(p.skw + (f4n_u64)(blockIdx.x - 1) * (F4_BM * F4_BN)) + ctid;
#pragma unroll
        for (int i = 0; i < F4_FM; i++)
        {
#pragma unroll
            for (int j = 0; j < F4_FN; j++)
            {
                const float4 v = __ldcg(src + (i * F4_FN + j) * (F4_CWARPS * 32));
                acc[i][j][0] = v.x;
                acc[i][j][1] = v.y;
                acc[i][j][2] = v.z;
                acc[i][j][3] = v.w;
            }
        }
        // The partial is dead now: its L2 lines go without a write-back (lanes 0-3 of each warp, one 128-byte line each of the warp's
        // 512 bytes per float4 index; after the warp barrier, which orders the warp's loads before them). Written back, the 128 KB per
        // block of the 256 x 128 tile cost [4096 -> 4096] at 4,096 rows 122 -> 134 µs once the L2 was full (RTX 5090).
        __syncwarp();
        if (lane < 4)
        {
#pragma unroll
            for (int q = 0; q < F4_FM * F4_FN; q++)
            {
                asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(src - lane + q * (F4_CWARPS * 32) + lane * 8) : "memory");
            }
        }
    };
    if (ckind == 2)
    {
        skLoad();
    }
    f4n_u32 ckb = ckb0;
    for (f4n_u32 it = 0; it < total; it++)
    {
        f4n_bar_wait(full + (it % F4_STAGES) * 8, (it / F4_STAGES) & 1);
        products(it % F4_STAGES, ckb);
        if (++ckb < cke)
        {
            continue;
        }

        // The item's last step: a head stores its partial, a whole tile or a tail the tile (the next item's first copies are in flight).
        if (ckind == 1)
        {
            skSave();
        }
        else
        {
            store();
        }
#pragma unroll
        for (int i = 0; i < F4_FM; i++)
        {
#pragma unroll
            for (int j = 0; j < F4_FN; j++)
            {
#pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    acc[i][j][e] = 0.0f;
                }
            }
        }
        if (++cit < skItems())
        {
            skItem(cit, cti, ckb, cke, ckind);
            ct = f4n_tile(p, cti, gx, gy);
            if (ckind == 2)
            {
                skLoad();
            }
        }
    }
#elif F4_PERSIST
    f4n_u32 ckb = 0;
    for (f4n_u32 it = 0; it < total; it++)
    {
#if F4_TMA
        f4n_bar_wait(full + (it % F4_STAGES) * 8, (it / F4_STAGES) & 1);
#else
        f4n_wait<F4_STAGES - 2>();
        __syncthreads();
        if (it + F4_STAGES - 1 < total)
        {
            const f4n_u32 next = (it + F4_STAGES - 1) % F4_STAGES;
            loadW(next, lkb, lt);
            loadX(next, lkb, lt);
            advance();
        }
        f4n_commit();
#endif
        products(it % F4_STAGES, ckb);
        if (++ckb < nk)
        {
            continue;
        }

        // The tile's last step: store it (the next tile's first copies are in flight) and move on.
        store();
#pragma unroll
        for (int i = 0; i < F4_FM; i++)
        {
#pragma unroll
            for (int j = 0; j < F4_FN; j++)
            {
#pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    acc[i][j][e] = 0.0f;
                }
            }
        }
        ckb = 0;
        cid += stride;
#if F4_MOE && F4_PERSIST
        if (cid < tend)
        {
            ct = f4n_moe_tile(p, cid, gx, gy);
        }
#elif !F4_MOE
        if (cid < tend)
        {
            ct = f4n_tile(p, cid, gx, gy);
        }
#endif
    }
    f4n_wait<0>();
#else
    // One tile per block (the pre-persistent loop: the copy position is the step itself, the store follows the loop; #1176).
    for (f4n_u32 it = 0; it < nk; it++)
    {
        f4n_wait<F4_STAGES - 2>();
        __syncthreads();
        const f4n_u32 next = it + F4_STAGES - 1;
        if (next < nk)
        {
            loadW(next % F4_STAGES, next, ct);
            loadX(next % F4_STAGES, next, ct);
        }
        f4n_commit();
        products(it % F4_STAGES, it);
    }
    f4n_wait<0>();
    store();
#endif
}
