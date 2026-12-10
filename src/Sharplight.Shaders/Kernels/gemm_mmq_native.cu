// Int8 tensor-core prompt GEMM written in CUDA C++ for the CUDA provider (DeviceFeatures.NativeGemmInt8, NVRTC):
// y[t, n] = sum_k x[t, k] * W[n, k] for prefill-sized batches, with x quantized to q8_1 (quantize_q8_1 in mmvq.slang: per row
// [K int8 q][K/32 float2 (d, d * sum q)]) and Q4_K / Q5_K / Q6_K / Q8_0R / IQ4_NL / IQ4_XS / Q4Z_G32 / Q4Z_G128 weights (MQN_FMT 4 / 5 /
// 6 / 8 / 20 / 23 / 61 / 62) unpacked to int8 codes in shared memory (IQ4: through the codebook, #1291; Q4Z: the unsigned codes, #1330). This is the MMQ scheme of llama.cpp: one mma.sync.m16n8k32 s8 per 16 tokens x 8 weight rows x 32 values, its
// int32 sums scaled into f32 accumulators per 32-value block with the weight's sub-block scale and the activation block's scale:
//     acc[t, n] += d_x[t] * (d_w[n] * C[t, n]) - s_x[t] * m_w[n]          (m_w: the K-quant minimum term, dmin * m; s_x = d_x * sum q)
// Q6_K has a scale per 16 values: its 32-value block takes two m16n8k16 MMAs (the low and the high 16 values) with their own scales.
//
// The int32 -> f32 conversion costs nothing: every MMA starts from C = 0x4B400000 (the bits of 1.5 * 2^23), so the sum's bits read
// as the float 1.5 * 2^23 + C exactly (|C| < 2^22: 32 * 127 * 128 at most). With M = 1.5 * 2^23, d_w * C = fma(F, d_w, -M * d_w), and
// M * d_w is exact (d_w = f16 d times a 6- or 8-bit integer scale), so the product rounds once as from an exact integer. Per
// accumulator and block that is three FFMAs (Q4_K / Q5_K; Q4Z with m_w = z * d), two (Q8_0R, IQ4_NL, IQ4_XS: no minimum term), or three FFMAs and an add
// (Q6_K: both halves exact). IQ4 codes reach -127, so |C| <= 32 * 127 * 127 < 2^22 holds too, and IQ4_XS's d_w = d * (ls - 32) is exact.
//
// Block = 256 threads (8 warps) over a tile of MQN_BM tokens (64 or 128) x 128 weight rows; warp (wt, ww) takes MQN_TM tokens x 32 weight
// rows (MQN_FM A fragments of 16 tokens, interleaved with the other warp row's: MQN_FROW; 4 B fragments of 8 rows). K steps of 128
// values: the activation rows and their block scales arrive by cp.async in a ring of two stages, the weights are loaded into registers
// during the previous step's MMAs and unpacked into int8 rows (144-byte stride, conflict-free ldmatrix) plus per-block scale words.
// MQN_RAW (Q4_K / Q5_K / Q6_K / Q4Z_G32 / Q4Z_G128; the lowering sets it where the ring fits the shared memory): no register staging — the raw weight
// blocks arrive by cp.async in a 3-stage ring next to the activations (2 stages, MQN_RXN; Q6_K: its own layout, see its main loop),
// B fragments are built from the code nibbles (Q5_K: plus the high bits, Q6_K: plus the qh bit pairs) and the block scales decoded
// into a small table one step ahead (main loop). Bit-identical to the staged form; 11-13 % fewer cycles on the RTX 4090 for Q4_K
// (#352), see docs/benchmarks.md for Q5_K (#357) and Q6_K (#378). Q8_0R stays staged: its codes and scales come by cp.async.
// IQ4_NL / IQ4_XS (#1291) are staged too: the codebook lookup (__byte_perm, 7 per 4 code bytes) runs once per weight value in
// wstore rather than once per MMA, as it would when B fragments were built from raw nibbles. Q4Z_G32 / Q4Z_G128's staged form (#1330)
// stages their codes 0..15 as int8 with the zero point as the minimum term; both take the raw ring by default (Q4Z_G128: #1345).
//
// MQN_DUAL: the gate / up form over two matrices of one format (w, w_1): tile rows alternate between them (even rows w's, odd w_1's),
// so each thread holds both products of an output and stores MQN_EPI2(gate, up) into y (N columns). Each product is summed exactly
// as by the single form.
// MQN_Y8 (dual form, N % 32 == 0): also stores the products as q8_1 rows into y8 ([T][N + N / 4], the next matmul's x), exactly as
// quantize_q8_1 would quantize y (same amax, d = amax / 127, round half away from zero, d * sum q), so that matmul reads them instead
// of a quantization launch over y. MQN_Y8 2: only the q8_1 rows (every reader of y takes them).
// MQN_Y8_ARG 1 with MQN_Y8 0: the parameters keep y8 but nothing is stored there (the launch's row counts below the readers' first
// int8 GEMM rows, sharing the argument list of its MQN_Y8 variants).
//
// MQN_MULTI (2 or 3): the q / k / v form over two or three matrices of one format and K sharing x, each with its own output (dense
// rows of its width): rows [0, MULTI_O1) are w's into y, [MULTI_O1, MULTI_O2) w_1's into y_1, the rest w_2's into y_2 (MULTI_O1,
// MULTI_O2 multiples of 128, so a block's weight tile lies in one matrix). Member m splits K MQN_S<m> ways, as its own launch would:
// grid y runs over every member's (column tile, split) pairs (member 0's first, split 0 of a member's tiles first), grid z is 1, and
// MQN_SPLIT is the largest split. Each product is summed exactly as by the single form with the member's N and split.
//
// MQN_SPLIT > 1: grid z sums its share of the K steps into slice z of part ([MQN_SPLIT][T][N or 2N interleaved]) and counts its
// arrival in arrivals[tile]; the last block of a tile adds the slices in slice order (from zero, z = 0 first, so the result does not
// depend on arrival order), stores and resets the counter.
//
// MQN_SKIP (default 1; #612): the last token tile of a batch copies only the activation rows below T and runs only the A fragments
// that hold such rows (fragment i of warp row wt holds tile rows (i * MQN_WT + wt) * 16 ..+15, so the live ones spread over both warp
// rows); the step loop is instantiated per live fragment count (MQN_DISPATCH), as a run-time test per fragment cost 40 % of a full
// tile. Each output's sum is unchanged, so the output is bit-identical to MQN_SKIP 0, which full tiles take (no dispatch).
//
// MQN_MOE (#1455): the expert-grouped form of a MatMulId (gemm_moe_native.cu's routing, for prompt-sized batches): grid y runs over
// the routing tiles of scratch (moe_route in moe.slang: [0] = tile count, [1 + 3i ..] = tile i {expert, row offset, rows}, [1 + 3
// MAXTILES + o] = item t * S + s at sorted position o; blocks past the tile count return), grid x over the column tiles; each tile's
// rows (at most MQN_BM) against the
// tile's expert matrix (w + expert * EXPERT_BYTES; dual: w_1's too). Activation row r of a tile is the q8_1 row item / MQN_X_DIV of x
// (MQN_X_DIV = S: x per token, 1: x per item) or, without MQN_X_DIV, the row at its sorted position (rowOff + r). Outputs go to y's
// row of the item (Y_STRIDE floats): dual NM_EPI2(gate, up, expert, output), single NM_EPI1(m, expert, n, token, slot) when defined
// (gemm_moe_native's CUDA epilogues over NM_EPI_FIELDS); MQN_Y8 stores the dual form's q8_1 rows per item instead (y8 + item (N + N / 4)).
// Each product is summed as by the dense form. Parameters: x, w, (w_1), scratch, y, (y8), NM_EPI_FIELDS, T. Raw ring only, no K split.
// Q6_K (#1641) too: its ring reads the rows through MQN_XROW / mq_wrow as well, and the 2-byte aligned rows' offsets (m, mrow / mb)
// come from the expert's own row addresses (EXPERT_BYTES = N * ROW_BYTES is even).
//
// MQN_EPI1(m, n, t) (dense single form, #1692; defined by a generated source before this file with MQN_EPI_FIELDS, the tensors it
// reads, after arrivals in the parameters): the store writes MQN_EPI1 of output column n of row t into y instead of the product (an
// elementwise group fused into the GEMM: scales of static int8 products, output quantize / dequantize, bias, activation, residual).
// The group's one-element constants (the QDQ scales) are not literals but MQN_EPI_SCALARS (float c0; ...), 32-bit parameters after T
// (#1740), so the GEMMs of all layers with the same group shape share one compiled kernel.
//
// MQN_YSPLIT (2 or 3; dense single form, #1710): the product's columns are two or three members, each stored to its own output
// (dense rows of its width): columns [0, YSPLIT_O1) into y, [YSPLIT_O1, YSPLIT_O2) into y_1, the rest into y_2 (YSPLIT_O1, YSPLIT_O2
// multiples of 128, so a block's column tile lies in one member), each through MQN_EPIS(member, m, n, t) over the member's own column n
// (a QDQ encoder's merged q / k / v product, sliced into its members: the product's scales, then each member's output quantize /
// dequantize and bias). The product is summed exactly as by the single form.
// MQN_YSPLIT_H (#2429, as mm_epi.slang's MM_EPI_YSPLIT_H, #1940): bit m set = member m's values are also stored as f16 (cvt.rn, as
// attention's own conversion of f32 K / V tiles) into yh_<m> (dense rows of the member's width in halves; parameters after y_1 / y_2):
// the K / V members that encoder attention reads as an f16 cache. MQN_YSPLIT_HO: those of them whose f32 rows are not stored (every
// reader takes the copy).
//
// Specialization macros: K (a multiple of 256; Q8_0R: 64, see MQN_KTAIL), N (MQN_MULTI: all rows), Y_STRIDE, ROW_BYTES, MQN_FMT, MQN_BM, MQN_DUAL,
// MQN_SPLIT, MQN_RAW, MQN_MULTI, MULTI_O1, MULTI_O2, MQN_S0, MQN_S1, MQN_S2, MQN_SKIP; MQN_YSPLIT, YSPLIT_O1, YSPLIT_O2, MQN_YSPLIT_H, MQN_YSPLIT_HO; MQN_MOE, MQN_X_DIV, S,
// MAXTILES, EXPERT_BYTES.
// Dynamic shared memory: MQN_SMEM_BYTES (NativeMmqSharedBytes in GraphLowerer.NativeMmq.cs).
// Requires 16-byte aligned x and q8_1 rows (K % 64 == 0), weights 16-byte aligned (Q6_K: 2-byte aligned blocks; IQ4_XS: 136-byte
// superblocks, so rows are only 8-byte aligned when K % 512 != 0, and it loads 8 bytes at a time; Q4Z_G32 rows are multiples of 160
// bytes and load 8 bytes at a time, Q4Z_G128's 68-byte blocks only 4-byte aligned, loaded as words in the staged form, as the 16-byte
// chunks around them in the raw ring; Q8_0R rows of 17 K / 16 bytes: 8-byte aligned at K % 256 == 128, 4-byte at K % 128 == 64, copied
// in 8 / 4-byte cp.async parts, MQN_Q8A). Grid: x = token
// tiles, y = weight tiles (128 rows; the dual form 64 outputs), z = K splits.
#ifndef MQN_BM
#define MQN_BM 128
#endif
#ifndef MQN_DUAL
#define MQN_DUAL 0
#endif
#ifndef MQN_SPLIT
#define MQN_SPLIT 1
#endif
#ifndef MQN_Y8
#define MQN_Y8 0
#endif
#ifndef MQN_Y8_ARG
#define MQN_Y8_ARG 0
#endif
#ifndef MQN_MULTI
#define MQN_MULTI 0
#endif
#if MQN_MULTI && (MQN_DUAL || MQN_Y8 || MQN_MULTI > 3)
#error "gemm_mmq_native: MQN_MULTI 2 or 3, without the dual form"
#endif
#ifndef MQN_EPI_SCALARS
#define MQN_EPI_SCALARS
#endif
#ifndef MQN_YSPLIT
#define MQN_YSPLIT 0
#endif
#ifndef MQN_YSPLIT_H
#define MQN_YSPLIT_H 0
#endif
#ifndef MQN_YSPLIT_HO
#define MQN_YSPLIT_HO 0
#endif
#if (MQN_YSPLIT_H && !MQN_YSPLIT) || (MQN_YSPLIT_HO & ~MQN_YSPLIT_H) || MQN_YSPLIT_H >= (1 << MQN_YSPLIT)
#error "gemm_mmq_native: MQN_YSPLIT_H with MQN_YSPLIT, one bit per member; MQN_YSPLIT_HO a subset of it"
#endif
#if MQN_YSPLIT && (MQN_DUAL || MQN_Y8 || MQN_Y8_ARG || MQN_MULTI || MQN_MOE || MQN_YSPLIT > 3 || !defined(MQN_EPIS) || YSPLIT_O1 % 128 != 0 || (MQN_YSPLIT > 2 && YSPLIT_O2 % 128 != 0))
#error "gemm_mmq_native: MQN_YSPLIT 2 or 3 in the dense single form, with MQN_EPIS and member offsets at multiples of 128"
#endif
#if MQN_Y8 && (!MQN_DUAL || N % 32 != 0)
#error "gemm_mmq_native: MQN_Y8 needs the dual form and N % 32 == 0"
#endif
#if MQN_FMT != 4 && MQN_FMT != 5 && MQN_FMT != 6 && MQN_FMT != 8 && MQN_FMT != 20 && MQN_FMT != 23 && MQN_FMT != 61 && MQN_FMT != 62 && MQN_FMT != 161
#error "gemm_mmq_native: MQN_FMT 4, 5, 6, 8, 20 (IQ4_NL), 23 (IQ4_XS), 61 (Q4Z_G32), 62 (Q4Z_G128) or 161 (Q4Z_G32C)"
#endif
// The Q4Z formats: Q4Z_G32, Q4Z_G128 and Q4Z_G32C (#2344: Q4Z_G32 in compact 148-byte blocks of 8 groups { u8 qs[4][16]; f16 d[8];
// u8 z[4]; u8 qs[4][16] }, quant_group.slang; its zero points are integers 0..15 by construction).
#define MQN_Q4Z (MQN_FMT == 61 || MQN_FMT == 62 || MQN_FMT == 161)
// MQN_ZINT (Q4Z_G32 / Q4Z_G128, #1387): every zero point z is an integer code 0..15 (GPTQ / AWQ / compressed-tensors store them as
// integers; WeightInfo.IntegerZero). The B codes are then the signed q - z (-15..15) and the MMA sums C' = sum q_x (q - z) exactly, so
// a block adds d_x * (d * C') with no minimum term: two FFMAs per accumulator and block instead of three (the third was a third of the
// epilogue's FFMAs, and the epilogue ~30 % of the kernel's time on the RTX PRO 6000). The sum differs from the minimum-term form only in
// rounding (C' is exact, the - z d s_x product was rounded), so MQN_ZINT 0 and 1 are not bit-identical; the raw ring and the staged form
// of one MQN_ZINT are.
#ifndef MQN_ZINT
#define MQN_ZINT 0
#endif
#if MQN_ZINT && !MQN_Q4Z
#error "gemm_mmq_native: MQN_ZINT is a Q4Z_G32 / Q4Z_G128 / Q4Z_G32C form"
#endif
// The minimum term (Q4_K / Q5_K: dmin * m; Q4Z: z * d unless MQN_ZINT): one more FFMA per accumulator and block.
#define MQN_MIN (MQN_FMT == 4 || MQN_FMT == 5 || (MQN_Q4Z && !MQN_ZINT))
#define MQN_BN 128
#define MQN_BK 128
#define MQN_THREADS 256
#define MQN_WT 2
#define MQN_WW (MQN_THREADS / 32 / MQN_WT)
#define MQN_TM (MQN_BM / MQN_WT)
#define MQN_TN (MQN_BN / MQN_WW)
#define MQN_FM (MQN_TM / 16)
#define MQN_FN (MQN_TN / 8)
// Tile row of fragment i of warp row wt: fragments interleave over the warp rows (i * MQN_WT + wt), so a tile only partly
// filled with tokens (the last token tile) spreads its live fragments over both warp rows.
#define MQN_FROW(i) (((i) * MQN_WT + wt) * 16)
// MQN_SKIP (default 1): MMAs of fragments wholly past the last token are skipped (warp-uniform), so a part-filled token tile
// costs less than a full one. Outputs are unchanged (rows are independent, rows past T are never stored).
#ifndef MQN_SKIP
#define MQN_SKIP 1
#endif
// The K loop of a step is instantiated per count of live fragments (mq_nf<NF>, NF <= MQN_FM; MQN_DISPATCH) so that every form
// stays straight-line code: a run-time test per fragment in the unrolled loop cost 40 % of a full tile.
template <int V> struct mq_nf { static constexpr int v = V; };
#define MQN_NF_CLAMP(n) ((n) < MQN_FM ? (n) : MQN_FM)
#if MQN_SKIP
#define MQN_DISPATCH(body) \
    if (nlive >= MQN_FM) body(mq_nf<MQN_FM>()); \
    else if (nlive == 1) body(mq_nf<1>()); \
    else if (MQN_FM > 2 && nlive == 2) body(mq_nf<MQN_NF_CLAMP(2)>()); \
    else if (MQN_FM > 3 && nlive == 3) body(mq_nf<MQN_NF_CLAMP(3)>()); \
    else body(mq_nf<0>());
#else
#define MQN_DISPATCH(body) body(mq_nf<MQN_FM>());
#endif
#if MQN_TM % 16 != 0
#error "gemm_mmq_native: MQN_BM 64 or 128"
#endif
#define MQN_RS 144
#define MQN_QROW ((unsigned long long)K + K / 4)
#define MQN_XS (MQN_BM * MQN_RS)
#define MQN_XD (MQN_BM * 32)
#define MQN_WS (MQN_BN * MQN_RS)
#define MQN_WD (MQN_BN * 4 * 16)
#define MQN_STAGE (MQN_XS + MQN_XD + MQN_WS + MQN_WD)
// MQN_RAW (Q4_K / Q5_K / Q6_K / Q4Z_G32 / Q4Z_G128, the default there): raw weight rows by cp.async in a ring, see the main loop. MQN_DEBUG_NOX /
// MQN_DEBUG_NOEPI (timing only, wrong results): no copies after the first two steps / int32 sums added without scales.
#ifndef MQN_RAW
#define MQN_RAW (MQN_FMT == 4 || MQN_FMT == 5 || MQN_FMT == 6 || MQN_Q4Z)
#endif
#if MQN_RAW && MQN_FMT != 4 && MQN_FMT != 5 && MQN_FMT != 6 && !MQN_Q4Z
#error "gemm_mmq_native: MQN_RAW is the Q4_K / Q5_K / Q6_K / Q4Z form"
#endif
#ifndef MQN_MOE
#define MQN_MOE 0
#endif
#if MQN_MOE && (!MQN_RAW || MQN_SPLIT > 1 || MQN_MULTI || MQN_Y8_ARG)
#error "gemm_mmq_native: MQN_MOE is a raw-ring form without K split, multi-output form or MQN_Y8_ARG"
#endif
#if MQN_MOE
// The q8_1 row of activation row r of the routing tile (rows past the tile clamped to its last).
#ifdef MQN_X_DIV
#define MQN_XROW(r) (p.x + (mq_u64)(p.scratch[1 + 3 * MAXTILES + rowOff + min((mq_u32)(r), rowsT - 1)] / MQN_X_DIV) * MQN_QROW)
#else
#define MQN_XROW(r) (p.x + (mq_u64)(rowOff + min((mq_u32)(r), rowsT - 1)) * MQN_QROW)
#endif
// The dual epilogue of output o (the expert's generated epilogue).
#define MQN_EPI2O(a, b, o) NM_EPI2(a, b, expert, o)
#else
#define MQN_XROW(r) (p.x + (mq_u64)min(t0 + (r), p.T - 1) * MQN_QROW)
#define MQN_EPI2O(a, b, o) MQN_EPI2(a, b)
#endif
// Activation stages of the raw ring (MQN_RXN 2 or 3; the weights always take 3). 2: Q4_K 1-5 % fewer cycles than 3 (#357), and
// Q5_K's 3 x 34 KiB stages would not fit 99 KiB.
// MQN_SK (#1959, docs/benchmarks/1959.md; the dense single and dual forms of one token tile on the raw ring, without K split): an even
// split of all column tiles' K steps between the grid's blocks (grid y = G, at most one block per SM, all resident; G < tiles < 2 G), so
// no SM idles in a second round (Qwen3-8B-AWQ gate / up at 64 rows: 192 tiles on 170 SMs). Block b takes the steps
// [b U / G, (b + 1) U / G) of the U = tiles x MQN_STEPS steps; a range is at least one tile's steps, so a tile is split between at most two
// adjacent blocks. The block holding a tile's first steps (its head) computes them first, stores the raw f32 accumulators into its
// slot of part (MQN_THREADS x MQN_FM x MQN_FN float4, in the fragment order) and raises one flag per warp (arrivals[8 b + warp]); the block
// holding the tile's last steps (its tail) computes them last, starting its accumulators from the partial (each warp waits for its flag
// and resets it, so every launch leaves the flags zero; the partial's L2 lines are discarded without a write-back) and stores the
// tile. The MMA chain over K is a whole tile's with the f32 partial as the accumulator in between: the same results bit for bit, as
// gemm_fp4_native.cu's F4_SK (#1961). Heads never wait, so every tail's head completes.
// MQN_SK 2 (#2477, docs/benchmarks/2477.md; grids under one round of column tiles; also the q / k / v form, MQN_MULTI with every member
// unsplit, over the concatenated members' column tiles): the same split of the steps, but every piece starts
// from zero, so no block waits for another's partial before its MMAs. With fewer steps per block than per tile (Qwen3.8-27B's in_proj,
// 128 tiles of 40 steps on 188 SMs: 27.2 steps per block) the chained form's tail waits for its head's whole piece, so the tile's 40
// steps stay one serial chain (#2404: slower than whole tiles). Here a tile's pieces (two or three, of adjacent blocks) run side by
// side: every piece but the tile's last stores its raw accumulators and raises its flags as a head does, and the block holding the
// tile's last steps (its owner, computing them last) adds the pieces in K order, ((p_first + ...) + own), then stores the tile. A
// split-K sum with fixed piece boundaries: deterministic, independent of arrival order and of the batch's rows (the boundaries depend
// on the grid and the column tiles only), but not bit-identical to whole tiles, as the K split (MQN_SPLIT) is not. Every block needs at
// least one step (U >= G; the lowering: U >= 2 G), or an owner would wait for the flags of a block without a piece.
#ifndef MQN_SK
#define MQN_SK 0
#endif
#if MQN_SK != 0 && MQN_SK != 1 && MQN_SK != 2
#error "gemm_mmq_native: MQN_SK 0, 1 (chained pieces) or 2 (pieces summed by the tile's owner)"
#endif
#if MQN_SK && (MQN_SPLIT > 1 || (MQN_MULTI && MQN_SK != 2) || MQN_MOE || MQN_YSPLIT || !MQN_RAW || MQN_FMT == 6)
#error "gemm_mmq_native: MQN_SK is a dense single / dual raw-ring form without K split (MQN_SK 2: also the q / k / v form, all splits 1)"
#endif
#ifndef MQN_RXN
#define MQN_RXN 2
#endif
#if MQN_RXN != 2 && MQN_RXN != 3
#error "gemm_mmq_native: MQN_RXN 2 or 3"
#endif
// Weight stages of the raw ring (MQN_RWN 3 or 4; #1959; MQN_WPAIR below: 4-8). 4 (Q4Z only: Q5_K's high-bit slots follow the 3-stage schedule) with
// MQN_RXN 3 issues the weights three steps and the activations two steps ahead, so the top of a step waits for the copies of two
// steps before (cp.async.wait_group 1) instead of all of them: a decode-sized block (64 token rows, ~5k cycles per step) otherwise
// waits on each step's DRAM weight copies issued only one step earlier.
#ifndef MQN_RWN
#define MQN_RWN 3
#endif
// MQN_WPAIR (Q4Z_G32 and Q4Z_G32C, #2361): the weights of a step pair (steps 2p, 2p + 1: 160 contiguous bytes per row, 32-byte aligned) are issued
// together, at the step whose lead step is the even one, into two weight stages; the odd step issues none (the range's first step,
// when odd, is issued alone). A step's 80-byte windows cut the 32-byte sectors (every odd step's starts mid-sector): a copy-only model
// of the 27B's gate / up stream on the RTX 4090 (all SMs, 128 rows per block) reads 80-byte windows at ~525 GB/s, 160-byte ones at
// ~806 GB/s, which is where the 64-row decode GEMMs sat (docs/benchmarks/2361.md). MQN_WPAIR 4: groups of four steps (320 bytes; no
// faster in the GEMM, kept for measurements). The weights lead by MQN_RWN - MQN_WPAIR steps (the group's later steps by more) and take
// MQN_RWN stages (the lowering: MQN_WPAIR 2, MQN_RWN 4, MQN_RXN 2). The MMAs and the scale tables are unchanged: bit-identical.
// Q4Z_G32C (#2344): a step pair is one 148-byte block; its two steps' 6-chunk windows (84 bytes each, overlapping by 20) are issued together,
// or (MQN_WBLK, below) the block once.
#ifndef MQN_WPAIR
#define MQN_WPAIR 0
#endif
// #2405: the same issue order for the other raw-ring formats but Q6_K (its own ring). Q4Z_G128: a pair is two 68-byte blocks (136
// contiguous bytes, the 10 chunks around both windows overlap in one); Q4_K / Q5_K: a pair is one superblock (step 2p's and 2p + 1's
// 64 code bytes, 128 contiguous, with the head: 144 / 176 contiguous bytes; the second step's head copy hits the same chunk). Q5_K's
// two high-bit slots (superblock sb in slot sb & 1, copied with its even step) are overwritten by superblock sb + 2's copy, issued
// MQN_RWL steps before step 2 sb + 4, which must come after step 2 sb + 1: MQN_RWL <= 2, so Q5_K takes MQN_WPAIR 2 with MQN_RWN 4 only
// (groups of four issue a superblock's step two steps before its own lead as well). The expert-grouped
// form (MQN_MOE) takes it as the dense forms do (its weight rows come from the tile's expert). docs/benchmarks/2405.md.
#if MQN_WPAIR && (!(MQN_Q4Z || MQN_FMT == 4 || MQN_FMT == 5) || !MQN_RAW || (MQN_WPAIR != 2 && MQN_WPAIR != 4) || MQN_RWN < MQN_WPAIR + 2 || MQN_RWN > MQN_WPAIR + 4)
#error "gemm_mmq_native: MQN_WPAIR (2 or 4) is the Q4_K / Q5_K / Q4Z raw-ring form with MQN_RWN of MQN_WPAIR + 2 .. MQN_WPAIR + 4"
#endif
#if MQN_WPAIR && MQN_FMT == 5 && (MQN_WPAIR != 2 || MQN_RWN != 4)
#error "gemm_mmq_native: Q5_K's high-bit slots take MQN_WPAIR 2 with MQN_RWN 4 only (the weights lead by 2 steps at most)"
#endif
#if !MQN_WPAIR && MQN_RWN != 3 && !(MQN_RWN == 4 && MQN_Q4Z)
#error "gemm_mmq_native: MQN_RWN 3, or 4 for the Q4Z formats"
#endif
// Steps the weight copies lead the step that reads them (the pair form: its even step).
#if MQN_WPAIR
#define MQN_RWL (MQN_RWN - MQN_WPAIR)
#else
#define MQN_RWL (MQN_RWN - 1)
#endif
// MQN_WBLK (Q4Z_G32C with MQN_WPAIR 2 and an even MQN_RWN; the default there, #2386): block slots. The weight ring holds MQN_RWN / 2 slots of
// one 148-byte block per row (the 10 16-byte chunks around it, 176-byte rows: a 44-word stride keeps the B words of rows g conflict-free),
// block p in slot (p - s0 / 2) % (MQN_RWN / 2), copied when its even step is due (or with the range's first step, when odd: the whole block
// then, its first half unread). 10 chunks per row and step pair instead of the windows' 12; 2 slots of 176-byte rows take 352 bytes per row
// instead of the windows' 4 x 112, so 128-row tiles take the pair ring too. A slot is overwritten MQN_RWL steps before its block's first step, after
// the barrier that ends the reads of the block before (the step just finished): the windows' stage reuse, by blocks. Bit-identical.
#ifndef MQN_WBLK
#define MQN_WBLK (MQN_FMT == 161 && MQN_WPAIR == 2 && MQN_RWN % 2 == 0)
#endif
#if MQN_WBLK && (MQN_FMT != 161 || MQN_WPAIR != 2 || MQN_RWN % 2 != 0)
#error "gemm_mmq_native: MQN_WBLK is Q4Z_G32C's pair ring (MQN_WPAIR 2) with an even MQN_RWN"
#endif
// Copy groups a step may leave pending at its top: step s needs x(s) (committed MQN_RXN - 1 steps before) and, for the scale table
// decoded one step ahead, w(s + 1) (committed MQN_RWL - 1 steps before, at the latest).
#ifndef MQN_RPEND
#define MQN_RPEND ((MQN_RXN - 2) < (MQN_RWL - 2) ? (MQN_RXN - 2) : (MQN_RWL - 2))
#endif
#define MQN_RXS (MQN_BM * 128)
#define MQN_RXST (MQN_RXS + MQN_XD)
#define MQN_RWS (MQN_BN * 64)
// Q4Z_G32C: 112 bytes per weight row (the 6 chunks around a step's 84 bytes; a 28-word stride keeps the B words of rows g conflict-free);
// MQN_WBLK: 176 bytes per row of a block slot, MQN_RWN / 2 slots (MQN_RWSL).
#if MQN_WBLK
#define MQN_RWROW 176
#define MQN_RWSL (MQN_RWN / 2)
#elif MQN_FMT == 161
#define MQN_RWROW 112
#define MQN_RWSL MQN_RWN
#else
#define MQN_RWROW 80
#define MQN_RWSL MQN_RWN
#endif
#define MQN_RWST (MQN_BN * MQN_RWROW)
#define MQN_RW0 (MQN_RXN * MQN_RXST)
#define MQN_RQ0 (MQN_RW0 + MQN_RWSL * MQN_RWST)
#if MQN_FMT == 5
#define MQN_RQS (MQN_BN * 32)
#else
#define MQN_RQS 0
#endif
#define MQN_RT0 (MQN_RQ0 + 2 * MQN_RQS)
#define MQN_RTBL (MQN_BN * 4 * 8)
// Q6_K's raw ring (MQN_RAW, FMT 6): two stages of [activation rows | activation block scales | 80 bytes per weight row: the 16-byte
// chunks around the step's 64 ql bytes], two superblock slots of 112 bytes per weight row (the 6 chunks around qh, scales and d;
// 112-byte stride: conflict-free B words), two (d_lo, d_hi) tables.
#define MQN_R6L (MQN_RXS + MQN_XD)
#define MQN_R6ST (MQN_R6L + MQN_BN * 80)
#define MQN_R6H0 (2 * MQN_R6ST)
#define MQN_R6HS (MQN_BN * 112)
#define MQN_R6T0 (MQN_R6H0 + 2 * MQN_R6HS)
// Q8_0R (staged form): two slots of the raw f16 block scales of a step (8 bytes per row) after the two stages, copied two steps ahead.
#define MQN_R8D0 (2 * MQN_STAGE)
#if MQN_RAW && MQN_FMT == 6
#define MQN_SMEM_BYTES (MQN_R6T0 + 2 * MQN_RTBL)
#elif MQN_RAW
#define MQN_SMEM_BYTES (MQN_RT0 + 2 * MQN_RTBL)
#elif MQN_FMT == 8
#define MQN_SMEM_BYTES (MQN_R8D0 + 2 * MQN_BN * 8)
#else
#define MQN_SMEM_BYTES (2 * MQN_STAGE)
#endif
// K steps of MQN_BK values; Q8_0R takes K % 128 == 64 too (#1449: gpt-oss's LM head, K = 2880): its last step holds 64 values
// (MQN_KTAIL), whose copies stop at the row ends and whose MMAs run the first two 32-value blocks only.
#define MQN_STEPS ((K + MQN_BK - 1) / MQN_BK)
#define MQN_KTAIL (K % MQN_BK)
#if MQN_KTAIL != 0 && !(MQN_FMT == 8 && !MQN_RAW && MQN_KTAIL == 64)
#error "gemm_mmq_native: K % 128 == 64 only for Q8_0R"
#endif
// True in the 64-value last step of a K % 128 == 64 matmul.
#define MQN_TAIL(s) (MQN_KTAIL != 0 && (s) == MQN_STEPS - 1)
#define MQN_MAGIC 0x4B400000
#define MQN_MAGICF 12582912.0f
#if MQN_DUAL
#define MQN_PN (2 * N)
#else
#define MQN_PN N
#endif
#if MQN_MULTI
#if MQN_MULTI > 2
#define MQN_N1 (MULTI_O2 - MULTI_O1)
#define MQN_N2 (N - MULTI_O2)
#else
#define MQN_N1 (N - MULTI_O1)
#define MQN_N2 0
#define MQN_S2 1
#endif
// Column tiles and (column tile, split) units of each member.
#define MQN_C0 (MULTI_O1 / MQN_BN)
#define MQN_C1 ((MQN_N1 + MQN_BN - 1) / MQN_BN)
#define MQN_C2 ((MQN_N2 + MQN_BN - 1) / MQN_BN)
#define MQN_U0 (MQN_C0 * MQN_S0)
#define MQN_U1 (MQN_C1 * MQN_S1)
#if MULTI_O1 % MQN_BN != 0 || (MQN_MULTI > 2 && MQN_N1 % MQN_BN != 0)
#error "gemm_mmq_native: MULTI_O1 / MULTI_O2 multiples of 128"
#endif
#if MQN_SK && (MQN_S0 != 1 || MQN_S1 != 1 || MQN_S2 != 1)
#error "gemm_mmq_native: the q / k / v form's stream-K (MQN_SK 2) takes no member K splits"
#endif
#endif

// #pragma unroll with a macro count (nvcc does not expand macros in the pragma itself; NVRTC does).
#define MQN_PRAGMA(x) _Pragma(#x)
#define MQN_UNROLL(n) MQN_PRAGMA(unroll n)

typedef unsigned int mq_u32;
typedef unsigned long long mq_u64;

// The f16 copy of each member (MQN_YSPLIT_H bit set), else a null pointer the store never writes through.
#if MQN_YSPLIT_H & 1
#define MQN_YH0 p.yh_0
#else
#define MQN_YH0 ((unsigned short*)nullptr)
#endif
#if MQN_YSPLIT_H & 2
#define MQN_YH1 p.yh_1
#else
#define MQN_YH1 ((unsigned short*)nullptr)
#endif
#if MQN_YSPLIT_H & 4
#define MQN_YH2 p.yh_2
#else
#define MQN_YH2 ((unsigned short*)nullptr)
#endif

// A compile-time member index (MQN_YSPLIT's per-member store loops).
template <unsigned int M>
struct mq_member
{
    static constexpr unsigned int value = M;
};

#if MQN_MOE
struct MqnParams
{
    const unsigned char* x;
    const unsigned char* w;
#if MQN_DUAL
    const unsigned char* w_1;
#endif
    const mq_u32* scratch;
    float* y;
#if MQN_Y8
    unsigned char* y8;  // the q8_1 rows of the dual products, per item
#endif
#ifdef NM_EPI_FIELDS
    NM_EPI_FIELDS
#endif
    mq_u32 T;
};
#else
struct MqnParams
{
    const unsigned char* x;
    const unsigned char* w;
    float* y;
#if MQN_DUAL
    const unsigned char* w_1;
#endif
#if MQN_MULTI
    const unsigned char* w_1;
#if MQN_MULTI > 2
    const unsigned char* w_2;
#endif
    float* y_1;
#if MQN_MULTI > 2
    float* y_2;
#endif
#endif
#if MQN_YSPLIT
    float* y_1;
#if MQN_YSPLIT > 2
    float* y_2;
#endif
#endif
#if MQN_YSPLIT_H & 1
    unsigned short* yh_0;   // MQN_YSPLIT_H (#2429): the f16 copies of the members of its bits
#endif
#if MQN_YSPLIT_H & 2
    unsigned short* yh_1;
#endif
#if MQN_YSPLIT_H & 4
    unsigned short* yh_2;
#endif
#if MQN_Y8 || MQN_Y8_ARG
    unsigned char* y8;  // the q8_1 rows of y
#endif
    float* part;        // MQN_SPLIT > 1: the partial slices
    mq_u32* arrivals;   // MQN_SPLIT > 1: one counter per output tile
#if defined(MQN_EPI1) || defined(MQN_EPIS)
    MQN_EPI_FIELDS      // the generated store epilogue's tensors (#1692, #1710)
#endif
    mq_u32 T;
#if defined(MQN_EPI1) || defined(MQN_EPIS)
    MQN_EPI_SCALARS     // its one-element constants (float c0; ...), after T (#1740)
#endif
};
#endif

// Predicated global stores (live: store, else nothing; #1274, #1636): the epilogue writes through these instead of branching on each
// lane's row, so ptxas has no per-lane branch to sink the accumulators' last mma.sync into (docs/notes/cuda.md, "Never branch on a
// per-lane condition ..."; gemm_fp4_native.cu's f4n_st2). st2: two f32 (8-byte aligned), st1: one f32.
static __device__ __forceinline__ void mq_st2(float* a, float v0, float v1, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %3, 0;\n @q st.global.v2.f32 [%0], {%1, %2};\n}\n"
                 :: "l"(a), "f"(v0), "f"(v1), "r"((mq_u32)live) : "memory");
}

static __device__ __forceinline__ void mq_st1(float* a, float v, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q st.global.f32 [%0], %1;\n}\n" :: "l"(a), "f"(v), "r"((mq_u32)live) : "memory");
}

#if MQN_YSPLIT_H
// Predicated f16 stores (round to nearest even, as attention's f32tof16 of f32 K / V tiles; MQN_YSPLIT_H, #2429): sth2 two halves as one
// 4-byte aligned word, sth1 one half.
static __device__ __forceinline__ void mq_sth2(unsigned short* a, float v0, float v1, bool live)
{
    asm volatile("{\n .reg .pred q;\n .reg .b16 h0, h1;\n .reg .b32 w;\n setp.ne.u32 q, %3, 0;\n cvt.rn.f16.f32 h0, %1;\n cvt.rn.f16.f32 h1, %2;\n"
                 " mov.b32 w, {h0, h1};\n @q st.global.b32 [%0], w;\n}\n"
                 :: "l"(a), "f"(v0), "f"(v1), "r"((mq_u32)live) : "memory");
}

static __device__ __forceinline__ void mq_sth1(unsigned short* a, float v, bool live)
{
    asm volatile("{\n .reg .pred q;\n .reg .b16 h;\n setp.ne.u32 q, %2, 0;\n cvt.rn.f16.f32 h, %1;\n @q st.global.b16 [%0], h;\n}\n"
                 :: "l"(a), "f"(v), "r"((mq_u32)live) : "memory");
}

#endif
// One 32-bit word; st2 / st1 through the L2 only (__stcg) for the split's partial sums.
static __device__ __forceinline__ void mq_stw1(void* a, mq_u32 w, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q st.global.b32 [%0], %1;\n}\n" :: "l"(a), "r"(w), "r"((mq_u32)live) : "memory");
}

static __device__ __forceinline__ void mq_st2cg(float* a, float v0, float v1, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %3, 0;\n @q st.global.cg.v2.f32 [%0], {%1, %2};\n}\n"
                 :: "l"(a), "f"(v0), "f"(v1), "r"((mq_u32)live) : "memory");
}

static __device__ __forceinline__ void mq_st1cg(float* a, float v, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q st.global.cg.f32 [%0], %1;\n}\n" :: "l"(a), "f"(v), "r"((mq_u32)live) : "memory");
}

static __device__ __forceinline__ void mq_cp16(mq_u32 dst, const void* src)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}

static __device__ __forceinline__ void mq_cp8(mq_u32 dst, const void* src)
{
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(dst), "l"(src));
}

static __device__ __forceinline__ void mq_commit()
{
    asm volatile("cp.async.commit_group;\n" ::);
}

static __device__ __forceinline__ void mq_wait_all()
{
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

static __device__ __forceinline__ void mq_ldsm4(mq_u32 addr, mq_u32& r0, mq_u32& r1, mq_u32& r2, mq_u32& r3)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// c = a * b + 0x4B400000 on int8 (16 tokens x 32 values) x (32 values x 8 weight rows).
static __device__ __forceinline__ void mq_mma32(int* c, const mq_u32* a, mq_u32 b0, mq_u32 b1)
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(MQN_MAGIC));
}

// The 16-value form (Q6_K's half blocks): a0 / a1 the A registers of 16 values, b the B register.
static __device__ __forceinline__ void mq_mma16(int* c, mq_u32 a0, mq_u32 a1, mq_u32 b)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b), "r"(MQN_MAGIC));
}

static __device__ __forceinline__ void mq_sts16(mq_u32 addr, mq_u32 a, mq_u32 b, mq_u32 c, mq_u32 d)
{
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}

static __device__ __forceinline__ void mq_sts16f(mq_u32 addr, float a, float b, float c, float d)
{
    asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};\n" :: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}

static __device__ __forceinline__ float mq_h2f(mq_u32 bits)
{
    // NVRTC compiles this file without the CUDA headers (no __half).
    float f;
    asm("cvt.f32.f16 %0, %1;\n" : "=f"(f) : "h"((unsigned short)bits));
    return f;
}

// The weight rows of a block: its matrix (the dual form: both), the first row of its tile and the matrix's last row.
struct MqnW
{
    const unsigned char* w;
#if MQN_DUAL
    const unsigned char* w_1;
#endif
    mq_u32 row0, last;
};

// Weight row of tile row r (rows past the matrix clamped to its last). The dual form interleaves w (even rows) and w_1 (odd).
static __device__ __forceinline__ const unsigned char* mq_wrow(const MqnW& p, mq_u32 r)
{
#if MQN_DUAL
    const unsigned char* w = (r & 1) ? p.w_1 : p.w;
    return w + (mq_u64)min(p.row0 + (r >> 1), p.last) * ROW_BYTES;
#else
    return p.w + (mq_u64)min(p.row0 + r, p.last) * ROW_BYTES;
#endif
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Weight staging per format (the staged form, MQN_RAW 0). WRegs holds a step's raw weight words (loaded during the previous step's
// MMAs); wload issues the loads of step s, wstore unpacks them into the stage's int8 rows (ws) and block scale words (wd: [4 blocks]
// [128 rows] float4). Q8_0R has no WRegs (wcopy, and the scale slots in the main loop).
#if MQN_FMT == 4 || MQN_FMT == 5
#if MQN_FMT == 4
#define MQN_BB 144
#define MQN_QS 16
#else
#define MQN_BB 176
#define MQN_QS 48
#endif
#define MQN_UNITS 2
struct WRegs
{
    uint4 q[MQN_UNITS];
#if MQN_FMT == 5
    uint4 h[MQN_UNITS];
#endif
    uint4 head;
};

static __device__ __forceinline__ void wload(const MqnW& p, WRegs& r, mq_u32 tid, mq_u32 s)
{
    const mq_u32 sb = s >> 1, half = s & 1;
#pragma unroll
    for (int i = 0; i < MQN_UNITS; i++)
    {
        // Unit u: row u / 4, 16-byte chunk c of the step's 64 code bytes.
        const mq_u32 u = tid + i * MQN_THREADS, row = u >> 2, c = u & 3;
        const unsigned char* b = mq_wrow(p, row) + (mq_u64)sb * MQN_BB;
        r.q[i] = __ldg((const uint4*)(b + MQN_QS + half * 64 + c * 16));
#if MQN_FMT == 5
        r.h[i] = __ldg((const uint4*)(b + 16 + (c & 1) * 16));
#endif
    }
    if (tid < MQN_BN)
    {
        r.head = __ldg((const uint4*)(mq_wrow(p, tid) + (mq_u64)sb * MQN_BB));
    }
}

static __device__ __forceinline__ void wstore(const WRegs& r, mq_u32 tid, mq_u32 s, mq_u32 ws, mq_u32 wd)
{
    const mq_u32 half = s & 1;
#pragma unroll
    for (int i = 0; i < MQN_UNITS; i++)
    {
        const mq_u32 u = tid + i * MQN_THREADS, row = u >> 2, c = u & 3;
        // Group gi = 2 * half + c / 2 of 64 values: low nibbles are its first 32 values (sub-block 2 gi), high nibbles the next 32.
        const mq_u32 k = (c >> 1) * 64 + (c & 1) * 16;
        mq_u32 lo[4], hi[4];
        const mq_u32 q[4] = { r.q[i].x, r.q[i].y, r.q[i].z, r.q[i].w };
#pragma unroll
        for (int e = 0; e < 4; e++)
        {
            lo[e] = q[e] & 0x0F0F0F0Fu;
            hi[e] = (q[e] >> 4) & 0x0F0F0F0Fu;
        }
#if MQN_FMT == 5
        const mq_u32 gi = 2 * half + (c >> 1);
        const mq_u32 h[4] = { r.h[i].x, r.h[i].y, r.h[i].z, r.h[i].w };
#pragma unroll
        for (int e = 0; e < 4; e++)
        {
            lo[e] |= ((h[e] >> (2 * gi)) & 0x01010101u) << 4;
            hi[e] |= ((h[e] >> (2 * gi + 1)) & 0x01010101u) << 4;
        }
#endif
        mq_sts16(ws + row * MQN_RS + k, lo[0], lo[1], lo[2], lo[3]);
        mq_sts16(ws + row * MQN_RS + k + 32, hi[0], hi[1], hi[2], hi[3]);
    }
    if (tid < MQN_BN)
    {
        // d, dmin and the 6-bit scales / minimums of sub-blocks 4 half .. 4 half + 3.
        const float d = mq_h2f(r.head.x), dmin = mq_h2f(r.head.x >> 16);
        const mq_u32 u0 = r.head.y, u1 = r.head.z, u2 = r.head.w;
        const mq_u32 sc = half ? ((u2 & 0x0F0F0F0Fu) | (((u0 >> 6) & 0x03030303u) << 4)) : (u0 & 0x3F3F3F3Fu);
        const mq_u32 mn = half ? (((u2 >> 4) & 0x0F0F0F0Fu) | (((u1 >> 6) & 0x03030303u) << 4)) : (u1 & 0x3F3F3F3Fu);
#pragma unroll
        for (int b = 0; b < 4; b++)
        {
            const float dw = d * (float)((sc >> (8 * b)) & 0xFF);
            mq_sts16f(wd + (b * MQN_BN + tid) * 16, dw, -MQN_MAGICF * dw, -dmin * (float)((mn >> (8 * b)) & 0xFF), 0.0f);
        }
    }
}
#elif MQN_FMT == 6
#define MQN_BB 210
struct WRegs
{
    mq_u32 a[5], b[5], h[5];   // the 4-byte words around ql[l], ql[l + 32] and qh[l] (blocks are only 2-byte aligned)
    mq_u32 sc[3], dw;          // the 8 scale bytes of the step's half and d
    mq_u32 shift, scshift;
};

static __device__ __forceinline__ void mq_words(const unsigned char* p, mq_u32* w)
{
    const mq_u32* a = (const mq_u32*)((mq_u64)p & ~3ull);
#pragma unroll
    for (int i = 0; i < 5; i++)
    {
        w[i] = __ldg(a + i);
    }
}

static __device__ __forceinline__ void wload(const MqnW& p, WRegs& r, mq_u32 tid, mq_u32 s)
{
    const mq_u32 sb = s >> 1, half = s & 1;
    // Unit tid: row tid / 2, values l = 16 j .. 16 j + 15 of each of the step's four 32-value groups.
    const mq_u32 row = tid >> 1, j = tid & 1;
    const unsigned char* b = mq_wrow(p, row) + (mq_u64)sb * MQN_BB;
    r.shift = ((mq_u32)(mq_u64)b & 2u) * 8u;
    mq_words(b + half * 64 + j * 16, r.a);
    mq_words(b + half * 64 + 32 + j * 16, r.b);
    mq_words(b + 128 + half * 32 + j * 16, r.h);
    if (tid < MQN_BN)
    {
        const unsigned char* hb = mq_wrow(p, tid) + (mq_u64)sb * MQN_BB;
        const unsigned char* q = hb + 192 + half * 8;
        const mq_u32* a = (const mq_u32*)((mq_u64)q & ~3ull);
        r.scshift = ((mq_u32)(mq_u64)q & 2u) * 8u;
        r.sc[0] = __ldg(a);
        r.sc[1] = __ldg(a + 1);
        r.sc[2] = __ldg(a + 2);
        r.dw = *(const unsigned short*)(hb + 208);
    }
}

static __device__ __forceinline__ void wstore(const WRegs& r, mq_u32 tid, mq_u32 s, mq_u32 ws, mq_u32 wd)
{
    const mq_u32 row = tid >> 1, j = tid & 1;
    mq_u32 v[4][4];
#pragma unroll
    for (int e = 0; e < 4; e++)
    {
        const mq_u32 qa = __funnelshift_r(r.a[e], r.a[e + 1], r.shift);
        const mq_u32 qb = __funnelshift_r(r.b[e], r.b[e + 1], r.shift);
        const mq_u32 qh = __funnelshift_r(r.h[e], r.h[e + 1], r.shift);
        v[0][e] = __vsub4((qa & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4), 0x20202020u);
        v[1][e] = __vsub4((qb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4), 0x20202020u);
        v[2][e] = __vsub4(((qa >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4), 0x20202020u);
        v[3][e] = __vsub4(((qb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4), 0x20202020u);
    }
#pragma unroll
    for (int gq = 0; gq < 4; gq++)
    {
        mq_sts16(ws + row * MQN_RS + gq * 32 + j * 16, v[gq][0], v[gq][1], v[gq][2], v[gq][3]);
    }
    if (tid < MQN_BN)
    {
        const float d = mq_h2f(r.dw);
        const mq_u32 s0 = __funnelshift_r(r.sc[0], r.sc[1], r.scshift), s1 = __funnelshift_r(r.sc[1], r.sc[2], r.scshift);
#pragma unroll
        for (int b = 0; b < 4; b++)
        {
            const mq_u32 word = b < 2 ? s0 : s1;
            const int lo = (int)(signed char)((word >> (16 * (b & 1))) & 0xFF), hi = (int)(signed char)((word >> (16 * (b & 1) + 8)) & 0xFF);
            const float dlo = d * (float)lo, dhi = d * (float)hi;
            mq_sts16f(wd + (b * MQN_BN + tid) * 16, dlo, -MQN_MAGICF * dlo, dhi, -MQN_MAGICF * dhi);
        }
    }
}
#elif MQN_FMT == 20 || MQN_FMT == 23
// IQ4 codebook {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113} as four words of int8 bytes (common.slang's IQ4_KV0..3).
#define MQN_KV0 0xBFAD9881u
#define MQN_KV1 0xF6EADDCFu
#define MQN_KV2 0x26190D01u
#define MQN_KV3 0x71594535u

// The codes of 4 code bytes q: lo the low nibbles' (bytes in order), hi the high ones'. llama.cpp's get_int_from_table_16: the low 3
// bits of a nibble pick a byte of KV0:KV1 and of KV2:KV3, bit 3 picks between them, two permutes split low and high nibbles. A
// run-time indexed array would live in local memory (#1277).
static __device__ __forceinline__ void mq_iq4_pair(mq_u32 q, mq_u32& lo, mq_u32& hi)
{
    const mq_u32 sel = 0x32103210u | ((q & 0x88888888u) >> 1);
    const mq_u32 t0 = __byte_perm(__byte_perm(MQN_KV0, MQN_KV1, q), __byte_perm(MQN_KV2, MQN_KV3, q), sel);
    const mq_u32 t1 = __byte_perm(__byte_perm(MQN_KV0, MQN_KV1, q >> 16), __byte_perm(MQN_KV2, MQN_KV3, q >> 16), sel >> 16);
    lo = __byte_perm(t0, t1, 0x6420);
    hi = __byte_perm(t0, t1, 0x7531);
}

// The 32 codes of one IQ4 block's 16 code bytes q[0..3] into its 32-byte slot of an int8 weight row: values 0..15 are the low
// nibbles, 16..31 the high ones.
static __device__ __forceinline__ void mq_iq4_store(mq_u32 addr, const mq_u32* q)
{
    mq_u32 lo[4], hi[4];
#pragma unroll
    for (int e = 0; e < 4; e++)
    {
        mq_iq4_pair(q[e], lo[e], hi[e]);
    }
    mq_sts16(addr, lo[0], lo[1], lo[2], lo[3]);
    mq_sts16(addr + 16, hi[0], hi[1], hi[2], hi[3]);
}

#if MQN_FMT == 23
// IQ4_XS: superblocks of 256 values = { f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128] } (136 bytes, 8-byte aligned), eight 32-value
// sub-blocks with the scale d * (ls - 32), ls = 4 bits of scales_l | 2 bits of scales_h << 4. Step s is half s & 1 of superblock
// s / 2: sub-blocks 4 half .. 4 half + 3.
#define MQN_BB 136
#define MQN_UNITS 2
struct WRegs
{
    uint2 q[MQN_UNITS][2];   // the sub-block's 16 code bytes
    uint2 head[MQN_UNITS];   // d, scales_h, scales_l
};

static __device__ __forceinline__ void wload(const MqnW& p, WRegs& r, mq_u32 tid, mq_u32 s)
{
    const mq_u32 sb = s >> 1, half = s & 1;
#pragma unroll
    for (int i = 0; i < MQN_UNITS; i++)
    {
        // Unit u: row u / 4, sub-block c of the step.
        const mq_u32 u = tid + i * MQN_THREADS, row = u >> 2, c = u & 3;
        const unsigned char* b = mq_wrow(p, row) + (mq_u64)sb * MQN_BB;
        const unsigned char* q = b + 8 + (half * 4 + c) * 16;
        r.head[i] = __ldg((const uint2*)b);
        r.q[i][0] = __ldg((const uint2*)q);
        r.q[i][1] = __ldg((const uint2*)(q + 8));
    }
}

static __device__ __forceinline__ void wstore(const WRegs& r, mq_u32 tid, mq_u32 s, mq_u32 ws, mq_u32 wd)
{
    const mq_u32 half = s & 1;
#pragma unroll
    for (int i = 0; i < MQN_UNITS; i++)
    {
        const mq_u32 u = tid + i * MQN_THREADS, row = u >> 2, c = u & 3, ib = half * 4 + c;
        const mq_u32 q[4] = { r.q[i][0].x, r.q[i][0].y, r.q[i][1].x, r.q[i][1].y };
        mq_iq4_store(ws + row * MQN_RS + c * 32, q);
        // scales_l is head.y: sub-block ib's 4 bits start at bit 4 ib; scales_h's 2 bits at bit 2 ib of head.x's high half.
        const mq_u32 ls = ((r.head[i].y >> (4 * ib)) & 0xFu) | (((r.head[i].x >> (16 + 2 * ib)) & 3u) << 4);
        const float dw = mq_h2f(r.head[i].x) * (float)((int)ls - 32);
        mq_sts16f(wd + (c * MQN_BN + row) * 16, dw, -MQN_MAGICF * dw, 0.0f, 0.0f);
    }
}
#else
// IQ4_NL: blocks of 32 values = { f16 d; u8 qs[16] } (18 bytes). A step's 4 blocks of a row are 72 bytes at an 8-byte aligned offset
// (rows of K / 32 * 18 bytes, K % 256 == 0: multiples of 144); thread tid takes blocks 2 j, 2 j + 1 (j = tid & 1) of row tid / 2,
// the 36 bytes from offset 36 j as 9 aligned words.
struct WRegs
{
    mq_u32 w[9];
};

static __device__ __forceinline__ void wload(const MqnW& p, WRegs& r, mq_u32 tid, mq_u32 s)
{
    const mq_u32 row = tid >> 1, j = tid & 1;
    const mq_u32* a = (const mq_u32*)(mq_wrow(p, row) + (mq_u64)s * 72 + j * 36);
#pragma unroll
    for (int i = 0; i < 9; i++)
    {
        r.w[i] = __ldg(a + i);
    }
}

static __device__ __forceinline__ void wstore(const WRegs& r, mq_u32 tid, mq_u32 s, mq_u32 ws, mq_u32 wd)
{
    (void)s;
    const mq_u32 row = tid >> 1, j = tid & 1;
    // Block 2 j: d in bytes 0..1, codes in bytes 2..17 (words shifted by 16 bits); block 2 j + 1: d in bytes 18..19, codes in words 5..8.
    const mq_u32 qa[4] = { __funnelshift_r(r.w[0], r.w[1], 16), __funnelshift_r(r.w[1], r.w[2], 16),
                           __funnelshift_r(r.w[2], r.w[3], 16), __funnelshift_r(r.w[3], r.w[4], 16) };
    const mq_u32 qb[4] = { r.w[5], r.w[6], r.w[7], r.w[8] };
    mq_iq4_store(ws + row * MQN_RS + (2 * j) * 32, qa);
    mq_iq4_store(ws + row * MQN_RS + (2 * j + 1) * 32, qb);
    const float da = mq_h2f(r.w[0]), db = mq_h2f(r.w[4] >> 16);
    mq_sts16f(wd + ((2 * j) * MQN_BN + row) * 16, da, -MQN_MAGICF * da, 0.0f, 0.0f);
    mq_sts16f(wd + ((2 * j + 1) * MQN_BN + row) * 16, db, -MQN_MAGICF * db, 0.0f, 0.0f);
}
#endif
#elif MQN_Q4Z
// Q4Z (#1330; GPTQ / AWQ / compressed-tensors int4 with a group scale and zero point): value = (q - z) * d with unsigned 4-bit codes q,
// staged as the int8 codes 0..15; the zero point is the minimum term m_w = z * d (f16 times f16, exact in f32), so per 32-value block
// sum_k x_k w_k = d_x * (d * C) - s_x * z * d with C the code product. 32 values of a block's 16 code bytes: values 0..15 the low
// nibbles, 16..31 the high ones (the Q4_0 layout).
// MQN_ZINT: the signed codes q - z of four code nibbles (bytes 0..15) and zz = z * 0x01010101: (q | 0x80) - z is 0x80 + q - z in every
// byte (0x71..0x8F, no borrow between bytes), and ^ 0x80 makes it the int8 q - z.
static __device__ __forceinline__ mq_u32 mq_q4z_signed(mq_u32 q, mq_u32 zz)
{
    return ((q | 0x80808080u) - zz) ^ 0x80808080u;
}

// z * 0x01010101 of the head word dz (f16 d, f16 z; z an integer 0..15 under MQN_ZINT).
static __device__ __forceinline__ mq_u32 mq_q4z_zz(mq_u32 dz)
{
    return (mq_u32)__float2int_rn(mq_h2f(dz >> 16)) * 0x01010101u;
}

// The staged codes of a block (zz = z * 0x01010101 under MQN_ZINT, else unused).
static __device__ __forceinline__ void mq_q4z_store_zz(mq_u32 addr, const mq_u32* q, mq_u32 zz)
{
#if MQN_ZINT
    mq_sts16(addr, mq_q4z_signed(q[0] & 0x0F0F0F0Fu, zz), mq_q4z_signed(q[1] & 0x0F0F0F0Fu, zz), mq_q4z_signed(q[2] & 0x0F0F0F0Fu, zz),
             mq_q4z_signed(q[3] & 0x0F0F0F0Fu, zz));
    mq_sts16(addr + 16, mq_q4z_signed((q[0] >> 4) & 0x0F0F0F0Fu, zz), mq_q4z_signed((q[1] >> 4) & 0x0F0F0F0Fu, zz),
             mq_q4z_signed((q[2] >> 4) & 0x0F0F0F0Fu, zz), mq_q4z_signed((q[3] >> 4) & 0x0F0F0F0Fu, zz));
#else
    (void)zz;
    mq_sts16(addr, q[0] & 0x0F0F0F0Fu, q[1] & 0x0F0F0F0Fu, q[2] & 0x0F0F0F0Fu, q[3] & 0x0F0F0F0Fu);
    mq_sts16(addr + 16, (q[0] >> 4) & 0x0F0F0F0Fu, (q[1] >> 4) & 0x0F0F0F0Fu, (q[2] >> 4) & 0x0F0F0F0Fu, (q[3] >> 4) & 0x0F0F0F0Fu);
#endif
}

static __device__ __forceinline__ void mq_q4z_store(mq_u32 addr, const mq_u32* q, mq_u32 dz)
{
    mq_q4z_store_zz(addr, q, MQN_ZINT ? mq_q4z_zz(dz) : 0u);
}

// The scale words of a block of scale d and zero point z: (d, -M d, -z d); MQN_ZINT: (d, -M d, 0) (the codes hold z).
static __device__ __forceinline__ void mq_q4z_scale_dz(mq_u32 addr, float d, float z)
{
    mq_sts16f(addr, d, -MQN_MAGICF * d, MQN_ZINT ? 0.0f : -z * d, 0.0f);
}

// The scale words of a block with the head word dz (f16 d, f16 z).
static __device__ __forceinline__ void mq_q4z_scale(mq_u32 addr, mq_u32 dz)
{
    mq_q4z_scale_dz(addr, mq_h2f(dz), mq_h2f(dz >> 16));
}

#if MQN_FMT == 161
// The offset in its first 16-byte chunk of Q4Z_G32C step s's 84 bytes in a row whose address has the low 4 bits low (74 s - 10 (s & 1)
// bytes after the row's start).
static __device__ __forceinline__ mq_u32 mq_q4zc_m(mq_u32 low, mq_u32 s)
{
    return (low + 74u * s - 10u * (s & 1u)) & 15u;
}

// MQN_WBLK: offset of step s's block in its first chunk (148 (s >> 1) = 4 (s >> 1) mod 16).
static __device__ __forceinline__ mq_u32 mq_q4zc_mb(mq_u32 low, mq_u32 s)
{
    return (low + 4u * (s >> 1)) & 15u;
}
#endif

#if MQN_FMT == 61
// Q4Z_G32: blocks of 32 = { f16 d; f16 z; u8 qs[16] } (20 bytes). A step's 4 blocks of a row are 80 bytes (rows of K / 32 * 20 bytes,
// K % 256 == 0: multiples of 160, so 16-byte aligned); thread tid takes blocks 2 j, 2 j + 1 (j = tid & 1) of row tid / 2, the 40
// bytes from offset 40 j as five aligned 8-byte loads: block 2 j's head in word 0 and codes in words 1..4, block 2 j + 1's in 5 and 6..9.
struct WRegs
{
    uint2 w[5];
};

static __device__ __forceinline__ void wload(const MqnW& p, WRegs& r, mq_u32 tid, mq_u32 s)
{
    const mq_u32 row = tid >> 1, j = tid & 1;
    const uint2* a = (const uint2*)(mq_wrow(p, row) + (mq_u64)s * 80 + j * 40);
#pragma unroll
    for (int i = 0; i < 5; i++)
    {
        r.w[i] = __ldg(a + i);
    }
}

static __device__ __forceinline__ void wstore(const WRegs& r, mq_u32 tid, mq_u32 s, mq_u32 ws, mq_u32 wd)
{
    (void)s;
    const mq_u32 row = tid >> 1, j = tid & 1;
    const mq_u32 qa[4] = { r.w[0].y, r.w[1].x, r.w[1].y, r.w[2].x };
    const mq_u32 qb[4] = { r.w[3].x, r.w[3].y, r.w[4].x, r.w[4].y };
    mq_q4z_store(ws + row * MQN_RS + (2 * j) * 32, qa, r.w[0].x);
    mq_q4z_store(ws + row * MQN_RS + (2 * j + 1) * 32, qb, r.w[2].y);
    mq_q4z_scale(wd + ((2 * j) * MQN_BN + row) * 16, r.w[0].x);
    mq_q4z_scale(wd + ((2 * j + 1) * MQN_BN + row) * 16, r.w[2].y);
}
#elif MQN_FMT == 161
// Q4Z_G32C: step s is half s & 1 of block s / 2 of a row (148-byte blocks, 4-byte aligned): groups 4 h + 0..3, whose codes are the
// 64 bytes at 84 h, scales the f16 pairs at 64 + 8 h, zeros the bytes 80 + 2 h, + 1. Thread tid takes groups 2 j, 2 j + 1 (j = tid & 1)
// of row tid / 2: 32 code bytes at 84 h + 32 j (8 words), the scale word at 64 + 8 h + 4 j and the zero byte at 80 + 2 h + j.
struct WRegs
{
    mq_u32 q[8], d2, z;
};

static __device__ __forceinline__ void wload(const MqnW& p, WRegs& r, mq_u32 tid, mq_u32 s)
{
    const mq_u32 row = tid >> 1, j = tid & 1, h = s & 1;
    const unsigned char* blk = mq_wrow(p, row) + (mq_u64)(s >> 1) * 148;
    const mq_u32* a = (const mq_u32*)(blk + 84 * h + 32 * j);
#pragma unroll
    for (int i = 0; i < 8; i++)
    {
        r.q[i] = __ldg(a + i);
    }
    r.d2 = __ldg((const mq_u32*)(blk + 64 + 8 * h + 4 * j));
    r.z = blk[80 + 2 * h + j];
}

static __device__ __forceinline__ void wstore(const WRegs& r, mq_u32 tid, mq_u32 s, mq_u32 ws, mq_u32 wd)
{
    (void)s;
    const mq_u32 row = tid >> 1, j = tid & 1;
#pragma unroll
    for (mq_u32 e = 0; e < 2; e++)
    {
        const mq_u32 z = (r.z >> (4 * e)) & 0xFu;
        mq_q4z_store_zz(ws + row * MQN_RS + (2 * j + e) * 32, r.q + 4 * e, z * 0x01010101u);
        mq_q4z_scale_dz(wd + ((2 * j + e) * MQN_BN + row) * 16, mq_h2f(r.d2 >> (16 * e)), (float)z);
    }
}
#else
// Q4Z_G128: blocks of 128 = { f16 d; f16 z; u8 qs[64] } (68 bytes, 4-byte aligned): four 32-value runs of 16 code bytes, each laid out
// like a Q4Z_G32 block's codes. Step s is block s of a row; thread tid takes runs 2 j, 2 j + 1 (j = tid & 1) of row tid / 2 (code
// bytes 4 + 32 j .. 35 + 32 j, words 1 + 8 j .. 8 + 8 j) and the head word, and writes the scale words of both its runs.
struct WRegs
{
    mq_u32 head, q[8];
};

static __device__ __forceinline__ void wload(const MqnW& p, WRegs& r, mq_u32 tid, mq_u32 s)
{
    const mq_u32 row = tid >> 1, j = tid & 1;
    const mq_u32* a = (const mq_u32*)(mq_wrow(p, row) + (mq_u64)s * 68);
    r.head = __ldg(a);
#pragma unroll
    for (int i = 0; i < 8; i++)
    {
        r.q[i] = __ldg(a + 1 + 8 * j + i);
    }
}

static __device__ __forceinline__ void wstore(const WRegs& r, mq_u32 tid, mq_u32 s, mq_u32 ws, mq_u32 wd)
{
    (void)s;
    const mq_u32 row = tid >> 1, j = tid & 1;
    mq_q4z_store(ws + row * MQN_RS + (2 * j) * 32, r.q, r.head);
    mq_q4z_store(ws + row * MQN_RS + (2 * j + 1) * 32, r.q + 4, r.head);
    mq_q4z_scale(wd + ((2 * j) * MQN_BN + row) * 16, r.head);
    mq_q4z_scale(wd + ((2 * j + 1) * MQN_BN + row) * 16, r.head);
}
#endif
#else
// Q8_0R: [K/32 f16 scales][K int8] per row; the codes and the scales go to shared memory by cp.async (codes into the stage, the
// step's 8 scale bytes per row two steps ahead into a slot, decoded into the stage's scale words one step ahead, see the main loop).
// The codes are 16-byte aligned for K % 256 == 0, else 8 (K % 128 == 0) or 4 (K % 64 == 0; MQN_Q8A): copies of that size. The tail
// step (MQN_TAIL) copies the row's last 64 codes only.
// (rows of 17 K / 16 bytes and the K / 16 scale bytes before the codes: both multiples of 16 / 8 / 4 at K % 256 / 128 / 64 == 0)
#define MQN_Q8A ((K % 256) == 0 ? 16 : (K % 128) == 0 ? 8 : 4)
static __device__ __forceinline__ void mq_cp4(mq_u32 dst, const void* src)
{
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src));
}

static __device__ __forceinline__ void wcopy(const MqnW& p, mq_u32 tid, mq_u32 s, mq_u32 ws)
{
#pragma unroll
    for (int i = 0; i < 4; i++)
    {
        const mq_u32 u = tid + i * MQN_THREADS, row = u >> 3, c = u & 7;
        if (MQN_TAIL(s) && c >= 4)
        {
            continue;
        }
        const mq_u32 dst = ws + row * MQN_RS + c * 16;
        const unsigned char* src = mq_wrow(p, row) + K / 16 + s * MQN_BK + c * 16;
#if MQN_Q8A == 16
        mq_cp16(dst, src);
#elif MQN_Q8A == 8
        mq_cp8(dst, src);
        mq_cp8(dst + 8, src + 8);
#else
#pragma unroll
        for (int q = 0; q < 4; q++)
        {
            mq_cp4(dst + 4 * q, src + 4 * q);
        }
#endif
    }
}
#endif

extern "C" __global__ void __launch_bounds__(MQN_THREADS, 1) gemm_mmq_native(MqnParams p)
{
    extern __shared__ __align__(128) unsigned char smem[];
#ifdef MQN_PROBE_BEGIN
    MQN_PROBE_BEGIN
#endif
    const mq_u32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const mq_u32 wt = warp / MQN_WW, ww = warp % MQN_WW;
    const mq_u32 g = lane >> 2, t4 = lane & 3;
#if MQN_MOE
    // The routing tile: its expert, first sorted position and rows (rowsT, at most MQN_BM), as token rows from t0 = 0.
    // Grid y runs over the routing tiles, x over the column tiles: the blocks of one routing tile run side by side and share its
    // activation rows in L2 (x per item at 8,192 tokens: 63 MB; with the tiles along x the down projection read them once per column
    // tile, 6x slower at 4x the tokens).
    if (blockIdx.y >= p.scratch[0])
    {
        return;
    }
    const mq_u32 expert = p.scratch[1 + 3 * blockIdx.y], rowOff = p.scratch[2 + 3 * blockIdx.y], rowsT = p.scratch[3 + 3 * blockIdx.y];
    const mq_u32 t0 = 0;
#else
    const mq_u32 t0 = blockIdx.x * MQN_BM, rowsT = p.T;
#endif
    // Fragments of this warp with live token rows (MQN_FROW(i) < rowsT - t0): all but in the last token tile.
    const mq_u32 tlive = rowsT - t0;
    const int nlive = tlive >= MQN_BM ? MQN_FM : tlive <= wt * 16 ? 0 : (int)((tlive - wt * 16 + MQN_WT * 16 - 1) / (MQN_WT * 16));
    (void)nlive;
    const mq_u32 base = (mq_u32)__cvta_generic_to_shared(smem);
    // The block's column tile (bc: of the concatenated rows, as in part's columns and the arrival counters), K split (bz of split),
    // its member's weights, output and output width.
#if MQN_SK
    // The block's K steps [skLo, skHi) of all tiles' steps (MQN_SK): its pieces, the tile it shares with the next block (its head) first,
    // then its whole tiles, then the tile it shares with the block before (its tail).
    constexpr mq_u32 skUnits = (mq_u32)((MQN_PN + MQN_BN - 1) / MQN_BN) * MQN_STEPS;
    const mq_u32 skLo = (mq_u32)((mq_u64)blockIdx.y * skUnits / gridDim.y), skHi = (mq_u32)((mq_u64)(blockIdx.y + 1) * skUnits / gridDim.y);
    const mq_u32 skFirst = skLo / MQN_STEPS, skLast = (skHi - 1) / MQN_STEPS, skN = skLast - skFirst + 1;
    const bool skHeadFirst = skHi % MQN_STEPS != 0 && skN > 1;
    for (mq_u32 skP = 0; skP < skN; skP++)
    {
    const mq_u32 skTile = skHeadFirst ? (skP == 0 ? skLast : skP == skN - 1 ? skFirst : skFirst + skP) : (skP == skN - 1 ? skFirst : skFirst + 1 + skP);
    if (skP > 0)
    {
        // The previous piece's copies and shared-memory reads are done before this one's ring starts.
        mq_wait_all();
        __syncthreads();
    }
#else
    {
#endif
#if MQN_MULTI
    mq_u32 bc, bz, split, ny;
    MqnW mw;
    float* yp;
    {
#if MQN_SK
        // Stream-K (MQN_SK 2, every member unsplit): the piece's tile of the concatenated members' column tiles.
        const mq_u32 u = skTile;
#else
        const mq_u32 u = blockIdx.y;
#endif
        if (u < MQN_U0)
        {
            bc = u % MQN_C0;
            bz = u / MQN_C0;
            split = MQN_S0;
            mw.w = p.w;
            yp = p.y;
            ny = MULTI_O1;
            mw.row0 = bc * MQN_BN;
        }
#if MQN_MULTI > 2
        else if (u < MQN_U0 + MQN_U1)
#else
        else
#endif
        {
            const mq_u32 v = u - MQN_U0;
            bz = v / MQN_C1;
            split = MQN_S1;
            mw.w = p.w_1;
            yp = p.y_1;
            ny = MQN_N1;
            mw.row0 = (v % MQN_C1) * MQN_BN;
            bc = MQN_C0 + v % MQN_C1;
        }
#if MQN_MULTI > 2
        else
        {
            const mq_u32 v = u - MQN_U0 - MQN_U1;
            bz = v / MQN_C2;
            split = MQN_S2;
            mw.w = p.w_2;
            yp = p.y_2;
            ny = MQN_N2;
            mw.row0 = (v % MQN_C2) * MQN_BN;
            bc = MQN_C0 + MQN_C1 + v % MQN_C2;
        }
#endif
        mw.last = ny - 1;
    }
    // Output column of the member's own rows for the concatenated column col (part's columns).
    const mq_u32 ycol = bc * MQN_BN - mw.row0;
#else
#if MQN_MOE
    const mq_u32 bc = blockIdx.x, bz = 0, split = 1, ny = N, ycol = 0;
#elif MQN_YSPLIT
    // The member of the block's column tile, its first column (of the product), width and output.
    const mq_u32 bc = blockIdx.y, bz = blockIdx.z, split = MQN_SPLIT;
#if MQN_YSPLIT > 2
    const mq_u32 member = bc * MQN_BN >= YSPLIT_O2 ? 2u : bc * MQN_BN >= YSPLIT_O1 ? 1u : 0u;
    const mq_u32 ycol = member == 2 ? YSPLIT_O2 : member == 1 ? YSPLIT_O1 : 0u;
    const mq_u32 ny = (member == 2 ? N : member == 1 ? YSPLIT_O2 : YSPLIT_O1) - ycol;
    float* const yp = member == 2 ? p.y_2 : member == 1 ? p.y_1 : p.y;
#else
    const mq_u32 member = bc * MQN_BN >= YSPLIT_O1 ? 1u : 0u;
    const mq_u32 ycol = member == 1 ? YSPLIT_O1 : 0u;
    const mq_u32 ny = (member == 1 ? N : YSPLIT_O1) - ycol;
    float* const yp = member == 1 ? p.y_1 : p.y;
#endif
#elif MQN_SK
    const mq_u32 bc = skTile, bz = 0, split = 1, ny = N, ycol = 0;
#else
    const mq_u32 bc = blockIdx.y, bz = blockIdx.z, split = MQN_SPLIT, ny = N, ycol = 0;
#endif
    (void)bz;
    (void)split;
#if !MQN_YSPLIT
    float* const yp = p.y;
#endif
    MqnW mw;
#if MQN_MOE
    mw.w = p.w + (mq_u64)expert * EXPERT_BYTES;
#else
    mw.w = p.w;
#endif
#if MQN_DUAL && MQN_MOE
    mw.w_1 = p.w_1 + (mq_u64)expert * EXPERT_BYTES;
    mw.row0 = bc * (MQN_BN / 2);
#elif MQN_DUAL
    mw.w_1 = p.w_1;
    mw.row0 = bc * (MQN_BN / 2);
#else
    mw.row0 = bc * MQN_BN;
#endif
    mw.last = N - 1;
#endif
    (void)ny;
    (void)ycol;
#if MQN_SK
    const mq_u32 s0 = max(skLo, bc * MQN_STEPS) - bc * MQN_STEPS, s1 = min(skHi, (bc + 1) * MQN_STEPS) - bc * MQN_STEPS;
#elif MQN_SPLIT > 1
    const mq_u32 s0 = bz * MQN_STEPS / split, s1 = (bz + 1) * MQN_STEPS / split;
#else
    const mq_u32 s0 = 0, s1 = MQN_STEPS;
#endif

#if !MQN_RAW
    // The activation rows (MQN_BM x 128 codes) and block scales (MQN_BM x 4 float2) of step s into stage st.
    auto xcopy = [&](mq_u32 st, mq_u32 s) {
        const mq_u32 xs = base + st * MQN_STAGE, xd = xs + MQN_XS;
        constexpr mq_u32 items = MQN_BM * 10;
#pragma unroll
        for (mq_u32 i = 0; i < (items + MQN_THREADS - 1) / MQN_THREADS; i++)
        {
            const mq_u32 u = tid + i * MQN_THREADS;
            // MQN_SKIP: rows past the last token are not copied (their stale shared rows only reach outputs that are not stored).
            if ((items % MQN_THREADS == 0 || u < items) && !(MQN_SKIP && t0 + (u < MQN_BM * 8 ? u >> 3 : (u - MQN_BM * 8) >> 1) >= rowsT))
            {
                if (u < MQN_BM * 8)
                {
                    const mq_u32 r = u >> 3, c = u & 7;
                    if (!MQN_TAIL(s) || c < 4)
                    {
                        mq_cp16(xs + r * MQN_RS + c * 16, MQN_XROW(r) + s * MQN_BK + c * 16);
                    }
                }
                else
                {
                    const mq_u32 v = u - MQN_BM * 8, r = v >> 1, c = v & 1;
                    // The tail step's two blocks end the row's scales (the next 16 bytes are the next row's codes, or past the buffer).
                    if (!MQN_TAIL(s) || c == 0)
                    {
                        mq_cp16(xd + r * 32 + c * 16, MQN_XROW(r) + K + s * 32 + c * 16);
                    }
                }
            }
        }
    };
#endif

    float acc[MQN_FM][MQN_FN][4];
#pragma unroll
    for (int i = 0; i < MQN_FM; i++)
    {
#pragma unroll
        for (int j = 0; j < MQN_FN; j++)
        {
#pragma unroll
            for (int e = 0; e < 4; e++)
            {
                acc[i][j][e] = 0.0f;
            }
        }
    }
#if MQN_SK
    // Slot b of part: block b's head partial. Plain loads would read it through L1, which is not coherent with the other SM's stores:
    // L2 (.cg) loads and stores.
    constexpr mq_u32 skSlot = MQN_THREADS * MQN_FM * MQN_FN * 4;
    if (MQN_SK == 1 && s0 > 0)
    {
        // A tail: the accumulators continue from the head's partial (block b - 1's slot), after this warp's flag (reset for the next launch).
        mq_u32* flag = p.arrivals + (blockIdx.y - 1) * (MQN_THREADS / 32) + warp;
        mq_u32 ready;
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
        const float4* src = (const float4*)(p.part + (mq_u64)(blockIdx.y - 1) * skSlot) + tid;
#pragma unroll
        for (int i = 0; i < MQN_FM; i++)
        {
#pragma unroll
            for (int j = 0; j < MQN_FN; j++)
            {
                const float4 v = __ldcg(src + (i * MQN_FN + j) * MQN_THREADS);
                acc[i][j][0] = v.x;
                acc[i][j][1] = v.y;
                acc[i][j][2] = v.z;
                acc[i][j][3] = v.w;
            }
        }
        // The partial is dead now: its L2 lines go without a write-back (lanes 0-3 of each warp, one 128-byte line each of the warp's
        // 512 bytes per float4 index, after the warp barrier that orders the warp's loads before them).
        __syncwarp();
        if (lane < 4)
        {
#pragma unroll
            for (int q = 0; q < MQN_FM * MQN_FN; q++)
            {
                asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(src - lane + q * MQN_THREADS + lane * 8) : "memory");
            }
        }
    }
#endif

#if MQN_RAW && MQN_FMT == 6
    // Q6_K raw ring (MQN_RAW, FMT 6). Q6_K blocks (210 bytes: ql[128], qh[64], scales[16], d) are only 2-byte aligned, so the copies
    // take the 16-byte chunks around what a step needs, and readers add the block's offset m in its first chunk (even, 0..14: the row's
    // address plus 210 sb, whose low 4 bits are the row's plus 2 sb). Two stages, both issued one step ahead: [activation rows (as in the
    // Q4_K / Q5_K ring) | their block scales | per weight row the 5 chunks around the step's 64 ql bytes]. Two superblock slots
    // (sb & 1): per weight row the 6 chunks around qh[64], scales[16] and d, issued two steps ahead with the superblock's first step (or
    // the split's first step), so that step i + 1's (d_lo, d_hi) table ([2][4 blocks][128 rows] float2) is decoded during step i. At
    // the top of a step its B words are read once (4-byte words at m + o read as two aligned words and a funnel shift: the shift is 0
    // or 16), and each 32-value block takes two m16n8k16 MMAs on the bytes ql nibble | qh bit pair << 4, minus 32, with the same
    // products and accumulation order as the staged form (MQN_RAW 0), so the output is bit-identical to it. The copies may read up to
    // 14 bytes past a row's last block, inside the 16-byte chunk holding its last byte.
    constexpr mq_u32 xitems = MQN_BM * 10, ritems = xitems + MQN_BN * 5, rper = (ritems + MQN_THREADS - 1) / MQN_THREADS;
    constexpr mq_u32 hper = MQN_BN * 6 / MQN_THREADS;
    static_assert(MQN_BN * 6 % MQN_THREADS == 0, "Q6_K raw ring: whole superblock-slot items per thread");
    static_assert(MQN_THREADS == 2 * MQN_BN, "r6scales: two blocks per thread");
    const unsigned char* rsrc[rper];
    mq_u32 rdst[rper];
    mq_u32 xdead = 0;   // MQN_SKIP: activation items of rows past the last token (not copied)
#pragma unroll
    for (mq_u32 i = 0; i < rper; i++)
    {
        const mq_u32 u = tid + i * MQN_THREADS;
        if (u < MQN_BM * 8)
        {
            const mq_u32 r = u >> 3, c = u & 7;
            rdst[i] = r * 128 + ((c ^ (r & 7)) << 4);
            rsrc[i] = MQN_XROW(r) + c * 16;
            xdead |= (MQN_SKIP && t0 + r >= rowsT ? 1u : 0u) << i;
        }
        else if (u < xitems)
        {
            const mq_u32 v = u - MQN_BM * 8, r = v >> 1, c = v & 1;
            rdst[i] = MQN_RXS + r * 32 + c * 16;
            rsrc[i] = MQN_XROW(r) + K + c * 16;
            xdead |= (MQN_SKIP && t0 + r >= rowsT ? 1u : 0u) << i;
        }
        else
        {
            // Chunk c of the row's ql chunks: ((row + 210 sb) & ~15) + 64 half + 16 c = ((row + 16 c + 210 sb) & ~15) + 64 half.
            const mq_u32 v = min(u - xitems, (mq_u32)MQN_BN * 5 - 1), r = v / 5, c = v - r * 5;
            rdst[i] = MQN_R6L + r * 80 + c * 16;
            rsrc[i] = mq_wrow(mw, r) + c * 16;
        }
    }
    const unsigned char* hsrc[hper];
    mq_u32 hdst[hper];
#pragma unroll
    for (mq_u32 i = 0; i < hper; i++)
    {
        const mq_u32 v = tid + i * MQN_THREADS, r = v / 6, c = v - r * 6;
        hdst[i] = MQN_R6H0 + r * 112 + c * 16;
        hsrc[i] = mq_wrow(mw, r) + 128 + c * 16;
    }
    // Activations and ql chunks of step s into stage st.
    auto rcopy = [&](mq_u32 st, mq_u32 s) {
        const mq_u32 so = st * MQN_R6ST;
        const mq_u64 sbo = (mq_u64)(s >> 1) * 210u;
#pragma unroll
        for (mq_u32 i = 0; i < rper; i++)
        {
            const mq_u32 u = tid + i * MQN_THREADS;
            if (!(ritems % MQN_THREADS == 0 || i + 1 < rper || u < ritems))
            {
                continue;
            }
            const bool isx = (i + 1) * MQN_THREADS <= xitems || (i * MQN_THREADS < xitems && u < xitems);
            const bool isc = (i + 1) * MQN_THREADS <= MQN_BM * 8 || (i * MQN_THREADS < MQN_BM * 8 && u < MQN_BM * 8);
            if (isx && ((xdead >> i) & 1u))
            {
                continue;
            }
            const unsigned char* src = isx ? rsrc[i] + (isc ? 128u : 32u) * s
                                           : (const unsigned char*)(((mq_u64)rsrc[i] + sbo) & ~15ull) + (s & 1) * 64;
            mq_cp16(base + so + rdst[i], src);
        }
    };
    // qh, scales and d chunks of superblock sb into slot sb & 1.
    auto hcopy = [&](mq_u32 sb) {
        const mq_u64 sbo = (mq_u64)sb * 210u;
#pragma unroll
        for (mq_u32 i = 0; i < hper; i++)
        {
            mq_cp16(base + (sb & 1) * MQN_R6HS + hdst[i], (const unsigned char*)(((mq_u64)hsrc[i] + sbo) & ~15ull));
        }
    };
    // Low 4 address bits of the rows this thread reads: r6scales' row tid & 127, and the B rows ww * MQN_TN + j * 8 + g (4 bits each).
    const mq_u32 mrow = (mq_u32)(mq_u64)mq_wrow(mw, tid & (MQN_BN - 1)) & 15u;
    mq_u32 mb = 0;
#pragma unroll
    for (int j = 0; j < MQN_FN; j++)
    {
        mb |= ((mq_u32)(mq_u64)mq_wrow(mw, ww * MQN_TN + j * 8 + g) & 15u) << (4 * j);
    }
    // (d_lo, d_hi) of step s's blocks 2 (tid >> 7) and 2 (tid >> 7) + 1 of row tid & 127, from its superblock slot into table tb.
    const mq_u32 tbl = MQN_R6T0;
    auto r6scales = [&](mq_u32 s, mq_u32 tb) {
        const mq_u32 row = tid & (MQN_BN - 1), bp = tid / MQN_BN, sb = s >> 1, m = (mrow + 2 * sb) & 15u;
        const unsigned char* h = smem + MQN_R6H0 + (sb & 1) * MQN_R6HS + row * 112 + m;
        const float d = mq_h2f(*(const unsigned short*)(h + 80));
        const unsigned short* sc = (const unsigned short*)(h + 64 + (s & 1) * 8 + bp * 4);
        float2* t = (float2*)(smem + tb);
#pragma unroll
        for (mq_u32 e = 0; e < 2; e++)
        {
            const mq_u32 word = sc[e];
            const int lo = (int)(signed char)(word & 0xFF), hi = (int)(signed char)(word >> 8);
            t[(bp * 2 + e) * MQN_BN + row] = make_float2(d * (float)lo, d * (float)hi);
        }
    };

    rcopy(0, s0);
    hcopy(s0 >> 1);
    if (s0 + 1 < s1 && ((s0 + 1) & 1) == 0)
    {
        hcopy((s0 + 1) >> 1);
    }
    mq_commit();
    mq_wait_all();
    __syncthreads();
    r6scales(s0, tbl);

    auto sloop = [&](auto nf) {
        constexpr int NF = decltype(nf)::v;
    for (mq_u32 s = s0; s < s1; s++)
    {
        const mq_u32 ix = (s - s0) & 1;
        mq_wait_all();
        __syncthreads();
        if (s + 1 < s1)
        {
#if !MQN_DEBUG_NOX
            rcopy(ix ^ 1, s + 1);
            if (s + 2 < s1 && ((s + 2) & 1) == 0)
            {
                hcopy((s + 2) >> 1);
            }
            mq_commit();
#endif
            r6scales(s + 1, tbl + (ix ^ 1) * MQN_RTBL);
        }

        const mq_u32 xs = base + ix * MQN_R6ST, sb = s >> 1;
        const float* xdp = (const float*)(smem + ix * MQN_R6ST + MQN_RXS);
        const float4* tp = (const float4*)(smem + tbl + ix * MQN_RTBL);
        // The step's B words: ql words at m + 32 par + 16 hb + 4 t4 of the row's ql chunks (values 16 hb + 4 t4 .. + 3 of the blocks
        // 2 nib + par: low nibbles nib 0, high 1), qh words at m + 32 half + 16 hb + 4 t4 of its superblock slot (bit pair kb).
        mq_u32 wl[MQN_FN][2][2], wh[MQN_FN][2];
#pragma unroll
        for (int j = 0; j < MQN_FN; j++)
        {
            const mq_u32 r = ww * MQN_TN + j * 8 + g, m = ((mb >> (4 * j)) + 2 * sb) & 15u, sh = (m & 2u) * 8u;
            const mq_u32 la = xs + MQN_R6L + r * 80 + (m & ~3u) + t4 * 4;
            const mq_u32 ha = base + MQN_R6H0 + (sb & 1) * MQN_R6HS + r * 112 + (m & ~3u) + (s & 1) * 32 + t4 * 4;
#pragma unroll
            for (int q = 0; q < 6; q++)
            {
                const mq_u32 a = q < 4 ? la + (q >> 1) * 32 + (q & 1) * 16 : ha + (q & 1) * 16;
                mq_u32 w0, w1;
                asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(w0) : "r"(a));
                asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(w1) : "r"(a + 4));
                const mq_u32 w = __funnelshift_r(w0, w1, sh);
                if (q < 4)
                {
                    wl[j][q >> 1][q & 1] = w;
                }
                else
                {
                    wh[j][q & 1] = w;
                }
            }
        }
#ifndef MQN_R6KB_UNROLL
#define MQN_R6KB_UNROLL 4
#endif
MQN_UNROLL(MQN_R6KB_UNROLL)
            for (mq_u32 kb = 0; kb < 4; kb++)
            {
                mq_u32 a[MQN_FM][4];
#pragma unroll
                for (int i = 0; i < NF; i++)
                {
                    const mq_u32 r = MQN_FROW(i) + (lane & 15), c = kb * 2 + (lane >> 4);
                    mq_ldsm4(xs + r * 128 + ((c ^ (lane & 7)) << 4), a[i][0], a[i][1], a[i][2], a[i][3]);
                }
                float2 xsc[MQN_FM][2];
#pragma unroll
                for (int i = 0; i < NF; i++)
                {
#pragma unroll
                    for (int h = 0; h < 2; h++)
                    {
                        xsc[i][h] = *(const float2*)(xdp + (MQN_FROW(i) + g + h * 8) * 8 + kb * 2);
                    }
                }
#pragma unroll
                for (int j = 0; j < MQN_FN; j++)
                {
                    mq_u32 b[2];
#pragma unroll
                    for (int hb = 0; hb < 2; hb++)
                    {
                        const mq_u32 q = (wl[j][kb & 1][hb] >> ((kb >> 1) * 4)) & 0x0F0F0F0Fu, h = (wh[j][hb] >> (2 * kb)) & 0x03030303u;
                        b[hb] = __vsub4(q | (h << 4), 0x20202020u);
                    }
                    // (d_lo, d_hi) of rows n and n + 1; -M * d is exact, as in the staged form's scale words.
                    const float4 w = tp[(kb * MQN_BN + ww * MQN_TN + j * 8 + t4 * 2) / 2];
                    const float ml0 = -MQN_MAGICF * w.x, mh0 = -MQN_MAGICF * w.y, ml1 = -MQN_MAGICF * w.z, mh1 = -MQN_MAGICF * w.w;
#pragma unroll
                    for (int i = 0; i < NF; i++)
                    {
                        int cl[4], ch[4];
                        mq_mma16(cl, a[i][0], a[i][1], b[0]);
                        mq_mma16(ch, a[i][2], a[i][3], b[1]);
#pragma unroll
                        for (int e = 0; e < 4; e++)
                        {
                            const float2 xv = xsc[i][e >> 1];
                            const float gsum = fmaf(__int_as_float(cl[e]), (e & 1) ? w.z : w.x, (e & 1) ? ml1 : ml0)
                                               + fmaf(__int_as_float(ch[e]), (e & 1) ? w.w : w.y, (e & 1) ? mh1 : mh0);
                            acc[i][j][e] = fmaf(gsum, xv.x, acc[i][j][e]);
                        }
                    }
                }
            }
    }
    };
    MQN_DISPATCH(sloop)
#elif MQN_RAW
    // Raw ring (MQN_RAW, Q4_K / Q5_K). The activation ring (MQN_RXN stages) holds the activation rows (MQN_BM x 128 codes; 16-byte
    // chunk c of row r at chunk c ^ (r & 7), conflict-free ldmatrix without padding) and their block scales; the weight ring (3 stages)
    // the step's 64 raw code bytes of every weight row (chunk c of row r at chunk c ^ ((r >> 1) & 3): the B words of rows g, word t4 hit
    // 32 different banks) and the rows' 16-byte superblock heads. Q5_K's 32 high-bit bytes per row and superblock go to two superblock
    // slots (sb & 1; chunk c of row r at chunk c ^ ((r >> 2) & 1), conflict-free for the g / t4 pattern), copied with a superblock's
    // first step (or the split's first step). All by cp.async. At the top of step i every thread waits for the copies issued one step
    // before (activations of step i, weights of step i + 1), the barrier makes them visible, then the activations of step
    // i + MQN_RXN - 1 and the weights of step i + 2 are issued into the stages steps i - 1 used, and step i + 1's block scales are decoded
    // from its heads into a (d_w, m_w) table ([2][4 blocks][128 rows] float2), so step i reads its own table without a second barrier.
    // B fragments come from the codes: one 32-bit word of a 64-value group gives b of both its 32-value blocks (low / high nibbles; Q5_K
    // ORs in bit 4 half + kb of the high-bit word at the same byte offset). Same products and accumulation order as the staged form, so
    // the output is bit-identical to it (MQN_RAW 0).
    // Q4Z_G32 (#1330): a step's four 20-byte blocks of a row are 80 contiguous bytes (16-byte aligned), copied as they are into the
    // row's 80 bytes of the weight stage (Q4_K's 64 code bytes plus its head: the same stage size), no swizzle: the B word t4 of block
    // kb of rows g sits at word 20 r + 5 kb + 1 + t4, which hits 32 different banks for the 8 rows g. One word gives both B registers
    // (b0: its low nibbles, values 4 t4 ..; b1: its high nibbles, values 16 + 4 t4 ..); the (d_w, m_w) table holds (d, -z d).
    // Q4Z_G128 (#1345): a step is one 68-byte block {f16 d; f16 z; u8 qs[64]} per row, only 4-byte aligned (rows are multiples of 136
    // bytes), so the copies take the 5 16-byte chunks around it (as Q6_K's ql chunks) into the row's 80 bytes of the weight stage, and
    // readers add the block's offset m in its first chunk (0, 4, 8 or 12: the row's address plus 68 s, low 4 bits). The B word t4 of
    // block kb is the aligned word at m + 4 + 16 kb + 4 t4 (same nibble layout as Q4Z_G32); every table entry of a row is (d, -z d).
    // Conflict-free for the 8 rows g when they share m (K % 512 == 0 with 16-byte aligned matrices); K % 512 == 256 alternates m by 8
    // between matrix rows (the dual form: row pairs): 2-way conflicts on the B words (RTX 4090 [11008 → 4096]: within 2 % of Q4_K). The copies may read up to 12 bytes past a row's last block, inside the
    // 16-byte chunk holding its last byte.
    //
    // The copies of a step: item u < MQN_BM * 8 is a 16-byte chunk of an activation row, then MQN_BM * 2 activation scale chunks,
    // MQN_BN * 4 weight code chunks, (Q5_K) MQN_BN * 2 high-bit chunks and MQN_BN heads. Each thread's sources, destinations and per-step
    // strides are set up once: the source of step s is src + a * s - b * (s & 1) (with B = MQN_BB: codes B / 2 s - (B / 2 - 64) (s & 1)
    // = B (s >> 1) + 64 (s & 1), heads and high bits B / 2 s - B / 2 (s & 1)).
#if MQN_FMT == 5
    constexpr mq_u32 qitems = MQN_BN * 2;
#else
    constexpr mq_u32 qitems = 0;
#endif
    // Q4Z_G32C (#2344): step s is half h = s & 1 of the row's 148-byte block s / 2, one contiguous 84-byte range at 148 (s >> 1) + 64 h =
    // 74 s - 10 h (h 0: groups 0..3's codes, the 8 scales and the zeros; h 1: the scales and zeros, then groups 4..7's codes), 4-byte
    // aligned: the six 16-byte chunks around it go to the row's 112 bytes of the weight stage (as Q4Z_G128's five), read at its offset m.
    // Its group kb (0..3) then has its codes at m + 20 h + 16 kb, its scale at m + 64 - 56 h + 2 kb and its zero in nibble kb & 1 of byte
    // m + 80 - 62 h + kb / 2. The copies may read up to 12 bytes past a row's last block, inside the 16-byte chunk holding its last byte.
    // MQN_WBLK: the 10 chunks around block p = s / 2 (148 p = 74 s for its even step) go to the row's 176 bytes of the block slot, the
    // block at offset m (mq_q4zc_mb); step s's group kb then has its codes at m + 84 h + 16 kb, its scale at m + 64 + 8 h + 2 kb and its
    // zero in nibble kb & 1 of byte m + 80 + 2 h + kb / 2.
#if MQN_Q4Z
    // Q4Z_G32: five chunks per weight row (its 80 raw bytes), no separate heads; Q4Z_G128: the five chunks around its block; Q4Z_G32C six.
    constexpr mq_u32 wchunks = MQN_WBLK ? 10 : MQN_FMT == 161 ? 6 : 5;
    constexpr mq_u32 xitems = MQN_BM * 10, citems = xitems + MQN_BN * wchunks, hitems = citems;
    constexpr mq_u32 ritems = hitems, rper = (ritems + MQN_THREADS - 1) / MQN_THREADS;
#else
    constexpr mq_u32 xitems = MQN_BM * 10, citems = xitems + MQN_BN * 4, hitems = citems + qitems;
    constexpr mq_u32 ritems = hitems + MQN_BN, rper = (ritems + MQN_THREADS - 1) / MQN_THREADS;
#endif
    const unsigned char* rsrc[rper];
    mq_u32 rdst[rper], rab[rper];
    mq_u32 xdead = 0;   // MQN_SKIP: activation items of rows past the last token (not copied)
#pragma unroll
    for (mq_u32 i = 0; i < rper; i++)
    {
        const mq_u32 u = tid + i * MQN_THREADS;
        if (u < MQN_BM * 8)
        {
            const mq_u32 r = u >> 3, c = u & 7;
            rdst[i] = r * 128 + ((c ^ (r & 7)) << 4);
            rsrc[i] = MQN_XROW(r) + c * 16;
            xdead |= (MQN_SKIP && t0 + r >= rowsT ? 1u : 0u) << i;
            rab[i] = 128;
        }
        else if (u < xitems)
        {
            const mq_u32 v = u - MQN_BM * 8, r = v >> 1, c = v & 1;
            rdst[i] = MQN_RXS + r * 32 + c * 16;
            rsrc[i] = MQN_XROW(r) + K + c * 16;
            xdead |= (MQN_SKIP && t0 + r >= rowsT ? 1u : 0u) << i;
            rab[i] = 32;
        }
#if MQN_Q4Z
        else
        {
            // Q4Z_G128: chunk c around block s is ((row + 68 s) & ~15) + 16 c = (row + 16 c + 68 s) & ~15 (rcopy); Q4Z_G32C the same
            // around 74 s - 10 (s & 1).
            const mq_u32 v = u - xitems, r = min(v / wchunks, (mq_u32)MQN_BN - 1), c = v % wchunks;
            rdst[i] = MQN_RW0 + r * MQN_RWROW + c * 16;
            rsrc[i] = mq_wrow(mw, r) + c * 16;
            rab[i] = MQN_FMT == 61 ? 80 : MQN_FMT == 62 ? 68 : 74 | (10 << 16);
        }
#else
        else if (u < citems)
        {
            const mq_u32 v = u - xitems, r = v >> 2, c = v & 3;
            rdst[i] = MQN_RW0 + r * 64 + ((c ^ ((r >> 1) & 3)) << 4);
            rsrc[i] = mq_wrow(mw, r) + MQN_QS + c * 16;
            rab[i] = (MQN_BB / 2) | ((MQN_BB / 2 - 64) << 16);
        }
        else if (u < hitems)
        {
            const mq_u32 v = u - citems, r = v >> 1, c = v & 1;
            rdst[i] = MQN_RQ0 + r * 32 + ((c ^ ((r >> 2) & 1)) << 4);
            rsrc[i] = mq_wrow(mw, r) + 16 + c * 16;
            rab[i] = (MQN_BB / 2) | ((MQN_BB / 2) << 16);
        }
        else
        {
            const mq_u32 r = min(u - hitems, (mq_u32)MQN_BN - 1);
            rdst[i] = MQN_RW0 + MQN_RWS + r * 16;
            rsrc[i] = mq_wrow(mw, r);
            rab[i] = (MQN_BB / 2) | ((MQN_BB / 2) << 16);
        }
#endif
    }
    // Activations of step sx into activation stage xst (if xs), weights of step sw into weight stage wst (if ws).
    auto rcopy = [&](bool xs, mq_u32 xst, mq_u32 sx, bool ws, mq_u32 wst, mq_u32 sw) {
        const mq_u32 xo = xst * MQN_RXST, wo = wst * MQN_RWST, qo = ((sw >> 1) & 1) * MQN_RQS;
        const bool qcopy = (sw & 1) == 0 || sw == s0;
#pragma unroll
        for (mq_u32 i = 0; i < rper; i++)
        {
            const mq_u32 u = tid + i * MQN_THREADS;
            if (!(ritems % MQN_THREADS == 0 || i + 1 < rper || u < ritems))
            {
                continue;
            }
            // The item's kind is known per unrolled slot except in the slots that straddle two kinds.
            const bool isx = (i + 1) * MQN_THREADS <= xitems || (i * MQN_THREADS < xitems && u < xitems);
            const bool isq = qitems != 0 && !isx && u >= citems && u < hitems;
            if (isx ? (!xs || ((xdead >> i) & 1u)) : (!ws || (isq && !qcopy)))
            {
                continue;
            }
            const mq_u32 s = isx ? sx : sw;
            const unsigned char* src = rsrc[i] + (rab[i] & 0xFFFF) * s - (rab[i] >> 16) * (s & 1);
#if MQN_FMT == 62 || MQN_FMT == 161
            if (!isx)
            {
                src = (const unsigned char*)((mq_u64)src & ~15ull);
            }
#endif
            mq_cp16(base + rdst[i] + (isx ? xo : isq ? qo : wo), src);
        }
    };
#if MQN_FMT == 62 || MQN_FMT == 161
    // Low 4 address bits of the rows this thread reads: rscales' row tid & 127, and the B rows ww * MQN_TN + j * 8 + g (4 bits each).
    // Block s of a row starts at offset (low bits + 4 s) & 15 of its first chunk (68 s = 4 s mod 16); Q4Z_G32C's step s at (low bits
    // + 74 s - 10 (s & 1)) & 15 (mq_q4zc_m).
    const mq_u32 mrow = (mq_u32)(mq_u64)mq_wrow(mw, tid & (MQN_BN - 1)) & 15u;
    mq_u32 mb = 0;
#pragma unroll
    for (int j = 0; j < MQN_FN; j++)
    {
        mb |= ((mq_u32)(mq_u64)mq_wrow(mw, ww * MQN_TN + j * 8 + g) & 15u) << (4 * j);
    }
#endif
    // (d_w, m_w) of step s's blocks 2 (tid >> 7) and 2 (tid >> 7) + 1 of row tid & 127, from weight stage wst's heads into table tb.
    static_assert(MQN_THREADS == 2 * MQN_BN, "rscales: two blocks per thread");
    const mq_u32 tbl = base + MQN_RT0;
    auto rscales = [&](mq_u32 wst, mq_u32 s, mq_u32 tb) {
#if MQN_FMT == 161
        // Groups 2 (tid >> 7) + e of the step's half h: scale at m + 64 - 56 h + 2 b, zero in nibble b & 1 of byte m + 80 - 62 h + b / 2
        // (MQN_WBLK: m + 64 + 8 h + 2 b, m + 80 + 2 h + b / 2).
        const mq_u32 row = tid & (MQN_BN - 1), bp = tid / MQN_BN, h = s & 1;
        float2* t = (float2*)(smem + (tb - base));
#if MQN_WBLK
        const unsigned char* st = smem + MQN_RW0 + wst * MQN_RWST + row * MQN_RWROW + mq_q4zc_mb(mrow, s);
        const mq_u32 d2 = *(const mq_u32*)(st + 64 + 8 * h + 4 * bp), zb = st[80 + 2 * h + bp];
#else
        const unsigned char* st = smem + MQN_RW0 + wst * MQN_RWST + row * MQN_RWROW + mq_q4zc_m(mrow, s);
        const mq_u32 d2 = *(const mq_u32*)(st + 64 - 56 * h + 4 * bp), zb = st[80 - 62 * h + bp];
#endif
#pragma unroll
        for (mq_u32 e = 0; e < 2; e++)
        {
            const mq_u32 b = bp * 2 + e, z = (zb >> (4 * e)) & 0xFu;
            const float d = mq_h2f(d2 >> (16 * e));
#if MQN_ZINT
            t[b * MQN_BN + row] = make_float2(d, __uint_as_float(z * 0x01010101u));
#else
            t[b * MQN_BN + row] = make_float2(d, -(float)z * d);
#endif
        }
#elif MQN_FMT == 61 || MQN_FMT == 62
        (void)s;
        const mq_u32 row = tid & (MQN_BN - 1), bp = tid / MQN_BN;
        float2* t = (float2*)(smem + (tb - base));
#if MQN_FMT == 62
        const mq_u32 dz = *(const mq_u32*)(smem + MQN_RW0 + wst * MQN_RWST + row * 80 + ((mrow + 4 * s) & 15u));
#endif
#pragma unroll
        for (mq_u32 e = 0; e < 2; e++)
        {
            const mq_u32 b = bp * 2 + e;
#if MQN_FMT == 61
            const mq_u32 dz = *(const mq_u32*)(smem + MQN_RW0 + wst * MQN_RWST + row * 80 + b * 20);
#endif
#if MQN_ZINT
            // (d, z * 0x01010101): the B fragments' signed codes take z (mq_q4z_signed), the epilogue only d.
            t[b * MQN_BN + row] = make_float2(mq_h2f(dz), __uint_as_float(mq_q4z_zz(dz)));
#else
            const float d = mq_h2f(dz), z = mq_h2f(dz >> 16);
            t[b * MQN_BN + row] = make_float2(d, -z * d);
#endif
        }
#else
        const mq_u32 row = tid & (MQN_BN - 1), bp = tid / MQN_BN, half = s & 1;
        const uint4 h = *(const uint4*)(smem + MQN_RW0 + wst * MQN_RWST + MQN_RWS + row * 16);
        const float d = mq_h2f(h.x), dmin = mq_h2f(h.x >> 16);
        const mq_u32 u0 = h.y, u1 = h.z, u2 = h.w;
        const mq_u32 sc = half ? ((u2 & 0x0F0F0F0Fu) | (((u0 >> 6) & 0x03030303u) << 4)) : (u0 & 0x3F3F3F3Fu);
        const mq_u32 mn = half ? (((u2 >> 4) & 0x0F0F0F0Fu) | (((u1 >> 6) & 0x03030303u) << 4)) : (u1 & 0x3F3F3F3Fu);
        float2* t = (float2*)(smem + (tb - base));
#pragma unroll
        for (mq_u32 e = 0; e < 2; e++)
        {
            const mq_u32 b = bp * 2 + e;
            const float dw = d * (float)((sc >> (8 * b)) & 0xFF);
            t[b * MQN_BN + row] = make_float2(dw, -dmin * (float)((mn >> (8 * b)) & 0xFF));
        }
#endif
    };

#if MQN_WPAIR
    // The weight copies of the group committed at step j (MQN_WPAIR): w(t) for t = j + MQN_RWL when t is even (and the range's first
    // step, which may be odd), w(t + 1) with an even t; each into stage (step - s0) % MQN_RWN.
    auto wpair = [&](int j) {
        const int t = j + MQN_RWL;
#if MQN_WBLK
        // Block t / 2 into its slot, its even step's source (74 t & ~1 = 148 (t >> 1)).
        if ((t % 2 == 0 || t == (int)s0) && t < (int)s1)
        {
            rcopy(false, 0, 0, true, (mq_u32)((t >> 1) - (int)(s0 >> 1)) % MQN_RWSL, (mq_u32)(t & ~1));
        }
#else
        if (t % MQN_WPAIR == 0 || t == (int)s0)
        {
            bool group = true;
#pragma unroll
            for (int e = 0; e < MQN_WPAIR; e++)
            {
                const int u = t + e;
                group = group && (e == 0 || u % MQN_WPAIR != 0);
                if (group && u < (int)s1)
                {
                    rcopy(false, 0, 0, true, (mq_u32)(u - (int)s0) % MQN_RWN, (mq_u32)u);
                }
            }
        }
#endif
    };
#endif
    // The groups the loop would have committed at steps s0 - MQN_RWL .. s0 - 1: weights of s0 .. s0 + MQN_RWL - 1 (MQN_WPAIR: up to the
    // pair holding s0 + MQN_RWL - 1), activations of s0 .. s0 + MQN_RXN - 2 (the later groups' share). Then wait for the first (w(s0)) and
    // decode its scales.
#pragma unroll
    for (int j = MQN_RWL; j >= 1; j--)
    {
        const int xsj = MQN_RXN - 1 - j, wsj = MQN_RWL - j;
#if MQN_WPAIR
        rcopy(xsj >= 0 && s0 + xsj < s1, xsj < 0 ? 0 : xsj, s0 + (xsj < 0 ? 0 : xsj), false, 0, 0);
        wpair((int)s0 - j);
        (void)wsj;
#else
        rcopy(xsj >= 0 && s0 + xsj < s1, xsj < 0 ? 0 : xsj, s0 + (xsj < 0 ? 0 : xsj), s0 + wsj < s1, wsj, s0 + wsj);
#endif
        mq_commit();
    }
    asm volatile("cp.async.wait_group %0;\n" :: "n"(MQN_RWL - 1) : "memory");
    __syncthreads();
    rscales(0, s0, tbl);

    auto sloop = [&](auto nf) {
        constexpr int NF = decltype(nf)::v;
    for (mq_u32 s = s0; s < s1; s++)
    {
#if MQN_WBLK
        // The block slots of steps s and s + 1.
        const mq_u32 i3 = ((s >> 1) - (s0 >> 1)) % MQN_RWSL, i3n = (((s + 1) >> 1) - (s0 >> 1)) % MQN_RWSL;
#else
        const mq_u32 i3 = (s - s0) % MQN_RWN, i3n = (i3 + 1) % MQN_RWN;
#endif
        const mq_u32 ix = (s - s0) % MQN_RXN, tb = (s - s0) & 1;
        asm volatile("cp.async.wait_group %0;\n" :: "n"(MQN_RPEND) : "memory");
        __syncthreads();
#if !MQN_DEBUG_NOX
        // Every step commits a group (empty at the end), so the counts of MQN_RPEND hold.
#if MQN_WPAIR
        rcopy(s + MQN_RXN - 1 < s1, (ix + MQN_RXN - 1) % MQN_RXN, s + MQN_RXN - 1, false, 0, 0);
        wpair((int)s);
#else
        rcopy(s + MQN_RXN - 1 < s1, (ix + MQN_RXN - 1) % MQN_RXN, s + MQN_RXN - 1, s + MQN_RWN - 1 < s1, (i3 + MQN_RWN - 1) % MQN_RWN, s + MQN_RWN - 1);
#endif
        mq_commit();
#endif
        if (s + 1 < s1)
        {
            rscales(i3n, s + 1, tbl + (tb ^ 1) * MQN_RTBL);
        }

        const mq_u32 xs = base + ix * MQN_RXST, ws = base + MQN_RW0 + i3 * MQN_RWST;
        const float* xdp = (const float*)(smem + ix * MQN_RXST + MQN_RXS);
        const float4* tp = (const float4*)(smem + MQN_RT0 + tb * MQN_RTBL);
#if MQN_FMT == 5
        const mq_u32 qs = base + MQN_RQ0 + ((s >> 1) & 1) * MQN_RQS, qbit = (s & 1) * 4;
#endif
#if MQN_FMT == 62
        // Each B row's address in the stage up to the block's codes: row * 80 + m + 4 (+ 16 kb + 4 t4 per read).
        mq_u32 wro[MQN_FN];
#pragma unroll
        for (int j = 0; j < MQN_FN; j++)
        {
            wro[j] = ws + (ww * MQN_TN + j * 8 + g) * 80 + (((mb >> (4 * j)) + 4 * s) & 15u) + 4 + t4 * 4;
        }
#elif MQN_FMT == 161
        // Q4Z_G32C: row * 112 + m + 20 h, MQN_WBLK row * 176 + m + 84 h (+ 16 kb + 4 t4 per read).
        mq_u32 wro[MQN_FN];
#pragma unroll
        for (int j = 0; j < MQN_FN; j++)
        {
#if MQN_WBLK
            wro[j] = ws + (ww * MQN_TN + j * 8 + g) * MQN_RWROW + mq_q4zc_mb((mb >> (4 * j)) & 15u, s) + 84 * (s & 1) + t4 * 4;
#else
            wro[j] = ws + (ww * MQN_TN + j * 8 + g) * MQN_RWROW + mq_q4zc_m((mb >> (4 * j)) & 15u, s) + 20 * (s & 1) + t4 * 4;
#endif
        }
#endif
#ifndef MQN_RKB_UNROLL
#define MQN_RKB_UNROLL 2
#endif
MQN_UNROLL(MQN_RKB_UNROLL)
            for (mq_u32 kb = 0; kb < 4; kb++)
            {
                mq_u32 a[MQN_FM][4], wq[MQN_FN][2];
#pragma unroll
                for (int i = 0; i < NF; i++)
                {
                    const mq_u32 r = MQN_FROW(i) + (lane & 15), c = kb * 2 + (lane >> 4);
                    mq_ldsm4(xs + r * 128 + ((c ^ (lane & 7)) << 4), a[i][0], a[i][1], a[i][2], a[i][3]);
                }
#pragma unroll
                for (int j = 0; j < MQN_FN; j++)
                {
#if MQN_FMT == 61
                    const mq_u32 r = ww * MQN_TN + j * 8 + g;
                    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(wq[j][0]) : "r"(ws + r * 80 + kb * 20 + 4 + t4 * 4));
                    wq[j][1] = wq[j][0] >> 4;
#elif MQN_FMT == 62 || MQN_FMT == 161
                    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(wq[j][0]) : "r"(wro[j] + kb * 16));
                    wq[j][1] = wq[j][0] >> 4;
#endif
#if MQN_ZINT
                    {
                        // The signed codes q - z of B row ww * MQN_TN + j * 8 + g (its z * 0x01010101 in the table's second word).
                        const mq_u32 zz = __float_as_uint(((const float2*)tp)[kb * MQN_BN + ww * MQN_TN + j * 8 + g].y);
                        wq[j][0] = mq_q4z_signed(wq[j][0] & 0x0F0F0F0Fu, zz);
                        wq[j][1] = mq_q4z_signed(wq[j][1] & 0x0F0F0F0Fu, zz);
                    }
#endif
#if !MQN_Q4Z
                    const mq_u32 r = ww * MQN_TN + j * 8 + g, sw = (r >> 1) & 3;
#pragma unroll
                    for (int c = 0; c < 2; c++)
                    {
                        asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(wq[j][c]) : "r"(ws + r * 64 + ((((kb >> 1) * 2 + c) ^ sw) << 4) + t4 * 4));
                    }
#endif
#if MQN_FMT == 5
                    // The high bits of the same 4 bytes: bit 2 gi + (kb & 1) of byte l, gi = 2 half + kb / 2, i.e. bit 4 half + kb.
#pragma unroll
                    for (int c = 0; c < 2; c++)
                    {
                        mq_u32 hq;
                        asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(hq) : "r"(qs + r * 32 + ((c ^ ((r >> 2) & 1)) << 4) + t4 * 4));
                        wq[j][c] = (((wq[j][c] >> ((kb & 1) * 4)) & 0x0F0F0F0Fu) | (((hq >> (qbit + kb)) & 0x01010101u) << 4));
                    }
#endif
                }
                float2 xsc[MQN_FM][2];
#pragma unroll
                for (int i = 0; i < NF; i++)
                {
#pragma unroll
                    for (int h = 0; h < 2; h++)
                    {
                        xsc[i][h] = *(const float2*)(xdp + (MQN_FROW(i) + g + h * 8) * 8 + kb * 2);
                    }
                }
#if MQN_FMT == 5
                const mq_u32 sh = 0, bm = 0xFFFFFFFFu;
#elif MQN_ZINT
                const mq_u32 sh = 0, bm = 0xFFFFFFFFu;  // the signed codes, masked above
#elif MQN_Q4Z
                const mq_u32 sh = 0, bm = 0x0F0F0F0Fu;
#else
                const mq_u32 sh = (kb & 1) * 4, bm = 0x0F0F0F0Fu;
#endif
#pragma unroll
                for (int j = 0; j < MQN_FN; j++)
                {
                    const mq_u32 b0 = (wq[j][0] >> sh) & bm, b1 = (wq[j][1] >> sh) & bm;
                    // (d_w, m_w) of rows n and n + 1; -M * d_w is exact, as in the staged form's scale words.
                    const float4 w = tp[(kb * MQN_BN + ww * MQN_TN + j * 8 + t4 * 2) / 2];
                    const float m0 = -MQN_MAGICF * w.x, m1 = -MQN_MAGICF * w.z;
#pragma unroll
                    for (int i = 0; i < NF; i++)
                    {
                        int c[4];
                        mq_mma32(c, a[i], b0, b1);
#pragma unroll
                        for (int e = 0; e < 4; e++)
                        {
#if MQN_DEBUG_NOEPI
                            acc[i][j][e] += __int_as_float(c[e]);
                            continue;
#endif
                            const float2 xv = xsc[i][e >> 1];
                            const float gsum = fmaf(__int_as_float(c[e]), (e & 1) ? w.z : w.x, (e & 1) ? m1 : m0);
                            acc[i][j][e] = fmaf(gsum, xv.x, acc[i][j][e]);
#if MQN_MIN
                            acc[i][j][e] = fmaf((e & 1) ? w.w : w.y, xv.y, acc[i][j][e]);
#endif
                        }
                    }
                }
            }
    }
    };
    MQN_DISPATCH(sloop)
#else
#if MQN_FMT == 8
    // Q8_0R: the raw f16 scales of step s (8 bytes per row) into slot s & 1, issued two steps ahead; the scale words of step s from its
    // slot into stage st (two blocks per thread), written during step s - 1, so no scale goes through registers across a step.
    static_assert(MQN_THREADS == 2 * MQN_BN, "Q8_0R scales: two blocks per thread");
    const unsigned char* const drow = mq_wrow(mw, tid & (MQN_BN - 1));
    auto dcopy = [&](mq_u32 s) {
        if (tid < MQN_BN)
        {
#if MQN_Q8A >= 8
            mq_cp8(base + MQN_R8D0 + (s & 1) * (MQN_BN * 8) + tid * 8, drow + s * 8);
#else
            // 4-byte aligned rows (K % 128 == 64); the tail step's scales are its first word (the second, codes, is not read).
            mq_cp4(base + MQN_R8D0 + (s & 1) * (MQN_BN * 8) + tid * 8, drow + s * 8);
            mq_cp4(base + MQN_R8D0 + (s & 1) * (MQN_BN * 8) + tid * 8 + 4, drow + s * 8 + 4);
#endif
        }
    };
    auto dstore = [&](mq_u32 s, mq_u32 st) {
        const mq_u32 row = tid & (MQN_BN - 1), bp = tid / MQN_BN;
        const mq_u32 h = *(const mq_u32*)(smem + MQN_R8D0 + (s & 1) * (MQN_BN * 8) + row * 8 + bp * 4);
        const mq_u32 wd = base + st * MQN_STAGE + MQN_XS + MQN_XD + MQN_WS;
#pragma unroll
        for (mq_u32 e = 0; e < 2; e++)
        {
            const float d = mq_h2f(h >> (16 * e));
            mq_sts16f(wd + ((bp * 2 + e) * MQN_BN + row) * 16, d, -MQN_MAGICF * d, 0.0f, 0.0f);
        }
    };
    {
        xcopy(0, s0);
        wcopy(mw, tid, s0, base + MQN_XS + MQN_XD);
        dcopy(s0);
        if (s0 + 1 < s1)
        {
            dcopy(s0 + 1);
        }
        mq_commit();
        mq_wait_all();
        __syncthreads();
        dstore(s0, 0);
    }
#else
    WRegs wr;
    {
        const mq_u32 xs = base, ws = xs + MQN_XS + MQN_XD, wd = ws + MQN_WS;
        xcopy(0, s0);
        mq_commit();
        wload(mw, wr, tid, s0);
        wstore(wr, tid, s0, ws, wd);
    }
#endif

    auto sloop = [&](auto nf) {
        constexpr int NF = decltype(nf)::v;
    for (mq_u32 s = s0; s < s1; s++)
    {
        const mq_u32 st = (s - s0) & 1;
        mq_wait_all();
        __syncthreads();
        const bool more = s + 1 < s1;
        if (more)
        {
            const mq_u32 nx = base + (st ^ 1) * MQN_STAGE;
#if !MQN_DEBUG_NOX
            xcopy(st ^ 1, s + 1);
#endif
#if MQN_FMT == 8
            wcopy(mw, tid, s + 1, nx + MQN_XS + MQN_XD);
            if (s + 2 < s1)
            {
                dcopy(s + 2);
            }
            mq_commit();
#else
            mq_commit();
#if !MQN_DEBUG_NOW
            wload(mw, wr, tid, s + 1);
#endif
#endif
            (void)nx;
        }

        const mq_u32 xs = base + st * MQN_STAGE, xd = xs + MQN_XS, ws = xd + MQN_XD, wd = ws + MQN_WS;
        const float* xdp = (const float*)(smem + st * MQN_STAGE + MQN_XS);
        const float4* wdp = (const float4*)(smem + st * MQN_STAGE + MQN_XS + MQN_XD + MQN_WS);
#ifndef MQN_KB_UNROLL
#if MQN_FMT == 6
#define MQN_KB_UNROLL 4
#else
#define MQN_KB_UNROLL 1
#endif
#endif
        // The tail step (K % 128 == 64) has two blocks.
        const mq_u32 kbn = MQN_TAIL(s) ? 2 : 4;
        (void)kbn;
MQN_UNROLL(MQN_KB_UNROLL)
            for (mq_u32 kb = 0; kb < (MQN_KTAIL != 0 ? kbn : 4u); kb++)
            {
                mq_u32 a[MQN_FM][4];
#pragma unroll
                for (int i = 0; i < NF; i++)
                {
                    mq_ldsm4(xs + (MQN_FROW(i) + (lane & 15)) * MQN_RS + kb * 32 + (lane >> 4) * 16, a[i][0], a[i][1], a[i][2], a[i][3]);
                }
                mq_u32 b[MQN_FN][2];
#pragma unroll
                for (int j = 0; j < MQN_FN; j += 2)
                {
                    mq_ldsm4(ws + (ww * MQN_TN + j * 8 + (lane & 7) + 8 * (lane >> 4)) * MQN_RS + kb * 32 + ((lane >> 3) & 1) * 16,
                        b[j][0], b[j][1], b[j + 1][0], b[j + 1][1]);
                }
                float2 xsc[MQN_FM][2];
#pragma unroll
                for (int i = 0; i < NF; i++)
                {
#pragma unroll
                    for (int h = 0; h < 2; h++)
                    {
                        xsc[i][h] = *(const float2*)(xdp + (MQN_FROW(i) + g + h * 8) * 8 + kb * 2);
                    }
                }
#pragma unroll
                for (int j = 0; j < MQN_FN; j++)
                {
                    const mq_u32 n = ww * MQN_TN + j * 8 + t4 * 2;
                    const float4 w0 = wdp[kb * MQN_BN + n], w1 = wdp[kb * MQN_BN + n + 1];
#pragma unroll
                    for (int i = 0; i < NF; i++)
                    {
#if MQN_FMT == 6
                        int cl[4], ch[4];
                        mq_mma16(cl, a[i][0], a[i][1], b[j][0]);
                        mq_mma16(ch, a[i][2], a[i][3], b[j][1]);
#pragma unroll
                        for (int e = 0; e < 4; e++)
                        {
                            const float4 wv = (e & 1) ? w1 : w0;
                            const float2 xv = xsc[i][e >> 1];
                            const float gsum = fmaf(__int_as_float(cl[e]), wv.x, wv.y) + fmaf(__int_as_float(ch[e]), wv.z, wv.w);
                            acc[i][j][e] = fmaf(gsum, xv.x, acc[i][j][e]);
                        }
#else
                        int c[4];
#if MQN_DEBUG_NOMMA
                        c[0] = (int)(a[i][0] ^ b[j][0]); c[1] = (int)(a[i][1] ^ b[j][1]); c[2] = (int)(a[i][2] ^ b[j][0]); c[3] = (int)(a[i][3] ^ b[j][1]);
#else
                        mq_mma32(c, a[i], b[j][0], b[j][1]);
#endif
#if MQN_DEBUG_NOEPI
#pragma unroll
                        for (int e = 0; e < 4; e++)
                        {
                            acc[i][j][e] += __int_as_float(c[e]);
                        }
                        if (0)
#endif
#pragma unroll
                        for (int e = 0; e < 4; e++)
                        {
                            const float4 wv = (e & 1) ? w1 : w0;
                            const float2 xv = xsc[i][e >> 1];
                            const float gsum = fmaf(__int_as_float(c[e]), wv.x, wv.y);
                            acc[i][j][e] = fmaf(gsum, xv.x, acc[i][j][e]);
#if MQN_MIN
                            acc[i][j][e] = fmaf(wv.z, xv.y, acc[i][j][e]);
#endif
                        }
#endif
                    }
                }
            }

#if MQN_FMT == 8
        if (more)
        {
            // Step s + 1's scale words (its raw scales arrived with the wait at the top of this step; stage st ^ 1's were last read in
            // step s - 1). After the MMAs: at the top of the step the dual form ran 5-6 % more cycles (#378).
            dstore(s + 1, st ^ 1);
        }
#endif
#if MQN_FMT != 8
        if (more)
        {
            const mq_u32 nws = base + (st ^ 1) * MQN_STAGE + MQN_XS + MQN_XD;
#if !MQN_DEBUG_NOW
            wstore(wr, tid, s + 1, nws, nws + MQN_WS);
#endif
        }
#endif
        (void)wd;
    }
    };
    MQN_DISPATCH(sloop)

#endif

#if MQN_SK
    if (s1 < MQN_STEPS)
    {
        // A head: the raw accumulators into this block's slot, then this warp's flag (release: the stores before it are visible to the
        // tail's acquire).
        float4* dst = (float4*)(p.part + (mq_u64)blockIdx.y * skSlot) + tid;
#pragma unroll
        for (int i = 0; i < MQN_FM; i++)
        {
#pragma unroll
            for (int j = 0; j < MQN_FN; j++)
            {
                __stcg(dst + (i * MQN_FN + j) * MQN_THREADS, make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]));
            }
        }
        __threadfence();
        __syncwarp();
        if (lane == 0)
        {
            asm volatile("st.release.gpu.global.u32 [%0], %1;\n" :: "l"(p.arrivals + blockIdx.y * (MQN_THREADS / 32) + warp), "r"(1u) : "memory");
        }
        continue;
    }
#if MQN_SK == 2
    if (s0 > 0)
    {
        // The tile's owner (MQN_SK 2): the pieces of blocks q0 .. b - 1 (q0 holds the tile's first step: the last block whose range starts
        // at or before it), then its own, in K order. Each warp waits for the flags of its fragments only and resets them.
        constexpr mq_u32 skU = (mq_u32)((MQN_PN + MQN_BN - 1) / MQN_BN) * MQN_STEPS;
        const mq_u32 q0 = (mq_u32)((((mq_u64)bc * MQN_STEPS + 1) * gridDim.y - 1) / skU);
        for (mq_u32 q = q0; q < blockIdx.y; q++)
        {
            mq_u32* flag = p.arrivals + q * (MQN_THREADS / 32) + warp;
            mq_u32 ready;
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
        }
        // Per accumulator float4 the pieces' sum, then the own piece added (no second set of accumulators in registers).
        const float4* src = (const float4*)(p.part + (mq_u64)q0 * skSlot) + tid;
#pragma unroll
        for (int i = 0; i < MQN_FM; i++)
        {
#pragma unroll
            for (int j = 0; j < MQN_FN; j++)
            {
                float4 v = __ldcg(src + (i * MQN_FN + j) * MQN_THREADS);
                for (mq_u32 q = q0 + 1; q < blockIdx.y; q++)
                {
                    const float4 w = __ldcg(src + (mq_u64)(q - q0) * skSlot / 4 + (i * MQN_FN + j) * MQN_THREADS);
                    v.x += w.x;
                    v.y += w.y;
                    v.z += w.z;
                    v.w += w.w;
                }
                acc[i][j][0] = v.x + acc[i][j][0];
                acc[i][j][1] = v.y + acc[i][j][1];
                acc[i][j][2] = v.z + acc[i][j][2];
                acc[i][j][3] = v.w + acc[i][j][3];
            }
        }
        // The partials are dead now: their L2 lines go without a write-back (as the chained form's tail).
        __syncwarp();
        if (lane < 4)
        {
            for (mq_u32 q = q0; q < blockIdx.y; q++)
            {
#pragma unroll
                for (int r = 0; r < MQN_FM * MQN_FN; r++)
                {
                    asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(src + (mq_u64)(q - q0) * skSlot / 4 - lane + r * MQN_THREADS + lane * 8) : "memory");
                }
            }
        }
    }
#endif
#endif
#if MQN_SPLIT > 1
    if (split > 1)
    {
        // Partial sums of this K range into slice z; the last block of the tile sums the slices.
        const mq_u32 tile = bc * gridDim.x + blockIdx.x;
#pragma unroll
        for (int i = 0; i < MQN_FM; i++)
        {
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                // Rows past the batch store nothing: predicated stores at the last row, no per-lane branch around the accumulator reads
                // (mq_st2, #1636).
                const mq_u32 t = t0 + MQN_FROW(i) + g + h * 8;
                const bool live = t < p.T;
                float* pr = p.part + ((mq_u64)bz * p.T + (live ? t : p.T - 1)) * MQN_PN;
#pragma unroll
                for (int j = 0; j < MQN_FN; j++)
                {
                    const mq_u32 col = bc * MQN_BN + ww * MQN_TN + j * 8 + t4 * 2;
#if (MQN_PN % 2) == 0
                    mq_st2cg(pr + col, acc[i][j][h * 2], acc[i][j][h * 2 + 1], live && col + 1 < (mq_u32)MQN_PN);
                    mq_st1cg(pr + col, acc[i][j][h * 2], live && col + 1 == (mq_u32)MQN_PN);
#else
                    // Odd row stride: odd rows are not 8-byte aligned, store the pair as two floats.
                    mq_st1cg(pr + col, acc[i][j][h * 2], live && col < (mq_u32)MQN_PN);
                    mq_st1cg(pr + col + 1, acc[i][j][h * 2 + 1], live && col + 1 < (mq_u32)MQN_PN);
#endif
                }
            }
        }
        __threadfence();
        __syncthreads();
        __shared__ mq_u32 mqLast;
        if (tid == 0)
        {
            const mq_u32 arrived = atomicAdd(p.arrivals + tile, 1u);
            const bool last = arrived == split - 1;
            if (last)
            {
                p.arrivals[tile] = 0;
            }
            mqLast = last ? 1u : 0u;
        }
        __syncthreads();
        if (mqLast == 0)
        {
            return;
        }
        __threadfence();
#pragma unroll
        for (int i = 0; i < MQN_FM; i++)
        {
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                const mq_u32 t = t0 + MQN_FROW(i) + g + h * 8;
#pragma unroll
                for (int j = 0; j < MQN_FN; j++)
                {
                    const mq_u32 col = bc * MQN_BN + ww * MQN_TN + j * 8 + t4 * 2;
                    float v0 = 0.0f, v1 = 0.0f;
                    if (t < p.T)
                    {
                        for (mq_u32 z = 0; z < split; z++)
                        {
                            const float* pz = p.part + ((mq_u64)z * p.T + t) * MQN_PN;
#if (MQN_PN % 2) == 0
                            if (col + 1 < (mq_u32)MQN_PN)
                            {
                                const float2 pv = __ldcg((const float2*)(pz + col));
                                v0 += pv.x;
                                v1 += pv.y;
                            }
                            else if (col < (mq_u32)MQN_PN)
                            {
                                v0 += __ldcg(pz + col);
                            }
#else
                            if (col < (mq_u32)MQN_PN)
                            {
                                v0 += __ldcg(pz + col);
                            }
                            if (col + 1 < (mq_u32)MQN_PN)
                            {
                                v1 += __ldcg(pz + col + 1);
                            }
#endif
                        }
                    }
                    acc[i][j][h * 2] = v0;
                    acc[i][j][h * 2 + 1] = v1;
                }
            }
        }
    }
#endif

#if MQN_Y8
    // q8_1 rows of the products. Warp (wt, ww) holds outputs ww * 16 .. ww * 16 + 15 of the tile's 64 (lane t4: j * 4 + t4), so a
    // 32-value block spans the warps ww and ww ^ 1: the quad's amax and code sums go through shared memory to the partner warp.
    {
        __syncthreads();   // every warp is done with the stages
        float* xmax = (float*)smem;                      // [8 warps][MQN_TM rows]
        int* xsum = (int*)(smem + 8 * MQN_TM * 4);       // [8 warps][MQN_TM rows]
        float v[MQN_FM][2][MQN_FN];
        float amax[MQN_FM][2];
#pragma unroll
        for (int i = 0; i < MQN_FM; i++)
        {
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                float a = 0.0f;
#pragma unroll
                for (int j = 0; j < MQN_FN; j++)
                {
                    v[i][h][j] = MQN_EPI2O(acc[i][j][h * 2], acc[i][j][h * 2 + 1], bc * (MQN_BN / 2) + ww * (MQN_TN / 2) + j * 4 + t4);
                    a = fmaxf(a, fabsf(v[i][h][j]));
                }
                a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, 1));
                a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, 2));
                amax[i][h] = a;
                if (t4 == 0)
                {
                    xmax[warp * MQN_TM + i * 16 + h * 8 + g] = a;
                }
            }
        }
        __syncthreads();
        const mq_u32 partner = wt * MQN_WW + (ww ^ 1);
        float dq[MQN_FM][2];
        mq_u32 packed[MQN_FM][2];
        int qsum[MQN_FM][2];
#pragma unroll
        for (int i = 0; i < MQN_FM; i++)
        {
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                const float a = fmaxf(amax[i][h], xmax[partner * MQN_TM + i * 16 + h * 8 + g]);
                // quantize_q8_1's arithmetic: d = amax / 127, q = round(v * (1 / d)) (half away from zero), each step rounded once.
                const float d = __fdiv_rn(a, 127.0f);
                const float id = d > 0.0f ? __frcp_rn(d) : 0.0f;
                mq_u32 word = 0;
                int sum = 0;
#pragma unroll
                for (int j = 0; j < MQN_FN; j++)
                {
                    const float sv = __fmul_rn(v[i][h][j], id);
                    const int q = (int)truncf(__fadd_rz(sv, copysignf(0.5f, sv)));
                    sum += q;
                    word |= ((mq_u32)q & 0xFFu) << (8 * j);
                }
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
                dq[i][h] = d;
                packed[i][h] = word;
                qsum[i][h] = sum;
                if (t4 == 0)
                {
                    xsum[warp * MQN_TM + i * 16 + h * 8 + g] = sum;
                }
            }
        }
        __syncthreads();
        // Lane t4 stores outputs t4 * 4 .. t4 * 4 + 3 of the warp's 16 (byte j of lane l's word is output j * 4 + l).
        const mq_u32 o4 = bc * (MQN_BN / 2) + ww * (MQN_TN / 2) + t4 * 4;
#pragma unroll
        for (int i = 0; i < MQN_FM; i++)
        {
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                mq_u32 word = 0;
#pragma unroll
                for (int l = 0; l < 4; l++)
                {
                    const mq_u32 from = __shfl_sync(0xFFFFFFFFu, packed[i][h], (lane & ~3u) | (mq_u32)l);
                    word |= ((from >> (8 * t4)) & 0xFFu) << (8 * l);
                }
                // Rows past the tile (and columns past N) store nothing: predicated stores at the last row (mq_st2).
                const mq_u32 r = i * 16 + h * 8 + g, t = t0 + MQN_FROW(i) + h * 8 + g;
                const bool live = t < rowsT && o4 < (mq_u32)N;
                const mq_u32 tc = t < rowsT ? t : rowsT - 1;
#if MQN_MOE
                unsigned char* row = p.y8 + (mq_u64)p.scratch[1 + 3 * MAXTILES + rowOff + tc] * (N + N / 4);
#else
                unsigned char* row = p.y8 + (mq_u64)tc * (N + N / 4);
#endif
                mq_stw1(row + o4, word, live);
                const int s = qsum[i][h] + xsum[partner * MQN_TM + r];
                mq_st2((float*)(row + N + (o4 / 32) * 8), dq[i][h], __fmul_rn(dq[i][h], (float)s), live && (ww & 1) == 0 && t4 == 0);
            }
        }
    }
#endif

#if MQN_Y8 != 2
    // (MQN_Y8 2: every reader of y takes the q8_1 rows, no f32 rows.)
#if MQN_YSPLIT
    // One store loop per member (#1710): the block's member is uniform, so each loop holds only its own member's epilogue.
    auto mq_store = [&](auto mm) {
        constexpr mq_u32 member_c = decltype(mm)::value;
#else
    {
#endif
#if (!MQN_MOE && !MQN_MULTI && defined(MQN_EPI1)) || MQN_YSPLIT
    // The generated store epilogue (#1692; MQN_YSPLIT: the member's, over its own columns, #1710) over output column n of row t, applied
    // to every accumulator before the first store: the stores are asm volatile with a memory clobber, so an epilogue load after one
    // waits for it and the loads of the next outputs could not be in flight together (DINOv2-L's [1024 → 1024] with a residual and three
    // vectors at 2,056 rows: 36.2 µs interleaved). Rows past the batch use its last row, columns past the width the clamped last column.
#pragma unroll
    for (int i = 0; i < MQN_FM; i++)
    {
#pragma unroll
        for (int h = 0; h < 2; h++)
        {
            const mq_u32 tr = t0 + MQN_FROW(i) + g + h * 8;
            const mq_u32 t = tr < rowsT ? tr : rowsT - 1;
#pragma unroll
            for (int j = 0; j < MQN_FN; j++)
            {
                const mq_u32 n = bc * MQN_BN - ycol + ww * MQN_TN + j * 8 + t4 * 2;
#if MQN_YSPLIT
                acc[i][j][h * 2] = MQN_EPIS(member_c, acc[i][j][h * 2], min(n, ny - 1), t);
                acc[i][j][h * 2 + 1] = MQN_EPIS(member_c, acc[i][j][h * 2 + 1], min(n + 1, ny - 1), t);
#else
                acc[i][j][h * 2] = MQN_EPI1(acc[i][j][h * 2], min(n, ny - 1), t);
                acc[i][j][h * 2 + 1] = MQN_EPI1(acc[i][j][h * 2 + 1], min(n + 1, ny - 1), t);
#endif
            }
        }
    }
#endif
#pragma unroll
    for (int i = 0; i < MQN_FM; i++)
    {
#pragma unroll
        for (int h = 0; h < 2; h++)
        {
            // Rows past the tile compute with its last row's tables and store nothing: predicated stores, no per-lane branch around
            // the accumulator reads (mq_st2, #1636).
            mq_u32 t = t0 + MQN_FROW(i) + g + h * 8;
            const bool live = t < rowsT;
            t = live ? t : rowsT - 1;
#if MQN_MOE
            const mq_u32 item = p.scratch[1 + 3 * MAXTILES + rowOff + t];
            float* yr = yp + (mq_u64)item * Y_STRIDE;
#elif MQN_MULTI || MQN_YSPLIT
            float* yr = yp + (mq_u64)t * ny;
#if MQN_YSPLIT_H
            // The member's f16 copy (MQN_YSPLIT_H bit set) and whether its f32 rows are stored (MQN_YSPLIT_HO bit clear).
            constexpr bool half = ((MQN_YSPLIT_H >> member_c) & 1) != 0;
            constexpr bool full = ((MQN_YSPLIT_HO >> member_c) & 1) == 0;
            unsigned short* const yhr = (member_c == 0 ? MQN_YH0 : member_c == 1 ? MQN_YH1 : MQN_YH2) + (mq_u64)t * ny;
#endif
#else
            float* yr = yp + (mq_u64)t * Y_STRIDE;
#endif
#pragma unroll
            for (int j = 0; j < MQN_FN; j++)
            {
                float v0 = acc[i][j][h * 2], v1 = acc[i][j][h * 2 + 1];
#if MQN_DUAL
                // v0 is w's row o, v1 w_1's: the pair's activation product.
                const mq_u32 o = bc * (MQN_BN / 2) + ww * (MQN_TN / 2) + j * 4 + t4;
                // Columns past N read the clamped last column's tables and store nothing.
                mq_st1(yr + o, MQN_EPI2O(v0, v1, min(o, (mq_u32)N - 1)), live && o < (mq_u32)N);
#else
                const mq_u32 n = bc * MQN_BN - ycol + ww * MQN_TN + j * 8 + t4 * 2;
#if MQN_MOE && defined(NM_EPI1)
                // The expert's single epilogue (columns past N read the clamped last column's tables and store nothing).
                v0 = NM_EPI1(v0, expert, min(n, ny - 1), item / S, item % S);
                v1 = NM_EPI1(v1, expert, min(n + 1, ny - 1), item / S, item % S);
#endif
                // The pair as one store, or (last odd column, a row that is not 8-byte aligned: odd Y_STRIDE / output offset) as two.
#if MQN_YSPLIT_H
                if (full)
                {
#endif
                const bool pair = n + 1 < ny && ((mq_u64)(yr + n) & 7) == 0;
                mq_st2(yr + n, v0, v1, live && pair);
                mq_st1(yr + n, v0, live && !pair && n < ny);
                mq_st1(yr + n + 1, v1, live && !pair && n + 1 < ny);
#if MQN_YSPLIT_H
                }
                if (half)
                {
                    const bool hpair = n + 1 < ny && ((mq_u64)(yhr + n) & 3) == 0;
                    mq_sth2(yhr + n, v0, v1, live && hpair);
                    mq_sth1(yhr + n, v0, live && !hpair && n < ny);
                    mq_sth1(yhr + n + 1, v1, live && !hpair && n + 1 < ny);
                }
#endif
#endif
            }
        }
    }
#if MQN_YSPLIT
    };
    if (member == 0)
    {
        mq_store(mq_member<0>());
    }
#if MQN_YSPLIT > 2
    else if (member == 1)
    {
        mq_store(mq_member<1>());
    }
    else
    {
        mq_store(mq_member<2>());
    }
#else
    else
    {
        mq_store(mq_member<1>());
    }
#endif
#else
    }
#endif
#endif
    }
#ifdef MQN_PROBE_END
    MQN_PROBE_END
#endif
}
