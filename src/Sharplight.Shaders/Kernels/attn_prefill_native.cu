// Causal prefill attention against an f16 KV cache written in CUDA C++ for the CUDA provider (DeviceFeatures.NativeAttention, compute
// capability 8.0 and later), in the FlashAttention-2 form: a block handles FN_BR = 16 * FN_MR * FN_WARPS consecutive queries of one head;
// each warp owns 16 * FN_MR query rows for the whole key loop, so its query fragments (Q · SCALE in f16), score accumulators,
// softmax statistics and output accumulators stay in registers. The block shares tiles of FN_BC keys and values (64; 32 above head size
// 128, where a warp's output accumulators alone take 128 registers and a 64-key stage 64 KiB), copied with cp.async into a two-stage
// ring of dynamic shared memory (rows of 16-byte chunks, XOR swizzle so the copies and ldmatrix are free of bank conflicts) while the
// previous tile is multiplied: one block barrier per tile. FN_STAGES = 3 keeps two tiles in flight (one block per SM at head size 128,
// where a tile's copy takes about as long as its multiplication). Per tile a warp computes S = Q · Kᵀ (mma.sync.m16n8k16, f32), applies the
// mask only on tiles that cross a row's limits (the diagonal, a window's start), runs the online softmax on the accumulators (row maxima
// and sums over the four lanes of a row, exp2 with log2(e) folded in), and multiplies the probabilities, converted to f16 in the
// accumulator layout that is the A-operand layout of the next MMA, with the value tile (ldmatrix.trans). Tiles a warp's rows cannot see
// are skipped by a warp-uniform branch. Blocks run the longest query tiles first.
//
// FN_HG: the warps of a block hold the same 16 * FN_MR query rows of FN_WARPS query heads that share a KV head (grid x = HQ / FN_WARPS),
// so a block's key and value tiles serve all of them and its causal diagonal is 16 * FN_MR rows high instead of FN_WARPS times that:
// short prompts (mixed steps of a few hundred rows per run) skip most of the masked half of their tiles.
//
// Head sizes above 256 (Gemma 4's 512) split the head dimensions over a pair of warps (FN_DS = 2): both warps of a pair own the same
// 16 * FN_MR query rows, each holds the query fragments of its half of the key dimensions and the output accumulators of its half of
// the value dimensions, so their registers are those of head size 256. Per tile each warp multiplies its half of Q · Kᵀ, the two
// partial score tiles are exchanged through shared memory (one named barrier per pair and tile; the block barrier at the top of the
// next tile keeps a warp from overwriting its slot before the partner has read it) and
// summed (a + b in both warps, so both see the same scores and run the same softmax), and each warp multiplies P with its half of V.
//
// Semantics are those of `fa` in attention.slang for the forms it serves: query t (position n_past + t) sees cache keys [rowBeg, n_past +
// t] with rowBeg = 0, or n_past + t + 1 - WINDOW (sliding window), or the start of its CHUNK; HAS_SOFTCAP caps the scores; HAS_SINKS adds
// the per-head sink logit to the softmax denominator; GQA heads read KV head h / (HQ / HKV). MULTI_SEQ: runs (slot, first row,
// row count, first position), optionally PAGED; MIX_RUN skips runs shorter than MIX_RUN rows (mixed steps). LOOKAHEAD: query t also sees
// keys up to n_past + t + look[t] (look: [T] i32, see attention.slang's LOOKAHEAD), its window counting back from n_past + t; with LOOK_BLOCK
// also the earlier rows of its block beyond the window (fn_look_back); a block's keys end at its last row's limit (the limits never decrease within a run).
//
// FN_KVF8: f8e4m3_b32 caches (32-value blocks of an f32 scale and 32 E4M3 codes, 36 bytes); FN_KVQ8: q8_0 caches (an f16 scale and 32
// int8 quants, 34 bytes; each value d * q rounded once to f16, as attn_decode_native.cu's ND_KVQ8). Both (FN_RAW) at every head size,
// with FN_DS = 2 the score exchange behind the converted tile. The stages hold the
// tiles' raw rows (FN_RB / FN_VB bytes, cp.async in 16-byte pieces where rows are 16-byte multiples, else 8); after a tile's copy
// completes the block converts it into one f16 tile (the layout of an f16 stage; d * e4m3 rounded once, as attention.slang's kv8_to_half),
// and a second barrier publishes it before the products. The next iteration's first barrier keeps the conversion from overwriting a
// tile a warp still reads.
//
// FN_KVF8 == 2 (#1956): f8e4m3 caches (one E4M3 code per value, no stored scale; vLLM's FP8 KV cache): the f8e4m3_b32 forms with 32-byte
// blocks and a unit scale (FN_QSB = 0). The caches' static per-tensor scales (#1975, p.kvks / p.kvvs: the codes are of the values divided
// by them) are folded into Q · SCALE (with FN_Q16 rope_qkv's stored queries carry it) and into O after the key loop.
//
// FN_F8REG (#1076; FN_KVF8, FN_STAGES >= 3): no second barrier. Each warp builds its key fragments of S = Q · Kᵀ in registers from the
// raw stage (four E4M3 codes per 32-bit load as two f16x2, the exact code values; the query fragments take the codes' order within each
// 16-value K step) and applies the block scales to the scores: per 32-value
// block of the key dimensions the two MMAs accumulate into a zeroed fragment, which is added times each key's scale (s += d · t, f32).
// The value rows still become f16 (d * e4m3 rounded once, as FN_RAW), but one tile ahead, into a double-buffered value tile: while the
// warps multiply tile j0, the block converts the values of tile j0 + FN_BC (whose raw rows completed before the iteration's barrier), and
// the next iteration's barrier publishes them. A stage's raw key rows are FN_KRS bytes apart (16 bytes of padding at head sizes 256 and
// 512, where rows of 288 / 576 bytes would put the 8 keys of a fragment on 2 / 4 banks, and for f8e4m3 rows of D bytes, a multiple of 128).
// FN_F8V (#1962; f8e4m3 rows, 128 key dimensions per warp): each lane reads its key codes as two 16-byte loads per key row, see its definition.
//
// Macros: HQ, HKV, D, DV (multiples of 64 up to 256), VRS (value row stride), QS0, QS1, SCALE, WINDOW, CHUNK, HAS_SOFTCAP, SOFTCAP,
// HAS_SINKS, MULTI_SEQ, SLOT_CTX, PAGED, PAGE_BS, PAGE_MB, RT_N_PAST, MIX_RUN, FN_WARPS (4 or 8), FN_MR (16-row fragments per
// warp, default 1; the lowering takes 2 at head size 64, where deep contexts gain 7-12 %, and 1 at 128, where 2 spills), FN_STAGES
// (2 or 3, default 2), FN_BC (keys per tile, 16, 32 or 64; default 64 up to head size 128, 32 up to 256, else 16), FN_TAIL and
// FN_SLOTS (the tail split of single-sequence passes, see fn_tail_makespan; p.part holds the pieces' partials, p.arrivals their counters),
// FN_PV16 (#1548; 0: P · V summed in f32; n: in f16 chunks of n 16-key steps added to the f32 accumulators, for GPUs whose
// f32-accumulating MMAs run at half the f16-accumulating rate). A chunk sums up to 16 n products of probabilities <= 1, so values above
// ~65,504 / (16 n) can overflow it (#2456). The accumulators then hold inf or NaN after the key loop, and the block runs its key loop
// once more with the chunks' probabilities scaled by 2^-FN_PVSH (pass 1: exp2(s - m - FN_PVSH); each chunk is added times 2^FN_PVSH and
// the row sums take the unscaled probabilities, so l, the sinks, the tail partials and the epilogues are unchanged). A pass-1 chunk is
// at most max|V| <= 65,504 (an f16 value cache's range) and cannot overflow; it rounds products below 2^(FN_PVSH - 24) in f16
// subnormals, which is why pass 0 keeps the unscaled chunks (attention sinks: most of a row's probability on a value row near zero).
// FN_Q16 (#1571): p.q holds f16 words, element e of the query tensor (its QS0 / QS1 element strides) as the 16-bit word e of its bytes,
// already Q · SCALE rounded to nearest (rope_qkv's Q_F16 stores them so): the fragments load them as they are, the bits fn_pack(q * FN_SCALE)
// would give.
// FN_F4OUT (#1276; compute capability 12.x, family-specific PTX for the E2M1 conversion: the lowering defines SL_FAMILY_ARCH): instead of f32 rows, p.o receives the FP4 activation rows of
// the o projection (the layout of quantize_fp4.cu with K = HQ * DV values per row: groups of 128 rows of K / 2 code bytes, the scale plane,
// the f32 global scales) and p.ys the f32 scales of their 16-value groups (K / 16 per row, dense). A 16-value group is output fragments
// 2m, 2m + 1 of a warp's rows: the lane holds its values 2 c4, 2 c4 + 1 and 2 c4 + 8, 2 c4 + 9, i.e. the group's code bytes 2 c4 and
// 2 c4 + 1, as gemm_fp4_native.cu's F4_QOUT. The row's maximum spans all heads, so each group is coded against its own exact scale,
// amax / 6 or amax / 4 (the smaller squared error; ties keep amax / 6), in F4_QOUT's arithmetic bit for bit (fn_qerr, #1900: quantize_fp4.cu's
// Q4N_EXACT codes the other steps' rows alike) and in phases over all the lane's rows
// (maxima, quad shuffles, codes and errors, quad shuffles, stores); fp4_rescale.cu then sets the global scales and the E4M3 scale plane.
// FN_GATE (#1480): the output rows are multiplied by sigmoid(gate) before they are stored (a gated attention layer's attn · sigmoid(gate),
// Qwen3.5 / 3.8 attn_output_gate): p.gate holds f32 values, element (t, h, d) at t * GS0 + h * GS1 + d (t the row of the step, the same
// rows as the queries), or from G16_MIN step rows on a bf16 plane (#1373: element e of the f32 tensor as the 16-bit word e of its
// bytes; p.gate is G16_SHIFT elements into the plane). The product is the elementwise group's, bit for bit: (o / l) * (1 / (1 + exp(-gate))).
// FN_F8OUT (#1480): instead of f32 rows, p.o receives the E4M3 activation rows of the fp8 GEMM reading the output as rows of
// HQ * DV values (quantize_fp8's layout and arithmetic: per row the codes, then one f32 scale per 128 values, amax / 448 or with
// E4M3_UE8M0 its power of two; F8_XCAP > 0: the dense copy of the scales after F8_XCAP rows). A 128-value block is 16 output
// fragments of a warp's rows: maxima over the quad, codes, a 4 x 4 transpose over the quad so each lane stores 8 consecutive bytes.
// Dynamic shared memory: FN_STAGES stages of FN_BC key and value rows, then (FN_DS = 2) the score exchange of FN_XCH floats.
// Grid: x = HQ, y = query tiles: without MULTI_SEQ those of the T rows (FN_TAIL: plus ceil(tiles / 2) rows for pieces); with MULTI_SEQ
// ceil(T / FN_BR) + runs, a bound on the tiles of all runs together, which the blocks enumerate run by run (the run count is grid y minus
// ceil(T / FN_BR)); z = 1.
#ifndef FN_WARPS
#define FN_WARPS 4
#endif
#ifndef WINDOW
#define WINDOW 0
#endif
#ifndef CHUNK
#define CHUNK 0
#endif
#ifndef HAS_SOFTCAP
#define HAS_SOFTCAP 0
#endif
#ifndef HAS_SINKS
#define HAS_SINKS 0
#endif
#ifndef MULTI_SEQ
#define MULTI_SEQ 0
#endif
#ifndef PAGED
#define PAGED 0
#endif
#ifndef MIX_RUN
#define MIX_RUN 0
#endif
#ifndef LOOKAHEAD
#define LOOKAHEAD 0
#endif
#ifndef LOOK_BLOCK
#define LOOK_BLOCK 0
#endif
#ifndef VRS
#define VRS DV
#endif
#ifndef FN_MR
#define FN_MR 1
#endif
#ifndef FN_STAGES
#define FN_STAGES 2
#endif
#ifndef FN_HG
#define FN_HG 0
#endif
#ifndef FN_TAIL
#define FN_TAIL 0
#endif
#ifndef FN_PV16
#define FN_PV16 0
#endif
#ifndef FN_Q16
#define FN_Q16 0
#endif
#ifndef FN_F4OUT
#define FN_F4OUT 0
#endif
#if FN_F4OUT && !defined(SL_FAMILY_ARCH)
#error "attn_prefill_native: FN_F4OUT needs the family-specific architecture (the lowering defines SL_FAMILY_ARCH)"
#endif
#ifndef FN_GATE
#define FN_GATE 0
#endif
#ifndef FN_F8OUT
#define FN_F8OUT 0
#endif
#ifndef G16_MIN
#define G16_MIN 0xFFFFFFFFu
#endif
#ifndef G16_SHIFT
#define G16_SHIFT 0
#endif
#ifndef F8_XCAP
#define F8_XCAP 0
#endif
// FN_GATE's batch: output fragments whose gate elements are loaded together, the next batch's loads issued before this one's products (the
// loads come from L2; one at a time they would put ~FN_NO round trips at the end of every block).
#ifndef FN_GB
#define FN_GB 8
#endif
#define FN_THREADS (FN_WARPS * 32)
#define FN_DS ((D > 256 || DV > 256) ? 2 : 1)   // warps sharing a row group (head dimensions split between them)
#define FN_WR (FN_MR * 16)          // query rows per warp
#if FN_HG
#define FN_BR FN_WR                 // FN_HG: the warps hold the same rows of FN_WARPS query heads of one KV head
#else
#define FN_BR (FN_WARPS / FN_DS * FN_WR)
#endif
#ifndef FN_BC
#define FN_BC ((D > 256 || DV > 256) ? 16 : (D > 128 || DV > 128) ? 32 : 64)
#endif
#define FN_NB (FN_BC / 8)           // 8-key score fragments of a tile
#define FN_KK (FN_BC / 16)          // 16-key K steps of P · V
#define FN_PVC (FN_PV16 < FN_KK ? FN_PV16 : FN_KK)   // FN_PV16: 16-key steps per f16 chunk of P · V
#define FN_PVSH (FN_PVC <= 1 ? 4 : FN_PVC <= 2 ? 5 : FN_PVC <= 4 ? 6 : 7)   // FN_PV16 pass 1: log2 of a chunk's keys, rounded up
#define FN_KCH (D / 8)              // 16-byte chunks per key row
#define FN_VCH (DV / 8)
#define FN_KT (FN_BC * D)           // halves of a K tile
#define FN_VT (FN_BC * DV)
#define FN_STAGE (FN_KT + FN_VT)    // halves of one stage (FN_RAW: of the converted tile)
#ifndef FN_KVF8
#define FN_KVF8 0
#endif
#ifndef FN_KVQ8
#define FN_KVQ8 0
#endif
#define FN_RAW (FN_KVF8 || FN_KVQ8)   // the stages hold raw block-quantized rows, converted into one f16 tile per key tile
#ifndef FN_F8REG
#define FN_F8REG 0
#endif
#if FN_RAW
#define FN_QSB (FN_KVQ8 ? 2 : FN_KVF8 == 2 ? 0 : 4)   // scale bytes in front of a 32-value block (f8e4m3: none)
#define FN_QBB (32 + FN_QSB)        // bytes of a 32-value block: f16 scale + 32 int8 (q8_0), f32 scale + 32 E4M3 (f8e4m3_b32), 32 E4M3
#define FN_RB (D / 32 * FN_QBB)     // bytes of a raw key row
#define FN_VB (DV / 32 * FN_QBB)    // bytes of a raw value row (the first DV values of a cache row of VRS)
#define FN_VRB (VRS / 32 * FN_QBB)  // bytes between value rows in the cache
#define FN_CP ((FN_RB % 16 == 0 && FN_VB % 16 == 0 && FN_VRB % 16 == 0) ? 16 : 8)   // bytes per cp.async
#if FN_F8REG
#define FN_KRS (FN_RB + (D >= 256 || FN_KVF8 == 2 ? 16 : 0))   // bytes between raw key rows of a stage (FN_F8REG)
#else
#define FN_KRS FN_RB
#endif
#define FN_RSTAGE (FN_BC * (FN_KRS + FN_VB))  // bytes of one raw stage
#define FN_TILE0 ((FN_STAGES * FN_RSTAGE + 127) / 128 * 128)   // byte offset of the converted tile (FN_F8REG: the two value tiles)
#else
#define FN_RSTAGE (FN_STAGE * 2)
#endif
#define FN_ND (D / FN_DS / 16)      // K steps of a warp's S = Q · Kᵀ
#define FN_NO (DV / FN_DS / 8)      // output fragments of a warp's rows
#define FN_XCH (FN_WARPS * FN_MR * FN_NB * 4 * 32)   // floats of the score exchange (FN_DS = 2)
#if FN_F8REG
#define FN_XCH0 (FN_TILE0 + 2 * FN_VT * 2)  // byte offset of the score exchange: behind the two value tiles
#elif FN_RAW
#define FN_XCH0 (FN_TILE0 + FN_STAGE * 2)   // byte offset of the score exchange: behind the converted tile
#else
#define FN_XCH0 (FN_STAGES * FN_STAGE * 2)  // behind the stages
#endif
#define FN_L2E 1.4426950408889634f
#define FN_SCALE ((float)(SCALE))   // the macros are double literals
#define FN_SOFTCAP ((float)(SOFTCAP))
#define FN_NEG (-1.0e30f)

#if (D % (64 * FN_DS)) != 0 || (DV % (64 * FN_DS)) != 0 || D > 512 || DV > 512 || (HQ % HKV) != 0 || (FN_BC != 16 && FN_BC != 32 && FN_BC != 64) \
    || (FN_WARPS % FN_DS) != 0 || (FN_HG && (FN_DS != 1 || ((HQ / HKV) % FN_WARPS) != 0)) || (FN_KVF8 && FN_KVQ8) \
    || (FN_TAIL && (MULTI_SEQ || FN_HG || FN_DS != 1 || FN_RAW)) || (FN_F8REG && (!FN_KVF8 || FN_STAGES < 3))
#error "attn_prefill_native: unsupported head sizes"
#endif
#if FN_F8OUT && (FN_F4OUT || ((DV / FN_DS) % 128) != 0)
#error "attn_prefill_native: FN_F8OUT needs whole 128-value blocks per warp and no FN_F4OUT"
#endif
#if FN_GATE && FN_F4OUT
#error "attn_prefill_native: FN_GATE is not combined with FN_F4OUT"
#endif
#if FN_GATE && (FN_NO % FN_GB) != 0
#error "attn_prefill_native: FN_NO must be a multiple of FN_GB"
#endif

typedef unsigned int fn_u32;
typedef unsigned long long fn_u64;

struct FnParams
{
    const float* q;
    const unsigned short* kc;
    const unsigned short* vc;
    float* o;
    float* part;
    const float* sinks;
    const fn_u32* rt;
#if MULTI_SEQ
    const int* seq;
    const int* runs;
#endif
#if PAGED
    const int* pages;
#endif
#if LOOKAHEAD
    const int* look;   // [T] rows of the pass each query row also sees after its own (see LOOKAHEAD)
#endif
    fn_u32* arrivals;
#if FN_F4OUT
    float* ys;   // the FP4 rows' f32 group scales (K / 16 per row), for fp4_rescale.cu
#endif
#if FN_GATE
    const void* gate;   // the output gate's rows (FN_GATE)
#endif
    fn_u32 T;
    fn_u32 row0;
#if FN_KVF8 == 2
    float kvks;   // f8e4m3 (#1975): the key cache's static per-tensor scale (codes of k / kvks), folded into Q · SCALE (FN_Q16: rope_qkv did)
    float kvvs;   // the value cache's, applied to O after the key loop
#endif
};

// Predicated global stores (live: store, else nothing; #1274, #1636): the epilogue writes through these instead of branching on each
// lane's row, so ptxas has no per-lane branch to sink the accumulators' last mma.sync into (docs/notes/cuda.md, "Never branch on a
// per-lane condition ..."; gemm_fp4_native.cu's f4n_st2). st2: two f32 (8-byte aligned), st1: one f32.
static __device__ __forceinline__ void fn_st2(float* a, float v0, float v1, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %3, 0;\n @q st.global.v2.f32 [%0], {%1, %2};\n}\n"
                 :: "l"(a), "f"(v0), "f"(v1), "r"((fn_u32)live) : "memory");
}

static __device__ __forceinline__ void fn_st1(float* a, float v, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q st.global.f32 [%0], %1;\n}\n" :: "l"(a), "f"(v), "r"((fn_u32)live) : "memory");
}

// Two 32-bit words (8-byte aligned).
static __device__ __forceinline__ void fn_stw2(void* a, fn_u32 w0, fn_u32 w1, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %3, 0;\n @q st.global.v2.b32 [%0], {%1, %2};\n}\n"
                 :: "l"(a), "r"(w0), "r"(w1), "r"((fn_u32)live) : "memory");
}

// Four 32-bit words (16-byte aligned).
static __device__ __forceinline__ void fn_stw4(void* a, fn_u32 w0, fn_u32 w1, fn_u32 w2, fn_u32 w3, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %5, 0;\n @q st.global.v4.b32 [%0], {%1, %2, %3, %4};\n}\n"
                 :: "l"(a), "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"((fn_u32)live) : "memory");
}

#if LOOKAHEAD && WINDOW && LOOK_BLOCK
// Rows of the pass before query row t in its block (attention.slang's look_back): the first row r <= t whose limit r + look[r] reaches t.
__device__ __forceinline__ fn_u32 fn_look_back(const int* look, fn_u32 t)
{
    fn_u32 lo = 0, hi = t;
    while (lo < hi)
    {
        const fn_u32 mid = (lo + hi) / 2;
        if (mid + (fn_u32)look[mid] >= t)
        {
            hi = mid;
        }
        else
        {
            lo = mid + 1;
        }
    }
    return t - lo;
}
#endif

#if FN_F4OUT
// Bytes between the groups of 128 FP4 rows of the output (rows of HQ * DV values; quantize_fp4.cu's layout).
#define FN_QK (HQ * DV)
#define FN_QGB ((fn_u64)128 * (FN_QK / 2 + FN_QK / 16 + 4))

// The byte of two E2M1 codes (round to nearest even, saturating): lo in the low nibble, hi in the high one.
__device__ __forceinline__ fn_u32 fn_e2m1x2(float lo, float hi)
{
    unsigned short r;
    asm("{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %1, %2;\ncvt.u16.u8 %0, t;\n}" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
}

// The values of the two E2M1 codes of byte c (low nibble first; cvt.rn.f16x2.e2m1x2: exact in f16).
__device__ __forceinline__ float2 fn_e2m1x2_value(fn_u32 c)
{
    float lo, hi;
    asm("{\n.reg .b8 t;\n.reg .b32 h;\n.reg .b16 l, u;\ncvt.u8.u32 t, %2;\ncvt.rn.f16x2.e2m1x2 h, t;\nmov.b32 {l, u}, h;\n"
        "cvt.f32.f16 %0, l;\ncvt.f32.f16 %1, u;\n}" : "=f"(lo), "=f"(hi) : "r"(c));
    return make_float2(lo, hi);
}

// gemm_fp4_native.cu's f4n_qerr, the same text (keep the three copies alike, with quantize_fp4.cu's; #1900): one lane's part of a group's
// choice between amax / 6 and amax / 4. Every rounding is explicit, so the codes are those quantize_fp4.cu's Q4N_EXACT form gives the
// f32 rows of the steps without this store, bit for bit.
__device__ __forceinline__ float fn_qerr(float a0, float b0, float a1, float b1, float i6, float i4, fn_u32& c6, fn_u32& c4)
{
    const fn_u32 p0 = fn_e2m1x2(__fmul_rn(a0, i6), __fmul_rn(b0, i6)), p1 = fn_e2m1x2(__fmul_rn(a1, i6), __fmul_rn(b1, i6));
    const fn_u32 q0 = fn_e2m1x2(__fmul_rn(a0, i4), __fmul_rn(b0, i4)), q1 = fn_e2m1x2(__fmul_rn(a1, i4), __fmul_rn(b1, i4));
    const float2 v0 = fn_e2m1x2_value(p0), v1 = fn_e2m1x2_value(p1), u0 = fn_e2m1x2_value(q0), u1 = fn_e2m1x2_value(q1);
    const float d0 = fmaf(a0, i6, -v0.x), d1 = fmaf(b0, i6, -v0.y), d2 = fmaf(a1, i6, -v1.x), d3 = fmaf(b1, i6, -v1.y);
    const float e0 = fmaf(a0, i4, -u0.x), e1 = fmaf(b0, i4, -u0.y), e2 = fmaf(a1, i4, -u1.x), e3 = fmaf(b1, i4, -u1.y);
    const float s6 = fmaf(d3, d3, fmaf(d2, d2, fmaf(d1, d1, __fmul_rn(d0, d0))));
    const float s4 = fmaf(e3, e3, fmaf(e2, e2, fmaf(e1, e1, __fmul_rn(e0, e0))));
    c6 = p0 | (p1 << 8);
    c4 = q0 | (q1 << 8);
    return fmaf(4.0f, s6, __fmul_rn(-9.0f, s4));
}
#endif

#if FN_GATE
// 1 / (1 + exp(-x)) as the generated elementwise kernels compute it (Slang's exp on CUDA: ex2.approx of x · -log2(e); the division a
// correctly rounded reciprocal), so the product is bit for bit the fused[Sigmoid,Mul] launch's.
__device__ __forceinline__ float fn_sigmoid(float x)
{
    float e;
    asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
    return __frcp_rn(e + 1.0f);
}

// The two consecutive gate elements e, e + 1 (e even): f32 rows, or the bf16 plane's words (bf16: from G16_MIN step rows).
__device__ __forceinline__ float2 fn_gate2(const void* gate, fn_u64 e, bool bf16)
{
    if (bf16)
    {
        const fn_u32 w = *(const fn_u32*)((const unsigned short*)gate - G16_SHIFT + e);
        return make_float2(__uint_as_float(w << 16), __uint_as_float(w & 0xFFFF0000u));
    }
    return *(const float2*)((const float*)gate + e);
}

// The lane's values of rows a, b (fragments [mr][i][0..1] and [2..3]), normalized by fA, fB, times sigmoid(gate) (gate elements ga, gb of
// fragment 0; fragment i at + 8 i).
template <int NO>
__device__ __forceinline__ void fn_gate_rows(float (&o)[NO][4], float fA, float fB, const void* gate, fn_u64 ga, fn_u64 gb, bool bf16)
{
    float2 xa[FN_GB], xb[FN_GB];
#pragma unroll
    for (int j = 0; j < FN_GB; j++)
    {
        xa[j] = fn_gate2(gate, ga + j * 8, bf16);
        xb[j] = fn_gate2(gate, gb + j * 8, bf16);
    }
#pragma unroll
    for (int c = 0; c < NO; c += FN_GB)
    {
        float2 na[FN_GB], nb[FN_GB];
#pragma unroll
        for (int j = 0; j < FN_GB; j++)
        {
            if (c + FN_GB < NO)
            {
                na[j] = fn_gate2(gate, ga + (c + FN_GB + j) * 8, bf16);
                nb[j] = fn_gate2(gate, gb + (c + FN_GB + j) * 8, bf16);
            }
        }
#pragma unroll
        for (int j = 0; j < FN_GB; j++)
        {
            o[c + j][0] = (o[c + j][0] * fA) * fn_sigmoid(xa[j].x);
            o[c + j][1] = (o[c + j][1] * fA) * fn_sigmoid(xa[j].y);
            o[c + j][2] = (o[c + j][2] * fB) * fn_sigmoid(xb[j].x);
            o[c + j][3] = (o[c + j][3] * fB) * fn_sigmoid(xb[j].y);
            if (c + FN_GB < NO)
            {
                xa[j] = na[j];
                xb[j] = nb[j];
            }
        }
    }
}
#endif

#if FN_F8OUT
// Bytes per E4M3 row of the output (HQ * DV codes, then a f32 scale per 128 values) and its values. FN_F8OK, not FN_F8K: that is the
// f8 cache's code scale below (#1476: an FP8 cache with FN_F8OUT redefined the row width to 1.0f and NVRTC rejected the source).
#define FN_F8OK ((fn_u64)HQ * DV)
#define FN_F8ROW (FN_F8OK + FN_F8OK / 32)

// E4M3 code of |v| <= 448, rounded to nearest even (e4m3.slang's e4m3_code, subnormals rounded half away from zero as its round).
__device__ __forceinline__ fn_u32 fn_e4m3(float v)
{
    const fn_u32 sign = v < 0.0f ? 0x80u : 0u;
    const float a = fabsf(v);
    fn_u32 bits = __float_as_uint(a);
    bits += 0x7FFFFu + ((bits >> 20) & 1u);
    const fn_u32 normal = min((bits >> 20) - (120u << 3), 0x7Eu);
    return sign | (a < 0.015625f ? (fn_u32)roundf(a * 512.0f) : normal);
}

// The scale of a 128-value block with maximum magnitude amax (e4m3.slang's e4m3_group_scale).
__device__ __forceinline__ float fn_e4m3_scale(float amax)
{
#ifdef E4M3_UE8M0
    if (!(amax > 0.0f))
    {
        return 1.0f;
    }
    const fn_u32 bits = __float_as_uint(amax / 448.0f);
    const fn_u32 e = ((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0 ? 1u : 0u);
    return __uint_as_float(min(max(e, 1u), 254u) << 23);
#else
    return amax / 448.0f;
#endif
}
#endif

__device__ __forceinline__ fn_u32 fn_smem(const void* p)
{
    return (fn_u32)__cvta_generic_to_shared(p);
}

// 16 bytes from global to shared; src_bytes 0 zero-fills (rows past the keys a block reads).
__device__ __forceinline__ void fn_copy(fn_u32 dst, const void* src, fn_u32 srcBytes)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(srcBytes));
}

__device__ __forceinline__ void fn_ldsm4(fn_u32 addr, fn_u32& r0, fn_u32& r1, fn_u32& r2, fn_u32& r3)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void fn_ldsm4t(fn_u32 addr, fn_u32& r0, fn_u32& r1, fn_u32& r2, fn_u32& r3)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void fn_mma(float* c, const fn_u32* a, fn_u32 b0, fn_u32 b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

#if FN_PV16
// f16-accumulating MMA (c: two f16x2, rows g and g + 8): twice the f32-accumulating rate on GeForce cards (half_rate_f32_accumulation).
__device__ __forceinline__ void fn_mma16(fn_u32* c, const fn_u32* a, fn_u32 b0, fn_u32 b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// An f16x2 as two floats (lo: the low half).
__device__ __forceinline__ void fn_unpack(fn_u32 x, float& lo, float& hi)
{
    asm("cvt.f32.f16 %0, %1;\n" : "=f"(lo) : "h"((unsigned short)(x & 0xFFFFu)));
    asm("cvt.f32.f16 %0, %1;\n" : "=f"(hi) : "h"((unsigned short)(x >> 16)));
}
#endif

// Two floats as f16x2 (lo in the low half), round to nearest.
__device__ __forceinline__ fn_u32 fn_pack(float lo, float hi)
{
    fn_u32 r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ float fn_exp2(float x)
{
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}

// Cache row (x HKV) of key j: contiguous slots or the block table of a paged cache.
__device__ __forceinline__ fn_u64 fn_kv_row(const FnParams& p, fn_u64 base, fn_u32 j)
{
#if PAGED
    int block = p.pages[base * PAGE_MB + min(j / PAGE_BS, (fn_u32)(PAGE_MB - 1))];
    return ((fn_u64)(fn_u32)max(block, 0) * PAGE_BS + j % PAGE_BS) * HKV;
#else
    return base + (fn_u64)j * HKV;
#endif
}

#if FN_RAW
__device__ __forceinline__ void fn_copy8(fn_u32 dst, const void* src, fn_u32 srcBytes)
{
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(dst), "l"(src), "r"(srcBytes));
}

// Issues the copies of the raw key and value rows j0 .. j0 + FN_BC (rows >= jEnd zero-filled) into the raw stage at `sbase`.
__device__ __forceinline__ void fn_load(const FnParams& p, fn_u32 sbase, fn_u64 kvBase, fn_u32 hk, fn_u32 j0, fn_u32 jEnd, fn_u32 tid)
{
    const unsigned char* kc = (const unsigned char*)p.kc;
    const unsigned char* vc = (const unsigned char*)p.vc;
#pragma unroll
    for (fn_u32 i = tid; i < FN_BC * (FN_RB / FN_CP); i += FN_THREADS)
    {
        fn_u32 r = i / (FN_RB / FN_CP), c = i % (FN_RB / FN_CP), j = j0 + r;
        bool in = j < jEnd;
        fn_u64 row = fn_kv_row(p, kvBase, in ? j : j0);
        const unsigned char* src = kc + (row + hk) * FN_RB + c * FN_CP;
        if (FN_CP == 16)
        {
            fn_copy(sbase + r * FN_KRS + c * 16, src, in ? 16 : 0);
        }
        else
        {
            fn_copy8(sbase + r * FN_KRS + c * 8, src, in ? 8 : 0);
        }
    }
#pragma unroll
    for (fn_u32 i = tid; i < FN_BC * (FN_VB / FN_CP); i += FN_THREADS)
    {
        fn_u32 r = i / (FN_VB / FN_CP), c = i % (FN_VB / FN_CP), j = j0 + r;
        bool in = j < jEnd;
        fn_u64 row = fn_kv_row(p, kvBase, in ? j : j0);
        const unsigned char* src = vc + (row + hk) * FN_VRB + c * FN_CP;
        if (FN_CP == 16)
        {
            fn_copy(sbase + FN_BC * FN_KRS + r * FN_VB + c * 16, src, in ? 16 : 0);
        }
        else
        {
            fn_copy8(sbase + FN_BC * FN_KRS + r * FN_VB + c * 8, src, in ? 8 : 0);
        }
    }
}

// Two E4M3 codes (bits 0..15 of x) times d256 = 256 * the block scale, as f16x2 (the codes' bits placed as half bits are the values * 2^-8).
__device__ __forceinline__ fn_u32 fn_f8x2(fn_u32 x, float d256)
{
    fn_u32 h = ((x & 0x7Fu) << 7) | ((x & 0x80u) << 8) | ((x & 0x7F00u) << 15) | ((x & 0x8000u) << 16);
    float lo, hi;
    asm("cvt.f32.f16 %0, %1;\n" : "=f"(lo) : "h"((unsigned short)(h & 0xFFFFu)));
    asm("cvt.f32.f16 %0, %1;\n" : "=f"(hi) : "h"((unsigned short)(h >> 16)));
    return fn_pack(lo * d256, hi * d256);
}

#if FN_F8REG
// Codes 2i and 2i + 1 of the four E4M3 codes in x as f16x2 (code 2i in the lower half): the code values times FN_F8K, exactly. FN_F8CVT:
// cvt.rn.f16x2.e4m3x2 (compute capability 8.9 and later); else the codes' bits placed as half bits on the integer pipe (the values * 2^-8).
#ifndef FN_F8CVT
#if __CUDA_ARCH__ >= 890
#define FN_F8CVT 1
#else
#define FN_F8CVT 0
#endif
#endif
#if FN_F8CVT
#define FN_F8K 1.0f
template <int I>
__device__ __forceinline__ fn_u32 fn_e4m3x2(fn_u32 x)
{
    fn_u32 r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"((unsigned short)(I == 0 ? x : x >> 16)));
    return r;
}
#else
#define FN_F8K 256.0f
template <int I>
__device__ __forceinline__ fn_u32 fn_e4m3x2(fn_u32 x)
{
    // Code 2i into bits 8..15, code 2i + 1 into bits 24..31; the sign stays, the 7 magnitude bits move one down.
    const fn_u32 y = __byte_perm(x, 0u, I == 0 ? 0x1404u : 0x3424u);
    return (y & 0x80008000u) | ((y >> 1) & 0x3F803F80u);
}
#endif
// FN_F8V (#1962; f8e4m3 caches with FN_F8CVT, 128 key dimensions per warp): lane c4 takes the contiguous key dimensions 32 c4 .. 32 c4 + 31
// for all 8 K steps of S = Q · Kᵀ (dimensions 32 c4 + 4 kc .. + 3 in step kc; the query fragments take the same order), so a key row's
// codes come in two 16-byte loads per lane instead of eight 32-bit ones (rows FN_KRS = 144 bytes apart: the 8 lanes of a load phase
// hit disjoint banks). -DFN_F8V=0 keeps the per-step order.
#ifndef FN_F8V
#define FN_F8V (FN_KVF8 == 2 && FN_F8CVT && D / FN_DS == 128)
#endif
#endif

// Converts the raw rows of a stage (rows of `width` values, `rowBytes` apart) into the f16 tile at `tile` (16-byte chunks with the
// stages' swizzle): one 8-value chunk per thread and pass. q8_0 blocks (34 bytes) are only 2-byte aligned, so their quants are read as
// 16-bit words; each value is d * q rounded once to f16, as attn_decode_native.cu's ND_KVQ8 and fa_mqa stage it.
__device__ __forceinline__ void fn_convert(const unsigned char* raw, unsigned short* tile, fn_u32 width, fn_u32 rowBytes, fn_u32 tid)
{
    const fn_u32 chunks = width / 8;
    for (fn_u32 i = tid; i < FN_BC * chunks; i += FN_THREADS)
    {
        fn_u32 r = i / chunks, c = i % chunks;
        const unsigned char* blk = raw + r * rowBytes + (c / 4) * FN_QBB;
#if FN_KVQ8
        float d;
        asm("cvt.f32.f16 %0, %1;\n" : "=f"(d) : "h"(*(const unsigned short*)blk));
        const unsigned short* qw = (const unsigned short*)(blk + 2 + (c % 4) * 8);
        fn_u32 w[4];
#pragma unroll
        for (int k = 0; k < 4; k++)
        {
            const fn_u32 b = qw[k];
            w[k] = fn_pack(d * (float)(signed char)(b & 0xFF), d * (float)(signed char)(b >> 8));
        }
        *(uint4*)(tile + r * width + ((c ^ (r & 7)) * 8)) = make_uint4(w[0], w[1], w[2], w[3]);
#else
#if FN_KVF8 == 2
        const float d256 = 256.0f;
#else
        const float d256 = *(const float*)blk * 256.0f;
#endif
        const fn_u32 q0 = *(const fn_u32*)(blk + FN_QSB + (c % 4) * 8), q1 = *(const fn_u32*)(blk + FN_QSB + 4 + (c % 4) * 8);
        *(uint4*)(tile + r * width + ((c ^ (r & 7)) * 8)) = make_uint4(fn_f8x2(q0, d256), fn_f8x2(q0 >> 16, d256), fn_f8x2(q1, d256),
                                                                       fn_f8x2(q1 >> 16, d256));
#endif
    }
}
#else
// Issues the copies of the key and value rows j0 .. j0 + FN_BC (rows >= jEnd zero-filled) into stage `st`.
__device__ __forceinline__ void fn_load(const FnParams& p, fn_u32 sbase, fn_u64 kvBase, fn_u32 hk, fn_u32 j0, fn_u32 jEnd, fn_u32 tid)
{
#pragma unroll
    for (fn_u32 i = tid; i < FN_BC * FN_KCH; i += FN_THREADS)
    {
        fn_u32 r = i / FN_KCH, c = i % FN_KCH, j = j0 + r;
        bool in = j < jEnd;
        fn_u64 row = fn_kv_row(p, kvBase, in ? j : j0);
        const unsigned short* src = p.kc + (row + hk) * D + c * 8;
        fn_copy(sbase + (r * D + ((c ^ (r & 7)) * 8)) * 2, src, in ? 16 : 0);
    }
#pragma unroll
    for (fn_u32 i = tid; i < FN_BC * FN_VCH; i += FN_THREADS)
    {
        fn_u32 r = i / FN_VCH, c = i % FN_VCH, j = j0 + r;
        bool in = j < jEnd;
        fn_u64 row = fn_kv_row(p, kvBase, in ? j : j0);
        const unsigned short* src = p.vc + (row + hk) * VRS + c * 8;
        fn_copy(sbase + (FN_KT + r * DV + ((c ^ (r & 7)) * 8)) * 2, src, in ? 16 : 0);
    }
}
#endif

// The first FN_STAGES - 1 stages of a block's key loop over [jFirst, jStop) (rows past jEnd zero-filled), one copy group each.
__device__ __forceinline__ void fn_prologue(const FnParams& p, fn_u32 sbase, fn_u64 kvBase, fn_u32 hk, fn_u32 jFirst, fn_u32 jStop, fn_u32 jEnd,
                                            fn_u32 tid)
{
#pragma unroll
    for (fn_u32 st = 0; st < FN_STAGES - 1; st++)
    {
        if (jFirst + st * FN_BC < jStop)
        {
            fn_load(p, sbase + st * FN_RSTAGE, kvBase, hk, jFirst + st * FN_BC, jEnd, tid);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    }
}

// Keys [jFirst, jEnd) query tile blk reads (rows t0 .. t0 + FN_BR of a run of qT rows after nPast keys): from the first query's window /
// chunk start (at a tile boundary) to the last query's causal end.
__device__ __forceinline__ void fn_tile_keys(const FnParams& p, fn_u32 qRow0, fn_u32 qT, fn_u32 nPast, fn_u32 blk, fn_u32& jFirst, fn_u32& jEnd)
{
    const fn_u32 t0 = blk * FN_BR;
#if LOOKAHEAD
    // Row limits never decrease within a run, so the block's last row has the largest.
    jEnd = nPast + min(qT, t0 + FN_BR) + (fn_u32)p.look[qRow0 + min(qT, t0 + FN_BR) - 1];
#else
    jEnd = nPast + min(qT, t0 + FN_BR);
#endif
    jFirst = 0;
#if WINDOW
    jFirst = nPast + t0 + 1 > WINDOW ? (nPast + t0 + 1 - WINDOW) / FN_BC * FN_BC : 0;
#if LOOKAHEAD && LOOK_BLOCK
    // The first query's block stays visible beyond its window (block starts never decrease within a run).
    jFirst = min(jFirst, (nPast + t0 - fn_look_back(p.look, qRow0 + t0)) / FN_BC * FN_BC);
#endif
#endif
#if CHUNK
    jFirst = max(jFirst, (nPast + t0) / CHUNK * CHUNK / FN_BC * FN_BC);
#endif
}

#if FN_TAIL
// Tail split (single sequence; FN_SLOTS = blocks the GPU runs at once): the blocks of a launch start in grid order, longest query tiles
// first, so the last wave holds the shortest tiles and leaves SMs idle while its last blocks finish. The launch gets FN_TAIL extra rows
// of grid y (the lowering passes ceil(tiles / 2)) for pieces: a query tile of all heads whose keys exceed the work left per SM when it
// starts is split into k key ranges (blocks of their own, partials merged by the last piece to finish). Which tiles, and into how many
// pieces, is the candidate plan with the shortest makespan in a model of the block scheduler (each block to the SM that frees first,
// a block's time its key tiles plus FN_TAIL_C0, a piece's plus FN_TAIL_EX for the merge); candidate 0 splits nothing, so the model
// never prefers a plan slower than the plain grid. Every block evaluates the candidates (one per lane of warp 0, a few microseconds)
// and finds its tile and piece from the winner; the plan only depends on T, n_past and the grid, so all blocks agree.
#define FN_TAIL_NC 8                 // candidates (KMAX, MINP): none, (2, 4), (2, 8), (3, 4), (3, 8), (4, 4), (4, 8), (4, 16)
#define FN_TAIL_TILES 64             // longest grid the plan considers (two tile rows per lane; more query tiles: no split)
#define FN_TAIL_MINP 4               // fewest key tiles of a piece (the smallest MINP of the candidates)
#define FN_TAIL_MIN_TILES 16         // shorter grids: no split (the model misjudges few rows)
#ifndef FN_TAIL_C0
#define FN_TAIL_C0 1.0f
#endif
#ifndef FN_TAIL_EX
#define FN_TAIL_EX 1.0f
#endif
#define FN_TAIL_SLOT (FN_THREADS * FN_MR * (FN_NO * 4 + 4))   // floats of one piece's partial: O, then (m_a, m_b, l_a, l_b) per thread

__device__ __forceinline__ void fn_tail_candidate(fn_u32 c, fn_u32& kmax, fn_u32& minp)
{
    kmax = c == 0 ? 1 : c < 7 ? 2 + (c - 1) / 2 : 4;
    minp = c == 0 ? 1 : c < 7 ? 4u << ((c - 1) % 2) : 16;
}

// Pieces of a query tile of `kt` key tiles when `rem` key tiles of work per SM are left as it starts, at most 1 + `left`.
__device__ __forceinline__ fn_u32 fn_tail_pieces(fn_u32 kt, float rem, fn_u32 kmax, fn_u32 minp, fn_u32 left)
{
    fn_u32 k = 1;
    if ((float)kt > rem)
    {
        k = min(kmax, (fn_u32)ceilf((float)kt / fmaxf(rem, 1.0f)));
        k = min(k, max(1u, kt / minp));
    }
    return min(k, 1 + left);
}

// Inclusive prefix sum over the lanes of a warp.
template <typename T>
__device__ __forceinline__ T fn_scan(T x, fn_u32 lane)
{
#pragma unroll
    for (fn_u32 off = 1; off < 32; off <<= 1)
    {
        const T y = __shfl_up_sync(0xffffffffu, x, off);
        x += lane >= off ? y : (T)0;
    }
    return x;
}

// One warp's view of the tail plan: lane l holds tile rows 2l and 2l + 1 of the grid order (row i = query tile nt - 1 - i).
struct FnTailRows
{
    fn_u32 kt[2];     // key tiles of the rows (0 past nt)
    float rem[2];     // work per slot left when the row starts (key tiles)
};

__device__ __forceinline__ FnTailRows fn_tail_rows(const FnParams& p, fn_u32 qT, fn_u32 nPast, fn_u32 nt, fn_u32 lane)
{
    FnTailRows r;
#pragma unroll
    for (fn_u32 e = 0; e < 2; e++)
    {
        const fn_u32 i = 2 * lane + e;
        r.kt[e] = 0;
        if (i < nt)
        {
            fn_u32 jf, je;
            fn_tile_keys(p, 0, qT, nPast, nt - 1 - i, jf, je);
            r.kt[e] = (je - jf + FN_BC - 1) / FN_BC;
        }
    }
    const fn_u32 incl = fn_scan(r.kt[0] + r.kt[1], lane), total = __shfl_sync(0xffffffffu, incl, 31);
    const fn_u32 before = incl - r.kt[0] - r.kt[1];
    r.rem[0] = (float)((total - before) * HQ) / (float)FN_SLOTS;
    r.rem[1] = (float)((total - before - r.kt[0]) * HQ) / (float)FN_SLOTS;
    return r;
}

// Makespan of candidate c in a fluid model of the block scheduler: block j of the grid order starts when the work before it, less half a
// block per slot still running, is spread over the FN_SLOTS slots (at 0 in the first wave); the latest finish of a row's last block.
// Plans with more than `cap` extra rows are not taken (3e38).
__device__ __forceinline__ float fn_tail_makespan(const FnTailRows& r, fn_u32 cap, fn_u32 c, fn_u32 lane)
{
    fn_u32 kmax, minp;
    fn_tail_candidate(c, kmax, minp);
    fn_u32 k[2], m[2];
    float w[2];
#pragma unroll
    for (fn_u32 e = 0; e < 2; e++)
    {
        k[e] = r.kt[e] > 0 ? fn_tail_pieces(r.kt[e], r.rem[e], kmax, minp, 3) : 0;
        w[e] = (float)r.kt[e] / (float)max(k[e], 1u) + FN_TAIL_C0 + (k[e] > 1 ? FN_TAIL_EX : 0.0f);
        m[e] = HQ * k[e];
    }
    const fn_u32 extra = fn_scan((k[0] > 1 ? k[0] - 1 : 0) + (k[1] > 1 ? k[1] - 1 : 0), lane);
    const fn_u32 jIncl = fn_scan(m[0] + m[1], lane);
    const float workIncl = fn_scan((float)m[0] * w[0] + (float)m[1] * w[1], lane);
    fn_u32 j = jIncl - m[0] - m[1];
    float work = workIncl - (float)m[0] * w[0] - (float)m[1] * w[1], span = 0.0f;
#pragma unroll
    for (fn_u32 e = 0; e < 2; e++)
    {
        if (m[e] > 0)
        {
            const float last = work + (float)(m[e] - 1) * w[e];
            const float start = j + m[e] - 1 < FN_SLOTS ? 0.0f : fmaxf(0.0f, (last - (float)FN_SLOTS * w[e] * 0.5f) / (float)FN_SLOTS);
            span = fmaxf(span, start + w[e]);
        }
        work += (float)m[e] * w[e];
        j += m[e];
    }
#pragma unroll
    for (fn_u32 off = 16; off > 0; off >>= 1)
    {
        span = fmaxf(span, __shfl_xor_sync(0xffffffffu, span, off));
    }
    return __shfl_sync(0xffffffffu, extra, 31) > cap ? 3.0e38f : span;
}
#endif

extern "C" __global__ void __launch_bounds__(FN_THREADS) attn_prefill_native(FnParams p)
{
    extern __shared__ __align__(128) unsigned char smem[];
    const fn_u32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const fn_u32 rowGroup = warp / FN_DS, part = warp % FN_DS;   // the warp's rows and its half of the head dimensions
    const fn_u32 g = lane >> 2, c4 = lane & 3;
#if FN_HG
    const fn_u32 h = blockIdx.x * FN_WARPS + warp, hk = blockIdx.x * FN_WARPS / (HQ / HKV);
#else
    const fn_u32 h = blockIdx.x, hk = h / (HQ / HKV);
#endif
    fn_u32 qT = p.T, qRow0 = 0, nPast;
    fn_u64 kvBase = 0;
#if MULTI_SEQ
    fn_u32 blk;
    {
        // Grid y enumerates the query tiles of all runs the kernel serves (runs of at least MIX_RUN rows), each run's longest tiles
        // first; the lowering sizes it ceil(T / FN_BR) + runs, a bound on that count, so the run count is the rest of grid y.
        const fn_u32 nRuns = gridDim.y - (p.T + FN_BR - 1) / FN_BR;
        const fn_u32 L = blockIdx.y;
        fn_u32 acc = 0, rows = 0;
        int found = -1;
        for (fn_u32 r0 = 0; r0 < nRuns; r0 += 32)
        {
            const fn_u32 r = r0 + lane;
            fn_u32 rr = r < nRuns ? (fn_u32)p.runs[r * 4 + 2] : 0;
#if MIX_RUN > 0
            rr = rr < MIX_RUN ? 0 : rr;
#endif
            const fn_u32 n = (rr + FN_BR - 1) / FN_BR;
            fn_u32 incl = n;
#pragma unroll
            for (fn_u32 off = 1; off < 32; off <<= 1)
            {
                const fn_u32 v = __shfl_up_sync(0xffffffffu, incl, off);
                incl += lane >= off ? v : 0;
            }

            const fn_u32 total = __shfl_sync(0xffffffffu, incl, 31);
            if (L < acc + total)
            {
                const fn_u32 first = __ffs(__ballot_sync(0xffffffffu, L < acc + incl)) - 1;
                const fn_u32 before = __shfl_sync(0xffffffffu, incl - n, first);
                rows = __shfl_sync(0xffffffffu, rr, first);
                const fn_u32 tiles = (rows + FN_BR - 1) / FN_BR;
                blk = tiles - 1 - (L - acc - before);   // longest query tiles first
                found = (int)(r0 + first);
                break;
            }

            acc += total;
        }

        if (found < 0)
        {
            return;
        }

        const int* run = p.runs + found * 4;
        qT = rows;
        qRow0 = (fn_u32)run[1];
        nPast = (fn_u32)run[3];
#if PAGED
        kvBase = (fn_u32)run[0];
#else
        kvBase = (fn_u64)(fn_u32)run[0] * SLOT_CTX * HKV;
#endif
    }
#elif FN_TAIL
    const fn_u32 nt = (qT + FN_BR - 1) / FN_BR, cap = gridDim.y - nt;
    if (blockIdx.y < nt)
    {
        // The plain grid's tile (most blocks keep it): its query rows into L1 while n_past and the plan are resolved.
        const fn_u32 t = (nt - 1 - blockIdx.y) * FN_BR + rowGroup * FN_WR + (lane >> 2);
#pragma unroll
        for (fn_u32 r = 0; r < FN_WR; r += 8)
        {
            const fn_u64 qe = (fn_u64)min(t + r, qT - 1) * QS0 + (fn_u64)h * QS1 + (lane & 3) * (D / 4);
#if FN_Q16
            const void* q = (const unsigned short*)p.q + qe;
#else
            const void* q = p.q + qe;
#endif
            asm volatile("prefetch.global.L1 [%0];\n" :: "l"(q));
        }
    }
    nPast = p.rt[RT_N_PAST];
    fn_u32 blk = 0, piece = 0, pieces = 1, slot0 = 0, splitRow = 0;   // slot0: first partial slot of the tile's pieces
    const bool plan = nt >= FN_TAIL_MIN_TILES && nt <= FN_TAIL_TILES;
    const FnTailRows rows = fn_tail_rows(p, qT, nPast, plan ? nt : 0, lane);
    // Rows no candidate splits come before the first one whose keys exceed the work left per slot (and can make two pieces of FN_TAIL_MINP
    // tiles): blocks before it keep the plain grid's tile without evaluating the plan (every warp finds the row itself, no barrier).
    const fn_u32 may0 = __ballot_sync(0xffffffffu, rows.kt[0] >= 2 * FN_TAIL_MINP && (float)rows.kt[0] > rows.rem[0]);
    const fn_u32 may1 = __ballot_sync(0xffffffffu, rows.kt[1] >= 2 * FN_TAIL_MINP && (float)rows.kt[1] > rows.rem[1]);
    const fn_u32 firstSplit = min(may0 ? 2 * (__ffs(may0) - 1) : nt, may1 ? 2 * (__ffs(may1) - 1) + 1 : nt);
    if (blockIdx.y < firstSplit)
    {
        if (blockIdx.y >= nt)
        {
            return;
        }
        blk = nt - 1 - blockIdx.y;
    }
    else
    {
        __shared__ float fnSpan[FN_TAIL_NC];
        __shared__ fn_u32 fnPick[5];
        if (plan)
        {
            for (fn_u32 c = warp; c < FN_TAIL_NC; c += FN_WARPS)
            {
                const float span = fn_tail_makespan(rows, cap, c, lane);
                if (lane == 0)
                {
                    fnSpan[c] = span;
                }
            }
        }
        __syncthreads();
        if (warp == 0)
        {
            fn_u32 best = 0;
            if (plan)
            {
                for (fn_u32 c = 1; c < FN_TAIL_NC; c++)
                {
                    best = fnSpan[c] < fnSpan[best] ? c : best;
                }
            }
            // The winner's rows: grid y in order, each query tile (longest first) taking as many rows as it has pieces.
            fn_u32 kmax, minp;
            fn_tail_candidate(best, kmax, minp);
            fn_u32 k[2];
#pragma unroll
            for (fn_u32 e = 0; e < 2; e++)
            {
                k[e] = rows.kt[e] == 0 ? 0 : best == 0 ? 1 : fn_tail_pieces(rows.kt[e], rows.rem[e], kmax, minp, 3);
            }
            if (!plan)
            {
                k[0] = 2 * lane < nt ? 1 : 0;
                k[1] = 2 * lane + 1 < nt ? 1 : 0;
            }
            const fn_u32 yIncl = fn_scan(k[0] + k[1], lane);
            const fn_u32 sIncl = fn_scan((k[0] > 1 ? k[0] : 0) + (k[1] > 1 ? k[1] : 0), lane);
            const fn_u32 rIncl = fn_scan((k[0] > 1 ? 1u : 0u) + (k[1] > 1 ? 1u : 0u), lane);
            fn_u32 y = yIncl - k[0] - k[1], sl = sIncl - (k[0] > 1 ? k[0] : 0) - (k[1] > 1 ? k[1] : 0), sr = rIncl - (k[0] > 1 ? 1u : 0u) - (k[1] > 1 ? 1u : 0u);
            if (lane == 0)
            {
                fnPick[0] = 0xffffffffu;
            }
            __syncwarp();
#pragma unroll
            for (fn_u32 e = 0; e < 2; e++)
            {
                if (k[e] > 0 && blockIdx.y >= y && blockIdx.y < y + k[e])
                {
                    fnPick[0] = nt - 1 - (2 * lane + e);
                    fnPick[1] = blockIdx.y - y;
                    fnPick[2] = k[e];
                    fnPick[3] = sl;
                    fnPick[4] = sr;
                }
                y += k[e];
                sl += k[e] > 1 ? k[e] : 0;
                sr += k[e] > 1 ? 1 : 0;
            }
        }
        __syncthreads();
        if (fnPick[0] == 0xffffffffu)
        {
            return;   // grid rows the plan leaves unused
        }
        blk = fnPick[0];
        piece = fnPick[1];
        pieces = fnPick[2];
        slot0 = fnPick[3];
        splitRow = fnPick[4];
    }
#else
    const fn_u32 blk = gridDim.y - 1 - blockIdx.y;   // longest query tiles first
    nPast = p.rt[RT_N_PAST];
    if (blk * FN_BR >= qT)
    {
        return;
    }
#endif
    const fn_u32 t0 = blk * FN_BR;
    fn_u32 jFirst, jEnd;
    fn_tile_keys(p, qRow0, qT, nPast, blk, jFirst, jEnd);
#if FN_TAIL
    // This piece's key tiles: [jFirst, jStop) of the tile's [jFirst, jEnd) (rows past jEnd are zero-filled as before).
    fn_u32 jStop = jEnd;
    if (pieces > 1)
    {
        const fn_u32 n = (jEnd - jFirst + FN_BC - 1) / FN_BC, first = jFirst;
        jFirst = first + n * piece / pieces * FN_BC;
        jStop = min(jEnd, first + n * (piece + 1) / pieces * FN_BC);
    }
#else
    const fn_u32 jStop = jEnd;
#endif

    const fn_u32 sbase = fn_smem(smem);
    fn_prologue(p, sbase, kvBase, hk, jFirst, jStop, jEnd, tid);
#if FN_F8REG
    // The first tile's values into value tile 0 (the loop's first barrier publishes them).
    asm volatile("cp.async.wait_group %0;\n" :: "n"(FN_STAGES - 2));
    __syncthreads();
    fn_convert(smem + FN_BC * FN_KRS, (unsigned short*)(smem + FN_TILE0), DV, FN_VB, tid);
    fn_u32 vbuf = 0;
#endif

    // This warp's rows: tw0 + 16 mr + g (a) and + 8 (b); Q · SCALE as A fragments (f8e4m3 keys hold k / k_scale, #1975: Q · SCALE · k_scale,
    // so the scores are those of k).
#if FN_KVF8 == 2 && !FN_Q16
    const float qScale = FN_SCALE * p.kvks;
#elif !FN_Q16
    const float qScale = FN_SCALE;
#endif
    const fn_u32 tw0 = t0 + (FN_HG ? 0 : rowGroup * FN_WR);
    fn_u32 qa[FN_MR][FN_ND][4];
#pragma unroll
    for (fn_u32 mr = 0; mr < FN_MR; mr++)
    {
        const fn_u32 ta = tw0 + mr * 16 + g, tb = ta + 8;
        const fn_u64 qea = (fn_u64)(qRow0 + min(ta, qT - 1)) * QS0 + (fn_u64)h * QS1;
        const fn_u64 qeb = (fn_u64)(qRow0 + min(tb, qT - 1)) * QS0 + (fn_u64)h * QS1;
#if FN_Q16
        const unsigned short* qha = (const unsigned short*)p.q + qea;
        const unsigned short* qhb = (const unsigned short*)p.q + qeb;
#else
        const float* qra = p.q + qea;
        const float* qrb = p.q + qeb;
#endif
#pragma unroll
        for (fn_u32 kc = 0; kc < FN_ND; kc++)
        {
#if FN_F8REG
            // FN_F8REG reads four key codes per lane (values 4 c4 .. 4 c4 + 3 of the K step): the step's k index 2 c4 + e is value
            // 4 c4 + e, k index 2 c4 + 8 + e value 4 c4 + 2 + e, for queries and keys alike (the block scale is common to all 32).
#if FN_F8V
            fn_u32 d = part * (D / FN_DS) + 32 * c4 + 4 * kc;   // FN_F8V: the lane's contiguous key dimensions
#else
            fn_u32 d = part * (D / FN_DS) + kc * 16 + 4 * c4;
#endif
            const fn_u32 hi = 2;
#else
            fn_u32 d = part * (D / FN_DS) + kc * 16 + 2 * c4;
            const fn_u32 hi = 8;
#endif
#if FN_Q16
            // Two f16 words of consecutive elements: the f16x2 fn_pack builds (lo = the first element).
            qa[mr][kc][0] = *(const fn_u32*)(qha + d);
            qa[mr][kc][1] = *(const fn_u32*)(qhb + d);
            qa[mr][kc][2] = *(const fn_u32*)(qha + d + hi);
            qa[mr][kc][3] = *(const fn_u32*)(qhb + d + hi);
#else
            float2 a0 = *(const float2*)(qra + d), a1 = *(const float2*)(qrb + d);
            float2 a2 = *(const float2*)(qra + d + hi), a3 = *(const float2*)(qrb + d + hi);
            qa[mr][kc][0] = fn_pack(a0.x * qScale, a0.y * qScale);
            qa[mr][kc][1] = fn_pack(a1.x * qScale, a1.y * qScale);
            qa[mr][kc][2] = fn_pack(a2.x * qScale, a2.y * qScale);
            qa[mr][kc][3] = fn_pack(a3.x * qScale, a3.y * qScale);
#endif
        }
    }

    // Ends of the warp's first and last rows, and the window / chunk starts of its first and last rows.
    fn_u32 warpEndMin = nPast + tw0 + 1, warpEndMax = nPast + tw0 + FN_WR;
    fn_u32 warpBegMax = 0, warpBegMin = 0;
#if WINDOW
    warpBegMax = warpEndMax > WINDOW ? warpEndMax - WINDOW : 0;
    warpBegMin = warpEndMin > WINDOW ? warpEndMin - WINDOW : 0;
#endif
#if CHUNK
    warpBegMax = max(warpBegMax, (warpEndMax - 1) / CHUNK * CHUNK);
    warpBegMin = max(warpBegMin, (warpEndMin - 1) / CHUNK * CHUNK);
#endif
#if LOOKAHEAD
    // The rows' limits reach past their own positions (the windows above still count back from them); look[] of the warp's rows.
    fn_u32 aheadA[FN_MR], aheadB[FN_MR];
#pragma unroll
    for (fn_u32 mr = 0; mr < FN_MR; mr++)
    {
        aheadA[mr] = (fn_u32)p.look[qRow0 + min(tw0 + mr * 16 + g, qT - 1)];
        aheadB[mr] = (fn_u32)p.look[qRow0 + min(tw0 + mr * 16 + g + 8, qT - 1)];
    }
    warpEndMin += (fn_u32)p.look[qRow0 + min(tw0, qT - 1)];
    warpEndMax += (fn_u32)p.look[qRow0 + min(tw0 + FN_WR, qT) - 1];
#if WINDOW && LOOK_BLOCK
    // With a window a row also sees the earlier rows of its block: its start is the lower of its window's and its block's (both
    // non-decreasing over the rows, so the warp's first and last rows bound them).
    fn_u32 backA[FN_MR], backB[FN_MR];
#pragma unroll
    for (fn_u32 mr = 0; mr < FN_MR; mr++)
    {
        backA[mr] = fn_look_back(p.look, qRow0 + min(tw0 + mr * 16 + g, qT - 1));
        backB[mr] = fn_look_back(p.look, qRow0 + min(tw0 + mr * 16 + g + 8, qT - 1));
    }
    {
        const fn_u32 first = min(tw0, qT - 1), last = min(tw0 + FN_WR, qT) - 1;
        warpBegMin = min(warpBegMin, nPast + first - fn_look_back(p.look, qRow0 + first));
        warpBegMax = min(warpBegMax, nPast + last - fn_look_back(p.look, qRow0 + last));
    }
#endif
#endif
    const bool warpLive = tw0 < qT;

    float o[FN_MR][FN_NO][4];
    float m[FN_MR][2], l[FN_MR][2];
    // The key loop: O, m and l of the warp's rows over the block's key tiles. FN_PV16: pass 0 (pvShift 0, pvScale 1) sums P · V in unscaled
    // f16 chunks, pass 1 (a chunk of pass 0 overflowed) with the chunks' probabilities times 2^-FN_PVSH. Two inlined copies: a jump back
    // into one copy cost ~1.5 % (RTX 4090, 8,192 rows; the loop state stayed live across the jump, 175 -> 221 registers).
    auto keyLoop = [&](const float pvShift, const float pvScale)
    {
#pragma unroll
        for (fn_u32 mr = 0; mr < FN_MR; mr++)
        {
#pragma unroll
            for (fn_u32 i = 0; i < FN_NO; i++)
            {
                o[mr][i][0] = o[mr][i][1] = o[mr][i][2] = o[mr][i][3] = 0.0f;
            }
            m[mr][0] = m[mr][1] = FN_NEG;
            l[mr][0] = l[mr][1] = 0.0f;
        }

        fn_u32 stage = 0;
        for (fn_u32 j0 = jFirst; j0 < jStop; j0 += FN_BC)
        {
            // Tile j0 complete (the FN_STAGES - 2 later tiles may still be in flight; FN_F8REG: tile j0 + FN_BC too, whose values this
            // iteration converts); the slot of the previous tile, which every warp has finished reading, takes the tile FN_STAGES - 1 ahead.
#if FN_F8REG
            asm volatile("cp.async.wait_group %0;\n" :: "n"(FN_STAGES - 3));
#else
            asm volatile("cp.async.wait_group %0;\n" :: "n"(FN_STAGES - 2));
#endif
            __syncthreads();
            const fn_u32 ahead = j0 + (FN_STAGES - 1) * FN_BC;
            if (ahead < jStop)
            {
                fn_load(p, sbase + ((stage + FN_STAGES - 1) % FN_STAGES) * FN_RSTAGE, kvBase, hk, ahead, jEnd, tid);
            }
            asm volatile("cp.async.commit_group;\n" ::);
#if FN_F8REG
            // The next tile's values into the other value tile (every warp takes part, also those that skip the tile).
            if (j0 + FN_BC < jStop)
            {
                fn_convert(smem + ((stage + 1) % FN_STAGES) * FN_RSTAGE + FN_BC * FN_KRS, (unsigned short*)(smem + FN_TILE0) + (vbuf ^ 1) * FN_VT, DV,
                           FN_VB, tid);
            }
#elif FN_RAW
            // Tile j0's raw rows into the f16 tile (every warp takes part, also those that skip the tile).
            {
                const unsigned char* raw = smem + stage * FN_RSTAGE;
                unsigned short* tile = (unsigned short*)(smem + FN_TILE0);
                fn_convert(raw, tile, D, FN_RB, tid);
                fn_convert(raw + FN_BC * FN_RB, tile + FN_KT, DV, FN_VB, tid);
            }
            __syncthreads();
#endif

            // Tiles none of the warp's rows sees: past the last row's end, or before the first row's window / chunk.
            if (!warpLive || j0 >= warpEndMax || j0 + FN_BC <= warpBegMin)
            {
                stage = (stage + 1) % FN_STAGES;
#if FN_F8REG
                vbuf ^= 1;
#endif
                continue;
            }

#if FN_F8REG
            const fn_u32 vbase = sbase + FN_TILE0 + vbuf * FN_VT * 2;
#else
#if FN_RAW
            const fn_u32 kbase = sbase + FN_TILE0;
#else
            const fn_u32 kbase = sbase + stage * FN_STAGE * 2;
#endif
            const fn_u32 vbase = kbase + FN_KT * 2;
#endif
            float s[FN_MR][FN_NB][4];
#pragma unroll
            for (fn_u32 mr = 0; mr < FN_MR; mr++)
            {
#pragma unroll
                for (fn_u32 i = 0; i < FN_NB; i++)
                {
                    s[mr][i][0] = s[mr][i][1] = s[mr][i][2] = s[mr][i][3] = 0.0f;
                }
            }
#if FN_F8REG
            // S = Q · Kᵀ from the raw key rows: fragment nb's B operand is key nb * 8 + g, values 4 c4, 4 c4 + 1 (b0) and 4 c4 + 2, + 3 (b1)
            // of each 16-value K step (one 32-bit load; the query fragments take the same order); its accumulators are keys nb * 8 + 2 c4
            // (e = 0, 2) and + 1 (e = 1, 3), which take their block scales.
            {
                const unsigned char* kraw = smem + stage * FN_RSTAGE;
#pragma unroll
                for (fn_u32 nb = 0; nb < FN_NB; nb++)
                {
#if FN_F8V
                    {
                        // FN_F8V: the lane's 32 codes of key nb * 8 + g in two 16-byte loads; word kc holds step kc's four.
                        const uint4* kv = (const uint4*)(kraw + (nb * 8 + g) * FN_KRS + part * (D / FN_DS) + 32 * c4);
                        const uint4 w0 = kv[0], w1 = kv[1];
                        const fn_u32 x[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                        for (fn_u32 kc = 0; kc < 8; kc++)
                        {
                            const fn_u32 b0 = fn_e4m3x2<0>(x[kc]), b1 = fn_e4m3x2<1>(x[kc]);
#pragma unroll
                            for (fn_u32 mr = 0; mr < FN_MR; mr++)
                            {
                                fn_mma(s[mr][nb], qa[mr][kc], b0, b1);
                            }
                        }
                        continue;
                    }
#endif
                    const unsigned char* krow = kraw + (nb * 8 + g) * FN_KRS + FN_QSB + 4 * c4;
                    const unsigned char* srow = kraw + (nb * 8 + 2 * c4) * FN_KRS;
#pragma unroll
                    for (fn_u32 kb = 0; kb < FN_ND / 2; kb++)
                    {
                        const fn_u32 blk = part * (D / FN_DS / 32) + kb;
#if FN_KVF8 == 2 && FN_F8CVT
                        // f8e4m3 (#1956): the codes are the values (no scale), so the MMAs accumulate into the scores directly.
                        (void)srow;
#pragma unroll
                        for (fn_u32 half = 0; half < 2; half++)
                        {
                            const fn_u32 x = *(const fn_u32*)(krow + blk * FN_QBB + half * 16);
                            const fn_u32 b0 = fn_e4m3x2<0>(x), b1 = fn_e4m3x2<1>(x);
#pragma unroll
                            for (fn_u32 mr = 0; mr < FN_MR; mr++)
                            {
                                fn_mma(s[mr][nb], qa[mr][kb * 2 + half], b0, b1);
                            }
                        }
#else
                        float t[FN_MR][4];
#pragma unroll
                        for (fn_u32 mr = 0; mr < FN_MR; mr++)
                        {
                            t[mr][0] = t[mr][1] = t[mr][2] = t[mr][3] = 0.0f;
                        }
#pragma unroll
                        for (fn_u32 half = 0; half < 2; half++)
                        {
                            const fn_u32 x = *(const fn_u32*)(krow + blk * FN_QBB + half * 16);
                            const fn_u32 b0 = fn_e4m3x2<0>(x), b1 = fn_e4m3x2<1>(x);
#pragma unroll
                            for (fn_u32 mr = 0; mr < FN_MR; mr++)
                            {
                                fn_mma(t[mr], qa[mr][kb * 2 + half], b0, b1);
                            }
                        }
#if FN_KVF8 == 2
                        const float d0 = FN_F8K, d1 = FN_F8K;
                        (void)srow;
#else
                        const float d0 = *(const float*)(srow + blk * FN_QBB) * FN_F8K, d1 = *(const float*)(srow + FN_KRS + blk * FN_QBB) * FN_F8K;
#endif
#pragma unroll
                        for (fn_u32 mr = 0; mr < FN_MR; mr++)
                        {
                            s[mr][nb][0] = fmaf(d0, t[mr][0], s[mr][nb][0]);
                            s[mr][nb][1] = fmaf(d1, t[mr][1], s[mr][nb][1]);
                            s[mr][nb][2] = fmaf(d0, t[mr][2], s[mr][nb][2]);
                            s[mr][nb][3] = fmaf(d1, t[mr][3], s[mr][nb][3]);
                        }
#endif
                    }
                }
            }
#else
            // S = Q · Kᵀ: matrices of ldmatrix.x4 m = lane / 8: keys nb * 16 + (m / 2) * 8 + lane % 8, chunk kc * 2 + m % 2.
#pragma unroll
            for (fn_u32 nb = 0; nb < FN_KK; nb++)
            {
                const fn_u32 r = nb * 16 + ((lane >> 4) << 3) + (lane & 7);
#pragma unroll
                for (fn_u32 kc = 0; kc < FN_ND; kc++)
                {
                    const fn_u32 ch = part * (D / FN_DS / 8) + kc * 2 + ((lane >> 3) & 1);
                    fn_u32 b0, b1, b2, b3;
                    fn_ldsm4(kbase + (r * D + ((ch ^ (r & 7)) * 8)) * 2, b0, b1, b2, b3);
#pragma unroll
                    for (fn_u32 mr = 0; mr < FN_MR; mr++)
                    {
                        fn_mma(s[mr][2 * nb], qa[mr][kc], b0, b1);
                        fn_mma(s[mr][2 * nb + 1], qa[mr][kc], b2, b3);
                    }
                }
            }
#endif

#if FN_DS == 2
            // The pair's partial scores: this warp's into its slot of the tile's buffer, then the partner's added (a + b alike in both).
            {
                float* xch = (float*)(smem + FN_XCH0);
                float* mine = xch + warp * (FN_MR * FN_NB * 4 * 32);
                const float* other = xch + (warp ^ 1) * (FN_MR * FN_NB * 4 * 32);
#pragma unroll
                for (fn_u32 mr = 0; mr < FN_MR; mr++)
                {
#pragma unroll
                    for (fn_u32 i = 0; i < FN_NB; i++)
                    {
#pragma unroll
                        for (fn_u32 e = 0; e < 4; e++)
                        {
                            mine[((mr * FN_NB + i) * 4 + e) * 32 + lane] = s[mr][i][e];
                        }
                    }
                }
                asm volatile("bar.sync %0, 64;\n" :: "r"(1 + rowGroup));
#pragma unroll
                for (fn_u32 mr = 0; mr < FN_MR; mr++)
                {
#pragma unroll
                    for (fn_u32 i = 0; i < FN_NB; i++)
                    {
#pragma unroll
                        for (fn_u32 e = 0; e < 4; e++)
                        {
                            const float x = other[((mr * FN_NB + i) * 4 + e) * 32 + lane];
                            s[mr][i][e] = part == 0 ? s[mr][i][e] + x : x + s[mr][i][e];
                        }
                    }
                }
            }
#endif

            fn_u32 pf[FN_MR][FN_KK][4];   // probabilities as A fragments of P · V (16 keys per K step)
            const bool masked = j0 + FN_BC > warpEndMin || j0 < warpBegMax;
#pragma unroll
            for (fn_u32 mr = 0; mr < FN_MR; mr++)
            {
#if HAS_SOFTCAP
#pragma unroll
                for (fn_u32 i = 0; i < FN_NB; i++)
                {
#pragma unroll
                    for (fn_u32 e = 0; e < 4; e++)
                    {
                        s[mr][i][e] = FN_SOFTCAP * tanhf(s[mr][i][e] * (1.0f / FN_SOFTCAP));
                    }
                }
#endif
                // Mask on tiles that cross a row's limits [beg, end).
                if (masked)
                {
                    fn_u32 endA = nPast + tw0 + mr * 16 + g + 1, endB = endA + 8;
                    fn_u32 begA = 0, begB = 0;
#if WINDOW
                    begA = endA > WINDOW ? endA - WINDOW : 0;
                    begB = endB > WINDOW ? endB - WINDOW : 0;
#endif
#if CHUNK
                    begA = max(begA, (endA - 1) / CHUNK * CHUNK);
                    begB = max(begB, (endB - 1) / CHUNK * CHUNK);
#endif
#if LOOKAHEAD
#if WINDOW && LOOK_BLOCK
                    begA = min(begA, endA - 1 - backA[mr]);
                    begB = min(begB, endB - 1 - backB[mr]);
#endif
                    endA += aheadA[mr];
                    endB += aheadB[mr];
#endif
#pragma unroll
                    for (fn_u32 i = 0; i < FN_NB; i++)
                    {
#pragma unroll
                        for (fn_u32 e = 0; e < 2; e++)
                        {
                            fn_u32 j = j0 + i * 8 + 2 * c4 + e;
                            if (j >= endA || j < begA)
                            {
                                s[mr][i][e] = FN_NEG;
                            }
                            if (j >= endB || j < begB)
                            {
                                s[mr][i][2 + e] = FN_NEG;
                            }
                        }
                    }
                }

                // Online softmax of rows a and b (the four lanes of a row hold its FN_BC scores).
                float xa = s[mr][0][0], xb = s[mr][0][2];
#pragma unroll
                for (fn_u32 i = 0; i < FN_NB; i++)
                {
                    xa = fmaxf(xa, fmaxf(s[mr][i][0], s[mr][i][1]));
                    xb = fmaxf(xb, fmaxf(s[mr][i][2], s[mr][i][3]));
                }
                xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, 1));
                xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, 2));
                xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, 1));
                xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, 2));
                const float nA = fmaxf(m[mr][0], xa), nB = fmaxf(m[mr][1], xb);
                const float corrA = fn_exp2((m[mr][0] - nA) * FN_L2E), corrB = fn_exp2((m[mr][1] - nB) * FN_L2E);
                m[mr][0] = nA;
                m[mr][1] = nB;
                // A row without a visible key so far keeps the sentinel maximum: its masked scores must still give 0.
#if FN_PV16
                const float sa = nA == FN_NEG ? 0.0f : nA * FN_L2E + pvShift, sb = nB == FN_NEG ? 0.0f : nB * FN_L2E + pvShift;
#else
                const float sa = nA == FN_NEG ? 0.0f : nA * FN_L2E, sb = nB == FN_NEG ? 0.0f : nB * FN_L2E;
#endif
                float pa = 0.0f, pb = 0.0f;
#pragma unroll
                for (fn_u32 i = 0; i < FN_NB; i++)
                {
                    float p0 = fn_exp2(s[mr][i][0] * FN_L2E - sa);
                    float p1 = fn_exp2(s[mr][i][1] * FN_L2E - sa);
                    float p2 = fn_exp2(s[mr][i][2] * FN_L2E - sb);
                    float p3 = fn_exp2(s[mr][i][3] * FN_L2E - sb);
                    pa += p0 + p1;
                    pb += p2 + p3;
                    pf[mr][i / 2][(i & 1) * 2] = fn_pack(p0, p1);
                    pf[mr][i / 2][(i & 1) * 2 + 1] = fn_pack(p2, p3);
                }
#if FN_PV16
                l[mr][0] = l[mr][0] * corrA + pa * pvScale;
                l[mr][1] = l[mr][1] * corrB + pb * pvScale;
#else
                l[mr][0] = l[mr][0] * corrA + pa;
                l[mr][1] = l[mr][1] * corrB + pb;
#endif
                // Most tiles raise no row maximum of the warp: their factors are exactly 1 (ex2(0)), and the products are skipped.
                if (__any_sync(0xffffffffu, corrA != 1.0f || corrB != 1.0f))
                {
#pragma unroll
                    for (fn_u32 i = 0; i < FN_NO; i++)
                    {
                        o[mr][i][0] *= corrA;
                        o[mr][i][1] *= corrA;
                        o[mr][i][2] *= corrB;
                        o[mr][i][3] *= corrB;
                    }
                }
            }

            // O += P · V: ldmatrix.x4.trans matrices m = lane / 8: keys kk * 16 + (m % 2) * 8 + lane % 8, chunk dn * 2 + m / 2.
#if FN_PV16
            // FN_PV16: each output fragment sums FN_PV16 consecutive 16-key steps in an f16 accumulator (zeroed per chunk), then adds the
            // chunk (times pvScale, pass 1) to its f32 accumulators.
#pragma unroll
            for (fn_u32 dn = 0; dn < DV / FN_DS / 16; dn++)
            {
                const fn_u32 ch = part * (DV / FN_DS / 8) + dn * 2 + (lane >> 4);
#pragma unroll
                for (fn_u32 k0 = 0; k0 < FN_KK; k0 += FN_PVC)
                {
                    fn_u32 hc[FN_MR][2][2];
#pragma unroll
                    for (fn_u32 mr = 0; mr < FN_MR; mr++)
                    {
                        hc[mr][0][0] = hc[mr][0][1] = hc[mr][1][0] = hc[mr][1][1] = 0u;
                    }
#pragma unroll
                    for (fn_u32 kk = k0; kk < k0 + FN_PVC; kk++)
                    {
                        const fn_u32 r = kk * 16 + (((lane >> 3) & 1) << 3) + (lane & 7);
                        fn_u32 b0, b1, b2, b3;
                        fn_ldsm4t(vbase + (r * DV + ((ch ^ (r & 7)) * 8)) * 2, b0, b1, b2, b3);
#pragma unroll
                        for (fn_u32 mr = 0; mr < FN_MR; mr++)
                        {
                            fn_mma16(hc[mr][0], pf[mr][kk], b0, b1);
                            fn_mma16(hc[mr][1], pf[mr][kk], b2, b3);
                        }
                    }
#pragma unroll
                    for (fn_u32 mr = 0; mr < FN_MR; mr++)
                    {
#pragma unroll
                        for (fn_u32 e = 0; e < 2; e++)
                        {
                            float x0, x1, y0, y1;
                            fn_unpack(hc[mr][e][0], x0, x1);
                            fn_unpack(hc[mr][e][1], y0, y1);
                            o[mr][2 * dn + e][0] = fmaf(x0, pvScale, o[mr][2 * dn + e][0]);
                            o[mr][2 * dn + e][1] = fmaf(x1, pvScale, o[mr][2 * dn + e][1]);
                            o[mr][2 * dn + e][2] = fmaf(y0, pvScale, o[mr][2 * dn + e][2]);
                            o[mr][2 * dn + e][3] = fmaf(y1, pvScale, o[mr][2 * dn + e][3]);
                        }
                    }
                }
            }
#else
#pragma unroll
            for (fn_u32 kk = 0; kk < FN_KK; kk++)
            {
                const fn_u32 r = kk * 16 + (((lane >> 3) & 1) << 3) + (lane & 7);
#pragma unroll
                for (fn_u32 dn = 0; dn < DV / FN_DS / 16; dn++)
                {
                    const fn_u32 ch = part * (DV / FN_DS / 8) + dn * 2 + (lane >> 4);
                    fn_u32 b0, b1, b2, b3;
                    fn_ldsm4t(vbase + (r * DV + ((ch ^ (r & 7)) * 8)) * 2, b0, b1, b2, b3);
#pragma unroll
                    for (fn_u32 mr = 0; mr < FN_MR; mr++)
                    {
                        fn_mma(o[mr][2 * dn], pf[mr][kk], b0, b1);
                        fn_mma(o[mr][2 * dn + 1], pf[mr][kk], b2, b3);
                    }
                }
            }
#endif
            stage = (stage + 1) % FN_STAGES;
#if FN_F8REG
            vbuf ^= 1;
#endif
        }
        asm volatile("cp.async.wait_group 0;\n" ::);
    };
    keyLoop(0.0f, 1.0f);
#if FN_PV16
    // An f16 chunk that overflowed left inf or NaN in the accumulators (the rescaling keeps them non-finite): the block reads its key tiles
    // again with scaled chunks (pass 1, see FN_PV16). Every warp has read the last tile once all have passed the barrier.
    {
        fn_u32 bad = 0u;
#pragma unroll
        for (fn_u32 mr = 0; mr < FN_MR; mr++)
        {
#pragma unroll
            for (fn_u32 i = 0; i < FN_NO; i++)
            {
#pragma unroll
                for (fn_u32 e = 0; e < 4; e++)
                {
                    bad |= (__float_as_uint(o[mr][i][e]) & 0x7F800000u) == 0x7F800000u ? 1u : 0u;
                }
            }
        }
        if (__syncthreads_or((int)bad))
        {
            fn_prologue(p, sbase, kvBase, hk, jFirst, jStop, jEnd, tid);
#if FN_F8REG
            asm volatile("cp.async.wait_group %0;\n" :: "n"(FN_STAGES - 2));
            __syncthreads();
            fn_convert(smem + FN_BC * FN_KRS, (unsigned short*)(smem + FN_TILE0), DV, FN_VB, tid);
            vbuf = 0;
#endif
            keyLoop((float)FN_PVSH, (float)(1u << FN_PVSH));
        }
    }
#endif
#if FN_KVF8 == 2
    // f8e4m3 values hold v / v_scale (#1975): O times v_scale before any epilogue or partial (m and l are unchanged).
#pragma unroll
    for (fn_u32 mr = 0; mr < FN_MR; mr++)
    {
#pragma unroll
        for (fn_u32 i = 0; i < FN_NO; i++)
        {
#pragma unroll
            for (fn_u32 e = 0; e < 4; e++)
            {
                o[mr][i][e] *= p.kvvs;
            }
        }
    }
#endif

#if FN_TAIL
    if (pieces > 1)
    {
        // Split tile: publish this piece's partial (O unnormalized, row maxima, this lane's partial sums), count the arrival; the
        // last piece merges all of them in piece order (the result does not depend on which piece finished last) and writes O.
        float* part = p.part + (fn_u64)((slot0 + piece) * gridDim.x + blockIdx.x) * FN_TAIL_SLOT;
#pragma unroll
        for (fn_u32 mr = 0; mr < FN_MR; mr++)
        {
#pragma unroll
            for (fn_u32 i = 0; i < FN_NO; i++)
            {
                __stcg((float4*)part + (mr * FN_NO + i) * FN_THREADS + tid, make_float4(o[mr][i][0], o[mr][i][1], o[mr][i][2], o[mr][i][3]));
            }
            __stcg((float4*)part + (FN_MR * FN_NO + mr) * FN_THREADS + tid, make_float4(m[mr][0], m[mr][1], l[mr][0], l[mr][1]));
        }
        __threadfence();
        __syncthreads();
        __shared__ fn_u32 fnLast;
        if (tid == 0)
        {
            fn_u32* counter = p.arrivals + splitRow * gridDim.x + blockIdx.x;
            const fn_u32 before = atomicAdd(counter, 1u);
            fnLast = before == pieces - 1 ? 1u : 0u;
            if (before == pieces - 1)
            {
                atomicExch(counter, 0u);   // every launch leaves the counters zero
            }
        }
        __syncthreads();
        if (fnLast == 0)
        {
            return;
        }
        __threadfence();
        const float* parts = p.part + (fn_u64)(slot0 * gridDim.x + blockIdx.x) * FN_TAIL_SLOT;
#pragma unroll
        for (fn_u32 mr = 0; mr < FN_MR; mr++)
        {
            float4 ml[4];
            float mA = FN_NEG, mB = FN_NEG;
            for (fn_u32 q = 0; q < pieces; q++)
            {
                const float4 x = __ldcg((const float4*)(parts + (fn_u64)q * gridDim.x * FN_TAIL_SLOT) + (FN_MR * FN_NO + mr) * FN_THREADS + tid);
                if (q < 4)
                {
                    ml[q] = x;
                }
                mA = fmaxf(mA, x.x);
                mB = fmaxf(mB, x.y);
            }
            float lA = 0.0f, lB = 0.0f;
#pragma unroll
            for (fn_u32 i = 0; i < FN_NO; i++)
            {
                o[mr][i][0] = o[mr][i][1] = o[mr][i][2] = o[mr][i][3] = 0.0f;
            }
            for (fn_u32 q = 0; q < pieces && q < 4; q++)
            {
                const float* pq = parts + (fn_u64)q * gridDim.x * FN_TAIL_SLOT;
                const float fA = fn_exp2((ml[q].x - mA) * FN_L2E), fB = fn_exp2((ml[q].y - mB) * FN_L2E);
                lA += ml[q].z * fA;
                lB += ml[q].w * fB;
#pragma unroll
                for (fn_u32 i = 0; i < FN_NO; i++)
                {
                    const float4 x = __ldcg((const float4*)pq + (mr * FN_NO + i) * FN_THREADS + tid);
                    o[mr][i][0] += x.x * fA;
                    o[mr][i][1] += x.y * fA;
                    o[mr][i][2] += x.z * fB;
                    o[mr][i][3] += x.w * fB;
                }
            }
            m[mr][0] = mA;
            m[mr][1] = mB;
            l[mr][0] = lA;
            l[mr][1] = lB;
        }
    }
#endif

#if FN_F4OUT
    // The FP4 rows (see FN_F4OUT): normalize the accumulators in place, then in phases over the lane's FN_MR x 2 rows and their FN_NO / 2
    // groups each: the quads' group maxima, both candidates' codes and errors, the quads' choices, the stores. Rows past the pass take part
    // in the shuffles but store nothing.
#pragma unroll
    for (fn_u32 mr = 0; mr < FN_MR; mr++)
    {
        float lA = l[mr][0], lB = l[mr][1];
        lA += __shfl_xor_sync(0xffffffffu, lA, 1);
        lA += __shfl_xor_sync(0xffffffffu, lA, 2);
        lB += __shfl_xor_sync(0xffffffffu, lB, 1);
        lB += __shfl_xor_sync(0xffffffffu, lB, 2);
        float fA = 1.0f, fB = 1.0f;
#if HAS_SINKS
        {
            const float sk = p.sinks[h], mA = m[mr][0], mB = m[mr][1];
            const float xA = fmaxf(mA, sk), xB = fmaxf(mB, sk);
            fA = __expf(mA - xA);
            fB = __expf(mB - xB);
            lA = lA * fA + __expf(sk - xA);
            lB = lB * fB + __expf(sk - xB);
        }
#endif
        fA = lA > 0.0f ? fA / lA : 0.0f;
        fB = lB > 0.0f ? fB / lB : 0.0f;
#pragma unroll
        for (fn_u32 i = 0; i < FN_NO; i++)
        {
            o[mr][i][0] *= fA;
            o[mr][i][1] *= fA;
            o[mr][i][2] *= fB;
            o[mr][i][3] *= fB;
        }
    }

    // Item q = (mr, row half e, group m): values a0, a1 = o[mr][2m][2e], [2e + 1] and b0, b1 = o[mr][2m + 1][2e], [2e + 1].
    constexpr int FN_QG = FN_NO / 2, FN_QI = FN_MR * 2 * FN_QG;
    float qm[FN_QI], qd[FN_QI];
    fn_u32 qc[FN_QI];
#pragma unroll
    for (int q = 0; q < FN_QI; q++)
    {
        const int mr = q / (2 * FN_QG), e = (q / FN_QG) % 2, mg = q % FN_QG;
        const float a0 = o[mr][2 * mg][2 * e], a1 = o[mr][2 * mg][2 * e + 1], b0 = o[mr][2 * mg + 1][2 * e], b1 = o[mr][2 * mg + 1][2 * e + 1];
        qm[q] = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(b0), fabsf(b1)));
    }
#pragma unroll
    for (int x = 1; x <= 2; x <<= 1)
    {
#pragma unroll
        for (int q = 0; q < FN_QI; q++)
        {
            qm[q] = fmaxf(qm[q], __shfl_xor_sync(0xffffffffu, qm[q], x));
        }
    }
    // Both candidates in one pass (gemm_fp4_native.cu's F4_QOUT): the values in units of amax / 6 and amax / 4, their codes and squared
    // errors in those units (s6, s4); amax / 4 has the smaller error when 9 s4 < 4 s6, so the quad sums 4 s6 - 9 s4 and takes amax / 4 when
    // it is positive. qc: the amax / 6 codes in the low 16 bits, the amax / 4 codes in the high 16.
#pragma unroll
    for (int q = 0; q < FN_QI; q++)
    {
        const int mr = q / (2 * FN_QG), e = (q / FN_QG) % 2, mg = q % FN_QG;
        const float a0 = o[mr][2 * mg][2 * e], a1 = o[mr][2 * mg][2 * e + 1], b0 = o[mr][2 * mg + 1][2 * e], b1 = o[mr][2 * mg + 1][2 * e + 1];
        const float ra = qm[q] > 0.0f ? __frcp_rn(qm[q]) : 0.0f;
        const float i6 = __fmul_rn(ra, 6.0f), i4 = __fmul_rn(ra, 4.0f);
        fn_u32 c6, c4;
        qd[q] = fn_qerr(a0, b0, a1, b1, i6, i4, c6, c4);
        qc[q] = c6 | (c4 << 16);
    }
#pragma unroll
    for (int x = 1; x <= 2; x <<= 1)
    {
#pragma unroll
        for (int q = 0; q < FN_QI; q++)
        {
            qd[q] += __shfl_xor_sync(0xffffffffu, qd[q], x);
        }
    }
    // Stores: lane c4 writes the FN_QG / 4 consecutive groups c4 * FN_QG / 4 .. of each of its rows whole (codes and scales; full sectors
    // instead of 2- and 4-byte pieces, 46.1 -> 43.x us per Qwen3-8B layer at 2,048 rows). Its quad's code bytes 2 j, 2 j + 1 of those groups
    // are with lane j: word w of target lane L packs the 16-bit pieces of groups L * FN_QG / 4 + 2 w and + 2 w + 1, and a 4 x 4 transpose
    // over the quad (two rounds of xor shuffles, two words each) brings each lane its targets' words. All lanes of a quad hold every
    // group's maximum and choice.
    constexpr int FN_QG4 = FN_QG / 4, FN_QW = (FN_QG4 + 1) / 2;
    unsigned char* qbase = (unsigned char*)p.o;
    const fn_u32 g0 = (h * DV + part * (DV / FN_DS)) / 16 + c4 * FN_QG4;   // the lane's first group of the row
#pragma unroll
    for (int r = 0; r < FN_MR * 2; r++)
    {
        fn_u32 piece[FN_QG];
#pragma unroll
        for (int mg = 0; mg < FN_QG; mg++)
        {
            const int q = r * FN_QG + mg;
            piece[mg] = qd[q] > 0.0f ? qc[q] >> 16 : qc[q] & 0xFFFFu;
        }
        fn_u32 w[FN_QW][4];   // [word][target lane], then [word][source lane]
#pragma unroll
        for (int x = 0; x < FN_QW; x++)
        {
#pragma unroll
            for (int L = 0; L < 4; L++)
            {
                const int m = L * FN_QG4 + 2 * x;
                w[x][L] = piece[m] | (2 * x + 1 < FN_QG4 ? piece[m + 1] << 16 : 0u);
            }
#pragma unroll
            for (int b = 1; b <= 2; b <<= 1)
            {
#pragma unroll
                for (int i = 0; i < 4; i++)
                {
                    if ((i & b) == 0)
                    {
                        const bool upper = (c4 & b) != 0;
                        const fn_u32 r2 = __shfl_xor_sync(0xffffffffu, upper ? w[x][i] : w[x][i | b], b);
                        if (upper)
                        {
                            w[x][i] = r2;
                        }
                        else
                        {
                            w[x][i | b] = r2;
                        }
                    }
                }
            }
        }

        const int mr = r / 2, e = r % 2;
        // Rows past the batch store nothing: predicated stores at the last row, no per-lane branch around the outputs (fn_st2, #1636).
        const fn_u32 t = tw0 + mr * 16 + g + e * 8;
        const bool live = t < qT;
        {
            const fn_u32 row = qRow0 + (live ? t : qT - 1);
            unsigned char* qr = qbase + (fn_u64)(row / 128) * FN_QGB + (fn_u64)(row % 128) * (FN_QK / 2) + g0 * 8;
            float* sr = p.ys + (fn_u64)row * (FN_QK / 16) + g0;
            fn_u32 bytes[FN_QG4 * 2];
            float sc[FN_QG4];
#pragma unroll
            for (int s4 = 0; s4 < FN_QG4; s4++)
            {
                const int sh = (s4 % 2) * 16, x = s4 / 2;
                bytes[2 * s4] = ((w[x][0] >> sh) & 0xFFFFu) | (((w[x][1] >> sh) & 0xFFFFu) << 16);
                bytes[2 * s4 + 1] = ((w[x][2] >> sh) & 0xFFFFu) | (((w[x][3] >> sh) & 0xFFFFu) << 16);
                sc[s4] = 0.0f;
            }
            // The lane's groups' scales (selected with static indices: c4 is not known at compile time).
#pragma unroll
            for (int mg = 0; mg < FN_QG; mg++)
            {
                const int q = r * FN_QG + mg;
                const float v = __fmul_rn(qm[q], qd[q] > 0.0f ? 0.25f : (1.0f / 6.0f));
                sc[mg % FN_QG4] = (fn_u32)(mg / FN_QG4) == c4 ? v : sc[mg % FN_QG4];
            }
            if (FN_QG4 == 1)
            {
                fn_stw2(qr, bytes[0], bytes[1], live);
                fn_st1(sr, sc[0], live);
            }
            else
            {
#pragma unroll
                for (int s4 = 0; s4 < FN_QG4; s4 += 2)
                {
                    fn_stw4(qr + s4 * 8, bytes[2 * s4], bytes[2 * s4 + 1], bytes[2 * s4 + 2], bytes[2 * s4 + 3], live);
                    fn_st2(sr + s4, sc[s4], sc[s4 + 1], live);
                }
            }
        }
    }
#else
#pragma unroll
    for (fn_u32 mr = 0; mr < FN_MR; mr++)
    {
        float lA = l[mr][0], lB = l[mr][1];
        lA += __shfl_xor_sync(0xffffffffu, lA, 1);
        lA += __shfl_xor_sync(0xffffffffu, lA, 2);
        lB += __shfl_xor_sync(0xffffffffu, lB, 1);
        lB += __shfl_xor_sync(0xffffffffu, lB, 2);
        float fA = 1.0f, fB = 1.0f;
#if HAS_SINKS
        {
            const float sk = p.sinks[h], mA = m[mr][0], mB = m[mr][1];
            const float xA = fmaxf(mA, sk), xB = fmaxf(mB, sk);
            fA = __expf(mA - xA);
            fB = __expf(mB - xB);
            lA = lA * fA + __expf(sk - xA);
            lB = lB * fB + __expf(sk - xB);
        }
#endif
        fA = lA > 0.0f ? fA / lA : 0.0f;
        fB = lB > 0.0f ? fB / lB : 0.0f;
        const fn_u32 ta = tw0 + mr * 16 + g, tb = ta + 8;
#if FN_GATE
        // The gate elements of the lane's values (rows past the batch read the last row's gate and store nothing).
        const bool g16 = p.T >= G16_MIN;
        const fn_u64 gcol = (fn_u64)h * GS1 + part * (DV / FN_DS) + 2 * c4;
        const fn_u64 ga = (fn_u64)(qRow0 + (ta < qT ? ta : qT - 1)) * GS0 + gcol;
        const fn_u64 gb = (fn_u64)(qRow0 + (tb < qT ? tb : qT - 1)) * GS0 + gcol;
#endif
#if FN_GATE
        // Normalized and gated in place (the product's rounding: (o · f) · sigmoid(gate), as the separate launch multiplies the stored rows).
        fn_gate_rows<FN_NO>(o[mr], fA, fB, p.gate, ga, gb, g16);
        fA = 1.0f;
        fB = 1.0f;
#endif
#if FN_F8OUT
        // Normalized in place (gated above); the E4M3 rows follow below.
#pragma unroll
        for (fn_u32 i = 0; i < FN_NO; i++)
        {
            o[mr][i][0] *= fA;
            o[mr][i][1] *= fA;
            o[mr][i][2] *= fB;
            o[mr][i][3] *= fB;
        }
#else
        float* oa = p.o + ((fn_u64)(qRow0 + ta) * HQ + h) * DV + part * (DV / FN_DS) + 2 * c4;
        float* ob = p.o + ((fn_u64)(qRow0 + tb) * HQ + h) * DV + part * (DV / FN_DS) + 2 * c4;
#pragma unroll
        for (fn_u32 i = 0; i < FN_NO; i++)
        {
            // Rows past the batch store nothing: predicated, no per-lane branch around the accumulator reads (fn_st2, #1636).
            fn_st2(oa + i * 8, o[mr][i][0] * fA, o[mr][i][1] * fA, ta < qT);
            fn_st2(ob + i * 8, o[mr][i][2] * fB, o[mr][i][3] * fB, tb < qT);
        }
#endif
    }
#if FN_F8OUT
    // The E4M3 rows (see FN_F8OUT): per row of the lane (FN_MR x 2) and 128-value block of the warp's columns, the quad's maximum and
    // scale, then per 4 fragments the codes (16 bits per fragment and lane), a 4 x 4 transpose over the quad (lane c4 then holds fragment
    // j0 + c4's 8 bytes) and one 8-byte store per lane; lane 0 of the quad stores the block's scale (and its dense copy).
    unsigned char* f8base = (unsigned char*)p.o;
    const fn_u32 col0 = h * DV + part * (DV / FN_DS);   // the warp's first column of the row
#pragma unroll
    for (int r = 0; r < FN_MR * 2; r++)
    {
        const int mr = r / 2, e = r % 2;
        const fn_u32 t = tw0 + mr * 16 + g + e * 8;
        const bool live = t < qT;
        const fn_u64 row = qRow0 + (live ? t : qT - 1);
        unsigned char* rb = f8base + row * FN_F8ROW;
#pragma unroll
        for (int b = 0; b < (DV / FN_DS) / 128; b++)
        {
            float amax = 0.0f;
#pragma unroll
            for (int i = 16 * b; i < 16 * b + 16; i++)
            {
                amax = fmaxf(amax, fmaxf(fabsf(o[mr][i][2 * e]), fabsf(o[mr][i][2 * e + 1])));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float d = fn_e4m3_scale(amax);
            const float id = d > 0.0f ? 1.0f / d : 0.0f;
#pragma unroll
            for (int s4 = 0; s4 < 4; s4++)
            {
                const int j0 = 16 * b + 4 * s4;
                fn_u32 w[4];   // [target lane], then [source lane]
#pragma unroll
                for (int L = 0; L < 4; L++)
                {
                    w[L] = fn_e4m3(o[mr][j0 + L][2 * e] * id) | (fn_e4m3(o[mr][j0 + L][2 * e + 1] * id) << 8);
                }
#pragma unroll
                for (int bit = 1; bit <= 2; bit <<= 1)
                {
#pragma unroll
                    for (int i = 0; i < 4; i++)
                    {
                        if ((i & bit) == 0)
                        {
                            const bool upper = (c4 & bit) != 0;
                            const fn_u32 r2 = __shfl_xor_sync(0xffffffffu, upper ? w[i] : w[i | bit], bit);
                            if (upper)
                            {
                                w[i] = r2;
                            }
                            else
                            {
                                w[i | bit] = r2;
                            }
                        }
                    }
                }
                fn_stw2(rb + col0 + 8 * (j0 + c4), w[0] | (w[1] << 16), w[2] | (w[3] << 16), live);
            }
            const fn_u32 block = col0 / 128 + b;
            fn_st1((float*)(rb + FN_F8OK) + block, d, live && c4 == 0);
#if F8_XCAP > 0
            fn_st1((float*)(f8base + (fn_u64)F8_XCAP * FN_F8ROW) + (fn_u64)block * F8_XCAP + row, d, live && c4 == 0);
#endif
        }
    }
#endif
#endif
}
