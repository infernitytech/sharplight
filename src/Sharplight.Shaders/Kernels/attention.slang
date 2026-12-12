// Causal attention of T queries against a KV cache (online softmax, one workgroup per (head, query)).
// q: [T, HQ, D] with strides (QS0, QS1); caches: [ctx, HKV, D]/[ctx, HKV, DV] in format KV_FMT (FMT_F32, FMT_F16, or the
// GGUF block formats FMT_Q8_0 / FMT_Q4_0 with 32-value blocks; quantized rows are a multiple of 32 values);
// out: dense [T, HQ, DV]. Query t sees cache rows [0, n_past + t].
// Macros: HQ, HKV, D, DV, VRS (value cache row stride in elements, >= DV: the values are the first DV entries of each row,
//         e.g. the latent prefix of a multi-head latent attention cache whose K and V are one buffer), QS0, QS1, SCALE, KV_FMT
//         (KV_F16: KV_FMT == FMT_F16), WG (threads, = chunk of keys),
//         WINDOW (> 0: a query sees only keys less than WINDOW positions away: its last WINDOW keys when causal, the symmetric
//         window of bidirectional encoders with FULL_ATTN), HAS_ALIBI + ALIBI_SLOPES (initializer list of HQ floats: scores get
//         -slope[h] * |key position - query position|), HAS_POS_BIAS + POS_BIAS_RANGE (p.posb is
//         [HQ, 2 * POS_BIAS_RANGE + 1] f32: scores of head h get posb[h][clamp(key position - query position, ±RANGE) + RANGE],
//         a learned relative position bias such as T5's; a buffer, not a constant array: NVIDIA's Vulkan compiler copies a dynamically
//         indexed constant array into every thread's local memory, 16 KB for T5-large's 16 x 257 table, which corrupted memory, #88),
//         CHUNK (> 0: a query at position p sees only keys [p - p % CHUNK, p]; Llama 4 chunked attention), HAS_SOFTCAP + SOFTCAP
//         (cap value: scores = SOFTCAP * tanh(scores / SOFTCAP)), HAS_SINKS (p.sinks[h]: per-head logit that only joins the softmax denominator).
// SPLITS > 1 (flash decoding, few queries): the keys of each (head, query) are split into SPLITS contiguous ranges,
// one workgroup each (grid z); every split writes an unnormalized partial (acc[DV], m, l) to part[split][t][h][DV+2]
// and the `combine` entry merges them. The split ranges follow n_past at run time, so a recorded command buffer
// stays valid as the context grows. The `decode` / `decode_combine` entries (split-K flash decoding with GQA groups and a
// run-time split count, below) are the preferred decode path; `main` with SPLITS is its fallback.
#include "common.slang"

#ifndef SPLITS
#define SPLITS 1
#endif
// Row fold (#2467): the per-(head, row) entries `main` (without SPLITS), `combine` and `decode_combine` take their row from grid y and z,
// row = y + z * 65535 (Grid.Rows): grids of more than 65,535 rows (video transformers: 75,600 rows of Wan 1280x720x81) stay within the
// 65,535 workgroups CUDA (and many Vulkan devices) allow along y and z. Workgroups of the last z plane past the T rows leave at once.
#define ROW_FOLD 65535u
#define FOLDED_ROW(gid) ((gid).y + (gid).z * ROW_FOLD)
// Batched flash forms (SEQ_ROWS; `fa` / `fe` / `fes`, #2472): grid z holds sequences x key ranges. Past 65,535 of them the z planes
// fold onto y (Grid.Sequences: y = query block + plane * blocks of a sequence, `br` rows per block), which the kernel unfolds into
// the unfolded grid's (x, block, z) at its start; workgroups of the last plane past the sequences' units leave at once.
#define SEQ_BLOCKS(br) ((SEQ_ROWS + (br) - 1) / (br))
#define SEQ_UNFOLD(gid, br) uint3((gid).x, (gid).y % SEQ_BLOCKS(br), (gid).z + (gid).y / SEQ_BLOCKS(br) * ROW_FOLD)
#define SEQ_UNITS(p) ((p).T / SEQ_ROWS * FA_KSPLIT)
// MIX_RUN > 0 (multi-sequence steps that mix short and long runs): `decode` / `decode_combine` skip the rows of runs with at
// least MIX_RUN rows and `fa` skips the runs with fewer, so the two kernels split one step's queries between them.
#ifndef MIX_RUN
#define MIX_RUN 0
#endif
#ifndef VRS
#define VRS DV
#endif
// ROW_WINDOW (MULTI_SEQ bidirectional runs with WINDOW, `main` / `decode` / `decode_combine` / `fa_mqa`; the seq table holds each row's run end):
// the window counts back from the row's own position (its run's first position + row - the run's first row, from the runs table), not
// from the run end, and the later rows of its run stay visible: llama.cpp's standard sliding-window mask of a non-causal batch.
#ifndef ROW_WINDOW
#define ROW_WINDOW 0
#endif
#if ROW_WINDOW
uint row_window_lo(uint t, int* seq, int* runs)
{
    int* run = runs + seq[t * 4 + 3] * 4;
    uint own = uint(run[3]) + t - uint(run[1]);
    return own + 1 > WINDOW ? own + 1 - WINDOW : 0;
}
#endif
// CROSS_ATTN (FULL_ATTN only, without SPANS, WINDOW or CAUSAL): the keys are a separate sequence of S rows (parameter S), every
// query sees all of them (encoder-decoder cross-attention).
#ifndef CROSS_ATTN
#define CROSS_ATTN 0
#endif
// SPANS (FULL_ATTN only): spans [T, 2] (first key row, count) per query row — packed independent sequences; with CAUSAL a
// query row t additionally sees only key rows <= t.
#ifndef SPANS
#define SPANS 0
#endif
// SPAN_PREFIX (with SPANS; `main` and `fa`, without WINDOW, score biases or DIS_BIAS): spans [T, 4] (prefix first key row, count, own first
// key row, count) — a row sees both spans (they do not overlap; with CAUSAL rows <= t only), so packed sequences share rows placed once
// in the pass (a reranker's instruction and query, #2074).
#ifndef SPAN_PREFIX
#define SPAN_PREFIX 0
#endif
// LOOKAHEAD (`main`, `fa`, `fm` and `fe` with FE_CAUSAL; cached attention without CHUNK, SELECTED or COMP_ATTN): query row t also sees the
// look[t] keys after its own position (rows of the same pass and sequence), e.g. the rest of its image (Gemma 3); a window counts back from
// the own position (transformers' window AND (causal OR block), Gemma 3 / 4), with LOOK_BLOCK the row also sees the earlier rows of its block
// beyond the window (transformers' (causal AND window) OR block, PaliGemma 2's prefix; `look_back`). The
// flash kernels take a block's key range from its last row: row limits (own position + 1 + look[t]) never decrease within a run (a block's
// rows all end at the block's end, rows after it later, rows before it earlier), nor over the pass (no block crosses a run).
#ifndef LOOKAHEAD
#define LOOKAHEAD 0
#endif
#ifndef LOOK_BLOCK
#define LOOK_BLOCK 0
#endif
#ifndef CAUSAL
#define CAUSAL 0
#endif
// SEQ_ROWS > 0 (FULL_ATTN only, without SPANS, CROSS_ATTN, WINDOW, CAUSAL or ALiBi): the batched form, query rows
// [b·SEQ_ROWS, (b+1)·SEQ_ROWS) see only key rows [b·SEQ_KEYS, (b+1)·SEQ_KEYS) (equal-length sequences of a batch). Distances
// (HAS_POS_BIAS, DIS_BIAS) are within the sequence: query row t at t mod SEQ_ROWS, key row j at j mod SEQ_KEYS; DIS_BIAS needs
// SEQ_ROWS = SEQ_KEYS (its rows are the batch's query rows).
#ifndef SEQ_ROWS
#define SEQ_ROWS 0
#endif
#ifndef SEQ_KEYS
#define SEQ_KEYS 0
#endif
// HAS_MASK (FULL_ATTN only): p.mask is an additive f32 score mask, dense [rows, key rows] with MASK_PER_ROW, else one bias
// per key row shared by every query. MASK_SEQ (with MASK_PER_ROW and SEQ_ROWS): the rows only hold the keys of their own sequence,
// [rows, SEQ_KEYS] (a per-sequence [B, 1, R, L] mask of a batched encoder, #1569). MASK_HEADS (with SEQ_ROWS): one mask per query
// head shared by every sequence, [HQ, SEQ_ROWS, SEQ_KEYS] (ESMFold's pair bias, #1919).
#ifndef HAS_MASK
#define HAS_MASK 0
#endif
#ifndef MASK_PER_ROW
#define MASK_PER_ROW 0
#endif
#ifndef MASK_SEQ
#define MASK_SEQ 0
#endif
#ifndef MASK_HEADS
#define MASK_HEADS 0
#endif
// FA_SPLIT (`fa` only): f32 Q/K/V/P are each split into two f16 parts (hi + lo) and every product is formed as
// hi·hi + hi·lo + lo·hi on the tensor cores, which keeps about 22 significant bits (near-f32 accuracy) for values within
// the f16 range. P is scaled by 2^12 before the split, so the lo parts of small probabilities stay normal.
#ifndef FA_SPLIT
#define FA_SPLIT 0
#endif
// FA_KSPLIT > 1 (`fa`, FULL_ATTN without SPANS, WINDOW, CAUSAL or sinks): the keys of every query block are split into FA_KSPLIT
// ranges, one workgroup each (grid z = sequence · FA_KSPLIT + range), which write unnormalized partials like SPLITS for `combine`.
// Gives short or few-head encoders enough workgroups to fill the device.
#ifndef FA_KSPLIT
#define FA_KSPLIT 1
#endif
// SELECTED > 0 (`main` only): sparse attention, query row t attends only the SELECTED key positions p.sel[t][..] (entries below 0 and
// positions the row cannot see are skipped), e.g. a lightning indexer's top-k.
#ifndef SELECTED
#define SELECTED 0
#endif
// COMP_ATTN (`main` only): compressed attention. p.cc is a compressed cache in KV_FMT with the key cache's row layout (KV_COMP positions per
// entry, rows addressed by seq_row_c); after the cache keys, the query at position qp attends in the same softmax the entries of its complete
// windows [0, (qp + 1) / KV_COMP), or with SELECTED the selected ones among them (the selection then lists entries, not key positions).
#ifndef COMP_ATTN
#define COMP_ATTN 0
#endif
#define RAW_SELECTED (SELECTED && !COMP_ATTN)
// SINK_ROWS (`main` without splits only): p.sinks is [T, HQ], one sink logit per query row and head, instead of [HQ].
#ifndef SINK_ROWS
#define SINK_ROWS 0
#endif
// REL_BIAS = E > 0 (`main` only): query-conditioned relative position bias. p.relb is [T, HQ, E]; the score of query row t, head h and the key
// at distance d = query position - key position gets p.relb[t][h][d] added (after the soft cap) when 0 <= d < E.
#ifndef REL_BIAS
#define REL_BIAS 0
#endif
// SEL_HEADS (with SELECTED): selections per query row, [T, SEL_HEADS, SELECTED]; query head h reads the selection of h / (HQ / SEL_HEADS).
#ifndef SEL_HEADS
#define SEL_HEADS 1
#endif
#ifndef KV_FMT
#define KV_FMT (KV_F16 ? FMT_F16 : FMT_F32)
#endif
#ifndef HAS_ALIBI
#define HAS_ALIBI 0
#endif
#if HAS_ALIBI
static const float kAlibiSlopes[HQ] = ALIBI_SLOPES;

// ALiBi score bias of head h for key position j and query position qp.
float alibi_bias(uint h, uint j, uint qp)
{
    return -kAlibiSlopes[h] * abs(float(j) - float(qp));
}
#endif
#ifndef HAS_POS_BIAS
#define HAS_POS_BIAS 0
#endif
// DIS_BIAS = W > 0 (FULL_ATTN self-attention, `main`, `fa` and `fe`): DeBERTa's disentangled relative position bias. The score of query row t
// and key row j of head h gains dreb[t][h][c] + dreb[j][h][W + c] with c = disi[clamp(t - j, -DIS_RANGE, DIS_RANGE) + DIS_RANGE].
#ifndef DIS_BIAS
#define DIS_BIAS 0
#endif
#ifndef DIS_RANGE
#define DIS_RANGE 0
#endif
#if DIS_BIAS
// The disentangled bias (see DIS_BIAS) of head h for query row t and key row j.
float dis_bias(float* dreb, int* disi, uint h, uint t, uint j)
{
    uint c = uint(disi[clamp(int(t) - int(j), -DIS_RANGE, DIS_RANGE) + DIS_RANGE]);
    return dreb[(uint64_t(t) * HQ + h) * (2 * DIS_BIAS) + c] + dreb[(uint64_t(j) * HQ + h) * (2 * DIS_BIAS) + DIS_BIAS + c];
}
#endif
#define HAS_SCORE_BIAS (HAS_ALIBI || HAS_POS_BIAS)
#if HAS_SCORE_BIAS
// Additive score bias of head h for key position j and query position qp (ALiBi and/or the learned relative position bias
// posb, see HAS_POS_BIAS; unused without it).
float score_bias(float* posb, uint h, uint j, uint qp)
{
    float b = 0;
#if HAS_ALIBI
    b += alibi_bias(h, j, qp);
#endif
#if HAS_POS_BIAS
    int d = clamp(int(j) - int(qp), -POS_BIAS_RANGE, POS_BIAS_RANGE);
    b += posb[h * (2 * POS_BIAS_RANGE + 1) + uint(d + POS_BIAS_RANGE)];
#endif
    return b;
}
#if HAS_POS_BIAS
#define SCORE_BIAS(h, j, qp) score_bias(p.posb, h, j, qp)
#else
#define SCORE_BIAS(h, j, qp) score_bias((float*)0, h, j, qp)
#endif
#endif
// KV_FP8: f8e4m3_b32 caches, blocks of { f32 d; u8 e4m3[32] } (36 bytes, 4-byte aligned), value = d * e4m3(q); or (KV_FP8_PT, #1956)
// f8e4m3 caches, one E4M3 code per value and no scale (vLLM's FP8 KV cache), read as blocks of 32 codes without a scale (d = 1).
#define KV_FP8_PT (KV_FMT == FMT_F8E4M3)
// KV_FP8_PT with static per-tensor scales (#1975): the f8e4m3 codes are of the values divided by the key / value cache's scale; the Params
// carry them (kvks / kvvs, last) and each entry point stores them in g_kv_ks / g_kv_vs (KV_PT_BIND), which the readers use as the blocks'
// scale (kv_pt: d = the key or value scale instead of 1), so every form reads k and v themselves.
#if KV_FP8_PT
static float g_kv_ks;
static float g_kv_vs;
#define KV_PT_BIND(p) g_kv_ks = (p).kvks; g_kv_vs = (p).kvvs;
#else
#define KV_PT_BIND(p)
#endif
#define KV_FP8 (KV_FMT == FMT_F8E4M3_B32 || KV_FP8_PT)
#define KV_QUANT (KV_FMT == FMT_Q8_0 || KV_FMT == FMT_Q4_0 || KV_FP8)
#define KV_BLOCK_BYTES (KV_FP8_PT ? 32 : KV_FP8 ? 36 : KV_FMT == FMT_Q8_0 ? 34 : 18)
#define KV_SCALE_BYTES (KV_FP8_PT ? 0 : KV_FP8 ? 4 : 2)
// One byte per value (q8_0, f8e4m3_b32) rather than q4_0's nibbles.
#define KV_BYTE_QUANTS (KV_FMT == FMT_Q8_0 || KV_FP8)

// ---- KV cache element access (elements are addressed linearly in the cache; quantized caches in 32-value blocks) -------
// Block of cache element `elem`, its scale (f16; f32 for f8e4m3_b32), and the 16-bit word holding the byte at offset `b` of its
// quants (blocks are 2-byte aligned: 34 / 18 bytes; 4-byte aligned: 36).
uint8_t* kv_block(uint8_t* base, uint64_t elem) { return byteAt(base, (elem >> 5) * KV_BLOCK_BYTES); }
uint kv_word(uint8_t* blk, uint b) { return uint(*(uint16_t*)(blk + KV_SCALE_BYTES + b)); }
// The static scale of an f8e4m3 cache (KV_PT_BIND): the value cache's when `values`, else the key cache's; 1 for other formats.
float kv_pt(bool values)
{
#if KV_FP8_PT
    return values ? g_kv_vs : g_kv_ks;
#else
    return 1.0;
#endif
}

float kv_scale(uint8_t* blk)
{
#if KV_FP8_PT
    return 1.0;
#elif KV_FP8
    return *(float*)blk;
#else
    return h2f(*(uint16_t*)blk);
#endif
}

// An E4M3 code (low byte of `code`) as a float, exact: its sign and 7 exponent / mantissa bits placed as half bits are the
// value * 2^-8 (the exponent biases differ by 8; subnormals included).
float e4m3_value(uint code)
{
    return f16tof32(((code & 0x7Fu) << 7) | ((code & 0x80u) << 8)) * 256.0;
}

// 8 cache values starting at element `elem` (a multiple of 8) as raw data: kept packed in registers until used, so a kernel
// can issue many loads before the first one is consumed.
struct Kv8
{
#if KV_FMT == FMT_F16
    uint4 u;
#elif KV_FMT == FMT_F32
    float4 a;
    float4 b;
#else
    float d;     // block scale
    uint2 q;     // q8_0: the 8 int8 quants; q4_0: the 8 bytes holding them (nibble at `shift`)
    uint shift;
#endif
};

// `values`: whether `cache` is the value cache (the f8e4m3 scale, kv_pt).
Kv8 load_kv8(uint8_t* cache, uint64_t elem, bool values)
{
    Kv8 r;
#if KV_FMT == FMT_F16
    r.u = ATT_U4(byteAt(cache, elem * 2));
#elif KV_FMT == FMT_F32
    float4* f = (float4*)byteAt(cache, elem * 4);
    r.a = ATT_F4(f);
    r.b = ATT_F4(f + 1);
#else
    uint8_t* blk = kv_block(cache, elem);
    uint within = uint(elem & 31);
    uint b = KV_BYTE_QUANTS ? within : within & 15;
    r.d = KV_FP8_PT ? kv_pt(values) : kv_scale(blk);
#if KV_FP8
    r.q = uint2(*(uint*)(blk + KV_SCALE_BYTES + b), *(uint*)(blk + KV_SCALE_BYTES + 4 + b));
#else
    r.q = uint2(kv_word(blk, b) | (kv_word(blk, b + 2) << 16), kv_word(blk, b + 4) | (kv_word(blk, b + 6) << 16));
#endif
    r.shift = KV_FMT == FMT_Q4_0 && within >= 16 ? 4 : 0;
#endif
    return r;
}

Kv8 zero_kv8()
{
    Kv8 r;
#if KV_FMT == FMT_F16
    r.u = uint4(0);
#elif KV_FMT == FMT_F32
    r.a = float4(0);
    r.b = float4(0);
#else
    r.d = 0;
    r.q = uint2(0);
    r.shift = 0;
#endif
    return r;
}

#if KV_QUANT
// Quant e (0..7) of a packed Kv8 as a signed integer value (before the scale).
float kv_quant(Kv8 k, uint e)
{
    uint w = e < 4 ? k.q.x : k.q.y;
    uint byte = (w >> ((e & 3) * 8)) & 0xFF;
#if KV_FP8
    return e4m3_value(byte);
#elif KV_FMT == FMT_Q8_0
    return float(int(byte << 24) >> 24);
#else
    return float((byte >> k.shift) & 0xF) - 8.0;
#endif
}
#endif

void unpack_kv8(Kv8 k, out float v[8])
{
#if KV_FMT == FMT_F16
    v[0] = f16tof32(k.u.x & 0xFFFF); v[1] = f16tof32(k.u.x >> 16);
    v[2] = f16tof32(k.u.y & 0xFFFF); v[3] = f16tof32(k.u.y >> 16);
    v[4] = f16tof32(k.u.z & 0xFFFF); v[5] = f16tof32(k.u.z >> 16);
    v[6] = f16tof32(k.u.w & 0xFFFF); v[7] = f16tof32(k.u.w >> 16);
#elif KV_FMT == FMT_F32
    v[0] = k.a.x; v[1] = k.a.y; v[2] = k.a.z; v[3] = k.a.w;
    v[4] = k.b.x; v[5] = k.b.y; v[6] = k.b.z; v[7] = k.b.w;
#else
    [ForceUnroll] for (uint e = 0; e < 8; e++) v[e] = k.d * kv_quant(k, e);
#endif
}

// 8 values as packed f16 (shared-memory tiles of the tensor-core kernels).
uint4 pack_half8(float v[8])
{
    return uint4(f32tof16(v[0]) | (f32tof16(v[1]) << 16), f32tof16(v[2]) | (f32tof16(v[3]) << 16),
                 f32tof16(v[4]) | (f32tof16(v[5]) << 16), f32tof16(v[6]) | (f32tof16(v[7]) << 16));
}

uint4 kv8_to_half(Kv8 k)
{
#if KV_FMT == FMT_F16
    return k.u;
#else
    float v[8];
    unpack_kv8(k, v);
    return pack_half8(v);
#endif
}

// One cache element.
float load_kv(uint8_t* base, uint64_t elem, bool values)
{
#if KV_FMT == FMT_F16
    return h2f(*(uint16_t*)byteAt(base, elem * 2));
#elif KV_FMT == FMT_F32
    return *(float*)byteAt(base, elem * 4);
#else
    uint8_t* blk = kv_block(base, elem);
    uint within = uint(elem & 31);
    uint b = KV_BYTE_QUANTS ? within : within & 15;
    uint byte = (kv_word(blk, b & ~1u) >> ((b & 1) * 8)) & 0xFF;
#if KV_FP8
    return (KV_FP8_PT ? kv_pt(values) : kv_scale(blk)) * e4m3_value(byte);
#elif KV_FMT == FMT_Q8_0
    return h2f(*(uint16_t*)blk) * float(int(byte << 24) >> 24);
#else
    return h2f(*(uint16_t*)blk) * (float((byte >> (within >= 16 ? 4 : 0)) & 0xF) - 8.0);
#endif
#endif
}

// ---- Cache rows of a sequence --------------------------------------------------------------------------------------
// `kv_base(slot)` once per query row, then `kv_row(base, j)` = cache row of key j times HKV (add the KV head; `kv_key(base, j)`
// below: the cache row itself, for strided K / V). Contiguous
// caches: base = first row (x HKV) of the slot (0 for single-sequence caches). Paged caches: base = the slot, and every key
// goes through the block table (g_pages, set from the parameters at kernel entry).
#if PAGED
static int* g_pages;
#endif

uint64_t kv_base(uint slot)
{
#if PAGED
    return slot;
#else
    return uint64_t(slot) * SLOT_CTX * HKV;
#endif
}

uint64_t kv_row(uint64_t base, uint j)
{
#if PAGED
    return seq_row(g_pages, uint(base), j) * HKV;
#else
    return base + uint64_t(j) * HKV;
#endif
}

// Cache row of key j (a kv_row divided by HKV): K_ELEM / V_ELEM index the strided rows by it. Contiguous caches add j to the base's
// row, so the loops carry no division (#1916: the former `kv_row(base, j) / HKV`, a 64-bit division by a constant, is a slow routine
// on NVIDIA's Vulkan compiler unless HKV is a power of two, and made `fe` 2x slower at HKV = 6 / 12 than at 16).
uint64_t kv_key(uint64_t base, uint j)
{
#if PAGED
    return seq_row(g_pages, uint(base), j);
#else
    // base / HKV, exact as base is a multiple of HKV = 2^s · m (m odd): base shifted by s times m's inverse modulo 2^64 (Newton's
    // iteration from m, its own inverse modulo 8: 3 -> 96 bits). Loop-invariant, and no division routine where it is not hoisted.
    const uint pow2 = uint(HKV) & (0u - uint(HKV));
    const uint64_t m = uint64_t(uint(HKV) / pow2);
    uint64_t inv = m;
    [ForceUnroll] for (uint i = 0; i < 5; i++) inv *= 2 - m * inv;
    return base / pow2 * inv + j;
#endif
}

// First element of K / V head hk in cache row `key` (a kv_key) for the kernels that take strided K / V
// (main, fe, and fa's tile loads with KV_STRIDED, #1797): the row and head strides KV_KS0 / KV_KS1 and KV_VS0 / KV_VS1 (multiples of
// 8 values) default to dense rows; wider row strides read slices of a fused Q / K / V projection (or of its f16 K / V copy) in place.
#ifdef KV_KS0
#define KV_STRIDED 1
#else
#define KV_STRIDED 0
#define KV_KS0 (uint64_t(HKV) * D)
#define KV_KS1 D
#define KV_VS0 (uint64_t(HKV) * VRS)
#define KV_VS1 VRS
#endif
#define K_ELEM(key, hk) ((key) * (KV_KS0) + uint64_t(hk) * (KV_KS1))
#define V_ELEM(key, hk) ((key) * (KV_VS0) + uint64_t(hk) * (KV_VS1))

// ---------------------------------------------------------------------------------------------
// Split-K flash decoding (`decode` + `decode_combine`, few queries against a KV cache). A workgroup handles HPW query
// heads that share one KV head (GQA group), so K/V rows are read once per group, and one contiguous range of keys of one
// query row. The split count follows the key count at run time: a row is split into ranges of at least DEC_MIN_KEYS
// keys, and into at most decode_max_splits(T) ranges (the grid z of the launch), so short contexts run a single range
// and write the output directly, while long ones spread over many workgroups. Ranges beyond a row's split count exit.
// Multi-sequence: every row has its own context length. Partials: part[split][t][h][DEC_PS] (acc, m, l).
// Macros: HPW (divisor of HQ/HKV), KLANES (lanes sharing a key/value row, power of two <= SG), DEC_WG (threads), DEC_R
// (rows per lane group and batch; DEC_LONG_R, optional: rows of the batches a range fills, see decode), DEC_BC (keys per batch = DEC_R * DEC_WG / KLANES), DEC_MAX_SPLITS, DEC_MIN_KEYS
// (multiple of DEC_BC), DEC_TARGET_WG (workgroups the split count aims for), DEC_INVARIANT_ROWS (optional: launches of up to
// this many rows split like single-row launches, so every row's result equals that of a launch of its own), DEC_ONE_RANGE_WG
// (optional: launches of at least this many workgroups per key range run one range per row), DEC_ROW_WG, DEC_WAVE_WG and DEC_WAVE_ALL (optional, see
// decode_target_wg).
#ifndef DEC_FUSED_COMBINE
#define DEC_FUSED_COMBINE 0   // decode: merge the split partials in the last workgroup of a row (see the end of decode)
#endif
#ifndef DEC_WAVE_ALL
#define DEC_WAVE_ALL 0   // decode: the DEC_WAVE_WG target at every row count (see decode_target_wg)
#endif
#if defined(KERNEL_DECODE) || defined(KERNEL_DECODE_COMBINE) || defined(KERNEL_FA_MQA)
#ifndef DEC_GROUPS
#define DEC_GROUPS (HKV * (HQ / HKV / HPW))   // workgroups per (row, split)
#endif
#define DEC_PS (DV + 4)                        // floats per partial: acc[DV], m, l, padding (16-byte rows)

// Workgroups the split count of a launch of T rows (after the DEC_INVARIANT_ROWS mapping) aims for: DEC_ROW_WG (optional, #2541: Metal's
// single form at head size 64) for a single row, DEC_WAVE_WG (optional: one wave of
// resident workgroups, Metal's single decode form, #1478) while the launch's rows fit in it, or at every row count with DEC_WAVE_ALL
// (workgroups sharing a KV head, #1556: one range per row beyond the wave), DEC_TARGET_WG otherwise.
uint decode_target_wg(uint T)
{
#ifdef DEC_ROW_WG
    if (T == 1u)
    {
        return uint(DEC_ROW_WG);
    }
#endif
#ifdef DEC_WAVE_WG
    if (T * DEC_GROUPS <= uint(DEC_WAVE_WG) || DEC_WAVE_ALL)
    {
        return uint(DEC_WAVE_WG);
    }
#endif
    return uint(DEC_TARGET_WG);
}

uint decode_max_splits(uint T)
{
#ifdef DEC_SPLIT_ROWS
    if (T > DEC_SPLIT_ROWS)
    {
        return 1;
    }
#endif
#ifdef DEC_INVARIANT_ROWS
    if (T <= DEC_INVARIANT_ROWS)
    {
        T = 1;   // row-invariant launches: every row splits its keys as in a single-row launch
    }
#endif
#ifdef DEC_ONE_RANGE_WG
    if (T * DEC_GROUPS >= uint(DEC_ONE_RANGE_WG))
    {
        return 1;   // enough workgroups with one range per row (the hand-written CUDA decode kernel's rule, #713)
    }
#endif
    return clamp(decode_target_wg(T) / max(T * DEC_GROUPS, 1u), 1u, uint(DEC_MAX_SPLITS));
}

// Keys per split range of a row with `span` keys (a multiple of DEC_BC). With ranges of several batches (DEC_MIN_KEYS > DEC_BC):
// as many ranges as hold DEC_MIN_KEYS keys each, at most decode_max_splits(T), the keys spread evenly over them; rounding the
// range up to DEC_MIN_KEYS instead left a short last range (300 keys in 256 + 44: a second workgroup and the combine for little
// work). Launches with few workgroups (under an eighth of DEC_TARGET_WG) take one range more instead (the count rounded up), since
// there the latency of a range, not the work, sets the time (RTX PRO 4500, one Qwen3-8B-FP8 row at ~280 keys: 2 ranges 11.40 ms
// per step, 3 ranges 11.23). Ranges of one batch: the even split rounded up to whole batches.
// DEC_ROW_LONG_WG / DEC_ROW_LONG_KEYS (optional, #2541; with DEC_ROW_WG): a single row (after the DEC_INVARIANT_ROWS mapping) takes
// only as many ranges as fill DEC_ROW_LONG_WG workgroups once each of them holds DEC_ROW_LONG_KEYS keys — fewer ranges than the grid's z,
// like a short context (Apple M6, SmolLM2-135M: one workgroup per GPU core from 1,024 keys per range, benchmarks/2541.md).
// decode_split_keys_ms: the same for a split count ms the caller chose (the mixed steps' DEC_MIX_PARTS form, below), with T the rows the
// few-workgroup rule counts.
uint decode_split_keys_ms(uint span, uint T, uint ms)
{
#ifdef DEC_INVARIANT_ROWS
    uint rows = T <= DEC_INVARIANT_ROWS ? 1u : T;
#else
    uint rows = T;
#endif
#ifdef DEC_ROW_LONG_WG
    // A single row whose ranges then hold DEC_ROW_LONG_KEYS keys each: DEC_ROW_LONG_WG workgroups (rounded up to whole ranges).
    uint nl = (uint(DEC_ROW_LONG_WG) + DEC_GROUPS - 1) / DEC_GROUPS;
    if (rows == 1u && nl < ms && span >= nl * uint(DEC_ROW_LONG_KEYS))
    {
        ms = nl;
    }
#endif
#if DEC_MIN_KEYS > DEC_BC
    uint ns = clamp(span / uint(DEC_MIN_KEYS), 1u, ms);
    if (rows * DEC_GROUPS * ns < decode_target_wg(rows) / 8)
    {
        ns = clamp((span + DEC_MIN_KEYS - 1) / uint(DEC_MIN_KEYS), 1u, ms);   // few workgroups: one range more, shorter ones
    }
    uint per = (span + ns - 1) / ns;
    return (per + DEC_BC - 1) / DEC_BC * DEC_BC;
#else
    uint per = (span + ms - 1) / ms;
    per = (per + DEC_BC - 1) / DEC_BC * DEC_BC;
    return max(per, uint(DEC_MIN_KEYS));
#endif
}

uint decode_split_keys(uint span, uint T)
{
    return decode_split_keys_ms(span, T, decode_max_splits(T));
}

// DEC_MIX_PARTS (#1762; the decode half of a mixed step, MIX_RUN, beyond DEC_SPLIT_ROWS rows): the split count follows the step's runs U
// (p.U: the decode rows are its short runs, one row each outside speculative steps) instead of all T rows, so the decode rows of a step
// with a prompt chunk spread their keys as in a decode-only step of U rows, as far as the scratch holds DEC_MIX_PARTS partial rows
// (split count x T; fewer splits beyond, one range under two). Without it such rows ran one key range each: Qwen3.8-27B (RTX PRO 6000),
// 16 decode rows at ~1,000 keys next to an 80-row chunk, fa_mqa 106 µs per layer against 34 µs in the decode-only step.
// DEC_MIX_ONE_RANGE_WG (optional, #1909; the hand-written CUDA decode kernel's mixed form, whose decode_combine this is): one range once
// U x DEC_GROUPS reach it. DecodeAttentionPlan.MixedSplits mirrors it.
#ifdef DEC_MIX_PARTS
uint decode_mix_splits(uint T, uint U)
{
    uint cap = uint(DEC_MIX_PARTS) / max(T, 1u);
#ifdef DEC_MIX_ONE_RANGE_WG
    if (U * DEC_GROUPS >= uint(DEC_MIX_ONE_RANGE_WG))
    {
        return 1u;
    }
#endif
    return cap < 2 ? 1u : min(decode_max_splits(U), cap);
}
#define DEC_SPLIT_KEYS(span, p) decode_split_keys_ms(span, p.U, decode_mix_splits(p.T, p.U))
#else
#define DEC_SPLIT_KEYS(span, p) decode_split_keys(span, p.T)
#endif

// Key range [jLo, L) of query row t and the cache base of its sequence (see kv_base).
void decode_range(uint t, uint* rt, int* seq, int* runs, out uint jLo, out uint L, out uint64_t kvRow)
{
    kvRow = 0;
#if MULTI_SEQ
    L = uint(seq[t * 4 + 1]) + 1;
    kvRow = kv_base(uint(seq[t * 4]));
#else
    L = rt[RT_N_PAST] + t + 1;
#endif
#if ROW_WINDOW
    jLo = row_window_lo(t, seq, runs);
#elif WINDOW
    jLo = L > WINDOW ? L - WINDOW : 0;
#else
    jLo = 0;
#endif
#if CHUNK && !FULL_ATTN
    jLo = max(jLo, (L - 1) / CHUNK * CHUNK);   // chunked attention: only the keys of the query's own chunk
#endif
    // The key range bounds the callers' loops and split returns before their barriers (WGSL uniformity, #2146).
    jLo = SL_UNIFORM(jLo);
    L = SL_UNIFORM(L);
}
#endif

// Accesses to the partials. With the fused combine, one workgroup of the launch reads what others wrote (XWG_LOAD); the separate combine
// launch runs behind a barrier.
#if DEC_FUSED_COMBINE
#define DEC_PART_LOAD(ptr) XWG_LOAD(ptr)
#define DEC_PART_STORE(ptr, value) XWG_STORE(ptr, value)
#else
#define DEC_PART_LOAD(ptr) (*(ptr))
#define DEC_PART_STORE(ptr, value) *(ptr) = (value)
#endif

#if defined(KERNEL_DECODE_COMBINE) || (defined(KERNEL_DECODE) && DEC_FUSED_COMBINE)
#define DC_WG 128
#define DC_D4 (DV / 4)                                  // float4 columns of a partial row
#define DC_SL (DC_WG / DC_D4 > 0 ? DC_WG / DC_D4 : 1)   // split lanes: thread (sl, c) reads splits sl, sl + DC_SL, ...
// Splits per thread and round (loads in flight). The fused combine of decode loads fewer per round, which keeps its registers
// (and so the occupancy of decode's key loop) low; the later rounds visit the splits in the same order, so the sums are equal.
#ifdef KERNEL_DECODE
#define DC_K 4
#else
#define DC_K 16
#endif
groupshared float dcW[DEC_MAX_SPLITS];
groupshared float dcRed[DC_WG / SG];
groupshared float4 dcAcc[DC_SL * DC_D4];

float4 load4(float* ptr)
{
    return DEC_PART_LOAD((float4*)ptr);
}

// DC_H16 (decode_combine only, #2370; f16 V caches): the merged row also goes to oh as plain f16 (HQ * DV halves per row) for the o
// projection's f16 GEMM: each value is a convex combination of f16 V values, so it lies in f16's range (no range scales or flags).
#ifndef DC_H16
#define DC_H16 0
#endif
#if DC_H16 && !defined(KERNEL_DECODE_COMBINE)
#error "DC_H16 is a decode_combine form"
#endif
#if DC_H16
#define DC_OH_PARAM uint8_t* oh,
#define DC_OH_ARG(p) (p).oh,
#else
#define DC_OH_PARAM
#define DC_OH_ARG(p)
#endif

// Merges the ns split partials of head h of query row t into o (DC_WG threads, tid the thread's index), and with DC_H16 into the f16
// rows oh. The split statistics and the partial rows are loaded in the same round trip; weights go through shared memory.
void decode_combine_row(float* part, float* o, DC_OH_PARAM float* sinks, uint h, uint t, uint ns, uint T, uint tid)
{
    uint64_t rowStride = uint64_t(T) * HQ * DEC_PS;   // floats between the partials of consecutive splits
    float* base = part + (uint64_t(t) * HQ + h) * DEC_PS;
    uint sl = tid / DC_D4, c = tid % DC_D4;
    bool active = sl < DC_SL;

    // Statistics of split tid (tid < ns <= DEC_MAX_SPLITS, several per thread when DC_WG < DEC_MAX_SPLITS).
    float ms[(DEC_MAX_SPLITS + DC_WG - 1) / DC_WG], ls[(DEC_MAX_SPLITS + DC_WG - 1) / DC_WG];
    float M = -1e30;
    [ForceUnroll]
    for (uint k = 0; k < (DEC_MAX_SPLITS + DC_WG - 1) / DC_WG; k++)
    {
        uint s = tid + k * DC_WG;
        ms[k] = s < ns ? DEC_PART_LOAD(base + s * rowStride + DV) : -1e30;
        ls[k] = s < ns ? DEC_PART_LOAD(base + s * rowStride + DV + 1) : 0.0;
        M = max(M, ms[k]);
    }
    // First round of partial rows, issued before the statistics are reduced.
    float4 a[DC_K];
    [ForceUnroll]
    for (uint k = 0; k < DC_K; k++)
    {
        uint s = sl + k * DC_SL;
        a[k] = active && s < ns ? load4(base + s * rowStride + c * 4) : float4(0);
    }

    M = WaveActiveMax(M);
    if (tid % SG == 0) dcRed[tid / SG] = M;
    GroupMemoryBarrierWithGroupSync();
    M = dcRed[0];
#if SL_WGSL_LONG_CHAIN(DC_WG / SG)
    for (uint i = 1; i < DC_WG / SG; i++) M = max(M, dcRed[i]);   // rolled: Tint's parser depth (#2166)
#else
    [ForceUnroll] for (uint i = 1; i < DC_WG / SG; i++) M = max(M, dcRed[i]);
#endif
#if HAS_SINKS
    M = max(M, sinks[h]);
#endif
    float den = 0;
    [ForceUnroll]
    for (uint k = 0; k < (DEC_MAX_SPLITS + DC_WG - 1) / DC_WG; k++)
    {
        uint s = tid + k * DC_WG;
        float w = s < ns ? exp(ms[k] - M) : 0.0;
        if (s < DEC_MAX_SPLITS) dcW[s] = w;
        den += w * ls[k];
    }
    den = WaveActiveSum(den);
    GroupMemoryBarrierWithGroupSync();   // dcW visible; everyone has read dcRed
    if (tid % SG == 0) dcRed[tid / SG] = den;
    GroupMemoryBarrierWithGroupSync();
    den = 0;
    [ForceUnroll] for (uint i = 0; i < DC_WG / SG; i++) den += dcRed[i];
#if HAS_SINKS
    den += exp(sinks[h] - M);
#endif

    float4 num = float4(0);
    [ForceUnroll] for (uint k = 0; k < DC_K; k++) num += (sl + k * DC_SL < ns ? dcW[sl + k * DC_SL] : 0.0) * a[k];
    for (uint s0 = DC_K * DC_SL; s0 < ns; s0 += DC_K * DC_SL)   // only for very wide rows (few split lanes)
    {
        SL_UNROLL_IN_LOOP
        for (uint k = 0; k < DC_K; k++)
        {
            uint s = s0 + sl + k * DC_SL;
            if (active && s < ns) num += dcW[s] * load4(base + s * rowStride + c * 4);
        }
    }
    if (active)
    {
        dcAcc[sl * DC_D4 + c] = num;
    }
    GroupMemoryBarrierWithGroupSync();
    float inv = 1.0 / den;
    float* orow = o + (uint64_t(t) * HQ + h) * DV;
    for (uint i = tid; i < DC_D4; i += DC_WG)
    {
        float4 sum = float4(0);
        [ForceUnroll] for (uint k = 0; k < DC_SL; k++) sum += dcAcc[k * DC_D4 + i];
        *(float4*)(orow + i * 4) = sum * inv;
#if DC_H16
        float4 v = sum * inv;
        *(uint2*)(oh + ((uint64_t(t) * HQ + h) * DV + i * 4) * 2) = uint2(f32tof16(v.x) | (f32tof16(v.y) << 16), f32tof16(v.z) | (f32tof16(v.w) << 16));
#endif
    }
}
#endif

#ifdef KERNEL_DECODE_COMBINE
struct DecodeCombineParams
{
    float* part;
    float* o;
    float* sinks;
    uint* rt;
#if MULTI_SEQ
    int* seq;
#endif
#if ROW_WINDOW
    int* runs;
#endif
#if DC_H16
    uint8_t* oh;   // DC_H16: the output's plain f16 rows
#endif
    uint T;
#ifdef DEC_MIX_PARTS
    uint U;   // runs of the step (DEC_MIX_PARTS)
#endif
};

// One workgroup per (head, row): merges the row's split partials; rows that ran a single range were written by `decode`.
[shader("compute")]
[numthreads(DC_WG, 1, 1)]
void decode_combine(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform DecodeCombineParams p)
{
    uint h = gid.x, t = FOLDED_ROW(gid), tid = ltid.x;
    if (t >= p.T)
    {
        return;   // past the rows of a folded grid
    }
#if MULTI_SEQ && MIX_RUN > 0
    if (SL_UNIFORM(p.seq[t * 4 + 2]) >= MIX_RUN)
    {
        return;
    }
#endif
    uint jLo, L;
    uint64_t kvRow;
#if MULTI_SEQ && ROW_WINDOW
    decode_range(t, p.rt, p.seq, p.runs, jLo, L, kvRow);
#elif MULTI_SEQ
    decode_range(t, p.rt, p.seq, nullptr, jLo, L, kvRow);
#else
    decode_range(t, p.rt, nullptr, nullptr, jLo, L, kvRow);
#endif
    uint span = L - jLo;
    uint per = DEC_SPLIT_KEYS(span, p);
    uint ns = (span + per - 1) / per;
    if (ns <= 1)
    {
        return;
    }

    decode_combine_row(p.part, p.o, DC_OH_ARG(p) p.sinks, h, t, ns, p.T, tid);
}
#endif

// O_Q8 (same fe forms as O_SPLIT; #1715): the output o feeds a static quantization Clip(Round(o / s), O_Q8_LO, O_Q8_HI) whose int8 codes
// the o projection's int8 GEMM reads; the epilogue writes them as that GEMM's integer q8_1 rows (codes as bytes, per 32-value block
// (1, Σ codes): quantize_q8_1's Q8_INTEGER form, row qRow0 + t of HQ · DV codes), with the elementwise group's arithmetic (div_ieee,
// round half to even, max then min), so no Div·Round·Clip launch runs. O_Q8 1: the f32 rows too; 2: the codes only. With key ranges
// (FA_KSPLIT > 1) `combine` writes them instead (#1741), from the merged rows it stores.
#ifndef O_Q8
#define O_Q8 0
#endif
#ifndef O_Q8_LO
#define O_Q8_LO -128.0
#endif
#ifndef O_Q8_HI
#define O_Q8_HI 127.0
#endif
#if O_Q8
// Clip(Round(v / s)) as the elementwise group computes it (math_ext.slang's div_ieee and round_even, rintf on CUDA since #1711; ClipExpr's
// max then min), with the quotient from the reciprocal r = 1 / s and div_ieee's correction step instead of a division: q = v · r is within
// an ulp of v / s, and fma(fma(-q, s, v), r, q) the correctly rounded quotient (Markstein). An exhaustive check on CUDA (every f32 v with
// |v / s| < 200, 48 scales from 1e-4 to 10; #1715) found no code that differs from the group's, while the division and its slow path cost
// fe 2-4 us per DINOv2-L layer (batch 8).
#if SL_TARGET_CUDA
float fe_q8_round(float x)
{
    __target_switch { case cuda: __intrinsic_asm "rintf($0)"; }
}
#else
float fe_q8_round(float x)
{
    if (abs(x) >= 8388608.0) return x;
    float rn = floor(x + 0.5);
    if (rn - x == 0.5 && (int(rn) & 1) != 0) rn -= 1.0;   // fmod(rn, 2.0) != 0 for the integer rn
    return rn;
}
#endif
float fe_q8_code(float v, float s, float r)
{
    float q = v * r;
    float x = fma(fma(-q, s, v), r, q);
    return min(max(fe_q8_round(x), O_Q8_LO), O_Q8_HI);
}
#endif
#ifdef KERNEL_COMBINE

// O_F16 (#1797; bidirectional attention's key ranges): the combine also writes the output's row-ranged f16 copy, which the o projection
// reads as its x (rows of HQ * DV halves, unscaled; rows with a value reaching 2^15 raise their flag in oh_flags and f16_range_fixup
// completes them from the f16 values and, for those values, from o). O_F16 2 (every reader takes the copy): o keeps only the values
// whose f16 reaches 2^15.
#ifndef O_F16
#define O_F16 0
#endif

struct CombineParams
{
    float* part;
    float* o;
    float* sinks;
#if O_F16
    uint8_t* oh;
    uint* oh_flags;
#endif
#if FE_KCHUNK
    uint* rt;
#if MULTI_SEQ
    int* seq;    // [T, 4] (slot, position, run length, run index) per query row
    int* runs;   // [U, 4] (slot, first row, row count, first position)
#endif
#endif
#if O_Q8
    uint8_t* yq; // O_Q8: the output's int8 codes as integer q8_1 rows (HQ · DV + HQ · DV / 4 bytes per row; see O_Q8)
#endif
    uint T;
#if O_Q8
    float qs;    // O_Q8: the codes' quantization scale s
#endif
};

// O_Q8 (#1741): the merged rows' codes as the o projection's integer q8_1 rows, which fe writes itself without key ranges. Each thread
// takes 4 adjacent values of the row (one 4-byte store), 8 adjacent lanes a 32-value block (the sum over 8 lanes); WG and the subgroup
// lanes stay aligned to 8 (WG a multiple of 32, subgroups of 32). O_Q8 1 also stores the f32 rows, 2 only the codes.
#if O_Q8 && (O_F16 || FE_KCHUNK || HAS_SINKS || DV % 32 != 0 || WG % 32 != 0)
#error "the combine's O_Q8 takes fixed key ranges without sinks or O_F16, DV % 32 == 0 and WG % 32 == 0"
#endif

// FE_KCHUNK (with FE_BR): the partials of `fe`'s adaptive key ranges; a row's block has ceil(L / FE_KCHUNK) of them (at most SPLITS),
// rows of one-range blocks were written directly. MULTI_SEQ: the block, its n_past and its length are the row's run's (seq and runs
// tables); with MIX_RUN the rows of shorter runs are the decode kernel's and stay as they are, as do rows outside every run (padding).
#ifndef FE_KCHUNK
#define FE_KCHUNK 0
#endif

#ifndef WG
#define WG 128
#endif

[shader("compute")]
[numthreads(WG, 1, 1)]
void combine(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform CombineParams p)
{
    uint h = gid.x, t = FOLDED_ROW(gid);
    if (t >= p.T)
    {
        return;   // past the rows of a folded grid
    }
#if FE_KCHUNK && MULTI_SEQ
    int* run = p.runs + p.seq[t * 4 + 3] * 4;
    uint local = t - uint(run[1]), qT = uint(run[2]);
    if (local >= qT || qT < uint(MIX_RUN))
    {
        return;
    }
    uint L = uint(run[3]) + min(qT, local / FE_BR * FE_BR + FE_BR);
#elif FE_KCHUNK
    uint L = p.rt[RT_N_PAST] + min(p.T, t / FE_BR * FE_BR + FE_BR);
#endif
#if FE_KCHUNK
    uint ranges = min(uint(SPLITS), (L + FE_KCHUNK - 1) / FE_KCHUNK);
    if (ranges <= 1)
    {
        return;
    }
#else
    const uint ranges = SPLITS;
#endif
    float wgt[SPLITS];
    float M = -1e30;
    [ForceUnroll] for (uint s = 0; s < SPLITS; s++) if (s < ranges) M = max(M, p.part[((uint64_t(s) * p.T + t) * HQ + h) * (DV + 2) + DV]);
    float den = 0;
#if HAS_SINKS
    float sk = p.sinks[h];
    M = max(M, sk);
    den = exp(sk - M);
#endif
    [ForceUnroll] for (uint s = 0; s < SPLITS; s++)
    {
        wgt[s] = 0;
        if (s < ranges)
        {
            float* ps = p.part + ((uint64_t(s) * p.T + t) * HQ + h) * (DV + 2);
            wgt[s] = exp(ps[DV] - M);
            den += wgt[s] * ps[DV + 1];
        }
    }
    float inv = 1.0 / den;
    float* orow = p.o + (uint64_t(t) * HQ + h) * DV;
#if O_Q8
    float qr = 1.0 / p.qs;
    uint lane = WaveGetLaneIndex();
    uint8_t* yrow = p.yq + uint64_t(t) * (uint64_t(HQ) * DV + uint64_t(HQ) * DV / 4);
    for (uint j = ltid.x; j < DV / 4; j += WG)
    {
        uint w = 0;
        int sum = 0;
        [ForceUnroll]
        for (uint c = 0; c < 4; c++)
        {
            uint d = 4 * j + c;
            float num = 0;
            [ForceUnroll] for (uint s = 0; s < SPLITS; s++) if (s < ranges) num += wgt[s] * p.part[((uint64_t(s) * p.T + t) * HQ + h) * (DV + 2) + d];
            float v = num * inv;
#if O_Q8 == 1
            orow[d] = v;
#endif
            int code = int(fe_q8_code(v, p.qs, qr));
            sum += code;
            w |= (uint(code) & 0xFF) << (8 * c);
        }
        sum += WaveReadLaneAt(sum, lane ^ 1);
        sum += WaveReadLaneAt(sum, lane ^ 2);
        sum += WaveReadLaneAt(sum, lane ^ 4);
        uint n = h * DV + 4 * j;
        *(uint*)(yrow + n) = w;
        if (j % 8 == 0)
        {
            *(float2*)(yrow + uint64_t(HQ) * DV + (n / 32) * 8) = float2(1.0, float(sum));
        }
    }
#else
    for (uint d = ltid.x; d < DV; d += WG)
    {
        float num = 0;
        [ForceUnroll] for (uint s = 0; s < SPLITS; s++) if (s < ranges) num += wgt[s] * p.part[((uint64_t(s) * p.T + t) * HQ + h) * (DV + 2) + d];
#if O_F16
        float v = num * inv;
        uint hv = f32tof16(v);
        *(uint16_t*)(p.oh + ((uint64_t(t) * HQ + h) * DV + d) * 2) = uint16_t(hv);
        if (abs(v) >= 32768.0) InterlockedMax(p.oh_flags[t], asuint(abs(v)));
        if (O_F16 == 1 || (hv & 0x7FFFu) >= 0x7800u) orow[d] = v;
#else
        orow[d] = num * inv;
#endif
    }
#endif
}

#else

#ifndef O_SPLIT
#define O_SPLIT 0
#endif
#ifndef O_H16
#define O_H16 0
#endif
// FMR_OH / FMR_QH (#2426; fm's register form FMT_REG over an f16 cache): see FMT_REG.
#ifndef FMR_OH
#define FMR_OH 0
#endif
#ifndef FMR_QH
#define FMR_QH 0
#endif
// O_F16 (#1813; bidirectional fa in one key range): fa writes the output's row-ranged f16 copy for the o projection as the combine does
// with key ranges (see the combine's O_F16): rows of HQ * DV halves, flags in oh_flags for rows with a value reaching 2^15, and with
// O_F16 2 only the f32 values whose f16 reaches 2^15.
#ifndef O_F16
#define O_F16 0
#endif
#if O_F16 && (!defined(KERNEL_FA) || FA_KSPLIT != 1 || FA_SPLIT || !FULL_ATTN || HAS_SINKS)
#error "O_F16 takes bidirectional fa without key ranges, sinks or split products"
#endif
struct Params
{
    float* q;
    uint8_t* kc;
    uint8_t* vc;
    float* o;
    float* part;
    float* sinks;
    uint* rt;
#if MULTI_SEQ
    int* seq;    // [T, 4] (slot, position, run length, run index) per query row
    int* runs;   // [U, 4] (slot, first row, row count, first position)
#endif
#if PAGED
    int* pages;  // [slots, PAGE_MB] block table of the paged cache
#endif
#if SPANS
    int* spans;  // [T, 2] (first key row, key count) per query row
#endif
#if SELECTED
    int* sel;    // [T, SEL_HEADS, SELECTED] key positions (COMP_ATTN: entries) per query row (and selection head)
#endif
#if COMP_ATTN
    uint8_t* cc; // compressed cache [entries, HKV, VRS]
#endif
#if HAS_MASK
    float* mask; // additive score mask (see HAS_MASK)
#endif
#if REL_BIAS
    float* relb; // [T, HQ, REL_BIAS] query-conditioned relative position bias by query - key distance
#endif
#if HAS_POS_BIAS
    float* posb; // [HQ, 2 * POS_BIAS_RANGE + 1] relative position bias by key - query distance (see HAS_POS_BIAS)
#endif
#if DIS_BIAS
    float* dreb; // [T, HQ, 2 * DIS_BIAS] disentangled relative bias: per row and head the c2p row, then the p2c row (see DIS_BIAS)
    int* disi;   // [2 * DIS_RANGE + 1] column of the clamped query - key row distance
#endif
#if LOOKAHEAD
    int* look;   // [T] rows of this pass each query row also sees after its own (Gemma 3's image rows; see LOOKAHEAD)
#endif
    uint* arrivals;   // DEC_FUSED_COMBINE: [T, DEC_GROUPS] split arrivals of `decode`, zero between launches (else unused)
#if O_SPLIT || O_H16 || FMR_OH
    uint8_t* ys;      // O_SPLIT (fe): the o projection's block-scaled (or block-split) rows of the output, FE_YS_ROW_BYTES per row;
                      // O_H16 (fe), FMR_OH (fm): its plain f16 rows, HQ * DV halves per row
#endif
#if O_Q8
    uint8_t* yq;      // O_Q8 (fe): the output's int8 codes as integer q8_1 rows (FE_YS_K + FE_YS_K / 4 bytes per row)
#endif
#if O_F16
    uint8_t* oh;      // O_F16 (fa): the output's row-ranged f16 copy, HQ * DV halves per row
    uint* oh_flags;   // O_F16: per row, the largest |value| of rows reaching 2^15 (cleared by f16_range_fixup)
#endif
    uint T;
    uint row0;   // first query row of this launch (long prefills are sliced into several launches)
#if CROSS_ATTN
    uint S;      // key rows (FULL_ATTN cross-attention: K/V are [S, HKV, D], independent of the T queries)
#endif
#if O_Q8
    float qs;    // O_Q8: the codes' quantization scale s (codes = Clip(Round(o / s), O_Q8_LO, O_Q8_HI))
#endif
#ifdef DEC_MIX_PARTS
    uint U;      // DEC_MIX_PARTS (decode / fa_mqa of a mixed step): runs of the step, the basis of its split count
#endif
#if KV_FP8_PT
    float kvks;  // f8e4m3 (#1975): the key cache's static per-tensor scale (codes of k / kvks; 1 for unit scales), see KV_PT_BIND
    float kvvs;  // the value cache's
#endif
};

#if LOOKAHEAD && LOOK_BLOCK
// Rows of the pass before query row t (of the whole pass) in its block, which it sees even beyond the window: the block starts at the
// first row r <= t whose limit r + look[r] reaches t (the limits never decrease over the pass, see LOOKAHEAD); 0 for a causal row.
uint look_back(int* look, uint t)
{
    uint lo = 0, hi = t;
    while (lo < hi)
    {
        uint mid = (lo + hi) / 2;
        if (mid + uint(look[mid]) >= t) hi = mid;
        else lo = mid + 1;
    }
    return t - lo;
}
#endif

#if HAS_MASK
// Offset in p.mask of the entry of query row t (head h) for key row keyBase, the first key row its kernel indexes the row from (the
// first key row of t's sequence in the batched form, else 0); one row serves every query without MASK_PER_ROW / MASK_HEADS.
uint64_t mask_row(uint T, uint S, uint t, uint h, uint keyBase)
{
#if MASK_HEADS
    // [HQ, SEQ_ROWS, SEQ_KEYS]: row t mod SEQ_ROWS of head h, columns of the sequence's own keys (which start at keyBase).
    return uint64_t(h * SEQ_ROWS + t % SEQ_ROWS) * SEQ_KEYS;
#elif MASK_PER_ROW
#if SEQ_ROWS && MASK_SEQ
    // Rows of SEQ_KEYS columns of the sequence's own keys (which start at keyBase).
    return uint64_t(t) * SEQ_KEYS;
#elif SEQ_ROWS
    return uint64_t(t) * (uint64_t(T / SEQ_ROWS) * SEQ_KEYS) + keyBase;
#elif CROSS_ATTN
    return uint64_t(t) * S + keyBase;
#else
    return uint64_t(t) * T + keyBase;
#endif
#else
    return keyBase;
#endif
}
#endif



#ifndef WG
#define WG 128
#endif
#define DPT ((DV + WG - 1) / WG)   // output dims per thread

groupshared float sQ[D];
groupshared float sP[WG];
#if SELECTED
groupshared uint sJ[WG];   // key position of every entry of the current chunk
#endif
#if COMP_ATTN
groupshared uint64_t sJ2[WG];   // compressed cache row (x HKV + head) of every entry of the current chunk
#endif
groupshared float sRed[WG / SG];

float reduce_max(float v, uint tid)
{
    v = WaveActiveMax(v);
    if (tid % SG == 0) sRed[tid / SG] = v;
    GroupMemoryBarrierWithGroupSync();
    float r = sRed[0];
#if SL_WGSL_LONG_CHAIN(WG / SG)
    for (uint i = 1; i < WG / SG; i++) r = max(r, sRed[i]);   // rolled: Tint's parser depth (#2166)
#else
    [ForceUnroll] for (uint i = 1; i < WG / SG; i++) r = max(r, sRed[i]);
#endif
    GroupMemoryBarrierWithGroupSync();
    return r;
}

float reduce_sum(float v, uint tid)
{
    v = WaveActiveSum(v);
    if (tid % SG == 0) sRed[tid / SG] = v;
    GroupMemoryBarrierWithGroupSync();
    float r = 0;
    [ForceUnroll] for (uint i = 0; i < WG / SG; i++) r += sRed[i];
    GroupMemoryBarrierWithGroupSync();
    return r;
}

float dot_k(uint8_t* kc, uint64_t rowElem)
{
    float s = 0;
#if D % 8 == 0
    [ForceUnroll]
    for (uint i = 0; i < D / 8; i++)
    {
        float k[8];
        unpack_kv8(load_kv8(kc, rowElem + i * 8, false), k);
        [ForceUnroll] for (uint e = 0; e < 8; e++) s += sQ[8 * i + e] * k[e];
    }
#else
    // Head sizes that are not a multiple of 8: key rows are not 16-byte aligned, so one element per load.
    for (uint i = 0; i < D; i++) s += sQ[i] * load_kv(kc, rowElem + i, false);
#endif
    return s;
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
    KV_PT_BIND(p)
#if PAGED
    g_pages = p.pages;
#endif
    uint h = gid.x;
#if SPLITS > 1
    uint t = gid.y + p.row0;   // grid z: the key ranges (few rows)
#else
    uint t = FOLDED_ROW(gid) + p.row0;
    if (t >= p.T)
    {
        return;   // past the rows of a folded grid
    }
#endif
    uint tid = ltid.x;
    uint hk = h / (HQ / HKV);
    uint64_t kvRow = 0;   // multi-sequence: first cache row (x HKV) of the query's slot
    uint keyBase = 0;     // batched form: first key row of the query's sequence
#if FULL_ATTN && SEQ_ROWS
    keyBase = t / SEQ_ROWS * SEQ_KEYS;
    kvRow = uint64_t(keyBase) * HKV;
    uint L = SEQ_KEYS;
#elif FULL_ATTN && SPANS
#if SPAN_PREFIX
    uint spBeg = uint(p.spans[t * 4 + 2]);
    uint L = spBeg + uint(p.spans[t * 4 + 3]);
#else
    uint spBeg = uint(p.spans[t * 2]);
    uint L = spBeg + uint(p.spans[t * 2 + 1]);
#endif
#if CAUSAL
    L = min(L, t + 1);
#endif
    L = max(L, spBeg);
#elif FULL_ATTN
#if CROSS_ATTN
    uint L = p.S;   // cross-attention: every query sees all S keys
#else
    uint L = p.T;   // bidirectional: every query sees all T keys (K/V are the dense [T, HKV, D] tensors of this launch)
#endif
#elif MULTI_SEQ
    uint L = uint(p.seq[t * 4 + 1]) + 1;
    kvRow = kv_base(uint(p.seq[t * 4]));
#else
    uint L = p.rt[RT_N_PAST] + t + 1;
#endif
#if FULL_ATTN && SEQ_ROWS
    uint qPos = t % SEQ_ROWS;   // batched form: j counts from the sequence's first key row, so does the query's position
#elif FULL_ATTN
    uint qPos = t;       // self-attention: query row t is key row t
#else
    uint qPos = L - 1;   // the query sits at the last visible key
#endif
#if ROW_WINDOW && !FULL_ATTN
    uint jLo = row_window_lo(t, p.seq, p.runs);
#elif WINDOW && !FULL_ATTN
    uint jLo = L > WINDOW ? L - WINDOW : 0;
#elif FULL_ATTN && SPANS
    uint jLo = spBeg;
#else
    uint jLo = 0;
#endif
#if WINDOW && FULL_ATTN
    jLo = max(jLo, qPos + 1 > WINDOW ? qPos + 1 - WINDOW : 0);
    L = max(jLo, min(L, qPos + WINDOW));
#endif
#if CHUNK && !FULL_ATTN
    jLo = max(jLo, (L - 1) / CHUNK * CHUNK);   // chunked attention: only the keys of the query's own chunk
#endif
#if LOOKAHEAD
    L += uint(p.look[t]);   // the later rows of the pass this row also sees
#if WINDOW && !FULL_ATTN && LOOK_BLOCK
    jLo = min(jLo, qPos - look_back(p.look, t));   // and the earlier rows of its block, even beyond the window
#endif
#endif
#if FULL_ATTN && SPAN_PREFIX
    // Prefix spans: keys are counted over the row's prefix span, then its own span; MAIN_KEY maps a count to the key row.
    uint pfBeg = uint(p.spans[t * 4]), pfEnd = pfBeg + uint(p.spans[t * 4 + 1]);
#if CAUSAL
    pfEnd = min(pfEnd, t + 1);
#endif
    uint pfLen = pfEnd > pfBeg ? pfEnd - pfBeg : 0, ownBeg = jLo;
    L = pfLen + (L - jLo);
    jLo = 0;
#define MAIN_KEY(i) ((i) < pfLen ? pfBeg + (i) : ownBeg + (i) - pfLen)
#else
#define MAIN_KEY(i) (i)
#endif
#if SPLITS > 1
    uint split = gid.z;
    uint span = L - jLo;
    uint per = (span + SPLITS - 1) / SPLITS;
    uint jBeg = jLo + min(span, split * per), jEnd = jLo + min(span, split * per + per);
#else
    uint jBeg = jLo, jEnd = L;
#endif
#if RAW_SELECTED && SPLITS > 1
    // Split-K over the selection's entries (#2659): ranges of whole WG-entry chunks, one per split; a range past the selection is empty
    // (m stays -1e30, l 0: no weight in the combine).
    {
        uint chunks = (uint(SELECTED) + WG - 1) / WG;
        uint perSel = (chunks + SPLITS - 1) / SPLITS * WG;
        jBeg = min(uint(SELECTED), split * perSel);
        jEnd = min(uint(SELECTED), jBeg + perSel);
    }
#elif RAW_SELECTED
    jBeg = 0;          // entries of the selection; L stays the visible key count
    jEnd = SELECTED;
#endif
    // The key loop holds barriers (WGSL uniformity, #2146).
    jBeg = SL_UNIFORM(jBeg);
    jEnd = SL_UNIFORM(jEnd);

    float* qr = p.q + uint64_t(t) * QS0 + uint64_t(h) * QS1;
    for (uint i = tid; i < D; i += WG) sQ[i] = qr[i] * SCALE;
    GroupMemoryBarrierWithGroupSync();
#if HAS_MASK
#if CROSS_ATTN
    float* maskRow = p.mask + mask_row(p.T, p.S, t, h, keyBase);
#else
    float* maskRow = p.mask + mask_row(p.T, 0, t, h, keyBase);
#endif
#endif

    float m = -1e30, l = 0;
    float acc[DPT];
    [ForceUnroll] for (int i = 0; i < DPT; i++) acc[i] = 0;

    for (uint c0 = jBeg; c0 < jEnd; c0 += WG)
    {
#if RAW_SELECTED
        int selected = c0 + tid < jEnd ? p.sel[(uint64_t(t) * SEL_HEADS + h / (HQ / SEL_HEADS)) * SELECTED + c0 + tid] : -1;
        bool valid = selected >= 0 && uint(selected) < L;
        uint j = valid ? uint(selected) : 0u;
        sJ[tid] = j;
#else
        uint j = MAIN_KEY(c0 + tid);
        bool valid = c0 + tid < jEnd;
#endif
        float s = -1e30;
        if (valid) s = dot_k(p.kc, K_ELEM(kv_key(kvRow, j), hk));
#if HAS_SOFTCAP
        if (valid) s = SOFTCAP * tanh(s / SOFTCAP);
#endif
#if HAS_SCORE_BIAS
        if (valid) s += SCORE_BIAS(h, j, qPos);
#endif
#if REL_BIAS
        if (valid && j <= qPos && qPos - j < REL_BIAS) s += p.relb[(uint64_t(t) * HQ + h) * REL_BIAS + (qPos - j)];
#endif
#if DIS_BIAS
        if (valid) s += dis_bias(p.dreb, p.disi, h, t, keyBase + j);
#endif
#if HAS_MASK
        if (valid) s += maskRow[j];
#endif
        float mc = reduce_max(s, tid);
        float mNew = max(m, mc);
        float pj = valid ? exp(s - mNew) : 0;
        sP[tid] = pj;
        float corr = exp(m - mNew);
        l = l * corr + reduce_sum(pj, tid);   // reduce_sum syncs, so sP is visible afterwards
        m = mNew;
        uint cnt = min(uint(WG), jEnd - c0);
#if RAW_SELECTED
        // A chunk without a valid entry (selection padding, positions the row cannot see yet) adds no value (#2659): mc is the chunk's
        // maximum from shared memory, the same in every thread, and no barrier follows before the next chunk's.
        if (mc <= -1e30)
        {
            cnt = 0;
        }
#endif
        [ForceUnroll]
        for (int di = 0; di < DPT; di++)
        {
            uint d = tid + di * WG;
            float a = acc[di] * corr;
            if (d < DV)
                for (uint jj = 0; jj < cnt; jj++)
#if RAW_SELECTED
                    a += sP[jj] * load_kv(p.vc, V_ELEM(kv_key(kvRow, sJ[jj]), hk) + d, true);
#else
                    a += sP[jj] * load_kv(p.vc, V_ELEM(kv_key(kvRow, MAIN_KEY(c0 + jj)), hk) + d, true);
#endif
            acc[di] = a;
        }
        GroupMemoryBarrierWithGroupSync();
    }

#if COMP_ATTN
    // The compressed entries of the complete windows (or the selected ones among them), continuing the online softmax.
#if MULTI_SEQ
    uint cSlot = uint(p.seq[t * 4]);
#else
    uint cSlot = 0;
#endif
    uint complete = SL_UNIFORM((qPos + 1) / KV_COMP);   // bounds the loop around the barriers (WGSL uniformity, #2146)
#if SELECTED
    uint cEnd = SELECTED;
#else
    uint cEnd = complete;
#endif
    for (uint c0 = 0; c0 < cEnd; c0 += WG)
    {
#if SELECTED
        int picked = c0 + tid < cEnd ? p.sel[(uint64_t(t) * SEL_HEADS + h / (HQ / SEL_HEADS)) * SELECTED + c0 + tid] : -1;
        bool valid = picked >= 0 && uint(picked) < complete;
        uint e = valid ? uint(picked) : 0u;
#else
        uint e = c0 + tid;
        bool valid = e < cEnd;
#endif
        uint64_t cRow = valid ? (seq_row_c(SEQ_PAGES(p), cSlot, e) * HKV + hk) : 0;
        sJ2[tid] = cRow;
        float s = -1e30;
        if (valid) s = dot_k(p.cc, cRow * D);
        float mc = reduce_max(s, tid);
        float mNew = max(m, mc);
        float pj = valid ? exp(s - mNew) : 0;
        sP[tid] = pj;
        float corr = exp(m - mNew);
        l = l * corr + reduce_sum(pj, tid);   // reduce_sum syncs, so sP and sJ2 are visible afterwards
        m = mNew;
        uint cnt = min(uint(WG), cEnd - c0);
        [ForceUnroll]
        for (int di = 0; di < DPT; di++)
        {
            uint d = tid + di * WG;
            float a = acc[di] * corr;
            if (d < DV)
                for (uint jj = 0; jj < cnt; jj++)
                    if (sP[jj] != 0) a += sP[jj] * load_kv(p.cc, sJ2[jj] * VRS + d, true);
            acc[di] = a;
        }
        GroupMemoryBarrierWithGroupSync();
    }
#endif

#if SPLITS > 1
    float* ps = p.part + ((uint64_t(split) * p.T + t) * HQ + h) * (DV + 2);
    [ForceUnroll]
    for (int di = 0; di < DPT; di++)
    {
        uint d = tid + di * WG;
        if (d < DV) ps[d] = acc[di];
    }
    if (tid == 0) { ps[DV] = m; ps[DV + 1] = l; }
#else
    float* orow = p.o + (uint64_t(t) * HQ + h) * DV;
#if HAS_SINKS
    {
        float sk = p.sinks[SINK_ROWS ? uint64_t(t) * HQ + h : h], mf = max(m, sk), cf = exp(m - mf);
        l = l * cf + exp(sk - mf);
        [ForceUnroll] for (int di = 0; di < DPT; di++) acc[di] *= cf;
    }
#endif
    float inv = l > 0 ? 1.0 / l : 0.0;
    [ForceUnroll]
    for (int di = 0; di < DPT; di++)
    {
        uint d = tid + di * WG;
        if (d < DV) orow[d] = acc[di] * inv;
    }
#endif
}

#if FA_SPLIT
// x as hi + lo: hi is x rounded to 11 significant bits (exact in f16 within its normal range), lo the remainder. The rounding
// works on the bits: compilers may fold a float(half(x)) round trip to x, which would leave lo = 0.
void fa_split(float x, out half hi, out half lo)
{
    float h = asfloat((asuint(x) + 0x1000u) & 0xFFFFE000u);
    hi = half(h);
    lo = half(x - h);
}
#endif

#if defined(KERNEL_FA) || defined(KERNEL_FSEL) || defined(KERNEL_FM)
// First element of head hk of K / V cache key j (kv_row / kv_key of base) for fa's and fsel's tile loads: rows rowStride wide, or with KV_STRIDED the
// strided rows of K_ELEM / V_ELEM (#1797: slices of a fused Q / K / V projection on Metal, which runs fa where others run fe; through
// kv_key, as a 64-bit division per key is a software routine on Apple GPUs: fa 262 -> 410 us per ViT-B/16 layer).
uint64_t fa_kv_elem(uint64_t base, uint j, uint hk, uint rowStride, bool values)
{
#if KV_STRIDED
    uint64_t r = kv_key(base, j);
    return values ? r * (KV_VS0) + uint64_t(hk) * (KV_VS1) : r * (KV_KS0) + uint64_t(hk) * (KV_KS1);
#else
    return (kv_row(base, j) + hk) * rowStride;
#endif
}
#endif

#ifdef KERNEL_FA
// ---------------------------------------------------------------------------------------------
// Flash attention for many queries (prefill) on tensor cores. A workgroup handles FA_BR consecutive queries of one
// head with 4 subgroups. Per FA_BC-key block: S = Q·Kᵀ with cooperative matrices (stored to shared memory), online
// softmax in scalar code — each thread owns the statistics of one query row and a quarter of its output row in
// registers, so rescaling rows is plain arithmetic — then P·V with cooperative matrices, staged through shared memory
// in FA_DC-wide chunks and accumulated into the registers. Causal: query t sees keys [0, n_past + t]; FULL_ATTN:
// every key of the launch (bidirectional); WINDOW: only the last WINDOW keys (FULL_ATTN: the symmetric window); HAS_SOFTCAP: capped
// scores; HAS_ALIBI / HAS_POS_BIAS: distance biases (SEQ_ROWS: within the sequence); DIS_BIAS: the disentangled bias (as `main`).
// Head sizes are zero-padded in shared memory (D to 16, DV to 64), so D % 8 == DV % 8 == 0 suffices.
// K/V: any KV_FMT (converted to f16 in shared memory). Requires padded D, DV <= 256 and 32-wide subgroups with quad operations.
using namespace linalg;
#define FA_BR 32
#define FA_BC 32
#define FA_T 128
#define FA_DP ((D + 15) / 16 * 16)
#define FA_DVP ((DV + 63) / 64 * 64)
#define FA_KVD (FA_DP > FA_DVP ? FA_DP : FA_DVP)
#define FA_QS (FA_DP + 8)
#define FA_KS (FA_KVD + 8)
#define FA_SS FA_BC
#define FA_PS (FA_BC + 8)
#define FA_DC 64
#define FA_NC (FA_DVP / FA_DC)
#if SL_TARGET_CUDA
#include "cuda_mma.slang"
typealias FaA = CuA16;
typealias FaB = CuB16;
typealias FaC = CuAccF;
#else
typealias FaA = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias FaB = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias FaC = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;
#endif
// FA_FRAG8 (DeviceFeatures.MatrixF16Small, Metal simdgroup_matrix): each 16x16 tile of S and of P·V is computed as 2 x 2 fragments of
// 8x8 over K steps of 8, with the same shared-memory layout and stores.
#ifndef FA_FRAG8
#define FA_FRAG8 0
#endif
#if FA_FRAG8
typealias Fa8A = CoopMat<half, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixA>;
typealias Fa8B = CoopMat<half, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixB>;
typealias Fa8C = CoopMat<float, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixAccumulator>;
#endif

groupshared half faQ[FA_BR * FA_QS];
groupshared half faKV[FA_BC * FA_KS];
groupshared float faS[FA_BR * FA_SS];
groupshared half faP[FA_BR * FA_PS];
#ifndef FA_TM
#define FA_TM 0
#endif
#if !FA_TM
groupshared float faO[FA_BR * FA_DC];
#endif
// Single f16 products (not FA_SPLIT) store P · FA_PH (#1813): the probabilities are relative to the block's running maximum, and below
// f16's normal range (6.1e-5) they are multiples of 2^-24 (e^-15 rounds 2.6 % low), so keys far below the row's largest score lost
// precision, the more so in one long key range (ViT-B/16 fp16 batch 8 on the M6, error vs an exact run: 5.6e-4 -> 3.3e-4 RMS without key
// ranges, 7.0e-4 -> 4.9e-4 with 2). A power of two keeps normal P bit-identical; the accumulators carry the factor, and the row sum is
// taken times FA_PH where it divides them (the output's 1 / l, the FA_KSPLIT partial's l). P <= 1, so P · 2^14 stays below f16's 65504.
#if FA_SPLIT
#define FA_PH 1.0
#else
#define FA_PH 16384.0
#endif
#if FA_SPLIT
groupshared half faQl[FA_BR * FA_QS];   // lo parts (FA_SPLIT)
groupshared half faKVl[FA_BC * FA_KS];
groupshared half faPl[FA_BR * FA_PS];
#define FA_P_SCALE 4096.0
// Power-of-two scales (split_scale_outside) of each query row, each key row of the K tile and the V tile as a whole whose largest
// magnitude is outside [2^-6, 2^15), applied before the f16 split so neither part over- or underflows (as fe's). One array of f32 bits (separate groupshared scalars here gave wrong
// results): FA_BR query row scales, FA_BC key row maxima, FA_BC inverse key row scales, the V tile's maximum and inverse scale, and
// (FA_TM) the largest V magnitude of the block so far.
groupshared uint faScales[FA_BR + 2 * FA_BC + 3];
#define FA_QSCALE (0)
#define FA_KMAX (FA_BR)
#define FA_KINV (FA_BR + FA_BC)
#define FA_VMAX (FA_BR + 2 * FA_BC)
#define FA_VINV (FA_BR + 2 * FA_BC + 1)
#define FA_VSEEN (FA_BR + 2 * FA_BC + 2)
// FA_TM folds the V tile's scale into the carried accumulators (see FA_TM), so there the scale comes from the largest V magnitude of
// the block's tiles so far (FA_VSEEN, never cleared) instead of the tile's own, capped at 2^100: the carried values times the scale
// then stay below (keys so far) · 2^15 · FA_P_SCALE. A tile's own scale overflowed them (#1582): an all-zero V tile (keys between
// packed spans, unwritten state rows) has the scale 2^126, and 2^126 · FA_P_SCALE is inf — inf outputs for rows that had seen keys,
// NaN (0 · inf) for rows that had not. A tile far smaller than an earlier one keeps that tile's scale (its lo parts lose bits to
// f16's subnormals, as values far below their tile's largest do).
#define FA_TM_VSCALE_MAX 1.2676506e30   // 2^100
#endif

#if FA_TM
// FA_TM (#1140; DeviceFeatures.MatrixTensorOps: Metal 4 mpp::tensor_ops::matmul2d on the M5 / M6 matrix units, in place of FA_FRAG8): both
// products of a key tile as tensor operations of the workgroup's 4 SIMD-groups over the same threadgroup tiles: S = Q·Kᵀ stored to faS as
// f32 (FA_SPLIT: lo·hi, hi·lo and hi·hi accumulated on a cooperative tensor first), the softmax unchanged except that each row's
// correction goes to faR, and O += P·V on a 32 x FA_KVD cooperative tensor whose elements (FAT_CAP per thread) are carried in a thread array
// between tiles and rescaled per row before each product (as fm FM_TM; FA_SPLIT: the V tile's scale folded into that rescale and undone after
// the product, so the carried values stay in output units). No faO staging: the store writes the cooperative tensor clipped to the block's
// rows and DV columns (the output, or the FA_KSPLIT partial). V is staged FA_KVD wide (zero past DV) since the product spans all of KS - 8.
// The prelude takes KS / QS / PS from the 1-D array types (FA_BR = FA_BC = 32 rows; Slang cannot splice macros into __intrinsic_asm text).
// Elements per thread: BQ * roundup(N, 64) / 128 for 4 SIMD-groups on the M6 (measured as bench/results/s315/capacity.swift with 4).
#define FAT_CAP (FA_BR * ((FA_KVD + 63) / 64 * 64) / FA_T)
groupshared float faR[FA_BR];   // per-row factor of the carried accumulators

#define FAT_PRELUDE R"(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
namespace sl_fat
{
typedef metal::tensor<threadgroup half, metal::dextents<int32_t, 2>, metal::tensor_inline> TH;
typedef metal::tensor<threadgroup float, metal::dextents<int32_t, 2>, metal::tensor_inline> TF;
using qk_op = mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(32, 32, static_cast<int>(metal::dynamic_extent), false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply), metal::execution_simdgroups<4>>;
using qk_acc_op = mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(32, 32, static_cast<int>(metal::dynamic_extent), false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), metal::execution_simdgroups<4>>;
template <int N>
using pv_op = mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(32, N, 32, false, false, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), metal::execution_simdgroups<4>>;
}
// Elements past CAP get NaN instead of stale registers should a chip report a larger capacity (as sl_fmt_cap_guard, #913).
template <size_t CAP, typename C>
static inline void sl_fat_cap_guard(thread C& c)
{
    for (int i = int(CAP); i < int(c.get_capacity()); i++) c[i] = NAN;
}
// s = q[:, :dp] · k[:, :dp]^T (32 x 32, f32)
template <size_t QT, size_t KT>
static inline void sl_fat_qk(threadgroup metal::array<half, QT>& q, threadgroup metal::array<half, KT>& k, threadgroup metal::array<float, 32 * 32>& s, int dp)
{
    sl_fat::qk_op mm;
    auto tq = sl_fat::TH(&q[0], metal::dextents<int32_t, 2>(dp, 32), metal::array<int, 2>({1, int(QT / 32)}));
    auto tk = sl_fat::TH(&k[0], metal::dextents<int32_t, 2>(dp, 32), metal::array<int, 2>({1, int(KT / 32)}));
    auto ts = sl_fat::TF(&s[0], metal::dextents<int32_t, 2>(32, 32), metal::array<int, 2>({1, 32}));
    mm.run(tq, tk, ts);
}
// s = ql · k^T + q · kl^T + q · k^T (FA_SPLIT)
template <size_t QT, size_t KT>
static inline void sl_fat_qk3(threadgroup metal::array<half, QT>& q, threadgroup metal::array<half, QT>& ql, threadgroup metal::array<half, KT>& k,
    threadgroup metal::array<half, KT>& kl, threadgroup metal::array<float, 32 * 32>& s, int dp)
{
    sl_fat::qk_acc_op mm;
    auto ext = metal::dextents<int32_t, 2>(dp, 32);
    auto tq = sl_fat::TH(&q[0], ext, metal::array<int, 2>({1, int(QT / 32)}));
    auto tql = sl_fat::TH(&ql[0], ext, metal::array<int, 2>({1, int(QT / 32)}));
    auto tk = sl_fat::TH(&k[0], ext, metal::array<int, 2>({1, int(KT / 32)}));
    auto tkl = sl_fat::TH(&kl[0], ext, metal::array<int, 2>({1, int(KT / 32)}));
    auto ts = sl_fat::TF(&s[0], metal::dextents<int32_t, 2>(32, 32), metal::array<int, 2>({1, 32}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(tq), decltype(tk), float>();
    for (int i = 0; i < int(c.get_capacity()); i++) c[i] = 0.0f;
    mm.run(tql, tk, c);
    mm.run(tq, tkl, c);
    mm.run(tq, tk, c);
    c.store(ts);
}
// acc = (diag(r) acc · pre + p · v) · post over the KS - 8 staged columns of v
template <size_t PT, size_t KT, size_t CAP>
static inline void sl_fat_pv(threadgroup metal::array<half, PT>& p, threadgroup metal::array<half, KT>& v, threadgroup metal::array<float, 32>& r,
    thread metal::array<float, CAP>& acc, float pre, float post)
{
    sl_fat::pv_op<int(KT / 32) - 8> mm;
    auto tp = sl_fat::TH(&p[0], metal::dextents<int32_t, 2>(32, 32), metal::array<int, 2>({1, int(PT / 32)}));
    auto tv = sl_fat::TH(&v[0], metal::dextents<int32_t, 2>(int(KT / 32) - 8, 32), metal::array<int, 2>({1, int(KT / 32)}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(tp), decltype(tv), float>();
    int n = metal::min(int(CAP), int(c.get_capacity()));
    for (int i = 0; i < n; i++) c[i] = c.is_valid_element(i) ? acc[i] * r[c.get_multidimensional_index(i)[1]] * pre : 0.0f;
    sl_fat_cap_guard<CAP>(c);
    mm.run(tp, tv, c);
    for (int i = 0; i < n; i++) acc[i] = c[i] * post;
}
// The same with pl · v + p · vl + p · v (FA_SPLIT)
template <size_t PT, size_t KT, size_t CAP>
static inline void sl_fat_pv3(threadgroup metal::array<half, PT>& p, threadgroup metal::array<half, PT>& pl, threadgroup metal::array<half, KT>& v,
    threadgroup metal::array<half, KT>& vl, threadgroup metal::array<float, 32>& r, thread metal::array<float, CAP>& acc, float pre, float post)
{
    sl_fat::pv_op<int(KT / 32) - 8> mm;
    auto pe = metal::dextents<int32_t, 2>(32, 32);
    auto ve = metal::dextents<int32_t, 2>(int(KT / 32) - 8, 32);
    auto tp = sl_fat::TH(&p[0], pe, metal::array<int, 2>({1, int(PT / 32)}));
    auto tpl = sl_fat::TH(&pl[0], pe, metal::array<int, 2>({1, int(PT / 32)}));
    auto tv = sl_fat::TH(&v[0], ve, metal::array<int, 2>({1, int(KT / 32)}));
    auto tvl = sl_fat::TH(&vl[0], ve, metal::array<int, 2>({1, int(KT / 32)}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(tp), decltype(tv), float>();
    int n = metal::min(int(CAP), int(c.get_capacity()));
    for (int i = 0; i < n; i++) c[i] = c.is_valid_element(i) ? acc[i] * r[c.get_multidimensional_index(i)[1]] * pre : 0.0f;
    sl_fat_cap_guard<CAP>(c);
    mm.run(tpl, tv, c);
    mm.run(tp, tvl, c);
    mm.run(tp, tv, c);
    for (int i = 0; i < n; i++) acc[i] = c[i] * post;
}
// o[row * stride + col] = acc * r[row] for row < rows, col < cols
template <size_t KT, size_t CAP>
static inline void sl_fat_store(threadgroup metal::array<half, KT>& v, threadgroup metal::array<float, 32>& r, thread metal::array<float, CAP>& acc,
    device float* o, int rows, int cols, int stride)
{
    sl_fat::pv_op<int(KT / 32) - 8> mm;
    auto c = mm.template get_destination_cooperative_tensor<sl_fat::TH, sl_fat::TH, float>();
    int n = metal::min(int(CAP), int(c.get_capacity()));
    for (int i = 0; i < n; i++) c[i] = c.is_valid_element(i) ? acc[i] * r[c.get_multidimensional_index(i)[1]] : 0.0f;
    sl_fat_cap_guard<CAP>(c);
    auto to = metal::tensor(o, metal::dextents<int32_t, 2>(cols, rows), metal::array<int, 2>({1, stride}));
    c.store(to);
}
// The same as the row-ranged f16 copy oh (O_F16, #1813): flags[row] raised to |value| for values reaching 2^15, and o written where
// mode is 1 or the value's f16 reaches 2^15.
template <size_t KT, size_t CAP>
static inline void sl_fat_store_f16(threadgroup metal::array<half, KT>& v, threadgroup metal::array<float, 32>& r, thread metal::array<float, CAP>& acc,
    device float* o, device uint8_t* ohb, device uint* flags, int rows, int cols, int stride, int mode)
{
    sl_fat::pv_op<int(KT / 32) - 8> mm;
    auto c = mm.template get_destination_cooperative_tensor<sl_fat::TH, sl_fat::TH, float>();
    device half* oh = (device half*)ohb;
    int n = metal::min(int(CAP), int(c.get_capacity()));
    for (int i = 0; i < n; i++)
    {
        if (!c.is_valid_element(i)) continue;
        auto idx = c.get_multidimensional_index(i);
        int col = int(idx[0]), row = int(idx[1]);
        if (row >= rows || col >= cols) continue;
        float x = acc[i] * r[row];
        half hx = half(x);
        oh[row * stride + col] = hx;
        if (metal::fabs(x) >= 32768.0f) metal::atomic_fetch_max_explicit((device metal::atomic_uint*)&flags[row], as_type<uint>(metal::fabs(x)), metal::memory_order_relaxed);
        if (mode == 1 || (as_type<ushort>(hx) & 0x7FFFu) >= 0x7800u) o[row * stride + col] = x;
    }
}
)"

void fat_qk(__constref groupshared half[FA_BR * FA_QS] q, __constref groupshared half[FA_BC * FA_KS] k, __constref groupshared float[FA_BR * FA_SS] s, int dp)
{
    __target_switch { case metal: __requirePrelude(FAT_PRELUDE); __intrinsic_asm "sl_fat_qk(*($0), *($1), *($2), $3)"; }
}
void fat_pv(__constref groupshared half[FA_BR * FA_PS] pr, __constref groupshared half[FA_BC * FA_KS] v, __constref groupshared float[FA_BR] r,
            inout float acc[FAT_CAP], float pre, float post)
{
    __target_switch { case metal: __requirePrelude(FAT_PRELUDE); __intrinsic_asm "sl_fat_pv(*($0), *($1), *($2), *($3), $4, $5)"; }
}
#if FA_SPLIT
void fat_qk3(__constref groupshared half[FA_BR * FA_QS] q, __constref groupshared half[FA_BR * FA_QS] ql, __constref groupshared half[FA_BC * FA_KS] k,
             __constref groupshared half[FA_BC * FA_KS] kl, __constref groupshared float[FA_BR * FA_SS] s, int dp)
{
    __target_switch { case metal: __requirePrelude(FAT_PRELUDE); __intrinsic_asm "sl_fat_qk3(*($0), *($1), *($2), *($3), *($4), $5)"; }
}
void fat_pv3(__constref groupshared half[FA_BR * FA_PS] pr, __constref groupshared half[FA_BR * FA_PS] pl, __constref groupshared half[FA_BC * FA_KS] v,
             __constref groupshared half[FA_BC * FA_KS] vl, __constref groupshared float[FA_BR] r, inout float acc[FAT_CAP], float pre, float post)
{
    __target_switch { case metal: __requirePrelude(FAT_PRELUDE); __intrinsic_asm "sl_fat_pv3(*($0), *($1), *($2), *($3), *($4), *($5), $6, $7)"; }
}
#endif
void fat_store(__constref groupshared half[FA_BC * FA_KS] v, __constref groupshared float[FA_BR] r, inout float acc[FAT_CAP], float* o, int rows, int cols, int stride)
{
    __target_switch { case metal: __requirePrelude(FAT_PRELUDE); __intrinsic_asm "sl_fat_store(*($0), *($1), *($2), $3, $4, $5, $6)"; }
}
void fat_store_f16(__constref groupshared half[FA_BC * FA_KS] v, __constref groupshared float[FA_BR] r, inout float acc[FAT_CAP], float* o, uint8_t* oh,
                   uint* flags, int rows, int cols, int stride, int mode)
{
    __target_switch { case metal: __requirePrelude(FAT_PRELUDE); __intrinsic_asm "sl_fat_store_f16(*($0), *($1), *($2), $3, $4, $5, $6, $7, $8, $9)"; }
}
#endif

// Rows j0.. of K or V (dim columns of rows rowStride wide, zero-padded to dimP) into faKV as f16 (FA_SPLIT: hi parts in faKV,
// lo parts in faKVl); rows >= L are zero.
void fa_load_kv(uint8_t* cache, uint64_t kvRow, uint j0, uint L, uint hk, uint dim, uint rowStride, uint dimP, uint tid, bool values)
{
    uint per = dimP / 8;
#if FA_SPLIT
    // FA_SPLIT: the maxima first (per key row, or over the V tile; cleared by the other operand's load), then the
    // scaled parts.
    float vmax = 0;
    for (uint i = tid; i < FA_BC * per; i += FA_T)
    {
        uint r = i / per, c = (i % per) * 8;
        uint j = j0 + r;
        if (j < L && c < dim)
        {
            float v[8];
            unpack_kv8(load_kv8(cache, fa_kv_elem(kvRow, j, hk, rowStride, values) + c, values), v);
            float a = 0;
            [ForceUnroll] for (uint e = 0; e < 8; e++) a = max(a, abs(v[e]));
            if (values) vmax = max(vmax, a); else InterlockedMax(faScales[FA_KMAX + r], asuint(a));
        }
    }
    if (values)
    {
        vmax = WaveActiveMax(vmax);
#if FA_TM
        if (WaveIsFirstLane()) InterlockedMax(faScales[FA_VSEEN], asuint(vmax));
#else
        if (WaveIsFirstLane()) InterlockedMax(faScales[FA_VMAX], asuint(vmax));
#endif
    }
    GroupMemoryBarrierWithGroupSync();
#if FA_TM
    float vScale = min(split_scale_outside(asfloat(faScales[FA_VSEEN])), FA_TM_VSCALE_MAX);
#else
    float vScale = split_scale_outside(asfloat(faScales[FA_VMAX]));
#endif
    if (values && tid == 0) faScales[FA_VINV] = asuint(1.0 / vScale);
    // Each operand's maxima were last read before the barrier ahead of this load.
    if (values) { for (uint r = tid; r < FA_BC; r += FA_T) faScales[FA_KMAX + r] = 0; }
    else if (tid == 0) faScales[FA_VMAX] = 0;
#endif
    for (uint i = tid; i < FA_BC * per; i += FA_T)
    {
        uint r = i / per, c = (i % per) * 8;
        uint j = j0 + r;
        uint o = r * FA_KS + c;
        if (j < L && c < dim)
        {
            float v[8];
            unpack_kv8(load_kv8(cache, fa_kv_elem(kvRow, j, hk, rowStride, values) + c, values), v);
#if FA_SPLIT
            float scale = values ? vScale : split_scale_outside(asfloat(faScales[FA_KMAX + r]));
            if (!values && c == 0) faScales[FA_KINV + r] = asuint(1.0 / scale);
#endif
            [ForceUnroll]
            for (uint e = 0; e < 8; e++)
            {
#if FA_SPLIT
                fa_split(v[e] * scale, faKV[o + e], faKVl[o + e]);
#else
                faKV[o + e] = half(v[e]);
#endif
            }
        }
        else
        {
            [ForceUnroll]
            for (uint e = 0; e < 8; e++)
            {
                faKV[o + e] = 0.0h;
#if FA_SPLIT
                faKVl[o + e] = 0.0h;
#endif
            }
        }
    }
}

[shader("compute")]
[numthreads(FA_T, 1, 1)]
void fa(uint3 grid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
#if FULL_ATTN && SEQ_ROWS
    uint3 gid = SEQ_UNFOLD(grid, FA_BR);
    if (gid.z >= SEQ_UNITS(p)) return;
#else
    uint3 gid = grid;
#endif
    KV_PT_BIND(p)
#if PAGED
    g_pages = p.pages;
#endif
    uint h = gid.x, t0 = gid.y * FA_BR;
    uint tid = ltid.x, sg = tid / 32;
    uint hk = h / (HQ / HKV);
    uint64_t kvRow = 0;
    uint qT = p.T, qRow0 = 0;   // query rows of this sequence; first global row
    uint keyBase = 0;           // batched form: first key row of the sequence
#if FULL_ATTN && SEQ_ROWS
    // Batched form: workgroup (h, blk, b) handles query tile blk of sequence b (grid z = sequences).
    uint nPast = 0;
    qT = SEQ_ROWS; qRow0 = gid.z / FA_KSPLIT * SEQ_ROWS; keyBase = gid.z / FA_KSPLIT * SEQ_KEYS;
    kvRow = uint64_t(keyBase) * HKV;
#elif FULL_ATTN
    uint nPast = 0;
#elif MULTI_SEQ
    // Blocks never straddle sequences: workgroup (h, blk, u) handles query tile blk of run u (grid z = runs,
    // y = tiles of the longest possible run); tiles past a run's end exit.
    uint u = gid.z, blk = gid.y;
    int4 run = int4(p.runs[u * 4], p.runs[u * 4 + 1], p.runs[u * 4 + 2], p.runs[u * 4 + 3]);
    if (blk * FA_BR >= uint(run.z)) return;
#if MIX_RUN > 0
    if (uint(run.z) < MIX_RUN) return;
#endif
    t0 = blk * FA_BR; qT = uint(run.z); qRow0 = uint(run.y);
    uint nPast = uint(run.w);
    kvRow = kv_base(uint(run.x));
#else
    uint nPast = p.rt[RT_N_PAST];
#endif

#if FA_SPLIT
    for (uint r = tid; r < FA_BR; r += FA_T)
    {
        uint t = t0 + r;
        float a = 0;
        for (uint d = 0; d < D; d++) a = max(a, t < qT ? abs(p.q[uint64_t(qRow0 + t) * QS0 + uint64_t(h) * QS1 + d]) : 0.0);
        faScales[FA_QSCALE + r] = asuint(split_scale_outside(a));
    }
    for (uint r = tid; r < FA_BC; r += FA_T) faScales[FA_KMAX + r] = 0;
    if (tid == 0) faScales[FA_VMAX] = 0;
    if (tid == 0) faScales[FA_VSEEN] = 0;
    GroupMemoryBarrierWithGroupSync();
#endif
    for (uint i = tid; i < FA_BR * FA_DP; i += FA_T)
    {
        uint r = i / FA_DP, d = i % FA_DP, t = t0 + r;
#if FA_SPLIT
        // Times the row's power-of-two scale, without SCALE (applied to the f32 scores), so small entries keep their lo parts.
        float x = t < qT && d < D ? p.q[uint64_t(qRow0 + t) * QS0 + uint64_t(h) * QS1 + d] * asfloat(faScales[FA_QSCALE + r]) : 0.0;
        fa_split(x, faQ[r * FA_QS + d], faQl[r * FA_QS + d]);
#else
        faQ[r * FA_QS + d] = half(t < qT && d < D ? p.q[uint64_t(qRow0 + t) * QS0 + uint64_t(h) * QS1 + d] * SCALE : 0.0);
#endif
    }

    uint row = tid / 4, sub = tid % 4;
    uint tq = t0 + row;
    bool rowValid = tq < qT;
#if HAS_SCORE_BIAS
    uint faQueryPos = nPast + tq;   // FULL_ATTN: nPast = 0, the row itself
#endif
    float m = -1e30, l = 0;
#if FA_TM
    float acc[FAT_CAP];   // the output cooperative tensor's elements of this thread
    [ForceUnroll] for (uint i = 0; i < FAT_CAP; i++) acc[i] = 0;
#else
    float o[FA_NC * 16];   // output dims c * FA_DC + sub * 16 + e
    [ForceUnroll] for (uint i = 0; i < FA_NC * 16; i++) o[i] = 0;
#endif
#if FULL_ATTN && SPANS
    // Packed sequences: the block's key range is the union of its rows' spans; each row masks to its own span.
    uint rowBeg = 0, rowEnd = 0, jMin = 0xFFFFFFFFu, jMax = 0;
#if SPAN_PREFIX
    uint rowPBeg = 0, rowPEnd = 0, pMin = 0xFFFFFFFFu, pMax = 0;   // the same for the prefix spans
#endif
    for (uint r = 0; r < FA_BR; r++)
    {
        uint t = t0 + r;
        if (t >= qT) break;
#if SPAN_PREFIX
        uint pb = uint(p.spans[t * 4]), pe = pb + uint(p.spans[t * 4 + 1]);
#if CAUSAL
        pe = min(pe, t + 1);
#endif
        if (r == row) { rowPBeg = pb; rowPEnd = pe; }
        if (pe > pb) { pMin = min(pMin, pb); pMax = max(pMax, pe); }
        uint b = uint(p.spans[t * 4 + 2]), e = b + uint(p.spans[t * 4 + 3]);
#else
        uint b = uint(p.spans[t * 2]), e = b + uint(p.spans[t * 2 + 1]);
#endif
#if CAUSAL
        e = min(e, t + 1);
#endif
#if WINDOW
        b = max(b, t + 1 > WINDOW ? t + 1 - WINDOW : 0);
        e = min(e, t + WINDOW);
#endif
        if (r == row) { rowBeg = b; rowEnd = e; }
        if (e > b) { jMin = min(jMin, b); jMax = max(jMax, e); }
    }
    if (jMin >= jMax) { jMin = 0; jMax = 0; }
    uint L = jMax, jFirst = jMin / FA_BC * FA_BC;
#if SPAN_PREFIX
    // The block's key tiles: those of the lower of the two unions, then those of the higher one; the tiles between them are skipped
    // (an overlap of the unions leaves no gap, every tile is read once).
    uint gapLo = 0xFFFFFFFFu, gapHi = 0;
    if (pMin < pMax)
    {
        if (jMin >= jMax)
        {
            jFirst = pMin / FA_BC * FA_BC;
            L = pMax;
        }
        else
        {
            uint loEnd = pMin < jMin ? pMax : jMax, hiBeg = pMin < jMin ? jMin : pMin;
            jFirst = min(pMin, jMin) / FA_BC * FA_BC;
            L = max(pMax, jMax);
            gapLo = (loEnd + FA_BC - 1) / FA_BC * FA_BC;
            gapHi = hiBeg / FA_BC * FA_BC;
        }
    }
#endif
#else
#if FULL_ATTN && SEQ_ROWS
    uint L = SEQ_KEYS, rowEnd = SEQ_KEYS;
#elif FULL_ATTN
#if CROSS_ATTN
    uint L = p.S, rowEnd = p.S;
#else
    uint L = p.T, rowEnd = p.T;
#endif
#else
    uint L = nPast + min(qT, t0 + FA_BR);   // keys needed by the block's last query
    uint rowEnd = nPast + tq + 1;            // this row's causal end
#endif
#if WINDOW && !FULL_ATTN
    uint rowBeg = rowEnd > WINDOW ? rowEnd - WINDOW : 0;
    uint jFirst = nPast + t0 + 1 > WINDOW ? (nPast + t0 + 1 - WINDOW) / FA_BC * FA_BC : 0;   // first query's window
#elif WINDOW
    uint rowBeg = tq + 1 > WINDOW ? tq + 1 - WINDOW : 0, jFirst = 0;   // symmetric window around this row
    rowEnd = min(rowEnd, tq + WINDOW);
#else
    uint rowBeg = 0, jFirst = 0;
#endif
#if CHUNK && !FULL_ATTN
    rowBeg = max(rowBeg, rowEnd > 0 ? (rowEnd - 1) / CHUNK * CHUNK : 0);       // chunked attention: this row's chunk
    jFirst = max(jFirst, (nPast + t0) / CHUNK * CHUNK / FA_BC * FA_BC);           // the block's first query's chunk
#endif
#if LOOKAHEAD && !FULL_ATTN
    // Rows that see later rows of the pass: the limits are non-decreasing within a run, so the block's last row has the largest.
    rowEnd += uint(p.look[qRow0 + min(tq, qT - 1)]);
    L += uint(p.look[qRow0 + min(qT, t0 + FA_BR) - 1]);
#if WINDOW && LOOK_BLOCK
    // With a window the earlier rows of a row's block stay visible; block starts never decrease either, so the first row's is the lowest.
    rowBeg = min(rowBeg, nPast + min(tq, qT - 1) - look_back(p.look, qRow0 + min(tq, qT - 1)));
    jFirst = min(jFirst, (nPast + t0 - look_back(p.look, qRow0 + t0)) / FA_BC * FA_BC);
#endif
#endif
#endif
#if HAS_MASK
#if CROSS_ATTN
    float* maskRow = p.mask + mask_row(p.T, p.S, qRow0 + min(tq, qT - 1), h, keyBase);
#else
    float* maskRow = p.mask + mask_row(p.T, 0, qRow0 + min(tq, qT - 1), h, keyBase);
#endif
#endif
#if FA_KSPLIT > 1
    uint ksplit = gid.z % FA_KSPLIT;
    uint kPer = ((L - jFirst + FA_KSPLIT - 1) / FA_KSPLIT + FA_BC - 1) / FA_BC * FA_BC;
    uint jStart = min(L, jFirst + ksplit * kPer), jStop = min(L, jStart + kPer);
#else
    uint jStart = jFirst, jStop = L;
#endif
    GroupMemoryBarrierWithGroupSync();

    for (uint j0 = jStart; j0 < jStop; j0 += FA_BC)
    {
#if FULL_ATTN && SPANS && SPAN_PREFIX
        if (j0 >= gapLo && j0 < gapHi) j0 = gapHi;   // block-uniform: past the tiles between the prefix and the own keys
        if (j0 >= jStop) break;
#endif
        fa_load_kv(p.kc, kvRow, j0, L, hk, D, D, FA_DP, tid, false);
        GroupMemoryBarrierWithGroupSync();

        // S: subgroup sg computes rows (sg / 2) * 16, keys (sg % 2) * 16 (FA_TM: the 4 SIMD-groups together).
#if FA_TM && FA_SPLIT
        fat_qk3(faQ, faQl, faKV, faKVl, faS, int(FA_DP));
#elif FA_TM
        fat_qk(faQ, faKV, faS, int(FA_DP));
#elif FA_FRAG8
        {
            Fa8C s8[2][2];
            [ForceUnroll] for (uint i = 0; i < 2; i++) [ForceUnroll] for (uint jj = 0; jj < 2; jj++) s8[i][jj] = Fa8C(0.0);
            uint qa = (sg / 2) * 16 * FA_QS, kb = (sg % 2) * 16 * FA_KS;
            [ForceUnroll]
            for (uint k = 0; k < FA_DP; k += 8)
            {
                Fa8A a[2];
                Fa8B b[2];
                [ForceUnroll] for (uint i = 0; i < 2; i++) a[i] = Fa8A.Load<CoopMatMatrixLayout.RowMajor>(faQ, qa + i * 8 * FA_QS + k, FA_QS);
                [ForceUnroll] for (uint jj = 0; jj < 2; jj++) b[jj] = Fa8B.Load<CoopMatMatrixLayout.ColumnMajor>(faKV, kb + jj * 8 * FA_KS + k, FA_KS);
#if FA_SPLIT
                Fa8A al[2];
                Fa8B bl[2];
                [ForceUnroll] for (uint i = 0; i < 2; i++) al[i] = Fa8A.Load<CoopMatMatrixLayout.RowMajor>(faQl, qa + i * 8 * FA_QS + k, FA_QS);
                [ForceUnroll] for (uint jj = 0; jj < 2; jj++) bl[jj] = Fa8B.Load<CoopMatMatrixLayout.ColumnMajor>(faKVl, kb + jj * 8 * FA_KS + k, FA_KS);
                [ForceUnroll] for (uint i = 0; i < 2; i++) [ForceUnroll] for (uint jj = 0; jj < 2; jj++)
                {
                    s8[i][jj] = coopMatMulAdd<float, false>(al[i], b[jj], s8[i][jj]);
                    s8[i][jj] = coopMatMulAdd<float, false>(a[i], bl[jj], s8[i][jj]);
                }
#endif
                [ForceUnroll] for (uint i = 0; i < 2; i++) [ForceUnroll] for (uint jj = 0; jj < 2; jj++) s8[i][jj] = coopMatMulAdd<float, false>(a[i], b[jj], s8[i][jj]);
            }
            [ForceUnroll] for (uint i = 0; i < 2; i++) [ForceUnroll] for (uint jj = 0; jj < 2; jj++)
                s8[i][jj].Store<CoopMatMatrixLayout.RowMajor>(faS, ((sg / 2) * 16 + i * 8) * FA_SS + (sg % 2) * 16 + jj * 8, FA_SS);
        }
#else
        {
            FaC sacc = FaC(0.0);
            uint qa = (sg / 2) * 16 * FA_QS, kb = (sg % 2) * 16 * FA_KS;
            [ForceUnroll]
            for (uint k = 0; k < FA_DP; k += 16)
            {
                FaA a = FaA.Load<CoopMatMatrixLayout.RowMajor>(faQ, qa + k, FA_QS);
                FaB b = FaB.Load<CoopMatMatrixLayout.ColumnMajor>(faKV, kb + k, FA_KS);
#if FA_SPLIT
                FaA al = FaA.Load<CoopMatMatrixLayout.RowMajor>(faQl, qa + k, FA_QS);
                FaB bl = FaB.Load<CoopMatMatrixLayout.ColumnMajor>(faKVl, kb + k, FA_KS);
                sacc = coopMatMulAdd<float, false>(al, b, sacc);
                sacc = coopMatMulAdd<float, false>(a, bl, sacc);
#endif
                sacc = coopMatMulAdd<float, false>(a, b, sacc);
            }
            sacc.Store<CoopMatMatrixLayout.RowMajor>(faS, (sg / 2) * 16 * FA_SS + (sg % 2) * 16, FA_SS);
        }
#endif
        GroupMemoryBarrierWithGroupSync();   // S visible; K no longer needed

#if FA_TM
        fa_load_kv(p.vc, kvRow, j0, L, hk, DV, VRS, FA_KVD, tid, true);
#else
        fa_load_kv(p.vc, kvRow, j0, L, hk, DV, VRS, FA_DVP, tid, true);
#endif

        // Online softmax of row `row`, columns sub * 8 .. + 8 (the row's 4 threads are adjacent lanes).
        float sv[8];
        float mx = -1e30;
        [ForceUnroll]
        for (uint e = 0; e < 8; e++)
        {
            uint c = sub * 8 + e, j = j0 + c;
            float sc = faS[row * FA_SS + c];
#if FA_SPLIT
            sc = sc * (1.0 / asfloat(faScales[FA_QSCALE + row]) * asfloat(faScales[FA_KINV + c])) * SCALE;
#endif
#if HAS_SOFTCAP
            sc = SOFTCAP * tanh(sc / SOFTCAP);
#endif
#if HAS_SCORE_BIAS
            sc += SCORE_BIAS(h, j, faQueryPos);
#endif
#if FULL_ATTN && SPANS && SPAN_PREFIX
            bool visible = rowValid && j < jStop && ((j < rowEnd && j >= rowBeg) || (j < rowPEnd && j >= rowPBeg));
#else
            bool visible = rowValid && j < rowEnd && j >= rowBeg && j < jStop;
#endif
#if DIS_BIAS
            if (visible) sc += dis_bias(p.dreb, p.disi, h, qRow0 + tq, keyBase + j);
#endif
#if HAS_MASK
            if (visible) sc += maskRow[j];
#endif
            sv[e] = visible ? sc : -1e30;
            mx = max(mx, sv[e]);
        }
        mx = max(mx, QuadReadAcrossX(mx));
        mx = max(mx, QuadReadAcrossY(mx));
        float mNew = max(m, mx);
        float corr = exp(m - mNew);
        float ps = 0;
        [ForceUnroll]
        for (uint e = 0; e < 8; e++)
        {
            float pe = sv[e] > -1e29 ? exp(sv[e] - mNew) : 0.0;
            ps += pe;
#if FA_SPLIT
            fa_split(pe * FA_P_SCALE, faP[row * FA_PS + sub * 8 + e], faPl[row * FA_PS + sub * 8 + e]);
#else
            faP[row * FA_PS + sub * 8 + e] = half(pe * FA_PH);
#endif
        }
        ps += QuadReadAcrossX(ps);
        ps += QuadReadAcrossY(ps);
        l = l * corr + ps;
        m = mNew;
#if FA_TM
        if (sub == 0) faR[row] = corr;
        GroupMemoryBarrierWithGroupSync();   // P, V and the row factors visible
#if FA_SPLIT
        {
            float post = asfloat(faScales[FA_VINV]) * (1.0 / FA_P_SCALE);   // this V tile's scale
            fat_pv3(faP, faPl, faKV, faKVl, faR, acc, 1.0 / post, post);
        }
#else
        fat_pv(faP, faKV, faR, acc, 1.0, 1.0);
#endif
        GroupMemoryBarrierWithGroupSync();   // P, V and the row factors no longer needed
#else
        [ForceUnroll] for (uint i = 0; i < FA_NC * 16; i++) o[i] *= corr;
        GroupMemoryBarrierWithGroupSync();   // P and V visible

        // P·V in chunks of FA_DC output dims: 2 x 4 tiles of 16x16, two per subgroup.
        [ForceUnroll]
        for (uint c = 0; c < FA_NC; c++)
        {
            [ForceUnroll]
            for (uint tt = 0; tt < 2; tt++)
            {
                uint tile = sg * 2 + tt, rb = tile / 4, cb = tile % 4;
#if FA_FRAG8
                Fa8C acc8[2][2];
                [ForceUnroll] for (uint i = 0; i < 2; i++) [ForceUnroll] for (uint jj = 0; jj < 2; jj++) acc8[i][jj] = Fa8C(0.0);
                [ForceUnroll]
                for (uint k = 0; k < FA_BC; k += 8)
                {
                    Fa8A a[2];
                    Fa8B b[2];
                    [ForceUnroll] for (uint i = 0; i < 2; i++) a[i] = Fa8A.Load<CoopMatMatrixLayout.RowMajor>(faP, (rb * 16 + i * 8) * FA_PS + k, FA_PS);
                    [ForceUnroll] for (uint jj = 0; jj < 2; jj++) b[jj] = Fa8B.Load<CoopMatMatrixLayout.RowMajor>(faKV, k * FA_KS + c * FA_DC + cb * 16 + jj * 8, FA_KS);
#if FA_SPLIT
                    Fa8A al[2];
                    Fa8B bl[2];
                    [ForceUnroll] for (uint i = 0; i < 2; i++) al[i] = Fa8A.Load<CoopMatMatrixLayout.RowMajor>(faPl, (rb * 16 + i * 8) * FA_PS + k, FA_PS);
                    [ForceUnroll] for (uint jj = 0; jj < 2; jj++) bl[jj] = Fa8B.Load<CoopMatMatrixLayout.RowMajor>(faKVl, k * FA_KS + c * FA_DC + cb * 16 + jj * 8, FA_KS);
                    [ForceUnroll] for (uint i = 0; i < 2; i++) [ForceUnroll] for (uint jj = 0; jj < 2; jj++)
                    {
                        acc8[i][jj] = coopMatMulAdd<float, false>(al[i], b[jj], acc8[i][jj]);
                        acc8[i][jj] = coopMatMulAdd<float, false>(a[i], bl[jj], acc8[i][jj]);
                    }
#endif
                    [ForceUnroll] for (uint i = 0; i < 2; i++) [ForceUnroll] for (uint jj = 0; jj < 2; jj++) acc8[i][jj] = coopMatMulAdd<float, false>(a[i], b[jj], acc8[i][jj]);
                }
                [ForceUnroll] for (uint i = 0; i < 2; i++) [ForceUnroll] for (uint jj = 0; jj < 2; jj++)
                    acc8[i][jj].Store<CoopMatMatrixLayout.RowMajor>(faO, (rb * 16 + i * 8) * FA_DC + cb * 16 + jj * 8, FA_DC);
#else
                FaC acc = FaC(0.0);
                [ForceUnroll]
                for (uint k = 0; k < FA_BC; k += 16)
                {
                    FaA a = FaA.Load<CoopMatMatrixLayout.RowMajor>(faP, rb * 16 * FA_PS + k, FA_PS);
                    FaB b = FaB.Load<CoopMatMatrixLayout.RowMajor>(faKV, k * FA_KS + c * FA_DC + cb * 16, FA_KS);
#if FA_SPLIT
                    FaA al = FaA.Load<CoopMatMatrixLayout.RowMajor>(faPl, rb * 16 * FA_PS + k, FA_PS);
                    FaB bl = FaB.Load<CoopMatMatrixLayout.RowMajor>(faKVl, k * FA_KS + c * FA_DC + cb * 16, FA_KS);
                    acc = coopMatMulAdd<float, false>(al, b, acc);
                    acc = coopMatMulAdd<float, false>(a, bl, acc);
#endif
                    acc = coopMatMulAdd<float, false>(a, b, acc);
                }
                acc.Store<CoopMatMatrixLayout.RowMajor>(faO, rb * 16 * FA_DC + cb * 16, FA_DC);
#endif
            }
            GroupMemoryBarrierWithGroupSync();
#if FA_SPLIT
            [ForceUnroll] for (uint e = 0; e < 16; e++) o[c * 16 + e] += faO[row * FA_DC + sub * 16 + e] * (asfloat(faScales[FA_VINV]) * (1.0 / FA_P_SCALE));
#else
            [ForceUnroll] for (uint e = 0; e < 16; e++) o[c * 16 + e] += faO[row * FA_DC + sub * 16 + e];
#endif
            GroupMemoryBarrierWithGroupSync();
        }
#endif // FA_TM
    }

#if FA_TM
    // The carried accumulators times their row factor (1: the FA_KSPLIT partial; else the sinks' correction over the sum), clipped to the
    // block's rows and DV columns.
#if FA_KSPLIT > 1
    if (rowValid && sub == 0)
    {
        float* pm = p.part + ((uint64_t(ksplit) * p.T + qRow0 + tq) * HQ + h) * (DV + 2);
        pm[DV] = m;
        pm[DV + 1] = l * FA_PH;
    }
    if (sub == 0) faR[row] = 1.0;
    GroupMemoryBarrierWithGroupSync();
    if (t0 < qT)
    {
        fat_store(faKV, faR, acc, p.part + ((uint64_t(ksplit) * p.T + qRow0 + t0) * HQ + h) * (DV + 2), int(min(uint(FA_BR), qT - t0)), int(DV),
                  int(HQ * (DV + 2)));
    }
    return;
#else
    {
        float f = 1.0;
#if HAS_SINKS
        float sk = p.sinks[h], mf = max(m, sk);
        f = exp(m - mf);
        l = l * f + exp(sk - mf);
#endif
        if (sub == 0) faR[row] = l > 0 ? f / (l * FA_PH) : 0.0;
    }
    GroupMemoryBarrierWithGroupSync();
    if (t0 < qT)
    {
#if O_F16
        fat_store_f16(faKV, faR, acc, p.o + (uint64_t(qRow0 + t0) * HQ + h) * DV, p.oh + (uint64_t(qRow0 + t0) * HQ + h) * DV * 2, p.oh_flags + qRow0 + t0,
                      int(min(uint(FA_BR), qT - t0)), int(DV), int(HQ * DV), O_F16);
#else
        fat_store(faKV, faR, acc, p.o + (uint64_t(qRow0 + t0) * HQ + h) * DV, int(min(uint(FA_BR), qT - t0)), int(DV), int(HQ * DV));
#endif
    }
#endif
#else // FA_TM
#if FA_KSPLIT > 1
    if (rowValid)
    {
        // Unnormalized partial of this key range (see SPLITS): part[range][row][h] = (o[DV], m, l).
        float* ps = p.part + ((uint64_t(ksplit) * p.T + qRow0 + tq) * HQ + h) * (DV + 2);
        [ForceUnroll]
        for (uint c = 0; c < FA_NC; c++)
            [ForceUnroll] for (uint e = 0; e < 16; e++) if (c * FA_DC + sub * 16 + e < DV) ps[c * FA_DC + sub * 16 + e] = o[c * 16 + e];
        if (sub == 0) { ps[DV] = m; ps[DV + 1] = l * FA_PH; }
    }
    return;
#endif
#if HAS_SINKS
    {
        float sk = p.sinks[h], mf = max(m, sk), cf = exp(m - mf);
        l = l * cf + exp(sk - mf);
        [ForceUnroll] for (uint i = 0; i < FA_NC * 16; i++) o[i] *= cf;
    }
#endif
    if (rowValid)
    {
        float inv = l > 0 ? 1.0 / (l * FA_PH) : 0.0;
        float* orow = p.o + (uint64_t(qRow0 + tq) * HQ + h) * DV;
#if O_F16
        uint8_t* ohrow = p.oh + (uint64_t(qRow0 + tq) * HQ + h) * DV * 2;
        float big = 0;
#endif
        [ForceUnroll]
        for (uint c = 0; c < FA_NC; c++)
        {
            [ForceUnroll]
            for (uint e = 0; e < 16; e++)
            {
                uint d = c * FA_DC + sub * 16 + e;
                if (d < DV)
                {
#if O_F16
                    float v = o[c * 16 + e] * inv;
                    uint hv = f32tof16(v);
                    *(uint16_t*)(ohrow + d * 2) = uint16_t(hv);
                    if (abs(v) >= 32768.0) big = max(big, abs(v));
                    if (O_F16 == 1 || (hv & 0x7FFFu) >= 0x7800u) orow[d] = v;
#else
                    orow[d] = o[c * 16 + e] * inv;
#endif
                }
            }
        }
#if O_F16
        if (big > 0) InterlockedMax(p.oh_flags[qRow0 + tq], asuint(big));
#endif
    }
#endif // FA_TM
}
#endif

#ifdef KERNEL_FSEL
// ---------------------------------------------------------------------------------------------
// Sparse attention on tensor cores (#2659; SELECTED without COMP_ATTN; passes of more rows than the split decode form takes, every pass in
// batch-invariant compiles): one
// workgroup per (query row, KV head) whose FSL_G = HQ / HKV query heads (at most 16, the rows of one 16x16 fragment; the rest zero) all
// attend the row's selected key positions, gathered FSL_BC at a time into shared memory as f16 (16 on the RTX PRO 6000: 64 kept fewer
// workgroups resident, 2.7 -> 3.7 ms for a 2,048-row pass of Qwen4-35B-A3B). FSL_ONEPASS (CUDA, Vulkan with the mma accumulator order): one
// pass with the online maximum, the accumulator rows rescaled in registers before each tile's P · V. Otherwise two passes: the first takes
// each head's maximum and sum, the second recomputes the scores and adds exp(s - m) · V, so the accumulators never need rescaling. The
// accumulators stay in fragments (warp sg owns the output dims [sg · FSL_DVP / 4, +FSL_DVP / 4)).
// Entries below 0 or past the row's position are skipped, as in `main`; tiles without a valid entry are skipped as a whole. HAS_SOFTCAP
// and HAS_SINKS ([HQ]) apply; other score biases, masks and per-row sinks stay on `main`. Requires 32-wide subgroups with quad operations.
using namespace linalg;
#if SL_TARGET_CUDA
#include "cuda_mma.slang"
typealias FslA = CuA16;
typealias FslB = CuB16;
typealias FslC = CuAccF;
#else
typealias FslA = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias FslB = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias FslC = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;
#endif
#define FSL_G (HQ / HKV)
#ifndef FSL_BC
#define FSL_BC 64   // key tile: 16, 32 or 64 entries
#endif
#define FSL_CPT (FSL_BC / 4)       // softmax columns per thread
#define FSL_T 128
#define FSL_DP ((D + 15) / 16 * 16)
#define FSL_DVP ((DV + 63) / 64 * 64)
#define FSL_KVD (FSL_DP > FSL_DVP ? FSL_DP : FSL_DVP)
#define FSL_QS (FSL_DP + 8)
#define FSL_KS (FSL_KVD + 8)
#define FSL_PS (FSL_BC + 8)
#define FSL_W (FSL_DVP / 4)        // output dims per warp
#define FSL_NC (FSL_W / 16)        // accumulator fragments per warp
#define FSL_SW (FSL_BC > FSL_W ? FSL_BC : FSL_W)   // row stride of fslS
#define FSL_PH 16384.0            // P's f16 scale (as fa's FA_PH): keeps small probabilities normal
#define FSL_NONE 0xFFFFFFFFu
#ifndef FSL_ONEPASS
#define FSL_ONEPASS 0
#endif
// FSL_COMPACT (#2773): the workgroup first lists the row's valid entries (in selection order) in fslList, so the key loop visits
// ceil(valid / FSL_BC) full tiles instead of SELECTED / FSL_BC tiles of which most may be empty (a decode row 256 tokens deep has 256 valid
// entries of Qwen4's 2,048). FSL_SPLITS > 1 (needs FSL_COMPACT; decode rows): gid.z splits the listed tiles into FSL_SPLITS contiguous
// ranges, and each workgroup writes its partial row (accumulators relative to its maximum m, then m and the sum l) into p.part as `main`'s
// SPLITS form does, merged by `combine`.
#ifndef FSL_COMPACT
#define FSL_COMPACT 0
#endif
#ifndef FSL_SPLITS
#define FSL_SPLITS 1
#endif
#if FSL_SPLITS > 1 && !FSL_COMPACT
#error "fsel's FSL_SPLITS needs FSL_COMPACT"
#endif
#if FSL_COMPACT
#define FSL_EPT ((SELECTED + FSL_T - 1) / FSL_T)   // selection entries per thread of the listing
#endif
#if FSL_G > 16
#error "fsel takes at most 16 query heads per KV head"
#endif

// FSL_ROWS > 1 (#2886): the rows form below, whose MMA tile holds FSL_M = 16 or 32 rows (FSL_ROWS query rows of FSL_G heads each).
#ifndef FSL_ROWS
#define FSL_ROWS 1
#endif
#ifndef FSR_SOLO
#define FSR_SOLO 0   // rows form with one row per workgroup (#2923), see fsel's entry
#endif
#ifndef FSL_M
#define FSL_M 16
#endif
#if FSL_ROWS > 1 && (FSL_COMPACT || FSL_SPLITS > 1 || FSL_ROWS * FSL_G > FSL_M || FSL_ROWS > 8 || (FSL_M != 16 && FSL_M != 32))
#error "fsel's rows form: FSL_ROWS * FSL_G <= FSL_M (16 or 32), at most 8 rows, without FSL_COMPACT / FSL_SPLITS"
#endif
groupshared half fslQ[FSL_M * FSL_QS];
groupshared half fslKV[FSL_BC * FSL_KS];
#if FSL_ROWS > 1
#define FSR_F (FSL_M / 16)                          // row fragments
#define FSR_KF (FSL_BC / 16)                        // key fragments of a tile
// A single score fragment per tile (FSL_M 16, 16-key tiles) splits its head dims over two warps (FSR_DS 2; with two fragments, FSL_M 32, it
// measured slower: 1.12 -> 1.19 ms per layer, #2886): the second half's partial scores go to columns FSL_BC .. 2 FSL_BC of fslS and
// fsr_score adds them.
#if FSR_F * FSR_KF == 1 && 2 * FSL_BC <= FSL_W && FSL_DP % 32 == 0
#define FSR_DS 2
#else
#define FSR_DS 1
#endif
// The rows form's fslS holds only the tile's scores (FSR_DS * FSL_BC columns) and stages the output 16 dims at a time (#2687): 4 KB
// instead of 8 KB at FSL_M 32, which with 128-word windows lets three workgroups share an SM (Qwen4: 42 -> 33 KB).
#define FSL_SSW (FSR_DS * FSL_BC)
#else
#define FSL_SSW FSL_SW
#endif
groupshared float fslS[FSL_M * FSL_SSW];   // the tile's scores (row stride FSL_SSW), at the end the output staging (one warp's dims; rows form: 16 dims)
groupshared half fslP[FSL_M * FSL_PS];
groupshared uint fslJ[FSL_BC];         // key position of every entry of the tile (FSL_NONE: skipped)
// Whether warps 0 / 1 saw a valid entry of the tile (x, y). A uint4, not a scalar flag: small groupshared scalars beside the cooperative-matrix
// tiles make NVIDIA's Vulkan compiler compute wrong products (docs/notes/vulkan.md; here NaN scores).
groupshared uint4 fslAny;
groupshared float fslInv[FSL_M];      // 1 / (row sum · FSL_PH) per head (rows form: per MMA row)
groupshared float fslCorr[FSL_M];     // FSL_ONEPASS: each head's rescale factor of the tile
#if FSL_COMPACT
groupshared uint fslList[FSL_EPT * FSL_T];   // the row's valid key positions in selection order
groupshared uint4 fslWarp;                   // valid entries per warp (a uint4, see fslAny)

// Lists the valid entries of the row's selection (0 <= s < L) in fslList, in selection order, and returns their count (the same in
// every thread). Thread tid takes entries tid * FSL_EPT .. + FSL_EPT; its offset is the prefix sum of the counts before it.
uint fsl_compact(int* sel, uint L, uint tid)
{
    uint sg = tid / 32, e0 = tid * FSL_EPT, c = 0;
    int s[FSL_EPT];
    [ForceUnroll]
    for (uint i = 0; i < FSL_EPT; i++)
    {
        s[i] = e0 + i < SELECTED ? sel[e0 + i] : -1;
        c += s[i] >= 0 && uint(s[i]) < L ? 1u : 0u;
    }
    uint before = WavePrefixSum(c), total = WaveActiveSum(c);
    if (WaveIsFirstLane())
    {
        if (sg == 0) fslWarp.x = total;
        else if (sg == 1) fslWarp.y = total;
        else if (sg == 2) fslWarp.z = total;
        else fslWarp.w = total;
    }
    GroupMemoryBarrierWithGroupSync();
    uint4 w = fslWarp;
    uint o = before + (sg > 0 ? w.x : 0u) + (sg > 1 ? w.y : 0u) + (sg > 2 ? w.z : 0u);
    [ForceUnroll]
    for (uint i = 0; i < FSL_EPT; i++)
    {
        if (s[i] >= 0 && uint(s[i]) < L)
        {
            fslList[o] = uint(s[i]);
            o++;
        }
    }
    GroupMemoryBarrierWithGroupSync();   // the list and the counts visible
    return w.x + w.y + w.z + w.w;
}
#endif

// Rows of the tile (positions fslJ) of K or V into fslKV as f16 (dim columns, zero-padded to dimP); skipped entries are zero.
void fsl_load_kv(uint8_t* cache, uint64_t kvRow, uint hk, uint dim, uint rowStride, uint dimP, uint tid, bool values)
{
    uint per = dimP / 8;
    for (uint i = tid; i < FSL_BC * per; i += FSL_T)
    {
        uint r = i / per, c = (i % per) * 8;
        uint j = fslJ[r];
        uint o = r * FSL_KS + c;
        if (j != FSL_NONE && c < dim)
        {
            float v[8];
            unpack_kv8(load_kv8(cache, fa_kv_elem(kvRow, j, hk, rowStride, values) + c, values), v);
            [ForceUnroll] for (uint e = 0; e < 8; e++) fslKV[o + e] = half(v[e]);
        }
        else
        {
            [ForceUnroll] for (uint e = 0; e < 8; e++) fslKV[o + e] = 0.0h;
        }
    }
}

// Gathers the selection's entries e0 .. e0 + FSL_BC of a row that sees keys [0, L) into fslJ and returns (the same in every thread) whether
// any of them is valid; then, if so, their keys into fslKV and the scores Q · Kᵀ into fslS (warp sg: the tile's keys sg * 16 .. + 16).
// Ends with a barrier either way.
bool fsl_scores(int* sel, uint e0, uint L, uint64_t kvRow, uint hk, uint tid, uint8_t* kc)
{
    uint sg = tid / 32;
#if FSL_COMPACT
    // Entries e0 .. of fslList (L: the end of this workgroup's range of it); the caller visits only tiles that start before L.
    if (tid < FSL_BC)
    {
        uint e = e0 + tid;
        fslJ[tid] = e < L ? fslList[e] : FSL_NONE;
    }
    if (tid == 0)
    {
        fslAny.x = 1u;
        fslAny.y = 0u;
    }
#else
    if (tid < FSL_BC)
    {
        uint e = e0 + tid;
        int s = e < SELECTED ? sel[e] : -1;
        bool valid = s >= 0 && uint(s) < L;
        fslJ[tid] = valid ? uint(s) : FSL_NONE;
        bool any = WaveActiveAnyTrue(valid);
        if (WaveIsFirstLane())
        {
            if (sg == 0) fslAny.x = any ? 1u : 0u;
            else fslAny.y = any ? 1u : 0u;
        }
    }
#if FSL_BC < 64
    if (tid == 0) fslAny.y = 0;
#endif
#endif
    GroupMemoryBarrierWithGroupSync();
    bool any = (fslAny.x | fslAny.y) != 0;
    if (any)
    {
        fsl_load_kv(kc, kvRow, hk, D, D, FSL_DP, tid, false);
        GroupMemoryBarrierWithGroupSync();
    }
    if (any && sg < FSL_BC / 16)
    {
        FslC sc = FslC(0.0);
        [ForceUnroll]
        for (uint k = 0; k < FSL_DP; k += 16)
        {
            FslA a = FslA.Load<CoopMatMatrixLayout.RowMajor>(fslQ, k, FSL_QS);
            FslB b = FslB.Load<CoopMatMatrixLayout.ColumnMajor>(fslKV, sg * 16 * FSL_KS + k, FSL_KS);
            sc = coopMatMulAdd<float, false>(a, b, sc);
        }
        sc.Store<CoopMatMatrixLayout.RowMajor>(fslS, sg * 16, FSL_SW);
    }
    GroupMemoryBarrierWithGroupSync();   // fslJ / fslAny read by every thread; S visible, K no longer needed
    return any;
}

// The score of entry c of the tile for head row `row` (soft-capped), or -1e30 when the entry is skipped or the row is not a head.
float fsl_score(uint row, uint c, bool rowValid)
{
    float sc = fslS[min(row, 15u) * FSL_SW + c];
#if HAS_SOFTCAP
    sc = SOFTCAP * tanh(sc / SOFTCAP);
#endif
    return rowValid && fslJ[c] != FSL_NONE ? sc : -1e30;
}

#if FSL_ROWS == 1
[shader("compute")]
[numthreads(FSL_T, 1, 1)]
void fsel(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
    KV_PT_BIND(p)
#if PAGED
    g_pages = p.pages;
#endif
    uint hk = gid.x;
#if FSL_SPLITS > 1
    uint t = gid.y + p.row0;   // z is the split (decode rows: no folded grid)
#else
    uint t = FOLDED_ROW(gid) + p.row0;
#endif
    if (t >= p.T)
    {
        return;   // past the rows of a folded grid
    }
    uint tid = ltid.x, sg = tid / 32;
    uint h0 = hk * FSL_G;
    uint64_t kvRow = 0;
#if MULTI_SEQ
    uint L = uint(p.seq[t * 4 + 1]) + 1;
    kvRow = kv_base(uint(p.seq[t * 4]));
#else
    uint L = p.rt[RT_N_PAST] + t + 1;
#endif
    int* sel = p.sel + (uint64_t(t) * SEL_HEADS + h0 / (HQ / SEL_HEADS)) * SELECTED;

    for (uint i = tid; i < 16 * FSL_DP; i += FSL_T)
    {
        uint r = i / FSL_DP, d = i % FSL_DP;
        fslQ[r * FSL_QS + d] = half(r < FSL_G && d < D ? p.q[uint64_t(t) * QS0 + uint64_t(h0 + r) * QS1 + d] * SCALE : 0.0);
    }

    // Softmax: head row = tid / 4 (a quad), columns sub * 16 .. + 16 of the tile; every thread takes part (the quad operations stay in
    // uniform control flow), threads past the 16 rows read row 15 and write nothing.
    uint row = tid / 4, sub = tid % 4;
    bool rowValid = tid < 64 && row < FSL_G;

    // The key loops visit entries eBeg .. eEnd: of the selection, or (FSL_COMPACT) of the listed valid entries, which with FSL_SPLITS
    // split gid.z takes a range of whole tiles of; eLim is fsl_scores' bound (the row's position, or the range's end).
#if FSL_COMPACT
    uint valid = fsl_compact(sel, L, tid);
#if FSL_SPLITS > 1
    uint split = gid.z;
    uint tilesPer = ((valid + FSL_BC - 1) / FSL_BC + FSL_SPLITS - 1) / FSL_SPLITS;
    uint eBeg = min(valid, split * tilesPer * FSL_BC), eEnd = min(valid, eBeg + tilesPer * FSL_BC);
#else
    uint eBeg = 0, eEnd = valid;
#endif
    uint eLim = eEnd;
#else
    uint eBeg = 0, eEnd = SELECTED, eLim = L;
#endif

    float m = -1e30, l = 0;
#if !FSL_ONEPASS
    // First pass: each head's maximum and sum.
    for (uint e0 = eBeg; e0 < eEnd; e0 += FSL_BC)
    {
        if (fsl_scores(sel, e0, eLim, kvRow, hk, tid, p.kc))
        {
            float mx = -1e30;
            [ForceUnroll] for (uint e = 0; e < FSL_CPT; e++) mx = max(mx, fsl_score(row, sub * FSL_CPT + e, rowValid));
            mx = max(mx, QuadReadAcrossX(mx));
            mx = max(mx, QuadReadAcrossY(mx));
            float mNew = max(m, mx);
            float ps = 0;
            [ForceUnroll]
            for (uint e = 0; e < FSL_CPT; e++)
            {
                float sv = fsl_score(row, sub * FSL_CPT + e, rowValid);
                ps += sv > -1e29 ? exp(sv - mNew) : 0.0;
            }
            ps += QuadReadAcrossX(ps);
            ps += QuadReadAcrossY(ps);
            l = l * exp(m - mNew) + ps;
            m = mNew;
            GroupMemoryBarrierWithGroupSync();   // fslJ / fslS read before the next tile writes them
        }
    }
#endif

    // Second pass (FSL_ONEPASS: the only one, with the online maximum): exp(s - m) · V on the tensor cores.
    FslC acc[FSL_NC];
    [ForceUnroll] for (uint c = 0; c < FSL_NC; c++) acc[c] = FslC(0.0);
    for (uint e0 = eBeg; e0 < eEnd; e0 += FSL_BC)
    {
        if (fsl_scores(sel, e0, eLim, kvRow, hk, tid, p.kc))
        {
            fsl_load_kv(p.vc, kvRow, hk, DV, VRS, FSL_DVP, tid, true);
#if FSL_ONEPASS
            float mx = -1e30;
            [ForceUnroll] for (uint e = 0; e < FSL_CPT; e++) mx = max(mx, fsl_score(row, sub * FSL_CPT + e, rowValid));
            mx = max(mx, QuadReadAcrossX(mx));
            mx = max(mx, QuadReadAcrossY(mx));
            float mNew = max(m, mx), ps = 0;
#endif
            [ForceUnroll]
            for (uint e = 0; e < FSL_CPT; e++)
            {
                float sv = fsl_score(row, sub * FSL_CPT + e, rowValid);
#if FSL_ONEPASS
                float pe = sv > -1e29 ? exp(sv - mNew) : 0.0;
                ps += pe;
#else
                float pe = sv > -1e29 ? exp(sv - m) : 0.0;
#endif
                if (tid < 64) fslP[row * FSL_PS + sub * FSL_CPT + e] = half(pe * FSL_PH);
            }
#if FSL_ONEPASS
            ps += QuadReadAcrossX(ps);
            ps += QuadReadAcrossY(ps);
            float corr = exp(m - mNew);
            l = l * corr + ps;
            m = mNew;
            if (tid < 64 && sub == 0) fslCorr[row] = corr;
#endif
            GroupMemoryBarrierWithGroupSync();   // P, V (and the row factors) visible
#if FSL_ONEPASS
            // Rescale the accumulators by their rows' factors: element e of lane 4 g + c is in row g + 8 (e >> 2) (the mma.sync order
            // that cuda_mma.slang's CuAccF and NVIDIA's CoopMat share, DeviceFeatures.MatrixMmaLayout).
            {
                uint g = (tid % 32) / 4;
                float c0 = fslCorr[g], c1 = fslCorr[g + 8];
                [ForceUnroll] for (uint c = 0; c < FSL_NC; c++) [ForceUnroll] for (uint e = 0; e < 8; e++) acc[c][e] = acc[c][e] * (e < 4 ? c0 : c1);
            }
#endif
            [ForceUnroll]
            for (uint c = 0; c < FSL_NC; c++)
            {
                [ForceUnroll]
                for (uint k = 0; k < FSL_BC; k += 16)
                {
                    FslA a = FslA.Load<CoopMatMatrixLayout.RowMajor>(fslP, k, FSL_PS);
                    FslB b = FslB.Load<CoopMatMatrixLayout.RowMajor>(fslKV, k * FSL_KS + sg * FSL_W + c * 16, FSL_KS);
                    acc[c] = coopMatMulAdd<float, false>(a, b, acc[c]);
                }
            }
            GroupMemoryBarrierWithGroupSync();   // P and V no longer needed
        }
    }

#if FSL_SPLITS > 1
    // The partial row: accumulators relative to m (P's FSL_PH taken out), then m and l, at part[split][t][head] as `main`'s SPLITS form.
    float* prow = p.part + ((uint64_t(split) * p.T + t) * HQ + h0) * (DV + 2);
    if (rowValid && sub == 0)
    {
        fslInv[row] = 1.0 / FSL_PH;
        prow[uint64_t(row) * (DV + 2) + DV] = m;
        prow[uint64_t(row) * (DV + 2) + DV + 1] = l;
    }
#else
    if (rowValid && sub == 0)
    {
        float scale = 1.0;
#if HAS_SINKS
        // The sink joins the denominator only (the accumulators are relative to m).
        float sk = p.sinks[h0 + row], mf = max(m, sk);
        scale = exp(m - mf);
        l = l * scale + exp(sk - mf);
#endif
        fslInv[row] = l > 0 ? scale / (l * FSL_PH) : 0.0;
    }
#endif
    GroupMemoryBarrierWithGroupSync();   // fslInv visible

    // Output: each warp's dims in turn through fslS.
#if FSL_SPLITS > 1
#define FSL_OUT(r, dim) prow[uint64_t(r) * (DV + 2) + (dim)]
#else
    float* orow = p.o + (uint64_t(t) * HQ + h0) * DV;
#define FSL_OUT(r, dim) orow[uint64_t(r) * DV + (dim)]
#endif
    [ForceUnroll]
    for (uint w = 0; w < 4; w++)
    {
        if (sg == w)
        {
            [ForceUnroll] for (uint c = 0; c < FSL_NC; c++) acc[c].Store<CoopMatMatrixLayout.RowMajor>(fslS, c * 16, FSL_SW);
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint i = tid; i < 16 * FSL_W; i += FSL_T)
        {
            uint r = i / FSL_W, d = i % FSL_W, dim = w * FSL_W + d;
            if (r < FSL_G && dim < DV) FSL_OUT(r, dim) = fslS[r * FSL_SW + d] * fslInv[r];
        }
        GroupMemoryBarrierWithGroupSync();
    }
#undef FSL_OUT
}
#else // FSL_ROWS > 1
// The rows form (#2886): one workgroup per (block of FSL_ROWS consecutive rows, KV head) attends the union of the block's selections, so
// a key tile is gathered once for all of its rows (Qwen4-35B-A3B, a 2,048-row prompt chunk 6,144 deep: one workgroup per row loaded ~2 KB
// of K / V per row and selected key from L2, and its G = 8 heads filled half of the 16-row MMA tile). MMA row r · FSL_G + h holds head
// h0 + h of row r of the block. The union is built window by window of FSR_WORDS · 32 positions: every row's selection entries in the
// window set its bits in a shared bitmap, their OR is the union, whose set bits are counted per word (fsrPre) so that tile entry k (the
// union's k-th position, ascending) is found by a binary search over the words. Each entry carries the rows whose selection holds it
// (fsrMask); a row's scores of the other entries are skipped like invalid entries. A selection is taken as a set of positions (entries
// listed twice count once): the lowering runs this form only on IndexerTopK selections, whose positions are distinct. Rows of the block
// in other sequences than its first (MULTI_SEQ, e.g. decode rows) are taken in turns, one sequence at a time.
// The tiles are pipelined through registers: a tile's V is loaded while its scores are computed, the next tile's K (its entries listed in
// the other half of fsrJ / fsrMask) while P · V runs.
#ifndef FSR_WORDS
#define FSR_WORDS 128
#endif
#define FSR_WIN (FSR_WORDS * 32)
#define FSR_WPT ((FSR_WORDS + FSL_T - 1) / FSL_T)   // bitmap words per thread of the union's count
#define FSR_NL ((FSL_BC * (FSL_KVD / 8) + FSL_T - 1) / FSL_T)   // 8-value loads per thread of a K / V tile
#if (FSR_WORDS & (FSR_WORDS - 1)) != 0 || FSR_WORDS < 4
#error "fsel's rows form: FSR_WORDS a power of two, at least 4 (1 or 2: wrong products on NVIDIA's Vulkan compiler, docs/notes/vulkan.md)"
#endif
groupshared uint fsrBits[(FSL_ROWS + 1) * FSR_WORDS];   // row r's positions of the window (bit j - w0) at r · FSR_WORDS, then their union
groupshared uint fsrPre[FSR_WORDS];                     // union positions before each word
groupshared uint fsrJ[2 * FSL_BC];                      // key positions of two tiles' entries (FSL_NONE: past the union)
groupshared uint fsrMask[2 * FSL_BC];                   // rows of the block whose selection holds the entry
groupshared uint4 fsrWarp;                              // union positions per warp (a uint4, see fslAny)

// Bit index of the k-th (from 0) set bit of w (k < countbits(w)).
uint fsr_select_bit(uint w, uint k)
{
    uint pos = 0;
    [ForceUnroll]
    for (uint half_ = 16; half_ > 0; half_ /= 2)
    {
        uint c = countbits(w & ((1u << half_) - 1u));
        if (k >= c)
        {
            k -= c;
            pos += half_;
            w >>= half_;
        }
    }
    return pos;
}

// Builds the union of the member rows' selections within [w0, w0 + FSR_WIN) (entries of row r below Lr[r]) and returns its size (the
// same in every thread). selBase: the selection of row 0 for this KV head's selection head. Starts and ends with a barrier.
uint fsr_window(int* selBase, uint tB, uint members, uint Lr[FSL_ROWS], uint w0, uint tid)
{
    GroupMemoryBarrierWithGroupSync();   // the previous window's bitmaps read
    for (uint i = tid; i < (FSL_ROWS + 1) * FSR_WORDS; i += FSL_T) fsrBits[i] = 0;
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (uint r = 0; r < FSL_ROWS; r++)
    {
        if (((members >> r) & 1u) != 0)
        {
            int* sel = selBase + uint64_t(tB + r) * (SEL_HEADS * SELECTED);
            uint lim = min(Lr[r], w0 + FSR_WIN);
            for (uint i = tid; i < SELECTED; i += FSL_T)
            {
                int s = sel[i];
                if (s >= int(w0) && uint(s) < lim)
                {
                    uint o = uint(s) - w0;
                    InterlockedOr(fsrBits[r * FSR_WORDS + o / 32], 1u << (o % 32));
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint sg = tid / 32, c = 0;
    uint u[FSR_WPT];
    [ForceUnroll]
    for (uint i = 0; i < FSR_WPT; i++)
    {
        uint w = tid * FSR_WPT + i;
        u[i] = 0;
        if (w < FSR_WORDS)
        {
            [ForceUnroll] for (uint r = 0; r < FSL_ROWS; r++) u[i] |= fsrBits[r * FSR_WORDS + w];
        }
        c += countbits(u[i]);
    }
    uint before = WavePrefixSum(c), total = WaveActiveSum(c);
    if (WaveIsFirstLane())
    {
        if (sg == 0) fsrWarp.x = total;
        else if (sg == 1) fsrWarp.y = total;
        else if (sg == 2) fsrWarp.z = total;
        else fsrWarp.w = total;
    }
    GroupMemoryBarrierWithGroupSync();
    uint4 wc = fsrWarp;
    uint o = before + (sg > 0 ? wc.x : 0u) + (sg > 1 ? wc.y : 0u) + (sg > 2 ? wc.z : 0u);
    [ForceUnroll]
    for (uint i = 0; i < FSR_WPT; i++)
    {
        uint w = tid * FSR_WPT + i;
        if (w < FSR_WORDS)
        {
            fsrPre[w] = o;
            fsrBits[FSL_ROWS * FSR_WORDS + w] = u[i];
        }
        o += countbits(u[i]);
    }
    GroupMemoryBarrierWithGroupSync();   // the union and its counts visible; fsrWarp read before the next window writes it
    return wc.x + wc.y + wc.z + wc.w;
}

// Union entries e0 .. e0 + FSL_BC (of n) of the window at w0 into half `buf` of fsrJ / fsrMask (threads below FSL_BC; no barrier).
void fsr_gather(uint e0, uint n, uint w0, uint buf, uint tid)
{
    if (tid < FSL_BC)
    {
        uint k = e0 + tid, j = FSL_NONE, mask = 0;
        if (k < n)
        {
            uint w = 0;
            for (uint step = FSR_WORDS / 2; step > 0; step /= 2)
            {
                if (fsrPre[w + step] <= k) w += step;
            }
            uint b = fsr_select_bit(fsrBits[FSL_ROWS * FSR_WORDS + w], k - fsrPre[w]);
            j = w0 + w * 32 + b;
            [ForceUnroll] for (uint r = 0; r < FSL_ROWS; r++) mask |= ((fsrBits[r * FSR_WORDS + w] >> b) & 1u) << r;
        }
        fsrJ[buf * FSL_BC + tid] = j;
        fsrMask[buf * FSL_BC + tid] = mask;
    }
}

// This thread's part of the K or V rows of the tile listed in half `buf` of fsrJ (dim columns of dimP): loads into registers ...
void fsr_load(uint8_t* cache, uint64_t kvRow, uint hk, uint dim, uint rowStride, uint dimP, uint buf, uint tid, bool values, out Kv8 regs[FSR_NL])
{
    uint per = dimP / 8;
    [ForceUnroll]
    for (uint n = 0; n < FSR_NL; n++)
    {
        uint i = tid + n * FSL_T, r = i / per, c = (i % per) * 8;
        uint j = i < FSL_BC * per ? fsrJ[buf * FSL_BC + r] : FSL_NONE;
        regs[n] = j != FSL_NONE && c < dim ? load_kv8(cache, fa_kv_elem(kvRow, j, hk, rowStride, values) + c, values) : zero_kv8();
    }
}

// ... and from them into fslKV as f16 (zero where skipped).
void fsr_store(Kv8 regs[FSR_NL], uint dimP, uint tid)
{
    uint per = dimP / 8;
    [ForceUnroll]
    for (uint n = 0; n < FSR_NL; n++)
    {
        uint i = tid + n * FSL_T;
        if (i < FSL_BC * per)
        {
            uint r = i / per, c = (i % per) * 8;
            float v[8];
            unpack_kv8(regs[n], v);
            [ForceUnroll] for (uint e = 0; e < 8; e++) fslKV[r * FSL_KS + c + e] = half(v[e]);
        }
    }
}

// The score of entry c of tile half `buf` for MMA row `row` (soft-capped), or -1e30 when the row's selection does not hold it (or the
// row is not attended).
float fsr_score(uint row, uint c, uint buf, bool rowValid)
{
    float sc = fslS[min(row, FSL_M - 1u) * FSL_SSW + c];
#if FSR_DS == 2
    sc += fslS[min(row, FSL_M - 1u) * FSL_SSW + FSL_BC + c];
#endif
#if HAS_SOFTCAP
    sc = SOFTCAP * tanh(sc / SOFTCAP);
#endif
    return rowValid && ((fsrMask[buf * FSL_BC + c] >> (min(row, FSL_M - 1u) / FSL_G)) & 1u) != 0 ? sc : -1e30;
}

[shader("compute")]
[numthreads(FSL_T, 1, 1)]
void fsel(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
    KV_PT_BIND(p)
#if PAGED
    g_pages = p.pages;
#endif
    uint hk = gid.x;
#if FSR_SOLO
    uint tB = FOLDED_ROW(gid) + p.row0;   // one row per workgroup: what a pass of this row alone computes (row-invariant passes, #2923)
#else
    uint tB = FOLDED_ROW(gid) * FSL_ROWS + p.row0;
#endif
    if (tB >= p.T)
    {
        return;   // past the rows of a folded grid
    }
    uint tid = ltid.x, sg = tid / 32;
    uint h0 = hk * FSL_G;
    int* selBase = p.sel + uint64_t(h0 / (HQ / SEL_HEADS)) * SELECTED;
    uint pending = 0;
#if FSR_SOLO
    pending = 1u;
#else
    [ForceUnroll] for (uint r = 0; r < FSL_ROWS; r++) pending |= tB + r < p.T ? 1u << r : 0u;
#endif

    // Softmax: MMA row = tid / 4 (a quad), columns sub * FSL_CPT .. of the tile; every thread takes part (the quad operations stay in
    // uniform control flow), threads past the FSL_M rows read the last row and write nothing.
    uint row = tid / 4, sub = tid % 4;
    while (pending != 0)
    {
        // The rows of the block in the sequence of its first pending row (all of them without MULTI_SEQ).
        uint members = pending;
        uint64_t kvRow = 0;
        uint Lr[FSL_ROWS];
#if MULTI_SEQ
        int slot = p.seq[(tB + firstbitlow(pending)) * 4];
        kvRow = kv_base(uint(slot));
        [ForceUnroll] for (uint r = 0; r < FSL_ROWS; r++) if (((pending >> r) & 1u) != 0 && p.seq[(tB + r) * 4] != slot) members &= ~(1u << r);
        [ForceUnroll] for (uint r = 0; r < FSL_ROWS; r++) Lr[r] = ((members >> r) & 1u) != 0 ? uint(p.seq[(tB + r) * 4 + 1]) + 1 : 0u;
#else
        [ForceUnroll] for (uint r = 0; r < FSL_ROWS; r++) Lr[r] = p.rt[RT_N_PAST] + tB + r + 1;
#endif
        pending &= ~members;
        uint lMax = 0;
        [ForceUnroll] for (uint r = 0; r < FSL_ROWS; r++) lMax = ((members >> r) & 1u) != 0 ? max(lMax, Lr[r]) : lMax;
        bool rowValid = row < FSL_M && row < FSL_ROWS * FSL_G && ((members >> (row / FSL_G)) & 1u) != 0;

        for (uint i = tid; i < FSL_M * FSL_DP; i += FSL_T)
        {
            uint mr = i / FSL_DP, d = i % FSL_DP, r = mr / FSL_G;
            bool v = mr < FSL_ROWS * FSL_G && ((members >> r) & 1u) != 0 && d < D;
            fslQ[mr * FSL_QS + d] = half(v ? p.q[uint64_t(tB + r) * QS0 + uint64_t(h0 + mr % FSL_G) * QS1 + d] * SCALE : 0.0);
        }

        float m = -1e30, l = 0;
        FslC acc[FSR_F * FSL_NC];
        [ForceUnroll] for (uint c = 0; c < FSR_F * FSL_NC; c++) acc[c] = FslC(0.0);
        // Pass 0 (without FSL_ONEPASS): each row's maximum and sum. Pass 1: exp(s - m) · V on the tensor cores (FSL_ONEPASS: the only
        // pass, with the online maximum).
        for (uint pass = FSL_ONEPASS ? 1u : 0u; pass < 2; pass++)
        {
            for (uint w0 = 0; w0 < lMax; w0 += FSR_WIN)
            {
                uint n = fsr_window(selBase, tB, members, Lr, w0, tid);
                Kv8 kr[FSR_NL], vr[FSR_NL];
                fsr_gather(0, n, w0, 0, tid);
                GroupMemoryBarrierWithGroupSync();
                fsr_load(p.kc, kvRow, hk, D, D, FSL_DP, 0, tid, false, kr);
                for (uint e0 = 0, buf = 0; e0 < n; e0 += FSL_BC, buf ^= 1)
                {
                    // The tile's K from the registers; the next tile's entries into the other half.
                    fsr_store(kr, FSL_DP, tid);
                    fsr_gather(e0 + FSL_BC, n, w0, buf ^ 1, tid);
                    GroupMemoryBarrierWithGroupSync();
                    if (pass == 1)
                    {
                        fsr_load(p.vc, kvRow, hk, DV, VRS, FSL_DVP, buf, tid, true, vr);
                    }
                    for (uint f = sg; f < FSR_F * FSR_KF * FSR_DS; f += 4)
                    {
                        uint ds = f / (FSR_F * FSR_KF), rf = (f % (FSR_F * FSR_KF)) / FSR_KF, kf = f % FSR_KF;
                        FslC sc = FslC(0.0);
                        [ForceUnroll]
                        for (uint k = 0; k < FSL_DP / FSR_DS; k += 16)
                        {
                            uint kd = ds * (FSL_DP / FSR_DS) + k;
                            FslA a = FslA.Load<CoopMatMatrixLayout.RowMajor>(fslQ, rf * 16 * FSL_QS + kd, FSL_QS);
                            FslB b = FslB.Load<CoopMatMatrixLayout.ColumnMajor>(fslKV, kf * 16 * FSL_KS + kd, FSL_KS);
                            sc = coopMatMulAdd<float, false>(a, b, sc);
                        }
                        sc.Store<CoopMatMatrixLayout.RowMajor>(fslS, rf * 16 * FSL_SSW + ds * FSL_BC + kf * 16, FSL_SSW);
                    }
                    GroupMemoryBarrierWithGroupSync();   // S visible, K no longer needed, the next entries listed
                    if (e0 + FSL_BC < n)
                    {
                        fsr_load(p.kc, kvRow, hk, D, D, FSL_DP, buf ^ 1, tid, false, kr);
                    }
                    if (pass == 0)
                    {
                        float mx = -1e30;
                        [ForceUnroll] for (uint e = 0; e < FSL_CPT; e++) mx = max(mx, fsr_score(row, sub * FSL_CPT + e, buf, rowValid));
                        mx = max(mx, QuadReadAcrossX(mx));
                        mx = max(mx, QuadReadAcrossY(mx));
                        float mNew = max(m, mx);
                        float ps = 0;
                        [ForceUnroll]
                        for (uint e = 0; e < FSL_CPT; e++)
                        {
                            float sv = fsr_score(row, sub * FSL_CPT + e, buf, rowValid);
                            ps += sv > -1e29 ? exp(sv - mNew) : 0.0;
                        }
                        ps += QuadReadAcrossX(ps);
                        ps += QuadReadAcrossY(ps);
                        l = l * exp(m - mNew) + ps;
                        m = mNew;
                        GroupMemoryBarrierWithGroupSync();   // fslS read before the next tile writes it
                        continue;
                    }
#if FSL_ONEPASS
                    float mx = -1e30;
                    [ForceUnroll] for (uint e = 0; e < FSL_CPT; e++) mx = max(mx, fsr_score(row, sub * FSL_CPT + e, buf, rowValid));
                    mx = max(mx, QuadReadAcrossX(mx));
                    mx = max(mx, QuadReadAcrossY(mx));
                    float mNew = max(m, mx), ps = 0;
#endif
                    [ForceUnroll]
                    for (uint e = 0; e < FSL_CPT; e++)
                    {
                        float sv = fsr_score(row, sub * FSL_CPT + e, buf, rowValid);
#if FSL_ONEPASS
                        float pe = sv > -1e29 ? exp(sv - mNew) : 0.0;
                        ps += pe;
#else
                        float pe = sv > -1e29 ? exp(sv - m) : 0.0;
#endif
                        if (row < FSL_M) fslP[row * FSL_PS + sub * FSL_CPT + e] = half(pe * FSL_PH);
                    }
#if FSL_ONEPASS
                    ps += QuadReadAcrossX(ps);
                    ps += QuadReadAcrossY(ps);
                    float corr = exp(m - mNew);
                    l = l * corr + ps;
                    m = mNew;
                    if (row < FSL_M && sub == 0) fslCorr[row] = corr;
#endif
                    fsr_store(vr, FSL_DVP, tid);
                    GroupMemoryBarrierWithGroupSync();   // P, V (and the row factors) visible
#if FSL_ONEPASS
                    {
                        // Element e of lane 4 g + c of row fragment f is in MMA row 16 f + g + 8 (e >> 2) (see fsel above).
                        uint g = (tid % 32) / 4;
                        [ForceUnroll]
                        for (uint f = 0; f < FSR_F; f++)
                        {
                            float c0 = fslCorr[f * 16 + g], c1 = fslCorr[f * 16 + g + 8];
                            [ForceUnroll]
                            for (uint c = 0; c < FSL_NC; c++)
                            {
                                [ForceUnroll] for (uint e = 0; e < 8; e++) acc[f * FSL_NC + c][e] = acc[f * FSL_NC + c][e] * (e < 4 ? c0 : c1);
                            }
                        }
                    }
#endif
                    [ForceUnroll]
                    for (uint c = 0; c < FSL_NC; c++)
                    {
                        [ForceUnroll]
                        for (uint k = 0; k < FSL_BC; k += 16)
                        {
                            FslB b = FslB.Load<CoopMatMatrixLayout.RowMajor>(fslKV, k * FSL_KS + sg * FSL_W + c * 16, FSL_KS);
                            [ForceUnroll]
                            for (uint f = 0; f < FSR_F; f++)
                            {
                                FslA a = FslA.Load<CoopMatMatrixLayout.RowMajor>(fslP, f * 16 * FSL_PS + k, FSL_PS);
                                acc[f * FSL_NC + c] = coopMatMulAdd<float, false>(a, b, acc[f * FSL_NC + c]);
                            }
                        }
                    }
                    GroupMemoryBarrierWithGroupSync();   // P and V no longer needed
                }
            }
        }

        if (rowValid && sub == 0)
        {
            float scale = 1.0;
#if HAS_SINKS
            float sk = p.sinks[h0 + row % FSL_G], mf = max(m, sk);
            scale = exp(m - mf);
            l = l * scale + exp(sk - mf);
#endif
            fslInv[row] = l > 0 ? scale / (l * FSL_PH) : 0.0;
        }
        GroupMemoryBarrierWithGroupSync();   // fslInv visible

        // Output: each warp's dims in turn through fslS, 16 dims (one accumulator column) at a time.
        [ForceUnroll]
        for (uint w = 0; w < 4; w++)
        {
            [ForceUnroll]
            for (uint c = 0; c < FSL_NC; c++)
            {
                if (sg == w)
                {
                    [ForceUnroll] for (uint f = 0; f < FSR_F; f++) acc[f * FSL_NC + c].Store<CoopMatMatrixLayout.RowMajor>(fslS, f * 16 * FSL_SSW, FSL_SSW);
                }
                GroupMemoryBarrierWithGroupSync();
                for (uint i = tid; i < FSL_M * 16; i += FSL_T)
                {
                    uint mr = i / 16, d = i % 16, dim = w * FSL_W + c * 16 + d, r = mr / FSL_G;
                    if (mr < FSL_ROWS * FSL_G && ((members >> r) & 1u) != 0 && dim < DV)
                    {
                        p.o[(uint64_t(tB + r) * HQ + h0 + mr % FSL_G) * DV + dim] = fslS[mr * FSL_SSW + d] * fslInv[mr];
                    }
                }
                GroupMemoryBarrierWithGroupSync();
            }
        }
    }
}
#endif // FSL_ROWS
#endif

#ifdef KERNEL_FM
// ---------------------------------------------------------------------------------------------
// Causal flash attention on 8x8 simdgroup matrices (DeviceFeatures.MatrixF16Small: Metal) for any padded head size up to 512
// within 32 KiB of threadgroup memory (#656). `fa`'s 32-query tiles need 48 KiB at head size 256, so wide heads (Gemma 4: 256 / 512)
// ran the per-(head, query) kernel on Metal. A workgroup of FM_NSG subgroups handles FM_BQ queries of one head: subgroup sg takes the
// 8 query rows (sg / FM_DS) * 8 and, with FM_DS = 2 (padded head sizes above 256), half the head dimensions: it computes partial
// scores over its half of D, adds the partner's through threadgroup memory, and keeps the output accumulators of its half of DV.
// Scores, probabilities and outputs stay in fragments: per tile of FM_BK keys S = Q·Kᵀ (Q staged as f16 in threadgroup memory, or
// in registers with FM_QREG), the online softmax on each lane's two elements (simdgroup_matrix::thread_elements, Apple's fixed
// 8x8 element layout: one row per lane, the row's four lanes are lane ^ 1 and lane ^ 8), the accumulators rescaled per lane, and
// O += P·V with P converted to f16 in registers. K and V tiles take turns in one buffer (any KV_FMT, converted to f16).
// Causal (n_past + t sees keys [0, n_past + t]), WINDOW, MULTI_SEQ runs (MIX_RUN), PAGED, HAS_SINKS (per head), LOOKAHEAD (with WINDOW also
// LOOK_BLOCK; per-lane row limits, the block's key range from its last / first row as in `fa`, #718).
// FULL_ATTN (#1440, the simdgroup form only): plain bidirectional self-attention of one sequence (every query sees all p.T keys; no mask,
// window, spans, sinks or batched / cross forms), K / V rows dense or KV_STRIDED; the encoder attention of devices without tensor
// operations (M1-M4), where `fa` FA_FRAG8 stages scores, probabilities and outputs through ~24 KiB of threadgroup memory.
#ifndef FM_TM
#define FM_TM 0
#endif
#if FM_TM
// FM_TM (#854; DeviceFeatures.MatrixTensorOps: Metal 4 mpp::tensor_ops::matmul2d on the M5 / M6 matrix units): the same attention with
// both products as tensor operations over threadgroup tiles, run by all 8 SIMD-groups of a workgroup of FM_TQ queries
// (as llama.cpp's fa_tensor). Per tile of FM_BK keys: K staged as f16 (any KV_FMT, as above), S = Q·Kᵀ into threadgroup memory (f32),
// the online softmax on S there (each row owned by FMT_LPR lanes of one SIMD-group, which keep its reference and their sums, fmt_softmax), P stored
// as f16 next to the row factors, V staged into K's buffer, then the accumulators rescaled by their row factors and O += P·V on a
// cooperative tensor whose elements (FMT_CAP per thread) are carried in a thread array between tiles (as gemm_sg GEMM_TM). Queries are
// scaled by SCALE before their f16 rounding, P sums its unrounded values: the same arithmetic as the simdgroup form, other sum orders.
// The prelude helpers take every tile size from the array types Slang emits (Slang cannot splice macros into __intrinsic_asm text):
// queries [BQ][QS], K / V tile [BK][KS] with KS = KVD + 8, scores [BQ][SS], probabilities [BQ][PS], row factors [NSG][BQ / NSG] and
// the accumulators [CAP]. V columns up to KVD are staged (zero beyond DV), so the P·V product is KVD wide; the store clips the tile to DV
// columns and the block's rows. FM_TQD (padded head sizes above 256, where 32 staged f16 query rows leave no room for a K / V tile): the
// score product reads the queries from device memory, 1: the f32 query tensor (SCALE applied to the scores instead), 2 (#910, 1.5x faster
// at head size 512): an f16 copy of Q·SCALE that each workgroup writes into the scratch (p.part + FM_QOFF halves, [T, HQ, FM_DP]) first.
// FMT_KVDEV (#910): no K / V staging, the products read f16 tiles from device memory (rows HKV·D / HKV·VRS apart, tensor extents clipped
// to the tile's keys): an f16 cache itself (contiguous, or paged in blocks of whole tiles), or with FMT_KVCONV the f16 copy fm_kv16 wrote
// of a quantized cache. Two barriers per tile, and 32-key tiles (16 keys while K / V are staged; 64 for staged queries up to head size
// 128, #2277).
#ifndef FM_TQ
#define FM_TQ 32
#endif
#ifndef FM_BK
#define FM_BK 32
#endif
#define FM_NSG 8
#define FM_T (FM_NSG * 32)
#define FM_BQ FM_TQ
#define FM_DP ((D + 15) / 16 * 16)
#define FM_DVP ((DV + 15) / 16 * 16)
#define FM_KVD (FM_DP > FM_DVP ? FM_DP : FM_DVP)
#define FM_QS (FM_DP + 8)
#define FM_KS (FM_KVD + 8)                     // keep the prelude's KS - 8 in step
#define FM_SS FM_BK
#define FM_PS FM_BK
// Elements of the output cooperative tensor per thread: on the M6 (8 SIMD-groups) BQ * roundup(N, 64) / 256 for N = KVD columns, 8 at
// least (measured for BQ 32 / 64 and every N = 16 .. 512; the copies take min(FMT_CAP, get_capacity()), and sl_fmt_cap_guard turns
// elements past FMT_CAP into NaN, #913).
#define FMT_CAP (FM_BQ * ((FM_KVD + 63) / 64 * 64) / FM_T)
// Lanes per score row: at most 16 (#910). A whole SIMD-group per row of a 32-key tile doubled the passes of the row loop (and the live row
// state: 4 rows per lane at 32 queries) and made 32-key tiles 1.2-2.4x slower than 16-key ones; with 16 lanes and K / V read from device
// memory they are faster (Llama-3.1-8B f16 cache 191 → 126-129 ms), staged they stay slower.
#if FM_BK < 16
#define FMT_LPR FM_BK
#else
#define FMT_LPR 16
#endif
#define FMT_RPI (32 / FMT_LPR)                 // rows of a SIMD-group per pass
#define FMT_CPL (FM_BK / FMT_LPR)              // columns per lane
#define FMT_RPS (FM_BQ / FM_NSG)               // rows per SIMD-group
#define FMT_IT (FMT_RPS / FMT_RPI)             // passes per SIMD-group
#if FMT_IT < 1 || FMT_RPS % FMT_RPI != 0 || FM_BK % FMT_LPR != 0
#error fm FM_TM tile: each SIMD-group needs whole passes of score rows (FM_TQ / 8 a multiple of 32 / min(16, FM_BK))
#endif

#ifndef FMT_PF
#define FMT_PF 0
#endif
#ifndef FM_TQD
#define FM_TQD 0
#endif
#ifndef FM_QOFF
#define FM_QOFF 0
#endif
#ifndef FM_KOFF
#define FM_KOFF 0
#define FM_VOFF 0
#endif
#ifndef FM_SLOT_ROWS
#define FM_SLOT_ROWS 0
#endif
// FMT_KVCONV, MULTI_SEQ (#1218): run u's rows sit in region fmt_conv_slot(u) of the f16 copy (FM_SLOT_ROWS key rows each): the number of
// runs before it that are converted too, i.e. have at least FMT_CONV_MIN rows (the mixed form's MIX_RUN, else any). The lowering converts
// only steps whose converted runs fit the copy's regions (GraphLowerer.Frag8KvRuns).
#if MIX_RUN > 0
#define FMT_CONV_MIN MIX_RUN
#else
#define FMT_CONV_MIN 1
#endif
#if MULTI_SEQ
uint fmt_conv_slot(int* runs, uint u)
{
    uint slot = 0;
    for (uint v = 0; v < u; v++) slot += uint(runs[v * 4 + 2]) >= FMT_CONV_MIN ? 1u : 0u;
    return slot;
}
#endif
#ifndef FMT_REG
#define FMT_REG 0
#endif
#if FMT_REG
// FMT_REG (#2425, GraphLowerer.Frag8RegisterVariant; docs/benchmarks/2425.md): the form of MLX's attention kernel. Each SIMD-group works
// alone on 16 query rows (FM_TQ / 16 SIMD-groups per workgroup) and keeps everything in registers: the queries (f16, times SCALE), the
// scores of a tile of FM_BK keys, the row references and sums, and the output accumulators. Both products run as matmul2d of one SIMD-group
// (execution_simdgroup) on cooperative input tensors of 16 x 16 fragments that the lanes fill from device memory: no threadgroup memory
// and no barrier that waits for memory. K / V are f16 rows a fixed stride apart: a contiguous f16 cache or the f16 copy (FMT_KVCONV) of
// any other. Steps of one run of at least FM_BK rows without window or lookahead (so every workgroup has a whole tile of keys); the
// softmax is fmt_softmax's (the same references, P · 2^FMT_PBITS as f16, per-lane sums), other sum orders.
// Apple M6, 2,048 rows over a deep cache: 28 ps per query-key pair at head size 128 against 33.4 in the threadgroup form.
// FMR_OH (#2426; an f16 value cache itself, no FMT_KVCONV): the store writes the output as the plain f16 rows p.ys (HQ · DV halves per
// row: the bits of to_f16 of the f32 values) that the o projection's gemm_sg reads, so its x→f16 conversion does not run. No range
// guard, as fe's O_H16: every output value is a combination of f16 V values with weights that sum to one. 1: the f32 rows too; 2: these
// rows only. FMR_QH (#2426): p.q holds the query rows as f16 words of Q · SCALE (word e of the row tensor's bytes at element e, written
// by rope_row's Q16 form: the bits of this kernel's own conversion of the f32 rows).
#ifndef FMT_KVCONV
#define FMT_KVCONV 0
#endif
#if WINDOW || LOOKAHEAD || MIX_RUN > 0 || (PAGED && !FMT_KVCONV) || D % 16 != 0 || DV % 32 != 0 || D > 128 || DV > 128 || FM_TQ % 16 != 0 || FM_BK % 32 != 0
#error fm FMT_REG: one run without window or lookahead over f16 rows a fixed stride apart, head sizes of 16 .. 128 (values: multiples of 32)
#endif
#if FMR_OH && FMT_KVCONV
#error fm FMR_OH: the plain f16 output rows need an f16 value cache (no converted copy)
#endif
#define FMR_NSG (FM_TQ / 16)
#define FMR_HEAD 4.0                           // fmt_softmax's FMT_HEAD and FMT_PBITS
#define FMR_PLN (10 * 0.6931471805599453)
#define FMR_PRELUDE R"(
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
namespace sl_fmr
{
typedef metal::vec<half, 8> h8;
typedef metal::vec<float, 8> f8;
// The 8 elements a lane holds of a 16 x 16 fragment of a matmul2d run by one SIMD-group (execution_simdgroup; operands and destination
// alike): rows y and y + 8, columns x .. x + 3. Probed on the M6; MLX's kernels rely on the same layout on every chip with tensor
// operations, and the attention tests fail on any other.
static inline short2 coord()
{
    const ushort l = __metal_get_thread_index_in_simdgroup(ushort());
    const short q = l >> 2;
    return short2(((q & 2) | (l & 1)) * 4, ((q & 4) | ((l >> 1) & 3)));
}
// The lane's elements of the fragment at p (rows `stride` apart). Scalar loads: packed_half4 loads made the kernel 1.6x slower.
static inline h8 load(const device half* p, int stride, short2 c)
{
    p += c.y * stride + c.x;
    h8 r;
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; i++)
    {
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; j++) r[i * 4 + j] = p[i * 8 * stride + j];
    }
    return r;
}
// The same of f32 query rows times `scale`, rounded to f16; zero from row `rows` on.
static inline h8 load_q(const device float* p, int stride, short2 c, int rows, float scale)
{
    h8 r = h8(0.0h);
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; i++)
    {
        if (c.y + i * 8 < rows)
        {
#pragma clang loop unroll(full)
            for (short j = 0; j < 4; j++) r[i * 4 + j] = half(p[(c.y + i * 8) * stride + c.x + j] * scale);
        }
    }
    return r;
}
// The same of f16 query rows that hold Q · scale already (FMR_QH).
static inline h8 load_qh(const device half* p, int stride, short2 c, int rows)
{
    h8 r = h8(0.0h);
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; i++)
    {
        if (c.y + i * 8 < rows)
        {
#pragma clang loop unroll(full)
            for (short j = 0; j < 4; j++) r[i * 4 + j] = p[(c.y + i * 8) * stride + c.x + j];
        }
    }
    return r;
}
// c (16 x 32: fragments c0 | c1) += a (16 x 16) · b, with b = (b0 | b1) of 16 x 32, or with TB the transpose of (b0 ; b1) of 32 x 16.
// Operands copied in this order, each in a loop of its own (as MLX's NAX fragments).
template <bool TB>
static inline void mma(thread f8& c0, thread f8& c1, const thread h8& a, const thread h8& b0, const thread h8& b1)
{
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, TB, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ta = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto tb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto tc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ta)>, metal::remove_addrspace_t<decltype(tb)>, float>();
#pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) ta[i] = a[i];
#pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++)
    {
        tb[i] = b0[i];
        tb[8 + i] = b1[i];
    }
#pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++)
    {
        tc[i] = c0[i];
        tc[8 + i] = c1[i];
    }
    op.run(ta, tb, tc);
#pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++)
    {
        c0[i] = tc[i];
        c1[i] = tc[8 + i];
    }
}
}
// fm FMT_REG: the 16 query rows of SIMD-group sg (rows sg·16 .. of the workgroup's `rows`, f32 rows qstride apart) against keys [0, L)
// (f16 rows kstride / vstride apart, L at least a tile); row r of the workgroup sees the keys below vis0 + r. The arrays only carry the
// sizes: qn = D / 2, sn = keys per tile / 2, an = DV / 2 elements (8 per lane and 16 x 16 fragment).
// qh: the query rows are f16 words of Q · scale (FMR_QH). oh / omode (FMR_OH): the output also (1) or only (2) as f16 rows.
// The shape of this function is measured, not incidental (Apple M6, 2,048 rows x 10,240 keys x 16 heads of 128, ps per query-key pair):
// as written 28.0; K / V pointers recomputed per tile instead of advanced 32; a second copy of the tile body for the last tile (bounded
// loads; never run) 48; packed_half4 loads 47; P kept as f16 across the P·V loop instead of converted at each product 33.
template <size_t QN, size_t SN, size_t AN>
static inline void sl_fmr_run(const device float* q, int qstride, int rows, const device half* k, int kstride, const device half* v, int vstride,
    int L, int vis0, int sg, float scale, float head, float pln, int hasSink, float sink, device float* o, int ostride,
    int qh, device half* oh, int omode,
    thread metal::array<half, QN>& qn, thread metal::array<float, SN>& sn, thread metal::array<float, AN>& an)
{
    constexpr short TD = QN / 8, TK = SN / 8, TV = AN / 8, KT = TK * 16;
    using sl_fmr::h8;
    using sl_fmr::f8;
    const short2 c = sl_fmr::coord();
    const int g0 = sg * 16;
    rows -= g0;
    q = qh ? (const device float*)((const device half*)q + g0 * qstride) : q + g0 * qstride;
    vis0 += g0;
    f8 acc[TV];
#pragma clang loop unroll(full)
    for (short i = 0; i < TV; i++) acc[i] = 0;
    float2 m = -1e30f, l = 0;
    h8 qreg[TD];
#pragma clang loop unroll(full)
    for (short i = 0; i < TD; i++)
    {
        qreg[i] = qh ? sl_fmr::load_qh((const device half*)q + i * 16, qstride, c, rows) : sl_fmr::load_q(q + i * 16, qstride, c, rows, scale);
    }
    // Two rounds over one copy of the tile body: the full tiles, then (when keys are left) one tile over the last KT keys, in which the
    // mask hides the keys the tiles before it have summed.
    const int full = L / KT;
    int done = 0, j0 = 0;
    for (short round = 0; round < 2; round++)
    {
        const int nk = round == 0 ? full : (full * KT < L ? 1 : 0);
        if (round == 1)
        {
            j0 = L - KT;
            k -= (done - j0) * kstride;
            v -= (done - j0) * vstride;
        }
        for (int kb = 0; kb < nk; kb++)
        {
            f8 s[TK];
#pragma clang loop unroll(full)
            for (short i = 0; i < TK; i++) s[i] = 0;
#pragma clang loop unroll(full)
            for (short ik = 0; ik < TK; ik += 2)
            {
                // Unrolled by 4, not fully: the loads then interleave with the running products (as MLX's attention kernel).
#pragma clang loop unroll_count(4)
                for (short id = 0; id < TD; id++)
                {
                    h8 k0 = sl_fmr::load(k + ik * 16 * kstride + id * 16, kstride, c);
                    h8 k1 = sl_fmr::load(k + (ik * 16 + 16) * kstride + id * 16, kstride, c);
                    sl_fmr::mma<true>(s[ik], s[ik + 1], qreg[id], k0, k1);
                }
            }
            if (j0 + KT > vis0 || j0 < done)
            {
#pragma clang loop unroll(full)
                for (short ik = 0; ik < TK; ik++)
                {
#pragma clang loop unroll(full)
                    for (short i = 0; i < 8; i++)
                    {
                        const int j = j0 + ik * 16 + c.x + (i & 3);
                        if (j >= vis0 + c.y + (i >> 2) * 8 || j < done) s[ik][i] = -1e30f;
                    }
                }
            }
            // The online softmax of fmt_softmax (#2277): the references m move only when a score passes one by more than `head`.
            float2 mx = -1e30f;
#pragma clang loop unroll(full)
            for (short ik = 0; ik < TK; ik++)
            {
                mx = max(mx, float2(max(max(s[ik][0], s[ik][1]), max(s[ik][2], s[ik][3])), max(max(s[ik][4], s[ik][5]), max(s[ik][6], s[ik][7]))));
            }
            if (simd_any(mx.x > m.x + head || mx.y > m.y + head))
            {
                mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
                mx = max(mx, simd_shuffle_xor(mx, ushort(8)));
                float2 mn = max(m, mx), corr = exp(m - mn);
                l *= corr;
                m = mn;
#pragma clang loop unroll(full)
                for (short i = 0; i < TV; i++)
                {
#pragma clang loop unroll(full)
                    for (short e = 0; e < 8; e++) acc[i][e] *= corr[e >> 2];
                }
            }
            float2 mb = m - pln;
#pragma clang loop unroll(full)
            for (short ik = 0; ik < TK; ik++)
            {
#pragma clang loop unroll(full)
                for (short i = 0; i < 8; i++) s[ik][i] = exp(s[ik][i] - mb[i >> 2]);
                l += float2(s[ik][0] + s[ik][1] + s[ik][2] + s[ik][3], s[ik][4] + s[ik][5] + s[ik][6] + s[ik][7]);
            }
            simdgroup_barrier(metal::mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short id = 0; id < TV; id += 2)
            {
                if (TV == 8 && id == 4)
                {
                    threadgroup_barrier(metal::mem_flags::mem_none);
                }
#pragma clang loop unroll(full)
                for (short ik = 0; ik < TK; ik++)
                {
                    h8 v0 = sl_fmr::load(v + ik * 16 * vstride + id * 16, vstride, c);
                    h8 v1 = sl_fmr::load(v + ik * 16 * vstride + id * 16 + 16, vstride, c);
                    h8 ph = h8(s[ik]);
                    sl_fmr::mma<false>(acc[id], acc[id + 1], ph, v0, v1);
                }
            }
            k += KT * kstride;
            v += KT * vstride;
            done += KT;
            j0 += KT;
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_none);
    l += simd_shuffle_xor(l, ushort(1));
    l += simd_shuffle_xor(l, ushort(8));
    float2 f = 1.0f;
    if (hasSink)
    {
        float2 mf = max(m, float2(sink));
        f = exp(m - mf);
        l = l * f + exp(sink - mf + pln);
    }
    f = select(float2(0.0f), f / l, l > 0.0f);
#pragma clang loop unroll(full)
    for (short id = 0; id < TV; id++)
    {
#pragma clang loop unroll(full)
        for (short i = 0; i < 8; i++)
        {
            const short r = c.y + (i >> 2) * 8;
            if (r < rows)
            {
                const float x = acc[id][i] * f[i >> 2];
                const int at = (g0 + r) * ostride + id * 16 + c.x + (i & 3);
                if (omode != 2) o[at] = x;
                if (omode != 0) oh[at] = half(x);
            }
        }
    }
}
)"

void fmr_run(float* q, int qstride, int rows, half* k, int kstride, half* v, int vstride, int L, int vis0, int sg, float scale, float head, float pln,
             int hasSink, float sink, float* o, int ostride, int qh, half* oh, int omode,
             inout half qn[D / 2], inout float sn[FM_BK / 2], inout float an[DV / 2])
{
    __target_switch
    {
    case metal:
        __requirePrelude(FMR_PRELUDE);
        __intrinsic_asm "sl_fmr_run($0, $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, $18, $19, *($20), *($21), *($22))";
    }
}

[shader("compute")]
[numthreads(32, FMR_NSG, 1)]
void fm(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
    KV_PT_BIND(p)
#if PAGED
    g_pages = p.pages;
#endif
    uint h = gid.x, t0 = gid.y * FM_TQ;
    uint hk = h / (HQ / HKV);
    uint qT = p.T, qRow0 = 0;
#if MULTI_SEQ
    uint u = gid.z;
    int4 run = int4(p.runs[u * 4], p.runs[u * 4 + 1], p.runs[u * 4 + 2], p.runs[u * 4 + 3]);
    if (t0 >= uint(run.z)) return;
    qT = uint(run.z); qRow0 = uint(run.y);
    uint nPast = uint(run.w);
#if FMT_KVCONV
    uint64_t row = uint64_t(fmt_conv_slot(p.runs, u)) * FM_SLOT_ROWS * HKV + hk;   // the run's region of the f16 copy (#1218)
#else
    uint64_t row = kv_row(kv_base(uint(run.x)), 0) + hk;
#endif
#else
    uint nPast = p.rt[RT_N_PAST];
    uint64_t row = hk;
#endif
    uint rows = min(uint(FM_TQ), qT - t0);
    uint L = nPast + t0 + rows;   // keys the workgroup's last query sees
    float* o = p.o + (uint64_t(qRow0 + t0) * HQ + h) * DV;
#if FMR_OH
    half* oh = (half*)p.ys + (uint64_t(qRow0 + t0) * HQ + h) * DV;
#else
    half* oh = (half*)o;   // unused
#endif
    if (L < FM_BK)
    {
        // The lowering sends only steps of at least FM_BK rows here. Should one arrive, fail loudly (NaN output) instead of reading past the cache.
        for (uint i = ltid.y * 32 + ltid.x; i < rows * DV; i += FMR_NSG * 32)
        {
#if FMR_OH != 2
            o[uint64_t(i / DV) * HQ * DV + i % DV] = asfloat(0x7fc00000u);
#endif
#if FMR_OH
            *(uint16_t*)(oh + uint64_t(i / DV) * HQ * DV + i % DV) = uint16_t(0x7e00u);
#endif
        }
        return;
    }
#if HAS_SINKS
    float sink = p.sinks[h];
#else
    float sink = 0.0;
#endif
    half qn[D / 2];
    float sn[FM_BK / 2];
    float an[DV / 2];
#if FMT_KVCONV
    half* kp = (half*)p.part + FM_KOFF + row * D;
    half* vp = (half*)p.part + FM_VOFF + row * VRS;
#else
    half* kp = (half*)byteAt(p.kc, row * D * 2);
    half* vp = (half*)byteAt(p.vc, row * VRS * 2);
#endif
#if FMR_QH
    float* qp = (float*)((half*)p.q + uint64_t(qRow0 + t0) * QS0 + uint64_t(h) * QS1);   // f16 words at the row tensor's element strides
#else
    float* qp = p.q + uint64_t(qRow0 + t0) * QS0 + uint64_t(h) * QS1;
#endif
    fmr_run(qp, int(QS0), int(rows), kp, int(HKV * D), vp, int(HKV * VRS), int(L), int(nPast + t0 + 1),
            int(ltid.y), SCALE, FMR_HEAD, FMR_PLN, HAS_SINKS, sink, o, int(HQ * DV), FMR_QH, oh, FMR_OH, qn, sn, an);
}
#else
#if !FM_TQD
groupshared half fmQ[FM_BQ][FM_QS];
#endif
#ifndef FMT_KVDEV
#define FMT_KVDEV 0
#endif
#ifndef FMT_KVCONV
#define FMT_KVCONV 0
#endif
#if FMT_KVDEV
#define FMT_KVR 1                              // only carries KS to the helpers: K and V are read from the cache
#if FMT_KVCONV
// A quantized cache (or a paged f16 cache whose blocks don't hold a whole tile, #1218): the sequence's rows converted to f16 by fm_kv16 into
// the scratch at FM_KOFF / FM_VOFF halves, [run region, key position, HKV, D / VRS].
#define FMT_KPTR(row) ((half*)p.part + FM_KOFF + (row) * D)
#define FMT_VPTR(row) ((half*)p.part + FM_VOFF + (row) * VRS)
#else
#define FMT_KPTR(row) ((half*)byteAt(p.kc, (row) * D * 2))
#define FMT_VPTR(row) ((half*)byteAt(p.vc, (row) * VRS * 2))
#endif
#else
#define FMT_KVR FM_BK
#endif
groupshared half fmKV[FMT_KVR][FM_KS];
// #1217: FMT_QKS > 1 (K from device memory, staged queries or their f16 copy; GraphLowerer.Frag8WithScoreSlices) splits the score product's
// reduction into slices over the SIMD-groups: slice g (FM_NSG / FMT_QKS SIMD-groups, its own matmul2d) multiplies dimensions
// [g·D / FMT_QKS, (g + 1)·D / FMT_QKS) of the tile into fmS rows g·BQ .., and the softmax sums the partial scores. As one product of all 8
// SIMD-groups each output fragment ran the whole reduction in sequence (head size 512: 8.3 of a layer's 13.9 ms, Gemma 4 12B pp2048).
#ifndef FMT_QKS
#define FMT_QKS 1
#endif
#if FMT_QKS > 1 && (FM_TQD == 1 || !FMT_KVDEV || D % (FMT_QKS * 16) != 0 || FM_NSG % FMT_QKS != 0)
#error fm FMT_QKS: the split score product needs K from device memory, staged or f16-copied queries and D a multiple of 16 slices
#endif
groupshared float fmS[FMT_QKS * FM_BQ][FM_SS];
groupshared half fmP[FM_BQ][FM_PS];
groupshared float fmR[FM_NSG][FMT_RPS];     // row factors, row r = sg * FMT_RPS + i at [sg][i]

#define FMT_PRELUDE R"(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
namespace sl_fmt
{
typedef metal::tensor<threadgroup half, metal::dextents<int32_t, 2>, metal::tensor_inline> TH;
typedef metal::tensor<threadgroup float, metal::dextents<int32_t, 2>, metal::tensor_inline> TF;
template <int BQ, int BK, int NSG>
using qk_op = mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(BQ, BK, static_cast<int>(metal::dynamic_extent), false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply), metal::execution_simdgroups<NSG>>;
template <int BQ, int N, int BK, int NSG>
using pv_op = mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(BQ, N, BK, false, false, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), metal::execution_simdgroups<NSG>>;
}
// s = q[:, :dp] · k[:, :dp]^T
template <size_t BQ, size_t QS, size_t BK, size_t KS, size_t SS, size_t NSG, size_t RPS>
static inline void sl_fmt_qk(threadgroup metal::array<metal::array<half, QS>, BQ>& q, threadgroup metal::array<metal::array<half, KS>, BK>& k,
    threadgroup metal::array<metal::array<float, SS>, BQ>& s, threadgroup metal::array<metal::array<float, RPS>, NSG>& r, int dp)
{
    sl_fmt::qk_op<BQ, BK, NSG> mm;
    auto tq = sl_fmt::TH(&q[0][0], metal::dextents<int32_t, 2>(dp, BQ), metal::array<int, 2>({1, int(QS)}));
    auto tk = sl_fmt::TH(&k[0][0], metal::dextents<int32_t, 2>(dp, BK), metal::array<int, 2>({1, int(KS)}));
    auto ts = sl_fmt::TF(&s[0][0], metal::dextents<int32_t, 2>(BK, BQ), metal::array<int, 2>({1, int(SS)}));
    mm.run(tq, tk, ts);
}
// s = q[:, :d] · k[:, :d]^T with the queries read as f32 from device memory (rows qstride apart)
template <size_t BK, size_t KS, size_t BQ, size_t SS, size_t NSG, size_t RPS>
static inline void sl_fmt_qk_dev(device float* q, int qstride, int rows, threadgroup metal::array<metal::array<half, KS>, BK>& k,
    threadgroup metal::array<metal::array<float, SS>, BQ>& s, threadgroup metal::array<metal::array<float, RPS>, NSG>& r, int d)
{
    sl_fmt::qk_op<BQ, BK, NSG> mm;
    auto tq = metal::tensor(q, metal::dextents<int32_t, 2>(d, rows), metal::array<int, 2>({1, qstride}));
    auto tk = sl_fmt::TH(&k[0][0], metal::dextents<int32_t, 2>(d, BK), metal::array<int, 2>({1, int(KS)}));
    auto ts = sl_fmt::TF(&s[0][0], metal::dextents<int32_t, 2>(BK, BQ), metal::array<int, 2>({1, int(SS)}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(tq), decltype(tk), float>();
    mm.run(tq, tk, c);
    c.store(ts);
}
// s = q[:, :d] · k[:, :d]^T with the queries read as f16 from device memory (rows qstride apart; FM_TQD 2)
template <size_t BK, size_t KS, size_t BQ, size_t SS, size_t NSG, size_t RPS>
static inline void sl_fmt_qk_devh(device half* q, int qstride, int rows, threadgroup metal::array<metal::array<half, KS>, BK>& k,
    threadgroup metal::array<metal::array<float, SS>, BQ>& s, threadgroup metal::array<metal::array<float, RPS>, NSG>& r, int d)
{
    sl_fmt::qk_op<BQ, BK, NSG> mm;
    auto tq = metal::tensor(q, metal::dextents<int32_t, 2>(d, rows), metal::array<int, 2>({1, qstride}));
    auto tk = sl_fmt::TH(&k[0][0], metal::dextents<int32_t, 2>(d, BK), metal::array<int, 2>({1, int(KS)}));
    auto ts = sl_fmt::TF(&s[0][0], metal::dextents<int32_t, 2>(BK, BQ), metal::array<int, 2>({1, int(SS)}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(tq), decltype(tk), float>();
    mm.run(tq, tk, c);
    c.store(ts);
}
// FMT_KVDEV: s = q · k^T with the K tile read as f16 from the cache (keys rows kstride apart), q staged or (devh) an f16 device copy
template <size_t BQ, size_t QS, size_t SS, size_t NSG, size_t RPS>
static inline void sl_fmt_qk_kd(threadgroup metal::array<metal::array<half, QS>, BQ>& q, device half* k, int kstride, int keys,
    threadgroup metal::array<metal::array<float, SS>, BQ>& s, threadgroup metal::array<metal::array<float, RPS>, NSG>& r, int d)
{
    sl_fmt::qk_op<BQ, SS, NSG> mm;
    auto tq = sl_fmt::TH(&q[0][0], metal::dextents<int32_t, 2>(d, BQ), metal::array<int, 2>({1, int(QS)}));
    auto tk = metal::tensor(k, metal::dextents<int32_t, 2>(d, keys), metal::array<int, 2>({1, kstride}));
    auto ts = sl_fmt::TF(&s[0][0], metal::dextents<int32_t, 2>(SS, BQ), metal::array<int, 2>({1, int(SS)}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(tq), decltype(tk), float>();
    mm.run(tq, tk, c);
    c.store(ts);
}
template <size_t BQ, size_t SS, size_t NSG, size_t RPS>
static inline void sl_fmt_qk_dd(device half* q, int qstride, int rows, device half* k, int kstride, int keys,
    threadgroup metal::array<metal::array<float, SS>, BQ>& s, threadgroup metal::array<metal::array<float, RPS>, NSG>& r, int d)
{
    if constexpr (SS > 16)
    {
        // Key tiles above 16 as 16-key products: one BQ x 32 product from two device operands took 1.4x as long (Gemma 4 head size 256, #910).
        sl_fmt::qk_op<BQ, 16, NSG> m16;
        auto tq = metal::tensor(q, metal::dextents<int32_t, 2>(d, rows), metal::array<int, 2>({1, qstride}));
        for (int kb = 0; kb < int(SS) && kb < keys; kb += 16)
        {
            auto tk = metal::tensor(k + kb * kstride, metal::dextents<int32_t, 2>(d, metal::min(16, keys - kb)), metal::array<int, 2>({1, kstride}));
            auto ts = sl_fmt::TF(&s[0][kb], metal::dextents<int32_t, 2>(16, BQ), metal::array<int, 2>({1, int(SS)}));
            auto c = m16.template get_destination_cooperative_tensor<decltype(tq), decltype(tk), float>();
            m16.run(tq, tk, c);
            c.store(ts);
        }
        return;
    }
    sl_fmt::qk_op<BQ, SS, NSG> mm;
    auto tq = metal::tensor(q, metal::dextents<int32_t, 2>(d, rows), metal::array<int, 2>({1, qstride}));
    auto tk = metal::tensor(k, metal::dextents<int32_t, 2>(d, keys), metal::array<int, 2>({1, kstride}));
    auto ts = sl_fmt::TF(&s[0][0], metal::dextents<int32_t, 2>(SS, BQ), metal::array<int, 2>({1, int(SS)}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(tq), decltype(tk), float>();
    mm.run(tq, tk, c);
    c.store(ts);
}
// FMT_QKS: slice g = sg / (NSG / QKS) of s = q · k^T, dimensions [g·d / QKS, (g + 1)·d / QKS), by NSG / QKS SIMD-groups into rows g·BQ .. of s
// (SR = QKS·BQ rows, BQ = NSG·RPS)
template <size_t SR, size_t SS, size_t NSG, size_t RPS>
static inline void sl_fmt_qk_split(device half* q, int qstride, int rows, device half* k, int kstride, int keys,
    threadgroup metal::array<metal::array<float, SS>, SR>& s, threadgroup metal::array<metal::array<float, RPS>, NSG>& r, int d, int sg)
{
    constexpr int BQ = int(NSG * RPS), QKS = int(SR) / BQ, G = int(NSG) / QKS;
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(BQ, SS, static_cast<int>(metal::dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), metal::execution_simdgroups<G>> mm;
    int g = sg / G, dl = d / QKS, d0 = g * dl;
    auto tq = metal::tensor(q + d0, metal::dextents<int32_t, 2>(dl, rows), metal::array<int, 2>({1, qstride}));
    auto tk = metal::tensor(k + d0, metal::dextents<int32_t, 2>(dl, keys), metal::array<int, 2>({1, kstride}));
    auto ts = sl_fmt::TF(&s[g * BQ][0], metal::dextents<int32_t, 2>(SS, BQ), metal::array<int, 2>({1, int(SS)}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(tq), decltype(tk), float>();
    mm.run(tq, tk, c);
    c.store(ts);
}
// FMT_QKS with staged queries: as sl_fmt_qk_split, q from threadgroup memory
template <size_t BQ, size_t QS, size_t SR, size_t SS, size_t NSG, size_t RPS>
static inline void sl_fmt_qk_split_tq(threadgroup metal::array<metal::array<half, QS>, BQ>& q, device half* k, int kstride, int keys,
    threadgroup metal::array<metal::array<float, SS>, SR>& s, threadgroup metal::array<metal::array<float, RPS>, NSG>& r, int d, int sg)
{
    constexpr int QKS = int(SR / BQ), G = int(NSG) / QKS;
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(BQ, SS, static_cast<int>(metal::dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), metal::execution_simdgroups<G>> mm;
    int g = sg / G, dl = d / QKS, d0 = g * dl;
    auto tq = sl_fmt::TH(&q[0][d0], metal::dextents<int32_t, 2>(dl, BQ), metal::array<int, 2>({1, int(QS)}));
    auto tk = metal::tensor(k + d0, metal::dextents<int32_t, 2>(dl, keys), metal::array<int, 2>({1, kstride}));
    auto ts = sl_fmt::TF(&s[g * BQ][0], metal::dextents<int32_t, 2>(SS, BQ), metal::array<int, 2>({1, int(SS)}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(tq), decltype(tk), float>();
    mm.run(tq, tk, c);
    c.store(ts);
}
// #913: the output cooperative tensor's capacity is a runtime intrinsic (not constexpr, so no static_assert), and FMT_CAP was measured on the
// M6 only. Elements past CAP are not carried between tiles: should a chip report more, they get NaN instead of stale registers, so the
// valid ones among them reach the output as NaN (sampling then throws InvalidLogitsException) instead of a silently wrong attention. On
// the M6 the capacity never exceeds CAP and the loop runs no iteration.
template <size_t CAP, typename C>
static inline void sl_fmt_cap_guard(thread C& c)
{
    for (int i = int(CAP); i < int(c.get_capacity()); i++) c[i] = NAN;
}
// FMT_KVDEV: acc = diag(r) acc + p · v with the V tile read as f16 from the cache (dv columns, keys rows vstride apart); kv only carries KS.
// #1217: products over more than 256 columns (head size 512) run in halves (sl_fmt_halves), each its own matmul2d of N / 2 columns whose
// destination holds half the accumulators, acc[h * CAP / 2 ..].
template <int N>
constexpr int sl_fmt_halves() { return N > 256 && N % 128 == 0 ? 2 : 1; }
template <size_t BQ, size_t PS, size_t KR, size_t KS, size_t NSG, size_t RPS, size_t CAP>
static inline void sl_fmt_pv_vd(threadgroup metal::array<metal::array<half, PS>, BQ>& p, device half* v, int vstride, int keys, int dv,
    threadgroup metal::array<metal::array<half, KS>, KR>& kv, threadgroup metal::array<metal::array<float, RPS>, NSG>& r, thread metal::array<float, CAP>& acc)
{
    constexpr int H = sl_fmt_halves<int(KS) - 8>(), NC = (int(KS) - 8) / H, CH = int(CAP) / H;
    sl_fmt::pv_op<BQ, NC, PS, NSG> mm;
    auto tp = sl_fmt::TH(&p[0][0], metal::dextents<int32_t, 2>(PS, BQ), metal::array<int, 2>({1, int(PS)}));
    for (int h = 0; h < H; h++)
    {
        int cols = metal::min(NC, dv - h * NC);
        if (cols <= 0)
        {
            break;
        }
        auto tv = metal::tensor(v + h * NC, metal::dextents<int32_t, 2>(cols, keys), metal::array<int, 2>({1, vstride}));
        auto c = mm.template get_destination_cooperative_tensor<decltype(tp), decltype(tv), float>();
        int n = metal::min(CH, int(c.get_capacity()));
        for (int i = 0; i < n; i++) c[i] = c.is_valid_element(i) ? acc[h * CH + i] * (&r[0][0])[c.get_multidimensional_index(i)[1]] : 0.0f;
        sl_fmt_cap_guard<CH>(c);
        mm.run(tp, tv, c);
        for (int i = 0; i < n; i++) acc[h * CH + i] = c[i];
    }
}
// acc = diag(r) acc + p · v
template <size_t BQ, size_t PS, size_t BK, size_t KS, size_t NSG, size_t RPS, size_t CAP>
static inline void sl_fmt_pv(threadgroup metal::array<metal::array<half, PS>, BQ>& p, threadgroup metal::array<metal::array<half, KS>, BK>& v,
    threadgroup metal::array<metal::array<float, RPS>, NSG>& r, thread metal::array<float, CAP>& acc)
{
    sl_fmt::pv_op<BQ, KS - 8, BK, NSG> mm;
    auto tp = sl_fmt::TH(&p[0][0], metal::dextents<int32_t, 2>(BK, BQ), metal::array<int, 2>({1, int(PS)}));
    auto tv = sl_fmt::TH(&v[0][0], metal::dextents<int32_t, 2>(KS - 8, BK), metal::array<int, 2>({1, int(KS)}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(tp), decltype(tv), float>();
    int n = metal::min(int(CAP), int(c.get_capacity()));
    for (int i = 0; i < n; i++) c[i] = c.is_valid_element(i) ? acc[i] * (&r[0][0])[c.get_multidimensional_index(i)[1]] : 0.0f;
    sl_fmt_cap_guard<CAP>(c);
    mm.run(tp, tv, c);
    for (int i = 0; i < n; i++) acc[i] = c[i];
}
// o[row * stride + col] = acc * r[row] for row < rows, col < cols; with FMT_KVDEV (v a single row) in sl_fmt_pv_vd's halves
template <size_t BQ, size_t PS, size_t BK, size_t KS, size_t NSG, size_t RPS, size_t CAP>
static inline void sl_fmt_store(threadgroup metal::array<metal::array<half, PS>, BQ>& p, threadgroup metal::array<metal::array<half, KS>, BK>& v,
    threadgroup metal::array<metal::array<float, RPS>, NSG>& r, thread metal::array<float, CAP>& acc, device float* o, int rows, int cols, int stride)
{
    constexpr int H = BK == 1 ? sl_fmt_halves<int(KS) - 8>() : 1, NC = (int(KS) - 8) / H, CH = int(CAP) / H;
    sl_fmt::pv_op<BQ, NC, PS, NSG> mm;   // PS = the key tile
    for (int h = 0; h < H; h++)
    {
        int hc = metal::min(NC, cols - h * NC);
        if (hc <= 0)
        {
            break;
        }
        auto c = mm.template get_destination_cooperative_tensor<sl_fmt::TH, sl_fmt::TH, float>();
        int n = metal::min(CH, int(c.get_capacity()));
        for (int i = 0; i < n; i++) c[i] = c.is_valid_element(i) ? acc[h * CH + i] * (&r[0][0])[c.get_multidimensional_index(i)[1]] : 0.0f;
        sl_fmt_cap_guard<CH>(c);
        auto to = metal::tensor(o + h * NC, metal::dextents<int32_t, 2>(hc, rows), metal::array<int, 2>({1, stride}));
        c.store(to);
    }
}
)"

// Slang spells a parameter of type T[A][B] as T[B][A].
void fmt_qk(__constref groupshared half[FM_QS][FM_BQ] q, __constref groupshared half[FM_KS][FM_BK] k, __constref groupshared float[FM_SS][FM_BQ] s,
            __constref groupshared float[FMT_RPS][FM_NSG] r, int dp)
{
    __target_switch { case metal: __requirePrelude(FMT_PRELUDE); __intrinsic_asm "sl_fmt_qk(*($0), *($1), *($2), *($3), $4)"; }
}
void fmt_qk_dev(float* q, int qstride, int rows, __constref groupshared half[FM_KS][FM_BK] k, __constref groupshared float[FM_SS][FM_BQ] s,
                __constref groupshared float[FMT_RPS][FM_NSG] r, int d)
{
    __target_switch { case metal: __requirePrelude(FMT_PRELUDE); __intrinsic_asm "sl_fmt_qk_dev($0, $1, $2, *($3), *($4), *($5), $6)"; }
}
void fmt_qk_devh(half* q, int qstride, int rows, __constref groupshared half[FM_KS][FM_BK] k, __constref groupshared float[FM_SS][FM_BQ] s,
                 __constref groupshared float[FMT_RPS][FM_NSG] r, int d)
{
    __target_switch { case metal: __requirePrelude(FMT_PRELUDE); __intrinsic_asm "sl_fmt_qk_devh($0, $1, $2, *($3), *($4), *($5), $6)"; }
}
void fmt_qk_kd(__constref groupshared half[FM_QS][FM_BQ] q, half* k, int kstride, int keys, __constref groupshared float[FM_SS][FM_BQ] s,
               __constref groupshared float[FMT_RPS][FM_NSG] r, int d)
{
    __target_switch { case metal: __requirePrelude(FMT_PRELUDE); __intrinsic_asm "sl_fmt_qk_kd(*($0), $1, $2, $3, *($4), *($5), $6)"; }
}
void fmt_qk_dd(half* q, int qstride, int rows, half* k, int kstride, int keys, __constref groupshared float[FM_SS][FM_BQ] s,
               __constref groupshared float[FMT_RPS][FM_NSG] r, int d)
{
    __target_switch { case metal: __requirePrelude(FMT_PRELUDE); __intrinsic_asm "sl_fmt_qk_dd($0, $1, $2, $3, $4, $5, *($6), *($7), $8)"; }
}
void fmt_qk_split(half* q, int qstride, int rows, half* k, int kstride, int keys, __constref groupshared float[FM_SS][FMT_QKS * FM_BQ] s,
                  __constref groupshared float[FMT_RPS][FM_NSG] r, int d, uint sg)
{
    __target_switch { case metal: __requirePrelude(FMT_PRELUDE); __intrinsic_asm "sl_fmt_qk_split($0, $1, $2, $3, $4, $5, *($6), *($7), $8, int($9))"; }
}
void fmt_qk_split_tq(__constref groupshared half[FM_QS][FM_BQ] q, half* k, int kstride, int keys, __constref groupshared float[FM_SS][FMT_QKS * FM_BQ] s,
                     __constref groupshared float[FMT_RPS][FM_NSG] r, int d, uint sg)
{
    __target_switch { case metal: __requirePrelude(FMT_PRELUDE); __intrinsic_asm "sl_fmt_qk_split_tq(*($0), $1, $2, $3, *($4), *($5), $6, int($7))"; }
}
void fmt_pv_vd(__constref groupshared half[FM_PS][FM_BQ] pr, half* v, int vstride, int keys, int dv, __constref groupshared half[FM_KS][FMT_KVR] kv,
               __constref groupshared float[FMT_RPS][FM_NSG] r, inout float acc[FMT_CAP])
{
    __target_switch { case metal: __requirePrelude(FMT_PRELUDE); __intrinsic_asm "sl_fmt_pv_vd(*($0), $1, $2, $3, $4, *($5), *($6), *($7))"; }
}
void fmt_pv(__constref groupshared half[FM_PS][FM_BQ] pr, __constref groupshared half[FM_KS][FM_BK] v, __constref groupshared float[FMT_RPS][FM_NSG] r,
            inout float acc[FMT_CAP])
{
    __target_switch { case metal: __requirePrelude(FMT_PRELUDE); __intrinsic_asm "sl_fmt_pv(*($0), *($1), *($2), *($3))"; }
}
void fmt_store(__constref groupshared half[FM_PS][FM_BQ] pr, __constref groupshared half[FM_KS][FMT_KVR] v, __constref groupshared float[FMT_RPS][FM_NSG] r,
               inout float acc[FMT_CAP], float* o, int rows, int cols, int stride)
{
    __target_switch { case metal: __requirePrelude(FMT_PRELUDE); __intrinsic_asm "sl_fmt_store(*($0), *($1), *($2), *($3), $4, $5, $6, $7)"; }
}

// Rows j0 .. j0 + FM_BK of K or V (dim columns, rows rowStride wide, zero-padded to dimP) into fmKV as f16; rows >= L are zero.
void fmt_load_kv(uint8_t* cache, uint64_t kvRow, uint j0, uint L, uint hk, uint dim, uint rowStride, uint dimP, uint tid, bool values)
{
    uint per = dimP / 8;
    for (uint i = tid; i < FM_BK * per; i += FM_T)
    {
        uint r = i / per, c = (i % per) * 8;
        uint j = j0 + r;
        float v[8];
        if (j < L && c < dim)
        {
            unpack_kv8(load_kv8(cache, (kv_row(kvRow, j) + hk) * rowStride + c, values), v);
        }
        else
        {
            [ForceUnroll] for (uint e = 0; e < 8; e++) v[e] = 0;
        }
        [ForceUnroll] for (uint e = 0; e < 8; e++) fmKV[r][c + e] = half(v[e]);
    }
}

// A K or V tile in two halves (FMT_PF): the 8-value groups of a thread fetched into registers before a tensor operation, staged after it.
#define FMT_KVN ((FM_BK * FM_KVD / 8 + FM_T - 1) / FM_T)
void fmt_fetch(uint8_t* cache, uint64_t kvRow, uint j0, uint L, uint hk, uint dim, uint rowStride, uint dimP, uint tid, bool values, out Kv8 regs[FMT_KVN])
{
    uint per = dimP / 8;
    [ForceUnroll]
    for (uint n = 0; n < FMT_KVN; n++)
    {
        uint i = tid + n * FM_T;
        uint r = i / per, c = (i % per) * 8;
        uint j = j0 + r;
        regs[n] = i < FM_BK * per && j < L && c < dim ? load_kv8(cache, (kv_row(kvRow, j) + hk) * rowStride + c, values) : zero_kv8();
    }
}

void fmt_stage(Kv8 regs[FMT_KVN], uint dimP, uint tid)
{
    uint per = dimP / 8;
    [ForceUnroll]
    for (uint n = 0; n < FMT_KVN; n++)
    {
        uint i = tid + n * FM_T;
        if (i < FM_BK * per)
        {
            uint r = i / per, c = (i % per) * 8;
            float v[8];
            unpack_kv8(regs[n], v);
            [ForceUnroll] for (uint e = 0; e < 8; e++) fmKV[r][c + e] = half(v[e]);
        }
    }
}

#if FMT_KVCONV
// FMT_KVCONV (#910): the rows a prompt pass of `fm` reads ([first window row, n_past + T)) of a quantized cache as f16 into the scratch
// (p.part + FM_KOFF / FM_VOFF halves, [run region, key position, HKV, D / VRS]), so `fm` multiplies them from device memory like an f16
// cache's (as llama.cpp's fa_tensor converts q8_0 caches in a pass of its own). MULTI_SEQ (contiguous or paged): run gid.y into its region
// (fmt_conv_slot; runs of fewer than FMT_CONV_MIN rows convert nothing). Paged f16 caches whose blocks don't hold a whole tile are copied
// the same way (#1218). FMT_CONV_GROUPS workgroups per run stride over its rows.
#ifndef FMT_CONV_GROUPS
#define FMT_CONV_GROUPS 512
#endif
[shader("compute")]
[numthreads(256, 1, 1)]
void fm_kv16(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
    KV_PT_BIND(p)
#if PAGED
    g_pages = p.pages;
#endif
#if MULTI_SEQ
    uint u = gid.y;
    int4 run = int4(p.runs[u * 4], p.runs[u * 4 + 1], p.runs[u * 4 + 2], p.runs[u * 4 + 3]);
    if (uint(run.z) < FMT_CONV_MIN) return;
    uint slot = fmt_conv_slot(p.runs, u);
#ifdef FMT_CONV_RUNS
    if (slot >= FMT_CONV_RUNS) return;   // the lowering's bound rules this out; never write past the copy
#endif
    uint nPast = uint(run.w);
    uint L = nPast + uint(run.z);
    uint64_t base = kv_base(uint(run.x));
    uint64_t region = uint64_t(slot) * FM_SLOT_ROWS;
#else
    uint nPast = p.rt[RT_N_PAST];
    uint L = nPast + p.T;
    uint64_t base = 0;
    uint64_t region = 0;
#endif
#if WINDOW
    uint first = nPast + 1 > WINDOW ? (nPast + 1 - WINDOW) / FM_BK * FM_BK : 0;
#else
    uint first = 0;
#endif
#if LOOKAHEAD && WINDOW && LOOK_BLOCK
    first = min(first, nPast / FM_BK * FM_BK);   // a block's earlier rows of the pass are seen beyond the window
#endif
    uint kPer = HKV * D / 8, vPer = HKV * VRS / 8;   // 8-value groups of a cache row
    half* ks = (half*)p.part + FM_KOFF;
    half* vs = (half*)p.part + FM_VOFF;
    uint64_t total = uint64_t(L - first) * (kPer + vPer);
    for (uint64_t i = gid.x * 256 + ltid.x; i < total; i += FMT_CONV_GROUPS * 256)
    {
        uint j = first + uint(i / (kPer + vPer));
        uint g = uint(i % (kPer + vPer));
        bool isV = g >= kPer;
        uint w = isV ? VRS : D;
        uint gg = isV ? g - kPer : g;
        uint hk = gg / (w / 8), c = gg % (w / 8) * 8;
        float v[8];
        unpack_kv8(load_kv8(isV ? p.vc : p.kc, (kv_row(base, j) + hk) * w + c, isV), v);
        half* dst = (isV ? vs : ks) + ((region + j) * HKV + hk) * w + c;
        [ForceUnroll] for (uint e = 0; e < 8; e++) dst[e] = half(v[e]);
    }
}
#endif

// The online softmax of a score tile (fmS, keys j0 ..): each lane's rows over its FMT_CPL columns, P into fmP, the row factors into fmR.
// #2277: a row's reference m is not its running maximum. It moves (to the row's maximum, the accumulators rescaled by the row factor) only
// when a score of the tile passes it by more than FMT_HEAD, which one any-lane test per pass finds; otherwise the tile needs no cross-lane
// reduction, no rescale exponential and the row factor is 1. P is stored as exp(s - m) · 2^FMT_PBITS: at most e^FMT_HEAD · 2^FMT_PBITS
// (below the f16 maximum), and normal f16 values down to 2^-(14 + FMT_PBITS) of the reference (2^-14 of the maximum before). Each lane
// sums its own columns into l (same scale; the caller adds the row's lanes up once after the last tile). `open`: every key of the tile is
// visible to every row of the block (the cached keys of a prompt pass), so no per-element mask.
// Qwen3-1.7B, 16,384-token prefill in 2,048-row passes on the M6: the softmax 1,140 of 3,160 ms of attention before.
#define FMT_HEAD 4.0
#define FMT_PBITS 10
#define FMT_PLN (FMT_PBITS * 0.6931471805599453)
void fmt_softmax(uint j0, bool open, uint sg, uint lane, float qScale, uint rowOf[FMT_IT], bool rowValid[FMT_IT], uint rowBeg[FMT_IT], uint rowEnd[FMT_IT],
                 inout float m[FMT_IT], inout float l[FMT_IT])
{
    uint cl = lane % FMT_LPR;
    [ForceUnroll]
    for (uint it = 0; it < FMT_IT; it++)
    {
        uint r = rowOf[it];
        float s[FMT_CPL];
        float mx = -1e30;
        [ForceUnroll]
        for (uint c = 0; c < FMT_CPL; c++)
        {
            uint col = cl + c * FMT_LPR;
            uint j = j0 + col;
            float sc = fmS[r][col];
            [ForceUnroll] for (uint g = 1; g < FMT_QKS; g++) sc += fmS[g * FM_BQ + r][col];
            s[c] = open || (rowValid[it] && j < rowEnd[it] && j >= rowBeg[it]) ? sc * qScale : -1e30;
            mx = max(mx, s[c]);
        }
        float corr = 1.0;
        if (WaveActiveAnyTrue(mx > m[it] + FMT_HEAD))
        {
            [ForceUnroll] for (uint o = 1; o < FMT_LPR; o *= 2) mx = max(mx, WaveReadLaneAt(mx, lane ^ o));
            float mNew = max(m[it], mx);
            corr = exp(m[it] - mNew);
            l[it] *= corr;
            m[it] = mNew;
        }
        float mb = m[it] - FMT_PLN;
        float ps = 0;
        [ForceUnroll]
        for (uint c = 0; c < FMT_CPL; c++)
        {
            float pe = s[c] > -1e29 ? exp(s[c] - mb) : 0.0;
            ps += pe;
            fmP[r][cl + c * FMT_LPR] = half(pe);
        }
        l[it] += ps;
        if (cl == 0) fmR[sg][r - sg * FMT_RPS] = corr;
    }
}

// Whether every key of tile j0 is visible to every row of block t0 (rows see keys [0, nPast + t + 1) and more with a lookahead): never
// with a window.
bool fmt_open(uint j0, uint nPast, uint t0)
{
#if WINDOW
    return false;
#else
    return j0 + FM_BK <= nPast + t0 + 1;
#endif
}

[shader("compute")]
[numthreads(FM_T, 1, 1)]
void fm(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
    KV_PT_BIND(p)
#if PAGED
    g_pages = p.pages;
#endif
    uint h = gid.x, t0 = gid.y * FM_BQ;
    uint tid = ltid.x, sg = tid / 32, lane = tid % 32;
    uint hk = h / (HQ / HKV);
    uint64_t kvRow = 0;
    uint qT = p.T, qRow0 = 0;
#if MULTI_SEQ
    uint u = gid.z, blk = gid.y;
    int4 run = int4(p.runs[u * 4], p.runs[u * 4 + 1], p.runs[u * 4 + 2], p.runs[u * 4 + 3]);
    if (blk * FM_BQ >= uint(run.z)) return;
#if MIX_RUN > 0
    if (uint(run.z) < MIX_RUN) return;
#endif
    t0 = blk * FM_BQ; qT = uint(run.z); qRow0 = uint(run.y);
    uint nPast = uint(run.w);
    kvRow = kv_base(uint(run.x));
#if FMT_KVCONV
    uint64_t region = uint64_t(fmt_conv_slot(p.runs, u)) * FM_SLOT_ROWS;   // the run's region of the f16 copy (#1218)
#endif
#else
    uint nPast = p.rt[RT_N_PAST];
#if FMT_KVCONV
    uint64_t region = 0;
#endif
#endif

#if FM_TQD == 2
    // Q rows of the block (times SCALE) as f16 into the scratch [T, HQ, FM_DP], read back by the score product.
    float qScale = 1.0;
    half* qh = (half*)p.part + FM_QOFF;
    for (uint i = tid; i < FM_BQ * FM_DP; i += FM_T)
    {
        uint r = i / FM_DP, d = i % FM_DP, t = t0 + r;
        if (t < qT)
        {
            qh[(uint64_t(qRow0 + t) * HQ + h) * FM_DP + d] = half(d < D ? p.q[uint64_t(qRow0 + t) * QS0 + uint64_t(h) * QS1 + d] * SCALE : 0.0);
        }
    }
    DeviceMemoryBarrierWithGroupSync();
#elif FM_TQD
    float qScale = SCALE;
#else
    float qScale = 1.0;
    // Q rows of the block (times SCALE) as f16.
    for (uint i = tid; i < FM_BQ * FM_DP; i += FM_T)
    {
        uint r = i / FM_DP, d = i % FM_DP, t = t0 + r;
        fmQ[r][d] = half(t < qT && d < D ? p.q[uint64_t(qRow0 + t) * QS0 + uint64_t(h) * QS1 + d] * SCALE : 0.0);
    }
#endif

    uint L = nPast + min(qT, t0 + FM_BQ);   // keys needed by the block's last query
#if WINDOW
    uint jFirst = nPast + t0 + 1 > WINDOW ? (nPast + t0 + 1 - WINDOW) / FM_BK * FM_BK : 0;
#else
    uint jFirst = 0;
#endif
#if LOOKAHEAD
    L += uint(p.look[qRow0 + min(qT, t0 + FM_BQ) - 1]);
#if WINDOW && LOOK_BLOCK
    jFirst = min(jFirst, (nPast + t0 - look_back(p.look, qRow0 + t0)) / FM_BK * FM_BK);
#endif
#endif

    // The score rows this lane works on (FMT_LPR lanes per row), their key ranges and running maxima / sums.
    uint rowOf[FMT_IT];
    uint rowBeg[FMT_IT], rowEnd[FMT_IT];
    bool rowValid[FMT_IT];
    float m[FMT_IT], l[FMT_IT];
    uint cl = lane % FMT_LPR;
    [ForceUnroll]
    for (uint it = 0; it < FMT_IT; it++)
    {
        uint r = sg * FMT_RPS + it * FMT_RPI + lane / FMT_LPR;
        uint tq = t0 + r;
        rowOf[it] = r;
        rowValid[it] = tq < qT;
        rowEnd[it] = nPast + tq + 1;
#if WINDOW
        rowBeg[it] = rowEnd[it] > WINDOW ? rowEnd[it] - WINDOW : 0;
#else
        rowBeg[it] = 0;
#endif
#if LOOKAHEAD
        uint tl = min(tq, qT - 1);
        rowEnd[it] += uint(p.look[qRow0 + tl]);
#if WINDOW && LOOK_BLOCK
        rowBeg[it] = min(rowBeg[it], nPast + tl - look_back(p.look, qRow0 + tl));
#endif
#endif
        m[it] = -1e30;
        l[it] = 0;
    }

    float acc[FMT_CAP];
    [ForceUnroll] for (uint i = 0; i < FMT_CAP; i++) acc[i] = 0;

#if FMT_KVDEV
    // K / V tiles straight from an f16 cache (contiguous, or paged in blocks that hold whole tiles) or its f16 copy: no staging.
    GroupMemoryBarrierWithGroupSync();   // the staged queries
    for (uint j0 = jFirst; j0 < L; j0 += FM_BK)
    {
#if FMT_KVCONV
        uint64_t row = (region + j0) * HKV + hk;
#else
        uint64_t row = kv_row(kvRow, j0) + hk;
#endif
        int keys = int(min(uint(FM_BK), L - j0));
#if FMT_QKS > 1 && FM_TQD == 2
        fmt_qk_split(qh + (uint64_t(qRow0 + t0) * HQ + h) * FM_DP, int(HQ * FM_DP), int(min(uint(FM_BQ), qT - t0)), FMT_KPTR(row), int(HKV * D), keys,
                     fmS, fmR, int(D), sg);
#elif FM_TQD == 2
        fmt_qk_dd(qh + (uint64_t(qRow0 + t0) * HQ + h) * FM_DP, int(HQ * FM_DP), int(min(uint(FM_BQ), qT - t0)), FMT_KPTR(row), int(HKV * D), keys,
                  fmS, fmR, int(D));
#elif FMT_QKS > 1
        fmt_qk_split_tq(fmQ, FMT_KPTR(row), int(HKV * D), keys, fmS, fmR, int(D), sg);
#else
        fmt_qk_kd(fmQ, FMT_KPTR(row), int(HKV * D), keys, fmS, fmR, int(D));
#endif
        GroupMemoryBarrierWithGroupSync();   // scores visible; the previous tile's P·V done with P and the row factors
        fmt_softmax(j0, fmt_open(j0, nPast, t0), sg, lane, qScale, rowOf, rowValid, rowBeg, rowEnd, m, l);
        GroupMemoryBarrierWithGroupSync();
        fmt_pv_vd(fmP, FMT_VPTR(row), int(HKV * VRS), keys, int(DV), fmKV, fmR, acc);
    }
    GroupMemoryBarrierWithGroupSync();
#else
#if FMT_PF
    Kv8 kvr[FMT_KVN];
    if (jFirst < L)
    {
        fmt_fetch(p.kc, kvRow, jFirst, L, hk, D, D, FM_DP, tid, false, kvr);
        fmt_stage(kvr, FM_DP, tid);
    }
#endif
    for (uint j0 = jFirst; j0 < L; j0 += FM_BK)
    {
#if !FMT_PF
        fmt_load_kv(p.kc, kvRow, j0, L, hk, D, D, FM_DP, tid, false);
#endif
        GroupMemoryBarrierWithGroupSync();
#if FMT_PF
        fmt_fetch(p.vc, kvRow, j0, L, hk, DV, VRS, FM_KVD, tid, true, kvr);
#endif
#if FM_TQD == 2
        fmt_qk_devh(qh + (uint64_t(qRow0 + t0) * HQ + h) * FM_DP, int(HQ * FM_DP), int(min(uint(FM_BQ), qT - t0)), fmKV, fmS, fmR, int(FM_DP));
#elif FM_TQD
        fmt_qk_dev(p.q + uint64_t(qRow0 + t0) * QS0 + uint64_t(h) * QS1, int(QS0), int(min(uint(FM_BQ), qT - t0)), fmKV, fmS, fmR, int(D));
#else
        fmt_qk(fmQ, fmKV, fmS, fmR, int(FM_DP));
#endif
        GroupMemoryBarrierWithGroupSync();   // scores visible, K no longer needed

        fmt_softmax(j0, fmt_open(j0, nPast, t0), sg, lane, qScale, rowOf, rowValid, rowBeg, rowEnd, m, l);

#if FMT_PF
        fmt_stage(kvr, FM_KVD, tid);
        GroupMemoryBarrierWithGroupSync();
        bool more = j0 + FM_BK < L;
        if (more) fmt_fetch(p.kc, kvRow, j0 + FM_BK, L, hk, D, D, FM_DP, tid, false, kvr);
        fmt_pv(fmP, fmKV, fmR, acc);
        GroupMemoryBarrierWithGroupSync();   // P, V and the row factors no longer needed
        if (more) fmt_stage(kvr, FM_DP, tid);
#else
        fmt_load_kv(p.vc, kvRow, j0, L, hk, DV, VRS, FM_KVD, tid, true);
        GroupMemoryBarrierWithGroupSync();
        fmt_pv(fmP, fmKV, fmR, acc);
        GroupMemoryBarrierWithGroupSync();   // P, V and the row factors no longer needed
#endif
    }
#endif // FMT_KVDEV

    [ForceUnroll]
    for (uint it = 0; it < FMT_IT; it++)
    {
        float f = 1.0;
        [ForceUnroll] for (uint o = 1; o < FMT_LPR; o *= 2) l[it] += WaveReadLaneAt(l[it], lane ^ o);   // the row's lanes summed their own columns
#if HAS_SINKS
        {
            float sk = p.sinks[h], mf = max(m[it], sk);
            f = exp(m[it] - mf);
            l[it] = l[it] * f + exp(sk - mf + FMT_PLN);
        }
#endif
        if (cl == 0) fmR[sg][rowOf[it] - sg * FMT_RPS] = l[it] > 0 ? f / l[it] : 0.0;
    }
    GroupMemoryBarrierWithGroupSync();
    fmt_store(fmP, fmKV, fmR, acc, p.o + (uint64_t(qRow0 + t0) * HQ + h) * DV, int(min(uint(FM_BQ), qT - t0)), int(DV), int(HQ * DV));
}
#endif // FMT_REG
#else
#define FM_NSG 4
#define FM_T (FM_NSG * 32)
#ifndef FM_DS
#define FM_DS 1
#endif
#ifndef FM_BK
#define FM_BK 16
#endif
#ifndef FM_QREG
#define FM_QREG 0
#endif
#define FM_RG (FM_NSG / FM_DS)                 // row groups of 8 queries
#define FM_BQ (8 * FM_RG)                      // queries per workgroup
#define FM_DP ((D + 15) / 16 * 16)
#define FM_DVP ((DV + 15) / 16 * 16)
#define FM_KVD (FM_DP > FM_DVP ? FM_DP : FM_DVP)
#define FM_QS (FM_DP + 8)                      // f16 row strides in threadgroup memory
#define FM_KS (FM_KVD + 8)
#define FM_QK (FM_DP / FM_DS / 8)              // 8-wide K steps of a subgroup's score products
#define FM_NO (FM_DVP / FM_DS / 8)             // output fragments of a subgroup
#define FM_NF (FM_BK / 8)                      // score fragments per tile
#if FM_QREG
#define FM_KV0 0
#define FM_BUF (FM_BQ * FM_QS > FM_BK * FM_KS ? FM_BQ * FM_QS : FM_BK * FM_KS)
#else
#define FM_KV0 (FM_BQ * FM_QS)
#define FM_BUF (FM_BQ * FM_QS + FM_BK * FM_KS)
#endif
using namespace linalg;
typealias Fm8A = CoopMat<half, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixA>;
typealias Fm8B = CoopMat<half, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixB>;
typealias Fm8C = CoopMat<float, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixAccumulator>;

// FULL_ATTN (#1440): P times FM_PH before its f16 conversion, as fa's FA_PH (#1813): a bidirectional row's probabilities relative to the
// running maximum fall below f16's normal range for keys far below it. The causal form keeps 1 (its sums unchanged).
#if FULL_ATTN
#define FM_PH 16384.0
#else
#define FM_PH 1.0
#endif

groupshared half fmBuf[FM_BUF];
#if FM_DS > 1
groupshared float2 fmX[FM_NSG * FM_NF * 32];   // partial scores of each subgroup, per lane
#endif

// The two elements lane `l` holds of an 8x8 simdgroup matrix: row fm_row(l), columns fm_col(l) and fm_col(l) + 1.
uint fm_row(uint l) { return ((l >> 2) & 4) + ((l >> 1) & 3); }
uint fm_col(uint l) { return ((l >> 2) & 2) * 2 + (l & 1) * 2; }

// Element access Slang's CoopMat has no Metal form for (its subscripts and products by scalars are refused there). thread_elements()
// returns the matrix's whole storage type (vec<T, 64>) on current Metal compilers, whose first two entries are the lane's elements (as MLX
// reads them).
float2 fm_get(Fm8C m)
{
    __target_switch
    {
    case metal: __intrinsic_asm "float2(*reinterpret_cast<thread float2*>(&($0).thread_elements()))";
    }
}

void fm_set(inout Fm8C m, float2 v)
{
    __target_switch
    {
    case metal: __intrinsic_asm "(*reinterpret_cast<thread float2*>(&(*($0)).thread_elements())) = ($1)";
    }
}

// The probabilities of an accumulator as an f16 A operand (the same element layout for every simdgroup_matrix type).
void fm_to_a(Fm8C c, inout Fm8A a)
{
    __target_switch
    {
    case metal: __intrinsic_asm "(*reinterpret_cast<thread half2*>(&(*($1)).thread_elements())) = half2(*reinterpret_cast<thread float2*>(&($0).thread_elements()))";
    }
}

// Rows j0 .. j0 + FM_BK of K or V (dim columns, rows rowStride wide or KV_STRIDED's, zero-padded to dimP) into fmBuf at FM_KV0 as f16; rows >= L
// are zero.
void fm_load_kv(uint8_t* cache, uint64_t kvRow, uint j0, uint L, uint hk, uint dim, uint rowStride, uint dimP, uint tid, bool values)
{
    uint per = dimP / 8;
    for (uint i = tid; i < FM_BK * per; i += FM_T)
    {
        uint r = i / per, c = (i % per) * 8;
        uint j = j0 + r;
        uint o = FM_KV0 + r * FM_KS + c;
        float v[8];
        if (j < L && c < dim)
        {
            unpack_kv8(load_kv8(cache, fa_kv_elem(kvRow, j, hk, rowStride, values) + c, values), v);
        }
        else
        {
            [ForceUnroll] for (uint e = 0; e < 8; e++) v[e] = 0;
        }
        [ForceUnroll] for (uint e = 0; e < 8; e++) fmBuf[o + e] = half(v[e]);
    }
}

[shader("compute")]
[numthreads(FM_T, 1, 1)]
void fm(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
    KV_PT_BIND(p)
#if PAGED
    g_pages = p.pages;
#endif
    uint h = gid.x, t0 = gid.y * FM_BQ;
    uint tid = ltid.x, sg = tid / 32, lane = tid % 32;
    uint rg = sg / FM_DS, dh = sg % FM_DS;
    uint hk = h / (HQ / HKV);
    uint64_t kvRow = 0;
    uint qT = p.T, qRow0 = 0;
#if MULTI_SEQ
    uint u = gid.z, blk = gid.y;
    int4 run = int4(p.runs[u * 4], p.runs[u * 4 + 1], p.runs[u * 4 + 2], p.runs[u * 4 + 3]);
    if (blk * FM_BQ >= uint(run.z)) return;
#if MIX_RUN > 0
    if (uint(run.z) < MIX_RUN) return;
#endif
    t0 = blk * FM_BQ; qT = uint(run.z); qRow0 = uint(run.y);
    uint nPast = uint(run.w);
    kvRow = kv_base(uint(run.x));
#elif FULL_ATTN
    uint nPast = 0;
#else
    uint nPast = p.rt[RT_N_PAST];
#endif

    // Q rows of the block (times SCALE) as f16.
    for (uint i = tid; i < FM_BQ * FM_DP; i += FM_T)
    {
        uint r = i / FM_DP, d = i % FM_DP, t = t0 + r;
        fmBuf[r * FM_QS + d] = half(t < qT && d < D ? p.q[uint64_t(qRow0 + t) * QS0 + uint64_t(h) * QS1 + d] * SCALE : 0.0);
    }
    GroupMemoryBarrierWithGroupSync();
    uint qa = rg * 8 * FM_QS + dh * (FM_DP / FM_DS);
#if FM_QREG
    Fm8A q[FM_QK];
    [ForceUnroll] for (uint k = 0; k < FM_QK; k++) q[k] = Fm8A.Load<CoopMatMatrixLayout.RowMajor>(fmBuf, qa + k * 8, FM_QS);
    GroupMemoryBarrierWithGroupSync();   // the K / V tiles overwrite the staged queries
#endif

    uint tq = t0 + rg * 8 + fm_row(lane);
    bool rowValid = tq < qT;
#if FULL_ATTN
    uint L = p.T, rowEnd = p.T;              // every key of the launch (bidirectional)
#else
    uint L = nPast + min(qT, t0 + FM_BQ);   // keys needed by the block's last query
    uint rowEnd = nPast + tq + 1;
#endif
#if WINDOW
    uint rowBeg = rowEnd > WINDOW ? rowEnd - WINDOW : 0;
    uint jFirst = nPast + t0 + 1 > WINDOW ? (nPast + t0 + 1 - WINDOW) / FM_BK * FM_BK : 0;
#else
    uint rowBeg = 0, jFirst = 0;
#endif
#if LOOKAHEAD
    // Rows that see later rows of the pass (per lane: one row each): the limits never decrease within a run, so the block's last row
    // has the largest key range; the window still counts back from the own position.
    uint tl = min(tq, qT - 1);
    rowEnd += uint(p.look[qRow0 + tl]);
    L += uint(p.look[qRow0 + min(qT, t0 + FM_BQ) - 1]);
#if WINDOW && LOOK_BLOCK
    // The earlier rows of a row's block stay visible beyond the window; block starts never decrease, so the first row's is the lowest.
    rowBeg = min(rowBeg, nPast + tl - look_back(p.look, qRow0 + tl));
    jFirst = min(jFirst, (nPast + t0 - look_back(p.look, qRow0 + t0)) / FM_BK * FM_BK);
#endif
#endif

    float m = -1e30, l = 0;
    Fm8C o[FM_NO];
    [ForceUnroll] for (uint i = 0; i < FM_NO; i++) o[i] = Fm8C(0.0);
    uint kb = dh * (FM_DP / FM_DS), vb = dh * (FM_DVP / FM_DS);

    for (uint j0 = jFirst; j0 < L; j0 += FM_BK)
    {
        fm_load_kv(p.kc, kvRow, j0, L, hk, D, D, FM_DP, tid, false);
        GroupMemoryBarrierWithGroupSync();

        Fm8C s[FM_NF];
        [ForceUnroll] for (uint f = 0; f < FM_NF; f++) s[f] = Fm8C(0.0);
        [ForceUnroll]
        for (uint k = 0; k < FM_QK; k++)
        {
#if FM_QREG
            Fm8A a = q[k];
#else
            Fm8A a = Fm8A.Load<CoopMatMatrixLayout.RowMajor>(fmBuf, qa + k * 8, FM_QS);
#endif
            [ForceUnroll]
            for (uint f = 0; f < FM_NF; f++)
            {
                Fm8B b = Fm8B.Load<CoopMatMatrixLayout.ColumnMajor>(fmBuf, FM_KV0 + f * 8 * FM_KS + kb + k * 8, FM_KS);
                s[f] = coopMatMulAdd<float, false>(a, b, s[f]);
            }
        }
        float2 sv[FM_NF];
        [ForceUnroll] for (uint f = 0; f < FM_NF; f++) sv[f] = fm_get(s[f]);
#if FM_DS > 1
        [ForceUnroll] for (uint f = 0; f < FM_NF; f++) fmX[(sg * FM_NF + f) * 32 + lane] = sv[f];
#endif
        GroupMemoryBarrierWithGroupSync();   // K no longer needed (partial scores visible)
#if FM_DS > 1
        [ForceUnroll] for (uint f = 0; f < FM_NF; f++) sv[f] += fmX[((sg ^ 1) * FM_NF + f) * 32 + lane];
#endif

        // Online softmax of this lane's row over its two columns of every fragment.
        float mx = -1e30;
        [ForceUnroll]
        for (uint f = 0; f < FM_NF; f++)
        {
            uint j = j0 + f * 8 + fm_col(lane);
            bool v0 = rowValid && j < rowEnd && j >= rowBeg;
            bool v1 = rowValid && j + 1 < rowEnd && j + 1 >= rowBeg;
            sv[f] = float2(v0 ? sv[f].x : -1e30, v1 ? sv[f].y : -1e30);
            mx = max(mx, max(sv[f].x, sv[f].y));
        }
        mx = max(mx, WaveReadLaneAt(mx, lane ^ 1));
        mx = max(mx, WaveReadLaneAt(mx, lane ^ 8));
        float mNew = max(m, mx);
        float corr = exp(m - mNew);
        float ps = 0;
        Fm8A pa[FM_NF];
        [ForceUnroll]
        for (uint f = 0; f < FM_NF; f++)
        {
            float2 pe = float2(sv[f].x > -1e29 ? exp(sv[f].x - mNew) : 0.0, sv[f].y > -1e29 ? exp(sv[f].y - mNew) : 0.0);
            ps += pe.x + pe.y;
            fm_set(s[f], pe * FM_PH);
            pa[f] = Fm8A(0.0h);
            fm_to_a(s[f], pa[f]);
        }
        ps += WaveReadLaneAt(ps, lane ^ 1);
        ps += WaveReadLaneAt(ps, lane ^ 8);
        l = l * corr + ps;
        m = mNew;
        [ForceUnroll] for (uint i = 0; i < FM_NO; i++) fm_set(o[i], fm_get(o[i]) * corr);

        fm_load_kv(p.vc, kvRow, j0, L, hk, DV, VRS, FM_DVP, tid, true);
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll]
        for (uint f = 0; f < FM_NF; f++)
        {
            [ForceUnroll]
            for (uint i = 0; i < FM_NO; i++)
            {
                Fm8B b = Fm8B.Load<CoopMatMatrixLayout.RowMajor>(fmBuf, FM_KV0 + f * 8 * FM_KS + vb + i * 8, FM_KS);
                o[i] = coopMatMulAdd<float, false>(pa[f], b, o[i]);
            }
        }
        GroupMemoryBarrierWithGroupSync();   // V no longer needed
    }

#if HAS_SINKS
    {
        float sk = p.sinks[h], mf = max(m, sk), cf = exp(m - mf);
        l = l * cf + exp(sk - mf);
        [ForceUnroll] for (uint i = 0; i < FM_NO; i++) fm_set(o[i], fm_get(o[i]) * cf);
    }
#endif
    if (rowValid)
    {
        float inv = l > 0 ? 1.0 / (l * FM_PH) : 0.0;
        float* orow = p.o + (uint64_t(qRow0 + tq) * HQ + h) * DV;
        [ForceUnroll]
        for (uint i = 0; i < FM_NO; i++)
        {
            float2 v = fm_get(o[i]) * inv;
            uint c = vb + i * 8 + fm_col(lane);
            if (c < DV) orow[c] = v.x;
            if (c + 1 < DV) orow[c + 1] = v.y;
        }
    }
}
#endif // FM_TM
#endif

#ifdef KERNEL_FE
// ---------------------------------------------------------------------------------------------
// Flash attention for bidirectional encoders: FULL_ATTN without WINDOW, CAUSAL, distance biases or softcap (optional HAS_SINKS: one
// logit per head joining the softmax denominator of direct outputs, not SINK_ROWS;
// HAS_MASK, SEQ_ROWS, CROSS_ATTN, FA_KSPLIT, FA_SPLIT; SPANS: packed sequences, the block's keys the union of its rows' spans, each
// row seeing its own; DIS_BIAS with one sequence, SPANS or SEQ_ROWS = SEQ_KEYS, added where the mask is). A workgroup handles FE_BR = 64 queries of one head with 4 subgroups;
// subgroup sg owns rows sg * 16 .. + 16 for the whole key loop, so its query fragments and output accumulators stay in
// registers and its scores and probabilities only pass through its own shared slices (subgroup barriers). The workgroup shares
// the K/V tiles of FE_BC keys, fetched into registers one tile ahead: two workgroup barriers per tile. FA_SPLIT: Q, K, V and P
// in two f16 parts (three products each, near-f32 accuracy); otherwise single f16 products. SCALE multiplies the f32 scores; P
// is scaled by 2^12 before its f16 conversion. Head sizes are zero-padded to 16 (D % 8 == DV % 8 == 0, padded sizes <= 128; with
// FE_REG up to 512, FE_DS above 256);
// 32-wide subgroups.
// FE_CAUSAL (not FULL_ATTN; prefill against a KV cache): query t sees keys [0, n_past + t] (WINDOW: its last WINDOW of them, the
// block's key loop starting at its first query's window); a block reads only the keys its
// last query sees. One sequence: the blocks run longest first. MULTI_SEQ: grid z = runs (· FA_KSPLIT with FE_KCHUNK; optionally paged, MIX_RUN). LOOKAHEAD: query t
// also sees keys up to n_past + t + look[t] (see LOOKAHEAD), its window still counting back from n_past + t.
// FE_REG (not FA_SPLIT; DeviceFeatures.MatrixMmaLayout): the fragments hold their elements in the layout of the 16x8x16 MMA
// instructions (lane l: rows l / 4 and l / 4 + 8, columns 2 (l % 4) + {0, 1, 8, 9}; accumulators and A operands alike), so
// the softmax runs on the score accumulators in registers (row maxima and sums over the four lanes of a row) and the
// probabilities become the A operands of P·V directly: no score, probability or row-factor staging in shared memory and no
// subgroup barriers in the key loop. FE_BC (keys per tile) 64 with FE_REG, else 32.
using namespace linalg;
#ifndef FE_CAUSAL
#define FE_CAUSAL 0
#endif
#ifndef FE_REG
#define FE_REG 0
#endif
#if FE_REG && FA_SPLIT
#error "FE_REG takes single f16 products"
#endif
// FE_BR: queries per workgroup, 16 per subgroup (64 unless FE_REG).
#ifndef FE_BR
#define FE_BR 64
#endif
#if !FE_REG && FE_BR != 64
#error "the staged softmax takes 64-query blocks"
#endif
#ifndef FE_BC
#define FE_BC (FE_REG ? 64 : 32)
#endif
// FE_DS (FE_REG only): subgroups sharing a 16-row group, each holding the query fragments of its share of the key dimensions and
// the output accumulators of its share of the value dimensions (2 for head sizes above 256, so the registers stay those of 256).
// Per tile the pair's partial scores are exchanged through feX and summed in the same order in both, so both run the same softmax.
#ifndef FE_DS
#define FE_DS 1
#endif
#if FE_DS != 1 && (!FE_REG || FE_DS != 2)
#error "FE_DS = 2 takes the register softmax"
#endif
#define FE_T (FE_BR * 2 * FE_DS)
#define FE_DP ((D + 15) / 16 * 16)
#define FE_DVP ((DV + 15) / 16 * 16)
#define FE_QS (FE_DP + 8)
#define FE_KS (FE_DP + 8)
#define FE_VS (FE_DVP + 8)
#define FE_PS (FE_BC + 8)
#define FE_SS (FE_BC + 4)                         // score row stride (floats): conflict-free fragment stores
#define FE_KT (FE_BC * FE_KS)                      // halves of one K part
#define FE_VT (FE_BC * FE_VS)                      // halves of one V part
// FE_QPASS (FE_REG only): Q is staged in passes of FE_BR / FE_QPASS rows, each pass's subgroups loading their fragments before the
// next one overwrites it, so that a block of queries whose staged rows would not fit the shared memory (64 queries of head size 512:
// 66 KiB) shares each key tile.
#ifndef FE_QPASS
#define FE_QPASS 1
#endif
#if FE_QPASS > 1 && (!FE_REG || FA_SPLIT || (FE_BR / FE_QPASS) % 16 != 0)
#error "FE_QPASS takes the register softmax and passes of whole row groups"
#endif
#define FE_QR (FE_BR / FE_QPASS)                    // query rows staged per pass
#define FE_QT (FE_QR * FE_QS)                      // halves of one staged Q part
#if FA_SPLIT
#define FE_PARTS 2                                 // f16 parts per value (hi, lo)
#else
#define FE_PARTS 1
#endif
// FE_KVSHARE (FE_REG with FE_DS = 2): the K and V tiles of a key tile take turns in one buffer, which the pair's score exchange also
// reuses (instead of feX), so that 32-key tiles of head size 512 fit 48 KiB (K, V: 32.5 KiB each, the exchange 16 KiB). Per tile:
// K stored, V fetched while Q·Kᵀ runs, the exchange, V stored over K, the next tile's K fetched while P·V runs (six workgroup
// barriers per tile; the separate tiles take four per 16 keys). Measured slower than 16-key tiles on the RTX PRO 6000 (NVIDIA Vulkan:
// both forms at 255 registers, this one spills more; docs/benchmarks.md section 146), so the lowering takes it only on request.
#ifndef FE_KVSHARE
#define FE_KVSHARE 0
#endif
#if FE_KVSHARE && (!FE_REG || FE_DS != 2)
#error "FE_KVSHARE takes the register softmax with split head dimensions"
#endif
#if FE_KVSHARE
#define FE_VO 0                                    // V over K
#define FE_KVH (FE_KT > FE_VT ? FE_KT : FE_VT)
#define FE_XH (2 * (FE_T / 32) * (FE_BC / 16) * 8 * 32)   // halves of the score exchange (f32)
#define FE_KVX (FE_KVH > FE_XH ? FE_KVH : FE_XH)
#define FE_BUF (FE_KVX > FE_QT ? FE_KVX : FE_QT)
#else
#define FE_VO (FE_PARTS * FE_KT)                   // first half of the V tile (after the K parts)
#define FE_KVH (FE_PARTS * (FE_KT + FE_VT))
#define FE_BUF (FE_KVH > FE_PARTS * FE_QT ? FE_KVH : FE_PARTS * FE_QT)
#endif
#define FE_KC (FE_DP / 8)                           // 8-value chunks per K row
#define FE_VC (FE_DVP / 8)
#define FE_KPT ((FE_BC * FE_KC + FE_T - 1) / FE_T)  // K chunks per thread and tile
#define FE_VPT ((FE_BC * FE_VC + FE_T - 1) / FE_T)
#define FE_ND (FE_DP / 16)
#define FE_NO (FE_DVP / 16)
#define FE_NDW (FE_ND / FE_DS)                     // K steps of a subgroup's share of Q·Kᵀ
#define FE_NOW (FE_NO / FE_DS)                     // output fragments of a subgroup
#if FE_DS > 1 && (FE_ND % FE_DS != 0 || FE_NO % FE_DS != 0)
#error "FE_DS needs head sizes split into whole fragments"
#endif
// O_SPLIT (bidirectional FE_REG with FE_DS 1, no key ranges, DV % 32 == 0; #1712): the epilogue also writes the output as the rows the
// o projection's split-f16 GEMM reads with X_BLOCKS (common.slang, block-scaled rows with O_SPLIT_HALVES 1, block-split rows with 2), row
// qRow0 + t of HQ · DV values, so no split_rows / split_blocks launch converts the f32 rows. O_SPLIT 1: the f32 rows too; 2: these rows only.
// A 32-value block is two output fragments of one head: each lane holds 8 values of each of its two rows, the 4 lanes of a quad the
// whole block row, as in gemm_cm2's Y_SPLIT store, whose rounding and scale rule (split_scale of the block's largest magnitude,
// split_h2) it repeats.
#ifndef O_SPLIT_HALVES
#define O_SPLIT_HALVES 1
#endif
#if O_SPLIT && (!FE_REG || FE_DS != 1 || FA_KSPLIT != 1 || FE_CAUSAL || !FULL_ATTN || DV % 32 != 0)
#error "O_SPLIT takes bidirectional fe with the register softmax, FE_DS 1, no key ranges and DV % 32 == 0"
#endif
#if O_Q8 && (O_SPLIT || !FE_REG || FE_DS != 1 || FA_KSPLIT != 1 || FE_CAUSAL || !FULL_ATTN || DV % 32 != 0)
#error "O_Q8 takes bidirectional fe with the register softmax, FE_DS 1, no key ranges and DV % 32 == 0, without O_SPLIT"
#endif
// O_H16 (bidirectional FE_REG without key ranges or FA_SPLIT, DV even; #1748): the epilogue also writes the output as the plain f16 rows
// (HQ · DV halves per row, f32tof16 of the stored values: to_f16's bits) that the o projection's f16 tensor-core GEMM reads, so no
// x→f16 conversion runs. No range guard: every output value is a convex combination of V values, which fe holds as f16 (no FA_SPLIT),
// so it lies in f16's range. O_H16 1: the f32 rows too; 2: these rows only.
#if O_H16 && (O_SPLIT || O_Q8 || !FE_REG || FA_KSPLIT != 1 || FA_SPLIT || FE_CAUSAL || !FULL_ATTN || HAS_SINKS || DV % 2 != 0)
#error "O_H16 takes bidirectional fe with the register softmax, no key ranges, split products or sinks, and an even DV"
#endif
// Q_F16 (fe without FA_SPLIT, D % 8 == 0; #1720): p.q holds the query rows as f16 (rows QS0 halves apart, heads QS1, 16-byte aligned),
// the f16 copy that an encoder's fused Q / K / V projection stores with its K / V rows (matmul.slang Y_HALF): the staging copies them
// as they are instead of converting f32 queries (the copy rounds with f32tof16 as pack_half8 does, so the fragments hold the same bits).
#ifndef Q_F16
#define Q_F16 0
#endif
#if Q_F16 && (FA_SPLIT || D % 8 != 0)
#error "Q_F16 takes fe without FA_SPLIT and head sizes in 8-value groups"
#endif
#define FE_YS_K (uint64_t(HQ) * DV)
#define FE_YS_ROW_BYTES (2 * O_SPLIT_HALVES * FE_YS_K + SPLIT_BLOCK_SCALE_BYTES(FE_YS_K))
#define FE_P_SCALE 4096.0
// FE_KCHUNK > 0 (FE_CAUSAL, FA_KSPLIT > 1; no WINDOW, LOOKAHEAD or sinks): adaptive key ranges. A block whose last query
// sees L keys splits them into ceil(L / FE_KCHUNK) ranges (at most FA_KSPLIT, equal whole tiles), one workgroup each (grid z = range,
// MULTI_SEQ: run · FA_KSPLIT + range; the others exit) writing unnormalized partials (global rows) for `combine` (same FE_KCHUNK, FE_BR,
// MULTI_SEQ and MIX_RUN), which merges the rows of split blocks only;
// a block of one range writes its output directly. At long contexts every block of a pass reads nearly the same keys, so a grid of
// few waves (Qwen3.8-27B, 2,048 rows: 24 heads x 32 blocks on 2 x 188 workgroup slots of the RTX PRO 6000) leaves most of the GPU
// idle in its last wave; ranges of about FE_KCHUNK keys fill it (#1332).
#ifndef FE_KCHUNK
#define FE_KCHUNK 0
#endif
#if FE_KCHUNK && (!FE_CAUSAL || WINDOW || LOOKAHEAD || HAS_SINKS || FA_KSPLIT < 2)
#error "FE_KCHUNK takes the causal form with key ranges, without windows, lookahead or sinks"
#endif
#if SPANS && (FE_CAUSAL || SEQ_ROWS || CROSS_ATTN || CAUSAL || WINDOW || FA_KSPLIT > 1)
#error "fe takes SPANS in the bidirectional self-attention form without key splits"
#endif
#if DIS_BIAS && (FE_CAUSAL || CROSS_ATTN || SEQ_ROWS != SEQ_KEYS)
#error "fe takes DIS_BIAS in the bidirectional self-attention form (one sequence, SPANS or SEQ_ROWS = SEQ_KEYS)"
#endif
#if SPANS
groupshared uint feSpan[2 * (FE_T / 32)];   // per subgroup the first and the end key row of its rows' spans (block key range)
#endif
#if SL_TARGET_CUDA
#include "cuda_mma.slang"
typealias FeA = CuA16;
typealias FeB = CuB16;
typealias FeC = CuAccF;
#else
typealias FeA = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias FeB = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias FeC = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;
#endif

groupshared uint4 feBuf[FE_BUF / 8];          // staged Q (hi, lo), then the K / V tiles (hi, lo each): packed halves, 8 per uint4
#if !FE_REG
groupshared float feS[4 * 16 * FE_SS];        // per-subgroup scores, then output staging
groupshared half feP[4 * 16 * FE_PS];         // per-subgroup probabilities (hi parts)
#if FA_SPLIT
groupshared half fePl[4 * 16 * FE_PS];        // (lo parts)
#endif
groupshared float feC[4 * 256];               // per-subgroup row factors as 16 x 16 matrices
#endif
#if FA_SPLIT
// Power-of-two scales (split_scale_outside) that bring each query row, each key row of the staged tile and the staged V tile as
// a whole whose largest magnitude is outside [2^-6, 2^15) into [2^14, 2^15) before the f16 split, so neither part over- or
// underflows whatever the magnitudes (in range: scale 1, the unscaled rounding); the scores and
// the tile's P·V products are unscaled exactly. Maxima as f32 bits (non-negative floats order like their bits).
// One array of f32 bits (separate groupshared scalars miscompiled in fa): FE_BR query row scales, FE_BC key row maxima of the
// tile being staged, FE_BC inverse key row scales of the staged tile, the V tile's maximum and its inverse scale.
groupshared uint feScales[FE_BR + 2 * FE_BC + 2];
#define FE_QSCALE 0
#define FE_KMAX FE_BR
#define FE_KINV (FE_BR + FE_BC)
#define FE_VMAX (FE_BR + 2 * FE_BC)
#define FE_VINV (FE_BR + 2 * FE_BC + 1)
#endif

// 8 values into feBuf at half offset `index` (a multiple of 8) as one packed store (FA_SPLIT: hi parts there, lo parts at
// loIndex).
void fe_put8(float v[8], uint index, uint loIndex)
{
#if FA_SPLIT
    float h[8], l[8];
    [ForceUnroll]
    for (uint e = 0; e < 8; e++)
    {
        h[e] = asfloat((asuint(v[e]) + 0x1000u) & 0xFFFFE000u);
        l[e] = v[e] - h[e];
    }
    feBuf[index / 8] = pack_half8(h);
    feBuf[loIndex / 8] = pack_half8(l);
#else
    feBuf[index / 8] = pack_half8(v);
#endif
}

#if FA_SPLIT
// fe_put8 of v times the power of two `scale`.
void fe_put8_scaled(float v[8], float scale, uint index, uint loIndex)
{
    float w[8];
    [ForceUnroll] for (uint e = 0; e < 8; e++) w[e] = v[e] * scale;
    fe_put8(w, index, loIndex);
}

float max_abs8(float v[8])
{
    float a = 0;
    [ForceUnroll] for (uint e = 0; e < 8; e++) a = max(a, abs(v[e]));
    return a;
}
#endif

// Loads of K (V) rows j0 .. j0 + FE_BC into registers (rows >= jEnd and padding columns are zero).
void fe_fetch_k(out Kv8 kb[FE_KPT], uint8_t* kc, uint64_t kvRow, uint j0, uint jEnd, uint hk, uint tid)
{
    [ForceUnroll]
    for (uint k = 0; k < FE_KPT; k++)
    {
        uint i = tid + k * FE_T, r = i / FE_KC, c = (i % FE_KC) * 8;
        bool valid = i < FE_BC * FE_KC && j0 + r < jEnd && c < D;
        kb[k] = valid ? load_kv8(kc, K_ELEM(kv_key(kvRow, j0 + r), hk) + c, false) : zero_kv8();
    }
}

void fe_fetch_v(out Kv8 vb[FE_VPT], uint8_t* vc, uint64_t kvRow, uint j0, uint jEnd, uint hk, uint tid)
{
    [ForceUnroll]
    for (uint k = 0; k < FE_VPT; k++)
    {
        uint i = tid + k * FE_T, r = i / FE_VC, c = (i % FE_VC) * 8;
        bool valid = i < FE_BC * FE_VC && j0 + r < jEnd && c < DV;
        vb[k] = valid ? load_kv8(vc, V_ELEM(kv_key(kvRow, j0 + r), hk) + c, true) : zero_kv8();
    }
}

void fe_fetch(out Kv8 kb[FE_KPT], out Kv8 vb[FE_VPT], uint8_t* kc, uint8_t* vc, uint64_t kvRow, uint j0, uint jEnd, uint hk, uint tid)
{
    fe_fetch_k(kb, kc, kvRow, j0, jEnd, hk, tid);
    fe_fetch_v(vb, vc, kvRow, j0, jEnd, hk, tid);
}

#if !FA_SPLIT
// fe_store's K (V) half (single f16 parts).
void fe_store_k(Kv8 kb[FE_KPT], uint tid)
{
    [ForceUnroll]
    for (uint k = 0; k < FE_KPT; k++)
    {
        uint i = tid + k * FE_T;
        if (i < FE_BC * FE_KC)
        {
            uint o = i / FE_KC * FE_KS + (i % FE_KC) * 8;
#if KV_FMT == FMT_F16
            feBuf[o / 8] = kb[k].u;   // already packed halves
#else
            float v[8];
            unpack_kv8(kb[k], v);
            fe_put8(v, o, FE_KT + o);
#endif
        }
    }
}

void fe_store_v(Kv8 vb[FE_VPT], uint tid)
{
    [ForceUnroll]
    for (uint k = 0; k < FE_VPT; k++)
    {
        uint i = tid + k * FE_T;
        if (i < FE_BC * FE_VC)
        {
            uint o = FE_VO + i / FE_VC * FE_VS + (i % FE_VC) * 8;
#if KV_FMT == FMT_F16
            feBuf[o / 8] = vb[k].u;
#else
            float v[8];
            unpack_kv8(vb[k], v);
            fe_put8(v, o, FE_VT + o);
#endif
        }
    }
}
#endif

// Fetched rows into feBuf as f16 parts: K hi at 0, K lo at FE_KT, V hi at FE_VO, V lo at FE_VO + FE_VT. FA_SPLIT: the maxima of
// the key rows and the V tile first (feScales, zero on entry), then the scaled parts; the maxima are cleared after the caller's
// next barrier.
void fe_store(Kv8 kb[FE_KPT], Kv8 vb[FE_VPT], uint tid)
{
#if FA_SPLIT
    float vmax = 0;
    [ForceUnroll]
    for (uint k = 0; k < FE_KPT; k++)
    {
        uint i = tid + k * FE_T;
        if (i < FE_BC * FE_KC)
        {
            float v[8];
            unpack_kv8(kb[k], v);
            InterlockedMax(feScales[FE_KMAX + i / FE_KC], asuint(max_abs8(v)));
        }
    }
    [ForceUnroll]
    for (uint k = 0; k < FE_VPT; k++)
    {
        uint i = tid + k * FE_T;
        if (i < FE_BC * FE_VC)
        {
            float v[8];
            unpack_kv8(vb[k], v);
            vmax = max(vmax, max_abs8(v));
        }
    }
    vmax = WaveActiveMax(vmax);
    if (WaveIsFirstLane())
    {
        InterlockedMax(feScales[FE_VMAX], asuint(vmax));
    }
    GroupMemoryBarrierWithGroupSync();
    float vScale = split_scale_outside(asfloat(feScales[FE_VMAX]));
    [ForceUnroll]
    for (uint k = 0; k < FE_KPT; k++)
    {
        uint i = tid + k * FE_T;
        if (i < FE_BC * FE_KC)
        {
            float v[8];
            unpack_kv8(kb[k], v);
            float kScale = split_scale_outside(asfloat(feScales[FE_KMAX + i / FE_KC]));
            uint o = i / FE_KC * FE_KS + (i % FE_KC) * 8;
            fe_put8_scaled(v, kScale, o, FE_KT + o);
            if (i % FE_KC == 0)
            {
                feScales[FE_KINV + i / FE_KC] = asuint(1.0 / kScale);
            }
        }
    }
    [ForceUnroll]
    for (uint k = 0; k < FE_VPT; k++)
    {
        uint i = tid + k * FE_T;
        if (i < FE_BC * FE_VC)
        {
            float v[8];
            unpack_kv8(vb[k], v);
            uint o = FE_VO + i / FE_VC * FE_VS + (i % FE_VC) * 8;
            fe_put8_scaled(v, vScale, o, FE_VT + o);
        }
    }
    if (tid == 0)
    {
        feScales[FE_VINV] = asuint(1.0 / vScale);
    }
#else
    fe_store_k(kb, tid);
    fe_store_v(vb, tid);
#endif
}

#if FE_REG
#if FE_DS > 1 && !FE_KVSHARE
groupshared float feX[(FE_T / 32) * (FE_BC / 16) * 8 * 32];   // partial scores of each subgroup (FE_DS = 2)
#define FE_XPUT(i, x) feX[i] = (x)
#define FE_XGET(i) feX[i]
#elif FE_DS > 1
// FE_KVSHARE: the exchange in feBuf, once every subgroup has read the K tile.
// Component stores of shared uint4 from different threads (here and in the layout check of fe): never in MSL (docs/notes/metal.md
// "Threadgroup vectors", #2182). FE_REG needs the MMA fragment layout (RegisterSoftmax), which Metal does not have.
#define FE_XPUT(i, x) feBuf[(i) / 4][(i) % 4] = asuint(x)
#define FE_XGET(i) asfloat(feBuf[(i) / 4][(i) % 4])
#endif
// One key tile of FE_REG (see above): scores S = Q·Kᵀ of the subgroup's 16 rows against the staged FE_BC keys, the online
// softmax on the accumulators (element e of a fragment: row g + 8 (e >> 2), key column 2c + (e & 1) + 8 ((e >> 1) & 1)), and
// o = o · corr + P·V with P converted element by element into A operands of the same layout. `part`: the subgroup's share of the
// head dimensions (FE_DS); every subgroup of the workgroup calls it once per tile (FE_DS = 2 synchronizes the workgroup).
// fe_reg_softmax: the scores and the online softmax (P as A operands, the row factors in corr); fe_reg_pv: o = o · corr + P·V.
void fe_reg_softmax(FeA qa[FE_NDW], out FeA pa[FE_BC / 16], out float2 corr, inout float2 m2, inout float2 l2, uint j0, uint jStop, uint sg, uint part, uint lane
#if FE_CAUSAL
    , uint nPast
#endif
#if FE_CAUSAL && LOOKAHEAD
    , uint4 ahead   // look[] (x, y) and look_back (z, w) of the lane's rows tq0 and tq0 + 8
#endif
#if HAS_MASK
    , float* maskRow0, float* maskRow1
#endif
#if SPANS
    , uint4 rowSpan   // key rows [x, y) of the lane's row tq0, [z, w) of tq0 + 8
#endif
#if DIS_BIAS
    , float* dreb, int* disi, uint h
#endif
    , uint tq0, uint qT)
{
    uint c2 = 2 * (lane % 4);
    FeC sc[FE_BC / 16];
    [ForceUnroll]
    for (uint kh = 0; kh < FE_BC / 16; kh++)
    {
        sc[kh] = FeC(0.0);
        [ForceUnroll]
        for (uint k = 0; k < FE_NDW; k++)
        {
            FeB b = FeB.Load<CoopMatMatrixLayout.ColumnMajor>(feBuf, (kh * 16 * FE_KS + (part * FE_NDW + k) * 16) / 8, FE_KS / 8);
            sc[kh] = coopMatMulAdd<float, false>(qa[k], b, sc[kh]);
        }
    }
#if FE_DS > 1
    // The partner's partial scores added (mine + its in part 0, its + mine in part 1: the same sum in both subgroups).
#if FE_KVSHARE
    GroupMemoryBarrierWithGroupSync();   // every subgroup has read the K tile
#endif
    [ForceUnroll]
    for (uint kh = 0; kh < FE_BC / 16; kh++)
    {
        [ForceUnroll] for (uint e = 0; e < 8; e++) FE_XPUT(((sg * (FE_BC / 16) + kh) * 8 + e) * 32 + lane, sc[kh][e]);
    }
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (uint kh = 0; kh < FE_BC / 16; kh++)
    {
        [ForceUnroll]
        for (uint e = 0; e < 8; e++)
        {
            float x = FE_XGET((((sg ^ 1) * (FE_BC / 16) + kh) * 8 + e) * 32 + lane);
            sc[kh][e] = part == 0 ? sc[kh][e] + x : x + sc[kh][e];
        }
    }
    GroupMemoryBarrierWithGroupSync();
#endif
    float sv[FE_BC / 16][8];
    float2 mx = float2(-1e30, -1e30);
    [ForceUnroll]
    for (uint kh = 0; kh < FE_BC / 16; kh++)
    {
        [ForceUnroll]
        for (uint e = 0; e < 8; e++)
        {
            uint hr = e >> 2, tq = tq0 + 8 * hr, j = j0 + kh * 16 + c2 + (e & 1) + 8 * ((e >> 1) & 1);
            float v = sc[kh][e] * SCALE;
#if FE_CAUSAL && LOOKAHEAD
            bool visible = tq < qT && j <= nPast + tq + (hr == 0 ? ahead.x : ahead.y)
                && (WINDOW == 0 || j + WINDOW > nPast + tq || j + (hr == 0 ? ahead.z : ahead.w) >= nPast + tq);
#elif FE_CAUSAL
            bool visible = tq < qT && j <= nPast + tq && (WINDOW == 0 || j + WINDOW > nPast + tq);
#elif SPANS
            bool visible = tq < qT && j < jStop && j >= (hr == 0 ? rowSpan.x : rowSpan.z) && j < (hr == 0 ? rowSpan.y : rowSpan.w);
#else
            bool visible = tq < qT && j < jStop;
#endif
#if DIS_BIAS
            if (visible) v += dis_bias(dreb, disi, h, tq, j);
#endif
#if HAS_MASK
            if (visible) v += (hr == 0 ? maskRow0 : maskRow1)[j];
#endif
            sv[kh][e] = visible ? v : -1e30;
            if (hr == 0) mx.x = max(mx.x, sv[kh][e]); else mx.y = max(mx.y, sv[kh][e]);
        }
    }
    mx = max(mx, float2(WaveReadLaneAt(mx.x, lane ^ 1), WaveReadLaneAt(mx.y, lane ^ 1)));
    mx = max(mx, float2(WaveReadLaneAt(mx.x, lane ^ 2), WaveReadLaneAt(mx.y, lane ^ 2)));
    float2 mNew = max(m2, mx);
    corr = float2(exp(m2.x - mNew.x), exp(m2.y - mNew.y));
    m2 = mNew;
    float2 ps = float2(0, 0);
    [ForceUnroll]
    for (uint kh = 0; kh < FE_BC / 16; kh++)
    {
        [ForceUnroll]
        for (uint e = 0; e < 8; e++)
        {
            float mr = e < 4 ? m2.x : m2.y;
            float pe = sv[kh][e] > -1e29 ? exp(sv[kh][e] - mr) : 0.0;
            if (e < 4) ps.x += pe; else ps.y += pe;
            pa[kh][e] = half(pe * FE_P_SCALE);
        }
    }
    ps += float2(WaveReadLaneAt(ps.x, lane ^ 1), WaveReadLaneAt(ps.y, lane ^ 1));
    ps += float2(WaveReadLaneAt(ps.x, lane ^ 2), WaveReadLaneAt(ps.y, lane ^ 2));
    l2 = l2 * corr + ps;
}

void fe_reg_pv(FeA pa[FE_BC / 16], float2 corr, inout FeC o[FE_NOW], uint part)
{
    // The tile's P·V products accumulate from zero on the tensor cores and are added to the rescaled f32 output with an IEEE
    // add, so the tensor cores' truncating accumulation only rounds sums over one key tile.
    [ForceUnroll]
    for (uint i = 0; i < FE_NOW; i++)
    {
        FeC t = FeC(0.0);
        [ForceUnroll]
        for (uint kh = 0; kh < FE_BC / 16; kh++)
        {
            FeB v = FeB.Load<CoopMatMatrixLayout.RowMajor>(feBuf, (FE_VO + kh * 16 * FE_VS + (part * FE_NOW + i) * 16) / 8, FE_VS / 8);
            t = coopMatMulAdd<float, false>(pa[kh], v, t);
        }
        [ForceUnroll] for (uint e = 0; e < 8; e++) o[i][e] = o[i][e] * (e < 4 ? corr.x : corr.y) + t[e];
    }
}
#endif

[shader("compute")]
[numthreads(FE_T, 1, 1)]
void fe(uint3 grid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
#if SEQ_ROWS && !FE_CAUSAL
    uint3 gid = SEQ_UNFOLD(grid, FE_BR);
    if (gid.z >= SEQ_UNITS(p)) return;
#else
    uint3 gid = grid;
#endif
    KV_PT_BIND(p)
    uint h = gid.x, t0 = gid.y * FE_BR;
    uint tid = ltid.x, sg = tid / 32, lane = tid % 32;
    uint rg = sg / FE_DS, part = sg % FE_DS;   // the subgroup's 16 rows and its share of the head dimensions
    uint hk = h / (HQ / HKV);
#if FE_CAUSAL && MULTI_SEQ
    // Runs of a multi-sequence step: workgroup (h, blk, u · FA_KSPLIT + range) handles query tile blk of run u (grid z = runs ·
    // FA_KSPLIT); tiles past a run's end exit. A run's tiles and key ranges are those of the single-sequence form, so its rows' sums
    // are the same.
#if PAGED
    g_pages = p.pages;
#endif
    uint ru = gid.z / FA_KSPLIT;
    int4 run = int4(p.runs[ru * 4], p.runs[ru * 4 + 1], p.runs[ru * 4 + 2], p.runs[ru * 4 + 3]);
    if (gid.y * FE_BR >= uint(run.z)) return;
#if MIX_RUN > 0
    if (uint(run.z) < MIX_RUN) return;
#endif
    uint nPast = uint(run.w);
    uint qT = uint(run.z), qRow0 = uint(run.y), keyBase = 0, L = nPast + min(qT, t0 + FE_BR);
    uint64_t kvRow = kv_base(uint(run.x));
#elif FE_CAUSAL
    uint nPast = p.rt[RT_N_PAST];
    t0 = ((p.T + FE_BR - 1) / FE_BR - 1 - gid.y) * FE_BR;   // the longest blocks first
    uint qT = p.T, qRow0 = 0, keyBase = 0, L = nPast + min(qT, t0 + FE_BR);
#elif SEQ_ROWS
    uint seq = gid.z / FA_KSPLIT;
    uint qT = SEQ_ROWS, qRow0 = seq * SEQ_ROWS, keyBase = seq * SEQ_KEYS, L = SEQ_KEYS;
#elif CROSS_ATTN
    uint qT = p.T, qRow0 = 0, keyBase = 0, L = p.S;
#else
    uint qT = p.T, qRow0 = 0, keyBase = 0, L = p.T;
#endif
#if !(FE_CAUSAL && MULTI_SEQ)
    uint64_t kvRow = uint64_t(keyBase) * HKV;
#endif
#if DIS_BIAS
    // The sequence's bias rows (batched form: qRow0 = keyBase, SEQ_ROWS = SEQ_KEYS), so the block-relative rows tq and keys j index them.
    float* feDreb = p.dreb + uint64_t(keyBase) * HQ * (2 * DIS_BIAS);
#endif
#if FE_CAUSAL && LOOKAHEAD
    L += uint(p.look[qRow0 + min(qT, t0 + FE_BR) - 1]);   // the block's last row has the largest limit (see LOOKAHEAD)
#endif
    uint ksplit = gid.z % FA_KSPLIT;
#if FE_KCHUNK
    // Adaptive key ranges (see FE_KCHUNK): the block's L keys in ceil(L / FE_KCHUNK) ranges, at most FA_KSPLIT; workgroups past
    // them exit, and a block of one range writes its output directly.
    uint ranges = min(uint(FA_KSPLIT), (L + FE_KCHUNK - 1) / FE_KCHUNK);
    if (ksplit >= ranges) return;
    bool toPart = ranges > 1;
    uint kPer = ((L + ranges - 1) / ranges + FE_BC - 1) / FE_BC * FE_BC;
#else
    const bool toPart = FA_KSPLIT > 1;
    uint kPer = ((L + FA_KSPLIT - 1) / FA_KSPLIT + FE_BC - 1) / FE_BC * FE_BC;
#endif
    uint jStart = min(L, ksplit * kPer), jStop = min(L, jStart + kPer);
#if FE_CAUSAL && WINDOW
    // Sliding window: the block's keys start at its first query's window (whole tiles, so the tiles match the unwindowed form's).
    uint windowStart = nPast + t0 + 1 > WINDOW ? (nPast + t0 + 1 - WINDOW) / FE_BC * FE_BC : 0;
#if LOOKAHEAD && LOOK_BLOCK
    // The first query's block stays visible beyond the window (block starts never decrease, see LOOKAHEAD).
    windowStart = min(windowStart, (nPast + t0 - look_back(p.look, qRow0 + t0)) / FE_BC * FE_BC);
#endif
    jStart = max(jStart, windowStart);
#endif
#if SPANS
    // Packed sequences: the block's key range is the union of its rows' spans (empty spans aside), from a whole tile; each row
    // masks to its own span (as fa).
    {
        uint b = 0xFFFFFFFFu, e = 0;
        if (tid < FE_BR && t0 + tid < qT)
        {
            uint sb = uint(p.spans[(qRow0 + t0 + tid) * 2]), se = sb + uint(p.spans[(qRow0 + t0 + tid) * 2 + 1]);
            if (se > sb) { b = sb; e = se; }
        }
        b = WaveActiveMin(b);
        e = WaveActiveMax(e);
        if (lane == 0) { feSpan[2 * sg] = b; feSpan[2 * sg + 1] = e; }
        GroupMemoryBarrierWithGroupSync();
        uint jMin = 0xFFFFFFFFu, jMax = 0;
        [ForceUnroll] for (uint i = 0; i < FE_T / 32; i++) { jMin = min(jMin, feSpan[2 * i]); jMax = max(jMax, feSpan[2 * i + 1]); }
        if (jMin >= jMax) { jMin = 0; jMax = 0; }
        jStart = jMin / FE_BC * FE_BC;
        jStop = jMax;
    }
#endif

#if FE_REG
    // The fragment layout FE_REG relies on, verified once (as in matmul_skinny's sk_direct_layout): a wrong detection gives NaN
    // outputs instead of silently wrong ones.
    bool layoutOk;
    {
        for (uint i = tid; i < 128; i += FE_T)
        {
            feBuf[i / 4][i % 4] = f32tof16(float(2 * i)) | (f32tof16(float(2 * i + 1)) << 16);
        }
        GroupMemoryBarrierWithGroupSync();
        FeA probe = FeA.Load<CoopMatMatrixLayout.RowMajor>(feBuf, 0, 2);
        uint g = lane / 4, c = lane % 4;
        layoutOk = true;
        [ForceUnroll]
        for (uint e = 0; e < 8; e++)
        {
            layoutOk = layoutOk && uint(float(probe[e])) == (g + 8 * (e >> 2)) * 16 + 2 * c + (e & 1) + 8 * ((e >> 1) & 1);
        }
        layoutOk = WaveActiveAllTrue(layoutOk);
        GroupMemoryBarrierWithGroupSync();
    }
#endif
#if FA_SPLIT
    // Query row scales (and cleared tile maxima for the first fe_store).
    for (uint r = tid; r < FE_BR; r += FE_T)
    {
        uint t = t0 + r;
        uint64_t qi = uint64_t(qRow0 + min(t, qT - 1)) * QS0 + uint64_t(h) * QS1;
        float a = 0;
        for (uint d = 0; d < D; d++) a = max(a, t < qT ? abs(p.q[qi + d]) : 0.0);
        feScales[FE_QSCALE + r] = asuint(split_scale_outside(a));
    }
    for (uint i = tid; i < FE_BC; i += FE_T) feScales[FE_KMAX + i] = 0;
    if (tid == 0) feScales[FE_VMAX] = 0;
    GroupMemoryBarrierWithGroupSync();
#endif
    // Q (unscaled; FA_SPLIT: times the row scale) through shared memory into register fragments, FE_QR rows per pass.
    Kv8 kb[FE_KPT];
    Kv8 vb[FE_VPT];
    FeA qa[FE_NDW];
#if FA_SPLIT
    FeA qal[FE_ND];
#endif
    for (uint pass = 0; pass < FE_QPASS; pass++)
    {
        if (pass > 0)
        {
            GroupMemoryBarrierWithGroupSync();   // the previous pass's rows are read
        }

        for (uint i = tid; i < FE_QR * FE_KC; i += FE_T)
        {
            uint r = i / FE_KC, d0 = (i % FE_KC) * 8, t = t0 + pass * FE_QR + r;
            uint64_t qi = uint64_t(qRow0 + min(t, qT - 1)) * QS0 + uint64_t(h) * QS1 + d0;
#if Q_F16
            feBuf[(r * FE_QS + d0) / 8] = t < qT && d0 < D ? ATT_U4((uint8_t*)(uint64_t(p.q) + qi * 2)) : uint4(0);
#else
            float x[8];
            [ForceUnroll] for (uint e = 0; e < 8; e++) x[e] = t < qT && d0 + e < D ? p.q[qi + e] : 0.0;
#if FA_SPLIT
            fe_put8_scaled(x, asfloat(feScales[FE_QSCALE + pass * FE_QR + r]), r * FE_QS + d0, FE_QT + r * FE_QS + d0);
#else
            fe_put8(x, r * FE_QS + d0, FE_QT + r * FE_QS + d0);
#endif
#endif
        }
        if (pass == 0)
        {
#if FE_KVSHARE
            fe_fetch_k(kb, p.kc, kvRow, jStart, jStop, hk, tid);
#else
            fe_fetch(kb, vb, p.kc, p.vc, kvRow, jStart, jStop, hk, tid);
#endif
        }
        GroupMemoryBarrierWithGroupSync();
        if (rg * 16 / FE_QR == pass)
        {
            uint qr = rg * 16 - pass * FE_QR;
            [ForceUnroll]
            for (uint k = 0; k < FE_NDW; k++)
            {
                qa[k] = FeA.Load<CoopMatMatrixLayout.RowMajor>(feBuf, (qr * FE_QS + (part * FE_NDW + k) * 16) / 8, FE_QS / 8);
#if FA_SPLIT
                qal[k] = FeA.Load<CoopMatMatrixLayout.RowMajor>(feBuf, (FE_QT + sg * 16 * FE_QS + k * 16) / 8, FE_QS / 8);
#endif
            }
        }
    }
    FeC o[FE_NOW];
    [ForceUnroll] for (uint i = 0; i < FE_NOW; i++) o[i] = FeC(0.0);

#if FE_REG
    // Lane rows g and g + 8 of the subgroup's 16 (g = lane / 4): m2 / l2 hold their running maxima and sums.
    uint tq0 = t0 + rg * 16 + lane / 4;
    float2 m2 = float2(-1e30, -1e30), l2 = float2(0, 0);
#if FE_CAUSAL && LOOKAHEAD
    uint4 ahead = uint4(uint(p.look[qRow0 + min(tq0, qT - 1)]), uint(p.look[qRow0 + min(tq0 + 8, qT - 1)]), 0, 0);
#if WINDOW && LOOK_BLOCK
    ahead.zw = uint2(look_back(p.look, qRow0 + min(tq0, qT - 1)), look_back(p.look, qRow0 + min(tq0 + 8, qT - 1)));
#endif
#endif
#if HAS_MASK
#if CROSS_ATTN
    float* maskRow0 = p.mask + mask_row(p.T, p.S, qRow0 + min(tq0, qT - 1), h, keyBase);
    float* maskRow1 = p.mask + mask_row(p.T, p.S, qRow0 + min(tq0 + 8, qT - 1), h, keyBase);
#else
    float* maskRow0 = p.mask + mask_row(p.T, 0, qRow0 + min(tq0, qT - 1), h, keyBase);
    float* maskRow1 = p.mask + mask_row(p.T, 0, qRow0 + min(tq0 + 8, qT - 1), h, keyBase);
#endif
#endif
#if SPANS
    uint4 rowSpan = uint4(0, 0, 0, 0);
    if (tq0 < qT) { rowSpan.x = uint(p.spans[(qRow0 + tq0) * 2]); rowSpan.y = rowSpan.x + uint(p.spans[(qRow0 + tq0) * 2 + 1]); }
    if (tq0 + 8 < qT) { rowSpan.z = uint(p.spans[(qRow0 + tq0 + 8) * 2]); rowSpan.w = rowSpan.z + uint(p.spans[(qRow0 + tq0 + 8) * 2 + 1]); }
#endif
#else
    // Softmax: two adjacent lanes per row, 16 key columns each.
    uint row = lane / 2, col0 = (lane % 2) * 16;
    uint tq = t0 + sg * 16 + row;
    bool rowValid = tq < qT;
#if FE_CAUSAL && LOOKAHEAD
    uint ahead = uint(p.look[qRow0 + min(tq, qT - 1)]);
#if WINDOW && LOOK_BLOCK
    uint back = look_back(p.look, qRow0 + min(tq, qT - 1));   // the earlier rows of its block stay visible beyond the window
#else
    uint back = 0;
#endif
#endif
#if HAS_MASK
#if CROSS_ATTN
    float* maskRow = p.mask + mask_row(p.T, p.S, qRow0 + min(tq, qT - 1), h, keyBase);
#else
    float* maskRow = p.mask + mask_row(p.T, 0, qRow0 + min(tq, qT - 1), h, keyBase);
#endif
#endif
#if SPANS
    uint rowBeg = rowValid ? uint(p.spans[(qRow0 + tq) * 2]) : 0;
    uint rowEnd = rowValid ? rowBeg + uint(p.spans[(qRow0 + tq) * 2 + 1]) : 0;
#endif
    float m = -1e30, l = 0;
    uint sBase = sg * 16 * FE_SS, pBase = sg * 16 * FE_PS, cBase = sg * 256;
#if FA_SPLIT
    float qInv = 1.0 / asfloat(feScales[FE_QSCALE + sg * 16 + row]);
#endif
#endif

    for (uint j0 = jStart; j0 < jStop; j0 += FE_BC)
    {
#ifndef FE_EXP
#define FE_EXP 0
#endif
#if FE_KVSHARE
        GroupMemoryBarrierWithGroupSync();   // the previous V tile (or the staged Q) is no longer read
        fe_store_k(kb, tid);
        GroupMemoryBarrierWithGroupSync();
        fe_fetch_v(vb, p.vc, kvRow, j0, jStop, hk, tid);   // in flight during Q·Kᵀ
#elif FE_EXP != 1
        GroupMemoryBarrierWithGroupSync();   // the previous tile (or the staged Q) is no longer read
        fe_store(kb, vb, tid);
        GroupMemoryBarrierWithGroupSync();
#if FA_SPLIT
        // The maxima were read by fe_store before this barrier; the next tile's are gathered after the next one.
        for (uint i = tid; i < FE_BC; i += FE_T) feScales[FE_KMAX + i] = 0;
        if (tid == 0) feScales[FE_VMAX] = 0;
#endif
        if (j0 + FE_BC < jStop)
        {
            fe_fetch(kb, vb, p.kc, p.vc, kvRow, j0 + FE_BC, jStop, hk, tid);   // in flight during this tile
        }
#endif

#if FE_REG
        FeA pa[FE_BC / 16];
        float2 corr;
        fe_reg_softmax(qa, pa, corr, m2, l2, j0, jStop, sg, part, lane
#if FE_CAUSAL
            , nPast
#endif
#if FE_CAUSAL && LOOKAHEAD
            , ahead
#endif
#if HAS_MASK
            , maskRow0, maskRow1
#endif
#if SPANS
            , rowSpan
#endif
#if DIS_BIAS
            , feDreb, p.disi, h
#endif
            , tq0, qT);
#if FE_KVSHARE
        GroupMemoryBarrierWithGroupSync();   // the exchange is read
        fe_store_v(vb, tid);
        GroupMemoryBarrierWithGroupSync();
        if (j0 + FE_BC < jStop)
        {
            fe_fetch_k(kb, p.kc, kvRow, j0 + FE_BC, jStop, hk, tid);   // in flight during P·V
        }
#endif
        fe_reg_pv(pa, corr, o, part);
    }
#else
        // S (16 rows x FE_BC keys) of this subgroup.
        [ForceUnroll]
        for (uint kh = 0; kh < FE_BC / 16; kh++)
        {
            FeC s = FeC(0.0);
            [ForceUnroll]
            for (uint k = 0; k < FE_ND; k++)
            {
                FeB b = FeB.Load<CoopMatMatrixLayout.ColumnMajor>(feBuf, (kh * 16 * FE_KS + k * 16) / 8, FE_KS / 8);
#if FA_SPLIT
                FeB bl = FeB.Load<CoopMatMatrixLayout.ColumnMajor>(feBuf, (FE_KT + kh * 16 * FE_KS + k * 16) / 8, FE_KS / 8);
                s = coopMatMulAdd<float, false>(qal[k], b, s);
                s = coopMatMulAdd<float, false>(qa[k], bl, s);
#endif
                s = coopMatMulAdd<float, false>(qa[k], b, s);
            }
            s.Store<CoopMatMatrixLayout.RowMajor>(feS, sBase + kh * 16, FE_SS);
        }
        GroupMemoryBarrierWithWaveSync();

        // Element e of a lane is key column col0 + ((e + row) & 15): the rotation spreads the 32 lanes' reads and writes over
        // distinct banks.
        float sv[16];
        float mx = -1e30;
        [ForceUnroll]
        for (uint e = 0; e < 16; e++)
        {
            uint c = col0 + ((e + row) & 15), j = j0 + c;
#if FA_SPLIT
            float sc = feS[sBase + row * FE_SS + c] * (qInv * asfloat(feScales[FE_KINV + c])) * SCALE;
#else
            float sc = feS[sBase + row * FE_SS + c] * SCALE;
#endif
#if FE_CAUSAL && LOOKAHEAD
            bool visible = rowValid && j <= nPast + tq + ahead && (WINDOW == 0 || j + WINDOW > nPast + tq || j + back >= nPast + tq);
#elif FE_CAUSAL
            bool visible = rowValid && j <= nPast + tq && (WINDOW == 0 || j + WINDOW > nPast + tq);
#elif SPANS
            bool visible = rowValid && j < jStop && j >= rowBeg && j < rowEnd;
#else
            bool visible = rowValid && j < jStop;
#endif
#if DIS_BIAS
            if (visible) sc += dis_bias(feDreb, p.disi, h, tq, j);
#endif
#if HAS_MASK
            if (visible) sc += maskRow[j];
#endif
            sv[e] = visible ? sc : -1e30;
            mx = max(mx, sv[e]);
        }
        mx = max(mx, WaveReadLaneAt(mx, lane ^ 1));
        float mNew = max(m, mx);
        float corr = exp(m - mNew);
        m = mNew;
        float ps = 0;
        [ForceUnroll]
        for (uint e = 0; e < 16; e++)
        {
            uint c = col0 + ((e + row) & 15);
            float pe = sv[e] > -1e29 ? exp(sv[e] - m) : 0.0;
            ps += pe;
#if FA_SPLIT
            half hi, lo;
            fa_split(pe * FE_P_SCALE, hi, lo);
            feP[pBase + row * FE_PS + c] = hi;
            fePl[pBase + row * FE_PS + c] = lo;
#else
            feP[pBase + row * FE_PS + c] = half(pe * FE_P_SCALE);
#endif
        }
        ps += WaveReadLaneAt(ps, lane ^ 1);
        l = l * corr + ps;
        [ForceUnroll] for (uint e = 0; e < 8; e++) feC[cBase + row * 16 + (lane % 2) * 8 + ((e + row / 2) & 7)] = corr;
        GroupMemoryBarrierWithWaveSync();

        // The tile's P·V products accumulate from zero on the tensor cores and are added to the rescaled f32 output with
        // an IEEE add, so the tensor cores' truncating accumulation only rounds sums over one key tile.
        FeC cm = FeC.Load<CoopMatMatrixLayout.RowMajor>(feC, cBase, 16);
        FeA pa[FE_BC / 16];
#if FA_SPLIT
        FeA pal[FE_BC / 16];
#endif
        [ForceUnroll]
        for (uint kh = 0; kh < FE_BC / 16; kh++)
        {
            pa[kh] = FeA.Load<CoopMatMatrixLayout.RowMajor>(feP, pBase + kh * 16, FE_PS);
#if FA_SPLIT
            pal[kh] = FeA.Load<CoopMatMatrixLayout.RowMajor>(fePl, pBase + kh * 16, FE_PS);
#endif
        }
        [ForceUnroll]
        for (uint i = 0; i < FE_NO; i++)
        {
            FeC t = FeC(0.0);
            [ForceUnroll]
            for (uint kh = 0; kh < FE_BC / 16; kh++)
            {
                FeB v = FeB.Load<CoopMatMatrixLayout.RowMajor>(feBuf, (FE_VO + kh * 16 * FE_VS + i * 16) / 8, FE_VS / 8);
#if FA_SPLIT
                FeB vl = FeB.Load<CoopMatMatrixLayout.RowMajor>(feBuf, (FE_VO + FE_VT + kh * 16 * FE_VS + i * 16) / 8, FE_VS / 8);
                t = coopMatMulAdd<float, false>(pal[kh], v, t);
                t = coopMatMulAdd<float, false>(pa[kh], vl, t);
#endif
                t = coopMatMulAdd<float, false>(pa[kh], v, t);
            }
#if FA_SPLIT
            o[i] = o[i] * cm + t * FeC(asfloat(feScales[FE_VINV]));
#else
            o[i] = o[i] * cm + t;
#endif
        }
        GroupMemoryBarrierWithWaveSync();   // corr and P read before the next tile rewrites them
    }
#endif

#if FE_REG
    // Row factors as below; each lane stores its own elements (rows g, g + 8; columns 2c + {0, 1, 8, 9} of each fragment).
    {
        // Sinks (HAS_SINKS, direct output only; split partials leave them to the combine): the head's logit joins the denominator,
        // l = l · e^(m - m') + e^(sink - m') with m' = max(m, sink), and the output is rescaled by e^(m - m') (as in fa).
        float2 cs = float2(1.0, 1.0);
#if HAS_SINKS && FA_KSPLIT == 1
        {
            float sk = p.sinks[h];
            float2 mf = max(m2, float2(sk, sk));
            cs = float2(exp(m2.x - mf.x), exp(m2.y - mf.y));
            l2 = l2 * cs + float2(exp(sk - mf.x), exp(sk - mf.y));
        }
#endif
        float2 f2 = float2(toPart ? 1.0 : (l2.x > 0 ? cs.x / l2.x : 0.0), toPart ? 1.0 : (l2.y > 0 ? cs.y / l2.y : 0.0)) * (1.0 / FE_P_SCALE);
        if (!layoutOk)
        {
            f2 = float2(SL_NAN);
        }
        uint c2 = 2 * (lane % 4);
#if FA_KSPLIT > 1
        if (toPart && lane % 4 == 0)
        {
            [ForceUnroll]
            for (uint hr = 0; hr < 2; hr++)
            {
                uint t = tq0 + 8 * hr;
                if (t < qT)
                {
                    float* pr = p.part + ((uint64_t(ksplit) * p.T + qRow0 + t) * HQ + h) * (DV + 2);
                    pr[DV] = hr == 0 ? m2.x : m2.y;
                    pr[DV + 1] = hr == 0 ? l2.x : l2.y;
                }
            }
        }
#endif
#if O_SPLIT
        // The o projection's rows (see O_SPLIT): fragments i, i + 1 are one 32-value block of the head's output row.
        [ForceUnroll]
        for (uint i = 0; i < FE_NOW; i += 2)
        {
            [ForceUnroll]
            for (uint hr = 0; hr < 2; hr++)
            {
                uint t = tq0 + 8 * hr;
                float fr = hr == 0 ? f2.x : f2.y;
                float v[8];
                [ForceUnroll] for (uint q = 0; q < 8; q++) v[q] = o[i + (q >> 2)][4 * hr + (q & 3)] * fr;
                float m = 0;
                [ForceUnroll] for (uint q = 0; q < 8; q++) m = max(m, abs(v[q]));
                m = max(m, WaveReadLaneAt(m, lane ^ 1));
                m = max(m, WaveReadLaneAt(m, lane ^ 2));
                float sc = split_scale(m);
                uint hw[4], lw[4];
                [ForceUnroll] for (uint q = 0; q < 8; q += 2) hw[q / 2] = split_h2(v[q] * sc, v[q + 1] * sc, lw[q / 2]);
                // Lane pairs swap words so that each lane stores 4 adjacent columns as 8 bytes (as gemm_cm2's Y_SPLIT store).
                bool odd = (lane & 1) != 0;
                uint gh[2], gl[2];
                [ForceUnroll]
                for (uint f = 0; f < 2; f++)
                {
                    gh[f] = WaveReadLaneAt(odd ? hw[2 * f] : hw[2 * f + 1], lane ^ 1);
                    gl[f] = WaveReadLaneAt(odd ? lw[2 * f] : lw[2 * f + 1], lane ^ 1);
                }
                if (t >= qT) continue;
                addr_t row = uint64_t(p.ys) + uint64_t(qRow0 + t) * FE_YS_ROW_BYTES;
                uint nb = h * DV + i * 16;
                [ForceUnroll]
                for (uint f = 0; f < 2; f++)
                {
                    uint n = nb + 16 * f + c2 + (odd ? 6 : 0);
                    *(uint2*)(row + uint64_t(n) * 2) = odd ? uint2(gh[f], hw[2 * f + 1]) : uint2(hw[2 * f], gh[f]);
#if O_SPLIT_HALVES == 2
                    *(uint2*)(row + (FE_YS_K + n) * 2) = odd ? uint2(gl[f], lw[2 * f + 1]) : uint2(lw[2 * f], gl[f]);
#endif
                }
                if (lane % 4 == 0) *(float*)(row + 2 * O_SPLIT_HALVES * FE_YS_K + (nb / 32) * 4) = 1.0 / sc;
            }
        }
#endif
#if O_Q8
        // The o projection's integer q8_1 rows (see O_Q8): fragments i, i + 1 are one 32-value block of the head's output row; each
        // lane holds columns c2, c2 + 1, c2 + 8, c2 + 9 of both, the 4 lanes of a quad the whole block row.
        float qr = 1.0 / p.qs;
        [ForceUnroll]
        for (uint i = 0; i < FE_NOW; i += 2)
        {
            [ForceUnroll]
            for (uint hr = 0; hr < 2; hr++)
            {
                uint t = tq0 + 8 * hr;
                float fr = hr == 0 ? f2.x : f2.y;
                uint w[4];   // 16-bit pairs: fragment f's columns (c2, c2 + 1) in w[2f], (c2 + 8, c2 + 9) in w[2f + 1]
                int s = 0;
                [ForceUnroll]
                for (uint q = 0; q < 8; q += 2)
                {
                    int c0 = int(fe_q8_code(o[i + (q >> 2)][4 * hr + (q & 3)] * fr, p.qs, qr));
                    int c1 = int(fe_q8_code(o[i + (q >> 2)][4 * hr + (q & 3) + 1] * fr, p.qs, qr));
                    s += c0 + c1;
                    w[q / 2] = (uint(c0) & 0xFF) | ((uint(c1) & 0xFF) << 8);
                }
                s += WaveReadLaneAt(s, lane ^ 1);
                s += WaveReadLaneAt(s, lane ^ 2);
                // Lane pairs swap halves: the even lane stores columns c2 .. c2 + 3, the odd one c2 + 6 .. c2 + 9 (4 bytes each).
                bool odd = (lane & 1) != 0;
                uint g[2];
                [ForceUnroll]
                for (uint f = 0; f < 2; f++)
                {
                    g[f] = WaveReadLaneAt(odd ? w[2 * f] : w[2 * f + 1], lane ^ 1);
                }
                if (t >= qT) continue;
                uint8_t* row = p.yq + uint64_t(qRow0 + t) * (FE_YS_K + FE_YS_K / 4);
                uint nb = h * DV + i * 16;
                [ForceUnroll]
                for (uint f = 0; f < 2; f++)
                {
                    uint n = nb + 16 * f + c2 + (odd ? 6 : 0);
                    *(uint*)(row + n) = odd ? g[f] | (w[2 * f + 1] << 16) : w[2 * f] | (g[f] << 16);
                }
                if (lane % 4 == 0) *(float2*)(row + FE_YS_K + (nb / 32) * 8) = float2(1.0, float(s));
            }
        }
#endif
#if O_H16
        // The o projection's f16 rows (see O_H16): each lane's column pairs (c2, c2 + 1) and (c2 + 8, c2 + 9) of both its rows, one
        // 4-byte store each.
        [ForceUnroll]
        for (uint i = 0; i < FE_NOW; i++)
        {
            [ForceUnroll]
            for (uint e = 0; e < 8; e += 2)
            {
                uint t = tq0 + 8 * (e >> 2), d = (part * FE_NOW + i) * 16 + c2 + 8 * ((e >> 1) & 1);
                if (t < qT && d < DV)
                {
                    float fr = e < 4 ? f2.x : f2.y;
                    uint w = f32tof16(o[i][e] * fr) | (f32tof16(o[i][e + 1] * fr) << 16);
                    *(uint*)(p.ys + ((uint64_t(qRow0 + t) * HQ + h) * DV + d) * 2) = w;
                }
            }
        }
#endif
#if O_SPLIT != 2 && O_Q8 != 2 && O_H16 != 2
        [ForceUnroll]
        for (uint i = 0; i < FE_NOW; i++)
        {
            [ForceUnroll]
            for (uint e = 0; e < 8; e++)
            {
                uint t = tq0 + 8 * (e >> 2), d = (part * FE_NOW + i) * 16 + c2 + (e & 1) + 8 * ((e >> 1) & 1);
                if (t < qT && d < DV)
                {
                    float v = o[i][e] * (e < 4 ? f2.x : f2.y);
#if FA_KSPLIT > 1
                    if (toPart)
                    {
                        p.part[((uint64_t(ksplit) * p.T + qRow0 + t) * HQ + h) * (DV + 2) + d] = v;
                    }
                    else
#endif
                    {
                        p.o[(uint64_t(qRow0 + t) * HQ + h) * DV + d] = v;
                    }
                }
            }
        }
#endif
    }
#else
    // Row factors: 1 / (2^12 · l) for the output; 1 / 2^12 for unnormalized partials (part[range][row][h] = (o[DV], m, l)).
    float cs = 1.0;
#if HAS_SINKS && FA_KSPLIT == 1
    {
        // Sinks: as in the FE_REG form above.
        float sk = p.sinks[h], mf = max(m, sk);
        cs = exp(m - mf);
        l = l * cs + exp(sk - mf);
    }
#endif
    float f = (toPart ? 1.0 : (l > 0 ? cs / l : 0.0)) * (1.0 / FE_P_SCALE);
    [ForceUnroll] for (uint e = 0; e < 8; e++) feC[cBase + row * 16 + (lane % 2) * 8 + ((e + row / 2) & 7)] = f;
#if FA_KSPLIT > 1
    if (toPart && rowValid && lane % 2 == 0)
    {
        float* pr = p.part + ((uint64_t(ksplit) * p.T + qRow0 + tq) * HQ + h) * (DV + 2);
        pr[DV] = m;
        pr[DV + 1] = l;
    }
#endif
    GroupMemoryBarrierWithWaveSync();
    FeC fm = FeC.Load<CoopMatMatrixLayout.RowMajor>(feC, cBase, 16);
    [ForceUnroll]
    for (uint i = 0; i < FE_NO; i++)
    {
        (o[i] * fm).Store<CoopMatMatrixLayout.RowMajor>(feS, sBase, 16);
        GroupMemoryBarrierWithWaveSync();
        [ForceUnroll]
        for (uint e = 0; e < 8; e++)
        {
            // Two rows of 16 consecutive values per store (coalesced).
            uint idx = e * 32 + lane, r = idx / 16, d = i * 16 + idx % 16, t = t0 + sg * 16 + r;
            if (t < qT && d < DV)
            {
#if FA_KSPLIT > 1
                if (toPart)
                {
                    p.part[((uint64_t(ksplit) * p.T + qRow0 + t) * HQ + h) * (DV + 2) + d] = feS[sBase + idx];
                }
                else
#endif
                {
                    p.o[(uint64_t(qRow0 + t) * HQ + h) * DV + d] = feS[sBase + idx];
                }
            }
        }
        GroupMemoryBarrierWithWaveSync();
    }
#endif
}
#endif

#ifdef KERNEL_FC2
// ---------------------------------------------------------------------------------------------
// Causal prefill flash attention on workgroup-scope cooperative matrices (DeviceFeatures.MatrixWorkgroup, VK_NV_cooperative_matrix2;
// in the spirit of llama.cpp's flash_attn_cm2.comp). Takes what `fe` takes with FE_CAUSAL for padded head sizes above 256 (Gemma 4's
// global layers), without LOOKAHEAD, WINDOW, HAS_MASK, sinks or key splits: f16 or q8_0 caches, one sequence, MULTI_SEQ runs or PAGED caches.
// A workgroup of 256 invocations handles FC_BR queries of one head. The driver distributes the matrices over the workgroup: Q as
// FC_NQ A operands of FC_BR x FC_DK, the output as FC_NO accumulators of FC_BR x FC_DC (f32), the scores of one tile of FC_BC keys.
// K / V tiles come straight from the cache through tensor layouts (q8_0 rows through a decode function: d · q rounded once to f16, as
// `fe`'s tile store); rows past the key count are clamped to zero. The row maxima and sums go through row reductions (results smeared
// over the row), the causal mask through a per-element function. P is scaled by 2^12 before its f16 conversion (as in `fe`), the row
// sums too, so the final division cancels it. The tile's P·V products accumulate into the rescaled output on the tensor cores.
// Opt-in (SHARPLIGHT_ATTN_CM2=1): 3.3-4x slower than `fe` on NVIDIA's driver 610.57, at 255 registers with spills; docs/benchmarks.md
// section 149.
using namespace linalg;
#ifndef FC_BR
#define FC_BR 32
#endif
#ifndef FC_BC
#define FC_BC 32
#endif
#ifndef FC_DK
#define FC_DK 64                                   // key dimensions per Q·Kᵀ operand
#endif
#ifndef FC_DC
#define FC_DC 64                                   // value dimensions per output accumulator
#endif
#if D % FC_DK != 0 || DV % FC_DC != 0
#error "fc2 takes head sizes split into whole operands"
#endif
// Paged caches: a key tile spans FC_NP pages of FC_PB rows (PAGE_BS >= FC_BC: one), each filled by its own load clipped to its keys.
#if PAGED
#if PAGE_BS % FC_BC != 0 && FC_BC % PAGE_BS != 0
#error "fc2 takes key tiles of whole pages or inside one page"
#endif
#define FC_PAGES p.pages
#if PAGE_BS >= FC_BC
#define FC_NP 1
#else
#define FC_NP (FC_BC / PAGE_BS)
#endif
#else
#define FC_PAGES ((int*)nullptr)
#define FC_NP 1
#endif
#define FC_PB (FC_BC / FC_NP)
#define FC_NQ (D / FC_DK)
#define FC_NO (DV / FC_DC)
#define FC_P_SCALE 4096.0
typealias FcQ32 = CoopMat<float, MemoryScope.Workgroup, FC_BR, FC_DK, CoopMatMatrixUse.MatrixAccumulator>;
typealias FcQ = CoopMat<half, MemoryScope.Workgroup, FC_BR, FC_DK, CoopMatMatrixUse.MatrixA>;
typealias FcK = CoopMat<half, MemoryScope.Workgroup, FC_DK, FC_BC, CoopMatMatrixUse.MatrixB>;
typealias FcS = CoopMat<float, MemoryScope.Workgroup, FC_BR, FC_BC, CoopMatMatrixUse.MatrixAccumulator>;
typealias FcP = CoopMat<half, MemoryScope.Workgroup, FC_BR, FC_BC, CoopMatMatrixUse.MatrixA>;
typealias FcV = CoopMat<half, MemoryScope.Workgroup, FC_BC, FC_DC, CoopMatMatrixUse.MatrixB>;
typealias FcO = CoopMat<float, MemoryScope.Workgroup, FC_BR, FC_DC, CoopMatMatrixUse.MatrixAccumulator>;

#if KV_FMT == FMT_Q8_0
struct FcQ8Block { uint16_t d; int8_t q[32]; };
half fc_decode_q8(FcQ8Block* b, uint32_t blockCoord[2], uint32_t c[2])
{
    return half(h2f(b.d) * float(b.q[c[1]]));
}
#elif KV_FMT != FMT_F16
#error "fc2 takes f16 or q8_0 caches"
#endif

float fc_max(float a, float b) { return max(a, b); }
float fc_add(float a, float b) { return a + b; }
float fc_first(float a, float b) { return a; }

// The scaled scores of one tile with the causal mask: key j0 + c is visible to query t0 + r when j0 + c <= nPast + t0 + r.
struct FcMask : IFunc<float, uint32_t, uint32_t, float>
{
    int lim;   // nPast + t0 - j0
    float operator()(uint32_t r, uint32_t c, float v)
    {
        return int(c) <= lim + int(r) ? v * SCALE : -1e30;
    }
};

[shader("compute")]
[numthreads(256, 1, 1)]
void fc2(uint3 gid : SV_GroupID, uniform Params p)
{
    KV_PT_BIND(p)
    uint h = gid.x, t0 = gid.y * FC_BR;
    uint hk = h / (HQ / HKV);
#if MULTI_SEQ
    int4 run = int4(p.runs[gid.z * 4], p.runs[gid.z * 4 + 1], p.runs[gid.z * 4 + 2], p.runs[gid.z * 4 + 3]);
    if (t0 >= uint(run.z)) return;
#if MIX_RUN > 0
    if (uint(run.z) < MIX_RUN) return;
#endif
    uint nPast = uint(run.w), qT = uint(run.z), qRow0 = uint(run.y), slot = uint(run.x);
#else
    uint nPast = p.rt[RT_N_PAST];
    t0 = ((p.T + FC_BR - 1) / FC_BR - 1 - gid.y) * FC_BR;   // the longest blocks first
    uint qT = p.T, qRow0 = 0, slot = 0;
#endif
    uint L = nPast + min(qT, t0 + FC_BR);   // keys the block's last query sees

    // Q rows qRow0 + t0 .. (clamped to zero past the run), columns h · QS1 + d of rows QS0 apart.
    var lq = TensorLayout<2, CoopMatClampMode.Constant>().Dimension(qRow0 + qT, QS0).Stride(QS0, 1);
    FcQ qa[FC_NQ];
    [ForceUnroll]
    for (uint k = 0; k < FC_NQ; k++)
    {
        FcQ32 q32 = FcQ32.Load(p.q, FcQ32(0.0), lq.Slice(qRow0 + t0, FC_BR, h * QS1 + k * FC_DK, FC_DK));
        qa[k] = FcQ(q32);
    }
    // K / V tiles: cache rows (key j at seq_row(slot, j)), columns hk · KV_KS1 + d of rows KV_KS0 apart (q8_0: strides in blocks). A
    // slice ends at its last visible key, so rows past it load as zeros. FC_NP > 1: every page's keys come from their own load, a slice
    // of its FC_PB rows clipped to tile keys i · FC_PB .. (the clip moves the slice's origin there; elements outside it keep the matrix's
    // values).
#if KV_FMT == FMT_F16
    half* kb = (half*)p.kc;
    half* vb = (half*)p.vc;
#define FC_LAYOUT(rEnd, S0) TensorLayout<2, CoopMatClampMode.Constant>().Dimension(rEnd, uint(S0)).Stride(uint(S0), 1)
#define FC_DECODE
#else
    FcQ8Block* kb = (FcQ8Block*)p.kc;
    FcQ8Block* vb = (FcQ8Block*)p.vc;
#define FC_LAYOUT(rEnd, S0) TensorLayout<2, CoopMatClampMode.Constant>().Dimension(rEnd, uint(S0)).Stride(uint(S0 / 32), 1).BlockSize(1, 32)
#define FC_DECODE , fc_decode_q8
#endif
    var kT = TensorView<2, false, 1, 0>();   // K rows are [keys, D]; the B operand of Q·Kᵀ is their transpose
#if FC_NP > 1
    var vI = TensorView<2, false, 0, 1>();
#endif

    FcO o[FC_NO];
    [ForceUnroll] for (uint i = 0; i < FC_NO; i++) o[i] = FcO(0.0);
    FcS m = FcS(-1e30), l = FcS(0.0);
    for (uint j0 = 0; j0 < L; j0 += FC_BC)
    {
        uint r0[FC_NP], rEnd[FC_NP];
        [ForceUnroll]
        for (uint i = 0; i < FC_NP; i++)
        {
            uint j = j0 + i * FC_PB;
            r0[i] = uint(seq_row(FC_PAGES, slot, j));
            rEnd[i] = r0[i] + (L > j ? min(uint(FC_PB), L - j) : 0);
        }
        FcS s = FcS(0.0);
        [ForceUnroll]
        for (uint k = 0; k < FC_NQ; k++)
        {
#if FC_NP > 1
            FcK kt = FcK(0.0);
            [ForceUnroll]
            for (uint i = 0; i < FC_NP; i++)
            {
                kt = FcK.Load(kb, kt, FC_LAYOUT(rEnd[i], KV_KS0).Slice(r0[i], FC_PB, hk * KV_KS1 + k * FC_DK, FC_DK),
                              kT.Clip(0, FC_DK, i * FC_PB, FC_PB) FC_DECODE);
            }
#else
            FcK kt = FcK.Load(kb, FcK(0.0), FC_LAYOUT(rEnd[0], KV_KS0).Slice(r0[0], FC_BC, hk * KV_KS1 + k * FC_DK, FC_DK), kT FC_DECODE);
#endif
            s = coopMatMulAdd<float, false>(qa[k], kt, s);
        }
        FcMask mask;
        mask.lim = int(nPast + t0) - int(j0);
        s = s.MapElement(mask);
        FcS mx = s.ReduceRow<FC_BC>(fc_max);
        FcS corr;
        for (uint e = 0; e < FcS.GetLength(); e++)
        {
            float mNew = max(m[e], mx[e]);
            corr[e] = exp(m[e] - mNew);
            m[e] = mNew;
            s[e] = s[e] > -1e29 ? exp(s[e] - mNew) * FC_P_SCALE : 0.0;
        }
        FcS ps = s.ReduceRow<FC_BC>(fc_add);
        for (uint e = 0; e < FcS.GetLength(); e++)
        {
            l[e] = l[e] * corr[e] + ps[e];
        }
        FcP pa = FcP(s);
        FcO c = corr.ReduceRow<FC_DC>(fc_first);
        [ForceUnroll]
        for (uint i = 0; i < FC_NO; i++)
        {
#if FC_NP > 1
            FcV v = FcV(0.0);
            [ForceUnroll]
            for (uint pp = 0; pp < FC_NP; pp++)
            {
                v = FcV.Load(vb, v, FC_LAYOUT(rEnd[pp], KV_VS0).Slice(r0[pp], FC_PB, hk * KV_VS1 + i * FC_DC, FC_DC),
                             vI.Clip(pp * FC_PB, FC_PB, 0, FC_DC) FC_DECODE);
            }
#else
            FcV v = FcV.Load(vb, FcV(0.0), FC_LAYOUT(rEnd[0], KV_VS0).Slice(r0[0], FC_BC, hk * KV_VS1 + i * FC_DC, FC_DC) FC_DECODE);
#endif
            o[i] = coopMatMulAdd<float, false>(pa, v, o[i] * c);
        }
    }

    // o / l into rows qRow0 + t0 .. of [T, HQ, DV] (rows past the run dropped).
    for (uint e = 0; e < FcS.GetLength(); e++)
    {
        l[e] = l[e] > 0 ? 1.0 / l[e] : 0.0;
    }
    var lo = TensorLayout<2, CoopMatClampMode.Constant>().Dimension(qRow0 + qT, HQ * DV).Stride(HQ * DV, 1);
    [ForceUnroll]
    for (uint i = 0; i < FC_NO; i++)
    {
        FcO f = l.ReduceRow<FC_DC>(fc_first);
        (o[i] * f).Store(p.o, lo.Slice(qRow0 + t0, FC_BR, h * DV + i * FC_DC, FC_DC));
    }
}
#endif

#ifdef KERNEL_FES
// ---------------------------------------------------------------------------------------------
// Flash attention for bidirectional encoders without matrix units (the f32 counterpart of `fe`, same forms: FULL_ATTN with
// optional HAS_MASK, SEQ_ROWS, CROSS_ATTN, FA_KSPLIT). A workgroup of FS_BR x FS_DS threads handles FS_BR queries of one head,
// FS_DS adjacent lanes per query, each holding D / FS_DS dimensions of the scaled query and DV / FS_DS of the output accumulators in
// registers (partial scores summed across the FS_DS lanes by xor shuffles); the K/V tiles of FS_BC keys pass through shared
// memory, where every query's lanes read the same row (broadcast). f32 throughout (strict precision). D, DV multiples of
// 4 FS_DS (FS_DS = 1 up to 64, 2 up to 128, 4 up to 256), FS_BC 16 above D + DV = 256 so the tiles keep 32 KiB.
#define FS_BR 64
#ifndef FS_DS
#define FS_DS 1
#endif
#ifndef FS_BC
#define FS_BC 32
#endif
#define FS_T (FS_BR * FS_DS)
#define FS_KC (D / 8)
#define FS_VC (DV / 8)
#define FS_DQ (D / 4 / FS_DS)                        // float4s of the query per lane
#define FS_DO (DV / 4 / FS_DS)                       // float4s of the output per lane
#if D % (4 * FS_DS) != 0 || DV % (4 * FS_DS) != 0
#error "fes: head sizes must be multiples of 4 FS_DS"
#endif
groupshared float4 fsK[FS_BC * D / 4];
groupshared float4 fsV[FS_BC * DV / 4];

[shader("compute")]
[numthreads(FS_T, 1, 1)]
void fes(uint3 grid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
#if SEQ_ROWS
    uint3 gid = SEQ_UNFOLD(grid, FS_BR);
    if (gid.z >= SEQ_UNITS(p)) return;
#else
    uint3 gid = grid;
#endif
    KV_PT_BIND(p)
    uint h = gid.x, tid = ltid.x;
    uint sub = tid % FS_DS;
#if FS_DS > 1
    uint lane = WaveGetLaneIndex();
#endif
    uint hk = h / (HQ / HKV);
#if SEQ_ROWS
    uint seq = gid.z / FA_KSPLIT;
    uint qT = SEQ_ROWS, qRow0 = seq * SEQ_ROWS, keyBase = seq * SEQ_KEYS, L = SEQ_KEYS;
#elif CROSS_ATTN
    uint qT = p.T, qRow0 = 0, keyBase = 0, L = p.S;
#else
    uint qT = p.T, qRow0 = 0, keyBase = 0, L = p.T;
#endif
#if !(FE_CAUSAL && MULTI_SEQ)
    uint64_t kvRow = uint64_t(keyBase) * HKV;
#endif
    uint ksplit = gid.z % FA_KSPLIT;
    uint kPer = ((L + FA_KSPLIT - 1) / FA_KSPLIT + FS_BC - 1) / FS_BC * FS_BC;
    uint jStart = min(L, ksplit * kPer), jStop = min(L, jStart + kPer);
    uint tq = gid.y * FS_BR + tid / FS_DS;
    bool rowValid = tq < qT;
    uint tr = qRow0 + min(tq, qT - 1);

    float4 q[FS_DQ];
    float* qr = p.q + uint64_t(tr) * QS0 + uint64_t(h) * QS1 + sub * (D / FS_DS);
    [ForceUnroll] for (uint i = 0; i < FS_DQ; i++) q[i] = float4(qr[i * 4], qr[i * 4 + 1], qr[i * 4 + 2], qr[i * 4 + 3]) * SCALE;
#if HAS_MASK
#if CROSS_ATTN
    float* maskRow = p.mask + mask_row(p.T, p.S, tr, h, keyBase);
#else
    float* maskRow = p.mask + mask_row(p.T, 0, tr, h, keyBase);
#endif
#endif
    float4 acc[FS_DO];
    [ForceUnroll] for (uint i = 0; i < FS_DO; i++) acc[i] = float4(0.0);
    float m = -1e30, l = 0;

    for (uint j0 = jStart; j0 < jStop; j0 += FS_BC)
    {
        GroupMemoryBarrierWithGroupSync();   // the previous tile is no longer read
        for (uint i = tid; i < FS_BC * FS_KC; i += FS_T)
        {
            uint r = i / FS_KC, c = (i % FS_KC) * 8;
            float v[8];
            unpack_kv8(j0 + r < jStop ? load_kv8(p.kc, K_ELEM(kv_key(kvRow, j0 + r), hk) + c, false) : zero_kv8(), v);
            fsK[(r * D + c) / 4] = float4(v[0], v[1], v[2], v[3]);
            fsK[(r * D + c) / 4 + 1] = float4(v[4], v[5], v[6], v[7]);
        }
        for (uint i = tid; i < FS_BC * FS_VC; i += FS_T)
        {
            uint r = i / FS_VC, c = (i % FS_VC) * 8;
            float v[8];
            unpack_kv8(j0 + r < jStop ? load_kv8(p.vc, V_ELEM(kv_key(kvRow, j0 + r), hk) + c, true) : zero_kv8(), v);
            fsV[(r * DV + c) / 4] = float4(v[0], v[1], v[2], v[3]);
            fsV[(r * DV + c) / 4 + 1] = float4(v[4], v[5], v[6], v[7]);
        }
        GroupMemoryBarrierWithGroupSync();

        float sc[FS_BC];
        float mx = -1e30;
        [ForceUnroll]
        for (uint c = 0; c < FS_BC; c++)
        {
            float4 d4 = float4(0.0);
            [ForceUnroll] for (uint i = 0; i < FS_DQ; i++) d4 = fma(q[i], fsK[c * (D / 4) + sub * FS_DQ + i], d4);
            float v = d4.x + d4.y + d4.z + d4.w;
#if FS_DS > 1
            // Lanes of one query are adjacent: sum their partial products (the same tree on every lane, so all hold one value).
            [ForceUnroll] for (uint s = 1; s < FS_DS; s <<= 1) v += WaveReadLaneAt(v, lane ^ s);
#endif
#if HAS_MASK
            if (j0 + c < jStop) v += maskRow[j0 + c];
#endif
            sc[c] = j0 + c < jStop ? v : -1e30;
            mx = max(mx, sc[c]);
        }
        float mNew = max(m, mx);
        float corr = exp(m - mNew);
        m = mNew;
        l *= corr;
        [ForceUnroll] for (uint i = 0; i < FS_DO; i++) acc[i] *= corr;
        [ForceUnroll]
        for (uint c = 0; c < FS_BC; c++)
        {
            float pc = sc[c] > -1e29 ? exp(sc[c] - m) : 0.0;
            l += pc;
            [ForceUnroll] for (uint i = 0; i < FS_DO; i++) acc[i] = fma(float4(pc), fsV[c * (DV / 4) + sub * FS_DO + i], acc[i]);
        }
    }

    if (!rowValid)
    {
        return;
    }
#if FA_KSPLIT > 1
    float* orow = p.part + ((uint64_t(ksplit) * p.T + qRow0 + tq) * HQ + h) * (DV + 2);
    if (sub == 0)
    {
        orow[DV] = m;
        orow[DV + 1] = l;
    }
    float f = 1.0;
#else
    float* orow = p.o + (uint64_t(qRow0 + tq) * HQ + h) * DV;
    float f = l > 0 ? 1.0 / l : 0.0;
#endif
    orow = orow + sub * (DV / FS_DS);
    [ForceUnroll]
    for (uint i = 0; i < FS_DO; i++)
    {
        float4 v = acc[i] * f;
        orow[i * 4] = v.x;
        orow[i * 4 + 1] = v.y;
        orow[i * 4 + 2] = v.z;
        orow[i * 4 + 3] = v.w;
    }
}
#endif

#ifdef KERNEL_FA_MQA
// ---------------------------------------------------------------------------------------------
// Flash attention on tensor cores for many query heads per key head whose values are the first DV entries of the key rows
// (VRS == D): the absorbed multi-head latent attention cache (D = latent + rope = 576 / 288, DV = latent = 512 / 256,
// HKV = 1). A workgroup handles FM_BR heads of one query row (a tile of its key head's group, FM_TILES tiles per group)
// and one key range, so each cache row is loaded once per tile and serves as key and value. Prefill and decode use the
// same kernel: a row's keys are split at run time like `decode` (decode_split_keys: long batches run one range per row and
// write the output directly, few rows spread their keys over up to decode_max_splits(T) workgroups and leave partials for
// `decode_combine`).
// Per FM_BC-key tile: cache rows (fetched into registers during the previous tile) into shared memory (f16), S = Q·Kᵀ split along D over the subgroups (the query fragments
// stay in registers), online softmax in scalar code, then O += P·V with the output tiles in cooperative-matrix
// accumulators, rescaled per row by an element-wise product with a matrix of the row corrections.
// FM_SEPV: separate key and value caches of one head size (D == DV, f16 / f32 / q8_0 / q4_0 caches: Gemma 4's and Qwen3.5's head sizes 256 /
// 512 on targets without the hand-written CUDA kernel): the decode rows' key and value tiles are fetched and staged side by side
// (fmV), FM_BC keys per tile (16 or 32, so both tiles fit the shared memory).
using namespace linalg;
#define FM_BR 16
#ifndef FM_BC
#define FM_BC 32
#endif
#ifndef FM_SEPV
#define FM_SEPV 0
#endif
#define FM_NH (FM_BC / 16)                          // 16-key halves of a tile
#define FM_CPL (FM_BC / 8)                          // key columns per lane in the softmax (8 lanes per row)
#if (FM_BC != 16 && FM_BC != 32) || (FM_SEPV && DV != D)
#error "fa_mqa: unsupported tile"
#endif
#define FM_T 128
#define FM_NSG (FM_T / 32)
#define FM_G (HQ / HKV)
#define FM_TILES ((FM_G + FM_BR - 1) / FM_BR)
#define FM_DP ((D + 15) / 16 * 16)
#define FM_KS (FM_DP + 8)
#define FM_KCH (FM_DP / 16)
#define FM_KPS ((FM_KCH + FM_NSG - 1) / FM_NSG)   // 16-wide D chunks of the scores per subgroup
#define FM_OT ((DV + 15) / 16)                      // 16-wide output tiles
#define FM_OPS ((FM_OT + FM_NSG - 1) / FM_NSG)      // output tiles per subgroup
#define FM_PS (FM_BC + 8)
#define FM_SS (FM_BR * FM_BC)                       // floats of one subgroup's partial scores (and staging slice)
#if SL_TARGET_CUDA
#include "cuda_mma.slang"
typealias FmA = CuA16;
typealias FmB = CuB16;
typealias FmC = CuAccF;
#else
typealias FmA = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias FmB = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias FmC = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;
#endif

groupshared uint4 fmKV[FM_BC * FM_KS / 8];   // key/value tile as packed f16 x 8; holds the query tile before the key loop
#if FM_SEPV
groupshared uint4 fmV[FM_BC * FM_KS / 8];    // value tile (FM_SEPV)
#endif
groupshared float fmS[FM_NSG * FM_SS];   // per-subgroup partial scores, then per-subgroup staging of output tiles
groupshared half fmP[FM_BR * FM_PS];
groupshared float fmCorr[FM_BR];
groupshared float fmCorrM[FM_BR * 16];   // per-tile correction factor of row r in every column of row r

#define FM_CPR (FM_DP / 8)                              // 8-value chunks per tile row
#define FM_LPT ((FM_BC * FM_CPR + FM_T - 1) / FM_T)      // chunks per thread and tile
#define FM_QPT ((FM_BR * FM_CPR + FM_T - 1) / FM_T)      // 8-value query chunks per thread

// One tile of cache rows in registers between fm_fetch and fm_store, so the next tile is loaded while the current one is
// processed. f16 / f32: 8-value chunks. q8_0 / q4_0: whole 32-value blocks, each read as the 32-bit words covering it from
// the aligned word at or before its start (blocks are only 2-byte aligned; `mis` bit k marks unit k as starting at 2 mod 4),
// which takes far fewer load instructions than 8-value chunks.
#if KV_QUANT
#define FM_NW ((KV_BLOCK_BYTES + 2) / 4)                // words per block
#define FM_BPR (D / 32)                                 // blocks per row
#define FM_UPT ((FM_BC * FM_BPR + FM_T - 1) / FM_T)     // blocks per thread and tile
struct FmTile
{
    uint w[FM_UPT * FM_NW];
    uint mis;
};
#else
struct FmTile
{
    Kv8 c[FM_LPT];
};
#endif

// Issues the loads of cache rows j0 .. j0 + FM_BC (all D columns, zero-padded to FM_DP; rows >= jEnd are zero).
void fm_fetch(out FmTile buf, uint8_t* cache, uint64_t kvRow, uint j0, uint jEnd, uint hk, uint tid, bool values, uint rowElems = D)
{
#if KV_QUANT
    buf.mis = 0;
    [ForceUnroll]
    for (uint k = 0; k < FM_UPT; k++)
    {
        uint i = tid + k * FM_T;
        uint j = j0 + i / FM_BPR;
        [ForceUnroll] for (uint n = 0; n < FM_NW; n++) buf.w[k * FM_NW + n] = 0;
        if (i < FM_BC * FM_BPR && j < jEnd)
        {
            uint64_t elem = (kv_row(kvRow, j) + hk) * rowElems + (i % FM_BPR) * 32;
            uint64_t s = (elem >> 5) * KV_BLOCK_BYTES;
            uint* w = (uint*)byteAt(cache, s & ~uint64_t(3));
            [ForceUnroll] for (uint n = 0; n + 1 < FM_NW; n++) buf.w[k * FM_NW + n] = w[n];
            if (KV_FP8)
            {
                buf.w[k * FM_NW + FM_NW - 1] = w[FM_NW - 1];   // 4-byte aligned blocks of 9 (f8e4m3: 8) whole words
            }
            else if ((s & 2) != 0)
            {
                buf.w[k * FM_NW + FM_NW - 1] = w[FM_NW - 1];
                buf.mis |= 1u << k;
            }
            else
            {
                buf.w[k * FM_NW + FM_NW - 1] = uint(*(uint16_t*)(w + (FM_NW - 1)));   // the block's last 2 bytes
            }
        }
    }
#else
    [ForceUnroll]
    for (uint k = 0; k < FM_LPT; k++)
    {
        uint i = tid + k * FM_T;
        uint r = i / FM_CPR, c = (i % FM_CPR) * 8;
        uint j = j0 + r;
        bool valid = i < FM_BC * FM_CPR && j < jEnd && c < D;
        buf.c[k] = valid ? load_kv8(cache, (kv_row(kvRow, j) + hk) * rowElems + c, values) : zero_kv8();
    }
#endif
}

// Stores fetched rows into fmKV (FM_SEPV values: fmV) as f16 (one 16-byte store per 8 values).
void fm_store(FmTile buf, uint tid, bool values = false)
{
#if KV_QUANT
    [ForceUnroll]
    for (uint k = 0; k < FM_UPT; k++)
    {
        uint i = tid + k * FM_T;
        if (i < FM_BC * FM_BPR)
        {
            bool mis = ((buf.mis >> k) & 1) != 0;
            uint v[FM_NW];   // the block's bytes, 4 per word
            [ForceUnroll]
            for (uint n = 0; n < FM_NW; n++)
            {
                uint hi = n + 1 < FM_NW ? buf.w[k * FM_NW + n + 1] << 16 : 0;
                v[n] = mis ? (buf.w[k * FM_NW + n] >> 16) | hi : buf.w[k * FM_NW + n];
            }

            float d = KV_FP8_PT ? kv_pt(values) : KV_FP8 ? asfloat(v[0]) : f16tof32(v[0] & 0xFFFF);
            uint dst = i / FM_BPR * (FM_KS / 8) + i % FM_BPR * 4;
            [ForceUnroll]
            for (uint c = 0; c < 4; c++)
            {
                float x[8];
                [ForceUnroll]
                for (uint e = 0; e < 8; e++)
                {
                    uint el = c * 8 + e;
#if KV_FP8
                    uint b = KV_SCALE_BYTES + el;
                    x[e] = d * e4m3_value(v[b >> 2] >> ((b & 3) * 8));
#elif KV_FMT == FMT_Q8_0
                    uint b = 2 + el;
                    x[e] = d * float(int(((v[b >> 2] >> ((b & 3) * 8)) & 0xFF) << 24) >> 24);
#else
                    uint b = 2 + (el & 15);
                    x[e] = d * (float((v[b >> 2] >> ((b & 3) * 8 + (el >= 16 ? 4 : 0))) & 0xF) - 8.0);
#endif
                }
#if FM_SEPV
                if (values)
                {
                    fmV[dst + c] = pack_half8(x);
                    continue;
                }
#endif
                fmKV[dst + c] = pack_half8(x);
            }
        }
    }
#else
    [ForceUnroll]
    for (uint k = 0; k < FM_LPT; k++)
    {
        uint i = tid + k * FM_T;
        if (i < FM_BC * FM_CPR)
        {
#if FM_SEPV
            if (values)
            {
                fmV[i / FM_CPR * (FM_KS / 8) + i % FM_CPR] = kv8_to_half(buf.c[k]);
                continue;
            }
#endif
            fmKV[i / FM_CPR * (FM_KS / 8) + i % FM_CPR] = kv8_to_half(buf.c[k]);
        }
    }
#endif
}

[shader("compute")]
[numthreads(FM_T, 1, 1)]
void fa_mqa(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
    KV_PT_BIND(p)
#if PAGED
    g_pages = p.pages;
#endif
    // Rows past 65,535 (#2472): grid x holds DEC_GROUPS workgroups per plane of 65,535 rows (Grid.DecodeRows), so z stays the key ranges.
    uint gx = gid.x % DEC_GROUPS;
    uint hk = gx / FM_TILES;
    uint g0 = gx % FM_TILES * FM_BR;   // first head of the tile within the group
    uint t = gid.y + gid.x / DEC_GROUPS * ROW_FOLD + p.row0;
    uint tid = ltid.x, sg = tid / 32, lane = tid % 32;
    if (t >= p.T)
    {
        return;   // the last plane's rows past the launch
    }
#if MULTI_SEQ && MIX_RUN > 0
    if (SL_UNIFORM(p.seq[t * 4 + 2]) >= MIX_RUN)
    {
        return;   // rows of long runs: the flash kernel of the mixed step
    }
#endif

    uint jLo, L;
    uint64_t kvRow;
#if MULTI_SEQ
    decode_range(t, p.rt, p.seq, p.runs, jLo, L, kvRow);
#else
    decode_range(t, p.rt, nullptr, nullptr, jLo, L, kvRow);
#endif
    uint span = L - jLo;
    uint per = DEC_SPLIT_KEYS(span, p);
    uint ns = (span + per - 1) / per;
    uint split = gid.z;
    if (split >= ns)
    {
        return;
    }

    uint jBeg = jLo + split * per;
    uint jEnd = min(L, jBeg + per);

    // Query tile (scaled, f16) through fmKV into register fragments: subgroup sg owns the D chunks sg * FM_KPS ...
    // All loads are issued before the first store (one memory round trip).
    FmTile next;
    fm_fetch(next, p.kc, kvRow, jBeg, jEnd, hk, tid, false);
#if FM_SEPV
    FmTile nextV;
    fm_fetch(nextV, p.vc, kvRow, jBeg, jEnd, hk, tid, true, VRS);
#endif
    float qv[FM_QPT][8];
    [ForceUnroll]
    for (uint k = 0; k < FM_QPT; k++)
    {
        uint i = tid + k * FM_T;
        uint r = i / FM_CPR, d0 = (i % FM_CPR) * 8, g = g0 + r;
        float* qr = p.q + uint64_t(t) * QS0 + uint64_t(hk * FM_G + g) * QS1;
        [ForceUnroll] for (uint e = 0; e < 8; e++) qv[k][e] = i < FM_BR * FM_CPR && g < FM_G && d0 + e < D ? qr[d0 + e] * SCALE : 0.0;
    }
    [ForceUnroll]
    for (uint k = 0; k < FM_QPT; k++)
    {
        uint i = tid + k * FM_T;
        if (i < FM_BR * FM_CPR)
        {
            fmKV[i / FM_CPR * (FM_KS / 8) + i % FM_CPR] = pack_half8(qv[k]);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    FmA qa[FM_KPS];
    [ForceUnroll]
    for (uint c = 0; c < FM_KPS; c++)
    {
        uint k = min(sg * FM_KPS + c, uint(FM_KCH) - 1);   // chunks past D are loaded but not used
        qa[c] = FmA.Load<CoopMatMatrixLayout.RowMajor>(fmKV, k * 2, FM_KS / 8);
    }
    FmC o[FM_OPS];
    [ForceUnroll] for (uint i = 0; i < FM_OPS; i++) o[i] = FmC(0.0);
    GroupMemoryBarrierWithGroupSync();

    // Softmax layout: 8 adjacent lanes per row, FM_CPL key columns each.
    uint row = tid / 8, sub = tid % 8;
    bool rowValid = g0 + row < FM_G;
    float m = -1e30, l = 0;

    for (uint j0 = jBeg; j0 < jEnd; j0 += FM_BC)
    {
        fm_store(next, tid);
#if FM_SEPV
        fm_store(nextV, tid, true);
#endif
        GroupMemoryBarrierWithGroupSync();
        if (j0 + FM_BC < jEnd)
        {
            fm_fetch(next, p.kc, kvRow, j0 + FM_BC, jEnd, hk, tid, false);   // in flight during this tile's products
#if FM_SEPV
            fm_fetch(nextV, p.vc, kvRow, j0 + FM_BC, jEnd, hk, tid, true, VRS);
#endif
        }

        // Partial scores of this subgroup's D chunks for the 16-key halves.
        {
            FmC sh[FM_NH];
            [ForceUnroll] for (uint h = 0; h < FM_NH; h++) sh[h] = FmC(0.0);
            [ForceUnroll]
            for (uint c = 0; c < FM_KPS; c++)
            {
                uint k = sg * FM_KPS + c;
                if (k < FM_KCH)
                {
                    [ForceUnroll]
                    for (uint h = 0; h < FM_NH; h++)
                    {
                        FmB b = FmB.Load<CoopMatMatrixLayout.ColumnMajor>(fmKV, h * 2 * FM_KS + k * 2, FM_KS / 8);
                        sh[h] = coopMatMulAdd<float, false>(qa[c], b, sh[h]);
                    }
                }
            }
            [ForceUnroll] for (uint h = 0; h < FM_NH; h++) sh[h].Store<CoopMatMatrixLayout.RowMajor>(fmS, sg * FM_SS + h * 16, FM_BC);
        }
        GroupMemoryBarrierWithGroupSync();

        float sv[FM_CPL];
        float mx = -1e30;
        [ForceUnroll]
        for (uint e = 0; e < FM_CPL; e++)
        {
            uint c = sub * FM_CPL + e;
            float sc = 0;
            [ForceUnroll] for (uint w = 0; w < FM_NSG; w++) sc += fmS[w * FM_SS + row * FM_BC + c];
#if HAS_SOFTCAP
            sc = SOFTCAP * tanh(sc / SOFTCAP);
#endif
            sv[e] = rowValid && j0 + c < jEnd ? sc : -1e30;
            mx = max(mx, sv[e]);
        }
        mx = max(mx, WaveReadLaneAt(mx, lane ^ 1));
        mx = max(mx, WaveReadLaneAt(mx, lane ^ 2));
        mx = max(mx, WaveReadLaneAt(mx, lane ^ 4));
        float mNew = max(m, mx);
        float corr = exp(m - mNew);
        m = mNew;
        float ps = 0;
        [ForceUnroll]
        for (uint e = 0; e < FM_CPL; e++)
        {
            float pe = sv[e] > -1e29 ? exp(sv[e] - m) : 0.0;
            ps += pe;
            fmP[row * FM_PS + sub * FM_CPL + e] = half(pe);
        }
        ps += WaveReadLaneAt(ps, lane ^ 1);
        ps += WaveReadLaneAt(ps, lane ^ 2);
        ps += WaveReadLaneAt(ps, lane ^ 4);
        l = l * corr + ps;
        fmCorrM[row * 16 + sub * 2] = corr;
        fmCorrM[row * 16 + sub * 2 + 1] = corr;
        GroupMemoryBarrierWithGroupSync();   // P and corrections visible; partial scores consumed

        // Rescale the accumulators row by row: element-wise product with the matrix whose row r is corr[r] (same
        // accumulator type, so both share the implementation's element layout).
        FmC cm = FmC.Load<CoopMatMatrixLayout.RowMajor>(fmCorrM, 0, 16);
        [ForceUnroll] for (uint i = 0; i < FM_OPS; i++) o[i] = o[i] * cm;

        FmA ph[FM_NH];
        [ForceUnroll] for (uint h = 0; h < FM_NH; h++) ph[h] = FmA.Load<CoopMatMatrixLayout.RowMajor>(fmP, h * 16, FM_PS);
        [ForceUnroll]
        for (uint i = 0; i < FM_OPS; i++)
        {
            uint ot = sg * FM_OPS + i;
            if (ot < FM_OT)
            {
                [ForceUnroll]
                for (uint h = 0; h < FM_NH; h++)
                {
#if FM_SEPV
                    FmB v = FmB.Load<CoopMatMatrixLayout.RowMajor>(fmV, h * 2 * FM_KS + ot * 2, FM_KS / 8);
#else
                    FmB v = FmB.Load<CoopMatMatrixLayout.RowMajor>(fmKV, h * 2 * FM_KS + ot * 2, FM_KS / 8);
#endif
                    o[i] = coopMatMulAdd<float, false>(ph[h], v, o[i]);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();   // tile, P and staging free for the next keys
    }

    // Row factors: 1/l for a direct output (sinks join the denominator), 1 for partials (decode_combine normalizes).
    bool direct = ns == 1;
    float f = 1.0;
    if (direct)
    {
#if HAS_SINKS
        if (rowValid)
        {
            float sk = p.sinks[hk * FM_G + g0 + row], mf = max(m, sk), cf = exp(m - mf);
            l = l * cf + exp(sk - mf);
            f = cf;
        }
#endif
        f = l > 0 ? f / l : 0.0;
    }
    else if (rowValid && sub == 0)
    {
        float* dst = p.part + ((uint64_t(split) * p.T + t) * HQ + hk * FM_G + g0 + row) * DEC_PS;
        dst[DV] = m;
        dst[DV + 1] = l;
    }
    fmCorrM[row * 16 + sub * 2] = f;
    fmCorrM[row * 16 + sub * 2 + 1] = f;
    GroupMemoryBarrierWithGroupSync();
    FmC fm = FmC.Load<CoopMatMatrixLayout.RowMajor>(fmCorrM, 0, 16);
    // Output rows are consecutive heads: [t][h][DV] (direct) or [split][t][h][DEC_PS] (partials).
    uint64_t rowBytes = direct ? DV * 4 : DEC_PS * 4;
    uint64_t first = direct ? (uint64_t(t) * HQ + hk * FM_G + g0) * DV * 4 : ((uint64_t(split) * p.T + t) * HQ + hk * FM_G + g0) * DEC_PS * 4;
    uint8_t* base = byteAt((uint8_t*)(direct ? p.o : p.part), first);
    [ForceUnroll]
    for (uint i = 0; i < FM_OPS; i++)
    {
        uint ot = sg * FM_OPS + i;
#if FM_G % FM_BR == 0 && DV % 16 == 0
        if (ot < FM_OT)
        {
            (o[i] * fm).Store<CoopMatMatrixLayout.RowMajor>((float*)byteAt(base, ot * 64), 0, uint(rowBytes / 4));
        }
#else
        // Partial head tiles or value widths: stage and write the valid elements.
        (o[i] * fm).Store<CoopMatMatrixLayout.RowMajor>(fmS, sg * FM_SS, 16);
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll]
        for (uint e = 0; e < 8; e++)
        {
            uint idx = lane * 8 + e, r = idx / 16, d = ot * 16 + idx % 16;
            if (ot < FM_OT && g0 + r < FM_G && d < DV)
            {
                *(float*)byteAt(base, r * rowBytes + d * 4) = fmS[sg * FM_SS + idx];
            }
        }
        GroupMemoryBarrierWithGroupSync();
#endif
    }
}
#endif

#ifdef KERNEL_DECODE
// ---------------------------------------------------------------------------------------------
// Split-K flash decoding, see decode_range above. KLANES adjacent lanes own one key row at a time (16-byte loads of
// 8 dims each, butterfly sum of the HPW scores) and the same lanes the matching value row, so a lane group runs its own
// online softmax over its stream of keys with no shared memory or barriers in the key loop: per batch it takes DEC_R
// rows (all loads issued first), rescales once and accumulates P·V for all HPW heads in registers. The lane groups'
// (m, l, acc) states are merged at the end, inside the subgroup by shuffles and across subgroups in shared memory.
#define DEC_KC ((D / 8 + KLANES - 1) / KLANES)    // 8-dim slices of a key row per lane
#define DEC_VC ((DV / 8 + KLANES - 1) / KLANES)   // 8-dim slices of a value row per lane
#define DEC_NRG (DEC_WG / KLANES)                 // lane groups (key streams) per workgroup
#define DEC_NSG (DEC_WG / SG)                     // subgroups per workgroup
#ifndef DEC_LONG_KEYS
#define DEC_LONG_KEYS 0
#endif
// DEC_LONG_R (optional, #2479; more than DEC_R): rows per lane group in the batches a range can fill (see the batch loop).
#if defined(DEC_LONG_R) && DEC_LONG_R > DEC_R
#define DEC_FORMS 2
#define DEC_RMAX DEC_LONG_R
#else
#undef DEC_LONG_R
#define DEC_LONG_R DEC_R
#define DEC_FORMS 1
#define DEC_RMAX DEC_R
#endif

#if DEC_FUSED_COMBINE
#if DEC_WG != DC_WG
#error "the fused combine runs decode_combine_row with the decode workgroup"
#endif
groupshared uint dLast;
#endif
groupshared float dM[DEC_NSG * HPW];
groupshared float dL[DEC_NSG * HPW];
groupshared float dO[DEC_NSG * HPW * DEC_VC * KLANES * 8];

[shader("compute")]
[numthreads(DEC_WG, 1, 1)]
void decode(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
    KV_PT_BIND(p)
#if PAGED
    g_pages = p.pages;
#endif
    uint hk = gid.x / (HQ / HKV / HPW);
    uint h0 = hk * (HQ / HKV) + gid.x % (HQ / HKV / HPW) * HPW;
    uint t = gid.y;
    uint tid = ltid.x;
    uint kl = tid % KLANES, rg = tid / KLANES;
#if MULTI_SEQ && MIX_RUN > 0
    if (SL_UNIFORM(p.seq[t * 4 + 2]) >= MIX_RUN)
    {
        return;
    }
#endif

    // Queries first: their loads do not depend on the key range.
    float q[HPW][DEC_KC * 8];
    [ForceUnroll]
    for (uint g = 0; g < HPW; g++)
    {
        float* qr = p.q + uint64_t(t) * QS0 + uint64_t(h0 + g) * QS1;
        [ForceUnroll]
        for (uint c = 0; c < DEC_KC; c++)
        {
            uint d0 = (c * KLANES + kl) * 8;
            [ForceUnroll] for (uint e = 0; e < 8; e++) q[g][c * 8 + e] = d0 < D ? qr[d0 + e] * SCALE : 0.0;
        }
    }

    uint jLo, L;
    uint64_t kvRow;
#if MULTI_SEQ
    decode_range(t, p.rt, p.seq, p.runs, jLo, L, kvRow);
#else
    decode_range(t, p.rt, nullptr, nullptr, jLo, L, kvRow);
#endif
    uint span = L - jLo;
    uint per = DEC_SPLIT_KEYS(span, p);
    uint ns = (span + per - 1) / per;
    uint split = gid.z;
    if (split >= ns)
    {
        return;
    }

    uint jBeg = jLo + split * per;
    uint jEnd = min(L, jBeg + per);

    float m[HPW], l[HPW];
    float acc[HPW][DEC_VC * 8];
    [ForceUnroll]
    for (uint g = 0; g < HPW; g++)
    {
        m[g] = -1e30;
        l[g] = 0;
        [ForceUnroll] for (uint i = 0; i < DEC_VC * 8; i++) acc[g][i] = 0;
    }

    // Batch of DEC_BC keys: lane group rg takes rows c0 + i * DEC_NRG + rg (i < DEC_R), so neighbouring groups read
    // neighbouring rows. DEC_LONG_R (#2479; above DEC_R): batches of DEC_LONG_R rows per lane group first, as long as the range
    // has that many keys left (no masks), then the rest in batches of DEC_R rows; the range's keys and DEC_BC stay DEC_R's.
    // DEC_LONG_KEYS: the keys a range needs for that form (a launch that runs such batches in three or more short ranges per row
    // takes about a microsecond longer on Metal, which only a long range's time hides).
    uint c0 = jBeg;
    bool longRange = jEnd - jBeg >= uint(DEC_LONG_KEYS);
    [ForceUnroll]
    for (uint form = 0; form < DEC_FORMS; form++)
    {
        const bool whole = form + 1 < DEC_FORMS;          // batches of DEC_LONG_R rows: every row is a key of the range
        const uint RB = whole ? DEC_LONG_R : DEC_R;       // rows per lane group and batch
        for (; whole ? longRange && c0 + RB * DEC_NRG <= jEnd : c0 < jEnd; c0 += RB * DEC_NRG)
        {
            Kv8 kb[DEC_RMAX][DEC_KC];
            Kv8 vb[DEC_RMAX][DEC_VC];
            [ForceUnroll]
            for (uint i = 0; i < RB; i++)
            {
                uint j = c0 + i * DEC_NRG + rg;
                uint64_t row = kv_row(kvRow, j) + hk;
                [ForceUnroll]
                for (uint c = 0; c < DEC_KC; c++)
                {
                    uint d0 = (c * KLANES + kl) * 8;
                    kb[i][c] = (whole || j < jEnd) && d0 < D ? load_kv8(p.kc, row * D + d0, false) : zero_kv8();
                }
                [ForceUnroll]
                for (uint c = 0; c < DEC_VC; c++)
                {
                    uint d0 = (c * KLANES + kl) * 8;
                    vb[i][c] = (whole || j < jEnd) && d0 < DV ? load_kv8(p.vc, row * VRS + d0, true) : zero_kv8();
                }
            }

            float s[DEC_RMAX][HPW];
            [ForceUnroll]
            for (uint i = 0; i < RB; i++)
            {
                [ForceUnroll] for (uint g = 0; g < HPW; g++) s[i][g] = 0;
                [ForceUnroll]
                for (uint c = 0; c < DEC_KC; c++)
                {
                    float k[8];
                    unpack_kv8(kb[i][c], k);
                    [ForceUnroll]
                    for (uint g = 0; g < HPW; g++)
                        [ForceUnroll] for (uint e = 0; e < 8; e++) s[i][g] += q[g][c * 8 + e] * k[e];
                }
            }
            [ForceUnroll]
            for (uint off = KLANES / 2; off > 0; off >>= 1)
                [ForceUnroll] for (uint i = 0; i < RB; i++) [ForceUnroll] for (uint g = 0; g < HPW; g++)
                    s[i][g] += WaveReadLaneAt(s[i][g], WaveGetLaneIndex() ^ off);

            [ForceUnroll]
            for (uint g = 0; g < HPW; g++)
            {
                float mNew = m[g];
                [ForceUnroll]
                for (uint i = 0; i < RB; i++)
                {
#if HAS_SOFTCAP
                    s[i][g] = SOFTCAP * tanh(s[i][g] / SOFTCAP);
#endif
#if HAS_SCORE_BIAS
                    s[i][g] += SCORE_BIAS(h0 + g, c0 + i * DEC_NRG + rg, L - 1);
#endif
                    if (whole || c0 + i * DEC_NRG + rg < jEnd) mNew = max(mNew, s[i][g]);
                }
                float corr = exp(m[g] - mNew);
                m[g] = mNew;
                l[g] *= corr;
                [ForceUnroll] for (uint e = 0; e < DEC_VC * 8; e++) acc[g][e] *= corr;
                [ForceUnroll]
                for (uint i = 0; i < RB; i++)
                {
                    float pv = whole || c0 + i * DEC_NRG + rg < jEnd ? exp(s[i][g] - mNew) : 0.0;
                    l[g] += pv;
                    [ForceUnroll]
                    for (uint c = 0; c < DEC_VC; c++)
                    {
                        float v[8];
                        unpack_kv8(vb[i][c], v);
                        [ForceUnroll] for (uint e = 0; e < 8; e++) acc[g][c * 8 + e] += pv * v[e];
                    }
                }
            }
        }
    }

    // Merge the lane groups of the subgroup (lanes with equal kl), then the subgroups through shared memory.
    [ForceUnroll]
    for (uint off = KLANES; off < SG; off <<= 1)
    {
        [ForceUnroll]
        for (uint g = 0; g < HPW; g++)
        {
            float mo = WaveReadLaneAt(m[g], WaveGetLaneIndex() ^ off);
            float lo = WaveReadLaneAt(l[g], WaveGetLaneIndex() ^ off);
            float mNew = max(m[g], mo);
            float ca = exp(m[g] - mNew), cb = exp(mo - mNew);
            m[g] = mNew;
            l[g] = l[g] * ca + lo * cb;
            [ForceUnroll]
            for (uint e = 0; e < DEC_VC * 8; e++)
            {
                float ao = WaveReadLaneAt(acc[g][e], WaveGetLaneIndex() ^ off);
                acc[g][e] = acc[g][e] * ca + ao * cb;
            }
        }
    }
    uint sg = tid / SG;
    if (tid % SG < KLANES)
    {
        [ForceUnroll]
        for (uint g = 0; g < HPW; g++)
        {
            if (kl == 0)
            {
                dM[sg * HPW + g] = m[g];
                dL[sg * HPW + g] = l[g];
            }
            [ForceUnroll]
            for (uint c = 0; c < DEC_VC; c++)
                [ForceUnroll] for (uint e = 0; e < 8; e++) dO[((sg * HPW + g) * DEC_VC * KLANES + c * KLANES + kl) * 8 + e] = acc[g][c * 8 + e];
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Output element i = (head g, dim d): weights of the subgroups' states, then the merged (normalized) value.
    bool direct = ns == 1;
    for (uint i = tid; i < HPW * DV; i += DEC_WG)
    {
        uint g = i / DV, d = i % DV;
        uint h = h0 + g;
        float M = -1e30;
        [ForceUnroll] for (uint w = 0; w < DEC_NSG; w++) M = max(M, dM[w * HPW + g]);
        float lsum = 0, num = 0;
        [ForceUnroll]
        for (uint w = 0; w < DEC_NSG; w++)
        {
            float wt = exp(dM[w * HPW + g] - M);
            lsum += wt * dL[w * HPW + g];
            num += wt * dO[(w * HPW + g) * DEC_VC * KLANES * 8 + d];
        }
        if (direct)
        {
#if HAS_SINKS
            float sk = p.sinks[h], mf = max(M, sk), cf = exp(M - mf);
            lsum = lsum * cf + exp(sk - mf);
            num *= cf;
#endif
            p.o[(uint64_t(t) * HQ + h) * DV + d] = lsum > 0 ? num / lsum : 0.0;
        }
        else
        {
            float* dst = p.part + ((uint64_t(split) * p.T + t) * HQ + h) * DEC_PS;
            DEC_PART_STORE(dst + d, num);
            if (d == 0)
            {
                DEC_PART_STORE(dst + DV, M);
                DEC_PART_STORE(dst + DV + 1, lsum);
            }
        }
    }
#if DEC_FUSED_COMBINE
    // DEC_FUSED_COMBINE: the last of a row's ns key ranges to finish merges the partials of its HPW heads, as decode_combine
    // does (same code, same thread count), instead of a combine launch behind a barrier. Each workgroup publishes its partials
    // (device-scope release) before counting its arrival; the last one acquires them and resets the counter for the next launch.
    if (!direct)
    {
        XWG_FENCE();
        GroupMemoryBarrierWithGroupSync();
        if (tid == 0)
        {
#if SL_METAL_COHERENT
            XWG_FENCE();   // the counting thread's own release: Metal's fences order its accesses, the barrier only the threadgroup's
#endif
            uint arrived;
            InterlockedAdd(p.arrivals[t * DEC_GROUPS + gid.x], 1u, arrived);
            dLast = arrived + 1 == ns ? 1u : 0u;
        }
        GroupMemoryBarrierWithGroupSync();
        if (dLast != 0)
        {
            XWG_FENCE();
            for (uint g = 0; g < HPW; g++)
            {
                decode_combine_row(p.part, p.o, p.sinks, h0 + g, t, ns, p.T, tid);
                GroupMemoryBarrierWithGroupSync();
            }
            if (tid == 0)
            {
                p.arrivals[t * DEC_GROUPS + gid.x] = 0;
            }
        }
    }
#endif
}
#endif

#endif
