// State pass of the chunked gated delta rule (chunked.slang's delta_chunk_state) in CUDA C++ for the CUDA provider, with the state
// rows in registers (#1116, benchmarks §340). Same chunk algebra and operands (the f16 planes of delta_chunk_qk / delta_chunk_prep, G in
// gc); see chunked.slang's header. In the row form, with S [DV, DK] the state (value rows j, key columns i) at the chunk start:
//   W   = S K^T                                [DV, 64]
//   R^T = V^T - W diag(exp(G))                 (columns t >= nv zero)
//   U^T = R^T Tb^T                             (columns t >= nv zero)
//   O^T = SCALE S Q^T diag(exp(G)) + U^T P^T
//   S  <- exp(G_last) S + U^T diag(exp(G_last - G)) K
// The rows of S are independent recurrences, so a warp owns 16 value rows with all DK columns for the whole run (DK / 2 f32 accumulator
// registers per lane) and every product takes S, R^T or U^T straight from its accumulators as the A operand of mma.m16n8k16 (the
// accumulator element layout of an n8 tile pair is the A layout of one k16 block, as in FlashAttention-2): no shared-memory copy of the
// state, no barriers between a warp's steps. A block of DCR_WARPS warps covers 16 * DCR_WARPS value rows of one (value head, run); K, Q,
// Tb and P of a chunk are staged once per block into shared memory (cp.async, rows of 16-byte chunks XOR-swizzled so that the copies and
// ldmatrix are free of bank conflicts), so the column-block workgroups of delta_chunk_state no longer each read them. The next chunk's V
// rows are prefetched into L2 (V comes from device memory, and its loads were the largest exposed cost).
// PARTS = 2: every product is hi*hi + (hi*lo + lo*hi) / LO_SCALE with the f16 split of chunked.slang's split2 (S, R^T, U^T split in
// registers; the planes carry lo scaled by 2048). The cross products of each 16 x 16 block are summed in a short-lived accumulator pair and
// added to the f32 accumulators right away; DCR_COR16 (default) sums them in f16, at twice the f32-accumulating MMA rate of GeForce GPUs,
// with the register operands scaled by 1/16 for headroom: they are ~2^-11 of the result, so f16 keeps them to ~2^-21 of it (CPU-oracle
// relative RMS of the strict ChunkedDeltaRuleTests cases at 128 / 128: 1.8e-6 -> 2.7e-6 and 1.0e-6 -> 1.0e-6; one part: 5e-4).
// DCR_COR16=0 sums them in f32 (two parts at 8 x 256: 338 instead of 269 us on the RTX 4090). The lowering sets DCR_COR16=1 only on devices
// with half-rate f32 accumulation (half_rate_f32_accumulation, GeForce): on the RTX PRO 6000 the f32 sums are faster (246 -> 231 us,
// 1 x 2048: 412 -> 350 us; benchmarks section 358). SHARPLIGHT_DELTA_CHUNK_MACROS=DCR_COR16=0|1 overrides.
// Per chunk (#1156, docs/benchmarks/1156.md): exp(G), exp(G_last - G) and exp(G_last) are computed once per block at staging time into
// shared memory (DCR_EXPT, default 1; the ~100 expf per lane and chunk were on every warp's critical path: two parts 1 x 2048 389 -> 338
// us on the RTX 4090). DCR_FUSED_SQ (default with two parts): S K^T and S Q^T in one pass over S's k blocks, splitting S once for both
// and with twice the independent MMAs per warp (8 x 256 -4 %, 16 value heads -8 %; one part is 2-4 % slower so). DCR_EARLY (default
// with one part): the next chunk's Q, Tb and P are staged behind a barrier after the P product, during the state update, and only K and
// G at the end of the chunk (one part -3 ... -9 %; two parts +1 ... +3 %, the extra barrier costs more than the 64 KB of copies save).
// DCR_KSPLIT = 2 (#1543, docs/benchmarks/1543.md): for few head-runs (too few blocks of 16-row warps to fill the GPU, each warp's chain
// of products is the whole pass's latency), two warps share 16 state rows, each with DK / 2 key columns (warp ^ 1 is the partner). Both
// compute their partial S K^T and S Q^T over their key half (fused), exchange them through shared memory (S K^T whole, S Q^T of the
// partner's output n blocks: 12 tiles of 32 lanes x float4 per warp, in the Q planes when they hold it, behind a block barrier, else after
// the G floats; then a pair barrier), form R and U = R Tb^T redundantly, compute O for half of the output n blocks each ({0, 3} / {1, 2}:
// 5 of the triangular P product's 10 blocks) and update their own key columns of S. Early staging is the default there (two parts
// 16 value heads 1 x 2048 on the RTX 5090: 172 -> 149 us). Grid y = DV / (16 * DCR_WARPS / DCR_KSPLIT).
// STATE_FMT: a 16-bit state is widened on load and rounded to its format after every chunk (as delta_chunk_state). SNAPSHOT: the state
// after the run's rows k1 and k2 is also stored into state rows row1 / row2 (chunks end there: chunked.slang's chunk_end).
// Not served (they stay on delta_chunk_state): SSD, NO_DELTA, KV_REP / KV_SHARED, SEGS, DK other than 64 / 128.
// Macros: HK HV DK DV VS0 VS1 SCALE PARTS SROWS CHUNK_MIN MULTI_SEQ SNAPSHOT STATE_FMT GROUPED_HEADS, DCR_WARPS (warps per block, 16 value
// rows each, or 16 / DCR_KSPLIT), DCR_KSPLIT, DCR_COR16, DCR_EXPT, DCR_FUSED_SQ, DCR_EARLY. Grid: x = value heads, y = DV / DCR_ROWS,
// z = runs. Dynamic shared memory (GraphLowerer.DeltaChunkRowsSharedBytes): PARTS planes of K and Q (64 x DK halves), of Tb and P
// (64 x 64), and 3 x 64 floats (G, or with DCR_EXPT exp(G), exp(G_last - G) and exp(G_last)), and the DCR_KSPLIT exchange unless it
// fits the Q planes.
#ifndef PARTS
#define PARTS 1
#endif
#ifndef MULTI_SEQ
#define MULTI_SEQ 0
#endif
#ifndef SNAPSHOT
#define SNAPSHOT 0
#endif
#ifndef STATE_FMT
#define STATE_FMT 0
#endif
#ifndef GROUPED_HEADS
#define GROUPED_HEADS 0
#endif
// O16_MIN (#1229): from steps of O16_MIN rows, o is stored as bf16 in the first half of its bytes (state16.slang out_store); O16_ALL:
// at every step (the lowering launches this variant only from O16_MIN rows on, so the kernel has no f32 store path).
#ifndef O16_MIN
#define O16_MIN 0
#endif
#ifndef O16_ALL
#define O16_ALL 0
#endif
// V16_MIN (#1248): from steps of V16_MIN rows, v holds bf16 values in the first half of each row's bytes (element i of row t at 16-bit
// word 2 t VS0 + i; state16.slang v_load), written by its causal conv1d. V16_ALL: at every step (the lowering launches this variant
// only from V16_MIN rows on, so the kernel has no f32 load path).
#ifndef V16_MIN
#define V16_MIN 0
#endif
#ifndef V16_ALL
#define V16_ALL 0
#endif
#ifndef CHUNK_MIN
#define CHUNK_MIN 0
#endif
#ifndef DCR_WARPS
#define DCR_WARPS 8
#endif
#define DCR_THREADS (DCR_WARPS * 32)
#define DCR_CH 64
#define DCR_KB (DK / 16)
// DCR_KSPLIT (#1543): warps per 16 state rows, each with DK / DCR_KSPLIT of the key columns (1 or 2; see the header).
#ifndef DCR_KSPLIT
#define DCR_KSPLIT 1
#endif
#define DCR_ROWS (16 * DCR_WARPS / DCR_KSPLIT)
#define DCR_SKB (DCR_KB / DCR_KSPLIT)
#define DCR_SN8 (DK / 8 / DCR_KSPLIT)
#ifndef DCR_FUSED_SQ
#define DCR_FUSED_SQ (PARTS == 2 || DCR_KSPLIT > 1)
#endif
#ifndef DCR_EARLY
#define DCR_EARLY (PARTS == 1 || DCR_KSPLIT > 1)
#endif
#ifndef DCR_COR16
#define DCR_COR16 1
#endif
#define DCR_LO_SCALE 2048.0f
// The cross products' scale: lo of the planes is stored x LO_SCALE; with DCR_COR16 the register operands enter them divided by 16
// (hi / 16 exact in f16, lo x LO_SCALE / 16), so that the f16 accumulators keep 16x headroom below 65504.
#if DCR_COR16
#define DCR_CROSS_DOWN 16.0f
#else
#define DCR_CROSS_DOWN 1.0f
#endif
#define DCR_CROSS_SCALE (DCR_LO_SCALE / DCR_CROSS_DOWN)

#if (DK != 64 && DK != 128) || (DV % DCR_ROWS) != 0 || (PARTS != 1 && PARTS != 2) || (DCR_KSPLIT != 1 && DCR_KSPLIT != 2) \
    || (DCR_WARPS % DCR_KSPLIT) != 0 || (DCR_KSPLIT > 1 && !DCR_FUSED_SQ)
#error "delta_chunk_rows: unsupported shapes"
#endif

#if GROUPED_HEADS
#define DCR_KEY_HEAD(h) ((h) / (HV / HK))
#else
#define DCR_KEY_HEAD(h) ((h) % HK)
#endif

typedef unsigned int dcr_u32;
typedef unsigned long long dcr_u64;

#if STATE_FMT == 0
typedef float dcr_state;
#else
typedef unsigned short dcr_state;
#endif

// The arguments of the chunked launches (chunked.slang's ChunkParams without the SSD pointers).
struct DcrParams
{
    const float* q;
    const float* k;
    const float* v;
    const float* g;
    const float* beta;
    dcr_state* state;
    float* o;
    const unsigned short* qk;
    const unsigned short* tp;
    const float* gc;
    float* seg;
#if MULTI_SEQ
    const int* runs;
#endif
#if SNAPSHOT
    const int* snaps;
#endif
    dcr_u32 T;
};

// Plane sizes in bytes.
#define DCR_KQ_PLANE (DCR_CH * DK * 2)
#define DCR_TP_PLANE (DCR_CH * DCR_CH * 2)
#define DCR_OFF_Q (PARTS * DCR_KQ_PLANE)
#define DCR_OFF_T (2 * PARTS * DCR_KQ_PLANE)
#define DCR_OFF_P (DCR_OFF_T + PARTS * DCR_TP_PLANE)
#define DCR_OFF_G (DCR_OFF_P + PARTS * DCR_TP_PLANE)
#ifndef DCR_EXPT
#define DCR_EXPT 1
#endif
// The key-split exchange (DCR_KSPLIT = 2): per warp 12 accumulator tiles of 32 lanes x float4 (S K^T over its key columns, and S Q^T of
// the partner's two output n blocks), in the Q planes when they hold it (free once every warp has its S Q^T), else after the G floats
// (GraphLowerer.DeltaChunkRowsSharedBytes adds it then).
#define DCR_XCH_TILES 12
#define DCR_XCH_BYTES (DCR_KSPLIT > 1 ? DCR_WARPS * DCR_XCH_TILES * 32 * 16 : 0)
#define DCR_XCH_IN_Q (DCR_XCH_BYTES <= PARTS * DCR_KQ_PLANE)
#define DCR_OFF_X (DCR_XCH_IN_Q ? DCR_OFF_Q : DCR_OFF_G + 3 * DCR_CH * 4)

// f16 / bf16 conversions in PTX (NVRTC compiles these kernels without the fp16 headers); f32 -> 16 bits rounds to nearest even.
__device__ __forceinline__ float dcr_h2f(unsigned short x)
{
    float r;
    asm("{ .reg .f16 t; mov.b16 t, %1; cvt.f32.f16 %0, t; }" : "=f"(r) : "h"(x));
    return r;
}

__device__ __forceinline__ unsigned short dcr_f2h(float x)
{
    unsigned short r;
    asm("{ .reg .f16 t; cvt.rn.f16.f32 t, %1; mov.b16 %0, t; }" : "=h"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ unsigned short dcr_f2bf(float x)
{
    unsigned short r;
    asm("{ .reg .b16 t; cvt.rn.bf16.f32 t, %1; mov.b16 %0, t; }" : "=h"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float dcr_bf2f(unsigned short x) { return __uint_as_float((dcr_u32)x << 16); }

__device__ __forceinline__ float dcr_state_load(dcr_state x)
{
#if STATE_FMT == 1
    return dcr_h2f(x);
#elif STATE_FMT == 2
    return dcr_bf2f(x);
#else
    return x;
#endif
}

// Rounds to the state format (round to nearest even; state16.slang's state_round).
__device__ __forceinline__ float dcr_state_round(float x)
{
#if STATE_FMT == 1
    return dcr_h2f(dcr_f2h(x));
#elif STATE_FMT == 2
    return dcr_bf2f(dcr_f2bf(x));
#else
    return x;
#endif
}

__device__ __forceinline__ dcr_state dcr_state_store(float x)
{
#if STATE_FMT == 1
    return dcr_f2h(x);
#elif STATE_FMT == 2
    return dcr_f2bf(x);
#else
    return x;
#endif
}

// Two floats as f16x2 (lo in the low half), round to nearest even.
__device__ __forceinline__ dcr_u32 dcr_pack(float lo, float hi)
{
    dcr_u32 r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

// The f16 parts of (a, b), packed: hi = f16(x) (0 below the f16 normal range), lo = f16((x - hi) * LO_SCALE) (chunked.slang's split2).
__device__ __forceinline__ void dcr_split(float a, float b, dcr_u32& hi, dcr_u32& lo)
{
#if PARTS == 1
    hi = dcr_pack(a, b);
    lo = 0;
#else
    dcr_u32 h = dcr_pack(a, b);
    float fa = dcr_h2f((unsigned short)(h & 0xFFFFu));
    float fb = dcr_h2f((unsigned short)(h >> 16));
    if (fabsf(fa) < 6.103515625e-5f)
    {
        fa = 0.0f;
        h &= 0xFFFF0000u;
    }
    if (fabsf(fb) < 6.103515625e-5f)
    {
        fb = 0.0f;
        h &= 0x0000FFFFu;
    }
    hi = h;
    lo = dcr_pack((a - fa) * DCR_CROSS_SCALE, (b - fb) * DCR_CROSS_SCALE);
#endif
}

// The A fragments (hi, lo) of k block kb of a 16-row accumulator array (n8 tiles 2 kb and 2 kb + 1).
__device__ __forceinline__ void dcr_afrag(const float (&t0)[4], const float (&t1)[4], dcr_u32 (&ah)[4], dcr_u32 (&al)[4])
{
    dcr_split(t0[0], t0[1], ah[0], al[0]);
    dcr_split(t0[2], t0[3], ah[1], al[1]);
    dcr_split(t1[0], t1[1], ah[2], al[2]);
    dcr_split(t1[2], t1[3], ah[3], al[3]);
}

__device__ __forceinline__ void dcr_mma(float (&c)[4], const dcr_u32 (&a)[4], dcr_u32 b0, dcr_u32 b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Byte offset of halves (r, c .. c + 7) in a plane of rw halves per row: 16-byte chunks XOR-swizzled by the row's low three bits.
__device__ __forceinline__ dcr_u32 dcr_swz(dcr_u32 r, dcr_u32 c, dcr_u32 rw)
{
    dcr_u32 ch = c >> 3;
    return r * rw * 2 + (((ch ^ r) & 7u) | (ch & ~7u)) * 16;
}

__device__ __forceinline__ void dcr_mma16(dcr_u32 (&c)[2], const dcr_u32 (&a)[4], dcr_u32 b0, dcr_u32 b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// The cross products hi * lo + lo * hi of one 16 x 16 block (two n8 tiles), folded into acc0 / acc1 scaled back by 1 / LO_SCALE.
// DCR_COR16: summed in f16 (see the header).
__device__ __forceinline__ void dcr_cross(float (&acc0)[4], float (&acc1)[4], const dcr_u32 (&ah)[4], const dcr_u32 (&al)[4], const dcr_u32 (&bh)[4], const dcr_u32 (&bl)[4])
{
#if DCR_COR16
    dcr_u32 c0[2] = {0u, 0u}, c1[2] = {0u, 0u};
    dcr_u32 ad[4];
#pragma unroll
    for (int i = 0; i < 4; i++)
    {
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(ad[i]) : "r"(ah[i]), "r"(0x2C002C00u));   // x 1/16
    }
    dcr_mma16(c0, ad, bl[0], bl[1]);
    dcr_mma16(c1, ad, bl[2], bl[3]);
    dcr_mma16(c0, al, bh[0], bh[1]);
    dcr_mma16(c1, al, bh[2], bh[3]);
#pragma unroll
    for (int e = 0; e < 4; e++)
    {
        acc0[e] += dcr_h2f((unsigned short)(c0[e >> 1] >> (16 * (e & 1)))) * (1.0f / DCR_CROSS_SCALE);
        acc1[e] += dcr_h2f((unsigned short)(c1[e >> 1] >> (16 * (e & 1)))) * (1.0f / DCR_CROSS_SCALE);
    }
#else
    float cor[2][4] = {};
    dcr_mma(cor[0], ah, bl[0], bl[1]);
    dcr_mma(cor[1], ah, bl[2], bl[3]);
    dcr_mma(cor[0], al, bh[0], bh[1]);
    dcr_mma(cor[1], al, bh[2], bh[3]);
#pragma unroll
    for (int e = 0; e < 4; e++)
    {
        acc0[e] += cor[0][e] * (1.0f / DCR_LO_SCALE);
        acc1[e] += cor[1][e] * (1.0f / DCR_LO_SCALE);
    }
#endif
}

// A lane's ldmatrix row addresses (shared window) of the swizzled planes, by k block mod 4 (kq, tp) or n block mod 4 (kt); every fragment
// address is one of them plus a compile-time offset, so a lane keeps 12 address registers (with addresses computed per fragment, the
// XOR made ~50 distinct bases that stayed live and pushed the kernel into spills). B fragment pair (two n8 tiles) of a 16 x 16 block:
// - kq / tp, not transposed: the stored rows are the product's n (B column-major: K, Q with DK halves per row, Tb, P with 64), lane l
//   reads matrix q = l / 8 at rows 8 (q >> 1) + l % 8, 16-byte chunk 2 kb + (q & 1) of the block's columns;
// - kt, transposed: the stored rows are the product's k (K for the state update), matrix q at rows 8 (q & 1) + l % 8, chunk 2 nb + (q >> 1).
// Registers: (b0, b1) of the columns n 0-7, then of 8-15. The swizzled chunk of chunk ch in row r is (ch ^ r) & 7 | ch & 8; block rows
// start at multiples of 16, so r & 7 = l % 8, and the chunk's bit 3 (k or n block >> 2) is part of the offset.
struct DcrAddr
{
    dcr_u32 kq[4];
    dcr_u32 tp[4];
    dcr_u32 kt[4];
};

// Swizzled 16-byte chunk (times 16) of chunk ch in a row whose low three bits are x.
__device__ __forceinline__ dcr_u32 dcr_swz_chunk(dcr_u32 ch, dcr_u32 x) { return (((ch ^ x) & 7u) | (ch & ~7u)) * 16; }

// kb0: the warp's first key block (DCR_KSPLIT: its key columns start at 16 kb0), so that kq and kt are indexed by the warp's own blocks.
__device__ __forceinline__ DcrAddr dcr_addr(dcr_u32 sbase, dcr_u32 lane, dcr_u32 kb0)
{
    const dcr_u32 q = lane >> 3, x = lane & 7;
    DcrAddr a;
#pragma unroll
    for (dcr_u32 m = 0; m < 4; m++)
    {
        a.kq[m] = sbase + (8 * (q >> 1) + x) * (DK * 2) + dcr_swz_chunk(2 * (kb0 + m) + (q & 1), x);
        a.tp[m] = sbase + (8 * (q >> 1) + x) * (DCR_CH * 2) + (((2 * m + (q & 1)) ^ x) & 7) * 16;
        a.kt[m] = sbase + (8 * (q & 1) + x) * (DK * 2) + dcr_swz_chunk(2 * (kb0 + m) + (q >> 1), x);
    }
    return a;
}

__device__ __forceinline__ void dcr_ldsm(dcr_u32 addr, dcr_u32 (&b)[4])
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr));
}

__device__ __forceinline__ void dcr_ldsmt(dcr_u32 addr, dcr_u32 (&b)[4])
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr));
}

// Block (n block nb, k block kb) of a K or Q plane at byte offset `plane`; of a Tb or P plane; block (k block kb, n block nb) of a K plane.
#define DCR_KQ(a, plane, nb, kb) ((a).kq[(kb) & 3] + (plane) + (nb) * 16 * DK * 2 + ((kb) >> 2) * 128)
#define DCR_TP(a, plane, nb, kb) ((a).tp[(kb)] + (plane) + (nb) * 16 * DCR_CH * 2)
#define DCR_KT(a, plane, kb, nb) ((a).kt[(nb) & 3] + (plane) + (kb) * 16 * DK * 2 + ((nb) >> 2) * 128)

__device__ __forceinline__ void dcr_copy(dcr_u32 dst, const void* src)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}

// Issues the copies of 64 rows of rw halves (row stride `stride` halves) into the swizzled plane at `plane`.
__device__ __forceinline__ void dcr_stage(dcr_u32 plane, const unsigned short* src, dcr_u64 stride, dcr_u32 rw, dcr_u32 tid)
{
    const dcr_u32 perRow = rw / 8;
#pragma unroll 4
    for (dcr_u32 i = tid; i < DCR_CH * perRow; i += DCR_THREADS)
    {
        dcr_u32 r = i / perRow, ch = i % perRow;
        dcr_copy(plane + dcr_swz(r, ch * 8, rw), src + r * stride + ch * 8);
    }
}

// Stages chunk rows [row0, row0 + 64) of the head's K, Q, Tb and P planes and G (rows past nv repeat the last row's G).
// The Q, Tb and P planes of chunk rows [row0, row0 + 64).
__device__ __forceinline__ void dcr_stage_qtp(const DcrParams& p, dcr_u32 sbase, dcr_u32 h, dcr_u32 hk, dcr_u32 row0, dcr_u32 tid)
{
#pragma unroll
    for (dcr_u32 part = 0; part < PARTS; part++)
    {
        // qk_off(part, which, row, hk) = ((part * 2 + which) * SROWS + row) * HK + hk) * DK; tp_off likewise with HV and 64.
        dcr_stage(sbase + DCR_OFF_Q + part * DCR_KQ_PLANE, p.qk + (((dcr_u64)(part * 2) * SROWS + row0) * HK + hk) * DK, (dcr_u64)HK * DK, DK, tid);
        dcr_stage(sbase + DCR_OFF_T + part * DCR_TP_PLANE, p.tp + (((dcr_u64)(part * 2) * SROWS + row0) * HV + h) * DCR_CH, (dcr_u64)HV * DCR_CH, DCR_CH, tid);
        dcr_stage(sbase + DCR_OFF_P + part * DCR_TP_PLANE, p.tp + (((dcr_u64)(part * 2 + 1) * SROWS + row0) * HV + h) * DCR_CH, (dcr_u64)HV * DCR_CH, DCR_CH, tid);
    }
}

// Stages chunk rows [row0, row0 + 64) of the head's K planes and G (rows past nv repeat the last row's G), and with `qtp` its Q, Tb and P planes.
__device__ __forceinline__ void dcr_stage_chunk(const DcrParams& p, dcr_u32 sbase, float* sG, dcr_u32 h, dcr_u32 hk, dcr_u32 row0, dcr_u32 nv, dcr_u32 tid, bool qtp = true)
{
#pragma unroll
    for (dcr_u32 part = 0; part < PARTS; part++)
    {
        dcr_stage(sbase + part * DCR_KQ_PLANE, p.qk + (((dcr_u64)(part * 2 + 1) * SROWS + row0) * HK + hk) * DK, (dcr_u64)HK * DK, DK, tid);
    }
    if (qtp)
    {
        dcr_stage_qtp(p, sbase, h, hk, row0, tid);
    }
    asm volatile("cp.async.commit_group;\n" ::);
    if (tid < DCR_CH)
    {
        const float gt = p.gc[(dcr_u64)(row0 + min(tid, nv - 1)) * HV + h];
#if DCR_EXPT
        // exp(G) and exp(G_last - G) once per chunk for the whole block.
        const float gl = p.gc[(dcr_u64)(row0 + nv - 1) * HV + h];
        sG[tid] = expf(gt);
        sG[DCR_CH + tid] = expf(gl - gt);
        if (tid == 0)
        {
            sG[2 * DCR_CH] = expf(gl);
        }
#else
        sG[tid] = gt;
#endif
    }
}

// acc[8] = S X^T over the 64 stored rows of the K or Q planes at `plane` (columns t). Two parts: the cross products of each 16 x 16
// block go through a short-lived accumulator pair (registers for the whole S X^T in flight would spill).
__device__ __forceinline__ void dcr_state_product(const float (&S)[DCR_SN8][4], const DcrAddr& sa, dcr_u32 plane, float (&acc)[8][4])
{
#pragma unroll
    for (int i = 0; i < 8; i++)
    {
#pragma unroll
        for (int e = 0; e < 4; e++)
        {
            acc[i][e] = 0.0f;
        }
    }
#pragma unroll
    for (int kb = 0; kb < DCR_SKB; kb++)
    {
        dcr_u32 ah[4], al[4];
        dcr_afrag(S[2 * kb], S[2 * kb + 1], ah, al);
#pragma unroll
        for (int nb = 0; nb < 4; nb++)
        {
            dcr_u32 bh[4];
            dcr_ldsm(DCR_KQ(sa, plane, nb, kb), bh);
            dcr_mma(acc[2 * nb], ah, bh[0], bh[1]);
            dcr_mma(acc[2 * nb + 1], ah, bh[2], bh[3]);
#if PARTS > 1
            dcr_u32 bl[4];
            dcr_ldsm(DCR_KQ(sa, plane + DCR_KQ_PLANE, nb, kb), bl);
            dcr_cross(acc[2 * nb], acc[2 * nb + 1], ah, al, bh, bl);
#endif
        }
    }
}

// accK[8] = S K^T and accQ[8] = S Q^T in one pass over S's k blocks (DCR_FUSED_SQ): S is split once per k block for both, and the
// two products' MMAs are independent, so a warp has twice the MMA chains in flight.
__device__ __forceinline__ void dcr_state_product2(const float (&S)[DCR_SN8][4], const DcrAddr& sa, float (&accK)[8][4], float (&accQ)[8][4])
{
#pragma unroll
    for (int i = 0; i < 8; i++)
    {
#pragma unroll
        for (int e = 0; e < 4; e++)
        {
            accK[i][e] = 0.0f;
            accQ[i][e] = 0.0f;
        }
    }
#pragma unroll
    for (int kb = 0; kb < DCR_SKB; kb++)
    {
        dcr_u32 ah[4], al[4];
        dcr_afrag(S[2 * kb], S[2 * kb + 1], ah, al);
#pragma unroll
        for (int nb = 0; nb < 4; nb++)
        {
            dcr_u32 kh[4], qh[4];
            dcr_ldsm(DCR_KQ(sa, 0, nb, kb), kh);
            dcr_ldsm(DCR_KQ(sa, DCR_OFF_Q, nb, kb), qh);
            dcr_mma(accK[2 * nb], ah, kh[0], kh[1]);
            dcr_mma(accQ[2 * nb], ah, qh[0], qh[1]);
            dcr_mma(accK[2 * nb + 1], ah, kh[2], kh[3]);
            dcr_mma(accQ[2 * nb + 1], ah, qh[2], qh[3]);
#if PARTS > 1
            dcr_u32 kl[4], ql[4];
            dcr_ldsm(DCR_KQ(sa, DCR_KQ_PLANE, nb, kb), kl);
            dcr_ldsm(DCR_KQ(sa, DCR_OFF_Q + DCR_KQ_PLANE, nb, kb), ql);
            dcr_cross(accK[2 * nb], accK[2 * nb + 1], ah, al, kh, kl);
            dcr_cross(accQ[2 * nb], accQ[2 * nb + 1], ah, al, qh, ql);
#endif
        }
    }
}

// acc[8] += A X^T with A = 16 x 64 (fragments per k block) and X the lower block-triangular 64 x 64 Tb or P planes at `plane`.
__device__ __forceinline__ void dcr_tri_product(const dcr_u32 (&ah)[4][4], const dcr_u32 (&al)[4][4], const DcrAddr& sa, dcr_u32 plane, float (&acc)[8][4])
{
#pragma unroll
    for (int nb = 0; nb < 4; nb++)
    {
#pragma unroll
        for (int kb = 0; kb <= nb; kb++)
        {
            dcr_u32 bh[4];
            dcr_ldsm(DCR_TP(sa, plane, nb, kb), bh);
            dcr_mma(acc[2 * nb], ah[kb], bh[0], bh[1]);
            dcr_mma(acc[2 * nb + 1], ah[kb], bh[2], bh[3]);
#if PARTS > 1
            dcr_u32 bl[4];
            dcr_ldsm(DCR_TP(sa, plane + DCR_TP_PLANE, nb, kb), bl);
            dcr_cross(acc[2 * nb], acc[2 * nb + 1], ah[kb], al[kb], bh, bl);
#endif
        }
    }
}

// DCR_KSPLIT: the output n blocks (16 columns t) of the warp with key half `half`: {0, 3} or {1, 2} (5 of the triangular P product's 10
// blocks each); its local tile s (0-3) is the n8 tile dcr_tile(half, s).
__device__ __forceinline__ constexpr int dcr_nb(int half, int sb) { return half == 0 ? (sb == 0 ? 0 : 3) : 1 + sb; }
__device__ __forceinline__ constexpr int dcr_tile(int half, int s) { return 2 * dcr_nb(half, s >> 1) + (s & 1); }

// O tiles a warp holds and the n8 tile (of the 64 columns t) of its tile s8.
#if DCR_KSPLIT > 1
#define DCR_OT 4
#define DCR_ON8(s8) (half ? dcr_tile(1, (s8)) : dcr_tile(0, (s8)))
#else
#define DCR_OT 8
#define DCR_ON8(s8) (s8)
#endif

#if DCR_KSPLIT > 1
// DCR_KSPLIT: o[4] += A X^T over the output n blocks of key half `half` (dcr_nb; o[2 sb], o[2 sb + 1] for its block sb).
__device__ __forceinline__ void dcr_tri_product_half(const dcr_u32 (&ah)[4][4], const dcr_u32 (&al)[4][4], const DcrAddr& sa, dcr_u32 plane, float (&o)[8][4], dcr_u32 half)
{
#pragma unroll
    for (int sb = 0; sb < 2; sb++)
    {
        const dcr_u32 nb = half ? dcr_nb(1, sb) : dcr_nb(0, sb);
#pragma unroll
        for (int kb = 0; kb < 4; kb++)
        {
            if ((dcr_u32)kb <= nb)
            {
                dcr_u32 bh[4];
                dcr_ldsm(DCR_TP(sa, plane, nb, kb), bh);
                dcr_mma(o[2 * sb], ah[kb], bh[0], bh[1]);
                dcr_mma(o[2 * sb + 1], ah[kb], bh[2], bh[3]);
#if PARTS > 1
                dcr_u32 bl[4];
                dcr_ldsm(DCR_TP(sa, plane + DCR_TP_PLANE, nb, kb), bl);
                dcr_cross(o[2 * sb], o[2 * sb + 1], ah[kb], al[kb], bh, bl);
#endif
            }
        }
    }
}
#endif

// Stores the warp's state rows (S(j, i) at dst[j * DK + i]; the warp's key columns from i0).
__device__ __forceinline__ void dcr_store_state(dcr_state* dst, const float (&S)[DCR_SN8][4], dcr_u32 jw, dcr_u32 i0, dcr_u32 g, dcr_u32 c)
{
#pragma unroll
    for (int n8 = 0; n8 < DCR_SN8; n8++)
    {
#pragma unroll
        for (int hf = 0; hf < 2; hf++)
        {
            dcr_u64 at = (dcr_u64)(jw + g + 8 * hf) * DK + i0 + n8 * 8 + 2 * c;
#if STATE_FMT == 0
            *(float2*)(dst + at) = make_float2(S[n8][2 * hf], S[n8][2 * hf + 1]);
#else
            *(unsigned*)(dst + at) = (unsigned)dcr_state_store(S[n8][2 * hf]) | ((unsigned)dcr_state_store(S[n8][2 * hf + 1]) << 16);
#endif
        }
    }
}

__device__ __forceinline__ void dcr_bar_pair(dcr_u32 pair)
{
#if DCR_WARPS == 2
    __syncthreads();
#else
    asm volatile("bar.sync %0, 64;\n" :: "r"(1 + pair) : "memory");
#endif
}

extern "C" __global__ void __launch_bounds__(DCR_THREADS, 1) delta_chunk_rows(DcrParams p)
{
    extern __shared__ __align__(128) unsigned char smem[];
    const dcr_u32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, c = lane & 3;
    const dcr_u32 h = blockIdx.x, hk = DCR_KEY_HEAD(h), z = blockIdx.z;
    const dcr_u32 jw = blockIdx.y * DCR_ROWS + (warp / DCR_KSPLIT) * 16;
    // The warp's key half (DCR_KSPLIT) and its first key column.
    const dcr_u32 half = warp % DCR_KSPLIT, i0 = half * (DK / DCR_KSPLIT);
#if MULTI_SEQ
    const dcr_u32 slot = (dcr_u32)p.runs[z * 4], first = (dcr_u32)p.runs[z * 4 + 1], n = (dcr_u32)p.runs[z * 4 + 2];
    const bool fresh = p.runs[z * 4 + 3] == 0;
#else
    const dcr_u32 slot = 0, first = 0, n = p.T;
    const bool fresh = false;
#endif
    if (n == 0 || n < CHUNK_MIN)
    {
        return;
    }

    const dcr_u32 sbase = (dcr_u32)__cvta_generic_to_shared(smem);
    float* sG = (float*)(smem + DCR_OFF_G);
    const DcrAddr sa = dcr_addr(sbase, lane, half * DCR_SKB);
#if DCR_KSPLIT > 1
    float4* const xMine = (float4*)(smem + DCR_OFF_X) + warp * (DCR_XCH_TILES * 32) + lane;
    const float4* const xOther = (const float4*)(smem + DCR_OFF_X) + (warp ^ 1) * (DCR_XCH_TILES * 32) + lane;
#endif
    dcr_state* st = p.state + ((dcr_u64)slot * HV + h) * DV * DK;

    // Chunks end after the snapshot rows k1 and k2 (chunked.slang's chunk_end): the first one after k1 mod 64 rows, the one across k2 there.
#if SNAPSHOT
    const dcr_u32 snapK = (dcr_u32)max(p.snaps[z * 4], 0), snapK2 = (dcr_u32)max(p.snaps[z * 4 + 2], 0);
    const dcr_u32 shift = snapK > 0 ? (DCR_CH - snapK % DCR_CH) % DCR_CH : 0u;
    dcr_state* snapSt = p.state + ((dcr_u64)p.snaps[z * 4 + 1] * HV + h) * DV * DK;
    dcr_state* snapSt2 = p.state + ((dcr_u64)p.snaps[z * 4 + 3] * HV + h) * DV * DK;
#define DCR_CHUNK_END(c0_) (snapK2 > (c0_) ? min(min(n, (c0_) + DCR_CH), snapK2) : min(n, (c0_) + DCR_CH))
#else
    const dcr_u32 shift = 0, snapK2 = 0;
#define DCR_CHUNK_END(c0_) min(n, (c0_) + DCR_CH)
#endif
    dcr_u32 c0 = 0, c1 = snapK2 > 0 ? min(min(n, DCR_CH - shift), snapK2) : min(n, DCR_CH - shift);
    dcr_stage_chunk(p, sbase, sG, h, hk, first, c1, tid);

    // S rows jw + g (elements 0, 1) and jw + g + 8 (2, 3) of the n8 tiles of DK columns.
    float S[DCR_SN8][4];
#pragma unroll
    for (int n8 = 0; n8 < DCR_SN8; n8++)
    {
#pragma unroll
        for (int e = 0; e < 4; e++)
        {
            S[n8][e] = fresh ? 0.0f : dcr_state_load(st[(dcr_u64)(jw + g + 8 * (e >> 1)) * DK + i0 + n8 * 8 + 2 * c + (e & 1)]);
        }
    }

#if V16_MIN
    const bool v16 = V16_ALL || p.T >= V16_MIN;
#endif
    while (c0 < n)
    {
        const dcr_u32 row0 = first + c0, nv = c1 - c0;
        const bool more = c1 < n;
        // V^T of the warp's rows in the accumulator layout (t = 8 n8 + 2 c + (e & 1)), loaded while the chunk's planes arrive.
        float W[8][4];
#pragma unroll
        for (int n8 = 0; n8 < 8; n8++)
        {
#pragma unroll
            for (int e = 0; e < 4; e++)
            {
                dcr_u32 t = n8 * 8 + 2 * c + (e & 1), j = jw + g + 8 * (e >> 1);
#if V16_MIN
                if (v16)
                {
                    W[n8][e] = t < nv ? dcr_bf2f(((const unsigned short*)p.v)[2 * (dcr_u64)(row0 + t) * VS0 + (dcr_u64)h * VS1 + j]) : 0.0f;
                    continue;
                }
#endif
                W[n8][e] = t < nv ? p.v[(dcr_u64)(row0 + t) * VS0 + (dcr_u64)h * VS1 + j] : 0.0f;
            }
        }
        asm volatile("cp.async.wait_all;\n" ::: "memory");
        __syncthreads();
        // The next chunk's V rows of the block into L2 (one 128-byte line per thread and step), so that its loads above do not wait for
        // device memory.
        if (more)
        {
            const dcr_u32 lines = DCR_ROWS >= 32 ? DCR_ROWS / 32 : 1, nNext = DCR_CHUNK_END(c1) - c1;
            for (dcr_u32 i = tid; i < nNext * lines; i += DCR_THREADS)
            {
                const dcr_u64 off = (dcr_u64)(first + c1 + i / lines) * VS0 + (dcr_u64)h * VS1 + blockIdx.y * DCR_ROWS + (i % lines) * 32;
#if V16_MIN
                // bf16 rows: the same values in half the bytes (some lines then twice).
                const void* line = v16 ? (const void*)((const unsigned short*)p.v + off + (dcr_u64)(first + c1 + i / lines) * VS0) : (const void*)(p.v + off);
#else
                const float* line = p.v + off;
#endif
                asm volatile("prefetch.global.L2 [%0];\n" :: "l"(line));
            }
        }

#if DCR_EXPT
#define DCR_EXPG(t) sG[(t)]
#define DCR_EXPLG(t) sG[DCR_CH + (t)]
#define DCR_DECAY sG[2 * DCR_CH]
#else
        const float gLast = sG[DCR_CH - 1];
#define DCR_EXPG(t) expf(sG[(t)])
#define DCR_EXPLG(t) expf(gLast - sG[(t)])
#define DCR_DECAY expf(gLast)
#endif
        // R^T = V^T - (S K^T) diag(exp(G)), zero past the chunk end; its A fragments.
        dcr_u32 ah[4][4], al[4][4];
#if DCR_FUSED_SQ
        float O[8][4];
#endif
        {
            float acc[8][4];
#if DCR_FUSED_SQ
            dcr_state_product2(S, sa, acc, O);
#else
            dcr_state_product(S, sa, 0, acc);
#endif
#if DCR_KSPLIT > 1
            // The pair's partial products over their key halves: S K^T for both, S Q^T of the partner's output blocks into its O tiles 0-3.
#if DCR_XCH_IN_Q
            __syncthreads();   // every warp is done with the Q planes the exchange overwrites
#endif
#pragma unroll
            for (int i = 0; i < 8; i++)
            {
                xMine[i * 32] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            }
#pragma unroll
            for (int s4 = 0; s4 < 4; s4++)
            {
                float po[4];
#pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    po[e] = half ? O[dcr_tile(0, s4)][e] : O[dcr_tile(1, s4)][e];
                }
                xMine[(8 + s4) * 32] = make_float4(po[0], po[1], po[2], po[3]);
            }
            dcr_bar_pair(warp >> 1);
#pragma unroll
            for (int i = 0; i < 8; i++)
            {
                const float4 x = xOther[i * 32];
                acc[i][0] += x.x;
                acc[i][1] += x.y;
                acc[i][2] += x.z;
                acc[i][3] += x.w;
            }
#pragma unroll
            for (int s4 = 0; s4 < 4; s4++)
            {
                const float4 x = xOther[(8 + s4) * 32];
                float mo[4];
#pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    mo[e] = half ? O[dcr_tile(1, s4)][e] : O[dcr_tile(0, s4)][e];
                }
                // dcr_tile(half, s4) >= s4: no tile is overwritten before it is read.
                O[s4][0] = mo[0] + x.x;
                O[s4][1] = mo[1] + x.y;
                O[s4][2] = mo[2] + x.z;
                O[s4][3] = mo[3] + x.w;
            }
#endif
#pragma unroll
            for (int n8 = 0; n8 < 8; n8++)
            {
#pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    dcr_u32 t = n8 * 8 + 2 * c + (e & 1);
                    W[n8][e] = t < nv ? W[n8][e] - DCR_EXPG(t) * acc[n8][e] : 0.0f;
                }
            }
#pragma unroll
            for (int kb = 0; kb < 4; kb++)
            {
                dcr_afrag(W[2 * kb], W[2 * kb + 1], ah[kb], al[kb]);
            }
        }

        // U^T = R^T Tb^T, zero past the chunk end.
        float U[8][4];
#pragma unroll
        for (int n8 = 0; n8 < 8; n8++)
        {
#pragma unroll
            for (int e = 0; e < 4; e++)
            {
                U[n8][e] = 0.0f;
            }
        }
        dcr_tri_product(ah, al, sa, DCR_OFF_T, U);
#pragma unroll
        for (int n8 = 0; n8 < 8; n8++)
        {
#pragma unroll
            for (int e = 0; e < 4; e++)
            {
                if (n8 * 8 + 2 * c + (e & 1) >= nv)
                {
                    U[n8][e] = 0.0f;
                }
            }
        }

        // O^T = SCALE (S Q^T) diag(exp(G)) + U^T P^T.
        {
#if !DCR_FUSED_SQ
            float O[8][4];
            dcr_state_product(S, sa, DCR_OFF_Q, O);
#endif
#pragma unroll
            for (int s8 = 0; s8 < DCR_OT; s8++)
            {
#pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    O[s8][e] *= (float)(SCALE) * DCR_EXPG(DCR_ON8(s8) * 8 + 2 * c + (e & 1));
                }
            }
#pragma unroll
            for (int kb = 0; kb < 4; kb++)
            {
                dcr_afrag(U[2 * kb], U[2 * kb + 1], ah[kb], al[kb]);
            }
#if DCR_KSPLIT > 1
            dcr_tri_product_half(ah, al, sa, DCR_OFF_P, O, half);
#else
            dcr_tri_product(ah, al, sa, DCR_OFF_P, O);
#endif
#if DCR_EARLY
            // Q, Tb and P are free once every warp is past this point: the next chunk's copies run during the state update.
            __syncthreads();
            if (more)
            {
                dcr_stage_qtp(p, sbase, h, hk, first + c1, tid);
            }
#endif
#if O16_MIN
            if (O16_ALL || p.T >= O16_MIN)
            {
                // bf16 (#1229): lanes g and g ^ 1 swap one value each, so that each lane stores two adjacent columns as one word (an even
                // lane columns g, g + 1; an odd lane g + 7, g + 8) and each store writes 32 contiguous bytes per row.
                const bool odd = (g & 1) != 0;
#pragma unroll
                for (int s8 = 0; s8 < DCR_OT; s8++)
                {
#pragma unroll
                    for (int eb = 0; eb < 2; eb++)
                    {
                        float a = O[s8][eb], b = O[s8][eb + 2];
                        float other = __shfl_xor_sync(0xffffffffu, odd ? a : b, 4);
                        float lo = odd ? other : a, hi = odd ? b : other;
                        dcr_u32 t = DCR_ON8(s8) * 8 + 2 * c + eb, j = jw + (g & ~1u) + (odd ? 8 : 0);
                        if (t < nv)
                        {
                            *(dcr_u32*)((unsigned short*)p.o + ((dcr_u64)(row0 + t) * HV + h) * DV + j) = (dcr_u32)dcr_f2bf(lo) | ((dcr_u32)dcr_f2bf(hi) << 16);
                        }
                    }
                }
            }
            else
#endif
            {
#pragma unroll
                for (int s8 = 0; s8 < DCR_OT; s8++)
                {
#pragma unroll
                    for (int e = 0; e < 4; e++)
                    {
                        dcr_u32 t = DCR_ON8(s8) * 8 + 2 * c + (e & 1), j = jw + g + 8 * (e >> 1);
                        if (t < nv)
                        {
                            p.o[((dcr_u64)(row0 + t) * HV + h) * DV + j] = O[s8][e];
                        }
                    }
                }
            }
        }

        // S = exp(G_last) S + U'^T K with U' = diag(exp(G_last - G)) U.
#pragma unroll
        for (int kb = 0; kb < 4; kb++)
        {
            float u0[4], u1[4];
#pragma unroll
            for (int e = 0; e < 4; e++)
            {
                u0[e] = U[2 * kb][e] * DCR_EXPLG(2 * kb * 8 + 2 * c + (e & 1));
                u1[e] = U[2 * kb + 1][e] * DCR_EXPLG((2 * kb + 1) * 8 + 2 * c + (e & 1));
            }
            dcr_afrag(u0, u1, ah[kb], al[kb]);
        }
        const float decay = DCR_DECAY;
#pragma unroll
        for (int nb = 0; nb < DCR_SKB; nb++)
        {
#pragma unroll
            for (int e = 0; e < 4; e++)
            {
                S[2 * nb][e] *= decay;
                S[2 * nb + 1][e] *= decay;
            }
#pragma unroll
            for (int kb = 0; kb < 4; kb++)
            {
                dcr_u32 bh[4];
                dcr_ldsmt(DCR_KT(sa, 0, kb, nb), bh);
                dcr_mma(S[2 * nb], ah[kb], bh[0], bh[1]);
                dcr_mma(S[2 * nb + 1], ah[kb], bh[2], bh[3]);
#if PARTS > 1
                dcr_u32 bl[4];
                dcr_ldsmt(DCR_KT(sa, DCR_KQ_PLANE, kb, nb), bl);
                dcr_cross(S[2 * nb], S[2 * nb + 1], ah[kb], al[kb], bh, bl);
#endif
            }
#pragma unroll
            for (int e = 0; e < 4; e++)
            {
                S[2 * nb][e] = dcr_state_round(S[2 * nb][e]);
                S[2 * nb + 1][e] = dcr_state_round(S[2 * nb + 1][e]);
            }
        }

        // Every warp is done with the chunk's planes before the next chunk's copies overwrite them. (Staging Q and Tb behind a barrier
        // after S Q^T, so that their copies overlap the last products, was slower: 349 -> 363 us at 8 x 256, two parts, RTX 4090.)
        __syncthreads();
        if (more)
        {
            dcr_stage_chunk(p, sbase, sG, h, hk, first + c1, DCR_CHUNK_END(c1) - c1, tid, !DCR_EARLY);
        }
#if SNAPSHOT
        if (c1 == snapK || c1 == snapK2)
        {
            dcr_store_state(c1 == snapK ? snapSt : snapSt2, S, jw, i0, g, c);
        }
#endif
        c0 = c1;
        c1 = DCR_CHUNK_END(c1);
    }

    dcr_store_state(st, S, jw, i0, g, c);
}
