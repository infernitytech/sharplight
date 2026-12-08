// Expert-grouped MXFP4 GEMM written in CUDA C++ for the CUDA provider (DeviceFeatures.NativeGemmMoe, compute capability 8.0 and
// later): the grouped form of a MatMulId with MXFP4R expert weights (WeightRepack.Mxfp4Split) for batches with many rows per
// expert. Each block computes one routing tile (moe_route in moe.slang: [0] = tile count, [1 + 3i ..] = tile i {expert, row
// offset, rows}, [1 + 3 MAXTILES + o] = item at sorted position o) against NM_BN weight rows of the tile's expert:
//
//   y[item(o), n] = sum_k x[o, k] * W[expert, n, k]      (x: the expert-sorted f16 rows of moe_gather_x16, X_STRIDE = K)
//
// cp.async copies the activations (64-value K steps, 128-byte rows, XOR swizzle) and the raw MXFP4 codes and E8M0 scales (4.25
// bits per weight) into a ring of NM_STAGES stages of dynamic shared memory; each warp decodes the codes it multiplies right before
// its MMAs (mma.sync.m16n8k16, f32 accumulation). The decode is the arithmetic of gemm_cm2's (matmul.slang: the doubled E2M1 code
// in half bits times the two half factors of the block scale) and the MMAs run in the same K order on the same 16-value chunks, so
// the products are those of the generated grouped GEMM on this device.
//
// DUAL: two expert matrices of one shape (w, w2: gate and up, or the two halves of a fused gate / up matrix, w2 = the upper half's
// first row) share the activations; the B tile's 8-row groups alternate between them and the store applies NM_EPI2(m0, m1, e, n)
// (generated: the expert group's elementwise epilogue, which may read per-expert rows of the epilogue tables). Single: the store
// applies NM_EPI1(m, e, n, t, s) when defined (t, s: token and slot of the item), else stores the product.
// X_RS: x is row-ranged (common.slang, f16_range_scale; the scale word of sorted row o at byte X_RS + 4 o): rows are multiplied by
// their inverse scale before the epilogue.
// NM_X_TOKEN: x holds f16 rows per token (a copy of the activations, row stride K; X_RS: their scale word at byte X_RS + 4 t) instead
// of the expert-sorted rows: each tile row reads its item's token row, so no gather copies them per (token, slot) first.
// NM_Y16 (DUAL): the store writes the epilogue's values as the next expert GEMM's input instead of y: f16 rows at their sorted
// position o (y16 + 2 N o, the layout of moe_gather_x16), so the down projection reads them without a gather. With NM_Y16_RS
// (the rows are row-ranged, scale words at byte NM_Y16_RS of y16): a value of 2^15 or more is stored as an f16 infinity with its
// f32 value at y[o, n] and the row's scale word set to 1; moe_range_fixup (moe.slang) then stores such rows scaled and every
// other row's word as 0, as the ranged gather would.
//
// NM_FMT 62 (#1447): Q4Z_G128 experts (GPTQ / AWQ int4, group 128) in their file layout instead: rows of 68-byte blocks
// { f16 d; f16 z; u8 qs[64] } (DataType.Q4Z_G128; four 32-value runs laid out like MXFP4's 16 code bytes), which are only 4-byte
// aligned, so each stage copies a row's 32 code bytes of the K step (half of a group) and its d / z word as 4-byte cp.async copies.
// The decode is gemm_cm2's (matmul.slang): (1024 + q) - (1024 + z) = q - z is exact in half (integer zero points), one rounding at
// * d; the MMAs run in the same K order on the same 16-value chunks.
//
// Specialization macros: K, N (outputs), EXPERT_BYTES (bytes per expert of w), ROW_BYTES (17 K / 32), S, MAXTILES, NM_FMT, NM_BM (32, 64 or
// 128 token rows), NM_BN (weight rows per tile; outputs NM_BN / 2 with DUAL), NM_WM / NM_WN (warps), NM_STAGES, NM_MINB, NM_TABLE, DUAL, X_RS,
// NM_EPI2 / NM_EPI1 and NM_EPI_FIELDS (the tables they read). Requires K % 64 == 0, N % 16 == 0. Grid: x = column tiles, y = routing
// tiles (blocks past the tile count return).
#ifndef DUAL
#define DUAL 0
#endif
// Weight format: 0 = MXFP4R (WeightRepack.Mxfp4Split), 62 = Q4Z_G128 (file layout, K % 128 == 0).
#ifndef NM_FMT
#define NM_FMT 0
#endif
#define NM_Q4Z (NM_FMT == 62)
#ifndef NM_BM
#define NM_BM 128
#endif
#ifndef NM_BN
#define NM_BN 256
#endif
#ifndef NM_WM
#define NM_WM (NM_BM / 64)
#endif
#ifndef NM_WN
#define NM_WN 4
#endif
#ifndef NM_STAGES
#define NM_STAGES 4
#endif
#define NM_THREADS (NM_WM * NM_WN * 32)
// NM_TABLE 1: the E8M0 factors come from a 256-entry shared table built per block (1 KB); 0: converted at each decode, which
// leaves room for a fourth stage of the 64-row dual tile at two blocks per SM.
#ifndef NM_TABLE
#define NM_TABLE 1
#endif
#if NM_Q4Z
#undef NM_TABLE
#define NM_TABLE 0
#endif
// Resident blocks per SM the register allocation is bounded for (__launch_bounds__): 2 for the short tiles whose stages fit twice.
#ifndef NM_MINB
#define NM_MINB 1
#endif
#define NM_TM (NM_BM / NM_WM)
#define NM_TN (NM_BN / NM_WN)
#define NM_FM (NM_TM / 16)
#define NM_FN (NM_TN / 8)
#if DUAL
#define NM_BOUT (NM_BN / 2)
#define NM_MATS 2
#else
#define NM_BOUT NM_BN
#define NM_MATS 1
#endif
// Stage: [NM_BM rows of 128 bytes][NM_BN rows][2 blocks of 16 code bytes][NM_MATS][NM_BOUT / 16 groups][2 blocks of 16 scales].
// Each weight row's (and scale row's) two 16-byte copies of a K step read one 32-byte sector, and they land side by side in shared
// memory (nm_cpos). Where they landed 2 KB apart ([block][row]), the same copies ran with the clock held at ~1.7 GHz under the
// software power cap at 130-150 W and ~20 % slower (RTX PRO 4500, section 97 of docs/benchmarks.md).
#define NM_A_BYTES (NM_BM * 128)
#define NM_C_BYTES (2 * NM_BN * 16)
// Q4Z_G128: the stage's codes as MXFP4R's (nm_cpos); the d / z words of the weight rows change every other K step, so they have
// a ring of their own after the stages (NM_H_BYTES): slot g % 2 for group g, copied with the group's first K step. With at most four
// stages the copies of group g + 2 start after the last decode of group g (the first half of step 2g + 1, before its barrier).
#if NM_Q4Z
#define NM_S_BYTES 0
#define NM_H_BYTES (2 * NM_BN * 4)
#if NM_STAGES > 4
#error "gemm_moe_native: Q4Z_G128's d / z ring needs at most four stages"
#endif
#else
#define NM_S_BYTES (2 * NM_MATS * (NM_BOUT / 16) * 16)
#endif
#define NM_STAGE_BYTES (NM_A_BYTES + NM_C_BYTES + NM_S_BYTES)
#define NM_XRS ((unsigned long long)K * 2)
#define NM_CODE_BYTES ((unsigned long long)K / 2)

typedef unsigned int nm_u32;
typedef unsigned long long nm_u64;

#if (NM_BOUT % 16) != 0 || (DUAL && (NM_FN % 2) != 0) || (NM_FM * 16 * NM_WM) != NM_BM || (NM_TN % 8) != 0
#error "gemm_moe_native: unsupported tile"
#endif
#if NM_Q4Z && ((K % 128) != 0 || (NM_THREADS % 128) != 0 || ((NM_BN * 8) % NM_THREADS) != 0)
#error "gemm_moe_native: Q4Z_G128 needs K % 128 == 0, a multiple of 128 threads and whole code copies per thread"
#endif
#if NM_FMT != 0 && NM_FMT != 62
#error "gemm_moe_native: NM_FMT 0 (MXFP4R) or 62 (Q4Z_G128)"
#endif

struct NmParams
{
    const unsigned char* x;
    const unsigned char* w;
#if DUAL
    const unsigned char* w2;
#endif
    const nm_u32* scratch;
    float* y;
#ifdef NM_Y16
    unsigned char* y16;
#endif
#ifdef NM_EPI_FIELDS
    NM_EPI_FIELDS
#endif
    nm_u32 T;
};

// Predicated global stores (live: store, else nothing; #1274, #1636): the epilogue writes through these instead of branching on each
// lane's row, so ptxas has no per-lane branch to sink the accumulators' last mma.sync into (docs/notes/cuda.md, "Never branch on a
// per-lane condition ..."; gemm_fp4_native.cu's f4n_st2). st2: two f32 (8-byte aligned), st1: one f32.
static __device__ __forceinline__ void nm_st2(float* a, float v0, float v1, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %3, 0;\n @q st.global.v2.f32 [%0], {%1, %2};\n}\n"
                 :: "l"(a), "f"(v0), "f"(v1), "r"((nm_u32)live) : "memory");
}

static __device__ __forceinline__ void nm_st1(float* a, float v, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q st.global.f32 [%0], %1;\n}\n" :: "l"(a), "f"(v), "r"((nm_u32)live) : "memory");
}

// One 32-bit word.
static __device__ __forceinline__ void nm_stw1(void* a, nm_u32 w, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q st.global.b32 [%0], %1;\n}\n" :: "l"(a), "r"(w), "r"((nm_u32)live) : "memory");
}

static __device__ __forceinline__ void nm_cp16(nm_u32 dst, const void* src)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}

static __device__ __forceinline__ void nm_ldsm4(nm_u32 addr, nm_u32& r0, nm_u32& r1, nm_u32& r2, nm_u32& r3)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

static __device__ __forceinline__ uint4 nm_lds128(nm_u32 addr)
{
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
    return v;
}

// The copy of weight codes and scales: with an L2 prefetch of the surrounding NM_PF bytes (a row's next K steps), so the weights
// stream from memory in whole bursts although a stage takes only 32 bytes of each row (and of each 16-row group's scale rows).
#ifndef NM_PF
#define NM_PF 256
#endif
static __device__ __forceinline__ void nm_cp16w(nm_u32 dst, const void* src)
{
#if NM_PF == 256
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
#elif NM_PF == 128
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
#endif
}

// A 4-byte copy with the L2 prefetch of nm_cp16w (Q4Z_G128's 4-byte aligned blocks).
static __device__ __forceinline__ void nm_cp4w(nm_u32 dst, const void* src)
{
#if NM_PF == 256
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 4;\n" :: "r"(dst), "l"(src));
#elif NM_PF == 128
    asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 4;\n" :: "r"(dst), "l"(src));
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src));
#endif
}

static __device__ __forceinline__ nm_u32 nm_lds32(nm_u32 addr)
{
    nm_u32 v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr));
    return v;
}

static __device__ __forceinline__ nm_u32 nm_hsub2(nm_u32 a, nm_u32 b)
{
    nm_u32 r;
    asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

static __device__ __forceinline__ nm_u32 nm_hadd2(nm_u32 a, nm_u32 b)
{
    nm_u32 r;
    asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

static __device__ __forceinline__ nm_u32 nm_lds8(nm_u32 addr)
{
    nm_u32 v;
    asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(v) : "r"(addr));
    return v;
}

static __device__ __forceinline__ void nm_mma(float* c, const nm_u32* a, nm_u32 b0, nm_u32 b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ nm_u32 nm_prmt(nm_u32 a, nm_u32 b, nm_u32 sel)
{
    nm_u32 r;
    asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

static __device__ __forceinline__ nm_u32 nm_hmul2(nm_u32 a, nm_u32 b)
{
    nm_u32 r;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

// The E2M1 codes in the high nibbles of bytes 1 and 3 of x as packed halves in the bits of fp4_h2 (matmul.slang): each code's
// magnitude at half bits 9..11 and its sign at bit 15 (the other bytes of x are ignored). One shift and one three-input logic
// operation per pair, where masking each code into the low bits first took five.
static __device__ __forceinline__ nm_u32 nm_e2m1_hi(nm_u32 x)
{
    return (x & 0x80008000u) | ((x >> 3) & 0x0E000E00u);
}

// The E2M1 codes in the low nibbles of bytes 1 and 3 of x, as nm_e2m1_hi.
static __device__ __forceinline__ nm_u32 nm_e2m1_lo(nm_u32 x)
{
    return ((x << 4) & 0x80008000u) | ((x << 1) & 0x0E000E00u);
}

// The low and the high half of v, each in both halves. Written as a half-pair move, which ptxas folds into the half-broadcast
// operands (.H0_H0 / .H1_H1) of the multiplications that use them instead of issuing two byte permutes.
static __device__ __forceinline__ void nm_halves(nm_u32 v, nm_u32& lo, nm_u32& hi)
{
    asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n mov.b32 %0, {l, l};\n mov.b32 %1, {h, h};\n}\n" : "=r"(lo), "=r"(hi) : "r"(v));
}

// f32 to f16 bits, rounded to nearest even (the kernel is compiled without cuda_fp16.h).
static __device__ __forceinline__ nm_u32 nm_f2h(float v)
{
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;\n" : "=h"(h) : "f"(v));
    return h;
}

// The two half factors of an E8M0 scale byte (e8m0_half(e) * 32768 split at half's range, as matmul.slang), each in both halves.
static __device__ __forceinline__ void nm_scale(nm_u32 e, nm_u32& s1, nm_u32& s2)
{
    float s = __uint_as_float(e < 2u ? (0x00200000u << e) : ((e - 1u) << 23)) * 32768.0f;
    nm_u32 a = nm_f2h(fminf(s, 32768.0f));
    nm_u32 b = nm_f2h(fmaxf(s / 32768.0f, 1.0f));
    s1 = a * 0x10001u;
    s2 = b * 0x10001u;
}

// Byte offset of 16-byte chunk c of row r in a 128-byte-row tile (chunk c ^ (r % 8)).
static __device__ __forceinline__ nm_u32 nm_swz(nm_u32 r, nm_u32 c)
{
    return r * 128u + ((c ^ (r & 7u)) << 4);
}

// Byte offset of block b's 16 code bytes of weight row r in a stage's code part: the row's two blocks side by side (one global
// sector, one 32-byte run of shared memory), swapped in rows with bit 2 set so that the 16-byte loads of 8 consecutive rows' block b
// (decodeUnit) cover all banks.
static __device__ __forceinline__ nm_u32 nm_cpos(nm_u32 r, nm_u32 b)
{
    return (r * 2u + (b ^ ((r >> 2) & 1u))) * 16u;
}

// The MMAs of the first F row fragments of a warp (rows r0 ..) for 32-value block b of a stage at sa, with the block's decoded B
// fragments of the warp's columns; dec(j) (the decode of unit j of the next block) is issued between them, so its shared-memory
// latency and arithmetic fill the tensor pipe's gaps instead of stalling both warps of a scheduler at once.
template <int F, typename Dec>
static __device__ __forceinline__ void nm_mmas(float (&acc)[NM_FM][NM_FN][4], nm_u32 sa, nm_u32 r0, nm_u32 b, nm_u32 lane,
                                               const nm_u32 (&bf)[NM_FN][4], Dec dec)
{
#pragma unroll
    for (int h = 0; h < 2; h++)
    {
#pragma unroll
        for (int i = 0; i < F; i++)
        {
            nm_u32 a[4];
            nm_u32 r = r0 + i * 16 + (lane & 15);
            nm_ldsm4(sa + nm_swz(r, b * 4 + h * 2 + (lane >> 4)), a[0], a[1], a[2], a[3]);
#pragma unroll
            for (int j = 0; j < NM_FN; j++)
            {
                nm_mma(acc[i][j], a, bf[j][h * 2], bf[j][h * 2 + 1]);
            }
            // Unit u of the next block after fragment u's MMAs (the first half), the rest after the last fragment.
            if (h == 0 && i < NM_FN)
            {
                dec(i);
            }
        }
        if (h == 0)
        {
#pragma unroll
            for (int j = F; j < NM_FN; j++)
            {
                dec(j);
            }
        }
    }
}

// A live row fragment count as a type (the main loop's template argument).
template <int F>
struct NmFrags
{
    static constexpr int value = F;
};

extern "C" __global__ void __launch_bounds__(NM_THREADS, NM_MINB) gemm_moe_native(NmParams p)
{
    extern __shared__ __align__(128) unsigned char smem[];
#if NM_TABLE
    // E8M0 byte -> its two half factors (s1 in the low half, s2 in the high one), built once per block.
    __shared__ nm_u32 sScale[256];
#endif
    const nm_u32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const nm_u32 wm = warp / NM_WN, wn = warp % NM_WN;
    const nm_u32 tile = blockIdx.y;
    if (tile >= p.scratch[0])
    {
        return;
    }

    const nm_u32 expert = p.scratch[1 + 3 * tile], rowOff = p.scratch[2 + 3 * tile], tileRows = p.scratch[3 + 3 * tile];
    const nm_u32 n0 = blockIdx.x * NM_BOUT;
#if NM_TABLE
    for (nm_u32 e = tid; e < 256; e += NM_THREADS)
    {
        nm_u32 s1, s2;
        nm_scale(e, s1, s2);
        sScale[e] = (s1 & 0xFFFFu) | (s2 << 16);
    }
#endif

    const unsigned char* wb = p.w + (nm_u64)expert * EXPERT_BYTES;
#if DUAL
    const unsigned char* wb2 = p.w2 + (nm_u64)expert * EXPERT_BYTES;
#endif
    const nm_u32 nk = K / 64;

    // Copies per thread and K step: activations (NM_BM rows x 8 chunks; rows past the tile are not copied: their products are
    // never stored), codes (NM_BN rows x 2 blocks, stored [row][block] by nm_cpos) and scales (per block and matrix, the 16-byte scale rows
    // of the tile's 16-row groups). Source addresses advance by a constant per K step.
#define NM_A_PER ((NM_BM * 8 + NM_THREADS - 1) / NM_THREADS)
#define NM_C_PER ((NM_BN * 2 + NM_THREADS - 1) / NM_THREADS)
    const unsigned char* aSrc[NM_A_PER];
    nm_u32 aDst[NM_A_PER];
    bool aLive[NM_A_PER];
#pragma unroll
    for (nm_u32 i = 0; i < NM_A_PER; i++)
    {
        nm_u32 idx = tid + i * NM_THREADS, r = idx >> 3, c = idx & 7;
        aLive[i] = idx < NM_BM * 8 && r < tileRows;
#ifdef NM_X_TOKEN
        aSrc[i] = p.x + (nm_u64)(p.scratch[1 + 3 * MAXTILES + rowOff + (aLive[i] ? r : 0)] / S) * NM_XRS + c * 16;
#else
        aSrc[i] = p.x + (nm_u64)(rowOff + (aLive[i] ? r : 0)) * NM_XRS + c * 16;
#endif
        aDst[i] = nm_swz(r, c);
    }
#if NM_Q4Z
    // Q4Z_G128: thread tid copies word tid % 8 of the K step's 32 code bytes for tile rows tid / 8 + i NM_THREADS / 8 (eight
    // threads per row read one 32-byte run), and rows tid + i NM_THREADS' d / z words. Tile row r is weight row n of matrix m as in
    // the MXFP4R form; the rows of a thread's copies are NM_Q_STEP apart in the same matrix, so one base address and the count of
    // rows below N (rows past N are not copied: their columns are never stored) describe them.
#define NM_Q_PER (NM_BN * 8 / NM_THREADS)
#define NM_H_PER ((NM_BN + NM_THREADS - 1) / NM_THREADS)
#if DUAL
#define NM_Q_STEP (NM_THREADS / 16)
#else
#define NM_Q_STEP (NM_THREADS / 8)
#endif
    auto rowOf = [&](nm_u32 r, nm_u32& n) -> const unsigned char* {
#if DUAL
        n = n0 + (r >> 4) * 8 + (r & 7);
        return ((r >> 3) & 1) ? wb2 : wb;
#else
        n = n0 + r;
        return wb;
#endif
    };
    const nm_u32 qWord = tid & 7;
    nm_u32 qN;
    const unsigned char* qMat = rowOf(tid >> 3, qN);
    const unsigned char* qSrc = qMat + (nm_u64)min(qN, (nm_u32)N - 1) * ROW_BYTES + 4 + qWord * 4;
    const nm_u32 qLive = qN < N ? min((nm_u32)NM_Q_PER, (N - qN + NM_Q_STEP - 1) / NM_Q_STEP) : 0u;
    const unsigned char* hSrc[NM_H_PER];
    bool hLive[NM_H_PER];
#pragma unroll
    for (nm_u32 i = 0; i < NM_H_PER; i++)
    {
        nm_u32 r = tid + i * NM_THREADS, n;
        const unsigned char* mat = rowOf(min(r, (nm_u32)NM_BN - 1), n);
        hLive[i] = r < NM_BN && n < N;
        hSrc[i] = mat + (nm_u64)min(n, (nm_u32)N - 1) * ROW_BYTES;
    }
#else
    const unsigned char* cSrc[NM_C_PER];
#pragma unroll
    for (nm_u32 i = 0; i < NM_C_PER; i++)
    {
        nm_u32 idx = min(tid + i * NM_THREADS, (nm_u32)NM_BN * 2 - 1), r = idx >> 1, b = idx & 1;
#if DUAL
        const unsigned char* m = ((r >> 3) & 1) ? wb2 : wb;
        nm_u32 n = min(n0 + (r >> 4) * 8 + (r & 7), (nm_u32)N - 1);
#else
        const unsigned char* m = wb;
        nm_u32 n = min(n0 + r, (nm_u32)N - 1);
#endif
        cSrc[i] = m + (nm_u64)(n >> 4) * 16 * ROW_BYTES + (nm_u64)(n & 15) * NM_CODE_BYTES + b * 16;
    }
    const bool sLive = tid < 2 * NM_MATS * (NM_BOUT / 16);
    const unsigned char* sSrc;
    {
        // Thread pairs take the two blocks of one scale row (one sector), stored side by side: [matrix][group][block].
        nm_u32 b = tid & 1u, q = (tid >> 1) % (NM_BOUT / 16), m = (tid >> 1) / (NM_BOUT / 16) % NM_MATS;
#if DUAL
        const unsigned char* mat = m ? wb2 : wb;
#else
        const unsigned char* mat = wb;
#endif
        nm_u32 gi = min(n0 / 16 + q, (nm_u32)N / 16 - 1);
        sSrc = mat + (nm_u64)gi * 16 * ROW_BYTES + 16 * NM_CODE_BYTES + b * 16;
    }
#endif

    auto load = [&](nm_u32 s, nm_u32 kb) {
        nm_u32 base = (nm_u32)__cvta_generic_to_shared(smem + s * NM_STAGE_BYTES);
#pragma unroll
        for (nm_u32 i = 0; i < NM_A_PER; i++)
        {
            if (aLive[i])
            {
                nm_cp16(base + aDst[i], aSrc[i] + kb * 128);
            }
        }
#if NM_Q4Z
        // K step kb: half kb % 2 of group kb / 2 (block bytes 4 + 32 (kb % 2) ..), the group's d / z word at its start.
        const nm_u32 group = (kb >> 1) * 68u, koff = group + (kb & 1u) * 32u;
        const nm_u32 hbase = (nm_u32)__cvta_generic_to_shared(smem + NM_STAGES * NM_STAGE_BYTES) + ((kb >> 1) & 1u) * (NM_BN * 4);
#pragma unroll
        for (nm_u32 i = 0; i < NM_Q_PER; i++)
        {
            if (i < qLive)
            {
                nm_u32 r = (tid >> 3) + i * (NM_THREADS / 8);
                nm_cp4w(base + NM_A_BYTES + nm_cpos(r, qWord >> 2) + (qWord & 3) * 4, qSrc + (nm_u64)i * NM_Q_STEP * ROW_BYTES + koff);
            }
        }
#pragma unroll
        for (nm_u32 i = 0; i < NM_H_PER; i++)
        {
            if (hLive[i] && (kb & 1u) == 0)
            {
                nm_cp4w(hbase + (tid + i * NM_THREADS) * 4, hSrc[i] + group);
            }
        }
#else
#pragma unroll
        for (nm_u32 i = 0; i < NM_C_PER; i++)
        {
            if ((NM_BN * 2) % NM_THREADS == 0 || tid + i * NM_THREADS < NM_BN * 2)
            {
                nm_u32 idx = tid + i * NM_THREADS;
                nm_cp16w(base + NM_A_BYTES + nm_cpos(idx >> 1, idx & 1), cSrc[i] + kb * 32);
            }
        }
        if (sLive)
        {
            nm_cp16w(base + NM_A_BYTES + NM_C_BYTES + tid * 16, sSrc + kb * 32);
        }
#endif
    };

    float acc[NM_FM][NM_FN][4];
#pragma unroll
    for (int i = 0; i < NM_FM; i++)
    {
#pragma unroll
        for (int j = 0; j < NM_FN; j++)
        {
#pragma unroll
            for (int e = 0; e < 4; e++)
            {
                acc[i][j][e] = 0.0f;
            }
        }
    }

#pragma unroll
    for (int s = 0; s < NM_STAGES - 1; s++)
    {
        if (s < (int)nk)
        {
            load(s, s);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    }

    const nm_u32 g = lane >> 2, c4 = lane & 3;
    // The thread's code bytes 2c, 2c + 1, 2c + 8, 2c + 9 of a 16-byte block (values 2c.. of both 16-value halves, the B fragment
    // layout of m16n8k16): words (c & 2) / 2 and 2 + (c & 2) / 2, byte pair c & 1 of each.
    const nm_u32 sel = (c4 & 1) ? 0x7632u : 0x5410u;
    const bool upper = (c4 & 2) != 0;
    // 16-row fragments of the warp that hold tile rows (a partial tile's MMAs past its rows are skipped).
    const int liveFrags = (int)min((nm_u32)NM_FM, (tileRows > wm * NM_TM ? tileRows - wm * NM_TM + 15 : 0) / 16);
    const nm_u32 smem0 = (nm_u32)__cvta_generic_to_shared(smem);

    // Unit j of the B fragments of 32-value block b of stage s (two 16-value chunks of 8 weight rows), decoded once for all the
    // warp's row fragments.
    // kb: the K step (Q4Z_G128: its group's slot of the d / z ring).
    auto decodeUnit = [&](nm_u32 s, nm_u32 kb, nm_u32 b, int j, nm_u32 (&bf)[NM_FN][4]) {
        const nm_u32 sc = smem0 + s * NM_STAGE_BYTES + NM_A_BYTES, ss = sc + NM_C_BYTES;
        nm_u32 row = wn * NM_TN + j * 8 + g;
        uint4 raw = nm_lds128(sc + nm_cpos(row, b));
        nm_u32 u = nm_prmt(upper ? raw.y : raw.x, upper ? raw.w : raw.z, sel);
#if NM_Q4Z
        // The row's d (low half) and z (high half): d in both halves, 1024 + z in both halves (exact: z is an integer code).
        nm_u32 d2, z2;
        nm_halves(nm_lds32(smem0 + NM_STAGES * NM_STAGE_BYTES + ((kb >> 1) & 1u) * (NM_BN * 4) + row * 4), d2, z2);
        const nm_u32 off = nm_hadd2(z2, 0x64006400u);
        // Code bytes 2c, 2c + 1 (and 2c + 8, 2c + 9) into the low bytes of the two halves; the low nibbles are the first 16-value
        // chunk, the high ones the second. Each nibble q becomes the half 1024 + q.
        nm_u32 t01 = nm_prmt(u, 0u, 0x4140u), t23 = nm_prmt(u, 0u, 0x4342u);
        bf[j][0] = nm_hmul2(nm_hsub2((t01 & 0x000F000Fu) | 0x64006400u, off), d2);
        bf[j][1] = nm_hmul2(nm_hsub2((t23 & 0x000F000Fu) | 0x64006400u, off), d2);
        bf[j][2] = nm_hmul2(nm_hsub2(((t01 >> 4) & 0x000F000Fu) | 0x64006400u, off), d2);
        bf[j][3] = nm_hmul2(nm_hsub2(((t23 >> 4) & 0x000F000Fu) | 0x64006400u, off), d2);
#else
#if DUAL
        nm_u32 f = row >> 3, m = f & 1, orow = (f >> 1) * 8 + g;
#else
        nm_u32 m = 0, orow = row;
#endif
        nm_u32 e8 = nm_lds8(ss + ((m * (NM_BOUT / 16) + orow / 16) * 2 + b) * 16 + orow % 16);
        nm_u32 s1, s2;
#if NM_TABLE
        nm_halves(sScale[e8], s1, s2);
#else
        nm_scale(e8, s1, s2);
#endif
        // Code bytes 2c, 2c + 1 (and 2c + 8, 2c + 9) into bytes 1 and 3, one per half; the low nibbles are the first 16-value chunk.
        nm_u32 x01 = nm_prmt(u, 0u, 0x1404u), x23 = nm_prmt(u, 0u, 0x3424u);
        bf[j][0] = nm_hmul2(nm_e2m1_lo(x01), s1);
        bf[j][1] = nm_hmul2(nm_e2m1_lo(x23), s1);
        bf[j][2] = nm_hmul2(nm_e2m1_hi(x01), s1);
        bf[j][3] = nm_hmul2(nm_e2m1_hi(x23), s1);
        // s2 is exactly 1 up to E8M0 127 (a factor of 1): the second multiplication only above, so the halves are those of the two
        // multiplications. The branch is uniform where a block's scales are (gpt-oss's are all below 128); the decode is most of a
        // decode-sized step's instructions, and the step runs at the power limit (RTX PRO 4500, 200 W, ~1.8 GHz).
        if (e8 > 127u)
        {
#pragma unroll
            for (int q = 0; q < 4; q++)
            {
                bf[j][q] = nm_hmul2(bf[j][q], s2);
            }
        }
#endif
    };
    auto decode = [&](nm_u32 s, nm_u32 kb, nm_u32 b, nm_u32 (&bf)[NM_FN][4]) {
#pragma unroll
        for (int j = 0; j < NM_FN; j++)
        {
            decodeUnit(s, kb, b, j, bf);
        }
    };
    // The MMAs of 32-value block b of stage s with its decoded B fragments for the warp's F live row fragments (F = 0: the decode
    // only).
    auto mmas = [&](auto f, nm_u32 s, nm_u32 b, const nm_u32 (&bf)[NM_FN][4], auto dec) {
        constexpr int F = decltype(f)::value;
        if constexpr (F > 0)
        {
            nm_mmas<F>(acc, smem0 + s * NM_STAGE_BYTES, wm * NM_TM, b, lane, bf, dec);
        }
        else
        {
#pragma unroll
            for (int j = 0; j < NM_FN; j++)
            {
                dec(j);
            }
        }
    };

    // Software pipeline: the copies wait for two stages ahead (stage kb + 1 is complete at step kb), so the decode of the next
    // block (block 1 of this stage, then block 0 of the next one) is issued before the MMAs of the current block and its shared
    // memory latency hides under them. One loop per live fragment count of the warp: a partial tile's fragments past its rows are
    // skipped (predicated-off MMAs still take the tensor pipe's time), and each count runs a tight loop of its own, which a switch
    // inside the loop did not (RTX PRO 4500, gpt-oss-20b decode routings, 32-row tiles: gate / up -1-2 %, down -2 %).
    auto mainLoop = [&](auto f) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(NM_STAGES - 3));
        __syncthreads();
        nm_u32 bf0[NM_FN][4], bf1[NM_FN][4];
        decode(0, 0, 0, bf0);
        for (nm_u32 kb = 0; kb < nk; kb++)
        {
            const nm_u32 cur = kb % NM_STAGES;
            mmas(f, cur, 0, bf0, [&](int j) { decodeUnit(cur, kb, 1, j, bf1); });
            // Stage kb + 1 complete (own copies, then every thread's) before its decode; the slot of stage kb - 1 is free for
            // the copies of stage kb + NM_STAGES - 1.
            asm volatile("cp.async.wait_group %0;\n" :: "n"(NM_STAGES - 3));
            __syncthreads();
            nm_u32 next = kb + NM_STAGES - 1;
            if (next < nk)
            {
                load(next % NM_STAGES, next);
            }
            asm volatile("cp.async.commit_group;\n" ::);
            const nm_u32 nextStage = (kb + 1) % NM_STAGES;
            const bool more = kb + 1 < nk;
            mmas(f, cur, 1, bf1, [&](int j) { if (more) { decodeUnit(nextStage, kb + 1, 0, j, bf0); } });
        }
    };
    switch (liveFrags)
    {
#define NM_CASE(F) case F: mainLoop(NmFrags<F>{}); break;
    NM_CASE(1)
#if NM_FM > 1
    NM_CASE(2)
#endif
#if NM_FM > 2
    NM_CASE(3)
    NM_CASE(4)
#endif
#if NM_FM > 4
    NM_CASE(5)
    NM_CASE(6)
    NM_CASE(7)
    NM_CASE(8)
#endif
#undef NM_CASE
    default:
        mainLoop(NmFrags<0>{});
        break;
    }
    asm volatile("cp.async.wait_group 0;\n" ::);

#pragma unroll
    for (int i = 0; i < NM_FM; i++)
    {
#pragma unroll
        for (int h = 0; h < 2; h++)
        {
            // Rows past the routing tile and columns past N compute with the tile's last row / the last column pair and store nothing:
            // predicated stores, no per-lane branch around the accumulator reads (nm_st2, #1636).
            nm_u32 t = wm * NM_TM + i * 16 + g + h * 8;
            const bool live = t < tileRows;
            t = live ? t : tileRows - 1;

            nm_u32 item = p.scratch[1 + 3 * MAXTILES + rowOff + t];
#ifdef NM_Y16
            float* yr = p.y + (nm_u64)(rowOff + t) * N;
            unsigned char* hr = p.y16 + (nm_u64)(rowOff + t) * N * 2;
#else
            float* yr = p.y + (nm_u64)item * N;
#endif
#ifdef X_RS
            // f16_range_inverse (common.slang): 0 marks an unscaled row, else the word is the inverse factor.
#ifdef NM_X_TOKEN
            nm_u32 word = *(const nm_u32*)(p.x + X_RS + (nm_u64)(item / S) * 4);
#else
            nm_u32 word = *(const nm_u32*)(p.x + X_RS + (nm_u64)(rowOff + t) * 4);
#endif
            float inv = word == 0u ? 1.0f : __uint_as_float(word);
#else
            float inv = 1.0f;
#endif
#if DUAL
#pragma unroll
            for (int j = 0; j < NM_FN; j += 2)
            {
                const nm_u32 nl = n0 + (wn * NM_TN) / 2 + (j / 2) * 8 + c4 * 2;
                const bool on = live && nl < N;
                const nm_u32 n = nl < N ? nl : N - 2;

                float v0 = NM_EPI2(acc[i][j][h * 2] * inv, acc[i][j + 1][h * 2] * inv, expert, n);
                float v1 = NM_EPI2(acc[i][j][h * 2 + 1] * inv, acc[i][j + 1][h * 2 + 1] * inv, expert, n + 1);
#ifdef NM_Y16
                nm_u32 h0 = nm_f2h(v0), h1 = nm_f2h(v1);
#ifdef NM_Y16_RS
                // Values the ranged row must scale: an infinity marks each, its f32 value goes to y, the row's word flags it.
                const bool ranged = fabsf(v0) >= 32768.0f || fabsf(v1) >= 32768.0f;
                h0 = fabsf(v0) >= 32768.0f ? 0x7C00u : h0;
                h1 = fabsf(v1) >= 32768.0f ? 0x7C00u : h1;
                nm_st2(yr + n, v0, v1, on && ranged);
                nm_stw1(p.y16 + NM_Y16_RS + (nm_u64)(rowOff + t) * 4, 1u, on && ranged);
#endif
                nm_stw1(hr + (nm_u64)n * 2, h0 | (h1 << 16), on);
                continue;
#endif
#else
#pragma unroll
            for (int j = 0; j < NM_FN; j++)
            {
                const nm_u32 nl = n0 + wn * NM_TN + j * 8 + c4 * 2;
                const bool on = live && nl < N;
                const nm_u32 n = nl < N ? nl : N - 2;

#ifdef NM_EPI1
                float v0 = NM_EPI1(acc[i][j][h * 2] * inv, expert, n, item / S, item % S);
                float v1 = NM_EPI1(acc[i][j][h * 2 + 1] * inv, expert, n + 1, item / S, item % S);
#else
                float v0 = acc[i][j][h * 2] * inv, v1 = acc[i][j][h * 2 + 1] * inv;
#endif
#endif
                nm_st2(yr + n, v0, v1, on);
            }
        }
    }
}
