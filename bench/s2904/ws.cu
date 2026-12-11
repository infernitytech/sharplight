// #2904: copy of src/Sharplight.Shaders/Kernels/gemm_q4z_moe_decode.cu (main 40df2001) with the warp-specialized form, for
// bench/s2768_moe (KERNEL_FILE=bench/s2904/ws.cu); docs/benchmarks/2904.md. It did not beat the kernel in the model, so it stays here:
//   Q4D_WS 1: a producer warp + Q4D_RT * Q4D_KS consumer warps, per consumer a ring of Q4D_STAGES slots (full / empty mbarriers);
//   Q4D_WSB 1 bulk copies (cp.async.bulk, complete_tx) per row and stage, 0 16-byte cp.async + cp.async.mbarrier.arrive.noinc;
//   Q4D_WSP 1 a persistent grid walking (routing tile, block tile) items; Q4D_MINB blocks per SM for __launch_bounds__;
//   Q4D_KSV n: a consumer over the whole K (Q4D_KS 1) sums n K ranges apart and adds them in ascending order (same bits as Q4D_KS n);
//   Q4D_WSF 1: two consumers per ring, one per weight fragment (DUAL: the w2 warp's sums reach the w warp through shared memory);
//   Q4D_WSN n: n producer warps, each serving its own rings;
//   Q4D_HI16 1 (also the default form): high nibbles as 1024 + 16 q and fma(., 1/16, -(64 + z)) (exact, same bits), masks in registers;
//   ablations: Q4D_WS_ABL (consumers skip the decode / MMAs: copies only), Q4D_WS_ABL2 (the producer copies nothing: compute only),
//   Q4D_WS_ABL3 (no producer and no waits: consumers alone), Q4D_ABL_NOX (no x loads).
// The lowering's A/B toggle SHARPLIGHT_Q4Z_MOE_DECODE_WS=1 of the measured build is in commit ab33b191e of branch issue-2904.
// Expert-grouped int4 decode GEMM written in CUDA C++ for the CUDA provider (#2768): the MatMulId of batched decode steps over Q4Z_G32
// expert stacks (AWQ / compressed-tensors int4, group 32 with zero points: rows of 20-byte blocks { f16 d; f16 z; u8 qs[16] }, value i of
// a block in the low nibble of qs[i % 16] for i < 16, the high one above; EXPERT_BYTES per expert), where each expert sees a few rows.
// At these sizes the product is bound by how fast the touched experts' weights stream from memory, so each routing tile reads its
// expert's rows once, as gemm_fp8_decode.cu's F8D_MOE form does for E4M3 experts (#2767); gemm_cm2 read them through 32-row tiles.
//
// Blocks: one routing tile of moe_route by blockIdx.y (moe.slang: [0] = tile count, [1 + 3 i ..] = tile i {expert, row offset, rows},
// [1 + 3 MAXTILES + o] = item at sorted position o; at most 8 Q4D_NT rows) and the block tiles of the expert's weight rows from blockIdx.x
// in steps of gridDim.x. A warp owns Q4D_RF fragments of 16 weight rows (DUAL: Q4D_RF / 2 of w and the same rows of w2, so that it
// holds both results of an output and stores NM_EPI2) over 1 / Q4D_KS of K; the Q4D_KS warps of one row tile add their sums through
// shared memory in a fixed order (ascending K ranges): each warp past the first writes its sums over its own ring, idle by then (#2894;
// a buffer beside the rings grew with Q4D_NT and halved the blocks per SM at 4 token fragments). A block runs Q4D_RT row tiles.
//
// Tile forms (#2894): with Q4D_NT > 2 (routing tiles of more than 16 rows), a block whose tile has at most 16 rows runs the 2-fragment
// form, the same code, registers and stores as Q4D_NT 2, and only wider tiles the Q4D_NT-fragment one. The x of the first Q4D_XNT token
// fragments is loaded a stage ahead into registers, that of the others at use (a 32-value block ahead), where only the live ones load.
// Qwen4-35B-A3B gate / up at 64 rows (bench/s2768_moe, docs/benchmarks/2894.md): 32-row tiles with Q4D_XNT 1 match 16-row ones where
// tiles hold at most 16 rows and save ~20 % where few experts take many rows (16 experts: 31.6 -> 25.0 us), but lose 2-5 % at serving
// routing, so the lowering keeps 16-row tiles (Q4D_NT 2).
//
// Weights: each warp copies its rows through a ring of Q4D_STAGES stages in its own part of the dynamic shared memory (16-byte
// cp.async of Q4D_SG whole blocks of each row per stage; no block barrier: each warp waits for its own copies). The lanes then read
// the words they need: lane (g, c) takes code word c (bytes 4 c..4 c + 3: values 4 c..4 c + 3 in the low nibbles, 16 + 4 c.. in the
// high ones) and the d / z word of rows g and g + 8 of each block. Rows are padded so that these reads hit 32 different banks.
// The decode is gemm_kq_native.cu's KQ_FMT 61 (and gemm_cm2's): (1024 + q) - (1024 + z) = q - z in f16 (exact for integer zero points),
// one rounding at * d, so each weight is the same f16 value there and here. The decoded weights are the A operand of m16n8k16 f16 MMAs
// with f32 accumulation (16 weight rows per fragment), the tile's activation rows the B operand (8 rows per token fragment).
//
// The product of a block does not depend on the order of its 32 values, so both operands use one permutation of K: per block the first
// MMA takes values 4 c + {0, 2} (k 2 c, 2 c + 1) and 4 c + {1, 3} (k 2 c + 8, 2 c + 9) of each lane c, the second the same + 16.
// The weight pairs are nibble masks of the code word ((w >> 8 h) & 0x000F000F, + 4 for the high values); the activation pairs are
// byte permutations of the lane's 8-byte loads of x.
//
// Activations x: f16 rows of K values (ActivationCode.F16), one per token (X_TOKEN 1: the gate / up form, row item / S) or per item,
// read through L1 (ld.global.ca, #2850): every warp of every block of a routing tile reads the tile's rows, so most loads hit the SM's
// L1 instead of L2 (Qwen4-35B-A3B at 64 rows, ~65 touched experts: gate / up 77.7 -> 69.7 us, down 44.1 -> 33.5 us). x is only read
// after the wait for the previous launch (griddepcontrol.wait makes its writes visible to this grid) and no line of x enters L1 before
// it. Q4D_XCG 1: through L2 only (ld.global.cg), as before #2850. X_RS: x is a row-ranged f16 copy whose scale words start at byte X_RS
// (common.slang, f16_range_scale); the store multiplies each row's sums by its inverse scale.
//
// Store: item rows of y (Y_STRIDE apart) through NM_EPI2(m0, m1, e, n) (DUAL) or NM_EPI1(m0, e, n, t, s) when defined (gemm_moe_native.cu's
// generated epilogues over NM_EPI_FIELDS), else the product. Each output sums its K blocks in a fixed order, so an item's row does not
// depend on the batch or its place in the routing.
//
// Compact experts (Q4D_FMT 161, #2903): rows of Q4Z_G32C's 148-byte blocks of 256 values { u8 qs[4][16]; f16 d[8]; u8 z[4]; u8 qs[4][16] }
// (WeightRepack.Q4zG32Compact: group i's codes at 16 i, + 20 from group 4, its scale d[i], its integer zero point in nibble i % 2 of z[i / 2]),
// 0.578 instead of 0.625 bytes per weight, so the weight stream, which bounds this GEMM, is 7.5 % shorter. A stage is Q4D_SG / 8 whole blocks
// (Q4D_SG 8 or 16): 148 or 296 bytes of each row, 4-byte aligned, copied as the 16-byte chunks that hold them (10 or up to 20, only chunks
// with bytes of the stage, so no copy leaves the buffer) at the row's slot; a lane reads its row's stage at the start's offset in its first
// chunk (the same for rows g and g + 8: 8 rows are a multiple of 16 bytes). The decode is the same: (1024 + q) - (1024 + z) with
// 1024 + z = 0x6400 + z as f16 (exact), one rounding at * d, so a compact expert's products equal the stored blocks' bit for bit.
//
// Specialization macros: K, N, Y_STRIDE, DUAL, EXPERT_BYTES, S, MAXTILES, X_TOKEN, X_RS, Q4D_XCG, Q4D_FMT (61, 161), Q4D_NT (token fragments), Q4D_XNT,
// Q4D_RF, Q4D_KS, Q4D_RT, Q4D_SG (blocks per stage: 4, 8 or 16), Q4D_STAGES, NM_EPI2 / NM_EPI1 / NM_EPI_FIELDS. Requires K % 128 == 0,
// (K / 32 / Q4D_KS) % Q4D_SG == 0 and N % Q4D_TILE_ROWS == 0. Grid: x = column tile groups (at most the block tiles), y = routing tiles
// (blocks past the tile count return). Dynamic shared memory: Q4D_DYN_BYTES.
#ifndef DUAL
#define DUAL 0
#endif
#ifndef X_TOKEN
#define X_TOKEN 0
#endif
#ifndef Q4D_NT
#define Q4D_NT 2
#endif
#ifndef Q4D_XNT
#define Q4D_XNT (Q4D_NT < 2 ? Q4D_NT : 2)
#endif
// Register buffers of x per block (at least one; unused without Q4D_XNT).
#define Q4D_XB (Q4D_XNT > 0 ? Q4D_XNT : 1)
#ifndef Q4D_XCG
#define Q4D_XCG 0
#endif
#ifndef Q4D_RF
#define Q4D_RF 2
#endif
#ifndef Q4D_KS
#define Q4D_KS 1
#endif
#ifndef Q4D_RT
#define Q4D_RT 4
#endif
#ifndef Q4D_SG
#define Q4D_SG 4
#endif
#ifndef Q4D_STAGES
#define Q4D_STAGES 2
#endif
#ifndef Q4D_FMT
#define Q4D_FMT 61
#endif
#define Q4D_C (Q4D_FMT == 161)
#if Q4D_FMT != 61 && Q4D_FMT != 161
#error "gemm_q4z_moe_decode: Q4D_FMT must be 61 (Q4Z_G32) or 161 (Q4Z_G32C)"
#endif
// Warp specialization (#2904): Q4D_WS 1 adds a producer warp that copies every consumer warp's stages into its ring (mbarrier completion),
// so that the copies never wait for decode / MMA; Q4D_WSB 1: one bulk copy per row and stage (cp.async.bulk, complete_tx), else 16-byte
// cp.async with cp.async.mbarrier.arrive; Q4D_WSP 1: a persistent grid walking (routing tile, block tile) items with gridDim.x stride.
#ifndef Q4D_WS
#define Q4D_WS 0
#endif
#ifndef Q4D_WSB
#define Q4D_WSB 1
#endif
#ifndef Q4D_WSP
#define Q4D_WSP 0
#endif
// Q4D_KSV (Q4D_WS): K ranges a consumer warp sums apart and then adds in ascending order, so that a warp over the whole K (Q4D_KS 1,
// Q4D_KSV 2) gives the same bits as the K split over Q4D_KSV warps (Q4D_KS 2) of the other form.
#ifndef Q4D_KSV
#define Q4D_KSV 1
#endif
// Q4D_WSF (Q4D_WS, Q4D_KS 1, Q4D_RF 2): two consumer warps per ring, one per weight fragment (DUAL: the rows of w and of w2, the pair's
// sums meet in shared memory for the store), so that twice the warps decode with the same rings.
#ifndef Q4D_WSF
#define Q4D_WSF 0
#endif
// Q4D_WSN (Q4D_WS): producer warps; producer i serves rings i, i + Q4D_WSN, .. (each waits for its own rings' slots only).
#ifndef Q4D_WSN
#define Q4D_WSN 1
#endif
#if Q4D_WSF && (!Q4D_WS || Q4D_KS != 1 || Q4D_RF != 2)
#error "gemm_q4z_moe_decode: Q4D_WSF needs Q4D_WS, Q4D_KS 1 and Q4D_RF 2"
#endif
#if Q4D_KSV > 1 && (!Q4D_WS || (K / 32 / Q4D_KS / Q4D_SG) % Q4D_KSV != 0)
#error "gemm_q4z_moe_decode: Q4D_KSV needs Q4D_WS and whole stages per range"
#endif
// Compact rows: the chunk two stages share (a stage's start inside a chunk) copied once (Q4D_CSHARE 1, see the loop), so a row's stages
// copy its RB / 16 chunks (+ one per tile and K range), not 10 per 148 bytes. Not with Q4D_WS (the slot it would copy into is the producer's).
#ifndef Q4D_CSHARE
#define Q4D_CSHARE (Q4D_C && Q4D_STAGES >= 2 && !Q4D_WS)
#endif
#if Q4D_CSHARE && (!Q4D_C || Q4D_STAGES < 2)
#error "gemm_q4z_moe_decode: Q4D_CSHARE needs compact experts and at least 2 stages"
#endif
#if Q4D_C && Q4D_SG != 8 && Q4D_SG != 16
#error "gemm_q4z_moe_decode: compact experts stage whole 256-value blocks (Q4D_SG 8 or 16)"
#endif
#if DUAL && (Q4D_RF % 2) != 0
#error "gemm_q4z_moe_decode: DUAL needs an even Q4D_RF"
#endif
#if Q4D_SG != 4 && Q4D_SG != 8 && Q4D_SG != 16
#error "gemm_q4z_moe_decode: Q4D_SG must be 4, 8 or 16"
#endif
#if Q4D_STAGES < 1
#error "gemm_q4z_moe_decode: Q4D_STAGES must be at least 1"
#endif
#if K % 128 != 0 || (K / 32 / Q4D_KS) % Q4D_SG != 0
#error "gemm_q4z_moe_decode: K must split into Q4D_KS ranges of whole Q4D_SG-block stages"
#endif
#define Q4D_THREADS ((Q4D_RT * Q4D_KS * (1 + Q4D_WSF) + Q4D_WS * Q4D_WSN) * 32)
// Bytes of a weight row, of a row's stage, the byte offset of 32-value block b in a row (b a multiple of Q4D_SG), 32-value blocks of a
// warp's K range and its stages.
#if Q4D_C
#define Q4D_RB ((unsigned long long)K / 256 * 148)
#define Q4D_STB (Q4D_SG / 8 * 148)
#define Q4D_BOFF(b) ((q4d_u64)(b) / 8 * 148)
#else
#define Q4D_RB ((unsigned long long)K / 32 * 20)
#define Q4D_STB (Q4D_SG * 20)
#define Q4D_BOFF(b) ((q4d_u64)(b) * 20)
#endif
#define Q4D_NB (K / 32 / Q4D_KS)
#define Q4D_NST (Q4D_NB / Q4D_SG)
#if DUAL
#define Q4D_OUT_FRAGS (Q4D_RF / 2)
#else
#define Q4D_OUT_FRAGS Q4D_RF
#endif
// Outputs (weight rows of w) per warp and per block tile.
#define Q4D_ROWS (16 * Q4D_OUT_FRAGS)
#define Q4D_TILE_ROWS (Q4D_ROWS * Q4D_RT)
#define Q4D_TILES (N / Q4D_TILE_ROWS)
#if N % Q4D_TILE_ROWS != 0
#error "gemm_q4z_moe_decode: N must be whole block tiles"
#endif
// Shared row stride of a stage in 4-byte words: 5 Q4D_SG words of blocks, padded to 20 or 12 (mod 32), so that the lanes' reads of
// one instruction (rows g = 0..7 at word offsets + c) fall on 32 different banks; 16-byte aligned for the copies.
#if Q4D_SG == 4
#define Q4D_SRW 20
#elif Q4D_SG == 8
#define Q4D_SRW 44
#else
#define Q4D_SRW 84
#endif
#define Q4D_SRS (Q4D_SRW * 4)
#define Q4D_STAGE_BYTES (Q4D_RF * 16 * Q4D_SRS)
#define Q4D_WARP_BYTES (Q4D_STAGES * Q4D_STAGE_BYTES)
#define Q4D_DYN_BYTES (Q4D_RT * Q4D_KS * Q4D_WARP_BYTES)
// The K split's partial sums: one slot of Q4D_RF * Q4D_NT * 4 accumulators of 32 lanes per warp past the first of a row tile, written
// over that warp's own ring, idle once its last stage is read (#2894: a static buffer beside the rings grows with Q4D_NT, 16 KB at 8 token
// fragments, and halved the blocks per SM), or a static buffer where the ring is smaller.
#define Q4D_RED_BYTES (Q4D_RF * Q4D_NT * 4 * 32 * 4)
#if Q4D_KS > 1 && Q4D_WARP_BYTES >= Q4D_RED_BYTES && !Q4D_WS
#define Q4D_RED_RING 1
#define Q4D_RED_SLOT(rt, q) ((rt) * Q4D_KS + (q))
#define Q4D_RED_STRIDE (Q4D_WARP_BYTES / 4 / 32)
#else
#define Q4D_RED_RING 0
#define Q4D_RED_SLOT(rt, q) ((rt) * (Q4D_KS - 1) + (q))
#define Q4D_RED_STRIDE (Q4D_RF * Q4D_NT * 4)
#endif
// 16-byte chunks of one row's stage (compact: the chunks around a 4-byte aligned stage, at most 12 bytes into its first one).
#if Q4D_C
#define Q4D_CH ((Q4D_STB + 12 + 15) / 16)
#else
#define Q4D_CH (Q4D_STB / 16)
#endif
// Every one of the Q4D_CH chunks holds bytes of the stage whatever its offset (Q4D_SG 8: 148 bytes from offset 0 reach chunk 9).
#define Q4D_CFULL (Q4D_C && (Q4D_CH - 1) * 16 < Q4D_STB)
#if Q4D_CH * 16 > Q4D_SRS
#error "gemm_q4z_moe_decode: a row's stage does not fit its shared row"
#endif

typedef unsigned char q4d_u8;
typedef unsigned int q4d_u32;
typedef unsigned long long q4d_u64;

struct Q4dParams
{
    const q4d_u8* x;
    const q4d_u8* w;
#if DUAL
    const q4d_u8* w2;
#endif
    const q4d_u32* scratch;
    float* y;
#if defined(NM_EPI_FIELDS)
    NM_EPI_FIELDS
#endif
    q4d_u32 T;
};

// Predicated global store (live: store, else nothing; no per-lane branch for ptxas to sink the last mma.sync into, gemm_fp8_decode.cu's
// f8d_st1 and docs/notes/cuda.md).
static __device__ __forceinline__ void q4d_st1(float* a, float v, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q st.global.f32 [%0], %1;\n}\n" :: "l"(a), "f"(v), "r"((q4d_u32)live) : "memory");
}

// An activation load (8 bytes: 4 f16 values), through L1 (Q4D_XCG: L2 only; see the header).
static __device__ __forceinline__ uint2 q4d_ldx(const q4d_u8* p)
{
#if Q4D_XCG
    return __ldcg((const uint2*)p);
#else
    return __ldca((const uint2*)p);
#endif
}

static __device__ __forceinline__ void q4d_mma(float* c, q4d_u32 a0, q4d_u32 a1, q4d_u32 a2, q4d_u32 a3, q4d_u32 b0, q4d_u32 b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Waits for the launch this one depends on (its completion and memory); a no-op without a programmatic dependency.
static __device__ __forceinline__ void q4d_wait_previous()
{
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

// A 16-byte copy of weights into the warp's ring, through L2 only (cp.async.cg).
static __device__ __forceinline__ void q4d_cp16(void* dst, const q4d_u8* src)
{
    const q4d_u32 d = (q4d_u32)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src) : "memory");
}

static __device__ __forceinline__ void q4d_cp_commit()
{
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

// Waits until at most Pending of this thread's copy groups are in flight.
template <int Pending>
static __device__ __forceinline__ void q4d_cp_wait()
{
    asm volatile("cp.async.wait_group %0;\n" :: "n"(Pending) : "memory");
}

#ifndef Q4D_HI16
#define Q4D_HI16 1
#endif
static __device__ __forceinline__ q4d_u32 q4d_fma2(q4d_u32 a, q4d_u32 b, q4d_u32 c)
{
    q4d_u32 r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// (1024 + codes) - bias as f16 pairs (codes: nibbles at bits 0 and 16), gemm_kq_native.cu's kq_codes.
static __device__ __forceinline__ q4d_u32 q4d_codes(q4d_u32 v, q4d_u32 bias)
{
    q4d_u32 r;
    asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(v | 0x64006400u), "r"(bias));
    return r;
}

static __device__ __forceinline__ q4d_u32 q4d_mul2(q4d_u32 a, q4d_u32 b)
{
    q4d_u32 r;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

// Both halves set to f, round to nearest.
static __device__ __forceinline__ q4d_u32 q4d_splat(float f)
{
    q4d_u32 r;
    asm("cvt.rn.f16x2.f32 %0, %1, %1;\n" : "=r"(r) : "f"(f));
    return r;
}

// The weight pairs of code word w (values 4 c + {0, 2}, 4 c + {1, 3}, then the same + 16) as (q - z) * d: z2 = 1024 + z in both halves,
// d2 = d in both. q - z is exact in f16 ((1024 + q) - (1024 + z)), so each pair is rounded once, at * d. Q4D_HI16 (#2904): the high
// nibbles stay in place as 1024 + 16 q (Marlin's form) and fma(1024 + 16 q, 1 / 16, -(64 + z)) = q - z, exact as well (every term and the
// result are integers below 2^11), so the products are the same bits with one shift per word instead of three.
// A nibble mask as a value ptxas cannot fold (plus %dynamic_smem_size >> 31, which is 0), so that it stays in a register: as a constant
// ptxas rematerializes it with a MOV before every LOP3 that also takes 0x64006400 (172 MOVs in a stage of 1,135 instructions, #2904).
static __device__ __forceinline__ q4d_u32 q4d_mask(q4d_u32 m)
{
    q4d_u32 d;
    asm("mov.u32 %0, %%dynamic_smem_size;\n" : "=r"(d));
    return m + (d >> 31);
}

static __device__ __forceinline__ void q4d_pairs(q4d_u32 w, q4d_u32 z2, q4d_u32 d2, q4d_u32* out)
{
    const q4d_u32 loMask = q4d_mask(0x000F000Fu), hiMask = q4d_mask(0x00F000F0u);
    const q4d_u32 w8 = w >> 8;
    out[0] = q4d_mul2(q4d_codes(w & loMask, z2), d2);
    out[1] = q4d_mul2(q4d_codes(w8 & loMask, z2), d2);
#if Q4D_HI16
    // -(64 + z) = 960 - (1024 + z), exact.
    q4d_u32 nz;
    asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(nz) : "r"(0x63806380u), "r"(z2));
    out[2] = q4d_mul2(q4d_fma2((w & hiMask) | 0x64006400u, 0x2C002C00u, nz), d2);
    out[3] = q4d_mul2(q4d_fma2((w8 & hiMask) | 0x64006400u, 0x2C002C00u, nz), d2);
#else
    out[2] = q4d_mul2(q4d_codes((w >> 4) & 0x000F000Fu, z2), d2);
    out[3] = q4d_mul2(q4d_codes((w >> 12) & 0x000F000Fu, z2), d2);
#endif
}

// The decoded weight pairs of one block row from its d / z word and code word: [0] values 4 c + {0, 2}, [1] 4 c + {1, 3}, [2] and [3]
// the same + 16.
static __device__ __forceinline__ void q4d_decode(q4d_u32 dz, q4d_u32 w, q4d_u32* out)
{
    const q4d_u32 d2 = __byte_perm(dz, 0, 0x1010);
    float z;
    asm("cvt.f32.f16 %0, %1;\n" : "=f"(z) : "h"((unsigned short)(dz >> 16)));
    const q4d_u32 z2 = q4d_splat(z + 1024.0f);
    q4d_pairs(w, z2, d2, out);
}

// The same from a compact block row (Q4D_C): dw the row's four words of f16 scales d[8] (bytes 64..79 of its 148-byte block), zw its word
// of zero-point nibbles z[4] (bytes 80..83), gi the group, w its code word. 1024 + z in f16 is 0x6400 + z (exact for z < 1024), the
// stored form's cvt.rn of its f16 zero point + 1024.
static __device__ __forceinline__ void q4d_decode_c(const q4d_u32 (&dw)[4], q4d_u32 zw, int gi, q4d_u32 w, q4d_u32* out)
{
    const q4d_u32 d2 = __byte_perm(dw[gi / 2], 0, (gi & 1) ? 0x3232 : 0x1010);
    const q4d_u32 z = (zw >> (4 * gi)) & 0xFu;
    const q4d_u32 z2 = 0x64006400u | (z * 0x00010001u);
    q4d_pairs(w, z2, d2, out);
}

// One ring stage of a warp with NTL token fragments: per 32-value block b of the stage, the token fragments' B pairs of x (values
// 4 c + {0, 2} / {1, 3}, then the same + 16; fragments below Q4D_XNT from cur[b], loaded a stage ahead, the others at use from xs: the
// rows at this stage's first block), each weight fragment's decoded rows g and g + 8 (ring slot buf; compact: the stage at byte off[f] of
// the fragment's rows) and their MMAs into acc for the live token fragments (the first always; dead ones load and multiply nothing).
// The words a lane reads of a ring stage slot (h 0: row g, 1: row g + 8 of fragment f; stage block b).
struct q4d_slot_words
{
    const q4d_u8* buf;
    const q4d_u32 (&off)[Q4D_RF];
    q4d_u32 g, c;

    __device__ __forceinline__ const q4d_u8* row(int f, int h) const
    {
        return buf + (f * 16 + g + 8 * h) * Q4D_SRS + off[f];
    }
#if Q4D_C
    // Block b's code word, the scale words (i 0..3) and the zero-point word of 256-value block a.
    __device__ __forceinline__ q4d_u32 code(int f, int b, int h) const
    {
        const int gi = b % 8;
        return *(const q4d_u32*)(row(f, h) + b / 8 * 148 + 16 * gi + (gi >= 4 ? 20 : 0) + 4 * c);
    }
    __device__ __forceinline__ q4d_u32 scale(int f, int a, int h, int i) const
    {
        return *(const q4d_u32*)(row(f, h) + a * 148 + 64 + 4 * i);
    }
    __device__ __forceinline__ q4d_u32 zero(int f, int a, int h) const
    {
        return *(const q4d_u32*)(row(f, h) + a * 148 + 80);
    }
#else
    // Block b's code word and d / z word.
    __device__ __forceinline__ q4d_u32 code(int f, int b, int h) const
    {
        return *(const q4d_u32*)(row(f, h) + b * 20 + 4 + 4 * c);
    }
    __device__ __forceinline__ q4d_u32 dz(int f, int b, int h) const
    {
        return *(const q4d_u32*)(row(f, h) + b * 20);
    }
#endif
};

template <int NTL, typename Words, int FR = Q4D_RF>
static __device__ __forceinline__ void q4d_stage(float (&acc)[FR][NTL][4], const Words& words, const uint2 (&cur)[Q4D_SG][Q4D_XB][2],
    const q4d_u8* const (&xs)[Q4D_NT], q4d_u32 liveFragments)
{
    // The at-use fragments' x of block b + 1, loaded while block b computes.
    uint2 ahead[2][NTL][2];
    auto atUse = [&](int b) {
#pragma unroll
        for (int j = Q4D_XNT; j < NTL; j++)
        {
            ahead[b & 1][j][0] = ahead[b & 1][j][1] = make_uint2(0, 0);
#ifndef Q4D_ABL_NOX
            if (j < liveFragments)
            {
                ahead[b & 1][j][0] = q4d_ldx(xs[j] + b * 64);
                ahead[b & 1][j][1] = q4d_ldx(xs[j] + b * 64 + 32);
            }
#else
            ahead[b & 1][j][0] = make_uint2((q4d_u32)(size_t)xs[j], b);
#endif
        }
    };
    atUse(0);
#if Q4D_C
    q4d_u32 dlo[FR][4], dhi[FR][4], zlo[FR], zhi[FR];
#endif
#pragma unroll
    for (int b = 0; b < Q4D_SG; b++)
    {
        if (b + 1 < Q4D_SG)
        {
            atUse(b + 1);
        }
        q4d_u32 xb[NTL][4];
#pragma unroll
        for (int j = 0; j < NTL; j++)
        {
            uint2 v0, v1;
            if (j < Q4D_XNT)
            {
                v0 = cur[b][j < Q4D_XNT ? j : 0][0];
                v1 = cur[b][j < Q4D_XNT ? j : 0][1];
            }
            else
            {
                v0 = ahead[b & 1][j][0];
                v1 = ahead[b & 1][j][1];
            }
            xb[j][0] = __byte_perm(v0.x, v0.y, 0x5410);
            xb[j][1] = __byte_perm(v0.x, v0.y, 0x7632);
            xb[j][2] = __byte_perm(v1.x, v1.y, 0x5410);
            xb[j][3] = __byte_perm(v1.x, v1.y, 0x7632);
        }
#pragma unroll
        for (int f = 0; f < FR; f++)
        {
            q4d_u32 lo[4], hi[4];
#if Q4D_C
            const int gi = b % 8;
            if (gi == 0)
            {
                // The scales and zero points of the 256-value block, once for its 8 groups.
#pragma unroll
                for (int i = 0; i < 4; i++)
                {
                    dlo[f][i] = words.scale(f, b / 8, 0, i);
                    dhi[f][i] = words.scale(f, b / 8, 1, i);
                }
                zlo[f] = words.zero(f, b / 8, 0);
                zhi[f] = words.zero(f, b / 8, 1);
            }
            q4d_decode_c(dlo[f], zlo[f], gi, words.code(f, b, 0), lo);
            q4d_decode_c(dhi[f], zhi[f], gi, words.code(f, b, 1), hi);
#else
            q4d_decode(words.dz(f, b, 0), words.code(f, b, 0), lo);
            q4d_decode(words.dz(f, b, 1), words.code(f, b, 1), hi);
#endif
#pragma unroll
            for (int j = 0; j < NTL; j++)
            {
                if (j > 0 && j >= liveFragments)
                {
                    continue;
                }
                q4d_mma(acc[f][j], lo[0], hi[0], lo[1], hi[1], xb[j][0], xb[j][1]);
                q4d_mma(acc[f][j], lo[2], hi[2], lo[3], hi[3], xb[j][2], xb[j][3]);
            }
        }
    }
}

// Synchronizes the Q4D_KS warps of row tile rt (the K split's partial sums): the whole block, or with Q4D_WS (where the producer warp
// does not take part) named barrier 1 + rt of the row tile's warps.
// Named barrier 1 + rt of Threads threads, as an immediate id (a register id makes ptxas reserve all 16 barriers, which caps the blocks
// per SM at one).
template <int Threads, int I = 0>
static __device__ __forceinline__ void q4d_named_sync(q4d_u32 rt)
{
    if (rt == I)
    {
        asm volatile("bar.sync %0, %1;\n" :: "n"(1 + I), "n"(Threads) : "memory");
    }
    if constexpr (I + 1 < Q4D_RT)
    {
        q4d_named_sync<Threads, I + 1>(rt);
    }
}

static __device__ __forceinline__ void q4d_split_sync(q4d_u32 rt)
{
#if Q4D_WS
    q4d_named_sync<Q4D_KS * 32>(rt);
#else
    __syncthreads();
#endif
}

// The end of a block tile (NTL token fragments): the K split's partial sums of the row tile (rt, ks) through red ((Q4D_KS - 1) slots of 32 lanes' accumulators
// per row tile), then the row tile's first warp stores its outputs (weight rows n0..) of the routing tile's rows: items[j][u] is the item
// at tile row 8 j + 2 c + u (rows past the tile: any item; they store nothing).
template <int NTL>
static __device__ __forceinline__ void q4d_finish(const Q4dParams& p, float (&acc)[Q4D_RF][NTL][4], float* red, q4d_u32 rt, q4d_u32 ks,
    q4d_u32 lane, q4d_u32 g, q4d_u32 c, q4d_u32 n0, q4d_u32 expert, q4d_u32 tileRows, const q4d_u32 (&items)[NTL][2])
{
#if Q4D_KS > 1
    // The K split's partial sums, added in ascending K order by the row tile's first warp.
    if (ks > 0)
    {
#pragma unroll
        for (int f = 0; f < Q4D_RF; f++)
        {
#pragma unroll
            for (int j = 0; j < NTL; j++)
            {
#pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    red[(Q4D_RED_SLOT(rt, ks - 1) * Q4D_RED_STRIDE + (f * NTL + j) * 4 + e) * 32 + lane] = acc[f][j][e];
                }
            }
        }
    }
    q4d_split_sync(rt);
    if (ks == 0)
    {
#pragma unroll
        for (int q = 0; q < Q4D_KS - 1; q++)
        {
#pragma unroll
            for (int f = 0; f < Q4D_RF; f++)
            {
#pragma unroll
                for (int j = 0; j < NTL; j++)
                {
#pragma unroll
                    for (int e = 0; e < 4; e++)
                    {
                        acc[f][j][e] += red[(Q4D_RED_SLOT(rt, q) * Q4D_RED_STRIDE + (f * NTL + j) * 4 + e) * 32 + lane];
                    }
                }
            }
        }
    }
#endif

    // Lane outputs per fragment f, token fragment j: (row g, tokens 2 c, 2 c + 1) and (row g + 8, the same tokens). The tile's rows
    // store into their items' rows; rows past the tile store nothing (predicated).
    if (ks == 0)
    {
#pragma unroll
        for (int j = 0; j < NTL; j++)
        {
#pragma unroll
            for (int u = 0; u < 2; u++)
            {
                const q4d_u32 t = j * 8 + 2 * c + u;
                const bool live = t < tileRows;
                const q4d_u32 item = items[j][u];
                float* y = p.y + (q4d_u64)item * Y_STRIDE;
#ifdef X_RS
                const q4d_u32 scaleWord = __ldcg((const q4d_u32*)(p.x + X_RS) + (X_TOKEN ? item / S : item));
                const float rowInverse = scaleWord == 0 ? 1.0f : __uint_as_float(scaleWord);
#else
                const float rowInverse = 1.0f;
#endif
#pragma unroll
                for (int f = 0; f < Q4D_OUT_FRAGS; f++)
                {
#pragma unroll
                    for (int h = 0; h < 2; h++)
                    {
                        const q4d_u32 n = n0 + f * 16 + g + h * 8;
                        const float m0 = acc[f][j][2 * h + u] * rowInverse;
#if DUAL
                        const float m1 = acc[f + Q4D_OUT_FRAGS][j][2 * h + u] * rowInverse;
                        q4d_st1(y + n, NM_EPI2(m0, m1, expert, n), live);
#elif defined(NM_EPI1)
                        q4d_st1(y + n, NM_EPI1(m0, expert, n, item / S, item % S), live);
#else
                        q4d_st1(y + n, m0, live);
#endif
                    }
                }
            }
        }
    }
}

// A compile-time token fragment count (the kernel's tile forms).
template <int W>
struct q4d_width
{
    static constexpr int value = W;
};

#if !Q4D_WS
extern "C" __global__ void __launch_bounds__(Q4D_THREADS) gemm_q4z_moe_decode(Q4dParams p)
{
    const q4d_u32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const q4d_u32 rt = warp / Q4D_KS, ks = warp % Q4D_KS;
    const q4d_u32 g = lane >> 2, c = lane & 3;
    const q4d_u32 b0 = ks * Q4D_NB;

    // The routing tile (written by moe_route, the launch before): its expert, its first sorted position and its rows, read through L2
    // only after the wait for that launch.
    q4d_wait_previous();
    if (blockIdx.y >= __ldcg(p.scratch))
    {
        return;
    }

    const q4d_u32 expert = __ldcg(p.scratch + 1 + 3 * blockIdx.y), tileRows = __ldcg(p.scratch + 3 + 3 * blockIdx.y);
    const q4d_u32* const tileItems = p.scratch + 1 + 3 * MAXTILES + __ldcg(p.scratch + 2 + 3 * blockIdx.y);
    // The item at row t of the tile (rows past it: the last one's), and the row of x it reads.
    auto itemAt = [&](q4d_u32 t) { return __ldcg(tileItems + min(t, tileRows - 1)); };
    auto xRow = [&](q4d_u32 t) { return X_TOKEN ? itemAt(t) / S : itemAt(t); };
    // Token fragments holding rows of the tile (the others run no MMAs).
    const q4d_u32 liveFragments = (tileRows + 7) / 8;
    const q4d_u8* const wExpert = p.w + (q4d_u64)expert * EXPERT_BYTES;
#if DUAL
    const q4d_u8* const w2Expert = p.w2 + (q4d_u64)expert * EXPERT_BYTES;
#endif

    // Lane (g, c)'s activations: row g + 8 j of the tile, values 4 c.. of each block.
    const q4d_u8* xc[Q4D_NT];
#pragma unroll
    for (int j = 0; j < Q4D_NT; j++)
    {
        xc[j] = p.x + (q4d_u64)xRow(g + j * 8) * (2ull * K) + c * 8;
    }

    extern __shared__ __align__(16) q4d_u8 q4d_ring[];
    q4d_u8* const ring = q4d_ring + warp * Q4D_WARP_BYTES;
    // Row 0 of each fragment of the warp's current block tile.
    const q4d_u8* wr[Q4D_RF];
    q4d_u32 nw = 0;
    auto rows = [&](q4d_u32 tile) {
        const q4d_u32 n0 = (tile * Q4D_RT + rt) * Q4D_ROWS;
        nw = n0;
#pragma unroll
        for (int f = 0; f < Q4D_RF; f++)
        {
#if DUAL
            const q4d_u8* w = f < Q4D_OUT_FRAGS ? wExpert : w2Expert;
            const q4d_u32 n = n0 + (f % Q4D_OUT_FRAGS) * 16;
#else
            const q4d_u8* w = wExpert;
            const q4d_u32 n = n0 + f * 16;
#endif
            wr[f] = w + (q4d_u64)n * Q4D_RB + Q4D_BOFF(b0);
        }
    };
    // Stage st's copies (blocks b0 + Q4D_SG st ...) into ring slot st % Q4D_STAGES, one commit group (empty past the range, so that the
    // wait counts stay uniform). Chunk i of the stage: row i / Q4D_CH of the warp, 16 bytes at 16 (i % Q4D_CH).
    auto issue = [&](q4d_u32 stage) {
        if (stage < Q4D_NST)
        {
            q4d_u8* buf = ring + (stage % Q4D_STAGES) * Q4D_STAGE_BYTES;
#pragma unroll
            for (q4d_u32 i = lane; i < Q4D_RF * 16 * Q4D_CH; i += 32)
            {
                const q4d_u32 r = i / Q4D_CH, ch = i % Q4D_CH, f = r / 16;
                const q4d_u8* src = wr[f] + (q4d_u64)(r % 16) * Q4D_RB + (q4d_u64)stage * Q4D_STB;
#if Q4D_C
                // The chunks holding the stage's bytes, from the one its start lies in (Q4D_CSHARE: from the next one where the start lies
                // inside a chunk, which the previous stage holds and the warp copies over in shared memory).
                const q4d_u32 o = (q4d_u32)(size_t)src & 15u;
                if ((Q4D_CFULL || ch * 16 < o + Q4D_STB) && (!Q4D_CSHARE || ch > 0 || stage == 0 || o == 0))
                {
                    q4d_cp16(buf + r * Q4D_SRS + ch * 16, src - o + ch * 16);
                }
#else
                q4d_cp16(buf + r * Q4D_SRS + ch * 16, src + ch * 16);
#endif
            }
        }
        q4d_cp_commit();
    };
    // The activations of one stage: per block and token fragment, values 4 c.. and 16 + 4 c.. as two 8-byte loads.
    auto loadX = [&](uint2 (&xs)[Q4D_SG][Q4D_XB][2], q4d_u32 stage) {
#pragma unroll
        for (int b = 0; b < Q4D_SG; b++)
        {
#pragma unroll
            for (int j = 0; j < Q4D_XNT; j++)
            {
                const q4d_u8* px = xc[j] + (q4d_u64)(b0 + stage * Q4D_SG + b) * 64;
                xs[b][j][0] = q4d_ldx(px);
                xs[b][j][1] = q4d_ldx(px + 32);
            }
        }
    };

#if Q4D_RED_RING
    // Slot (rt, q) is the ring of warp rt * Q4D_KS + q + 1.
    float* const red = (float*)(q4d_ring + Q4D_WARP_BYTES);
#elif Q4D_KS > 1
    __shared__ float red[Q4D_RT * (Q4D_KS - 1) * Q4D_RF * Q4D_NT * 4 * 32];
#else
    float* const red = nullptr;
#endif
    // The block's tiles with NTL token fragments: 2 for tiles of up to 16 rows (as with Q4D_NT 2), all Q4D_NT for wider ones, so that the
    // common single-fragment tiles keep the narrow form's registers, accumulators and stores (#2894: +10 % at 64 rows otherwise).
    auto run = [&](auto width) {
        constexpr int NTL = decltype(width)::value;
        float acc[Q4D_RF][NTL][4];
        uint2 cur[Q4D_SG][Q4D_XB][2], next[Q4D_SG][Q4D_XB][2];
        for (q4d_u32 tile = blockIdx.x; tile < Q4D_TILES; tile += gridDim.x)
        {
            rows(tile);
#pragma unroll
            for (int s = 0; s < Q4D_STAGES - 1; s++)
            {
                issue(s);
            }

#pragma unroll
            for (int f = 0; f < Q4D_RF; f++)
            {
#pragma unroll
                for (int j = 0; j < NTL; j++)
                {
#pragma unroll
                    for (int e = 0; e < 4; e++)
                    {
                        acc[f][j][e] = 0.0f;
                    }
                }
            }

            loadX(cur, 0);
            for (q4d_u32 s = 0; s < Q4D_NST; s++)
            {
                issue(s + Q4D_STAGES - 1);
                if (s + 1 < Q4D_NST)
                {
                    loadX(next, s + 1);
                }
                const q4d_u8* xs[Q4D_NT];
#pragma unroll
                for (int j = 0; j < Q4D_NT; j++)
                {
                    xs[j] = xc[j] + (q4d_u64)(b0 + s * Q4D_SG) * 64;
                }
                // Compact rows: the stage's offset in the first chunk of rows g and g + 8 of each fragment.
                q4d_u32 off[Q4D_RF];
#pragma unroll
                for (int f = 0; f < Q4D_RF; f++)
                {
                    off[f] = Q4D_C ? (q4d_u32)(size_t)(wr[f] + (q4d_u64)g * Q4D_RB + (q4d_u64)s * Q4D_STB) & 15u : 0u;
                }
                q4d_cp_wait<Q4D_STAGES - 1>();
                __syncwarp();
#if Q4D_C && Q4D_CSHARE
                if (s + 1 < Q4D_NST)
                {
                    // The next stage's first chunk where its start lies inside the last chunk of this one: copied over from this stage's slot
                    // instead of from global memory (issue() skips it), into a slot every lane has finished reading.
                    const q4d_u8* const slot = ring + (s % Q4D_STAGES) * Q4D_STAGE_BYTES;
                    q4d_u8* const nextSlot = ring + ((s + 1) % Q4D_STAGES) * Q4D_STAGE_BYTES;
#pragma unroll
                    for (q4d_u32 r = lane; r < Q4D_RF * 16; r += 32)
                    {
                        const q4d_u32 o = (q4d_u32)(size_t)(wr[r / 16] + (q4d_u64)(r % 16) * Q4D_RB + (q4d_u64)s * Q4D_STB) & 15u;
                        const q4d_u32 on = (o + Q4D_STB) & 15u;
                        if (on != 0)
                        {
                            *(uint4*)(nextSlot + r * Q4D_SRS) = *(const uint4*)(slot + r * Q4D_SRS + (o + Q4D_STB - on));
                        }
                    }
                }
#endif
                q4d_stage<NTL>(acc, q4d_slot_words{ring + (s % Q4D_STAGES) * Q4D_STAGE_BYTES, off, g, c}, cur, xs, liveFragments);
                // Every lane has read the slot before the next iteration's copies overwrite it.
                __syncwarp();
#pragma unroll
                for (int b = 0; b < Q4D_SG; b++)
                {
#pragma unroll
                    for (int j = 0; j < Q4D_XNT; j++)
                    {
                        cur[b][j][0] = next[b][j][0];
                        cur[b][j][1] = next[b][j][1];
                    }
                }
#if Q4D_KSV > 1
                if ((s + 1) % (Q4D_NST / Q4D_KSV) == 0)
                {
                    // The end of a K range: its sums onto those of the ranges before, in ascending order, as the K split adds them.
#pragma unroll
                    for (int f = 0; f < Q4D_RF; f++)
                    {
#pragma unroll
                        for (int j = 0; j < NTL; j++)
                        {
#pragma unroll
                            for (int e = 0; e < 4; e++)
                            {
                                sum[f][j][e] = s + 1 == Q4D_NST / Q4D_KSV ? acc[f][j][e] : sum[f][j][e] + acc[f][j][e];
                                acc[f][j][e] = 0.0f;
                            }
                        }
                    }
                }
#endif
            }
#if Q4D_KSV > 1
#pragma unroll
            for (int f = 0; f < Q4D_RF; f++)
            {
#pragma unroll
                for (int j = 0; j < NTL; j++)
                {
#pragma unroll
                    for (int e = 0; e < 4; e++)
                    {
                        acc[f][j][e] = sum[f][j][e];
                    }
                }
            }
#endif
            q4d_u32 storeItems[NTL][2];
#pragma unroll
            for (int j = 0; j < NTL; j++)
            {
                storeItems[j][0] = itemAt(j * 8 + 2 * c);
                storeItems[j][1] = itemAt(j * 8 + 2 * c + 1);
            }
            q4d_finish<NTL>(p, acc, red, rt, ks, lane, g, c, nw, expert, tileRows, storeItems);
#if Q4D_KS > 1
            // The next tile's partial sums reuse red.
            __syncthreads();
#endif
        }
    };
#if Q4D_NT > 2
    if (tileRows > 16)
    {
        run(q4d_width<Q4D_NT>());
    }
    else
#endif
    {
        run(q4d_width<(Q4D_NT < 2 ? Q4D_NT : 2)>());
    }
}
#else
// Q4D_WS (#2904): the warp-specialized form. Warps 0 .. Q4D_RT * Q4D_KS - 1 are the consumers (the rows, K ranges, decode, MMAs, sums
// and stores of the form above, unchanged), the last warp the producer: for each of the block's items (routing tile, block tile) it copies
// stage s of every consumer warp into that warp's ring slot as soon as the warp has released it (empty barrier), in stage order across the
// warps, and the copies complete the slot's full barrier. So the copies of the next stages, and of the block's next item, are in flight
// while the consumers decode, multiply, add their K split and store, and only the producer waits for them. Each ring slot holds a stage's
// 16-byte chunks as the form above does (compact rows: the chunks around the stage, no chunk shared between stages).
static __device__ __forceinline__ void q4d_bar_init(q4d_u32 bar, q4d_u32 count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count) : "memory");
}

static __device__ __forceinline__ void q4d_bar_wait(q4d_u32 bar, q4d_u32 parity)
{
    asm volatile("{\n .reg .pred p;\n Q4D_WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra Q4D_WAIT_%=;\n}\n"
                 :: "r"(bar), "r"(parity) : "memory");
}

static __device__ __forceinline__ void q4d_bar_arrive(q4d_u32 bar)
{
    asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}

#if __CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8)
#define Q4D_DST "shared::cta"
#else
#define Q4D_DST "shared::cluster"
#endif

#if Q4D_WSF
// The store of a Q4D_WSF warp (NTL token fragments): fragment half fh of row tile rt (DUAL: fh 0 the rows of w, 1 those of w2, whose sums
// reach the w warp through pair; else rows n0 + 16 fh ..), the same outputs and epilogue as q4d_finish.
template <int NTL>
static __device__ __forceinline__ void q4d_finish_half(const Q4dParams& p, float (&acc)[NTL][4], float* pair, q4d_u32 rt, q4d_u32 fh,
    q4d_u32 lane, q4d_u32 g, q4d_u32 c, q4d_u32 n0, q4d_u32 expert, q4d_u32 tileRows, const q4d_u32 (&items)[NTL][2])
{
#if DUAL
    if (fh == 1)
    {
#pragma unroll
        for (int j = 0; j < NTL; j++)
        {
#pragma unroll
            for (int e = 0; e < 4; e++)
            {
                pair[((rt * Q4D_NT + j) * 4 + e) * 32 + lane] = acc[j][e];
            }
        }
    }
    q4d_named_sync<64>(rt);
    if (fh == 0)
#endif
    {
#pragma unroll
        for (int j = 0; j < NTL; j++)
        {
#pragma unroll
            for (int u = 0; u < 2; u++)
            {
                const q4d_u32 t = j * 8 + 2 * c + u;
                const bool live = t < tileRows;
                const q4d_u32 item = items[j][u];
                float* y = p.y + (q4d_u64)item * Y_STRIDE;
#ifdef X_RS
                const q4d_u32 scaleWord = __ldcg((const q4d_u32*)(p.x + X_RS) + (X_TOKEN ? item / S : item));
                const float rowInverse = scaleWord == 0 ? 1.0f : __uint_as_float(scaleWord);
#else
                const float rowInverse = 1.0f;
#endif
#pragma unroll
                for (int h = 0; h < 2; h++)
                {
                    const float m0 = acc[j][2 * h + u] * rowInverse;
#if DUAL
                    const q4d_u32 n = n0 + g + h * 8;
                    const float m1 = pair[((rt * Q4D_NT + j) * 4 + 2 * h + u) * 32 + lane] * rowInverse;
                    q4d_st1(y + n, NM_EPI2(m0, m1, expert, n), live);
#elif defined(NM_EPI1)
                    const q4d_u32 n = n0 + fh * 16 + g + h * 8;
                    q4d_st1(y + n, NM_EPI1(m0, expert, n, item / S, item % S), live);
#else
                    const q4d_u32 n = n0 + fh * 16 + g + h * 8;
                    q4d_st1(y + n, m0, live);
#endif
                }
            }
        }
    }
#if DUAL
    // The pair's slot is free for the next item.
    q4d_named_sync<64>(rt);
#endif
}
#endif

#ifndef Q4D_MINB
#define Q4D_MINB 1
#endif
extern "C" __global__ void __launch_bounds__(Q4D_THREADS, Q4D_MINB) gemm_q4z_moe_decode(Q4dParams p)
{
    // Rings (one per row tile and K range) and consumer warps (Q4D_WSF: two per ring).
    constexpr q4d_u32 consumers = Q4D_RT * Q4D_KS;
    const q4d_u32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    extern __shared__ __align__(16) q4d_u8 q4d_ring[];
    // Per consumer warp and ring slot: full (the producer's copies landed) and empty (the warp has read the slot).
    __shared__ __align__(8) unsigned long long q4d_bars[2 * consumers * Q4D_STAGES];
    const q4d_u32 bars = (q4d_u32)__cvta_generic_to_shared(q4d_bars);
    auto full = [&](q4d_u32 w, q4d_u32 slot) { return bars + 8 * (w * Q4D_STAGES + slot); };
    auto empty = [&](q4d_u32 w, q4d_u32 slot) { return bars + 8 * ((consumers + w) * Q4D_STAGES + slot); };
    if (threadIdx.x < consumers * Q4D_STAGES)
    {
        q4d_bar_init(full(threadIdx.x / Q4D_STAGES, threadIdx.x % Q4D_STAGES), Q4D_WSB ? 1 : 32);
        q4d_bar_init(empty(threadIdx.x / Q4D_STAGES, threadIdx.x % Q4D_STAGES), 1 + Q4D_WSF);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    __syncthreads();

    q4d_wait_previous();
    const q4d_u32 tileCount = __ldcg(p.scratch);
    // The block's items: (routing tile, block tile) pairs, blockIdx.y's tile and block tiles blockIdx.x + i gridDim.x, or (Q4D_WSP) the
    // items blockIdx.x + i gridDim.x of all tiles' block tiles in order.
#if Q4D_WSP
    const q4d_u32 itemCount = tileCount * Q4D_TILES;
    auto itemTile = [&](q4d_u32 i) { return i / Q4D_TILES; };
    auto itemColumn = [&](q4d_u32 i) { return i % Q4D_TILES; };
    const q4d_u32 firstItem = blockIdx.x;
#else
    if (blockIdx.y >= tileCount)
    {
        return;
    }
    const q4d_u32 itemCount = Q4D_TILES;
    auto itemTile = [&](q4d_u32) { return (q4d_u32)blockIdx.y; };
    auto itemColumn = [&](q4d_u32 i) { return i; };
    const q4d_u32 firstItem = blockIdx.x;
#endif

    if (warp >= consumers * (1 + Q4D_WSF))
    {
        // A producer.
        const q4d_u32 producer = warp - consumers * (1 + Q4D_WSF);
#ifdef Q4D_WS_ABL3
        return;
#endif
        q4d_u32 q = 0;
        for (q4d_u32 item = firstItem; item < itemCount; item += gridDim.x)
        {
            const q4d_u32 expert = __ldcg(p.scratch + 1 + 3 * itemTile(item));
            const q4d_u32 column = itemColumn(item);
            const q4d_u8* const wExpert = p.w + (q4d_u64)expert * EXPERT_BYTES;
#if DUAL
            const q4d_u8* const w2Expert = p.w2 + (q4d_u64)expert * EXPERT_BYTES;
#endif
            for (q4d_u32 s = 0; s < Q4D_NST; s++, q++)
            {
                const q4d_u32 slot = q % Q4D_STAGES, emptyParity = ((q / Q4D_STAGES) & 1) ^ 1;
#pragma unroll 1
                for (q4d_u32 cw = producer; cw < consumers; cw += Q4D_WSN)
                {
                    const q4d_u32 crt = cw / Q4D_KS, cks = cw % Q4D_KS;
                    const q4d_u32 n0 = (column * Q4D_RT + crt) * Q4D_ROWS;
                    q4d_bar_wait(empty(cw, slot), emptyParity);
                    q4d_u8* const buf = q4d_ring + cw * Q4D_WARP_BYTES + slot * Q4D_STAGE_BYTES;
                    // The stage's offset in its first chunk (the same in every row: rows are whole 16-byte chunks) and the chunks that
                    // hold it, none past the stage's last byte (so none past the stack's end).
                    const q4d_u32 o = (q4d_u32)(Q4D_BOFF(cks * Q4D_NB) + (q4d_u64)s * Q4D_STB) & 15u;
                    const q4d_u32 bytes = (o + Q4D_STB + 15) & ~15u;
#if Q4D_WSB
                    if (lane == 0)
                    {
                        asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n"
                                     :: "r"(full(cw, slot)), "r"(Q4D_RF * 16 * bytes) : "memory");
                    }
                    __syncwarp();
#endif
#pragma unroll
                    for (q4d_u32 i = lane; i < Q4D_RF * 16 * (Q4D_WSB ? 1 : Q4D_CH); i += 32)
                    {
                        const q4d_u32 r = Q4D_WSB ? i : i / Q4D_CH, ch = Q4D_WSB ? 0 : i % Q4D_CH, f = r / 16;
#if DUAL
                        const q4d_u8* w = f < Q4D_OUT_FRAGS ? wExpert : w2Expert;
                        const q4d_u32 n = n0 + (f % Q4D_OUT_FRAGS) * 16 + r % 16;
#else
                        const q4d_u8* w = wExpert;
                        const q4d_u32 n = n0 + f * 16 + r % 16;
#endif
                        const q4d_u8* src = w + (q4d_u64)n * Q4D_RB + Q4D_BOFF(cks * Q4D_NB) + (q4d_u64)s * Q4D_STB;
                        src -= o;
#if Q4D_WSB
                        asm volatile("{\n .reg .u64 g;\n cvta.to.global.u64 g, %1;\n cp.async.bulk." Q4D_DST
                                     ".global.mbarrier::complete_tx::bytes [%0], [g], %2, [%3];\n}\n"
                                     :: "r"((q4d_u32)__cvta_generic_to_shared(buf + r * Q4D_SRS)), "l"(src), "r"(bytes),
                                        "r"(full(cw, slot)) : "memory");
#else
#if defined(Q4D_WS_ABL2)
                        if (ch * 16 < bytes && false)
#else
                        if (ch * 16 < bytes)
#endif
                        {
                            q4d_cp16(buf + r * Q4D_SRS + ch * 16, src + ch * 16);
                        }
#endif
                    }
#if !Q4D_WSB
                    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(full(cw, slot)) : "memory");
#endif
                }
            }
        }
#if !Q4D_WSB
        q4d_cp_wait<0>();
#endif
        return;
    }

    // The consumers: warp (ring rw, fragment half fh with Q4D_WSF).
    const q4d_u32 rw = warp / (1 + Q4D_WSF), fh = Q4D_WSF ? warp % 2 : 0;
    const q4d_u32 rt = rw / Q4D_KS, ks = rw % Q4D_KS;
    const q4d_u32 g = lane >> 2, c = lane & 3;
    const q4d_u32 b0 = ks * Q4D_NB;
    q4d_u8* const ring = q4d_ring + rw * Q4D_WARP_BYTES;
    // The warp's fragments.
    constexpr int FR = Q4D_WSF ? 1 : Q4D_RF;
#if Q4D_KS > 1
    __shared__ float red[Q4D_RT * (Q4D_KS - 1) * Q4D_RF * Q4D_NT * 4 * 32];
#else
    float* const red = nullptr;
#endif
#if Q4D_WSF && DUAL
    // The w2 warp's sums for its pair's store.
    __shared__ float pair[Q4D_RT * Q4D_NT * 4 * 32];
#endif
    q4d_u32 q = 0;
    for (q4d_u32 item = firstItem; item < itemCount; item += gridDim.x)
    {
        const q4d_u32 tile = itemTile(item);
        const q4d_u32 expert = __ldcg(p.scratch + 1 + 3 * tile), tileRows = __ldcg(p.scratch + 3 + 3 * tile);
        const q4d_u32* const tileItems = p.scratch + 1 + 3 * MAXTILES + __ldcg(p.scratch + 2 + 3 * tile);
        auto itemAt = [&](q4d_u32 t) { return __ldcg(tileItems + min(t, tileRows - 1)); };
        auto xRow = [&](q4d_u32 t) { return X_TOKEN ? itemAt(t) / S : itemAt(t); };
        const q4d_u32 liveFragments = (tileRows + 7) / 8;
        const q4d_u8* xc[Q4D_NT];
#pragma unroll
        for (int j = 0; j < Q4D_NT; j++)
        {
            xc[j] = p.x + (q4d_u64)xRow(g + j * 8) * (2ull * K) + c * 8;
        }
        const q4d_u32 n0 = (itemColumn(item) * Q4D_RT + rt) * Q4D_ROWS;
        // Row g of each of the warp's fragments in global memory (compact rows: the stages' offsets in their first chunks, as the producer
        // copies them).
        q4d_u64 rowStart[FR];
#pragma unroll
        for (int fl = 0; fl < FR; fl++)
        {
            const q4d_u32 f = Q4D_WSF ? fh : fl;
#if DUAL
            const q4d_u8* w = f < Q4D_OUT_FRAGS ? p.w : p.w2;
            const q4d_u32 n = n0 + (f % Q4D_OUT_FRAGS) * 16 + g;
#else
            const q4d_u8* w = p.w;
            const q4d_u32 n = n0 + f * 16 + g;
#endif
            rowStart[fl] = (q4d_u64)(size_t)(w + (q4d_u64)expert * EXPERT_BYTES + (q4d_u64)n * Q4D_RB + Q4D_BOFF(b0));
        }
        auto loadX = [&](uint2 (&xs)[Q4D_SG][Q4D_XB][2], q4d_u32 stage) {
#pragma unroll
            for (int b = 0; b < Q4D_SG; b++)
            {
#pragma unroll
                for (int j = 0; j < Q4D_XNT; j++)
                {
                    const q4d_u8* px = xc[j] + (q4d_u64)(b0 + stage * Q4D_SG + b) * 64;
                    xs[b][j][0] = q4d_ldx(px);
                    xs[b][j][1] = q4d_ldx(px + 32);
                }
            }
        };
        auto run = [&](auto width) {
            constexpr int NTL = decltype(width)::value;
            float acc[FR][NTL][4];
#if Q4D_KSV > 1
            float sum[FR][NTL][4];
#endif
            auto each = [&](auto&& fn) {
#pragma unroll
                for (int f = 0; f < FR; f++)
                {
#pragma unroll
                    for (int j = 0; j < NTL; j++)
                    {
#pragma unroll
                        for (int e = 0; e < 4; e++)
                        {
                            fn(f, j, e);
                        }
                    }
                }
            };
            uint2 cur[Q4D_SG][Q4D_XB][2], next[Q4D_SG][Q4D_XB][2];
            each([&](int f, int j, int e) { acc[f][j][e] = 0.0f; });
            loadX(cur, 0);
            for (q4d_u32 s = 0; s < Q4D_NST; s++, q++)
            {
                if (s + 1 < Q4D_NST)
                {
                    loadX(next, s + 1);
                }
                const q4d_u8* xs[Q4D_NT];
#pragma unroll
                for (int j = 0; j < Q4D_NT; j++)
                {
                    xs[j] = xc[j] + (q4d_u64)(b0 + s * Q4D_SG) * 64;
                }
                q4d_u32 off[Q4D_RF];
#pragma unroll
                for (int f = 0; f < Q4D_RF; f++)
                {
                    off[f] = Q4D_C && f < FR ? (q4d_u32)(rowStart[f < FR ? f : 0] + (q4d_u64)s * Q4D_STB) & 15u : 0u;
                }
                const q4d_u32 slot = q % Q4D_STAGES;
#ifndef Q4D_WS_ABL3
                q4d_bar_wait(full(rw, slot), (q / Q4D_STAGES) & 1);
#endif
#ifndef Q4D_WS_ABL
                q4d_stage<NTL, q4d_slot_words, FR>(acc, q4d_slot_words{ring + slot * Q4D_STAGE_BYTES + fh * 16 * Q4D_SRS, off, g, c}, cur, xs,
                    liveFragments);
#endif
                // Every lane has read the slot: hand it back to the producer.
                __syncwarp();
                if (lane == 0)
                {
                    q4d_bar_arrive(empty(rw, slot));
                }
#pragma unroll
                for (int b = 0; b < Q4D_SG; b++)
                {
#pragma unroll
                    for (int j = 0; j < Q4D_XNT; j++)
                    {
                        cur[b][j][0] = next[b][j][0];
                        cur[b][j][1] = next[b][j][1];
                    }
                }
#if Q4D_KSV > 1
                if ((s + 1) % (Q4D_NST / Q4D_KSV) == 0)
                {
                    // The end of a K range: its sums onto those of the ranges before, in ascending order, as the K split adds them.
                    const bool first = s + 1 == Q4D_NST / Q4D_KSV;
                    each([&](int f, int j, int e) {
                        sum[f][j][e] = first ? acc[f][j][e] : sum[f][j][e] + acc[f][j][e];
                        acc[f][j][e] = 0.0f;
                    });
                }
#endif
            }
#if Q4D_KSV > 1
            each([&](int f, int j, int e) { acc[f][j][e] = sum[f][j][e]; });
#endif
            q4d_u32 storeItems[NTL][2];
#pragma unroll
            for (int j = 0; j < NTL; j++)
            {
                storeItems[j][0] = itemAt(j * 8 + 2 * c);
                storeItems[j][1] = itemAt(j * 8 + 2 * c + 1);
            }
#if Q4D_WSF
            q4d_finish_half<NTL>(p, acc[0], pair, rt, fh, lane, g, c, n0, expert, tileRows, storeItems);
#else
            q4d_finish<NTL>(p, acc, red, rt, ks, lane, g, c, n0, expert, tileRows, storeItems);
#if Q4D_KS > 1
            // The next item's partial sums reuse red.
            q4d_split_sync(rt);
#endif
#endif
        };
#if Q4D_NT > 2
        if (tileRows > 16)
        {
            run(q4d_width<Q4D_NT>());
        }
        else
#endif
        {
            run(q4d_width<(Q4D_NT < 2 ? Q4D_NT : 2)>());
        }
    }
}
#endif
