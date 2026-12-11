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
// Compact rows: the chunk two stages share (a stage's start inside a chunk) copied once (Q4D_CSHARE 1, see the loop), so a row's stages
// copy its RB / 16 chunks (+ one per tile and K range), not 10 per 148 bytes.
#ifndef Q4D_CSHARE
#define Q4D_CSHARE (Q4D_C && Q4D_STAGES >= 2)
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
#define Q4D_THREADS (Q4D_RT * Q4D_KS * 32)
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
#if Q4D_KS > 1 && Q4D_WARP_BYTES >= Q4D_RED_BYTES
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

// The decoded weight pairs of one block row from its d / z word and code word: [0] values 4 c + {0, 2}, [1] 4 c + {1, 3}, [2] and [3]
// the same + 16.
static __device__ __forceinline__ void q4d_decode(q4d_u32 dz, q4d_u32 w, q4d_u32* out)
{
    const q4d_u32 d2 = __byte_perm(dz, 0, 0x1010);
    float z;
    asm("cvt.f32.f16 %0, %1;\n" : "=f"(z) : "h"((unsigned short)(dz >> 16)));
    const q4d_u32 z2 = q4d_splat(z + 1024.0f);
    out[0] = q4d_mul2(q4d_codes(w & 0x000F000Fu, z2), d2);
    out[1] = q4d_mul2(q4d_codes((w >> 8) & 0x000F000Fu, z2), d2);
    out[2] = q4d_mul2(q4d_codes((w >> 4) & 0x000F000Fu, z2), d2);
    out[3] = q4d_mul2(q4d_codes((w >> 12) & 0x000F000Fu, z2), d2);
}

// The same from a compact block row (Q4D_C): dw the row's four words of f16 scales d[8] (bytes 64..79 of its 148-byte block), zw its word
// of zero-point nibbles z[4] (bytes 80..83), gi the group, w its code word. 1024 + z in f16 is 0x6400 + z (exact for z < 1024), the
// stored form's cvt.rn of its f16 zero point + 1024.
static __device__ __forceinline__ void q4d_decode_c(const q4d_u32 (&dw)[4], q4d_u32 zw, int gi, q4d_u32 w, q4d_u32* out)
{
    const q4d_u32 d2 = __byte_perm(dw[gi / 2], 0, (gi & 1) ? 0x3232 : 0x1010);
    const q4d_u32 z = (zw >> (4 * gi)) & 0xFu;
    const q4d_u32 z2 = 0x64006400u | (z * 0x00010001u);
    out[0] = q4d_mul2(q4d_codes(w & 0x000F000Fu, z2), d2);
    out[1] = q4d_mul2(q4d_codes((w >> 8) & 0x000F000Fu, z2), d2);
    out[2] = q4d_mul2(q4d_codes((w >> 4) & 0x000F000Fu, z2), d2);
    out[3] = q4d_mul2(q4d_codes((w >> 12) & 0x000F000Fu, z2), d2);
}

// One ring stage of a warp with NTL token fragments: per 32-value block b of the stage, the token fragments' B pairs of x (values
// 4 c + {0, 2} / {1, 3}, then the same + 16; fragments below Q4D_XNT from cur[b], loaded a stage ahead, the others at use from xs: the
// rows at this stage's first block), each weight fragment's decoded rows g and g + 8 (ring slot buf; compact: the stage at byte off[f] of
// the fragment's rows) and their MMAs into acc for the live token fragments (the first always; dead ones load and multiply nothing).
template <int NTL>
static __device__ __forceinline__ void q4d_stage(float (&acc)[Q4D_RF][NTL][4], const q4d_u8* buf, const uint2 (&cur)[Q4D_SG][Q4D_XB][2],
    const q4d_u8* const (&xs)[Q4D_NT], q4d_u32 liveFragments, q4d_u32 g, q4d_u32 c, const q4d_u32 (&off)[Q4D_RF])
{
    // The at-use fragments' x of block b + 1, loaded while block b computes.
    uint2 ahead[2][NTL][2];
    auto atUse = [&](int b) {
#pragma unroll
        for (int j = Q4D_XNT; j < NTL; j++)
        {
            ahead[b & 1][j][0] = ahead[b & 1][j][1] = make_uint2(0, 0);
            if (j < liveFragments)
            {
                ahead[b & 1][j][0] = q4d_ldx(xs[j] + b * 64);
                ahead[b & 1][j][1] = q4d_ldx(xs[j] + b * 64 + 32);
            }
        }
    };
    atUse(0);
#if Q4D_C
    q4d_u32 dlo[Q4D_RF][4], dhi[Q4D_RF][4], zlo[Q4D_RF], zhi[Q4D_RF];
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
        for (int f = 0; f < Q4D_RF; f++)
        {
            q4d_u32 lo[4], hi[4];
#if Q4D_C
            const int gi = b % 8;
            const q4d_u8* r0 = buf + (f * 16 + g) * Q4D_SRS + off[f] + b / 8 * 148;
            const q4d_u8* r1 = r0 + 8 * Q4D_SRS;
            if (gi == 0)
            {
                // The scales and zero points of the 256-value block, once for its 8 groups.
#pragma unroll
                for (int i = 0; i < 4; i++)
                {
                    dlo[f][i] = *(const q4d_u32*)(r0 + 64 + 4 * i);
                    dhi[f][i] = *(const q4d_u32*)(r1 + 64 + 4 * i);
                }
                zlo[f] = *(const q4d_u32*)(r0 + 80);
                zhi[f] = *(const q4d_u32*)(r1 + 80);
            }
            const int codes = 16 * gi + (gi >= 4 ? 20 : 0) + 4 * c;
            q4d_decode_c(dlo[f], zlo[f], gi, *(const q4d_u32*)(r0 + codes), lo);
            q4d_decode_c(dhi[f], zhi[f], gi, *(const q4d_u32*)(r1 + codes), hi);
#else
            const q4d_u8* r0 = buf + (f * 16 + g) * Q4D_SRS + b * 20;
            const q4d_u8* r1 = r0 + 8 * Q4D_SRS;
            q4d_decode(*(const q4d_u32*)r0, *(const q4d_u32*)(r0 + 4 + 4 * c), lo);
            q4d_decode(*(const q4d_u32*)r1, *(const q4d_u32*)(r1 + 4 + 4 * c), hi);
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
    __syncthreads();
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
                q4d_stage<NTL>(acc, ring + (s % Q4D_STAGES) * Q4D_STAGE_BYTES, cur, xs, liveFragments, g, c, off);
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
            }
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
