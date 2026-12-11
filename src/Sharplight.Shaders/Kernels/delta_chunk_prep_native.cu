// Chunk preparation of the chunked gated delta rule (chunked.slang's delta_chunk_prep, gated delta rule form) in CUDA C++ for the CUDA
// provider (#2312). Same operands and results (see chunked.slang's header): per chunk of 64 rows and value head, G (the chunk-local
// inclusive cumulative log decay, into gc), Tb = (I + L)^-1 diag(beta) and P (lower incl. diagonal SCALE exp(G_t - G_s) q_t . k_s) as f16
// planes, with L = strictly lower beta_t exp(G_t - G_s) k_t . k_s. The work is laid out for several resident blocks per SM (the Slang
// kernel's 53 KB of shared memory kept one 256-thread block per SM, whose phases then ran one after the other: 59 us per Qwen3.8-27B
// layer at 2,048 rows on the RTX PRO 6000):
// - a block (4 warps) serves DCP_HPW value heads of one key head (K K^T and Q K^T are per key head) for one chunk of one run;
// - G and beta are loaded first, then the Q rows of the warp's row block (A fragments, from the planes), then K is staged into shared
//   memory (cp.async, rows padded to DK + 8 halves: ldmatrix without bank conflicts) and its A fragments are read from there; warp w
//   computes row block w of K K^T and Q K^T (tiles on and below the diagonal) with mma.m16n8k16 (f16 x f16 + f32) and keeps the tiles in
//   registers;
// - DCP_SOLVE_MMA (#2437, default): per value head, every warp computes its P rows (8-byte stores) and, from the same exps, its diagonal
//   block of L, and inverts that block (16 x 16, forward substitution in f32; all warps at once). X = (I + L)^-1 is then
//   solved by block rows: Z_r = E_r - sum_{q < r} L_rq X_q, X_r = D_r^-1 Z_r, four stages behind block barriers, every product on the
//   tensor cores in two f16 parts (hi * hi + (hi * lo + lo * hi) / 2048, ~22 bits; -L_rq straight from the K K^T accumulators, Z by
//   movmatrix transposes). Qwen3.8-27B-NVFP4, 2,048 rows, RTX PRO 6000: 50 -> 29 us per layer (docs/benchmarks/2437.md);
// - DCP_SOLVE_MMA=0 (SHARPLIGHT_DELTA_CHUNK_MACROS=DCP_SOLVE_MMA=0, the #2312 form): every warp writes its rows of L (f32) into the same
//   shared memory, then warps 0 and 1 solve the 64 columns of X by forward substitution (one column per lane in registers, four partial
//   sums; row i of L is read as float4 broadcasts) and store Tb, while warps 2 and 3 store their rows of P from their Q K^T registers.
// Values: the same formulas and roundings to f16, the same exp (ex2.approx of x log2 e); sums of other order (the scan of G, the solve),
// so f32 rounding differences (DCP_SOLVE_MMA: the two-part products, ~2^-22 relative; the output of the 27B's chunked rule against the
// #2312 form: relative RMS 2e-5 in o (bf16), 4e-6 in the state).
// Served (GraphLowerer.DeltaChunkPrepNative): PARTS 1, DK 64 or 128, no SSD / NO_DELTA / KV_REP; otherwise chunked.slang's kernel.
// Macros: HK HV DK SROWS SCALE CHUNK_MIN MULTI_SEQ SNAPSHOT STATE_FMT GROUPED_HEADS G_TS G_HS B_TS B_HS, PREP_HPW (value heads per
// block, divides HV / HK). Grid: x = HV / PREP_HPW, y = chunks, z = runs (as the Slang kernel); 128 threads.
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
#ifndef CHUNK_MIN
#define CHUNK_MIN 0
#endif
#ifndef G_TS
#define G_TS HV
#endif
#ifndef G_HS
#define G_HS 1
#endif
#ifndef B_TS
#define B_TS HV
#endif
#ifndef B_HS
#define B_HS 1
#endif
#ifndef PREP_HPW
#define PREP_HPW 1
#endif
#define DCP_HPW PREP_HPW
// Resident blocks per SM the registers are planned for (168 registers at 3; 2: 255 registers, 4: spills).
#ifndef DCP_MIN_BLOCKS
#define DCP_MIN_BLOCKS 3
#endif
#define DCP_CH 64
#define DCP_SCALE ((float)(SCALE))
#define DCP_KB (DK / 16)
// K rows in shared memory: DK + 8 halves (16 bytes of padding: the 8 rows an ldmatrix reads fall into distinct banks).
#define DCP_KS (DK + 8)
// L rows in shared memory: 64 + 4 floats (float4 row reads stay aligned; the fragment stores spread over the banks).
#define DCP_LS (DCP_CH + 4)
#define DCP_SMEM_K (DCP_CH * DCP_KS * 2)
#define DCP_SMEM_L (DCP_CH * DCP_LS * 4)
#define DCP_SMEM_Y (32 * 33 * 4)
// DCP_SOLVE_MMA (#2437, default 1): the blocked solve (see dcp_solve_head); 0: the 32-row block solve by forward substitution.
#ifndef DCP_SOLVE_MMA
#define DCP_SOLVE_MMA 1
#endif
#if DCP_SOLVE_MMA
// X = (I + L)^-1 as f16 hi / lo planes (rows of 64 + 8 halves: ldmatrix.trans without bank conflicts) and each warp's diagonal block
// of L, then of its inverse (16 x 16 f32, rows of 16 + 4).
#define DCP_XS (DCP_CH + 8)
#define DCP_DS 20
#define DCP_SMEM_X (2 * DCP_CH * DCP_XS * 2)
#define DCP_SMEM_D (4 * 16 * DCP_DS * 4)
#define DCP_SMEM_SOLVE (DCP_SMEM_X + DCP_SMEM_D)
#define DCP_SMEM (DCP_SMEM_K > DCP_SMEM_SOLVE ? DCP_SMEM_K : DCP_SMEM_SOLVE)
#define DCP_LO_SCALE 2048.0f
#else
#define DCP_SMEM ((DCP_SMEM_K > DCP_SMEM_L ? DCP_SMEM_K : DCP_SMEM_L) + DCP_SMEM_Y)
#endif

#if (DK != 64 && DK != 128) || (HV % HK) != 0 || ((HV / HK) % DCP_HPW) != 0 || DCP_HPW > 4
#error "delta_chunk_prep_native: unsupported shapes"
#endif

#if GROUPED_HEADS
#define DCP_VALUE_HEAD(hk, r) ((hk) * (HV / HK) + (r))
#else
#define DCP_VALUE_HEAD(hk, r) ((hk) + (r) * HK)
#endif

typedef unsigned short dcp_u16;
typedef unsigned int dcp_u32;
typedef unsigned long long dcp_u64;

#if STATE_FMT == 0
typedef float dcp_state;
#else
typedef unsigned short dcp_state;
#endif

// The arguments of the chunked launches (chunked.slang's ChunkParams without the SSD pointers).
struct DcpParams
{
    const float* q;
    const float* k;
    const float* v;
    const float* g;
    const float* beta;
    dcp_state* state;
    float* o;
    const dcp_u16* qk;
    dcp_u16* tp;
    float* gc;
    float* seg;
#if MULTI_SEQ
    const int* runs;
#endif
#if SNAPSHOT
    const int* snaps;
#endif
    dcp_u32 T;
};

// chunked.slang qk_off / tp_off (one part).
__device__ __forceinline__ dcp_u64 dcp_qk_off(dcp_u32 which, dcp_u32 row, dcp_u32 hk) { return (((dcp_u64)which * SROWS + row) * HK + hk) * DK; }
__device__ __forceinline__ dcp_u64 dcp_tp_off(dcp_u32 which, dcp_u32 row, dcp_u32 h) { return (((dcp_u64)which * SROWS + row) * HV + h) * DCP_CH; }

__device__ __forceinline__ dcp_u16 dcp_f2h(float x)
{
    dcp_u16 r;
    asm("{ .reg .f16 t; cvt.rn.f16.f32 t, %1; mov.b16 %0, t; }" : "=h"(r) : "f"(x));
    return r;
}

// exp as the Slang kernels compute it: ex2.approx of x log2 e.
__device__ __forceinline__ float dcp_exp(float x)
{
    float r;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x * 1.44269502162933349609375f));
    return r;
}

__device__ __forceinline__ void dcp_mma(float (&c)[4], const dcp_u32 (&a)[4], dcp_u32 b0, dcp_u32 b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void dcp_ldsm(dcp_u32 addr, dcp_u32 (&b)[4])
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr));
}

// The A fragments (row-major 16 x DK) of rows r .. r + 15 of a plane with row stride HK * DK halves, from global memory.
__device__ __forceinline__ void dcp_afrags(const dcp_u16* rows, dcp_u32 lane, dcp_u32 (&a)[DCP_KB][4])
{
    const dcp_u32 g = lane >> 2, t = lane & 3;
    const dcp_u16* r0 = rows + (dcp_u64)g * HK * DK + 2 * t;
    const dcp_u16* r8 = r0 + (dcp_u64)8 * HK * DK;
#pragma unroll
    for (int kk = 0; kk < DCP_KB; kk++)
    {
        a[kk][0] = *(const dcp_u32*)(r0 + kk * 16);
        a[kk][1] = *(const dcp_u32*)(r8 + kk * 16);
        a[kk][2] = *(const dcp_u32*)(r0 + kk * 16 + 8);
        a[kk][3] = *(const dcp_u32*)(r8 + kk * 16 + 8);
    }
}

// Rows [rb * 16, rb * 16 + 16) of P for value head h (G at sG) from the Q K^T tiles of the warp's row block: the live rows (t < nv), the
// tiles on and below the diagonal (zero above the diagonal in the diagonal tile), f16 pairs. Branch-free per tile (the exps of a tile
// interleave; a select per entry and a predicated store per pair).
__device__ __forceinline__ void dcp_store_p(const DcpParams& p, const float (&qkt)[4][2][4], const float* sG, dcp_u32 rb, dcp_u32 lane,
    dcp_u32 row0, dcp_u32 nv, dcp_u32 h)
{
    const dcp_u32 g = lane >> 2, t2 = (lane & 3) * 2;
    const dcp_u32 ta = rb * 16 + g, tb = ta + 8;
    const float ga = sG[ta], gb = sG[tb];
    dcp_u16* rowA = p.tp + dcp_tp_off(1, row0 + ta, h);
    dcp_u16* rowB = p.tp + dcp_tp_off(1, row0 + tb, h);
#pragma unroll
    for (int cb = 0; cb < 4; cb++)
    {
        if ((dcp_u32)cb > rb)
        {
            continue;
        }

        dcp_u32 pa[2], pb[2];
#pragma unroll
        for (int nh = 0; nh < 2; nh++)
        {
            const dcp_u32 s = cb * 16 + nh * 8 + t2;
            const float2 gs = *(const float2*)(sG + s);
            const float a0 = DCP_SCALE * dcp_exp(ga - gs.x) * qkt[cb][nh][0], a1 = DCP_SCALE * dcp_exp(ga - gs.y) * qkt[cb][nh][1];
            const float b0 = DCP_SCALE * dcp_exp(gb - gs.x) * qkt[cb][nh][2], b1 = DCP_SCALE * dcp_exp(gb - gs.y) * qkt[cb][nh][3];
            pa[nh] = dcp_f2h(s <= ta ? a0 : 0.0f) | ((dcp_u32)dcp_f2h(s + 1 <= ta ? a1 : 0.0f) << 16);
            pb[nh] = dcp_f2h(s <= tb ? b0 : 0.0f) | ((dcp_u32)dcp_f2h(s + 1 <= tb ? b1 : 0.0f) << 16);
        }

#pragma unroll
        for (int nh = 0; nh < 2; nh++)
        {
            const dcp_u32 s = cb * 16 + nh * 8 + t2;
            if (ta < nv)
            {
                *(dcp_u32*)(rowA + s) = pa[nh];
            }

            if (tb < nv)
            {
                *(dcp_u32*)(rowB + s) = pb[nh];
            }
        }
    }
}

#if DCP_SOLVE_MMA
// Two floats as f16x2 (lo in the low half), round to nearest even.
__device__ __forceinline__ dcp_u32 dcp_pack(float lo, float hi)
{
    dcp_u32 r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ float dcp_h2f(dcp_u16 x)
{
    float r;
    asm("{ .reg .f16 t; mov.b16 t, %1; cvt.f32.f16 %0, t; }" : "=f"(r) : "h"(x));
    return r;
}

// The f16 parts of (a, b), packed: hi = f16(x) (0 below the f16 normal range), lo = f16((x - hi) * LO_SCALE) (delta_chunk_rows.cu dcr_split).
__device__ __forceinline__ void dcp_split(float a, float b, dcp_u32& hi, dcp_u32& lo)
{
    dcp_u32 h = dcp_pack(a, b);
    float fa = dcp_h2f((dcp_u16)(h & 0xFFFFu));
    float fb = dcp_h2f((dcp_u16)(h >> 16));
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
    lo = dcp_pack((a - fa) * DCP_LO_SCALE, (b - fb) * DCP_LO_SCALE);
}

__device__ __forceinline__ void dcp_ldsmt(dcp_u32 addr, dcp_u32 (&b)[4])
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr));
}

// D^-1 = (I + L_rr)^-1 of the warp's diagonal block (L_rr in sD, f32, zero on and above the diagonal; overwritten by D^-1), as split A
// fragments. Lane c < 16 computes column c by forward substitution (two partial sums); lanes 16-31 repeat lanes 0-15.
__device__ __forceinline__ void dcp_diag_inverse(float* sD, dcp_u32 lane, dcp_u32 (&dh)[4], dcp_u32 (&dl)[4])
{
    const dcp_u32 c = lane & 15;
    float x[16];
#pragma unroll
    for (int i = 0; i < 16; i++)
    {
        float a = (dcp_u32)i == c ? 1.0f : 0.0f, b = 0.0f;
        const float* di = sD + i * DCP_DS;
#pragma unroll
        for (int j = 0; j < (i & ~3); j += 4)
        {
            const float4 l = *(const float4*)(di + j);
            a -= l.x * x[j];
            b -= l.y * x[j + 1];
            a -= l.z * x[j + 2];
            b -= l.w * x[j + 3];
        }

#pragma unroll
        for (int j = i & ~3; j < i; j++)
        {
            a -= di[j] * x[j];
        }

        x[i] = a + b;
    }

    __syncwarp();
    if (lane < 16)
    {
#pragma unroll
        for (int i = 0; i < 16; i++)
        {
            sD[i * DCP_DS + c] = x[i];
        }
    }

    __syncwarp();
    const dcp_u32 g = lane >> 2, t2 = (lane & 3) * 2;
    const float2 v0 = *(const float2*)(sD + g * DCP_DS + t2), v1 = *(const float2*)(sD + (g + 8) * DCP_DS + t2);
    const float2 v2 = *(const float2*)(sD + g * DCP_DS + t2 + 8), v3 = *(const float2*)(sD + (g + 8) * DCP_DS + t2 + 8);
    dcp_split(v0.x, v0.y, dh[0], dl[0]);
    dcp_split(v1.x, v1.y, dh[1], dl[1]);
    dcp_split(v2.x, v2.y, dh[2], dl[2]);
    dcp_split(v3.x, v3.y, dh[3], dl[3]);
}

__device__ __forceinline__ dcp_u32 dcp_trans(dcp_u32 x)
{
    dcp_u32 r;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x));
    return r;
}

// The rows of P (8-byte stores: lanes t and t ^ 1 swap one pair, so that each lane holds four adjacent columns) of tile (rb, cb) from
// its two n8 halves pa (row ta) and pb (row tb).
__device__ __forceinline__ void dcp_store_p8(dcp_u16* rowA, dcp_u16* rowB, const dcp_u32 (&pa)[2], const dcp_u32 (&pb)[2], dcp_u32 cb, dcp_u32 lane,
    bool liveA, bool liveB)
{
    const dcp_u32 t = lane & 3;
    const bool odd = (t & 1) != 0;
    const dcp_u32 ra = __shfl_xor_sync(0xFFFFFFFFu, odd ? pa[0] : pa[1], 1);
    const dcp_u32 rbv = __shfl_xor_sync(0xFFFFFFFFu, odd ? pb[0] : pb[1], 1);
    // Even t: columns 2 t .. 2 t + 3; odd t: 8 + 2 (t - 1) .. 8 + 2 t + 1.
    const dcp_u32 col = cb * 16 + (odd ? 8 + 2 * (t - 1) : 2 * t);
    if (liveA)
    {
        *(uint2*)(rowA + col) = odd ? make_uint2(ra, pa[1]) : make_uint2(pa[0], ra);
    }

    if (liveB)
    {
        *(uint2*)(rowB + col) = odd ? make_uint2(rbv, pb[1]) : make_uint2(pb[0], rbv);
    }
}

// One stage of the blocked solve, by warp q: X_q = D_q^-1 Z_q over the n8 tiles Z_q can have (columns up to 16 q + 15; Z's
// accumulator tiles become B fragments by an f16 split and movmatrix transposes), into Z's registers; X_q into the hi / lo planes and
// Tb = X diag(beta) of the live rows (all 64 columns) into the scratch.
template <int Q>
__device__ __forceinline__ void dcp_stage_solve(const DcpParams& p, float (&Z)[8][4], const dcp_u32 (&dh)[4], const dcp_u32 (&dl)[4],
    unsigned char* smem, const float* hB, dcp_u32 lane, dcp_u16* tbHead, dcp_u32 nv)
{
    const dcp_u32 g = lane >> 2, t2 = (lane & 3) * 2;
#pragma unroll
    for (int j = 0; j < 2 * Q + 2; j++)
    {
        dcp_u32 h0, l0, h1, l1;
        dcp_split(Z[j][0], Z[j][1], h0, l0);
        dcp_split(Z[j][2], Z[j][3], h1, l1);
        const dcp_u32 bh0 = dcp_trans(h0), bh1 = dcp_trans(h1), bl0 = dcp_trans(l0), bl1 = dcp_trans(l1);
        float x[4] = {}, cr[4] = {};
        dcp_mma(x, dh, bh0, bh1);
        dcp_mma(cr, dh, bl0, bl1);
        dcp_mma(cr, dl, bh0, bh1);
#pragma unroll
        for (int e = 0; e < 4; e++)
        {
            Z[j][e] = x[e] + cr[e] * (1.0f / DCP_LO_SCALE);
        }
    }

    const dcp_u32 sx = (dcp_u32)__cvta_generic_to_shared(smem);
    const dcp_u32 ta = Q * 16 + g, tb = ta + 8;
#pragma unroll
    for (int j = 0; j < 2 * Q + 2; j++)
    {
        dcp_u32 hi, lo;
        const dcp_u32 at = (ta * DCP_XS + j * 8 + t2) * 2, bt = (tb * DCP_XS + j * 8 + t2) * 2;
        dcp_split(Z[j][0], Z[j][1], hi, lo);
        asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(sx + at), "r"(hi));
        asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(sx + DCP_CH * DCP_XS * 2 + at), "r"(lo));
        dcp_split(Z[j][2], Z[j][3], hi, lo);
        asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(sx + bt), "r"(hi));
        asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(sx + DCP_CH * DCP_XS * 2 + bt), "r"(lo));
    }

    // Rows at offsets from the head's chunk base (per-row 64-bit addresses were hoisted out of the head loop and spilled).
    dcp_u16* rowA = tbHead + ta * (HV * DCP_CH);
    dcp_u16* rowB = tbHead + tb * (HV * DCP_CH);
#pragma unroll
    for (int jb = 0; jb < 4; jb++)
    {
        dcp_u32 pa[2] = {0u, 0u}, pb[2] = {0u, 0u};
        if (jb <= Q)
        {
#pragma unroll
            for (int nh = 0; nh < 2; nh++)
            {
                const float2 bc = *(const float2*)(hB + jb * 16 + nh * 8 + t2);
                pa[nh] = dcp_pack(Z[2 * jb + nh][0] * bc.x, Z[2 * jb + nh][1] * bc.y);
                pb[nh] = dcp_pack(Z[2 * jb + nh][2] * bc.x, Z[2 * jb + nh][3] * bc.y);
            }
        }

        dcp_store_p8(rowA, rowB, pa, pb, jb, lane, ta < nv, tb < nv);
    }
}
#endif

extern "C" __global__ void __launch_bounds__(128, DCP_MIN_BLOCKS) delta_chunk_prep_native(DcpParams p)
{
    __shared__ __align__(16) unsigned char smem[DCP_SMEM];
    __shared__ float sG[DCP_HPW][DCP_CH];
    __shared__ float sB[DCP_HPW][DCP_CH];

    const dcp_u32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const dcp_u32 hk = blockIdx.x / (HV / HK / DCP_HPW), r0 = blockIdx.x % (HV / HK / DCP_HPW) * DCP_HPW;
    const dcp_u32 c = blockIdx.y, z = blockIdx.z;
#if MULTI_SEQ
    const int4 run = *(const int4*)(p.runs + (dcp_u64)z * 4);
    const dcp_u32 runFirst = (dcp_u32)run.y, n = (dcp_u32)run.z;
#else
    const dcp_u32 runFirst = 0, n = p.T;
#endif
    // Chunk c covers the run's rows [start, end) (chunked.slang chunk_bounds): before the snapshot row k2 [c * 64 - shift,
    // (c + 1) * 64 - shift) (the first one from row 0; a chunk ends after k1), the one across k2 ends there, then 64 rows from k2 on.
#if SNAPSHOT
    const dcp_u32 snapK = (dcp_u32)max(p.snaps[z * 4], 0), snapK2 = (dcp_u32)max(p.snaps[z * 4 + 2], 0);
    const dcp_u32 shift = snapK > 0 ? (DCP_CH - snapK % DCP_CH) % DCP_CH : 0u;
    const dcp_u32 m2 = snapK2 > 0 ? (snapK2 + shift + DCP_CH - 1) / DCP_CH : 0xFFFFFFFFu;
#else
    const dcp_u32 shift = 0, snapK2 = 0, m2 = 0xFFFFFFFFu;
#endif
    const dcp_u32 start = c >= m2 ? snapK2 + (c - m2) * DCP_CH : c == 0 ? 0u : c * DCP_CH - shift;
    if (start >= n || n < CHUNK_MIN)
    {
        return;
    }

    const dcp_u32 end = c >= m2 ? min(n, start + DCP_CH) : min(min(n, (c + 1) * DCP_CH - shift), snapK2 > 0 ? snapK2 : n);
    const dcp_u32 row0 = runFirst + start;
    const dcp_u32 nv = end - start;
    const dcp_u16* kRows = p.qk + dcp_qk_off(1, row0, hk);
    const dcp_u16* qRows = p.qk + dcp_qk_off(0, row0, hk);

    // The loads in order of need: G and beta of the block's value heads (a warp per head; DCP_HPW <= 4), the Q rows of the warp's row
    // block as A fragments, then K into shared memory (its A fragments are read from there: K is not loaded twice).
    const bool scans = warp < DCP_HPW;
    const dcp_u32 hScan = DCP_VALUE_HEAD(hk, r0 + (scans ? warp : 0));
    float lo = 0.0f, hi = 0.0f, betaLo = 0.0f, betaHi = 0.0f;
    if (scans)
    {
        lo = lane < nv ? p.g[(dcp_u64)(row0 + lane) * G_TS + hScan * G_HS] : 0.0f;
        hi = lane + 32 < nv ? p.g[(dcp_u64)(row0 + lane + 32) * G_TS + hScan * G_HS] : 0.0f;
        betaLo = lane < nv ? p.beta[(dcp_u64)(row0 + lane) * B_TS + hScan * B_HS] : 0.0f;
        betaHi = lane + 32 < nv ? p.beta[(dcp_u64)(row0 + lane + 32) * B_TS + hScan * B_HS] : 0.0f;
    }

    const dcp_u32 rb = warp;
    dcp_u32 ak[DCP_KB][4], aq[DCP_KB][4];
    dcp_afrags(qRows + (dcp_u64)rb * 16 * HK * DK, lane, aq);

    // K rows into shared memory (16-byte copies).
    const dcp_u32 sbase = (dcp_u32)__cvta_generic_to_shared(smem);
    for (dcp_u32 e = tid; e < DCP_CH * DK / 8; e += 128)
    {
        const dcp_u32 r = e / (DK / 8), ch = e % (DK / 8);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sbase + (r * DCP_KS + ch * 8) * 2),
                     "l"(kRows + (dcp_u64)r * HK * DK + ch * 8));
    }

    asm volatile("cp.async.commit_group;\n" ::);

    // The inclusive scan of G over each 32-row half, then the halves joined.
    if (scans)
    {
        const dcp_u32 hh = warp;
        sB[hh][lane] = betaLo;
        sB[hh][lane + 32] = betaHi;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            const float l = __shfl_up_sync(0xFFFFFFFFu, lo, o), u = __shfl_up_sync(0xFFFFFFFFu, hi, o);
            if (lane >= (dcp_u32)o)
            {
                lo += l;
                hi += u;
            }
        }

        hi += __shfl_sync(0xFFFFFFFFu, lo, 31);
        sG[hh][lane] = lo;
        sG[hh][lane + 32] = hi;
        if (lane < nv)
        {
            p.gc[(dcp_u64)(row0 + lane) * HV + hScan] = lo;
        }

        if (lane + 32 < nv)
        {
            p.gc[(dcp_u64)(row0 + lane + 32) * HV + hScan] = hi;
        }
    }

    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    // The A fragments of the warp's K rows (ldmatrix.x4: rows 0-7 / 8-15 of k 0-7, then of k 8-15).
#pragma unroll
    for (int kk = 0; kk < DCP_KB; kk++)
    {
        dcp_ldsm(sbase + ((rb * 16 + (lane & 7) + 8 * ((lane >> 3) & 1)) * DCP_KS + kk * 16 + 8 * (lane >> 4)) * 2, ak[kk]);
    }

    // K K^T and Q K^T tiles (rb, cb), cb <= rb: n8 halves nh, k in steps of 32 (one ldmatrix.x4 of 8 K rows x 32 columns = two k steps).
    float kkt[4][2][4], qkt[4][2][4];
#pragma unroll
    for (int cb = 0; cb < 4; cb++)
    {
#pragma unroll
        for (int nh = 0; nh < 2; nh++)
        {
#pragma unroll
            for (int e = 0; e < 4; e++)
            {
                kkt[cb][nh][e] = 0.0f;
                qkt[cb][nh][e] = 0.0f;
            }
        }

        if ((dcp_u32)cb > rb)
        {
            continue;
        }

#pragma unroll
        for (int nh = 0; nh < 2; nh++)
        {
            const dcp_u32 nrow = cb * 16 + nh * 8 + (lane & 7);
#pragma unroll
            for (int k2 = 0; k2 < DCP_KB / 2; k2++)
            {
                dcp_u32 b[4];
                dcp_ldsm(sbase + (nrow * DCP_KS + k2 * 32 + (lane >> 3) * 8) * 2, b);
                dcp_mma(kkt[cb][nh], ak[2 * k2], b[0], b[1]);
                dcp_mma(kkt[cb][nh], ak[2 * k2 + 1], b[2], b[3]);
                dcp_mma(qkt[cb][nh], aq[2 * k2], b[0], b[1]);
                dcp_mma(qkt[cb][nh], aq[2 * k2 + 1], b[2], b[3]);
            }
        }
    }

    __syncthreads();   // K is read; the shared memory holds L from here on

#if DCP_SOLVE_MMA
    // Per value head: P and the diagonal block of L from one exp per tile entry; X = (I + L)^-1 by blocked forward substitution over the four 16-row blocks
    // (warp r owns row block r): Z_r = E_r - sum_{q < r} L_rq X_q, X_r = (I + L_rr)^-1 Z_r. The off-diagonal products run on the
    // tensor cores in two f16 parts (hi * hi + (hi * lo + lo * hi) / LO_SCALE: ~22 bits; the A operands -L_rq straight from the K K^T
    // accumulators), X_r = D_r^-1 Z_r in dcp_stage_solve. Tb (f16) is the same up to f32 rounding of the sums.
    const dcp_u32 g = lane >> 2, t2 = (lane & 3) * 2;
    const dcp_u32 sx = (dcp_u32)__cvta_generic_to_shared(smem);
    float* sD = (float*)(smem + DCP_SMEM_X) + rb * 16 * DCP_DS;
    for (dcp_u32 hh = 0; hh < DCP_HPW; hh++)
    {
        const dcp_u32 h = DCP_VALUE_HEAD(hk, r0 + hh);
        const float* hG = sG[hh];
        const float* hB = sB[hh];
        dcp_u16* const tbHead = p.tp + dcp_tp_off(0, row0, h);
        const dcp_u32 ta = rb * 16 + g, tb = ta + 8;
        const float ga = hG[ta], gb = hG[tb], ba = hB[ta], bb = hB[tb];
        dcp_u16* rowA = p.tp + dcp_tp_off(1, row0 + ta, h);
        dcp_u16* rowB = p.tp + dcp_tp_off(1, row0 + tb, h);
#pragma unroll
        for (int cb = 0; cb < 4; cb++)
        {
            if ((dcp_u32)cb > rb)
            {
                continue;
            }

            const bool diag = (dcp_u32)cb == rb;
            float lv[2][4];
            dcp_u32 pa[2], pb[2];
#pragma unroll
            for (int nh = 0; nh < 2; nh++)
            {
                const dcp_u32 s = cb * 16 + nh * 8 + t2;
                const float2 gs = *(const float2*)(hG + s);
                const float ea0 = dcp_exp(ga - gs.x), ea1 = dcp_exp(ga - gs.y), eb0 = dcp_exp(gb - gs.x), eb1 = dcp_exp(gb - gs.y);
                const float a0 = DCP_SCALE * ea0 * qkt[cb][nh][0], a1 = DCP_SCALE * ea1 * qkt[cb][nh][1];
                const float b0 = DCP_SCALE * eb0 * qkt[cb][nh][2], b1 = DCP_SCALE * eb1 * qkt[cb][nh][3];
                pa[nh] = dcp_f2h(s <= ta ? a0 : 0.0f) | ((dcp_u32)dcp_f2h(s + 1 <= ta ? a1 : 0.0f) << 16);
                pb[nh] = dcp_f2h(s <= tb ? b0 : 0.0f) | ((dcp_u32)dcp_f2h(s + 1 <= tb ? b1 : 0.0f) << 16);
                if (diag)
                {
                    lv[nh][0] = ta < nv && s < ta ? ba * ea0 * kkt[cb][nh][0] : 0.0f;
                    lv[nh][1] = ta < nv && s + 1 < ta ? ba * ea1 * kkt[cb][nh][1] : 0.0f;
                    lv[nh][2] = tb < nv && s < tb ? bb * eb0 * kkt[cb][nh][2] : 0.0f;
                    lv[nh][3] = tb < nv && s + 1 < tb ? bb * eb1 * kkt[cb][nh][3] : 0.0f;
                }
            }

            dcp_store_p8(rowA, rowB, pa, pb, cb, lane, ta < nv, tb < nv);
            if (diag)
            {
#pragma unroll
                for (int nh = 0; nh < 2; nh++)
                {
                    *(float2*)(sD + g * DCP_DS + nh * 8 + t2) = make_float2(lv[nh][0], lv[nh][1]);
                    *(float2*)(sD + (g + 8) * DCP_DS + nh * 8 + t2) = make_float2(lv[nh][2], lv[nh][3]);
                }
            }
        }

        // D^-1 of the warp's diagonal block, by every warp at once.
        __syncwarp();
        dcp_u32 dh[4], dl[4];
        dcp_diag_inverse(sD, lane, dh, dl);
        // Z = E_rb (the identity rows of the block).
        float Z[8][4];
#pragma unroll
        for (int j = 0; j < 8; j++)
        {
#pragma unroll
            for (int e = 0; e < 4; e++)
            {
                Z[j][e] = rb * 16 + g + 8 * (e >> 1) == (dcp_u32)(j * 8) + t2 + (e & 1) ? 1.0f : 0.0f;
            }
        }

        __syncthreads();   // the previous head's planes are read; every warp's diagonal block is written
#pragma unroll
        for (int q = 0; q < 4; q++)
        {
            if (rb == (dcp_u32)q)
            {
                // (q is a constant of the unrolled loop.)
                switch (q)
                {
                case 0:
                    dcp_stage_solve<0>(p, Z, dh, dl, smem, hB, lane, tbHead, nv);
                    break;
                case 1:
                    dcp_stage_solve<1>(p, Z, dh, dl, smem, hB, lane, tbHead, nv);
                    break;
                case 2:
                    dcp_stage_solve<2>(p, Z, dh, dl, smem, hB, lane, tbHead, nv);
                    break;
                default:
                    dcp_stage_solve<3>(p, Z, dh, dl, smem, hB, lane, tbHead, nv);
                    break;
                }
            }

            __syncthreads();
            if (q < 3 && rb > (dcp_u32)q)
            {
                // -L_{rb, q} as split A fragments (the accumulator layout of an n8 pair is the A layout of one k16 block), from the
                // K K^T tile and its exps (again: holding them from the P pass spills).
                dcp_u32 lh[4], ll[4];
#pragma unroll
                for (int nh = 0; nh < 2; nh++)
                {
                    const dcp_u32 s = q * 16 + nh * 8 + t2;
                    const float2 gs = *(const float2*)(hG + s);
                    // Rows past nv: zero (s < ta always holds below the diagonal).
                    const float fa = ta < nv ? -ba : 0.0f, fb = tb < nv ? -bb : 0.0f;
                    dcp_split(fa * dcp_exp(ga - gs.x) * kkt[q][nh][0], fa * dcp_exp(ga - gs.y) * kkt[q][nh][1], lh[2 * nh], ll[2 * nh]);
                    dcp_split(fb * dcp_exp(gb - gs.x) * kkt[q][nh][2], fb * dcp_exp(gb - gs.y) * kkt[q][nh][3], lh[2 * nh + 1], ll[2 * nh + 1]);
                }

                // Z -= L_{rb, q} X_q over the columns X_q can have (s <= 16 q + 15).
#pragma unroll
                for (int jb = 0; jb <= q; jb++)
                {
                    dcp_u32 bh[4], bl[4];
                    const dcp_u32 m = lane >> 3, at = ((q * 16 + 8 * (m & 1) + (lane & 7)) * DCP_XS + jb * 16 + 8 * (m >> 1)) * 2;
                    dcp_ldsmt(sx + at, bh);
                    dcp_ldsmt(sx + DCP_CH * DCP_XS * 2 + at, bl);
                    dcp_mma(Z[2 * jb], lh, bh[0], bh[1]);
                    dcp_mma(Z[2 * jb + 1], lh, bh[2], bh[3]);
                    float cr[2][4] = {};
                    dcp_mma(cr[0], lh, bl[0], bl[1]);
                    dcp_mma(cr[1], lh, bl[2], bl[3]);
                    dcp_mma(cr[0], ll, bh[0], bh[1]);
                    dcp_mma(cr[1], ll, bh[2], bh[3]);
#pragma unroll
                    for (int e = 0; e < 4; e++)
                    {
                        Z[2 * jb][e] += cr[0][e] * (1.0f / DCP_LO_SCALE);
                        Z[2 * jb + 1][e] += cr[1][e] * (1.0f / DCP_LO_SCALE);
                    }
                }
            }
        }
    }
#else
    // P of every value head from the Q K^T registers first (they are free for the solves then).
    for (dcp_u32 hh = 0; hh < DCP_HPW; hh++)
    {
        dcp_store_p(p, qkt, sG[hh], rb, lane, row0, nv, DCP_VALUE_HEAD(hk, r0 + hh));
    }

    float* sL = (float*)smem;
    const dcp_u32 g = lane >> 2, t2 = (lane & 3) * 2;
    for (dcp_u32 hh = 0; hh < DCP_HPW; hh++)
    {
        const dcp_u32 h = DCP_VALUE_HEAD(hk, r0 + hh);
        const float* hG = sG[hh];
        const float* hB = sB[hh];
        // L rows of this warp: beta_t exp(G_t - G_s) (K K^T)_ts for s < t < nv, else zero (tiles on and below the diagonal; the solve
        // reads no entry above it).
        {
            const dcp_u32 ta = rb * 16 + g, tb = ta + 8;
            const float ga = hG[ta], gb = hG[tb], ba = hB[ta], bb = hB[tb];
#pragma unroll
            for (int cb = 0; cb < 4; cb++)
            {
                if ((dcp_u32)cb > rb)
                {
                    continue;
                }

#pragma unroll
                for (int nh = 0; nh < 2; nh++)
                {
                    const dcp_u32 s = cb * 16 + nh * 8 + t2;
                    const float2 gs = *(const float2*)(hG + s);
                    const float a0 = ba * dcp_exp(ga - gs.x) * kkt[cb][nh][0], a1 = ba * dcp_exp(ga - gs.y) * kkt[cb][nh][1];
                    const float b0 = bb * dcp_exp(gb - gs.x) * kkt[cb][nh][2], b1 = bb * dcp_exp(gb - gs.y) * kkt[cb][nh][3];
                    *(float2*)(sL + ta * DCP_LS + s) = make_float2(ta < nv && s < ta ? a0 : 0.0f, ta < nv && s + 1 < ta ? a1 : 0.0f);
                    *(float2*)(sL + tb * DCP_LS + s) = make_float2(tb < nv && s < tb ? b0 : 0.0f, tb < nv && s + 1 < tb ? b1 : 0.0f);
                }
            }
        }

        __syncthreads();
        // X = (I + L)^-1 in 32-row blocks: X00 = (I + L00)^-1, X11 = (I + L11)^-1, X10 = -X11 L10 X00. Tb = X diag(beta) for the live rows
        // (the zeros of X above the diagonal included, as the Slang kernel writes them).
        if (warp < 2)
        {
            // Diagonal blocks: lane c of warp b solves column c of X_bb by forward substitution (one partial sum per two terms). Its
            // entries below the diagonal go transposed into L's unused upper triangle of the block (X_bb[i][c] at sL[32 b + c][32 b + i]),
            // for the off-diagonal block; the unit diagonal is implicit.
            const dcp_u32 b = warp, c = lane, o = 32 * b;
            const float bc = hB[o + c];
            float x[32];
#pragma unroll
            for (int i = 0; i < 32; i++)
            {
                float a0 = i == (int)c ? 1.0f : 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                const float* li = sL + (o + i) * DCP_LS + o;
#pragma unroll
                for (int s = 0; s + 3 < i; s += 4)
                {
                    const float4 l = *(const float4*)(li + s);
                    a0 -= l.x * x[s];
                    a1 -= l.y * x[s + 1];
                    a2 -= l.z * x[s + 2];
                    a3 -= l.w * x[s + 3];
                }

#pragma unroll
                for (int s = i & ~3; s < i; s++)
                {
                    a0 -= li[s] * x[s];
                }

                x[i] = (a0 + a1) + (a2 + a3);
            }

#pragma unroll
            for (int i = 0; i < 32; i++)
            {
                if ((dcp_u32)i > c)
                {
                    sL[(o + c) * DCP_LS + o + i] = x[i];
                }

                if (o + i < nv)
                {
                    p.tp[dcp_tp_off(0, row0 + o + i, h) + o + c] = dcp_f2h(x[i] * bc);
                    if (b == 0)
                    {
                        p.tp[dcp_tp_off(0, row0 + i, h) + 32 + c] = 0;
                    }
                }
            }
        }

        __syncthreads();
        {
            // Y = L10 X00: lane c computes column c of rows [8 warp, 8 warp + 8) (X00 column c: rows k > c from sL[c][k], 1 at k = c).
            float* sY = (float*)(smem + DCP_SMEM_L);
            const dcp_u32 c = lane, q = warp;
            float xc[32];
#pragma unroll
            for (int k = 0; k < 32; k++)
            {
                xc[k] = (dcp_u32)k > c ? sL[c * DCP_LS + k] : (dcp_u32)k == c ? 1.0f : 0.0f;
            }

            float y[8];
#pragma unroll
            for (int r = 0; r < 8; r++)
            {
                const float* lr = sL + (32 + 8 * q + r) * DCP_LS;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
                for (int k = 0; k < 32; k += 4)
                {
                    const float4 l = *(const float4*)(lr + k);
                    a0 += l.x * xc[k];
                    a1 += l.y * xc[k + 1];
                    a2 += l.z * xc[k + 2];
                    a3 += l.w * xc[k + 3];
                }

                y[r] = (a0 + a1) + (a2 + a3);
            }

#pragma unroll
            for (int r = 0; r < 8; r++)
            {
                sY[(8 * q + r) * 33 + c] = y[r];
            }

            __syncthreads();
            // X10 = -X11 Y: rows [8 warp, 8 warp + 8) of column c (X11[r][m], m < r, at sL[32 + m][32 + r]; 1 at m = r).
            const dcp_u32 r0w = 8 * q;
            float yc[32];
#pragma unroll
            for (int m = 0; m < 32; m++)
            {
                yc[m] = sY[m * 33 + c];
            }

            const float bc = hB[c];
#pragma unroll
            for (int r = 0; r < 8; r++)
            {
                // Static indices into yc (registers): every m, the terms past the diagonal predicated off.
                const dcp_u32 rr = r0w + r;
                float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                for (int m = 0; m < 32; m += 2)
                {
                    const float x0 = (dcp_u32)m < rr ? sL[(32 + m) * DCP_LS + 32 + rr] : (dcp_u32)m == rr ? 1.0f : 0.0f;
                    const float x1 = (dcp_u32)m + 1 < rr ? sL[(33 + m) * DCP_LS + 32 + rr] : (dcp_u32)m + 1 == rr ? 1.0f : 0.0f;
                    a0 += x0 * yc[m];
                    a1 += x1 * yc[m + 1];
                }

                if (32 + rr < nv)
                {
                    p.tp[dcp_tp_off(0, row0 + 32 + rr, h) + c] = dcp_f2h(-(a0 + a1) * bc);
                }
            }
        }

        __syncthreads();   // the solve has read L before the next head's rows overwrite it
    }
#endif
}
