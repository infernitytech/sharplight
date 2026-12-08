// Chunk preparation of the chunked gated delta rule (chunked.slang's delta_chunk_prep, gated delta rule form) in CUDA C++ for the CUDA
// provider (#2312). Same operands and results (see chunked.slang's header): per chunk of 64 rows and value head, G (the chunk-local
// inclusive cumulative log decay, into gc), Tb = (I + L)^-1 diag(beta) and P (lower incl. diagonal SCALE exp(G_t - G_s) q_t . k_s) as f16
// planes, with L = strictly lower beta_t exp(G_t - G_s) k_t . k_s. The work is laid out for several resident blocks per SM (the Slang
// kernel's 53 KB of shared memory kept one 256-thread block per SM, whose phases then ran one after the other: 59 us per Qwen3.8-27B
// layer at 2,048 rows on the RTX PRO 6000):
// - a block (4 warps) serves DCP_HPW value heads of one key head (K K^T and Q K^T are per key head) for one chunk of one run;
// - K is staged once into shared memory (cp.async, rows padded to DK + 8 halves: ldmatrix without bank conflicts); warp w computes row
//   block w of K K^T and Q K^T (tiles on and below the diagonal) with mma.m16n8k16 (f16 x f16 + f32), its A operands (K and Q rows) loaded
//   straight from the planes, and keeps the tiles in registers;
// - per value head, every warp writes its rows of L (f32) into the same shared memory (K is no longer needed), then warps 0 and 1 solve
//   the 64 columns of X = (I + L)^-1 by forward substitution (one column per lane in registers, four partial sums; row i of L is read
//   as float4 broadcasts) and store Tb, while warps 2 and 3 store their rows of P from their Q K^T registers (warps 0 and 1 store theirs
//   after the solve).
// Values: the same formulas, f32 throughout, the same exp (ex2.approx of x log2 e) and f16 roundings; sums of other order (the scan of
// G, the solve's partial sums), so f32 rounding differences.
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
#define DCP_SMEM ((DCP_SMEM_K > DCP_SMEM_L ? DCP_SMEM_K : DCP_SMEM_L) + DCP_SMEM_Y)

#if (DK != 64 && DK != 128) || (HV % HK) != 0 || ((HV / HK) % DCP_HPW) != 0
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
    // Chunk c covers the run's rows [c * 64 - shift, (c + 1) * 64 - shift), the first one from row 0 (chunked.slang chunk_shift).
#if SNAPSHOT
    const int snapK = p.snaps[z * 2];
    const dcp_u32 shift = snapK > 0 ? (DCP_CH - (dcp_u32)snapK % DCP_CH) % DCP_CH : 0u;
#else
    const dcp_u32 shift = 0;
#endif
    const dcp_u32 start = c == 0 ? 0u : c * DCP_CH - shift;
    if (start >= n || n < CHUNK_MIN)
    {
        return;
    }

    const dcp_u32 row0 = runFirst + start;
    const dcp_u32 nv = min((c + 1) * DCP_CH - shift, n) - start;
    const dcp_u16* kRows = p.qk + dcp_qk_off(1, row0, hk);
    const dcp_u16* qRows = p.qk + dcp_qk_off(0, row0, hk);

    // K rows into shared memory (16-byte copies).
    const dcp_u32 sbase = (dcp_u32)__cvta_generic_to_shared(smem);
    for (dcp_u32 e = tid; e < DCP_CH * DK / 8; e += 128)
    {
        const dcp_u32 r = e / (DK / 8), ch = e % (DK / 8);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sbase + (r * DCP_KS + ch * 8) * 2),
                     "l"(kRows + (dcp_u64)r * HK * DK + ch * 8));
    }

    asm volatile("cp.async.commit_group;\n" ::);

    // G and beta of the block's value heads (a warp per head): an inclusive scan over each 32-row half, then the halves joined.
    for (dcp_u32 hh = warp; hh < DCP_HPW; hh += 4)
    {
        const dcp_u32 h = DCP_VALUE_HEAD(hk, r0 + hh);
        float lo = lane < nv ? p.g[(dcp_u64)(row0 + lane) * G_TS + h * G_HS] : 0.0f;
        float hi = lane + 32 < nv ? p.g[(dcp_u64)(row0 + lane + 32) * G_TS + h * G_HS] : 0.0f;
        sB[hh][lane] = lane < nv ? p.beta[(dcp_u64)(row0 + lane) * B_TS + h * B_HS] : 0.0f;
        sB[hh][lane + 32] = lane + 32 < nv ? p.beta[(dcp_u64)(row0 + lane + 32) * B_TS + h * B_HS] : 0.0f;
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
            p.gc[(dcp_u64)(row0 + lane) * HV + h] = lo;
        }

        if (lane + 32 < nv)
        {
            p.gc[(dcp_u64)(row0 + lane + 32) * HV + h] = hi;
        }
    }

    // Row block rb = warp: the A fragments of its K and Q rows.
    const dcp_u32 rb = warp;
    dcp_u32 ak[DCP_KB][4], aq[DCP_KB][4];
    dcp_afrags(kRows + (dcp_u64)rb * 16 * HK * DK, lane, ak);
    dcp_afrags(qRows + (dcp_u64)rb * 16 * HK * DK, lane, aq);

    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();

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
}
