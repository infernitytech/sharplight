// Int8 implicit-GEMM convolution written in CUDA C++ for the CUDA provider (#1709; DeviceFeatures.NativeGemmInt8, NVRTC): the convolutions
// of static int8 QDQ files (Conv with the int8_codes attribute: x holds integer codes in [-128, 127], every weight row is int8 codes
// times one scale), y[n, o, oh, ow] = scale[o] * sum_k im2col(x)[pix, k] * W[o, k] (+ bias[o]), then the fused elementwise group.
//
//  conv_int8       : one mma.sync.m16n8k32 s8 per 16 output pixels x 8 output channels x 32 reduction values, exact int32 sums. GEMM view:
//                    M = output pixels (n, oh, ow), N = output channels, K tap-major (k = (kh * KW + kw) * CP + c). x is channels-last
//                    int8 [N][H][W][CP] (CP = C padded to CHUNK; the padding channels may hold anything, their weights are 0), staged by
//                    conv_int8_stage or written by the producing conv_int8's store (CI8_Y8); w is [O][KP] int8 (KP = KH * KW * CP rounded up
//                    to BK, zero codes past the taps). A block of WARPS_M x WARPS_N warps covers BM = WARPS_M * FM * 16 pixels x
//                    BN = WARPS_N * FN * 8 channels; each K step of BK = 64 or 128 values (CI8_BK, #1724) arrives by cp.async (CHUNK bytes
//                    per copy, zero-filled outside the image / past the taps / past M or O; the gather through L1) in a ring of CI8_STAGES
//                    stages with BK + 16-byte rows (conflict-free ldmatrix). Where CP is a multiple of BK a step lies in one tap, and its input
//                    offset is computed once per step.
//                    SPLIT > 1: grid z sums KPS steps each into its int32 slice of part ([SPLIT][M][O]) and counts its arrival in
//                    arrivals[tile]; the last block of a tile adds the other slices (integer sums: the result does not depend on the
//                    order), resets the counter and stores.
//                    The store: v = (float)sum * scale[o] (+ bias[o]), then CI8_EPI(v, o, r) when defined (the generated epilogue, defined
//                    before this file with CI8_EPI_FIELDS: scales, quantize / dequantize, ReLU, residual (r: the dense [N, O, HO, WO] index);
//                    one-element constants as CI8_EPI_SCALARS (float c0; ...) after n (#1740); a residual that dequantizes int8 codes
//                    reads them (const signed char* e<i>) at the channels-last index rcl = (n * HO * WO + pix) * O + o (#1924);
//                    with CI8_EPI_CODES it takes a fourth argument, the codes of a value inside the group that CI8_Y8 stores instead of y's),
//                    stored into y [N, O, HO, WO] f32 (+ n * Y_GAP: a batch-strided concatenation slice) unless CI8_Y is 0, and with CI8_Y8 as
//                    the int8 channels-last input of the next int8 convolutions (y8 [N][HO][WO][O], the value rounded and clamped: the
//                    group's output is codes). Stores are predicated (no per-lane branch after the MMAs, docs/notes/cuda.md).
//                    CI8_POOL (#1904): a max pool over the codes folded into the store (ResNet's stem → 3x3 s2 max pool). A block's M
//                    tile is then a 2-D region of conv pixels: the RH x RW pixels under a block of PBH x PBW pooled pixels (with the
//                    windows' overlap computed by both neighbours), rows in region order, past RH * RW and outside the image dead. The
//                    store puts the tile's codes into shared memory, then each pooled pixel takes the largest code of its window
//                    (__vmaxs4 over 4 channels; taps outside the image skipped, as the pool's padding), the pool's elementwise group
//                    (CI8_POOL_EPI(v, o, r, codes), r the dense [N, O, PHO, PWO] index) and stores its f32 output into y
//                    [N, O, PHO, PWO] (CI8_POOL_Y) and its codes into y8 [N][PHO][PWO][O]. The conv's own codes never reach memory.
//  conv_int8_stage : x [N, C, H, W] f32 codes (strides XS_*) to the channels-last int8 form [N][H][W][CP], 4 channels per thread
//                    (channels past C are 0); with S2D space-to-depth [N][H/2][W/2][4 * CP] (#1790: the item of a 2 x 2 block holds its
//                    pixels in the order (dy, dx, channel), so a stride-2 conv over few channels runs as a stride-1 conv over 4 * CP).
//
// Macros: C, CP, CHUNK (4, 8 or 16; CP % CHUNK == 0), H, W, O, HO, WO, KH, KW, SH, SW, PH, PW, DH, DW, KP, WARPS_M, WARPS_N, FM, FN (even),
// SPLIT, KPS, HAS_BIAS, Y_GAP, CI8_Y, CI8_Y8, CI8_BK (64), CI8_STAGES (3), CI8_B_CA (0); CI8_POOL with PKH, PKW, PSH, PSW, PPH, PPW
// (the pool's kernel, strides, leading pads), PHO, PWO (its output), PBH, PBW (pooled pixels per block), PTY, PTX (blocks per image),
// CI8_POOL_Y; the stage kernel: KERNEL_CONV_INT8_STAGE, C, CP, H, W, XS_N, XS_C, XS_H, XS_W, S2D (0).
typedef unsigned int ci8_u32;
typedef unsigned long long ci8_u64;

#ifdef KERNEL_CONV_INT8_STAGE
#ifndef S2D
#define S2D 0
#endif
struct Ci8StageParams
{
    const float* x;
    signed char* y8;
    ci8_u32 pixels;   // N * H * W
    ci8_u32 total;    // pixels * CP / 4
};

static __device__ __forceinline__ ci8_u32 ci8_code(float v)
{
    return (ci8_u32)(unsigned char)(signed char)fminf(fmaxf(rintf(v), -128.0f), 127.0f);
}

extern "C" __global__ void __launch_bounds__(256) conv_int8_stage(Ci8StageParams p)
{
    const ci8_u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i >= p.total)
    {
        return;
    }

    const ci8_u32 pix = i % p.pixels;
    const ci8_u32 c0 = (i / p.pixels) * 4u;
    const ci8_u32 n = pix / (H * W);
    const ci8_u32 r = pix - n * (H * W);
#if S2D
    // Space-to-depth (#1790): pix counts pixels in the output's order (2 x 2 blocks, (dy, dx) inside), so neighbouring threads fill whole
    // items and sectors.
    const ci8_u32 blk = r >> 2;
    const ci8_u32 h = (blk / (W / 2)) * 2 + ((r >> 1) & 1u);
    const ci8_u32 w = (blk % (W / 2)) * 2 + (r & 1u);
#else
    const ci8_u32 h = r / W;
    const ci8_u32 w = r - h * W;
#endif
    const ci8_u64 base = (ci8_u64)n * XS_N + (ci8_u64)h * XS_H + (ci8_u64)w * XS_W;
    ci8_u32 word = 0;
#pragma unroll
    for (ci8_u32 j = 0; j < 4; j++)
    {
        const ci8_u32 c = c0 + j;
        const float v = c < C ? p.x[base + (ci8_u64)c * XS_C] : 0.0f;
        word |= ci8_code(v) << (8 * j);
    }

    *(ci8_u32*)(p.y8 + (ci8_u64)pix * CP + c0) = word;
}
#else

#ifndef CI8_Y
#define CI8_Y 1
#endif
#ifndef CI8_Y8
#define CI8_Y8 0
#endif
#ifndef Y_GAP
#define Y_GAP 0
#endif
#ifndef SPLIT
#define SPLIT 1
#endif
#ifndef CI8_B_CA
#define CI8_B_CA 0
#endif
#ifndef CI8_EPI_FIELDS
#define CI8_EPI_FIELDS
#endif
#ifndef CI8_EPI_SCALARS
#define CI8_EPI_SCALARS
#endif
#ifndef CI8_POOL
#define CI8_POOL 0
#endif
#ifndef CI8_POOL_Y
#define CI8_POOL_Y 0
#endif

#define CI8_THREADS (WARPS_M * WARPS_N * 32)
#define CI8_BM (WARPS_M * FM * 16)
#define CI8_BN (WARPS_N * FN * 8)
#ifndef CI8_BK
#define CI8_BK 64
#endif
#define CI8_ROW (CI8_BK + 16)
#ifndef CI8_STAGES
#define CI8_STAGES 3
#endif
#define CI8_STAGE_BYTES ((CI8_BM + CI8_BN) * CI8_ROW)
#define CI8_HWO (HO * WO)
#define CI8_TAPS (KH * KW)
#define CI8_STEPS (KP / CI8_BK)
#define CI8_A_PER_ROW (CI8_BK / CHUNK)
#define CI8_A_PER_T (CI8_BM * CI8_A_PER_ROW / CI8_THREADS)
#define CI8_Y8_ROW (CI8_BN + 16)
#define CI8_B_COPIES (CI8_BN * (CI8_BK / 16))
#define CI8_B_PER_T ((CI8_B_COPIES + CI8_THREADS - 1) / CI8_THREADS)

static_assert(CI8_BM * CI8_A_PER_ROW % CI8_THREADS == 0, "conv_int8: A copies per thread");
static_assert(CI8_B_COPIES % CI8_THREADS == 0 || CI8_B_COPIES < CI8_THREADS, "conv_int8: B copies per thread");
static_assert(!CI8_Y8 || (CI8_BM * CI8_Y8_ROW <= CI8_STAGES * CI8_STAGE_BYTES && O % 16 == 0), "conv_int8: y8 tile");
static_assert(KP % CI8_BK == 0 && CP % CHUNK == 0 && FN % 2 == 0, "conv_int8: shapes");
#if CI8_POOL
#define CI8_RH ((PBH - 1) * PSH + PKH)
#define CI8_RW ((PBW - 1) * PSW + PKW)
static_assert(CI8_RH * CI8_RW <= CI8_BM && SPLIT == 1 && CI8_Y8 && !CI8_Y && Y_GAP == 0, "conv_int8: pool region");
#endif

struct Ci8Params
{
    const signed char* x;
    const signed char* w;
    const float* scale;
    const float* bias;
    float* y;
    int* part;            // SPLIT > 1: the int32 partial slices
    ci8_u32* arrivals;    // SPLIT > 1: one counter per output tile
    signed char* y8;      // CI8_Y8: the int8 channels-last output
    CI8_EPI_FIELDS
    ci8_u32 n;            // batch items
    CI8_EPI_SCALARS       // the store epilogue's one-element constants (float c0; ...; #1740)
};

static __device__ __forceinline__ ci8_u32 ci8_smem(const void* p)
{
    return (ci8_u32)__cvta_generic_to_shared(p);
}

// cp.async of CHUNK bytes, zero-filled where !ok (src-size 0; src must still be a valid address). Through L1 (.ca, #1724): a block's
// rows read the same input pixels at neighbouring taps, so most of a 3x3 conv's gather hits L1 (RTX 4090, ResNet-18 b8: 3x3 64→64
// 16.1 → 12.8 µs, 256→256 15.8 → 12.8 against .cg).
static __device__ __forceinline__ void ci8_cp_a(ci8_u32 dst, const void* src, bool ok)
{
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;\n" :: "r"(dst), "l"(src), "n"(CHUNK), "r"(ok ? CHUNK : 0));
}

// The weight copies: with CI8_B_CA through L1 too (#1790), else through L2 only (.cg). The blocks of an SM read the same weight rows (all
// blocks of a column tile do), so L1 serves most of them. ResNet-18 QDQ on the RTX 4090: the 7x7 stem ([64][256] weights, 784 blocks at
// batch 8) spent a third of its time on the .cg weight stream (harness b8 23.6 µs, without weight copies 15.4); whole network b8 0.263 → 0.252 ms.
static __device__ __forceinline__ void ci8_cp16(ci8_u32 dst, const void* src, bool ok)
{
#if CI8_B_CA
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0));
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0));
#endif
}

static __device__ __forceinline__ void ci8_commit()
{
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
static __device__ __forceinline__ void ci8_wait()
{
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

static __device__ __forceinline__ void ci8_ldsm4(ci8_u32 addr, ci8_u32& r0, ci8_u32& r1, ci8_u32& r2, ci8_u32& r3)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

static __device__ __forceinline__ void ci8_mma(int* c, const ci8_u32* a, ci8_u32 b0, ci8_u32 b1)
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Predicated stores (live: store, else nothing).
static __device__ __forceinline__ void ci8_st1(float* a, float v, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q st.global.f32 [%0], %1;\n}\n" :: "l"(a), "f"(v), "r"((ci8_u32)live) : "memory");
}

static __device__ __forceinline__ void ci8_st2i_cg(int* a, int v0, int v1, bool live)
{
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %3, 0;\n @q st.global.cg.v2.s32 [%0], {%1, %2};\n}\n"
                 :: "l"(a), "r"(v0), "r"(v1), "r"((ci8_u32)live) : "memory");
}

static __device__ __forceinline__ ci8_u32 ci8_byte(float v)
{
    return (ci8_u32)(unsigned char)(signed char)fminf(fmaxf(rintf(v), -128.0f), 127.0f);
}

extern "C" __global__ void __launch_bounds__(CI8_THREADS) conv_int8(Ci8Params p)
{
    extern __shared__ __align__(16) unsigned char ci8_shared[];
    const ci8_u32 tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const ci8_u32 wm = warp % WARPS_M, wn = warp / WARPS_M;
    const ci8_u32 M = p.n * CI8_HWO;
    const ci8_u32 m0 = blockIdx.x * CI8_BM, o0 = blockIdx.y * CI8_BN;
    const ci8_u32 s0 = blockIdx.z * KPS;
    const ci8_u32 steps = min((ci8_u32)KPS, (ci8_u32)CI8_STEPS - s0);
#ifndef CI8_ROTATE
#define CI8_ROTATE 1
#endif
    // Each block starts its K steps at its own offset (and wraps around): the blocks of one wave run in step, so without it every block
    // of a column (row) tile requests the same weight (pixel) lines at once. The int32 sums do not depend on the order.
    const ci8_u32 rot = CI8_ROTATE ? (blockIdx.x * 5u + blockIdx.y * 3u) % steps : 0u;
    auto stepAt = [&](ci8_u32 t) { const ci8_u32 u = t + rot; return s0 + (u >= steps ? u - steps : u); };
    const ci8_u32 base = ci8_smem(ci8_shared);

#if CI8_POOL
    // The block's pooled pixels (PBH x PBW of image pn) and the origin of the conv region under their windows.
    const ci8_u32 pn = blockIdx.x / (PTY * PTX);
    const ci8_u32 ptile = blockIdx.x - pn * (PTY * PTX);
    const ci8_u32 pty = ptile / PTX, ptx = ptile - pty * PTX;
    const int poh0 = (int)(pty * PBH * PSH) - PPH, pow0 = (int)(ptx * PBW * PSW) - PPW;
#endif
    // Tile row r's output pixel (n, pix = oh * WO + ow); false (and pixel 0) for a dead row: past M, or with CI8_POOL past the region or
    // outside the image.
    auto rowPixel = [&](ci8_u32 r, ci8_u32& n, ci8_u32& pix) -> bool
    {
#if CI8_POOL
        const ci8_u32 rh = r / CI8_RW, rw = r - rh * CI8_RW;
        const int oh = poh0 + (int)rh, ow = pow0 + (int)rw;
        const bool ok = r < CI8_RH * CI8_RW && pn < p.n && (ci8_u32)oh < (ci8_u32)HO && (ci8_u32)ow < (ci8_u32)WO;
        n = ok ? pn : 0u;
        pix = ok ? (ci8_u32)oh * WO + (ci8_u32)ow : 0u;
        return ok;
#else
        const ci8_u32 m = m0 + r;
        const bool ok = m < M;
        const ci8_u32 mm = ok ? m : 0u;
        n = mm / CI8_HWO;
        pix = mm - n * CI8_HWO;
        return ok;
#endif
    };

    // The pixel rows this thread copies (fixed across steps): their input origin and batch offset; dead rows start far outside the image.
    int ih0[CI8_A_PER_T], iw0[CI8_A_PER_T];
    ci8_u64 xb[CI8_A_PER_T];
#pragma unroll
    for (int i = 0; i < CI8_A_PER_T; i++)
    {
        const ci8_u32 idx = tid + i * CI8_THREADS;
        ci8_u32 n, pix;
        const bool ok = rowPixel(idx / CI8_A_PER_ROW, n, pix);
        const ci8_u32 oh = pix / WO;
        const ci8_u32 ow = pix - oh * WO;
        ih0[i] = ok ? (int)(oh * SH) - PH : -(1 << 20);
        iw0[i] = (int)(ow * SW) - PW;
        xb[i] = (ci8_u64)n * (H * W) * CP;
    }

#if CP % CI8_BK == 0
    // Every K step lies in one tap (#1724): the step's input offset is the same for all rows (computed once per step), each row only
    // checks its bounds. xa: the row's window origin at tap 0 (formed, never read, where it lies outside the image).
    const signed char* xa[CI8_A_PER_T];
#pragma unroll
    for (int i = 0; i < CI8_A_PER_T; i++)
    {
        const ci8_u32 j = (tid + i * CI8_THREADS) % CI8_A_PER_ROW;
        xa[i] = p.x + (long long)xb[i] + ((long long)ih0[i] * W + iw0[i]) * CP + j * CHUNK;
    }
#endif

    auto loadA = [&](ci8_u32 st, ci8_u32 step)
    {
        const ci8_u32 sa = base + st * CI8_STAGE_BYTES;
#if CP % CI8_BK == 0
        const ci8_u32 tap = step * CI8_BK / CP;
        const ci8_u32 c = step * CI8_BK - tap * CP;
        const ci8_u32 kh = tap / KW, kw = tap - kh * KW;
        const int dh = (int)(kh * DH), dw = (int)(kw * DW);
        const long long off = ((long long)dh * W + dw) * CP + c;
#pragma unroll
        for (int i = 0; i < CI8_A_PER_T; i++)
        {
            const ci8_u32 idx = tid + i * CI8_THREADS;
            const ci8_u32 r = idx / CI8_A_PER_ROW, j = idx % CI8_A_PER_ROW;
            const bool ok = (ci8_u32)(ih0[i] + dh) < (ci8_u32)H && (ci8_u32)(iw0[i] + dw) < (ci8_u32)W;
            ci8_cp_a(sa + r * CI8_ROW + j * CHUNK, ok ? xa[i] + off : p.x, ok);
        }
#else
#pragma unroll
        for (int i = 0; i < CI8_A_PER_T; i++)
        {
            const ci8_u32 idx = tid + i * CI8_THREADS;
            const ci8_u32 r = idx / CI8_A_PER_ROW, j = idx % CI8_A_PER_ROW;
            const ci8_u32 k = step * CI8_BK + j * CHUNK;
            const ci8_u32 tap = k / CP;
            const ci8_u32 c = k - tap * CP;
            const ci8_u32 kh = tap / KW;
            const ci8_u32 kw = tap - kh * KW;
            const int ih = ih0[i] + (int)(kh * DH);
            const int iw = iw0[i] + (int)(kw * DW);
            const bool ok = tap < CI8_TAPS && (ci8_u32)ih < (ci8_u32)H && (ci8_u32)iw < (ci8_u32)W;
            const signed char* src = ok ? p.x + xb[i] + ((ci8_u64)ih * W + (ci8_u32)iw) * CP + c : p.x;
            ci8_cp_a(sa + r * CI8_ROW + j * CHUNK, src, ok);
        }
#endif
    };

    auto loadB = [&](ci8_u32 st, ci8_u32 step)
    {
        const ci8_u32 sb = base + st * CI8_STAGE_BYTES + CI8_BM * CI8_ROW;
#pragma unroll
        for (int i = 0; i < CI8_B_PER_T; i++)
        {
            const ci8_u32 idx = tid + i * CI8_THREADS;
            if (CI8_B_COPIES < CI8_THREADS && idx >= CI8_B_COPIES)
            {
                break;   // more threads than weight copies (CI8_POOL's 16-warp blocks)
            }

            const ci8_u32 r = idx / (CI8_BK / 16), j = idx % (CI8_BK / 16);
            const ci8_u32 o = o0 + r;
            const bool ok = o < O;
            ci8_cp16(sb + r * CI8_ROW + j * 16, p.w + (ci8_u64)(ok ? o : 0u) * KP + step * CI8_BK + j * 16, ok);
        }
    };

    int acc[FM][FN][4];
#pragma unroll
    for (int i = 0; i < FM; i++)
    {
#pragma unroll
        for (int j = 0; j < FN; j++)
        {
#pragma unroll
            for (int q = 0; q < 4; q++)
            {
                acc[i][j][q] = 0;
            }
        }
    }

#pragma unroll
    for (ci8_u32 s = 0; s < CI8_STAGES - 1; s++)
    {
        if (s < steps)
        {
            loadA(s, stepAt(s));
            loadB(s, stepAt(s));
        }

        ci8_commit();
    }

    for (ci8_u32 t = 0; t < steps; t++)
    {
        ci8_wait<CI8_STAGES - 2>();
        __syncthreads();
        const ci8_u32 next = t + CI8_STAGES - 1;
        if (next < steps)
        {
            const ci8_u32 at = stepAt(next);
            loadA(next % CI8_STAGES, at);
            loadB(next % CI8_STAGES, at);
        }

        ci8_commit();
        const ci8_u32 sa = base + (t % CI8_STAGES) * CI8_STAGE_BYTES;
        const ci8_u32 sb = sa + CI8_BM * CI8_ROW;
#pragma unroll
        for (ci8_u32 kk = 0; kk < CI8_BK / 32; kk++)
        {
            ci8_u32 a[FM][4];
#pragma unroll
            for (int i = 0; i < FM; i++)
            {
                const ci8_u32 row = wm * FM * 16 + i * 16 + (lane & 15u);
                ci8_ldsm4(sa + row * CI8_ROW + kk * 32 + (lane >> 4) * 16, a[i][0], a[i][1], a[i][2], a[i][3]);
            }

            ci8_u32 b[FN][2];
#pragma unroll
            for (int j = 0; j < FN / 2; j++)
            {
                const ci8_u32 row = wn * FN * 8 + j * 16 + (lane & 7u) + ((lane >> 4) << 3);
                ci8_ldsm4(sb + row * CI8_ROW + kk * 32 + ((lane >> 3) & 1u) * 16, b[2 * j][0], b[2 * j][1], b[2 * j + 1][0], b[2 * j + 1][1]);
            }

#pragma unroll
            for (int i = 0; i < FM; i++)
            {
#pragma unroll
                for (int j = 0; j < FN; j++)
                {
                    ci8_mma(acc[i][j], a[i], b[j][0], b[j][1]);
                }
            }
        }
    }

    ci8_wait<0>();
    const ci8_u32 g = lane >> 2, tig = lane & 3u;

#if SPLIT > 1
    {
        // This split's slice, then the tile's last block adds the others.
        int* slice = p.part + (ci8_u64)blockIdx.z * M * O;
#pragma unroll
        for (int i = 0; i < FM; i++)
        {
#pragma unroll
            for (int j = 0; j < FN; j++)
            {
#pragma unroll
                for (int h = 0; h < 2; h++)
                {
                    const ci8_u32 m = m0 + wm * FM * 16 + i * 16 + g + h * 8;
                    const ci8_u32 o = o0 + wn * FN * 8 + j * 8 + tig * 2;
                    const bool live = m < M && o < O;
                    ci8_st2i_cg(slice + (ci8_u64)(live ? m : 0u) * O + (live ? o : 0u), acc[i][j][2 * h], acc[i][j][2 * h + 1], live);
                }
            }
        }

        __threadfence();
        __syncthreads();
        __shared__ ci8_u32 ci8_last;
        if (tid == 0)
        {
            const ci8_u32 tile = blockIdx.y * gridDim.x + blockIdx.x;
            const ci8_u32 arrived = atomicAdd(p.arrivals + tile, 1u);
            ci8_last = arrived == gridDim.z - 1;
            if (ci8_last)
            {
                p.arrivals[tile] = 0;
            }
        }

        __syncthreads();
        if (!ci8_last)
        {
            return;
        }

        __threadfence();
        for (ci8_u32 z = 0; z < gridDim.z; z++)
        {
            if (z == blockIdx.z)
            {
                continue;
            }

            const int* other = p.part + (ci8_u64)z * M * O;
#pragma unroll
            for (int i = 0; i < FM; i++)
            {
#pragma unroll
                for (int j = 0; j < FN; j++)
                {
#pragma unroll
                    for (int h = 0; h < 2; h++)
                    {
                        const ci8_u32 m = m0 + wm * FM * 16 + i * 16 + g + h * 8;
                        const ci8_u32 o = o0 + wn * FN * 8 + j * 8 + tig * 2;
                        const bool live = m < M && o < O;
                        const int2 v = __ldcg((const int2*)(other + (ci8_u64)(live ? m : 0u) * O + (live ? o : 0u)));
                        acc[i][j][2 * h] += v.x;
                        acc[i][j][2 * h + 1] += v.y;
                    }
                }
            }
        }
    }
#endif

#if CI8_Y8
    // The codes of the tile go through shared memory (rows of BN bytes, CI8_Y8_ROW apart), so y8's rows are stored 16 bytes at a time.
    __syncthreads();
#endif
#pragma unroll
    for (int i = 0; i < FM; i++)
    {
#pragma unroll
        for (int j = 0; j < FN; j++)
        {
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                const ci8_u32 lr = wm * FM * 16 + i * 16 + g + h * 8;
                const ci8_u32 oe = o0 + wn * FN * 8 + j * 8 + tig * 2;
                ci8_u32 n, pix;
                const bool live = rowPixel(lr, n, pix) && oe < O;   // O is even: both channels of the pair or neither
                float out[2];
#pragma unroll
                for (int e = 0; e < 2; e++)
                {
                    const ci8_u32 o = live ? oe + e : 0u;
                    float v = (float)acc[i][j][2 * h + e] * p.scale[o];
#if HAS_BIAS
                    v += p.bias[o];
#endif
#ifdef CI8_EPI
                    const ci8_u64 r = ((ci8_u64)n * O + o) * CI8_HWO + pix;
                    // The channels-last index [N][HO][WO][O] (a residual read from int8 codes, #1924).
                    const ci8_u64 rcl = ((ci8_u64)n * CI8_HWO + pix) * O + o;
                    (void)rcl;
#ifdef CI8_EPI_CODES
                    float code;
                    v = CI8_EPI(v, o, r, code);
#else
                    v = CI8_EPI(v, o, r);
                    const float code = v;
#endif
#else
                    const float code = v;
#endif
                    out[e] = code;
#if CI8_Y
                    ci8_st1(p.y + (ci8_u64)n * ((ci8_u64)O * CI8_HWO + Y_GAP) + (ci8_u64)o * CI8_HWO + pix, v, live);
#endif
                }
#if CI8_Y8
                const ci8_u32 at = lr * CI8_Y8_ROW + (oe - o0);
                asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(base + at), "h"((unsigned short)(ci8_byte(out[0]) | (ci8_byte(out[1]) << 8))) : "memory");
#else
                (void)out;
#endif
            }
        }
    }

#if CI8_POOL
    // The pool over the tile's codes (all 4 bytes of a word are channels of one pixel, O % 16 == 0), then the pool's group. Consecutive
    // threads take consecutive pooled columns of one channel quad, so each channel's f32 stores cover runs of PBW floats.
    __syncthreads();
    for (ci8_u32 idx = tid; idx < PBH * PBW * (CI8_BN / 4); idx += CI8_THREADS)
    {
        const ci8_u32 pw = idx % PBW, q = (idx / PBW) % (CI8_BN / 4), ph = idx / (PBW * (CI8_BN / 4));
        const ci8_u32 gph = pty * PBH + ph, gpw = ptx * PBW + pw, oq = o0 + q * 4u;
        const bool live = pn < p.n && gph < PHO && gpw < PWO && oq < O;
        ci8_u32 mx = 0x80808080u;
        bool any = false;
#pragma unroll
        for (ci8_u32 kh = 0; kh < PKH; kh++)
        {
            const ci8_u32 rh = ph * PSH + kh;
            const bool inH = (ci8_u32)(poh0 + (int)rh) < (ci8_u32)HO;
#pragma unroll
            for (ci8_u32 kw = 0; kw < PKW; kw++)
            {
                const ci8_u32 rw = pw * PSW + kw;
                const bool in = inH && (ci8_u32)(pow0 + (int)rw) < (ci8_u32)WO;
                ci8_u32 word;
                asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(word) : "r"(base + (rh * CI8_RW + rw) * CI8_Y8_ROW + q * 4u));
                mx = in ? __vmaxs4(mx, word) : mx;
                any |= in;
            }
        }

        const ci8_u32 nc = live ? pn : 0u;
        const ci8_u32 ppix = live ? gph * PWO + gpw : 0u;
        ci8_u32 codes = 0;
#pragma unroll
        for (ci8_u32 e = 0; e < 4; e++)
        {
            const ci8_u32 o = live ? oq + e : 0u;
            // The window's largest code (the pool's lowest f32 for a window without taps, as PoolWindowMax).
            float v = any ? (float)(int)(signed char)(mx >> (8u * e)) : -3.4028235e38f;
            const ci8_u64 r = ((ci8_u64)nc * O + o) * (PHO * PWO) + ppix;
            float code;
            v = CI8_POOL_EPI(v, o, r, code);
#if CI8_POOL_Y
            ci8_st1(p.y + r, v, live);
#else
            (void)v;
#endif
            codes |= ci8_byte(code) << (8u * e);
        }

        asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q st.global.u32 [%0], %1;\n}\n"
                     :: "l"(p.y8 + ((ci8_u64)nc * (PHO * PWO) + ppix) * O + (live ? oq : 0u)), "r"(codes), "r"((ci8_u32)live) : "memory");
    }
#elif CI8_Y8
    __syncthreads();
    for (ci8_u32 idx = tid; idx < CI8_BM * (CI8_BN / 16); idx += CI8_THREADS)
    {
        const ci8_u32 r = idx / (CI8_BN / 16), j = idx % (CI8_BN / 16);
        const ci8_u32 m = m0 + r, o = o0 + j * 16;
        const bool live = m < M && o < O;   // O % 16 == 0: whole 16-channel items
        ci8_u32 v0, v1, v2, v3;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "r"(base + r * CI8_Y8_ROW + j * 16));
        asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %5, 0;\n @q st.global.v4.u32 [%0], {%1,%2,%3,%4};\n}\n"
                     :: "l"(p.y8 + (ci8_u64)(live ? m : 0u) * O + (live ? o : 0u)), "r"(v0), "r"(v1), "r"(v2), "r"(v3), "r"((ci8_u32)live) : "memory");
    }
#endif
}
#endif
