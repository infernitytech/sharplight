// Completes the FP4 activation rows (ActivationCode.Fp4, the layout of quantize_fp4.cu: groups of 128 rows of 128 * (K / 2 + K / 16 + 4)
// bytes) that the dual FP4 GEMM's F4_QOUT store wrote (gemm_fp4_native.cu, #1126): their codes, each 16-value group coded against its own
// exact f32 scale (K / 16 per row, dense). The row's global scale gx = max scale / 448, so its largest group's scale becomes 448 as in
// quantize_fp4, and each group's E4M3 scale is the E4M3 code of scale / gx (round to nearest even). A file of its own: the CUDA provider
// loads a source's first kernel. One warp per row (8 groups per lane and step), four rows per block of 128 threads (a block per row left
// most threads idle: K / 64 of them read; 19.3 -> 6.8 us per Qwen3-30B-A3B layer at 16,384 rows of 768, #1160); requires K % 256 == 0.
// Specialization macro: K. Grid: one block per Q4N_ROWS rows.
#define SL_FAMILY_ARCH 1

typedef unsigned char f4n_u8;
typedef unsigned short f4n_u16;
typedef unsigned int f4n_u32;
typedef unsigned long long f4n_u64;

#define F4_XGB ((f4n_u64)128 * (K / 2 + K / 16 + 4))
#define Q4N_THREADS 128
#define Q4N_ROWS (Q4N_THREADS / 32)

// E4M3 code of a non-negative value (round to nearest even, saturating at 448).
static __device__ __forceinline__ f4n_u32 q4n_e4m3(float v)
{
    f4n_u16 r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(v));
    return r & 0xFFu;
}

struct Q4nRescaleParams
{
    const float* s;
    f4n_u8* q;
    f4n_u32 T;
};

extern "C" __global__ void __launch_bounds__(Q4N_THREADS) fp4_rescale(Q4nRescaleParams p)
{
    const f4n_u32 lane = threadIdx.x & 31, row = blockIdx.x * Q4N_ROWS + (threadIdx.x >> 5);
    if (row >= p.T)
    {
        return;
    }

    const float4* sr = (const float4*)(p.s + (f4n_u64)row * (K / 16));
    float m = 0.0f;
    for (f4n_u32 o = lane; o < K / 64; o += 32)
    {
        float4 w = sr[o];
        m = fmaxf(m, fmaxf(fmaxf(w.x, w.y), fmaxf(w.z, w.w)));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
    }

    // The largest scale becomes 448: gx = m / 448 (quantize_fp4's amax(row) / 2688 when the largest group takes the scale at 6).
    // Explicit roundings: quantize_fp4.cu's Q4N_EXACT form computes the same scales (#1476).
    const float gx = m > 0.0f ? __fmul_rn(m, 1.0f / 448.0f) : 1.0f;
    const float toScale = m > 0.0f ? __fdiv_rn(448.0f, m) : 0.0f;
    f4n_u8* group = p.q + (f4n_u64)(row / 128) * F4_XGB;
    const f4n_u32 gr = row % 128;
    for (f4n_u32 o = lane; o < K / 128; o += 32)
    {
        float4 w0 = sr[2 * o], w1 = sr[2 * o + 1];
        float h[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
        f4n_u32 lo = 0, hi = 0;
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            lo |= q4n_e4m3(__fmul_rn(h[i], toScale)) << (8 * i);
            hi |= q4n_e4m3(__fmul_rn(h[i + 4], toScale)) << (8 * i);
        }
        *(uint2*)(group + (f4n_u64)128 * (K / 2) + o * 1024 + gr * 8) = make_uint2(lo, hi);
    }
    if (lane == 0)
    {
        *(float*)(group + (f4n_u64)128 * (K / 2 + K / 16) + gr * 4) = gx;
    }
}
