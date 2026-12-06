// FP4 activation rows for the FP4 GEMM (gemm_fp4_native.cu), in CUDA C++ for the CUDA provider (DeviceFeatures.BlockScaledFp4,
// compute capability 12.x, family-specific PTX for the E2M1 conversion): f32 rows X_STRIDE floats apart into groups of 128 rows of
// 128 * (K / 2 + K / 16 + 4) bytes each: the group's rows' K / 2 code bytes, its scale plane (for each 128 values of K a 1 KB block
// holding the 8 UE4M3 scales, one per 16 values, of each of its rows in row order), then the rows' f32 global scales gx.
// gx = amax(row) / (6 * 448); a 16-value group's scale is the E4M3 code of amax(group) / (6 * gx) (round to nearest), each value the
// E2M1 code of x / (scale * gx) (round to nearest even, saturating). The 8 code bytes of a group hold value i in the low nibble of
// byte i and value i + 8 in the high nibble (the NVFP4 weights' sub-block layout), so that the MMA pairs equal K positions.
// One block of Q4N_THREADS threads (default 128) per row, thread t taking the 16-value groups t, t + Q4N_THREADS, ...; requires K % 256 == 0
// and 16-byte aligned rows (X_STRIDE % 4 == 0). Where a thread has at most Q4N_CACHE_MAX groups (Q4N_GROUPS), it keeps their values in
// registers from the maximum pass to the coding pass instead of reading the row again (#1554: at 8,192 rows the rows of the down
// projection's input, 48 KB each, are evicted from L1 / L2 between the passes; the same arithmetic, the same codes).
// Q4N_BF16 (#1572): the rows are bf16 (X_STRIDE 16-bit words apart, X_STRIDE % 8 == 0), widened exactly to f32 — the dual FP4 GEMM's
// bf16 SiLU·mul store under MatrixPrecision.Reduced, read at half the bytes. Specialization macros: K, X_STRIDE, Q4N_THREADS, Q4N_BF16.
// Grid: one block per row.
#define SL_FAMILY_ARCH 1

typedef unsigned char f4n_u8;
typedef unsigned short f4n_u16;
typedef unsigned int f4n_u32;
typedef unsigned long long f4n_u64;

#define F4_XGB ((f4n_u64)128 * (K / 2 + K / 16 + 4))

#ifndef Q4N_BF16
#define Q4N_BF16 0
#endif
#if Q4N_BF16
typedef f4n_u16 q4n_in;
#else
typedef float q4n_in;
#endif

struct Q4nParams
{
    const q4n_in* x;
    f4n_u8* q;
    f4n_u32 T;
};

// E4M3 code of a non-negative value (round to nearest even, saturating at 448).
static __device__ __forceinline__ f4n_u32 q4n_e4m3(float v)
{
    f4n_u16 r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(v));
    return r & 0xFFu;
}

// The value of an E4M3 code.
static __device__ __forceinline__ float q4n_e4m3_value(f4n_u32 code)
{
    f4n_u32 e = (code >> 3) & 15u, m = code & 7u;
    return e == 0 ? (float)m * (1.0f / 512.0f) : __int_as_float((int)(((e + 120u) << 23) | (m << 20)));
}

// The value of the E2M1 code in the low nibble of c.
static __device__ __forceinline__ float q4n_e2m1_value(f4n_u32 c)
{
    // The doubled magnitudes 0, 1, 2, 3, 4, 6, 8, 12 as nibbles.
    float m = (float)((0xC8643210u >> ((c & 7u) * 4)) & 15u) * 0.5f;
    return (c & 8u) ? -m : m;
}

// The byte of two E2M1 codes: lo in the low nibble, hi in the high one.
static __device__ __forceinline__ f4n_u32 q4n_e2m1x2(float lo, float hi)
{
    f4n_u16 r;
    asm("{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %1, %2;\ncvt.u16.u8 %0, t;\n}" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
}

#ifndef Q4N_THREADS
#define Q4N_THREADS 128
#endif
// Groups per thread, and whether they stay in registers between the passes.
#define Q4N_GROUPS ((K / 16 + Q4N_THREADS - 1) / Q4N_THREADS)
#define Q4N_CACHE_MAX 4
#define Q4N_CACHE (Q4N_GROUPS <= Q4N_CACHE_MAX)

// The 16 values of group g of row xr.
static __device__ __forceinline__ void q4n_load(const q4n_in* xr, f4n_u32 g, float* v)
{
#if Q4N_BF16
    // Two 16-byte loads of 8 bf16 each; a bf16 is the high half of its f32.
    const uint4* h4 = (const uint4*)(xr + g * 16);
#pragma unroll
    for (int i = 0; i < 2; i++)
    {
        uint4 u = h4[i];
        f4n_u32 w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; j++)
        {
            v[i * 8 + j * 2] = __uint_as_float(w[j] << 16);
            v[i * 8 + j * 2 + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
        }
    }
#else
    const float4* v4 = (const float4*)(xr + g * 16);
#pragma unroll
    for (int i = 0; i < 4; i++)
    {
        float4 f = v4[i];
        v[i * 4] = f.x;
        v[i * 4 + 1] = f.y;
        v[i * 4 + 2] = f.z;
        v[i * 4 + 3] = f.w;
    }
#endif
}

// The largest magnitude of 16 values.
static __device__ __forceinline__ float q4n_amax(const float* v)
{
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++)
    {
        a = fmaxf(a, fmaxf(fmaxf(fabsf(v[i * 4]), fabsf(v[i * 4 + 1])), fmaxf(fabsf(v[i * 4 + 2]), fabsf(v[i * 4 + 3]))));
    }
    return a;
}

// Codes and scale of group g (values v, maximum a) into the row's code bytes and scale bytes.
static __device__ __forceinline__ void q4n_code(const float* v, float a, float gx, float toScale, f4n_u8* codes, f4n_u8* scales, f4n_u32 g)
{
    // Two candidate scales: the group maximum at 6 (the largest E2M1 value) and at 4 (finer steps for the other values, the maximum
    // off by at most a third); the one with the smaller squared error is kept.
    f4n_u32 code = 0, lo = 0, hi = 0;
    float best = 3.4e38f;
#pragma unroll
    for (int c = 0; c < 2; c++)
    {
        f4n_u32 cand = q4n_e4m3(a * toScale * (c == 0 ? 1.0f : 1.5f));
        float scale = q4n_e4m3_value(cand) * gx;
        float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        f4n_u32 l = 0, h = 0;
        float err = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            f4n_u32 b0 = q4n_e2m1x2(v[i] * inv, v[i + 8] * inv), b1 = q4n_e2m1x2(v[i + 4] * inv, v[i + 12] * inv);
            l |= b0 << (8 * i);
            h |= b1 << (8 * i);
            float d0 = v[i] - q4n_e2m1_value(b0) * scale, d1 = v[i + 8] - q4n_e2m1_value(b0 >> 4) * scale;
            float d2 = v[i + 4] - q4n_e2m1_value(b1) * scale, d3 = v[i + 12] - q4n_e2m1_value(b1 >> 4) * scale;
            err += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        }
        if (err < best)
        {
            best = err;
            code = cand;
            lo = l;
            hi = h;
        }
    }
    *(uint2*)(codes + g * 8) = make_uint2(lo, hi);
    scales[(g / 8) * 1024 + g % 8] = (f4n_u8)code;
}

extern "C" __global__ void __launch_bounds__(Q4N_THREADS) quantize_fp4(Q4nParams p)
{
#if !Q4N_CACHE
    __shared__ float amax[K / 16];
#endif
    __shared__ float warpMax[Q4N_THREADS / 32];
    const f4n_u32 row = blockIdx.x, tid = threadIdx.x;
    if (row >= p.T)
    {
        return;
    }

    const q4n_in* xr = p.x + (f4n_u64)row * X_STRIDE;
    float m = 0.0f;
#if Q4N_CACHE
    // All the thread's loads first (in flight together), then their maxima.
    float cv[Q4N_GROUPS][16];
    float ca[Q4N_GROUPS];
#pragma unroll
    for (int j = 0; j < Q4N_GROUPS; j++)
    {
        const f4n_u32 g = tid + j * Q4N_THREADS;
        if (g < K / 16)
        {
            q4n_load(xr, g, cv[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < Q4N_GROUPS; j++)
    {
        ca[j] = tid + j * Q4N_THREADS < K / 16 ? q4n_amax(cv[j]) : 0.0f;
        m = fmaxf(m, ca[j]);
    }
#else
    for (f4n_u32 g = tid; g < K / 16; g += Q4N_THREADS)
    {
        float v[16];
        q4n_load(xr, g, v);
        const float a = q4n_amax(v);
        amax[g] = a;
        m = fmaxf(m, a);
    }
#endif
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
    }
    if ((tid & 31) == 0)
    {
        warpMax[tid >> 5] = m;
    }
    __syncthreads();
    m = warpMax[0];
#pragma unroll
    for (int w = 1; w < Q4N_THREADS / 32; w++)
    {
        m = fmaxf(m, warpMax[w]);
    }

    // gx = m / 2688 (6 * 448): the largest group scale becomes 448, the largest E4M3 value.
    const float gx = m > 0.0f ? m * (1.0f / 2688.0f) : 1.0f;
    const float toScale = m > 0.0f ? 448.0f / m : 0.0f;
    f4n_u8* group = p.q + (f4n_u64)(row / 128) * F4_XGB;
    const f4n_u32 gr = row % 128;
    f4n_u8* codes = group + (f4n_u64)gr * (K / 2);
    f4n_u8* scales = group + (f4n_u64)128 * (K / 2) + gr * 8;
#if Q4N_CACHE
#pragma unroll
    for (int j = 0; j < Q4N_GROUPS; j++)
    {
        const f4n_u32 g = tid + j * Q4N_THREADS;
        if (g < K / 16)
        {
            q4n_code(cv[j], ca[j], gx, toScale, codes, scales, g);
        }
    }
#else
    for (f4n_u32 g = tid; g < K / 16; g += Q4N_THREADS)
    {
        float v[16];
        q4n_load(xr, g, v);
        q4n_code(v, amax[g], gx, toScale, codes, scales, g);
    }
#endif
    if (tid == 0)
    {
        *(float*)(group + (f4n_u64)128 * (K / 2 + K / 16) + gr * 4) = gx;
    }
}
