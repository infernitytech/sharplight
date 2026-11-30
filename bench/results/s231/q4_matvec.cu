// Q4_0 split-K matvec layouts (#437): the engine's half-block step on the stored 18-byte blocks (A) against a repacked row
// [K/32 f16 scales][K/2 code bytes] read as 8-byte half blocks (B) or 16-byte whole blocks (C). Same reduction scheme as matvec_sk.
// /usr/local/cuda/bin/nvcc -O3 -gencode arch=compute_120,code=sm_120 q4_matvec.cu -o q4_matvec && ./q4_matvec   (benchmarks section 231)
#include <cstdio>
#include <cstdint>
#include <cuda_fp16.h>
#include <vector>
#include <cstdlib>
#include <cmath>

template <int ROWS, int THREADS, int K>
__global__ void __launch_bounds__(THREADS) mv_a(const uint8_t* __restrict__ w, const float* __restrict__ x, float* y, int N)
{
    constexpr int RB = K / 32 * 18;
    int tid = threadIdx.x, row0 = blockIdx.x * ROWS;
    float acc[ROWS] = {};
    for (int u = tid; u < K / 16; u += THREADS)
    {
        const float4* xp = (const float4*)(x + (u >> 1) * 32 + (u & 1) * 8);
        float4 a0 = xp[0], a1 = xp[1], b0 = xp[4], b1 = xp[5];
        float xa[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, xb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
        for (int r = 0; r < ROWS; r++)
        {
            const uint8_t* blk = w + (size_t)(row0 + r) * RB + (u >> 1) * 18;
            float d = __half2float(*(const __half*)blk);
            const uint16_t* q = (const uint16_t*)(blk + 2 + (u & 1) * 8);
            uint32_t w0 = q[0] | (uint32_t(q[1]) << 16), w1 = q[2] | (uint32_t(q[3]) << 16);
            float s = 0;
#pragma unroll
            for (int i = 0; i < 4; i++)
            {
                s += d * (float((w0 >> (8 * i)) & 15) - 8) * xa[i] + d * (float((w1 >> (8 * i)) & 15) - 8) * xa[4 + i];
                s += d * (float((w0 >> (8 * i + 4)) & 15) - 8) * xb[i] + d * (float((w1 >> (8 * i + 4)) & 15) - 8) * xb[4 + i];
            }
            acc[r] += s;
        }
    }
    __shared__ float part[ROWS][THREADS / 32];
#pragma unroll
    for (int r = 0; r < ROWS; r++)
    {
        float v = acc[r];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
        if ((tid & 31) == 0) part[r][tid / 32] = v;
    }
    __syncthreads();
    if (tid < ROWS)
    {
        float s = 0;
        for (int i = 0; i < THREADS / 32; i++) s += part[tid][i];
        y[row0 + tid] = s;
    }
}

// Repacked: row = [K/32 halves][K/2 bytes]; STEP 16 (8-byte code loads) or 32 (16-byte loads).
template <int ROWS, int THREADS, int K, int STEP>
__global__ void __launch_bounds__(THREADS) mv_r(const uint8_t* __restrict__ w, const float* __restrict__ x, float* y, int N)
{
    constexpr int RB = K / 32 * 18;
    int tid = threadIdx.x, row0 = blockIdx.x * ROWS;
    float acc[ROWS] = {};
    for (int u = tid; u < K / STEP; u += THREADS)
    {
        int blkI = STEP == 16 ? u >> 1 : u;
#pragma unroll
        for (int r = 0; r < ROWS; r++)
        {
            const uint8_t* rowp = w + (size_t)(row0 + r) * RB;
            float d = __half2float(((const __half*)rowp)[blkI]);
            const uint8_t* codes = rowp + K / 16 + blkI * 16;
            float s = 0;
            if (STEP == 16)
            {
                uint2 c = *(const uint2*)(codes + (u & 1) * 8);
                const float4* xp = (const float4*)(x + blkI * 32 + (u & 1) * 8);
                float4 a0 = xp[0], a1 = xp[1], b0 = xp[4], b1 = xp[5];
                float xa[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, xb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
                for (int i = 0; i < 4; i++)
                {
                    s += d * (float((c.x >> (8 * i)) & 15) - 8) * xa[i] + d * (float((c.y >> (8 * i)) & 15) - 8) * xa[4 + i];
                    s += d * (float((c.x >> (8 * i + 4)) & 15) - 8) * xb[i] + d * (float((c.y >> (8 * i + 4)) & 15) - 8) * xb[4 + i];
                }
            }
            else
            {
                uint4 c = *(const uint4*)codes;
                const float4* xp = (const float4*)(x + blkI * 32);
                uint32_t cw[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
                for (int j = 0; j < 4; j++)
                {
                    float4 lo = xp[j], hi = xp[4 + j];
                    float xl[4] = {lo.x, lo.y, lo.z, lo.w}, xh[4] = {hi.x, hi.y, hi.z, hi.w};
#pragma unroll
                    for (int i = 0; i < 4; i++)
                    {
                        s += d * (float((cw[j] >> (8 * i)) & 15) - 8) * xl[i];
                        s += d * (float((cw[j] >> (8 * i + 4)) & 15) - 8) * xh[i];
                    }
                }
            }
            acc[r] += s;
        }
    }
    __shared__ float part[ROWS][THREADS / 32];
#pragma unroll
    for (int r = 0; r < ROWS; r++)
    {
        float v = acc[r];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
        if ((tid & 31) == 0) part[r][tid / 32] = v;
    }
    __syncthreads();
    if (tid < ROWS)
    {
        float s = 0;
        for (int i = 0; i < THREADS / 32; i++) s += part[tid][i];
        y[row0 + tid] = s;
    }
}

// Mean time of back-to-back launches f(c) over COPIES weight copies (together far more than L2), best of 5 rounds.
// -DCOPIES=1 times one copy over and over: the weights then come from L2 (an upper bound for an L2 prefetch).
#ifndef COPIES
#define COPIES 16
#endif
template <class F>
float timeit(F f)
{
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    float best = 1e9;
    for (int round = 0; round < 6; round++)
    {
        cudaEventRecord(a);
        for (int i = 0; i < 8 * COPIES; i++) f(i % COPIES);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        if (round > 0 && ms < best) best = ms;
    }
    return best * 1000 / (8 * COPIES);
}

template <int K, int THREADS>
void run(int N, const char* label)
{
    size_t rb = K / 32 * 18, bytes = rb * N;
    std::vector<uint8_t> h(bytes), hr(bytes);
    srand(1);
    for (int r = 0; r < N; r++)
        for (int b = 0; b < K / 32; b++)
        {
            uint8_t* blk = &h[r * rb + b * 18];
            __half d = __float2half(0.01f * (1 + rand() % 7));
            memcpy(blk, &d, 2);
            for (int i = 0; i < 16; i++) blk[2 + i] = rand();
            memcpy(&hr[r * rb + b * 2], &d, 2);
            memcpy(&hr[r * rb + K / 16 + b * 16], blk + 2, 16);
        }
    std::vector<float> hx(K);
    for (auto& v : hx) v = (rand() % 1000) / 500.0f - 1;
    uint8_t *w[COPIES], *wr[COPIES];
    float *x, *y;
    for (int c = 0; c < COPIES; c++)
    {
        cudaMalloc(&w[c], bytes);
        cudaMalloc(&wr[c], bytes);
        cudaMemcpy(w[c], h.data(), bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(wr[c], hr.data(), bytes, cudaMemcpyHostToDevice);
    }
    cudaMalloc(&x, K * 4);
    cudaMalloc(&y, N * 4 * 4);
    cudaMemcpy(x, hx.data(), K * 4, cudaMemcpyHostToDevice);
    std::vector<float> ya(N), yb(N), yc(N);
    float ta = timeit([&](int c) { mv_a<2, THREADS, K><<<N / 2, THREADS>>>(w[c], x, y, N); });
    cudaMemcpy(ya.data(), y, N * 4, cudaMemcpyDeviceToHost);
    float tb = timeit([&](int c) { mv_r<2, THREADS, K, 16><<<N / 2, THREADS>>>(wr[c], x, y, N); });
    cudaMemcpy(yb.data(), y, N * 4, cudaMemcpyDeviceToHost);
    float tc = timeit([&](int c) { mv_r<2, THREADS / 2, K, 32><<<N / 2, THREADS / 2>>>(wr[c], x, y, N); });
    float tc2 = timeit([&](int c) { mv_r<2, THREADS, K, 32><<<N / 2, THREADS>>>(wr[c], x, y, N); });
    cudaMemcpy(yc.data(), y, N * 4, cudaMemcpyDeviceToHost);
    float ta1 = timeit([&](int c) { mv_a<1, THREADS, K><<<N, THREADS>>>(w[c], x, y, N); });
    float tb4 = timeit([&](int c) { mv_r<4, THREADS, K, 16><<<N / 4, THREADS>>>(wr[c], x, y, N); });
    double e = 0, e2 = 0;
    for (int i = 0; i < N; i++) { e = fmax(e, fabs(ya[i] - yb[i])); e2 = fmax(e2, fabs(ya[i] - yc[i]) / (1e-3 + fabs(ya[i]))); }
    printf("%-22s %5.1f MB  A %6.2f us (%4.0f GB/s)  A1 %6.2f  B8 %6.2f (%4.0f)  B8x4 %6.2f  C16/%d %6.2f (%4.0f)  C16/%d %6.2f (%4.0f)  B=A %s C~A %.1g\n", label,
           bytes / 1e6, ta, bytes / ta / 1e3, ta1, tb, bytes / tb / 1e3, tb4, THREADS / 2, tc, bytes / tc / 1e3, THREADS, tc2, bytes / tc2 / 1e3, e == 0 ? "yes" : "no", e2);
    for (int c = 0; c < COPIES; c++) { cudaFree(w[c]); cudaFree(wr[c]); }
    cudaFree(x); cudaFree(y);
}

int main()
{
    run<3072, 128>(3072, "o_proj [3072->3072]");
    run<3072, 128>(9216, "qkv [3072->9216]");
    run<3072, 128>(16384, "gate+up [3072->16384]");
    run<8192, 128>(3072, "down [8192->3072]");
    run<3072, 128>(32064, "lm_head [3072->32064]");
    return 0;
}
