// L2 prefetch of o_proj's weights during the attention chain (#545), standalone model of one phi-3.5-mini q4f16 decode step on CUDA.
// Per layer (32 layers, distinct weights, ~64 MB each, so nothing survives in L2 from the previous step):
//   qkv matvec [3072->9216] -> batch (g216, ~1 us) -> attention stand-in (g32 b128, reads ATT_KB of K/V) -> o_proj [3072->3072]
//   -> add (g1) -> gate+up [3072->16384] -> down [8192->3072] -> norm (g1)
// captured into one CUDA graph. Arm "pf": after the qkv matvec a side stream launches PF_BLOCKS blocks that prefetch the first
// PF_FRAC of o_proj's weight bytes into L2 (cp.async.bulk.prefetch.L2 in CHUNK-byte pieces, or prefetch.global.L2 per 128-byte line
// with -DLINE); o_proj does not wait for it (the side stream joins the main one at the next layer's qkv matvec).
// /usr/local/cuda/bin/nvcc -O3 -gencode arch=compute_120,code=sm_120 prefetch_chain.cu -o prefetch_chain && ./prefetch_chain
#include <cstdio>
#include <cstdint>
#include <cuda_fp16.h>
#include <vector>
#include <algorithm>

#ifndef ATT_KB
#define ATT_KB 768
#endif

template <int ROWS, int THREADS, int K>
__global__ void __launch_bounds__(THREADS) mv(const uint8_t* __restrict__ w, const float* __restrict__ x, float* y)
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

// Elementwise stand-in of the batch / add / norm launches.
__global__ void ew(float* y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = y[i] * 0.999f + 0.001f;
}

// Attention stand-in: 32 heads (blocks), each reading its share of the K / V cache with a dependent reduction (latency bound like the decode kernel).
__global__ void att(const float4* __restrict__ kv, float* out, int per)
{
    float s = 0;
    const float4* p = kv + (size_t)blockIdx.x * per;
    for (int i = threadIdx.x; i < per; i += blockDim.x) { float4 v = p[i]; s += v.x * v.y + v.z * v.w; }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    __shared__ float part[4];
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    if (threadIdx.x == 0) out[blockIdx.x] = part[0] + part[1] + part[2] + part[3];
}

// JOIN 0: the side stream joins at the next layer; 1: before the attention; 2: before o_proj.
#ifndef JOIN
#define JOIN 0
#endif
#ifndef FORK
#define FORK 0
#endif
#ifndef CHUNK
#define CHUNK 16384
#endif
__global__ void prefetch(const uint8_t* base, size_t bytes)
{
    size_t stride = (size_t)gridDim.x * blockDim.x;
#ifdef LINE
    for (size_t o = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 128; o < bytes; o += stride * 128)
        asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(base + o));
#else
    for (size_t o = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * CHUNK; o < bytes; o += stride * CHUNK)
    {
        unsigned n = (unsigned)min((size_t)CHUNK, bytes - o);
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(base + o), "r"(n) : "memory");
    }
#endif
}

__global__ void fill(uint8_t* p, size_t n, uint32_t seed)
{
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    {
        uint32_t h = (uint32_t)i * 2654435761u ^ seed;
        h ^= h >> 13; h *= 0x5bd1e995; h ^= h >> 15;
        p[i] = (i % 18 == 1) ? 0x20 : (uint8_t)h;  // f16 scale bytes stay small and finite
    }
}

constexpr int L = 32;
constexpr size_t QKV = 9216ull * 3072 / 32 * 18, O = 3072ull * 3072 / 32 * 18, GU = 16384ull * 3072 / 32 * 18, DN = 3072ull * 8192 / 32 * 18;

int main(int argc, char** argv)
{
    int pfBlocks = argc > 1 ? atoi(argv[1]) : 4;
    double pfFrac = argc > 2 ? atof(argv[2]) : 1.0;
    uint8_t *wq[L], *wo[L], *wg[L], *wd[L];
    for (int l = 0; l < L; l++)
    {
        cudaMalloc(&wq[l], QKV); cudaMalloc(&wo[l], O); cudaMalloc(&wg[l], GU); cudaMalloc(&wd[l], DN);
        fill<<<512, 256>>>(wq[l], QKV, l * 4 + 1); fill<<<512, 256>>>(wo[l], O, l * 4 + 2);
        fill<<<512, 256>>>(wg[l], GU, l * 4 + 3); fill<<<512, 256>>>(wd[l], DN, l * 4 + 4);
    }
    float *x, *y, *g, *h, *ao;
    float4* kv;
    cudaMalloc(&x, 16384 * 4); cudaMalloc(&y, 16384 * 4); cudaMalloc(&g, 16384 * 4); cudaMalloc(&h, 16384 * 4); cudaMalloc(&ao, 64 * 4);
    cudaMemset(x, 0, 16384 * 4); cudaMemset(g, 0, 16384 * 4); cudaMemset(h, 0, 16384 * 4);
    size_t kvBytes = (size_t)ATT_KB * 1024 * L;
    cudaMalloc(&kv, kvBytes); cudaMemset(kv, 0, kvBytes);
    int per = ATT_KB * 1024 / 16 / 32;
    cudaDeviceSynchronize();

    cudaStream_t s0, s1;
    cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking); cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);
    cudaEvent_t fork[L], join[L];
    for (int l = 0; l < L; l++) { cudaEventCreateWithFlags(&fork[l], cudaEventDisableTiming); cudaEventCreateWithFlags(&join[l], cudaEventDisableTiming); }

    auto launchPrefetch = [&](int l)
    {
        cudaStreamWaitEvent(s1, fork[l]);
        prefetch<<<pfBlocks, 32, 0, s1>>>(wo[l], (size_t)(O * pfFrac) / 16 * 16);
        cudaEventRecord(join[l], s1);
    };
    cudaGraphExec_t exec[2];
    for (int arm = 0; arm < 2; arm++)
    {
        cudaGraph_t graph;
        cudaStreamBeginCapture(s0, cudaStreamCaptureModeGlobal);
        for (int l = 0; l < L; l++)
        {
            if (arm && l > 0) cudaStreamWaitEvent(s0, join[l - 1]);
            mv<2, 128, 3072><<<9216 / 2, 128, 0, s0>>>(wq[l], x, y);
            // FORK 0: the prefetch forks from the q / k / v matvec and is captured before the batch; 1: captured after the batch
            // (same dependency, later in the graph's node order); 2: forks from the batch launch.
            if (arm && FORK != 2) cudaEventRecord(fork[l], s0);
            if (arm && FORK == 0) launchPrefetch(l);
            ew<<<216, 256, 0, s0>>>(y, 216 * 256);
            if (arm && FORK == 2) cudaEventRecord(fork[l], s0);
            if (arm && FORK != 0) launchPrefetch(l);
            if (arm && JOIN == 1) cudaStreamWaitEvent(s0, join[l]);  // the engine's lane model with the prefetch in the batch's level
            att<<<32, 128, 0, s0>>>(kv + (size_t)l * ATT_KB * 1024 / 16, ao, per);
            if (arm && JOIN == 2) cudaStreamWaitEvent(s0, join[l]);  // ... in the attention's level
            mv<2, 128, 3072><<<3072 / 2, 128, 0, s0>>>(wo[l], y, h);
            ew<<<1, 256, 0, s0>>>(h, 256);
            mv<2, 128, 3072><<<16384 / 2, 128, 0, s0>>>(wg[l], h, g);
            mv<2, 128, 8192><<<3072 / 2, 128, 0, s0>>>(wd[l], g, x);
            ew<<<1, 256, 0, s0>>>(x, 256);
        }
        if (arm) cudaStreamWaitEvent(s0, join[L - 1]);
        cudaStreamEndCapture(s0, &graph);
        cudaGraphInstantiate(&exec[arm], graph, 0);
    }
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    std::vector<float> t[2];
    for (int round = 0; round < 400; round++)
        for (int arm = 0; arm < 2; arm++)
        {
            cudaEventRecord(a, s0);
            cudaGraphLaunch(exec[arm], s0);
            cudaEventRecord(b, s0);
            cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms, a, b);
            if (round >= 20) t[arm].push_back(ms * 1000);
        }
    for (int arm = 0; arm < 2; arm++) std::sort(t[arm].begin(), t[arm].end());
    printf("join %d fork %d pf blocks %d frac %.2f att %d KB/layer: step us  plain min %.1f med %.1f   prefetch min %.1f med %.1f   (%+.1f us / %+.2f %% median, %+.2f us per layer)  %s\n",
           JOIN, FORK, pfBlocks, pfFrac, ATT_KB, t[0][0], t[0][t[0].size() / 2], t[1][0], t[1][t[1].size() / 2], t[1][t[1].size() / 2] - t[0][t[0].size() / 2],
           100 * (t[1][t[1].size() / 2] / t[0][t[0].size() / 2] - 1), (t[1][t[1].size() / 2] - t[0][t[0].size() / 2]) / L, cudaGetErrorString(cudaGetLastError()));
    return 0;
}
